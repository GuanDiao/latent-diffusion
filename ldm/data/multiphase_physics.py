"""
多期相CT数据集 (带物理参数)

用于PhysicsPriorLatentDiffusion模型训练
支持:
1. 4期相图像加载 (SP, AP, VP, DP)
2. 动力学参数真值加载 (A, α, β) - 从params_path加载
3. 扫描时间信息 (t_SP, t_AP, t_VP, t_DP)
4. 5折交叉验证
5. 数据增强 (随机水平翻转)

CSV格式:
patient_id,slice_id,SP_path,AP_path,VP_path,DP_path,t_SP,t_AP,t_VP,t_DP,params_path
"""

import os
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from pathlib import Path

# 动力学参数范围 (与 hemodynamics_prediction 保持一致)
PARAM_RANGES = [(0, 500), (0, 0.5), (0, 0.5)]  # A, α, β


class MultiPhasePhysicsDataset(Dataset):
    """
    多期相CT数据集 (带物理参数)

    CSV格式:
        patient_id,slice_id,SP_path,AP_path,VP_path,DP_path,t_SP,t_AP,t_VP,t_DP,params_path
        10464662,107,registered_data_png/.../SP_0s_slice107.png,...,0,38,63,180,.../slice107_params.npy

    params文件格式:
        slice_params.npy: (H, W, 3) -> [A, α, β] 双指数模型参数
    """

    def __init__(
        self,
        data_root,
        split_csv,
        image_size=256,
        phase_names=('SP', 'AP', 'VP', 'DP'),
        transform=None,
        normalize=True,
        load_params=True,
        flip_p=0.5,
        flip_v_p=0.0,
        rot90_p=0.0,
        rotation_range=0,
        scale_range=0.0,
    ):
        """
        Args:
            data_root: 数据根目录 (CSV中的路径相对于此目录)
            split_csv: 数据划分CSV文件路径
            image_size: 图像尺寸
            phase_names: 期相名称
            transform: 数据增强 (保留接口，暂未使用)
            normalize: 是否归一化到[-1, 1]
            load_params: 是否加载动力学参数
            flip_p: 随机水平翻转概率 (默认0.5)
            flip_v_p: 随机垂直翻转概率 (默认0.0)
            rot90_p: 随机90°旋转概率 (默认0.0，随机选择90°/180°/270°)
            rotation_range: 随机旋转角度范围 (度，如10表示±10°，默认0不旋转)
            scale_range: 随机缩放范围 (如0.1表示[0.9, 1.1]倍，默认0不缩放)
        """
        super().__init__()

        self.data_root = Path(data_root)
        self.image_size = image_size
        self.phase_names = phase_names
        self.transform = transform
        self.normalize = normalize
        self.load_params = load_params
        self.flip_p = flip_p
        self.flip_v_p = flip_v_p
        self.rot90_p = rot90_p
        self.rotation_range = rotation_range
        self.scale_range = scale_range

        # 加载数据划分
        self.df = pd.read_csv(split_csv)

        # 验证必需的列
        required_cols = ['patient_id', 'slice_id', 'SP_path', 'AP_path', 'VP_path', 'DP_path']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"CSV文件缺少必需的列: {col}")

        # 检查可选列
        self.has_time_info = all(col in self.df.columns for col in ['t_SP', 't_AP', 't_VP', 't_DP'])
        self.has_params = 'params_path' in self.df.columns

        aug_info = []
        if self.flip_p > 0: aug_info.append(f"水平翻转({self.flip_p})")
        if self.flip_v_p > 0: aug_info.append(f"垂直翻转({self.flip_v_p})")
        if self.rot90_p > 0: aug_info.append(f"90°旋转({self.rot90_p})")
        if self.rotation_range > 0: aug_info.append(f"随机旋转(±{self.rotation_range}°)")
        if self.scale_range > 0: aug_info.append(f"随机缩放({1-self.scale_range:.1f}~{1+self.scale_range:.1f})")

        print(f"MultiPhasePhysicsDataset: Loaded {len(self.df)} samples")
        print(f"  - 时间信息: {'有' if self.has_time_info else '无'}")
        print(f"  - 动力学参数: {'有' if self.has_params else '无'}")
        print(f"  - 数据增强: {', '.join(aug_info) if aug_info else '无'}")

    def __len__(self):
        return len(self.df)

    def _apply_augmentation(self, images, hemo_gt=None):
        """
        物理一致性数据增强: 对所有期相图像和参数图施加相同的空间变换，
        保证每个像素位置的物理方程 Phase(t)=SP+A*(e^{-αt}-e^{-βt}) 仍成立。

        Args:
            images: (H, W, 4) 四期相图像
            hemo_gt: (H, W, 3) 动力学参数图 [A, α, β]，可为None
        Returns:
            images, hemo_gt (增强后)
        """
        H, W = images.shape[:2]

        # 1. 随机水平翻转
        if self.flip_p > 0 and np.random.random() < self.flip_p:
            images = np.flip(images, axis=1).copy()
            if hemo_gt is not None:
                hemo_gt = np.flip(hemo_gt, axis=1).copy()

        # 2. 随机垂直翻转
        if self.flip_v_p > 0 and np.random.random() < self.flip_v_p:
            images = np.flip(images, axis=0).copy()
            if hemo_gt is not None:
                hemo_gt = np.flip(hemo_gt, axis=0).copy()

        # 3. 随机90°旋转 (无插值，完全无损)
        if self.rot90_p > 0 and np.random.random() < self.rot90_p:
            k = np.random.choice([1, 2, 3])  # 90°, 180°, 270°
            images = np.rot90(images, k, axes=(0, 1)).copy()
            if hemo_gt is not None:
                hemo_gt = np.rot90(hemo_gt, k, axes=(0, 1)).copy()

        # 4. 随机旋转 + 缩放 (仿射变换，统一施加到所有通道)
        need_affine = (
            (self.rotation_range > 0) or (self.scale_range > 0)
        )
        if need_affine:
            import cv2
            angle = (
                np.random.uniform(-self.rotation_range, self.rotation_range)
                if self.rotation_range > 0 else 0.0
            )
            scale = (
                np.random.uniform(1 - self.scale_range, 1 + self.scale_range)
                if self.scale_range > 0 else 1.0
            )
            if abs(angle) > 0.01 or abs(scale - 1.0) > 0.001:
                center = (W / 2.0, H / 2.0)
                M = cv2.getRotationMatrix2D(center, angle, scale)
                images = cv2.warpAffine(
                    images, M, (W, H),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                if hemo_gt is not None:
                    hemo_gt = cv2.warpAffine(
                        hemo_gt, M, (W, H),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )

        return images, hemo_gt

    def _load_image(self, path):
        """加载并预处理单张图像"""
        # 处理相对路径
        if not os.path.isabs(path):
            full_path = self.data_root / path
        else:
            full_path = Path(path)

        img = Image.open(full_path).convert('L')  # 灰度图

        # Resize
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)

        img = np.array(img, dtype=np.float32)

        # 归一化到[-1, 1]
        if self.normalize:
            img = img / 127.5 - 1.0
        else:
            img = img / 255.0

        return img

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 加载4期相图像
        images = []
        for phase in self.phase_names:
            path_col = f"{phase}_path"
            img = self._load_image(row[path_col])
            images.append(img)

        # Stack: (H, W, 4)
        images = np.stack(images, axis=-1)

        # 加载动力学参数 (A, α, β)
        hemo_gt = None
        if self.load_params and self.has_params:
            params_path = row['params_path']
            if pd.notna(params_path) and params_path:
                # 处理相对路径
                if not os.path.isabs(params_path):
                    full_params_path = self.data_root / params_path
                else:
                    full_params_path = Path(params_path)

                if full_params_path.exists():
                    hemo_gt = np.load(full_params_path).astype(np.float32)

                    # 处理不同的形状格式
                    # 期望格式: (H, W, 3) -> [A, α, β]
                    if hemo_gt.ndim == 3 and hemo_gt.shape[0] == 3:
                        # (3, H, W) -> (H, W, 3)
                        hemo_gt = np.transpose(hemo_gt, (1, 2, 0))
                    elif hemo_gt.ndim == 2:
                        # (H, W) -> (H, W, 3) 复制3份
                        hemo_gt = np.stack([hemo_gt, hemo_gt, hemo_gt], axis=-1)

                    # Resize到图像尺寸
                    if hemo_gt.shape[:2] != (self.image_size, self.image_size):
                        from scipy.ndimage import zoom
                        zoom_factors = (self.image_size / hemo_gt.shape[0],
                                       self.image_size / hemo_gt.shape[1], 1)
                        hemo_gt = zoom(hemo_gt, zoom_factors, order=1)

        # 加载扫描时间
        scan_times = None
        if self.has_time_info:
            scan_times = np.array([
                row['t_SP'], row['t_AP'], row['t_VP'], row['t_DP']
            ], dtype=np.float32)

        # 数据增强: 对图像和参数图同步施加空间变换 (保持物理一致性)
        images, hemo_gt = self._apply_augmentation(images, hemo_gt)

        # 构建输出
        output = {
            'image': images,  # (H, W, 4)
            'patient_id': str(row['patient_id']),
            'slice_id': str(row['slice_id'])
        }

        if hemo_gt is not None:
            output['hemo_gt'] = hemo_gt  # (H, W, 3) -> [A, α, β]
            # 归一化到 [0, 1] (在数据加载时完成，而非训练时)
            hemo_gt_norm = hemo_gt.copy()
            for i, (lo, hi) in enumerate(PARAM_RANGES):
                hemo_gt_norm[..., i] = np.clip(
                    (hemo_gt[..., i] - lo) / (hi - lo + 1e-8), 0, 1
                )
            output['hemo_gt'] = hemo_gt_norm  # (H, W, 3) 归一化后 [0, 1]

        if scan_times is not None:
            output['scan_times'] = scan_times  # (4,) -> [t_SP, t_AP, t_VP, t_DP]

        return output


class MultiPhasePhysicsTrain(MultiPhasePhysicsDataset):
    """训练集"""

    def __init__(
        self,
        data_root=".",
        split_dir="dataset_splits",
        fold=0,
        image_size=256,
        load_params=True,
        flip_p=0.0,
        flip_v_p=0.0,
        rot90_p=0.0,
        rotation_range=0,
        scale_range=0.0,
        **kwargs
    ):
        split_csv = os.path.join(split_dir, f"fold_{fold}_train.csv")
        super().__init__(
            data_root=data_root,
            split_csv=split_csv,
            image_size=image_size,
            load_params=load_params,
            flip_p=flip_p,
            flip_v_p=flip_v_p,
            rot90_p=rot90_p,
            rotation_range=rotation_range,
            scale_range=scale_range,
            **kwargs
        )


class MultiPhasePhysicsValidation(MultiPhasePhysicsDataset):
    """验证集 (不做数据增强)"""

    def __init__(
        self,
        data_root=".",
        split_dir="dataset_splits",
        fold=0,
        image_size=256,
        load_params=True,
        flip_p=0.0,
        flip_v_p=0.0,
        rot90_p=0.0,
        rotation_range=0,
        scale_range=0.0,
        **kwargs
    ):
        split_csv = os.path.join(split_dir, f"fold_{fold}_test.csv")
        super().__init__(
            data_root=data_root,
            split_csv=split_csv,
            image_size=image_size,
            load_params=load_params,
            flip_p=flip_p,
            flip_v_p=flip_v_p,
            rot90_p=rot90_p,
            rotation_range=rotation_range,
            scale_range=scale_range,
            **kwargs
        )

