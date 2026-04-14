"""
融合物理先验的条件潜在扩散模型 (Physics-Prior Latent Diffusion Model)

核心功能:
1. 4期相CT图像联合潜在表征与扩散
2. Query-Driven Transformer特征解耦
3. 双指数模型参数预测 (动力学分支)
4. 平扫图像重构 (解剖分支)  
5. SPADE条件注入
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
import pytorch_lightning as pl
try:
    from pytorch_lightning.utilities.distributed import rank_zero_only
except ImportError:
    from pytorch_lightning.utilities.rank_zero import rank_zero_only
from contextlib import contextmanager
from functools import partial
import numpy as np
from tqdm import tqdm
from einops import rearrange, repeat

from ldm.util import instantiate_from_config, default, exists
from ldm.modules.diffusionmodules.util import make_beta_schedule, extract_into_tensor, noise_like
from ldm.models.diffusion.ddpm import DDPM, LatentDiffusion, disabled_train
from ldm.modules.distributions.distributions import DiagonalGaussianDistribution
from ldm.modules.ema import LitEma
from ldm.modules.diffusionmodules.unet_with_spade import DiffusionWrapperWithSPADE

# 导入解耦模块
from ldm.modules.decoupling import (
    FeatureDecouplingTransformer,
    HemodynamicDecoder,
    AnatomicalDecoder
)


class PhysicsPriorLatentDiffusion(LatentDiffusion):
    """
    融合物理先验的条件潜在扩散模型
    
    训练流程:
    1. 4期相图像 → VAE Encoder → 潜在特征 z_sp, z_ap, z_vp, z_dp
    2. 随机选择SP + 1~2个增强期相 → Transformer解耦 → F_dyn, F_ana
    3. F_dyn → Hemo Decoder → (A, α, β) → L_hemo
    4. F_ana → Anat Decoder → SP重构 → L_anat
    5. Concat(z_sp, z_ap, z_vp, z_dp) + noise → UNet(F_ana条件) → L_diff
    """
    
    def __init__(
        self,
        first_stage_config,
        cond_stage_config,
        # Transformer解耦模块参数
        transformer_config,
        # 解码器参数
        hemo_decoder_config=None,
        anat_decoder_config=None,
        # 损失权重
        loss_hemo_weight=1.0,
        loss_anat_weight=1.0,
        loss_anat_perceptual_weight=0.1,
        loss_phys_weight=2.0,
        loss_bg_weight=0.5,
        loss_orth_weight=0.1,
        # 物理参数权重 (A, α, β)
        hemo_param_weights=(1.0, 1.0, 1.0),
        # 梯度平衡
        anat_grad_scale=0.1,
        # 期相相关参数
        num_phases=4,
        latent_channels=4,
        latent_size=32,
        # 其他参数
        use_lpips=True,
        use_spade_condition=True,
        weight_decay=0.01,
        *args, **kwargs
    ):
        # 移除kwargs中可能存在的cond_stage_config，避免重复传递
        kwargs.pop('cond_stage_config', None)
        
        super().__init__(
            first_stage_config=first_stage_config,
            cond_stage_config='__is_unconditional__',
            *args, **kwargs
        )
        
        # 期相参数
        self.num_phases = num_phases
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        
        # 动力学参数归一化范围 (与 hemodynamics_prediction 保持一致)
        # 原始值范围 -> 归一化到 [0, 1]
        self.hemo_param_ranges = [
            (0, 500),   # A: 增强幅度
            (0, 0.5),   # α: wash-out速率
            (0, 0.5),   # β: wash-in速率
        ]
        
        # 损失权重
        self.loss_hemo_weight = loss_hemo_weight
        self.loss_anat_weight = loss_anat_weight
        self.loss_anat_perceptual_weight = loss_anat_perceptual_weight
        self.loss_phys_weight = loss_phys_weight
        self.loss_bg_weight = loss_bg_weight
        self.loss_orth_weight = loss_orth_weight
        self.hemo_param_weights = hemo_param_weights
        self.anat_grad_scale = anat_grad_scale
        self.weight_decay = weight_decay
        self.use_spade_condition = use_spade_condition
        
        # ========== 初始化解耦模块 ==========
        # Transformer解耦模块
        self.decoupling_transformer = instantiate_from_config(transformer_config)
        
        # 动力学解码器
        if hemo_decoder_config is not None:
            self.hemo_decoder = instantiate_from_config(hemo_decoder_config)
        else:
            self.hemo_decoder = HemodynamicDecoder(
                in_channels=latent_channels,
                hidden_channels=64,
                out_channels=3
            )
        
        # 解剖解码器 (带上采样，输出像素空间图像)
        if anat_decoder_config is not None:
            self.anat_decoder = instantiate_from_config(anat_decoder_config)
        else:
            from ldm.modules.decoupling import AnatomicalDecoder
            self.anat_decoder = AnatomicalDecoder(
                in_channels=latent_channels,
                hidden_channels=64,
                output_size=256
            )
        
        # LPIPS感知损失
        self.use_lpips = use_lpips
        if use_lpips:
            try:
                from taming.modules.losses.lpips import LPIPS
                self.lpips_loss = LPIPS().eval()
                for param in self.lpips_loss.parameters():
                    param.requires_grad = False
                print("  - LPIPS loss: enabled (using taming LPIPS)")
            except Exception as e:
                print(f"Warning: Failed to load LPIPS: {e}")
                print("  - LPIPS loss: disabled, using L1 loss only for anatomical branch")
                self.use_lpips = False
        
        print(f"PhysicsPriorLatentDiffusion: Initialized with {num_phases} phases")
        print(f"  - Latent channels: {latent_channels}, Latent size: {latent_size}")
        print(f"  - Loss weights: hemo={loss_hemo_weight}, anat={loss_anat_weight}, "
              f"phys={loss_phys_weight}, bg={loss_bg_weight}, orth={loss_orth_weight}")
        print(f"  - Anat grad scale: {anat_grad_scale}")

        # ========== 替换 DiffusionWrapper 为 DiffusionWrapperWithSPADE ==========
        # 父类 DDPM.__init__ 创建了 self.model = DiffusionWrapper(unet_config, conditioning_key)
        # DiffusionWrapper.forward 不接受 F_ana 参数，导致 SPADE 条件注入静默失败
        # 复用已有的 UNet (避免重复创建)，只替换外层 wrapper
        old_unet = self.model.diffusion_model  # 复用 DDPM 已创建的 UNetModelWithSPADE
        old_cond_key = self.model.conditioning_key
        wrapper = DiffusionWrapperWithSPADE.__new__(DiffusionWrapperWithSPADE)
        nn.Module.__init__(wrapper)
        wrapper.diffusion_model = old_unet
        wrapper.conditioning_key = old_cond_key
        self.model = wrapper
        # 如果需要保留 EMA，也需要重建 (因为 wrapper 对象变了)
        if self.use_ema:
            self.model_ema = LitEma(self.model)
            print(f"  - Replaced DiffusionWrapper with DiffusionWrapperWithSPADE (reused existing UNet)")
            print(f"  - Rebuilt model_ema with {len(list(self.model_ema.buffers()))} buffers")
        else:
            print(f"  - Replaced DiffusionWrapper with DiffusionWrapperWithSPADE (reused existing UNet)")

        # ========== 为辅助模块初始化 EMA ==========
        if self.use_ema:
            self.decoupling_transformer_ema = LitEma(self.decoupling_transformer)
            self.hemo_decoder_ema = LitEma(self.hemo_decoder)
            self.anat_decoder_ema = LitEma(self.anat_decoder)
            print(f"  - EMA enabled for auxiliary modules:")
            print(f"    - decoupling_transformer: {len(list(self.decoupling_transformer_ema.buffers()))} buffers")
            print(f"    - hemo_decoder: {len(list(self.hemo_decoder_ema.buffers()))} buffers")
            print(f"    - anat_decoder: {len(list(self.anat_decoder_ema.buffers()))} buffers")
    
    def normalize_hemo_params(self, params):
        """
        将原始动力学参数归一化到 [0, 1]
        参考 hemodynamics_prediction 中 HemodynamicsDataset 的实现
        
        Args:
            params: (B, 3, H, W) 原始参数 [A, α, β]
        Returns:
            params_norm: (B, 3, H, W) 归一化后的参数，范围 [0, 1]
        """
        params_norm = params.clone()
        for i, (pmin, pmax) in enumerate(self.hemo_param_ranges):
            params_norm[:, i] = (params[:, i] - pmin) / (pmax - pmin + 1e-8)
            params_norm[:, i] = torch.clamp(params_norm[:, i], 0, 1)
        return params_norm
    
    def denormalize_hemo_params(self, params_norm):
        """
        将归一化的动力学参数反归一化回原始物理值
        
        Args:
            params_norm: (B, 3, H, W) 归一化参数 [A, α, β]，范围 [0, 1]
        Returns:
            params: (B, 3, H, W) 原始参数
                    A ∈ [0, 500], α ∈ [0, 0.5], β ∈ [0, 0.5]
        """
        params = params_norm.clone()
        for i, (pmin, pmax) in enumerate(self.hemo_param_ranges):
            params[:, i] = params_norm[:, i] * (pmax - pmin) + pmin
        return params
    
    def encode_all_phases(self, x):
        """
        编码4期相图像为潜在特征
        
        Args:
            x: (B, H, W, 4) 或 (B, 4, H, W) 4期相图像
        
        Returns:
            z_list: [z_sp, z_ap, z_vp, z_dp], 各为 (B, C, h, w)
        """
        # 处理输入格式
        if x.dim() == 4 and x.shape[-1] == 4:
            # (B, H, W, 4) -> (B, 4, H, W)
            x = x.permute(0, 3, 1, 2)
        
        B = x.shape[0]
        z_list = []
        
        # 分别编码每个期相
        for i in range(self.num_phases):
            x_phase = x[:, i:i+1, :, :]  # (B, 1, H, W)
            encoder_posterior = self.encode_first_stage(x_phase)
            z = self.get_first_stage_encoding(encoder_posterior)  # (B, C, h, w)
            z_list.append(z)
        
        return z_list  # [z_sp, z_ap, z_vp, z_dp]
    
    def random_select_phases(self, z_list, num_enhance_phases=None):
        """
        随机选择条件期相 (SP + 1~2个增强期相)
        
        Args:
            z_list: [z_sp, z_ap, z_vp, z_dp]
            num_enhance_phases: 增强期相数量 (1或2), None时随机
        
        Returns:
            z_cond: 选中的潜在特征列表 (始终包含SP)
            phase_indices: 对应的期相索引
        """
        if num_enhance_phases is None:
            num_enhance_phases = torch.randint(1, 3, (1,)).item()  # 随机1或2
        
        # 可选的增强期相: AP(1), VP(2), DP(3)
        enhance_options = [1, 2, 3]
        selected_enhance = np.random.choice(enhance_options, num_enhance_phases, replace=False).tolist()
        
        # 保持相对顺序: AP(1) < VP(2) < DP(3)
        selected_enhance = sorted(selected_enhance)
        
        # 构建输出: SP(0)始终在首位，增强期相按顺序排列
        z_cond = [z_list[0]] + [z_list[i] for i in selected_enhance]
        phase_indices = [0] + selected_enhance
        
        return z_cond, phase_indices
    
    @torch.no_grad()
    def get_input(self, batch, k, return_first_stage_outputs=False, force_c_encode=False,
                  cond_key=None, return_original_cond=False, bs=None):
        """
        处理输入数据
        
        batch应包含:
            - 'image': (B, H, W, 4) 4期相图像
            - 'hemo_gt': (B, H, W, 3) 动力学参数真值 (可选)
        """
        x = batch[k]  # (B, H, W, 4)
        
        if bs is not None:
            x = x[:bs]
        x = x.to(self.device)
        
        # 处理输入格式: (B, H, W, 4) -> (B, 4, H, W)
        if x.dim() == 4 and x.shape[-1] == 4:
            x = x.permute(0, 3, 1, 2)
        
        # 提取原始SP图像 (B, 1, H, W)
        x_sp = x[:, 0:1, :, :]
        
        # 编码4期相
        z_list = self.encode_all_phases(x)
        
        # 拼接为联合潜在表征
        z_joint = torch.cat(z_list, dim=1)  # (B, 4*C, h, w) = (B, 16, 32, 32)
        
        out = [z_joint, z_list, x_sp]  # 返回原始SP图像
        
        if return_first_stage_outputs:
            # 解码重构
            xrec_list = [self.decode_first_stage(z) for z in z_list]
            out.extend([x, xrec_list])
        
        return out
    
    def forward(self, z_joint, z_list, x_sp=None, hemo_gt=None,
                x_phases=None, scan_times=None, *args, **kwargs):
        """
        前向传播
        
        Args:
            z_joint: (B, 16, h, w) 联合潜在表征
            z_list: [z_sp, z_ap, z_vp, z_dp]
            x_sp: (B, 1, H, W) 原始SP图像 (用于计算L_anat)
            hemo_gt: (B, 3, H, W) 动力学参数真值 (可选, 用于计算L_hemo)
            x_phases: (B, 4, H, W) 完整4期相图像 (用于物理一致性损失)
            scan_times: (B, 4) 各期相扫描时间 (可选)
        """
        B = z_joint.shape[0]
        device = z_joint.device
        
        # 1. 随机选择条件期相
        z_cond, phase_indices = self.random_select_phases(z_list)
        
        # 2. Transformer解耦
        F_dyn, F_ana = self.decoupling_transformer(z_cond, phase_indices)
        
        # 3. 计算辅助损失
        loss_dict = {}
        
        # 3.1 动力学参数预测 (无论是否有 GT 都需要, 用于物理一致性损失)
        hemo_pred = self.hemo_decoder(F_dyn)  # (B, 3, 256, 256) 归一化到 [0,1]

        # 3.2 动力学损失 L_hemo + 背景正则化 L_bg
        if hemo_gt is not None:
            loss_hemo = self.compute_hemo_loss(hemo_pred, hemo_gt)
            loss_bg = self.compute_bg_loss(hemo_pred, hemo_gt)
            loss_dict['loss_hemo'] = loss_hemo
            loss_dict['loss_bg'] = loss_bg

            # 调试: 每1000步打印预测值与真值对比
            if self.global_step % 1000 == 0:
                print(f"[DEBUG step {self.global_step}] A_pred_norm: min={hemo_pred[:,0].min().item():.4f}, max={hemo_pred[:,0].max().item():.4f}, mean={hemo_pred[:,0].mean().item():.4f}")
                print(f"[DEBUG step {self.global_step}] α_pred_norm: min={hemo_pred[:,1].min().item():.4f}, max={hemo_pred[:,1].max().item():.4f}, mean={hemo_pred[:,1].mean().item():.4f}")
                print(f"[DEBUG step {self.global_step}] β_pred_norm: min={hemo_pred[:,2].min().item():.4f}, max={hemo_pred[:,2].max().item():.4f}, mean={hemo_pred[:,2].mean().item():.4f}")
        else:
            loss_hemo = torch.tensor(0.0, device=device)
            loss_bg = torch.tensor(0.0, device=device)
            loss_dict['loss_hemo'] = loss_hemo
            loss_dict['loss_bg'] = loss_bg

        # 3.3 物理一致性损失 L_phys: 预测参数 → 增强图像 vs 真实增强图像
        if x_phases is not None and x_sp is not None:
            loss_phys = self.compute_physical_consistency_loss(hemo_pred, x_sp, x_phases, scan_times)
        else:
            loss_phys = torch.tensor(0.0, device=device)
        loss_dict['loss_phys'] = loss_phys

        # 3.4 特征正交损失 L_orth: 强制 F_dyn 和 F_ana 编码不同信息
        loss_orth = self.compute_feature_orthogonality_loss(F_dyn, F_ana)
        loss_dict['loss_orth'] = loss_orth

        # 3.5 解剖损失 L_anat (像素空间)
        # 梯度平衡: 降低解剖分支对 Transformer 的梯度主导
        F_ana_for_anat = F_ana * self.anat_grad_scale + F_ana.detach() * (1 - self.anat_grad_scale)
        x_sp_recon = self.anat_decoder(F_ana_for_anat)  # (B, 1, 256, 256)

        # 调试: 每1000步打印一次特征值范围
        if self.global_step % 1000 == 0:
            print(f"[DEBUG step {self.global_step}] F_ana: min={F_ana.min().item():.4f}, max={F_ana.max().item():.4f}, mean={F_ana.mean().item():.4f}")
            print(f"[DEBUG step {self.global_step}] x_sp_recon: min={x_sp_recon.min().item():.4f}, max={x_sp_recon.max().item():.4f}, mean={x_sp_recon.mean().item():.4f}")

        if x_sp is not None:
            loss_anat = self.compute_anat_loss(x_sp_recon, x_sp)
        else:
            with torch.no_grad():
                x_sp_gt = self.decode_first_stage(z_list[0])
            loss_anat = self.compute_anat_loss(x_sp_recon, x_sp_gt)
        loss_dict['loss_anat'] = loss_anat
        
        # 4. 扩散损失 L_diff
        t = torch.randint(0, self.num_timesteps, (B,), device=device).long()
        loss_diff, loss_diff_dict = self.p_losses_with_spade(z_joint, t, F_ana)
        loss_dict.update(loss_diff_dict)
        
        # 5. 总损失
        loss_total = (loss_diff
                      + self.loss_hemo_weight * loss_hemo
                      + self.loss_anat_weight * loss_anat
                      + self.loss_phys_weight * loss_phys
                      + self.loss_bg_weight * loss_bg
                      + self.loss_orth_weight * loss_orth)
        loss_dict['loss_total'] = loss_total
        
        return loss_total, loss_dict
    
    def compute_hemo_loss(self, hemo_pred, hemo_gt):
        """
        计算动力学参数预测损失 (参考 hemodynamics_prediction 中 HemodynamicsLoss 的实现)

        使用 Masked MSE + Masked L1 + 通道加权:
        L_hemo = Σ_c w_c * (MSE_masked(pred_c, gt_c) + L1_masked(pred_c, gt_c))

        掩码: target中任一通道非零的区域 (组织区域)
        通道权重: [1.0, 10.0, 10.0] (α/β归一化后变化微小，需更高权重)

        所有值均在归一化 [0, 1] 空间中计算
        """
        # hemo_pred: (B, 3, H, W) -> [A, α, β] 归一化到 [0, 1]
        # hemo_gt:   (B, 3, H, W) -> [A, α, β] 归一化到 [0, 1]

        # 自动生成掩码: target中任一通道非零的区域
        mask = (hemo_gt.sum(dim=1, keepdim=True) > 0).float()  # (B, 1, H, W)

        # 通道权重 (从配置读取)
        channel_weights = self.hemo_param_weights  # 默认 [1.0, 10.0, 10.0]

        total_mse = 0
        total_l1 = 0
        for c, w in enumerate(channel_weights):
            pred_c = hemo_pred[:, c:c+1, :, :]  # (B, 1, H, W)
            gt_c = hemo_gt[:, c:c+1, :, :]      # (B, 1, H, W)

            # Masked MSE
            mse = ((pred_c - gt_c) ** 2) * mask
            mse_loss = mse.sum() / (mask.sum() + 1e-8)
            total_mse += w * mse_loss

            # Masked L1
            l1 = torch.abs(pred_c - gt_c) * mask
            l1_loss = l1.sum() / (mask.sum() + 1e-8)
            total_l1 += w * l1_loss

        # 综合损失: MSE + 0.5 * L1 (与 hemodynamics_prediction / train_decoupling.py 的权重配比一致)
        ws = sum(channel_weights)
        return total_mse / ws + 0.5 * total_l1 / ws
    
    def compute_anat_loss(self, x_recon, x_gt):
        """
        计算解剖重构损失 (像素空间)
        
        L_anat = |x_recon - x_gt|_1 + λ_per * LPIPS(x_recon, x_gt)
        
        Args:
            x_recon: (B, 1, H, W) 重构的SP图像
            x_gt: (B, 1, H, W) 真实的SP图像
        """
        # 像素空间L1损失
        loss_l1 = F.l1_loss(x_recon, x_gt)
        
        # 感知损失 (可选)
        if self.use_lpips and self.loss_anat_perceptual_weight > 0:
            # LPIPS需要3通道输入
            if x_recon.shape[1] == 1:
                x_recon_3ch = x_recon.repeat(1, 3, 1, 1)
                x_gt_3ch = x_gt.repeat(1, 3, 1, 1)
            else:
                x_recon_3ch = x_recon
                x_gt_3ch = x_gt
            
            loss_lpips = self.lpips_loss(x_recon_3ch, x_gt_3ch).mean()
            loss_anat = loss_l1 + self.loss_anat_perceptual_weight * loss_lpips
        else:
            loss_anat = loss_l1
        
        return loss_anat

    def compute_bg_loss(self, hemo_pred, hemo_gt):
        """
        背景正则化损失: 在背景区域 (gt 全通道为 0) 强制预测参数趋近 0
        防止模型在背景区域随意预测高值 (尤其是 A)
        """
        bg_mask = (hemo_gt.sum(dim=1, keepdim=True) == 0).float()  # (B,1,H,W)
        if bg_mask.sum() < 1:
            return torch.tensor(0.0, device=hemo_pred.device)
        return (hemo_pred ** 2 * bg_mask).sum() / (bg_mask.sum() * 3 + 1e-8)

    def compute_physical_consistency_loss(self, hemo_pred, x_sp, x_phases, scan_times=None):
        """
        物理一致性损失: 用预测参数计算增强期相，与真实增强期相对比

        这比直接监督参数值更有效:
        - 参数空间中 α≈0, β≈0 的梯度消失问题在图像空间中不存在
        - 直接约束了 "参数 → 图像" 这条通路的正确性
        """
        raw = self.denormalize_hemo_params(hemo_pred)
        A     = raw[:, 0:1]
        alpha = raw[:, 1:2]
        beta  = raw[:, 2:3]

        sp_pixel = (x_sp + 1.0) * 127.5  # [0, 255]
        default_times = {1: 37, 2: 64, 3: 180}
        total_loss = 0.0
        n = 0

        for phase_idx in [1, 2, 3]:  # AP, VP, DP
            if scan_times is not None:
                t = scan_times[:, phase_idx].view(-1, 1, 1, 1)
            else:
                t = default_times[phase_idx]

            enhancement = A * (torch.exp(-alpha * t) - torch.exp(-beta * t))
            pred_img = ((sp_pixel + enhancement) / 127.5 - 1.0).clamp(-1, 1)
            gt_img = x_phases[:, phase_idx:phase_idx+1]  # (B,1,H,W)

            tissue_mask = (x_sp > -0.95).float()
            loss = (torch.abs(pred_img - gt_img) * tissue_mask).sum() / (tissue_mask.sum() + 1e-8)
            total_loss += loss
            n += 1

        return total_loss / max(n, 1)

    def compute_feature_orthogonality_loss(self, F_dyn, F_ana):
        """
        特征正交损失: 强制 F_dyn 和 F_ana 编码不同的信息
        通过惩罚空间互相关性实现
        """
        B, C, H, W = F_dyn.shape
        f_dyn = F.normalize(F_dyn.reshape(B, C, -1), dim=2)  # (B, C, HW)
        f_ana = F.normalize(F_ana.reshape(B, C, -1), dim=2)
        corr = torch.bmm(f_dyn, f_ana.transpose(1, 2))  # (B, C, C)
        return (corr ** 2).mean()

    def p_losses_with_spade(self, x_start, t, F_ana, noise=None):
        """
        带SPADE条件的扩散损失
        
        Args:
            x_start: (B, 16, h, w) 干净的联合潜在表征 z_0
            t: (B,) 时间步
            F_ana: (B, C, h, w) 解剖条件特征
            noise: 噪声 (可选)
        """
        noise = default(noise, lambda: torch.randn_like(x_start))
        
        # 前向加噪
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        
        # 噪声预测 (带SPADE条件)
        model_output = self.apply_model_with_spade(x_noisy, t, F_ana)
        
        loss_dict = {}
        prefix = 'train' if self.training else 'val'
        
        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        else:
            raise NotImplementedError()
        
        # 简单损失
        loss_simple = self.get_loss(model_output, target, mean=False).mean([1, 2, 3])
        loss_dict[f'{prefix}/loss_simple'] = loss_simple.mean()
        
        # VLB损失 - 确保logvar在正确的设备上
        logvar_t = self.logvar.to(self.device)[t]
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        
        if self.learn_logvar:
            loss_dict[f'{prefix}/loss_gamma'] = loss.mean()
            loss_dict['logvar'] = self.logvar.data.mean()
        
        loss = self.l_simple_weight * loss.mean()
        
        loss_vlb = self.get_loss(model_output, target, mean=False).mean([1, 2, 3])
        loss_vlb = (self.lvlb_weights.to(self.device)[t] * loss_vlb).mean()
        loss_dict[f'{prefix}/loss_vlb'] = loss_vlb
        
        loss += self.original_elbo_weight * loss_vlb
        loss_dict[f'{prefix}/loss_diff'] = loss
        
        return loss, loss_dict
    
    def apply_model_with_spade(self, x_noisy, t, F_ana):
        """
        带SPADE条件的模型应用

        Args:
            x_noisy: (B, 16, h, w) 加噪后的联合潜在表征
            t: (B,) 时间步
            F_ana: (B, C, h, w) 解剖条件特征
        """
        # 若关闭SPADE条件注入，传None使UNet跳过所有SPADE调制
        cond = F_ana if self.use_spade_condition else None
        return self.model(x_noisy, t, F_ana=cond)
    
    @rank_zero_only
    @torch.no_grad()
    def on_train_batch_start(self, batch, batch_idx):
        """
        在第一个batch计算scale_factor (如果启用scale_by_std)

        重写父类方法以支持多期相数据格式 (B, H, W, 4)
        """
        if self.scale_by_std and self.current_epoch == 0 and self.global_step == 0 and batch_idx == 0 and not self.restarted_from_ckpt:
            assert self.scale_factor == 1., 'rather not use custom rescaling and std-rescaling simultaneously'
            print("### USING STD-RESCALING ###")

            # 获取输入图像
            x = batch[self.first_stage_key]
            x = x.to(self.device)

            # 转换格式: (B, H, W, 4) -> (B, 4, H, W)
            if x.dim() == 4 and x.shape[-1] == self.num_phases:
                x = x.permute(0, 3, 1, 2).contiguous()

            # 编码所有期相并计算联合潜在表征的std
            z_list = []
            for i in range(self.num_phases):
                x_phase = x[:, i:i+1, :, :]  # (B, 1, H, W)
                encoder_posterior = self.first_stage_model.encode(x_phase)
                if hasattr(encoder_posterior, 'sample'):
                    z = encoder_posterior.sample()
                else:
                    z = encoder_posterior
                z_list.append(z)

            # 拼接所有期相的潜在表征
            z_joint = torch.cat(z_list, dim=1)  # (B, 16, h, w)

            # 计算scale_factor
            del self.scale_factor
            self.register_buffer('scale_factor', 1. / z_joint.flatten().std())
            print(f"setting self.scale_factor to {self.scale_factor}")
            print("### USING STD-RESCALING ###")

    def shared_step(self, batch, batch_idx):
        """训练/验证共享步骤"""
        # 获取输入
        z_joint, z_list, x_sp = self.get_input(batch, self.first_stage_key)[:3]

        # 获取动力学参数真值 (如果有)
        hemo_gt = batch.get('hemo_gt', None)
        if hemo_gt is not None:
            hemo_gt = hemo_gt.to(self.device)
            # 转换格式: (B, H, W, 3) -> (B, 3, H, W)
            if hemo_gt.dim() == 4 and hemo_gt.shape[-1] == 3:
                hemo_gt = hemo_gt.permute(0, 3, 1, 2)  # (B, 3, H, W)
            
            # 数据加载时已归一化到 [0, 1], 直接使用

            # 调试: 每1000步打印一次 hemo_gt 信息 (归一化后)
            if self.global_step % 1000 == 0:
                A_gt = hemo_gt[:, 0, :, :]
                alpha_gt = hemo_gt[:, 1, :, :]
                beta_gt = hemo_gt[:, 2, :, :]
                print(f"[DEBUG step {self.global_step}] hemo_gt loaded! (normalized to [0,1])")
                print(f"[DEBUG step {self.global_step}] A_gt_norm: min={A_gt.min().item():.4f}, max={A_gt.max().item():.4f}, mean={A_gt.mean().item():.4f}")
                print(f"[DEBUG step {self.global_step}] α_gt_norm: min={alpha_gt.min().item():.4f}, max={alpha_gt.max().item():.4f}, mean={alpha_gt.mean().item():.4f}")
                print(f"[DEBUG step {self.global_step}] β_gt_norm: min={beta_gt.min().item():.4f}, max={beta_gt.max().item():.4f}, mean={beta_gt.mean().item():.4f}")
        else:
            if self.global_step % 1000 == 0:
                print(f"[DEBUG step {self.global_step}] hemo_gt is None!")

        # 获取完整4期相图像 (用于物理一致性损失)
        x_phases = batch[self.first_stage_key].to(self.device)
        if x_phases.dim() == 4 and x_phases.shape[-1] == 4:
            x_phases = x_phases.permute(0, 3, 1, 2)  # (B, 4, H, W)

        # 获取扫描时间 (可选)
        scan_times = batch.get('scan_times', None)
        if scan_times is not None:
            scan_times = scan_times.to(self.device)

        # 前向传播
        loss, loss_dict = self(z_joint, z_list, x_sp, hemo_gt, x_phases, scan_times)
        
        return loss, loss_dict
    
    def training_step(self, batch, batch_idx):
        """训练步骤"""
        loss, loss_dict = self.shared_step(batch, batch_idx)
        
        # 记录损失
        self.log_dict(loss_dict, prog_bar=True, logger=True, on_step=True, on_epoch=True)
        
        # 记录学习率
        lr = self.optimizers().param_groups[0]['lr']
        self.log('lr_abs', lr, prog_bar=True, logger=True, on_step=True, on_epoch=False)
        
        return loss
    
    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        """验证步骤"""
        loss, loss_dict = self.shared_step(batch, batch_idx)
        self.log_dict(loss_dict, prog_bar=True, logger=True, on_step=False, on_epoch=True)
        return loss
    
    def configure_optimizers(self):
        """配置优化器和学习率调度器"""
        lr = self.learning_rate

        # 收集所有可训练参数
        params = []

        # UNet参数
        params += list(self.model.parameters())

        # Transformer解耦模块参数
        params += list(self.decoupling_transformer.parameters())

        # 解码器参数
        params += list(self.hemo_decoder.parameters())
        params += list(self.anat_decoder.parameters())

        # 可学习的log variance (如果有)
        if self.learn_logvar:
            params.append(self.logvar)

        opt = torch.optim.AdamW(params, lr=lr, weight_decay=self.weight_decay)

        # 学习率调度器 (与父类 LatentDiffusion 保持一致)
        if self.use_scheduler:
            assert 'target' in self.scheduler_config
            scheduler = instantiate_from_config(self.scheduler_config)

            print("Setting up LambdaLR scheduler...")
            scheduler = [
                {
                    'scheduler': LambdaLR(opt, lr_lambda=scheduler.schedule),
                    'interval': 'step',
                    'frequency': 1
                }]
            return [opt], scheduler

        return opt

    def on_train_batch_end(self, *args, **kwargs):
        """
        在每个训练 batch 结束后更新所有模块的 EMA

        重写父类方法，增加对辅助模块 EMA 的更新
        """
        # 调用父类方法更新 UNet 的 EMA
        super().on_train_batch_end(*args, **kwargs)

        # 更新辅助模块的 EMA
        if self.use_ema:
            self.decoupling_transformer_ema(self.decoupling_transformer)
            self.hemo_decoder_ema(self.hemo_decoder)
            self.anat_decoder_ema(self.anat_decoder)

    @contextmanager
    def ema_scope(self, context=None):
        """
        EMA 权重切换的上下文管理器

        重写父类方法，支持所有模块（UNet + 辅助模块）的 EMA 切换
        在验证和采样时使用 EMA 权重，结束后恢复训练权重
        """
        if self.use_ema:
            # 存储当前训练权重
            self.model_ema.store(self.model.parameters())
            self.decoupling_transformer_ema.store(self.decoupling_transformer.parameters())
            self.hemo_decoder_ema.store(self.hemo_decoder.parameters())
            self.anat_decoder_ema.store(self.anat_decoder.parameters())

            # 切换到 EMA 权重
            self.model_ema.copy_to(self.model)
            self.decoupling_transformer_ema.copy_to(self.decoupling_transformer)
            self.hemo_decoder_ema.copy_to(self.hemo_decoder)
            self.anat_decoder_ema.copy_to(self.anat_decoder)

            if context is not None:
                print(f"{context}: Switched to EMA weights (UNet + auxiliary modules)")
        try:
            yield None
        finally:
            if self.use_ema:
                # 恢复训练权重
                self.model_ema.restore(self.model.parameters())
                self.decoupling_transformer_ema.restore(self.decoupling_transformer.parameters())
                self.hemo_decoder_ema.restore(self.hemo_decoder.parameters())
                self.anat_decoder_ema.restore(self.anat_decoder.parameters())

                if context is not None:
                    print(f"{context}: Restored training weights")

    @torch.no_grad()
    def log_images(self, batch, N=4, n_row=2, sample=True,
                   return_keys=None, **kwargs):
        """
        记录图像用于可视化

        生成的图像类型:
        - reconstructions: VAE重构的4期相图像
        - sp_reconstruction: 解剖分支重构的SP图像
        - samples_XtoY: 条件生成的4期相图像 (X=输入期相数, Y=生成期相数)
                        已知期相用真实数据，缺失期相从噪声生成
        - physical_priors: 基于双指数模型计算的物理先验图 [SP, AP_prior, VP_prior, DP_prior]
        """
        log = dict()

        z_joint, z_list, x_sp = self.get_input(batch, self.first_stage_key)[:3]
        z_joint = z_joint[:N]
        z_list = [z[:N] for z in z_list]
        x_sp = x_sp[:N] if x_sp is not None else None

        # 获取真实扫描时间 (如果有)
        scan_times = batch.get('scan_times', None)
        if scan_times is not None:
            scan_times = scan_times[:N].to(self.device)  # (N, 4) -> [t_SP, t_AP, t_VP, t_DP]

        # 原始4期相图像重构
        x_recon_list = [self.decode_first_stage(z) for z in z_list]
        log["reconstructions"] = torch.cat(x_recon_list, dim=3)  # 水平拼接

        # ========== 使用 EMA 权重进行推理和采样 ==========
        with self.ema_scope("Plotting"):
            # 解剖特征提取 (随机选择条件期相)
            z_cond, input_phase_indices = self.random_select_phases(z_list)
            F_dyn, F_ana = self.decoupling_transformer(z_cond, input_phase_indices)

            # SP重构 (anat_decoder直接输出像素空间图像)
            x_sp_recon = self.anat_decoder(F_ana)  # (B, 1, 256, 256)

            # 调试: 打印特征值范围
            print(f"[DEBUG log_images] F_ana: min={F_ana.min().item():.4f}, max={F_ana.max().item():.4f}, mean={F_ana.mean().item():.4f}")
            print(f"[DEBUG log_images] x_sp_recon: min={x_sp_recon.min().item():.4f}, max={x_sp_recon.max().item():.4f}, mean={x_sp_recon.mean().item():.4f}")
            print(f"[DEBUG log_images] x_sp (GT): min={x_sp.min().item():.4f}, max={x_sp.max().item():.4f}, mean={x_sp.mean().item():.4f}")

            log["sp_reconstruction"] = x_sp_recon

            # ========== 物理先验图生成 ==========
            # 使用动力学分支预测参数，结合双指数模型计算增强期相的物理先验
            hemo_params = self.hemo_decoder(F_dyn)  # (B, 3, H, W) 归一化到 [0,1]

            # 调试: 打印动力学参数值范围 (归一化值 + 反归一化值)
            A_norm = hemo_params[:, 0:1, :, :]
            alpha_norm = hemo_params[:, 1:2, :, :]
            beta_norm = hemo_params[:, 2:3, :, :]
            hemo_raw = self.denormalize_hemo_params(hemo_params)
            print(f"[DEBUG log_images] hemo_params A_norm: min={A_norm.min().item():.4f}, max={A_norm.max().item():.4f}, mean={A_norm.mean().item():.4f}")
            print(f"[DEBUG log_images] hemo_params α_norm: min={alpha_norm.min().item():.4f}, max={alpha_norm.max().item():.4f}, mean={alpha_norm.mean().item():.4f}")
            print(f"[DEBUG log_images] hemo_params β_norm: min={beta_norm.min().item():.4f}, max={beta_norm.max().item():.4f}, mean={beta_norm.mean().item():.4f}")
            print(f"[DEBUG log_images] hemo_raw A: min={hemo_raw[:,0].min().item():.2f}, max={hemo_raw[:,0].max().item():.2f}")
            print(f"[DEBUG log_images] hemo_raw α: min={hemo_raw[:,1].min().item():.4f}, max={hemo_raw[:,1].max().item():.4f}")
            print(f"[DEBUG log_images] hemo_raw β: min={hemo_raw[:,2].min().item():.4f}, max={hemo_raw[:,2].max().item():.4f}")

            # 计算各增强期相的物理先验
            physical_prior_list = [x_sp]  # SP本身作为第一个

            # 默认时间点 (如果没有真实时间信息)
            default_times = {1: 37, 2: 64, 3: 180}  # AP, VP, DP

            for phase_idx in [1, 2, 3]:  # AP, VP, DP
                if scan_times is not None:
                    # 使用真实扫描时间 (每个样本可能不同，取batch平均或第一个)
                    t_phase = scan_times[:, phase_idx]  # (B,)
                    # 为简化，使用batch中第一个样本的时间
                    target_time = t_phase[0].item()
                else:
                    # 使用默认时间
                    target_time = default_times[phase_idx]

                # 计算物理先验: P_prior = SP + A × (e^(-αt) - e^(-βt))
                P_prior = self.compute_physical_prior(hemo_params, x_sp, target_time)
                physical_prior_list.append(P_prior)

            # 拼接物理先验图 [SP, AP_prior, VP_prior, DP_prior]
            log["physical_priors"] = torch.cat(physical_prior_list, dim=3)

            # 条件采样生成 (模拟真实推理场景)
            if sample:
                # 确定目标期相 (未被选中的期相)
                all_phases = set([0, 1, 2, 3])
                target_phase_indices = sorted(list(all_phases - set(input_phase_indices)))

                # 创建 timestep respacing 映射表 (与推理一致)
                timestep_map = self._create_timestep_map(num_inference_steps=50)

                # 条件采样: 已知期相用真实数据，缺失期相从噪声生成
                samples, mask_expanded = self.sample_with_condition(
                    z_list=z_list,
                    input_phase_indices=input_phase_indices,
                    target_phase_indices=target_phase_indices,
                    F_ana=F_ana,
                    gradient_scale=20.0,
                    timestep_map=timestep_map,
                )

                # 分离4期相并解码
                C = self.latent_channels
                samples_list = torch.split(samples, C, dim=1)
                x_samples_list = [self.decode_first_stage(s) for s in samples_list]

                # 为生成的期相添加标记 (在图像底部添加白色条纹表示生成)
                x_samples_marked = self._mark_generated_phases(
                    x_samples_list, input_phase_indices, target_phase_indices
                )

                # 生成场景名称
                input_names = ''.join([['SP', 'AP', 'VP', 'DP'][i] for i in input_phase_indices])
                target_names = ''.join([['SP', 'AP', 'VP', 'DP'][i] for i in target_phase_indices])
                sample_key = f"samples_{input_names}to{target_names}"

                log[sample_key] = torch.cat(x_samples_marked, dim=3)

        return log

    def _mark_generated_phases(self, x_list, input_phases, target_phases, mark_height=8):
        """
        为生成的期相添加标记

        Args:
            x_list: 4期相图像列表, 各为 (B, 1, H, W)
            input_phases: 输入期相索引列表
            target_phases: 目标(生成)期相索引列表
            mark_height: 标记条纹高度

        Returns:
            marked_list: 添加标记后的图像列表
        """
        marked_list = []
        for i, x in enumerate(x_list):
            x_marked = x.clone()
            if i in target_phases:
                # 生成的期相: 底部添加白色条纹
                x_marked[:, :, -mark_height:, :] = 1.0
            else:
                # 已知的期相: 底部添加灰色条纹
                x_marked[:, :, -mark_height:, :] = 0.0
            marked_list.append(x_marked)
        return marked_list

    @torch.no_grad()
    def sample_with_condition(
        self,
        z_list,
        input_phase_indices,
        target_phase_indices,
        F_ana,
        gradient_scale=20.0,
        start_idx=20,
        timestep_map=None,
    ):
        """
        条件采样: 已知期相用真实数据，缺失期相从噪声生成

        采用 DDPM 反向扩散 + 数据一致性梯度引导 (单阶段，无迭代精炼)
        支持可选的 timestep respacing: 当提供 timestep_map 时使用 respacing，
        否则使用原始时间步 (兼容 log_images 调用)。

        Args:
            z_list: 4期相潜在特征列表 [z_sp, z_ap, z_vp, z_dp]
            input_phase_indices: 输入(已知)期相索引列表
            target_phase_indices: 目标(生成)期相索引列表
            F_ana: 解剖条件特征
            gradient_scale: 梯度引导强度
            start_idx: 起始时间步索引 (若提供 timestep_map 则为 respaced 索引)
            timestep_map: 可选, respaced 索引 → 原始时间步索引的映射表

        Returns:
            samples: (B, 16, h, w) 采样的联合潜在表征
            mask_expanded: (B, 16, h, w) 掩码 (1=已知, 0=生成)
        """
        device = z_list[0].device
        B = z_list[0].shape[0]
        C = self.latent_channels
        h, w = self.latent_size, self.latent_size

        # 构建联合潜在表征和掩码
        z_condition = torch.cat(z_list, dim=1)  # (B, 16, h, w)

        # 构建掩码: 1=已知, 0=待生成
        mask = torch.zeros(B, 4, device=device)
        for phase_idx in input_phase_indices:
            mask[:, phase_idx] = 1

        # 扩展掩码到潜在空间
        mask_expanded = mask.unsqueeze(-1).unsqueeze(-1)  # (B, 4, 1, 1)
        mask_expanded = mask_expanded.repeat(1, 1, C, 1).view(B, 4*C, 1, 1)
        mask_expanded = mask_expanded.expand(B, 4*C, h, w)  # (B, 16, h, w)

        # 判断是否使用 respacing
        use_respacing = timestep_map is not None

        if use_respacing:
            num_steps = len(timestep_map)
            indices = list(range(num_steps))[::-1]
            respaced_schedule = self._create_respaced_schedule(timestep_map)
        else:
            num_steps = self.num_timesteps  # 1000
            indices = list(range(num_steps))[::-1]
            respaced_schedule = None

        # 学习率调度 (固定为1)
        learning_rate = torch.linspace(1.0, 1.0, steps=num_steps, device=device)

        # 初始化: 已知通道在正确噪声水平, 目标通道纯噪声
        img = torch.randn(B, 4*C, h, w, device=device)
        t_start_tensor = torch.full((B,), start_idx, device=device, dtype=torch.long)
        for phase_idx in input_phase_indices:
            ch_s = phase_idx * C
            ch_e = ch_s + C
            z_known = z_condition[:, ch_s:ch_e]
            if use_respacing and respaced_schedule is not None:
                img[:, ch_s:ch_e] = self._q_sample_respaced(
                    z_known, t_start_tensor, respaced_schedule
                )
            else:
                t_start_orig = torch.full((B,), start_idx, device=device, dtype=torch.long)
                img[:, ch_s:ch_e] = self.q_sample(z_known, t_start_orig)

        for ri in indices:
            # 跳过 > start_idx 的步骤
            if ri > start_idx:
                continue

            # 映射到原始时间步 (UNet 需要原始时间步)
            if use_respacing:
                orig_t = timestep_map[ri]
            else:
                orig_t = ri

            t = torch.full((B,), orig_t, device=device, dtype=torch.long)

            # 启用梯度计算进行数据一致性引导 (需要 enable_grad 因为外层有 @torch.no_grad)
            with torch.enable_grad():
                img_grad = img.clone().detach().requires_grad_(True)

                # 模型预测噪声
                e_t = self.apply_model_with_spade(img_grad, t, F_ana)

                # 预测 x_0: x_0 = (x_t - sqrt(1-alpha_t) * eps) / sqrt(alpha_t)
                if use_respacing:
                    alpha_t = respaced_schedule['alphas_cumprod'][ri]
                else:
                    alpha_t = self.alphas_cumprod[orig_t]
                sqrt_alpha_t = alpha_t.sqrt()
                sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
                pred_x0 = (img_grad - sqrt_one_minus_alpha_t * e_t) / sqrt_alpha_t

                # 数据一致性损失 (已知通道)
                det_loss = gradient_scale * torch.norm(pred_x0 * mask_expanded - z_condition * mask_expanded)

                # 计算梯度并修正
                total_grad = torch.autograd.grad(det_loss, img_grad)[0]
                pred_x0 = pred_x0.detach() - learning_rate[ri] * total_grad

            # 强制已知通道为真实数据
            pred_x0 = pred_x0 * (1 - mask_expanded) + z_condition * mask_expanded

            # 重新加噪到 t_prev
            if ri > 0:
                t_ri_prev = torch.full((B,), ri - 1, device=device, dtype=torch.long)
                if use_respacing:
                    img = self._q_sample_respaced(pred_x0, t_ri_prev, respaced_schedule)
                else:
                    t_prev = torch.full((B,), max(ri - 1, 0), device=device, dtype=torch.long)
                    img = self.q_sample(pred_x0, t_prev)
            else:
                img = pred_x0

        return img, mask_expanded

    # ==================== 基于物理先验的推理方法 ====================

    def _create_timestep_map(self, num_inference_steps=50):
        """
        创建 timestep respacing 映射表（与 APT 的 space_timesteps 完全一致）

        使用浮点步长 + round() 从原始 num_timesteps 步中采样 num_inference_steps 步。
        算法复刻自 APT/guided_diffusion/respace.py 的 space_timesteps()。

        返回: list[int], 长度为 num_inference_steps, 值为原始时间步索引。
        例如 num_timesteps=1000, num_inference_steps=50
            → [0, 20, 41, 61, 82, ..., 408, ..., 979, 999]
        """
        size = self.num_timesteps  # 1000
        count = num_inference_steps  # 50
        if count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (count - 1)
        cur_idx = 0.0
        timestep_map = []
        for _ in range(count):
            timestep_map.append(round(cur_idx))
            cur_idx += frac_stride
        return timestep_map

    def _create_respaced_schedule(self, timestep_map):
        """
        按 APT SpacedDiffusion.__init__ 的算法构建 respaced beta schedule。

        将原始 1000 步扩散的 alphas_cumprod 重新采样为 len(timestep_map) 步，
        使得 new_alphas_cumprod[k] == orig_alphas_cumprod[timestep_map[k]]。

        这与 APT 中 respace.py:72-86 的实现完全一致。

        Args:
            timestep_map: list[int], 由 _create_timestep_map 生成的映射表

        Returns:
            dict 包含:
                - 'betas': (num_respaced,) 新的 beta schedule
                - 'alphas_cumprod': (num_respaced,)
                - 'sqrt_alphas_cumprod': (num_respaced,)
                - 'sqrt_one_minus_alphas_cumprod': (num_respaced,)
        """
        device = self.alphas_cumprod.device

        last_alpha_cumprod = 1.0
        new_betas = []
        for i in range(len(timestep_map)):
            alpha_cumprod = self.alphas_cumprod[timestep_map[i]].item()
            new_betas.append(1.0 - alpha_cumprod / last_alpha_cumprod)
            last_alpha_cumprod = alpha_cumprod

        new_betas = torch.tensor(new_betas, dtype=torch.float64, device=device)
        new_alphas = 1.0 - new_betas
        new_alphas_cumprod = torch.cumprod(new_alphas, dim=0)

        return {
            'betas': new_betas.float(),
            'alphas_cumprod': new_alphas_cumprod.float(),
            'sqrt_alphas_cumprod': torch.sqrt(new_alphas_cumprod).float(),
            'sqrt_one_minus_alphas_cumprod': torch.sqrt(1.0 - new_alphas_cumprod).float(),
        }

    def _q_sample_respaced(self, x_start, t, schedule, noise=None):
        """
        使用 respaced schedule 的 q_sample（与 APT SpacedDiffusion.q_sample 等价）。

        x_t = sqrt(α̅_t) * x_0 + sqrt(1 - α̅_t) * ε

        Args:
            x_start: (B, C, H, W) 干净数据
            t: (B,) respaced 时间步索引 (0 ~ num_respaced-1)
            schedule: dict, 由 _create_respaced_schedule 生成
            noise: 可选噪声

        Returns:
            x_t: (B, C, H, W) 加噪后的数据
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = schedule['sqrt_alphas_cumprod'].to(x_start.device)
        sqrt_one_minus_alpha = schedule['sqrt_one_minus_alphas_cumprod'].to(x_start.device)

        return (
            extract_into_tensor(sqrt_alpha, t, x_start.shape) * x_start
            + extract_into_tensor(sqrt_one_minus_alpha, t, x_start.shape) * noise
        )

    # 期相时间点定义 (秒) - 可根据实际扫描协议调整
    PHASE_TIMES = {
        0: 0,      # SP: 平扫期 (注射前)
        1: 37,     # AP: 动脉期 (~35-38s)
        2: 64,     # VP: 静脉期 (~63-65s)
        3: 180,    # DP: 延迟期 (~180s+)
    }

    def compute_physical_prior(self, hemo_params, x_sp, target_time):
        """
        基于双指数模型计算物理先验图

        双指数模型: C(t) = A × (e^(-αt) - e^(-βt))
        物理先验: P_prior = SP + C(t_target)

        Args:
            hemo_params: (B, 3, H, W) 归一化的动力学参数 [A, α, β]，范围 [0, 1]
            x_sp: (B, 1, H, W) 平扫图像 (像素空间, 归一化到[-1,1])
            target_time: float, 目标时刻 (秒)

        Returns:
            P_prior: (B, 1, H, W) 物理先验图 (归一化到[-1,1])
        """
        # 反归一化: [0,1] -> 原始物理值
        hemo_raw = self.denormalize_hemo_params(hemo_params)

        A = hemo_raw[:, 0:1, :, :]      # (B, 1, H, W), 范围 [0, 500]
        alpha = hemo_raw[:, 1:2, :, :]  # (B, 1, H, W), 范围 [0, 0.5]
        beta = hemo_raw[:, 2:3, :, :]   # (B, 1, H, W), 范围 [0, 0.5]

        # 1. 将 SP 从 [-1, 1] 映射回 [0, 255]
        SP_original = (x_sp + 1.0) * 127.5  # (B, 1, H, W), 范围 [0, 255]

        # 2. 双指数模型计算增强值 (在原始像素空间)
        # C(t) = A × (e^(-αt) - e^(-βt))
        t = target_time
        enhancement = A * (torch.exp(-alpha * t) - torch.exp(-beta * t))

        # 3. 计算物理先验 (在原始像素空间)
        P_prior_original = SP_original + enhancement

        # 4. 将结果映射回 [-1, 1]
        P_prior = P_prior_original / 127.5 - 1.0

        # 5. 裁剪到有效范围
        P_prior = torch.clamp(P_prior, -1, 1)

        return P_prior

    @torch.no_grad()
    def inference_with_physics_prior(
        self,
        x_input,
        input_phase_indices,
        target_phase_indices,
        # 第一阶段参数
        start_idx1=20,
        # 第二阶段参数
        start_idx2=2,
        total_loop_num2=50,
        # 其他参数
        gradient_scale=20.0,
        use_gradient_guidance=True,
        # 新增控制参数
        use_physics_prior_init=True,
        use_stage2_refinement=True,
        prior_guidance_scale=0.0,
        # Timestep respacing (与 APT 对齐)
        num_inference_steps=50,
        verbose=True,
    ):
        """
        基于物理先验的两阶段推理

        采用 DDPM 反向扩散 + 数据一致性梯度引导。
        支持 timestep respacing: 将原始 1000 步压缩为 num_inference_steps 步,
        start_idx1/start_idx2 均为 respaced 空间中的索引。

        流程:
        1. 输入SP + 已有期相 → Transformer解耦 → F_dyn, F_ana
        2. HemodynamicDecoder(F_dyn) → (A, α, β)
        3. 双指数模型正向投影 → 缺失期相的物理先验图 P_prior
        4. VAE编码 P_prior → z_prior
        5. 第一阶段: 从 t=start_idx1 开始去噪，梯度引导确保已知通道一致性
        6. 第二阶段: 在 t=start_idx2 处迭代细化，加权平均稳定输出

        Args:
            x_input: (B, N, H, W) 输入图像，N为输入期相数量
                     或 (B, H, W, N) 格式
            input_phase_indices: list[int], 输入期相索引 (必须包含0=SP)
                                 例如 [0, 1] 表示输入SP和AP
            target_phase_indices: list[int], 目标生成期相索引
                                  例如 [2, 3] 表示生成VP和DP
            start_idx1: int, 第一阶段起始时间步索引 (respaced空间)
            start_idx2: int, 第二阶段起始时间步索引 (respaced空间)
            total_loop_num2: int, 第二阶段总迭代次数
            gradient_scale: float, 梯度引导强度
            use_gradient_guidance: bool, 是否使用梯度引导
            use_physics_prior_init: bool, 是否使用物理先验初始化待生成通道 (False则用纯噪声)
            use_stage2_refinement: bool, 是否使用第二阶段迭代精炼 (False则只用单阶段)
            prior_guidance_scale: float, 物理先验引导强度。>0 时在每一步对目标通道施加先验约束，
                                  使先验信号持续参与去噪而非仅用于初始化 (建议值: 1.0-10.0)
            num_inference_steps: int, respaced推理步数 (默认50, 与APT一致)
            verbose: bool, 是否打印进度

        Returns:
            output: dict containing:
                - 'generated': (B, M, H, W) 生成的目标期相图像
                - 'all_phases': (B, 4, H, W) 完整的4期相图像
                - 'hemo_params': (B, 3, H, W) 预测的动力学参数
                - 'physical_priors': list of (B, 1, H, W) 各目标期相的物理先验
        """
        device = self.device

        # ========== 0. 输入预处理 ==========
        # 创建 timestep respacing 映射表
        timestep_map = self._create_timestep_map(num_inference_steps)

        if x_input.dim() == 4 and x_input.shape[-1] in [1, 2, 3, 4]:
            # (B, H, W, N) -> (B, N, H, W)
            x_input = x_input.permute(0, 3, 1, 2)

        x_input = x_input.to(device)
        B = x_input.shape[0]

        # 验证输入
        assert 0 in input_phase_indices, "输入必须包含SP (索引0)"
        all_phase_indices = sorted(set(input_phase_indices + target_phase_indices))
        assert all_phase_indices == [0, 1, 2, 3], "输入+目标必须覆盖所有4个期相"
        assert start_idx1 < len(timestep_map), f"start_idx1={start_idx1} >= num_inference_steps={num_inference_steps}"
        assert start_idx2 < len(timestep_map), f"start_idx2={start_idx2} >= num_inference_steps={num_inference_steps}"

        # 提取SP图像
        sp_idx_in_input = input_phase_indices.index(0)
        x_sp = x_input[:, sp_idx_in_input:sp_idx_in_input+1, :, :]  # (B, 1, H, W)

        if verbose:
            print(f"[Inference] Input phases: {input_phase_indices}, Target phases: {target_phase_indices}")
            print(f"[Inference] use_physics_prior_init={use_physics_prior_init}, use_stage2_refinement={use_stage2_refinement}")
            print(f"[Inference] num_inference_steps={num_inference_steps}, timestep_map: [{timestep_map[0]}, {timestep_map[1]}, ..., {timestep_map[-1]}]")
            print(f"[Inference] start_idx1={start_idx1} → orig_t={timestep_map[start_idx1]}, start_idx2={start_idx2} → orig_t={timestep_map[start_idx2]}")

        # ========== 使用 EMA 权重进行推理 ==========
        with self.ema_scope("Inference"):
            # ========== 1. 编码输入期相 ==========
            z_input_list = []
            for i, phase_idx in enumerate(input_phase_indices):
                x_phase = x_input[:, i:i+1, :, :]  # (B, 1, H, W)
                encoder_posterior = self.encode_first_stage(x_phase)
                z = self.get_first_stage_encoding(encoder_posterior)  # (B, C, h, w)
                z_input_list.append(z)

            # ========== 2. Transformer解耦 ==========
            F_dyn, F_ana = self.decoupling_transformer(z_input_list, input_phase_indices)

            if verbose:
                print(f"[Inference] Feature decoupling done. F_dyn: {F_dyn.shape}, F_ana: {F_ana.shape}")

            # ========== 3. 预测动力学参数 ==========
            hemo_params = self.hemo_decoder(F_dyn)  # (B, 3, H, W) [A, α, β]

            if verbose:
                print(f"[Inference] Hemodynamic params predicted: {hemo_params.shape}")

            # ========== 4. 计算物理先验并编码 ==========
            z_prior_list = []
            physical_priors = []

            for target_idx in target_phase_indices:
                # 获取目标时刻
                target_time = self.PHASE_TIMES.get(target_idx, 70)  # 默认70s

                # 计算物理先验
                P_prior = self.compute_physical_prior(hemo_params, x_sp, target_time)
                physical_priors.append(P_prior)

                # VAE编码
                encoder_posterior = self.encode_first_stage(P_prior)
                z_prior = self.get_first_stage_encoding(encoder_posterior)
                z_prior_list.append(z_prior)

                if verbose:
                    print(f"[Inference] Physical prior for phase {target_idx} (t={target_time}s) computed")

            # ========== 5. 构建完整的4通道潜在表征 ==========
            # 初始化: 已知通道用真实编码，待生成通道根据参数决定
            C = self.latent_channels  # 4
            h, w = self.latent_size, self.latent_size

            z_all = [None] * 4

            # 填充已知期相
            for i, phase_idx in enumerate(input_phase_indices):
                z_all[phase_idx] = z_input_list[i]

            # 填充目标期相
            if use_physics_prior_init:
                # 用物理先验初始化
                for i, phase_idx in enumerate(target_phase_indices):
                    z_all[phase_idx] = z_prior_list[i]
                if verbose:
                    print(f"[Inference] Target channels initialized with physics prior")
            else:
                # 用零初始化 (后面会被纯噪声替换)
                for phase_idx in target_phase_indices:
                    z_all[phase_idx] = torch.zeros(B, C, h, w, device=device)
                if verbose:
                    print(f"[Inference] Target channels initialized with zeros (will be replaced by noise)")

            # 拼接为联合表征
            z_joint = torch.cat(z_all, dim=1)  # (B, 16, h, w)

            # 构建mask: 1=已知, 0=待生成
            mask = torch.zeros(B, 4, 1, 1, device=device)
            for phase_idx in input_phase_indices:
                mask[:, phase_idx] = 1

            # 扩展mask到潜在空间尺寸
            mask_expanded = mask.repeat(1, 1, C, 1).view(B, 4*C, 1, 1)
            mask_expanded = mask_expanded.expand(B, 4*C, h, w)  # (B, 16, h, w)

            # 已知通道的真实潜在表征 (用于数据一致性约束)
            z_condition = z_joint.clone()

            if verbose:
                print(f"[Inference] Joint latent prepared: {z_joint.shape}")
                print(f"[Inference] Starting two-stage diffusion refinement...")

            # ========== 5.5 创建 respaced schedule (与 APT SpacedDiffusion 对齐) ==========
            respaced_schedule = self._create_respaced_schedule(timestep_map)

            # ========== 6. 第一阶段: 粗略结构生成 + 梯度引导 ==========
            z_refined = self._stage1_diffusion_with_prior(
                z_condition=z_condition,
                mask=mask_expanded,
                F_ana=F_ana,
                start_idx=start_idx1,
                gradient_scale=gradient_scale,
                use_gradient_guidance=use_gradient_guidance,
                timestep_map=timestep_map,
                respaced_schedule=respaced_schedule,
                target_phase_indices=target_phase_indices,
                input_phase_indices=input_phase_indices,
                z_prior_list=z_prior_list,
                use_physics_prior_init=use_physics_prior_init,
                prior_guidance_scale=prior_guidance_scale,
                verbose=verbose,
            )

            if verbose:
                print(f"[Inference] Stage 1 completed")

            # ========== 7. 第二阶段: 迭代细化 + 加权平均 (可选) ==========
            if use_stage2_refinement:
                z_final = self._stage2_iterative_refinement(
                    z_start=z_refined,
                    z_condition=z_condition,
                    mask=mask_expanded,
                    F_ana=F_ana,
                    start_idx=start_idx2,
                    total_loop_num=total_loop_num2,
                    gradient_scale=gradient_scale,
                    use_gradient_guidance=use_gradient_guidance,
                    timestep_map=timestep_map,
                    respaced_schedule=respaced_schedule,
                    verbose=verbose,
                )

                if verbose:
                    print(f"[Inference] Stage 2 completed")
            else:
                z_final = z_refined
                if verbose:
                    print(f"[Inference] Stage 2 skipped (use_stage2_refinement=False)")

            # ========== 8. 解码输出 ==========
            # 分离4期相潜在表征
            z_final_list = torch.split(z_final, C, dim=1)  # 4 x (B, C, h, w)

            # 解码为像素空间
            x_output_list = []
            for z in z_final_list:
                x = self.decode_first_stage(z)  # (B, 1, H, W)
                x_output_list.append(x)

            # 拼接完整4期相
            x_all_phases = torch.cat(x_output_list, dim=1)  # (B, 4, H, W)

            # 提取生成的目标期相
            x_generated = torch.cat([x_output_list[idx] for idx in target_phase_indices], dim=1)

            if verbose:
                print(f"[Inference] Decoding completed. Output shape: {x_all_phases.shape}")

        return {
            'generated': x_generated,           # (B, M, H, W) 生成的目标期相
            'all_phases': x_all_phases,         # (B, 4, H, W) 完整4期相
            'hemo_params': hemo_params,         # (B, 3, H, W) 动力学参数
            'physical_priors': physical_priors, # list of (B, 1, H, W)
            'F_ana': F_ana,                     # (B, C, h, w) 解剖特征
            'F_dyn': F_dyn,                     # (B, C, h, w) 动力学特征
        }

    def _stage1_diffusion_with_prior(
        self,
        z_condition,
        mask,
        F_ana,
        start_idx,
        gradient_scale,
        use_gradient_guidance,
        timestep_map,
        respaced_schedule,
        target_phase_indices,
        input_phase_indices,
        z_prior_list,
        use_physics_prior_init,
        prior_guidance_scale,
        verbose,
    ):
        """
        第一阶段: 从物理先验开始，DDPM 反向去噪 + 梯度引导

        初始化策略:
        - 已知通道: 用真实潜在表征加噪到 t=start_idx, 保证 UNet 在第一步看到正确的噪声水平
        - 目标通道: 根据 use_physics_prior_init 决定使用物理先验加噪还是纯噪声
        - 循环中使用 respaced 索引操作

        Args:
            z_condition: (B, 16, h, w) 已知通道的真实潜在表征 (用于数据一致性约束)
            mask: (B, 16, h, w) 掩码 (1=已知, 0=待生成)
            F_ana: (B, C, h, w) 解剖条件特征
            start_idx: int, respaced 空间中的起始时间步索引
            gradient_scale: float, 梯度引导强度
            use_gradient_guidance: bool, 是否使用梯度引导
            timestep_map: list[int], respaced → 原始时间步映射 (仅用于 UNet 调用)
            respaced_schedule: dict, 由 _create_respaced_schedule 生成
            target_phase_indices: list[int], 目标期相索引
            input_phase_indices: list[int], 输入(已知)期相索引
            z_prior_list: list[Tensor], 各目标期相的物理先验潜在表征
            prior_guidance_scale: float, 物理先验引导强度 (0=不使用)
            verbose: bool
        """
        device = z_condition.device
        B = z_condition.shape[0]
        C = self.latent_channels

        # Respaced 索引列表: [num_respaced-1, ..., 0]
        num_respaced = len(timestep_map)
        indices = list(range(num_respaced))[::-1]

        # 学习率调度 (固定为1)
        learning_rate = torch.linspace(1.0, 1.0, steps=num_respaced, device=device)

        # ===== 初始化: 所有通道均在正确噪声水平 =====
        # 先分配纯噪声, 再逐通道用 q_sample 覆盖
        img = torch.randn(B, self.num_phases * C, self.latent_size, self.latent_size, device=device)
        t_start = torch.full((B,), start_idx, device=device, dtype=torch.long)

        # 已知通道: 用真实潜在表征加噪到 t=start_idx (保证 UNet 看到正确的噪声水平)
        for i, phase_idx in enumerate(input_phase_indices):
            ch_s = phase_idx * C
            ch_e = ch_s + C
            z_known = z_condition[:, ch_s:ch_e]  # 从 z_condition 中提取已知期相
            img[:, ch_s:ch_e] = self._q_sample_respaced(
                z_known, t_start, respaced_schedule
            )

        # 目标通道: 根据 use_physics_prior_init 决定初始化方式
        if use_physics_prior_init:
            for i, phase_idx in enumerate(target_phase_indices):
                ch_s = phase_idx * C
                ch_e = ch_s + C
                img[:, ch_s:ch_e] = self._q_sample_respaced(
                    z_prior_list[i], t_start, respaced_schedule
                )
        # else: 目标通道保持纯噪声 (相当于 t ≈ T 的噪声水平)

        # ===== 构建物理先验联合表征 (用于每步先验引导) =====
        z_prior_joint = None
        if z_prior_list and prior_guidance_scale > 0:
            z_prior_joint = torch.zeros_like(z_condition)
            for i, phase_idx in enumerate(target_phase_indices):
                ch_s = phase_idx * C
                ch_e = ch_s + C
                z_prior_joint[:, ch_s:ch_e] = z_prior_list[i]

        if verbose:
            from tqdm import tqdm
            indices = tqdm(indices, desc='Stage 1: Diffusion with Prior')

        for ri in indices:
            # 跳过 > start_idx 的 respaced 步骤
            if ri > start_idx:
                continue

            # 映射到原始时间步 (仅用于 UNet 调用)
            orig_t = timestep_map[ri]
            t_orig = torch.full((B,), orig_t, device=device, dtype=torch.long)

            # Respaced 索引张量
            t_ri = torch.full((B,), ri, device=device, dtype=torch.long)
            t_ri_prev = torch.full((B,), ri - 1, device=device, dtype=torch.long)

            if use_gradient_guidance:
                with torch.enable_grad():
                    img_grad = img.clone().detach().requires_grad_(True)

                    # UNet 预测噪声 (传入原始时间步)
                    e_t = self.apply_model_with_spade(img_grad, t_orig, F_ana)

                    # 用 respaced schedule 计算 pred_x0
                    alpha_t = respaced_schedule['alphas_cumprod'][ri]
                    sqrt_alpha_t = alpha_t.sqrt()
                    sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
                    pred_x0 = (img_grad - sqrt_one_minus_alpha_t * e_t) / sqrt_alpha_t

                    # 数据一致性损失 (已知通道)
                    det_loss = gradient_scale * torch.norm(pred_x0 * mask - z_condition * mask)

                    # 物理先验引导损失 (目标通道)
                    # 在每一步对 pred_x0 的目标通道施加先验约束，
                    # 使物理先验信号持续参与去噪引导而非仅用于初始化
                    if z_prior_joint is not None:
                        # 线性衰减: 早期步骤先验引导强，后期让模型自由生成细节
                        decay = ri / start_idx if start_idx > 0 else 1.0
                        prior_loss = (prior_guidance_scale * decay
                                      * torch.norm(pred_x0 * (1 - mask) - z_prior_joint * (1 - mask)))
                        total_loss = det_loss + prior_loss
                    else:
                        total_loss = det_loss

                    # 计算梯度
                    total_grad = torch.autograd.grad(total_loss, img_grad)[0]

                    # 梯度引导修正
                    pred_x0 = pred_x0.detach() - learning_rate[ri] * total_grad
            else:
                with torch.no_grad():
                    e_t = self.apply_model_with_spade(img, t_orig, F_ana)
                    alpha_t = respaced_schedule['alphas_cumprod'][ri]
                    sqrt_alpha_t = alpha_t.sqrt()
                    sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
                    pred_x0 = (img - sqrt_one_minus_alpha_t * e_t) / sqrt_alpha_t

            # 强制已知通道为真实数据
            pred_x0 = pred_x0 * (1 - mask) + z_condition * mask

            # 重新加噪到 t_prev (使用 respaced schedule)
            if ri > 0:
                img = self._q_sample_respaced(pred_x0, t_ri_prev, respaced_schedule)
            else:
                img = pred_x0

        return img

    def _stage2_iterative_refinement(
        self,
        z_start,
        z_condition,
        mask,
        F_ana,
        start_idx,
        total_loop_num,
        gradient_scale,
        use_gradient_guidance,
        timestep_map,
        respaced_schedule,
        verbose,
    ):
        """
        第二阶段: 在低噪声水平迭代细化 + 加权平均

        与 APT 的 p_sample_loop_progressive_last 对齐:
        - 使用 respaced schedule
        - 初始化时不对目标通道加噪 (保持 Stage 1 输出)
        - Part A/B 循环中不做 mask 替换
        - 只在初始化时做一次 mask 处理

        Args:
            z_start: (B, 16, h, w) Stage 1 的输出
            z_condition: (B, 16, h, w) 已知通道的真实潜在表征
            mask: (B, 16, h, w) 掩码 (1=已知, 0=待生成)
            F_ana: (B, C, h, w) 解剖条件特征
            start_idx: int, respaced 空间中的起始时间步索引
            total_loop_num: int, 总迭代次数
            gradient_scale: float, 梯度引导强度
            use_gradient_guidance: bool
            timestep_map: list[int], respaced → 原始时间步映射 (仅用于 UNet 调用)
            respaced_schedule: dict, 由 _create_respaced_schedule 生成
            verbose: bool
        """
        device = z_start.device
        B = z_start.shape[0]

        # 迭代次数
        last_loop_num = total_loop_num - start_idx
        indices = list(range(last_loop_num))

        # 学习率和加权平均系数
        learning_rate = torch.linspace(1.0, 1.0, steps=len(indices), device=device)
        weight_avg = torch.linspace(0.5, 0.5, steps=len(indices), device=device)

        # Respaced 索引张量
        t_ri = torch.full((B,), start_idx, device=device, dtype=torch.long)
        t_ri_prev = torch.full((B,), start_idx - 1, device=device, dtype=torch.long)

        # UNet 用的原始时间步
        orig_start = timestep_map[start_idx]
        t_orig = torch.full((B,), orig_start, device=device, dtype=torch.long)

        # ===== 初始化 (与 APT 对齐) =====
        # 目标通道: 保持 Stage 1 输出 (无噪声)
        # 已知通道: 用真实数据加噪到 t=start_idx
        img = z_start.clone().detach()
        pred_xstart_0 = z_start.clone().detach()
        img = img * (1 - mask) + self._q_sample_respaced(z_condition, t_ri, respaced_schedule) * mask

        if verbose:
            from tqdm import tqdm
            indices = tqdm(indices, desc='Stage 2: Iterative Refinement')

        # ========== 第一部分: 在 t=start_idx 处迭代细化 ==========
        for i_idx, i in enumerate(indices):
            if use_gradient_guidance:
                with torch.enable_grad():
                    img_grad = img.clone().detach().requires_grad_(True)

                    # UNet 预测噪声 (传入原始时间步)
                    e_t = self.apply_model_with_spade(img_grad, t_orig, F_ana)

                    # 用 respaced schedule 计算 pred_x0
                    alpha_t = respaced_schedule['alphas_cumprod'][start_idx]
                    sqrt_alpha_t = alpha_t.sqrt()
                    sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
                    pred_x0 = (img_grad - sqrt_one_minus_alpha_t * e_t) / sqrt_alpha_t

                    # 数据一致性损失
                    det_loss = gradient_scale * torch.norm(pred_x0 * mask - z_condition * mask)
                    total_grad = torch.autograd.grad(det_loss, img_grad)[0]

                    # 梯度引导修正
                    img_out = pred_x0.detach() - learning_rate[i_idx] * total_grad
            else:
                with torch.no_grad():
                    e_t = self.apply_model_with_spade(img, t_orig, F_ana)
                    alpha_t = respaced_schedule['alphas_cumprod'][start_idx]
                    sqrt_alpha_t = alpha_t.sqrt()
                    sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
                    img_out = (img - sqrt_one_minus_alpha_t * e_t) / sqrt_alpha_t

            # 加权平均融合历史预测
            img_out = pred_xstart_0 * (1 - weight_avg[i_idx]) + img_out * weight_avg[i_idx]
            pred_xstart_0 = img_out.clone().detach()

            # 不做 mask 替换 (与 APT 对齐)

            # 重新加噪 (使用 respaced schedule)
            if i_idx == len(indices) - 1:
                # 最后一次迭代: 加噪到 t_ri_prev (start_idx - 1)
                img = self._q_sample_respaced(img_out, t_ri_prev, respaced_schedule)
            else:
                # 其他迭代: 加噪回 t_ri (start_idx)
                img = self._q_sample_respaced(img_out, t_ri, respaced_schedule)

        # ========== 第二部分: 从 respaced 索引 start_idx-1 去噪到 0 ==========
        final_indices = list(range(start_idx - 1, -1, -1))  # [start_idx-1, ..., 0]

        if verbose:
            from tqdm import tqdm
            final_indices = tqdm(final_indices, desc='Stage 2: Final Denoising')

        for ri in final_indices:
            orig_t = timestep_map[ri]
            t_cur_orig = torch.full((B,), orig_t, device=device, dtype=torch.long)
            t_ri_cur = torch.full((B,), ri, device=device, dtype=torch.long)
            t_ri_cur_prev = torch.full((B,), ri - 1, device=device, dtype=torch.long)

            if use_gradient_guidance:
                with torch.enable_grad():
                    img_grad = img.clone().detach().requires_grad_(True)

                    # UNet 预测噪声 (传入原始时间步)
                    e_t = self.apply_model_with_spade(img_grad, t_cur_orig, F_ana)

                    # 用 respaced schedule 计算 pred_x0
                    alpha_t = respaced_schedule['alphas_cumprod'][ri]
                    sqrt_alpha_t = alpha_t.sqrt()
                    sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
                    pred_x0 = (img_grad - sqrt_one_minus_alpha_t * e_t) / sqrt_alpha_t

                    det_loss = gradient_scale * torch.norm(pred_x0 * mask - z_condition * mask)
                    total_grad = torch.autograd.grad(det_loss, img_grad)[0]

                    img_out = pred_x0.detach() - total_grad
            else:
                with torch.no_grad():
                    e_t = self.apply_model_with_spade(img, t_cur_orig, F_ana)
                    alpha_t = respaced_schedule['alphas_cumprod'][ri]
                    sqrt_alpha_t = alpha_t.sqrt()
                    sqrt_one_minus_alpha_t = (1 - alpha_t).sqrt()
                    img_out = (img - sqrt_one_minus_alpha_t * e_t) / sqrt_alpha_t

            # 不做 mask 替换 (与 APT 对齐)

            # 重新加噪或输出 (使用 respaced schedule)
            if ri > 0:
                img = self._q_sample_respaced(img_out, t_ri_cur_prev, respaced_schedule)
            else:
                img = img_out

        return img

    @torch.no_grad()
    def inference_simple(
        self,
        x_sp,
        x_known_phases,
        known_phase_indices,
        target_phase_indices,
    ):
        """
        简化版推理接口

        Args:
            x_sp: (B, 1, H, W) 平扫图像
            x_known_phases: (B, N, H, W) 已知的增强期相图像 (不含SP)
            known_phase_indices: list[int], 已知增强期相索引 (如[1]表示AP)
            target_phase_indices: list[int], 目标期相索引 (如[2,3]表示VP,DP)

        Returns:
            同 inference_with_physics_prior
        """
        # 构建完整输入
        input_phase_indices = [0] + known_phase_indices
        x_input = torch.cat([x_sp, x_known_phases], dim=1)

        return self.inference_with_physics_prior(
            x_input=x_input,
            input_phase_indices=input_phase_indices,
            target_phase_indices=target_phase_indices,
        )
