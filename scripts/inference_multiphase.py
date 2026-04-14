"""
多期相CT图像生成推理脚本

基于物理先验的两阶段扩散推理
从fold_X_test.csv加载测试数据

使用方式:
    python scripts/inference_multiphase.py \
        --config configs/latent-diffusion/multiphase-physics-prior.yaml \
        --ckpt logs/YOUR_CHECKPOINT/checkpoints/last.ckpt \
        --data_root . \
        --split_dir dataset_splits \
        --fold 0 \
        --output_dir ./results \
        --input_phases 0 1 \
        --target_phases 2 3

期相索引:
    0: SP (平扫期) - 必须存在
    1: AP (动脉期)
    2: VP (静脉期)
    3: DP (延迟期)
"""

import argparse
import os
import sys
import torch
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from omegaconf import OmegaConf
from torchvision.utils import save_image

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ldm.util import instantiate_from_config


# 期相名称映射
PHASE_NAMES = {
    0: 'SP',
    1: 'AP',
    2: 'VP',
    3: 'DP'
}

PHASE_PATH_COLS = {
    0: 'SP_path',
    1: 'AP_path',
    2: 'VP_path',
    3: 'DP_path'
}


def load_model(config_path, ckpt_path, device='cuda'):
    """加载模型"""
    print(f"Loading config from {config_path}")
    config = OmegaConf.load(config_path)

    print(f"Loading model from {ckpt_path}")
    model = instantiate_from_config(config.model)

    # 加载权重
    if ckpt_path and os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if 'state_dict' in sd:
            sd = sd['state_dict']
        model.load_state_dict(sd, strict=False)
        print(f"Loaded weights from {ckpt_path}")

    model = model.to(device)
    model.eval()

    return model


def load_image(path, data_root, size=256, normalize=True):
    """加载单张图像"""
    # 处理相对路径
    if not os.path.isabs(path):
        full_path = Path(data_root) / path
    else:
        full_path = Path(path)

    img = Image.open(full_path).convert('L')  # 灰度图

    # Resize
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)

    img = np.array(img, dtype=np.float32)

    # 归一化到[-1, 1]
    if normalize:
        img = img / 127.5 - 1.0
    else:
        img = img / 255.0

    return torch.from_numpy(img).unsqueeze(0)  # (1, H, W)


def _to_saveable(img):
    """将 [-1, 1] 范围的张量转换为 [0, 1] 用于保存，保留绝对强度信息"""
    return (img.clamp(-1, 1) + 1) / 2


def save_results(output_dir, patient_id, slice_id, results, input_phases, target_phases):
    """保存推理结果"""
    os.makedirs(output_dir, exist_ok=True)

    subject_name = f"{patient_id}_{slice_id}"

    # 保存生成的期相
    generated = results['generated']  # (1, M, H, W)
    for i, phase_idx in enumerate(target_phases):
        phase_name = PHASE_NAMES[phase_idx]
        img = generated[0, i:i+1]  # (1, H, W)
        save_path = os.path.join(output_dir, f'{subject_name}_{phase_name}_generated.png')
        save_image(_to_saveable(img), save_path)

    # 保存完整4期相
    all_phases = results['all_phases']  # (1, 4, H, W)
    for i in range(4):
        phase_name = PHASE_NAMES[i]
        img = all_phases[0, i:i+1]
        suffix = 'input' if i in input_phases else 'generated'
        save_path = os.path.join(output_dir, f'{subject_name}_{phase_name}_{suffix}.png')
        save_image(_to_saveable(img), save_path)

    # 保存4期相拼接图
    all_concat = all_phases[0]  # (4, H, W)
    save_path = os.path.join(output_dir, f'{subject_name}_all_phases.png')
    save_image(_to_saveable(all_concat.unsqueeze(1)), save_path, nrow=4)

    # 保存物理先验
    if 'physical_priors' in results and results['physical_priors']:
        for i, (prior, phase_idx) in enumerate(zip(results['physical_priors'], target_phases)):
            phase_name = PHASE_NAMES[phase_idx]
            save_path = os.path.join(output_dir, f'{subject_name}_{phase_name}_prior.png')
            save_image(_to_saveable(prior[0]), save_path)

    # 保存动力学参数图 (已在 [0, 1] 范围，无需转换)
    if 'hemo_params' in results:
        hemo = results['hemo_params'][0]  # (3, H, W)
        param_names = ['A', 'alpha', 'beta']
        for i, name in enumerate(param_names):
            save_path = os.path.join(output_dir, f'{subject_name}_hemo_{name}.png')
            save_image(hemo[i:i+1].clamp(0, 1), save_path)


def inference_single_sample(
    model,
    row,
    data_root,
    input_phases,
    target_phases,
    args,
    device='cuda'
):
    """对单个样本进行推理"""
    # 加载输入图像
    x_input_list = []
    for phase_idx in input_phases:
        path_col = PHASE_PATH_COLS[phase_idx]
        img_path = row[path_col]

        img = load_image(img_path, data_root, args.image_size)
        x_input_list.append(img)

    # 拼接输入: (1, N, H, W)
    x_input = torch.stack(x_input_list, dim=1)
    x_input = x_input.to(device)

    # 推理
    with torch.no_grad():
        results = model.inference_with_physics_prior(
            x_input=x_input,
            input_phase_indices=input_phases,
            target_phase_indices=target_phases,
            start_idx1=args.start_idx1,
            start_idx2=args.start_idx2,
            total_loop_num2=args.total_loop_num2,
            gradient_scale=args.gradient_scale,
            use_gradient_guidance=args.use_gradient_guidance,
            use_physics_prior_init=args.use_physics_prior_init,
            use_stage2_refinement=args.use_stage2_refinement,
            prior_guidance_scale=args.prior_guidance_scale,
            num_inference_steps=args.num_inference_steps,
            verbose=False,  # 单样本不打印详细信息
        )

    return results


def load_ground_truth(row, data_root, target_phases, image_size=256):
    """加载目标期相的真值图像用于评估"""
    gt_images = []
    for phase_idx in target_phases:
        path_col = PHASE_PATH_COLS[phase_idx]
        img_path = row[path_col]
        img = load_image(img_path, data_root, image_size)
        gt_images.append(img)

    return torch.stack(gt_images, dim=1)  # (1, M, H, W)


def compute_metrics_single_phase(gen, gt):
    """
    计算单期相评估指标

    Args:
        gen: (H, W) tensor, 值域 [0, 1]
        gt:  (H, W) tensor, 值域 [0, 1]
    Returns:
        dict with psnr, mae, mse, ssim
    """
    from skimage.metrics import structural_similarity as ssim_func

    mse = torch.mean((gen - gt) ** 2)
    psnr = 10 * torch.log10(1.0 / (mse + 1e-10))
    mae = torch.mean(torch.abs(gen - gt))

    gen_np = gen.cpu().numpy()
    gt_np = gt.cpu().numpy()
    ssim_value = ssim_func(gt_np, gen_np, data_range=1.0)

    return {
        'psnr': psnr.item(),
        'mae': mae.item(),
        'mse': mse.item(),
        'ssim': float(ssim_value),
    }


def compute_metrics(generated, ground_truth, target_phases=None):
    """
    计算评估指标 — 逐期相计算并汇总

    Args:
        generated:     (1, M, H, W) tensor, 值域 [-1, 1]
        ground_truth:  (1, M, H, W) tensor, 值域 [-1, 1]
        target_phases: list of int, 对应期相索引 (用于命名)
    Returns:
        dict: 包含逐期相指标和全局平均指标
    """
    gen = (generated.clamp(-1, 1) + 1) / 2   # -> [0, 1]
    gt = (ground_truth.clamp(-1, 1) + 1) / 2

    M = gen.shape[1]  # 目标期相数量
    results = {}
    psnr_list, mae_list, mse_list, ssim_list = [], [], [], []

    for i in range(M):
        phase_metrics = compute_metrics_single_phase(gen[0, i], gt[0, i])

        # 期相名后缀
        if target_phases is not None and i < len(target_phases):
            suffix = PHASE_NAMES.get(target_phases[i], str(target_phases[i]))
        else:
            suffix = str(i)

        for k, v in phase_metrics.items():
            results[f'{k}_{suffix}'] = v

        psnr_list.append(phase_metrics['psnr'])
        mae_list.append(phase_metrics['mae'])
        mse_list.append(phase_metrics['mse'])
        ssim_list.append(phase_metrics['ssim'])

    # 全局平均
    results['psnr'] = float(np.mean(psnr_list))
    results['mae'] = float(np.mean(mae_list))
    results['mse'] = float(np.mean(mse_list))
    results['ssim'] = float(np.mean(ssim_list))

    return results


def main():
    parser = argparse.ArgumentParser(description='Multi-phase CT Image Generation Inference')

    # 模型参数
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('--ckpt', type=str, required=True,
                        help='Path to checkpoint')

    # 数据参数
    parser.add_argument('--data_root', type=str, default='.',
                        help='Data root directory (CSV paths are relative to this)')
    parser.add_argument('--split_dir', type=str, default='dataset_splits',
                        help='Directory containing fold CSV files')
    parser.add_argument('--fold', type=int, default=0,
                        help='Fold number for test data')
    parser.add_argument('--output_dir', type=str, default='./inference_results',
                        help='Directory to save results')
    parser.add_argument('--image_size', type=int, default=256,
                        help='Image size')

    # 期相参数
    parser.add_argument('--input_phases', type=int, nargs='+', required=True,
                        help='Input phase indices (0=SP, 1=AP, 2=VP, 3=DP). SP(0) must be included.')
    parser.add_argument('--target_phases', type=int, nargs='+', required=True,
                        help='Target phase indices to generate')

    # 推理参数
    parser.add_argument('--start_idx1', type=int, default=20,
                        help='Stage 1 start timestep index')
    parser.add_argument('--start_idx2', type=int, default=2,
                        help='Stage 2 start timestep index')
    parser.add_argument('--total_loop_num2', type=int, default=50,
                        help='Stage 2 total loop number')
    parser.add_argument('--gradient_scale', type=float, default=20.0,
                        help='Gradient guidance scale')
    parser.add_argument('--no_gradient_guidance', dest='use_gradient_guidance',
                        action='store_false', default=True,
                        help='Disable gradient guidance (enabled by default)')

    # 新增控制参数
    parser.add_argument('--no_physics_prior_init', dest='use_physics_prior_init',
                        action='store_false', default=True,
                        help='Do NOT use physics prior, use pure noise instead (enabled by default)')
    parser.add_argument('--no_stage2_refinement', dest='use_stage2_refinement',
                        action='store_false', default=True,
                        help='Skip stage 2 refinement (enabled by default)')
    parser.add_argument('--num_inference_steps', type=int, default=50,
                        help='Number of respaced inference timesteps (APT uses 50)')
    parser.add_argument('--prior_guidance_scale', type=float, default=0.0,
                        help='Physics prior guidance scale. >0 enables per-step prior guidance '
                             'on target channels (recommended: 1.0-10.0)')

    # 评估参数
    parser.add_argument('--compute_metrics', action='store_true',
                        help='Compute evaluation metrics against ground truth')

    # 其他参数
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--verbose', action='store_true',
                        help='Print verbose output')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to process (for debugging)')
    parser.add_argument('--use_train_set', action='store_true',
                        help='Use training set instead of test set (for overfitting diagnosis)')

    args = parser.parse_args()

    # 控制参数已通过 dest 直接映射，无需额外处理

    # 验证输入
    assert 0 in args.input_phases, "SP (index 0) must be in input phases"
    all_phases = sorted(set(args.input_phases + args.target_phases))
    assert all_phases == [0, 1, 2, 3], "Input + target phases must cover all 4 phases"

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Inference settings:")
    print(f"  - use_physics_prior_init: {args.use_physics_prior_init}")
    print(f"  - use_stage2_refinement: {args.use_stage2_refinement}")

    # 加载模型
    model = load_model(args.config, args.ckpt, device)

    # 加载数据CSV (训练集或测试集)
    if args.use_train_set:
        data_csv = os.path.join(args.split_dir, f"fold_{args.fold}_train.csv")
        split_name = "train"
    else:
        data_csv = os.path.join(args.split_dir, f"fold_{args.fold}_test.csv")
        split_name = "test"

    if not os.path.exists(data_csv):
        print(f"Error: CSV not found: {data_csv}")
        return

    df = pd.read_csv(data_csv)
    print(f"Loaded {len(df)} {split_name} samples from {data_csv}")

    # 限制样本数量（调试用）
    if args.max_samples is not None:
        df = df.head(args.max_samples)
        print(f"Limited to {len(df)} samples")

    # 创建输出目录
    input_str = ''.join([PHASE_NAMES[i] for i in args.input_phases])
    target_str = ''.join([PHASE_NAMES[i] for i in args.target_phases])
    output_subdir = f'fold{args.fold}_{split_name}_{input_str}_to_{target_str}'
    output_dir = os.path.join(args.output_dir, output_subdir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Input phases: {[PHASE_NAMES[i] for i in args.input_phases]}")
    print(f"Target phases: {[PHASE_NAMES[i] for i in args.target_phases]}")
    print(f"Data split: {split_name}")
    print(f"Output directory: {output_dir}")

    # 评估指标收集
    all_metrics = []

    # 推理
    for idx, row in tqdm(df.iterrows(), total=len(df), desc='Processing samples'):
        try:
            patient_id = row['patient_id']
            slice_id = row['slice_id']

            # 推理
            results = inference_single_sample(
                model=model,
                row=row,
                data_root=args.data_root,
                input_phases=args.input_phases,
                target_phases=args.target_phases,
                args=args,
                device=device,
            )

            # 保存结果
            save_results(output_dir, patient_id, slice_id, results,
                        args.input_phases, args.target_phases)

            # 计算评估指标
            if args.compute_metrics:
                gt = load_ground_truth(row, args.data_root, args.target_phases, args.image_size)
                gt = gt.to(device)

                metrics = compute_metrics(results['generated'], gt,
                                         target_phases=args.target_phases)
                metrics['patient_id'] = patient_id
                metrics['slice_id'] = slice_id
                all_metrics.append(metrics)

        except Exception as e:
            print(f"Error processing {row.get('patient_id', idx)}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()
            continue

    # 保存评估结果
    if args.compute_metrics and all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        metrics_path = os.path.join(output_dir, 'metrics.csv')
        metrics_df.to_csv(metrics_path, index=False)

        # 打印平均指标
        print("\n" + "="*50)
        print("Evaluation Results (mean):")
        print("="*50)
        print(f"PSNR: {metrics_df['psnr'].mean():.4f} +/- {metrics_df['psnr'].std():.4f}")
        print(f"SSIM: {metrics_df['ssim'].mean():.4f} +/- {metrics_df['ssim'].std():.4f}")
        print(f"MAE:  {metrics_df['mae'].mean():.4f} +/- {metrics_df['mae'].std():.4f}")
        print(f"MSE:  {metrics_df['mse'].mean():.6f} +/- {metrics_df['mse'].std():.6f}")

        # 打印逐期相指标
        for phase_idx in args.target_phases:
            pname = PHASE_NAMES[phase_idx]
            psnr_col = f'psnr_{pname}'
            ssim_col = f'ssim_{pname}'
            mae_col = f'mae_{pname}'
            if psnr_col in metrics_df.columns:
                print(f"  {pname}  PSNR: {metrics_df[psnr_col].mean():.4f} +/- {metrics_df[psnr_col].std():.4f}"
                      f"  SSIM: {metrics_df[ssim_col].mean():.4f} +/- {metrics_df[ssim_col].std():.4f}"
                      f"  MAE: {metrics_df[mae_col].mean():.4f} +/- {metrics_df[mae_col].std():.4f}")

        print(f"Metrics saved to {metrics_path}")

    print(f"\nInference completed. Results saved to {output_dir}")


if __name__ == '__main__':
    main()
