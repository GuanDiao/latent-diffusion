"""
基于保存的PNG图像计算评估指标

使用方式:
    python scripts/compute_metrics_from_png.py \
        --generated_dir ./inference_results/fold0_SPAP_to_VPDP \
        --data_root . \
        --split_csv dataset_splits/fold_0_test.csv \
        --target_phases 2 3 \
        --output_csv ./inference_results/fold0_SPAP_to_VPDP/metrics_from_png.csv
"""

import argparse
import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from skimage.metrics import structural_similarity as ssim_func
from skimage.metrics import peak_signal_noise_ratio as psnr_func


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


def load_image_as_array(path, size=256):
    """加载图像为numpy数组，归一化到[0, 1]"""
    img = Image.open(path).convert('L')  # 转为灰度图
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    img_np = np.array(img, dtype=np.float32) / 255.0
    return img_np


def compute_metrics(gen_img, gt_img):
    """计算单张图像的评估指标"""
    # PSNR
    psnr_val = psnr_func(gt_img, gen_img, data_range=1.0)

    # SSIM
    ssim_val = ssim_func(gt_img, gen_img, data_range=1.0)

    # MAE
    mae_val = np.mean(np.abs(gen_img - gt_img))

    # MSE
    mse_val = np.mean((gen_img - gt_img) ** 2)

    return {
        'psnr': psnr_val,
        'ssim': ssim_val,
        'mae': mae_val,
        'mse': mse_val
    }


def main():
    parser = argparse.ArgumentParser(description='Compute metrics from saved PNG images')

    parser.add_argument('--generated_dir', type=str, required=True,
                        help='Directory containing generated PNG images')
    parser.add_argument('--data_root', type=str, default='.',
                        help='Data root directory (CSV paths are relative to this)')
    parser.add_argument('--split_csv', type=str, required=True,
                        help='Path to test split CSV file')
    parser.add_argument('--target_phases', type=int, nargs='+', required=True,
                        help='Target phase indices that were generated (e.g., 2 3 for VP DP)')
    parser.add_argument('--image_size', type=int, default=256,
                        help='Image size')
    parser.add_argument('--output_csv', type=str, default=None,
                        help='Output CSV path for metrics (default: generated_dir/metrics_from_png.csv)')

    args = parser.parse_args()

    # 设置输出路径
    if args.output_csv is None:
        args.output_csv = os.path.join(args.generated_dir, 'metrics_from_png.csv')

    # 加载测试集CSV
    df = pd.read_csv(args.split_csv)
    print(f"Loaded {len(df)} samples from {args.split_csv}")
    print(f"Target phases: {[PHASE_NAMES[i] for i in args.target_phases]}")

    all_metrics = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc='Computing metrics'):
        patient_id = str(row['patient_id'])
        slice_id = str(row['slice_id'])
        subject_name = f"{patient_id}_{slice_id}"

        for phase_idx in args.target_phases:
            phase_name = PHASE_NAMES[phase_idx]

            # 生成图像路径
            gen_path = os.path.join(args.generated_dir, f'{subject_name}_{phase_name}_generated.png')

            # 真实图像路径
            gt_rel_path = row[PHASE_PATH_COLS[phase_idx]]
            if not os.path.isabs(gt_rel_path):
                gt_path = os.path.join(args.data_root, gt_rel_path)
            else:
                gt_path = gt_rel_path

            # 检查文件是否存在
            if not os.path.exists(gen_path):
                print(f"Warning: Generated image not found: {gen_path}")
                continue
            if not os.path.exists(gt_path):
                print(f"Warning: Ground truth image not found: {gt_path}")
                continue

            # 加载图像
            gen_img = load_image_as_array(gen_path, args.image_size)
            gt_img = load_image_as_array(gt_path, args.image_size)

            # 计算指标
            metrics = compute_metrics(gen_img, gt_img)
            metrics['patient_id'] = patient_id
            metrics['slice_id'] = slice_id
            metrics['phase'] = phase_name

            all_metrics.append(metrics)

    # 保存结果
    if all_metrics:
        metrics_df = pd.DataFrame(all_metrics)
        metrics_df.to_csv(args.output_csv, index=False)

        # 打印汇总结果
        print("\n" + "="*60)
        print("Evaluation Results (from PNG):")
        print("="*60)

        # 按期相分组统计
        for phase_idx in args.target_phases:
            phase_name = PHASE_NAMES[phase_idx]
            phase_df = metrics_df[metrics_df['phase'] == phase_name]
            if len(phase_df) > 0:
                print(f"\n{phase_name} Phase ({len(phase_df)} samples):")
                print(f"  PSNR: {phase_df['psnr'].mean():.4f} ± {phase_df['psnr'].std():.4f}")
                print(f"  SSIM: {phase_df['ssim'].mean():.4f} ± {phase_df['ssim'].std():.4f}")
                print(f"  MAE:  {phase_df['mae'].mean():.4f} ± {phase_df['mae'].std():.4f}")
                print(f"  MSE:  {phase_df['mse'].mean():.6f} ± {phase_df['mse'].std():.6f}")

        # 总体统计
        print(f"\nOverall ({len(metrics_df)} samples):")
        print(f"  PSNR: {metrics_df['psnr'].mean():.4f} ± {metrics_df['psnr'].std():.4f}")
        print(f"  SSIM: {metrics_df['ssim'].mean():.4f} ± {metrics_df['ssim'].std():.4f}")
        print(f"  MAE:  {metrics_df['mae'].mean():.4f} ± {metrics_df['mae'].std():.4f}")
        print(f"  MSE:  {metrics_df['mse'].mean():.6f} ± {metrics_df['mse'].std():.6f}")

        print(f"\nMetrics saved to {args.output_csv}")
    else:
        print("No metrics computed. Check if generated images exist.")


if __name__ == '__main__':
    main()
