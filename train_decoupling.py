"""
仅训练 Query-Driven Transformer 特征解耦分支

只训练以下模块 (不训练去噪UNet):
  1. FeatureDecouplingTransformer  — 特征解耦
  2. HemodynamicDecoder            — 动力学参数预测 (A, α, β)
  3. AnatomicalDecoder             — SP 图像重构

训练损失:
  L = λ_hemo × L_hemo + λ_anat × L_anat
  - L_hemo: Masked MSE + Masked L1 (参考 hemodynamics_prediction)
  - L_anat: L1 + LPIPS 感知损失

训练日志 (保存图像):
  - sp_gt:             真实 SP 图像
  - sp_reconstruction:  解剖分支重构的 SP 图像
  - physical_priors:    基于双指数模型计算的物理先验 [SP, AP_prior, VP_prior, DP_prior]
  - hemo_gt_vis:        真实动力学参数图 [A, α, β] (如果有)
  - hemo_pred_vis:      预测动力学参数图 [A, α, β]

用法:
  python train_decoupling.py --config configs/latent-diffusion/multiphase-physics-prior.yaml --gpus 0

  # 指定学习率和epoch
  python train_decoupling.py --config configs/latent-diffusion/multiphase-physics-prior.yaml --gpus 0 --lr 2e-4 --max_epochs 200

  # 从checkpoint恢复训练
  python train_decoupling.py --config configs/latent-diffusion/multiphase-physics-prior.yaml --gpus 0 --resume logs/decoupling_xxx/checkpoints/last.ckpt
"""

import argparse
import os
import sys
import datetime
import time
import numpy as np

import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from PIL import Image
from omegaconf import OmegaConf
from tqdm import tqdm

from ldm.util import instantiate_from_config
from ldm.modules.decoupling import (
    FeatureDecouplingTransformer,
    HemodynamicDecoder,
    AnatomicalDecoder,
)


# =====================================================================
#  辅助函数
# =====================================================================

def load_vae(config, device):
    """加载预训练 VAE (冻结权重)"""
    vae = instantiate_from_config(config)
    vae = vae.to(device).eval()
    for p in vae.parameters():
        p.requires_grad = False
    print(f"VAE loaded and frozen. Params: {sum(p.numel() for p in vae.parameters()):,}")
    return vae


@torch.no_grad()
def encode_phase(vae, x_phase, scale_factor=1.0):
    """
    编码单期相图像
    Args:
        vae: AutoencoderKL
        x_phase: (B, 1, H, W) 归一化到 [-1, 1]
        scale_factor: latent scaling
    Returns:
        z: (B, C, h, w)
    """
    posterior = vae.encode(x_phase)
    if hasattr(posterior, 'sample'):
        z = posterior.sample()
    else:
        z = posterior
    return z * scale_factor


@torch.no_grad()
def decode_latent(vae, z, scale_factor=1.0):
    """VAE 解码"""
    return vae.decode(z / scale_factor)


def save_image_grid(tensor, path, nrow=4, rescale=True):
    """
    将 (N, 1, H, W) 或 (N, C, H, W) tensor 保存为图像网格
    假设输入 range [-1, 1]
    """
    grid = torchvision.utils.make_grid(tensor, nrow=nrow)
    if rescale:
        grid = (grid + 1.0) / 2.0  # [-1,1] → [0,1]
    grid = grid.clamp(0, 1)
    grid = grid.permute(1, 2, 0).cpu().numpy()
    grid = (grid * 255).astype(np.uint8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if grid.shape[2] == 1:
        Image.fromarray(grid[:, :, 0], mode='L').save(path)
    else:
        Image.fromarray(grid).save(path)


# =====================================================================
#  参数范围 & 归一化
# =====================================================================

PARAM_RANGES = [(0, 500), (0, 0.5), (0, 0.5)]  # A, α, β


def save_hemo_param_figure(hemo_norm, path, title_prefix="Pred", max_N=4, mask=None):
    """
    以彩色图保存动力学参数图，参考 png_aif_fitting_v2.py 格式

    hemo_norm: (B, 3, H, W)  [0, 1] 归一化后的参数
    path: 保存路径
    title_prefix: 标题前缀 ("Pred" / "GT")
    max_N: 最多显示的样本数
    mask: (B, 1, H, W) 可选, 组织掩码
    """
    hemo = hemo_norm.detach().cpu().numpy()  # (B, 3, H, W)
    N = min(hemo.shape[0], max_N)

    # 参数名称、色彩映射、值域 (与 png_aif_fitting_v2.py 一致)
    param_names = ['A (Amplitude)', r'$\alpha$ (Slow decay)', r'$\beta$ (Fast decay)']
    cmaps = ['YlOrRd', 'viridis', 'plasma']
    # 显示时反归一化到原始物理值
    ranges = PARAM_RANGES  # [(0,500), (0,0.5), (0,0.5)]

    fig, axes = plt.subplots(N, 3, figsize=(12, 3.5 * N))
    if N == 1:
        axes = axes[np.newaxis, :]  # 保证 2D 索引

    for row in range(N):
        for col in range(3):
            ax = axes[row, col]
            lo, hi = ranges[col]
            # 反归一化到原始物理值进行显示
            data_raw = hemo[row, col] * (hi - lo) + lo  # (H, W)

            # 如果有 mask，背景设为 nan (透明)
            if mask is not None:
                m = mask[row, 0].detach().cpu().numpy()  # (H, W)
                data_raw = np.where(m > 0.5, data_raw, np.nan)

            if col == 0:  # A: 用 95 百分位数截断防止极端值
                valid = data_raw[~np.isnan(data_raw)] if np.any(~np.isnan(data_raw)) else [0]
                vmax = np.percentile(valid, 95) if len(valid) > 0 else hi
                vmin = 0
                im = ax.imshow(data_raw, cmap=cmaps[col], vmin=vmin, vmax=vmax)
            else:  # α, β: 显示完整范围 [0, 0.5]
                im = ax.imshow(data_raw, cmap=cmaps[col], vmin=lo, vmax=hi)

            ax.set_title(f'{title_prefix}: {param_names[col]}', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle(f'{title_prefix} Hemodynamic Parameters', fontsize=13, weight='bold', y=1.0)
    plt.tight_layout()

    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def normalize_hemo(params):
    """(B,3,H,W) raw → [0,1]"""
    out = params.clone()
    for i, (lo, hi) in enumerate(PARAM_RANGES):
        out[:, i] = (params[:, i] - lo) / (hi - lo + 1e-8)
        out[:, i] = out[:, i].clamp(0, 1)
    return out

def denormalize_hemo(params_norm):
    """(B,3,H,W) [0,1] → raw"""
    out = params_norm.clone()
    for i, (lo, hi) in enumerate(PARAM_RANGES):
        out[:, i] = params_norm[:, i] * (hi - lo) + lo
    return out


# =====================================================================
#  损失函数
# =====================================================================

def masked_hemo_loss(pred, gt, channel_weights=(1.0, 10.0, 10.0)):
    """
    Masked MSE + Masked L1, 参考 hemodynamics_prediction
    pred, gt: (B, 3, H, W) in [0, 1]
    """
    mask = (gt.sum(dim=1, keepdim=True) > 0).float()  # (B,1,H,W)
    total_mse = 0.0
    total_l1 = 0.0
    for c, w in enumerate(channel_weights):
        p = pred[:, c:c+1]
        g = gt[:, c:c+1]
        mse = ((p - g) ** 2 * mask).sum() / (mask.sum() + 1e-8)
        l1 = (torch.abs(p - g) * mask).sum() / (mask.sum() + 1e-8)
        total_mse += w * mse
        total_l1 += w * l1
    ws = sum(channel_weights)
    return total_mse / ws + 0.5 * total_l1 / ws


def background_reg_loss(pred, gt):
    """
    背景正则化: 在背景区域 (gt全通道为0) 强制预测参数趋近0

    防止模型在背景区域随意预测高值 (尤其是 A)
    pred: (B, 3, H, W) in [0, 1]
    gt:   (B, 3, H, W) in [0, 1]
    """
    bg_mask = (gt.sum(dim=1, keepdim=True) == 0).float()  # (B,1,H,W)
    if bg_mask.sum() < 1:
        return torch.tensor(0.0, device=pred.device)
    # 背景区域所有通道预测值的平方均值 → 强制趋近0
    bg_loss = (pred ** 2 * bg_mask).sum() / (bg_mask.sum() * 3 + 1e-8)
    return bg_loss


def physical_consistency_loss(hemo_pred, x_sp, x_phases, scan_times=None):
    """
    物理一致性损失: 用预测参数计算增强期相，与真实增强期相对比

    这比直接监督参数值更有效:
    - 参数空间中 α≈0, β≈0 的梯度消失问题在图像空间中不存在
    - 直接约束了 "参数 → 图像" 这条通路的正确性

    hemo_pred:  (B, 3, H, W) [0,1] 归一化参数
    x_sp:       (B, 1, H, W) [-1,1] SP图像
    x_phases:   (B, 4, H, W) [-1,1] 全部4期相图像 (SP, AP, VP, DP)
    scan_times: (B, 4) 各期相扫描时间; None时使用默认时间
    """
    raw = denormalize_hemo(hemo_pred)
    A     = raw[:, 0:1]
    alpha = raw[:, 1:2]
    beta  = raw[:, 2:3]

    sp_pixel = (x_sp + 1.0) * 127.5  # [0, 255]

    default_times = {1: 37, 2: 64, 3: 180}
    total_loss = 0.0
    n = 0

    for phase_idx in [1, 2, 3]:  # AP, VP, DP
        if scan_times is not None:
            t = scan_times[:, phase_idx].view(-1, 1, 1, 1)  # (B,1,1,1)
        else:
            t = default_times[phase_idx]

        # 双指数模型计算增强
        enhancement = A * (torch.exp(-alpha * t) - torch.exp(-beta * t))
        pred_pixel = sp_pixel + enhancement
        pred_img = pred_pixel / 127.5 - 1.0  # → [-1,1]
        pred_img = pred_img.clamp(-1, 1)

        gt_img = x_phases[:, phase_idx:phase_idx+1]  # (B,1,H,W)

        # 只在组织区域计算 (SP非零的区域)
        tissue_mask = (x_sp > -0.95).float()  # 排除背景
        loss = (torch.abs(pred_img - gt_img) * tissue_mask).sum() / (tissue_mask.sum() + 1e-8)
        total_loss += loss
        n += 1

    return total_loss / max(n, 1)


def anat_loss_fn(recon, gt, lpips_fn=None, lpips_weight=0.1):
    """
    解剖重构损失: L1 + LPIPS
    recon, gt: (B, 1, H, W) in [-1, 1]
    """
    loss = F.l1_loss(recon, gt)
    if lpips_fn is not None and lpips_weight > 0:
        r3 = recon.repeat(1, 3, 1, 1)
        g3 = gt.repeat(1, 3, 1, 1)
        loss = loss + lpips_weight * lpips_fn(r3, g3).mean()
    return loss


def feature_orthogonality_loss(F_dyn, F_ana):
    """
    特征正交损失: 强制 F_dyn 和 F_ana 编码不同的信息

    核心思路: 如果 F_dyn 和 F_ana 在空间上编码相似的信息，
    它们的空间相关矩阵会有很高的互相关性。
    通过惩罚互相关性，强制两个分支学习不同的特征。

    F_dyn: (B, C, H, W)
    F_ana: (B, C, H, W)
    Returns: scalar loss
    """
    B, C, H, W = F_dyn.shape
    # Flatten spatial: (B, C, HW)
    f_dyn = F_dyn.reshape(B, C, -1)
    f_ana = F_ana.reshape(B, C, -1)

    # 对每个通道做 L2 归一化
    f_dyn = F.normalize(f_dyn, dim=2)  # (B, C, HW)
    f_ana = F.normalize(f_ana, dim=2)  # (B, C, HW)

    # 计算通道间的互相关矩阵: (B, C, C)
    # corr[b,i,j] = <f_dyn[b,i,:], f_ana[b,j,:]>
    corr = torch.bmm(f_dyn, f_ana.transpose(1, 2))  # (B, C, C)

    # 最小化所有元素的平方和 (包括对角线和非对角线)
    loss = (corr ** 2).mean()
    return loss


# =====================================================================
#  物理先验计算
# =====================================================================

PHASE_TIMES = {0: 0, 1: 37, 2: 64, 3: 180}

def compute_physical_prior(hemo_norm, x_sp, target_time):
    """
    双指数模型: C(t) = A·(e^{-αt} - e^{-βt})
    P_prior = SP + C(t)

    hemo_norm: (B,3,H,W) [0,1] 归一化参数
    x_sp:      (B,1,H,W) [-1,1] SP 图像
    target_time: float, 秒
    Returns: (B,1,H,W) [-1,1]
    """
    raw = denormalize_hemo(hemo_norm)
    A     = raw[:, 0:1]
    alpha = raw[:, 1:2]
    beta  = raw[:, 2:3]

    sp_pixel = (x_sp + 1.0) * 127.5
    t = target_time
    enhancement = A * (torch.exp(-alpha * t) - torch.exp(-beta * t))
    prior = sp_pixel + enhancement
    prior = prior / 127.5 - 1.0
    return prior.clamp(-1, 1)


# =====================================================================
#  可视化保存
# =====================================================================

def log_images(
    vae, transformer, hemo_decoder, anat_decoder, scale_factor,
    batch, device, save_dir, global_step, epoch, max_N=4,
):
    """
    生成并保存训练可视化图像:
      - sp_gt:             真实 SP
      - sp_reconstruction: 解剖分支重构 SP
      - physical_priors:   [SP, AP_prior, VP_prior, DP_prior] 水平拼接
      - hemo_gt_vis:       真实参数图 [A, α, β] (水平拼接)
      - hemo_pred_vis:     预测参数图 [A, α, β] (水平拼接)
    """
    transformer.eval()
    hemo_decoder.eval()
    anat_decoder.eval()

    x = batch['image'].to(device)
    if x.dim() == 4 and x.shape[-1] == 4:
        x = x.permute(0, 3, 1, 2)  # (B,4,H,W)

    N = min(x.shape[0], max_N)
    x = x[:N]

    x_sp = x[:, 0:1]  # (N,1,H,W)

    # --- 编码 ---
    z_list = []
    for i in range(4):
        z_list.append(encode_phase(vae, x[:, i:i+1], scale_factor))

    # --- 随机选择期相 (为可视化固定使用 SP+AP) ---
    phase_indices = [0, 1]
    z_cond = [z_list[idx] for idx in phase_indices]

    # --- 解耦 ---
    F_dyn, F_ana = transformer(z_cond, phase_indices)

    # --- 解码 ---
    x_sp_recon = anat_decoder(F_ana)       # (N,1,256,256) [-1,1]
    hemo_pred  = hemo_decoder(F_dyn)       # (N,3,256,256) [0,1]

    # --- 物理先验 ---
    priors = [x_sp]
    for phase_idx in [1, 2, 3]:
        t = batch.get('scan_times', None)
        if t is not None:
            target_time = t[0, phase_idx].item()
        else:
            target_time = PHASE_TIMES[phase_idx]
        priors.append(compute_physical_prior(hemo_pred, x_sp, target_time))

    img_dir = os.path.join(save_dir, "images", "train")

    def _fname(key):
        return os.path.join(
            img_dir,
            f"{key}_gs-{global_step:06d}_e-{epoch:06d}.png"
        )

    # 保存 SP GT
    save_image_grid(x_sp, _fname("sp_gt"), nrow=N)

    # 保存 SP 重构
    save_image_grid(x_sp_recon, _fname("sp_reconstruction"), nrow=N)

    # 保存物理先验 (每个样本4张水平拼接)
    # priors: list of (N,1,H,W), 4 个
    prior_cat = torch.cat(priors, dim=3)  # (N,1,H,4W)
    save_image_grid(prior_cat, _fname("physical_priors"), nrow=1)

    # 保存预测参数图 (彩色图, 参考 png_aif_fitting_v2.py 格式)
    # 组织掩码: SP > -0.95 的区域
    tissue_mask = (x_sp > -0.95).float()  # (N,1,H,W)
    save_hemo_param_figure(
        hemo_pred, _fname("hemo_pred_vis"),
        title_prefix="Pred", max_N=N, mask=tissue_mask,
    )

    # 保存真实参数图 (如果有)
    hemo_gt_raw = batch.get('hemo_gt', None)
    if hemo_gt_raw is not None:
        hemo_gt_raw = hemo_gt_raw[:N].to(device)
        if hemo_gt_raw.dim() == 4 and hemo_gt_raw.shape[-1] == 3:
            hemo_gt_raw = hemo_gt_raw.permute(0, 3, 1, 2)
        # 数据加载时已归一化到 [0,1], 直接使用
        # GT 掩码: 参数全通道 > 0 的区域
        gt_mask = (hemo_gt_raw.sum(dim=1, keepdim=True) > 0).float()
        save_hemo_param_figure(
            hemo_gt_raw, _fname("hemo_gt_vis"),
            title_prefix="GT", max_N=N, mask=gt_mask,
        )

    # 保存真实4期相图像 (作为对比参考)
    x_all = []
    for i in range(4):
        x_all.append(x[:, i:i+1])
    gt_phases = torch.cat(x_all, dim=3)  # (N,1,H,4W)
    save_image_grid(gt_phases, _fname("gt_4phases"), nrow=1)

    transformer.train()
    hemo_decoder.train()
    anat_decoder.train()


# =====================================================================
#  计算 scale_factor
# =====================================================================

@torch.no_grad()
def compute_scale_factor(vae, dataloader, device, num_phases=4, max_batches=5):
    """根据训练数据计算 latent scale_factor (与 main.py 中 on_train_batch_start 相同)"""
    all_z = []
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        x = batch['image'].to(device)
        if x.dim() == 4 and x.shape[-1] == num_phases:
            x = x.permute(0, 3, 1, 2)
        for p in range(num_phases):
            posterior = vae.encode(x[:, p:p+1])
            z = posterior.sample() if hasattr(posterior, 'sample') else posterior
            all_z.append(z)
    all_z = torch.cat(all_z, dim=0)
    sf = 1.0 / all_z.flatten().std().item()
    print(f"Computed scale_factor = {sf:.6f}")
    return sf


# =====================================================================
#  训练主循环
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Train decoupling branch only")
    parser.add_argument("--config", type=str, required=True,
                        help="Path to multiphase-physics-prior.yaml")
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU id (e.g. '0')")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--max_epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Override batch size (default: from config)")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--log_every_n_steps", type=int, default=200,
                        help="Save images every N steps")
    parser.add_argument("--save_every_n_epochs", type=int, default=50,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="",
                        help="Resume from checkpoint path")
    parser.add_argument("--logdir", type=str, default="logs",
                        help="Log directory root")
    parser.add_argument("--name", type=str, default="",
                        help="Experiment name postfix")
    args = parser.parse_args()

    # --- seed ---
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # --- device ---
    gpu_id = int(args.gpus.split(",")[0])
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    print(f"Using device: {device}")

    # --- load config ---
    config = OmegaConf.load(args.config)
    model_cfg = config.model.params

    # --- log dir ---
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    name = f"decoupling_{now}"
    if args.name:
        name += f"_{args.name}"
    logdir = os.path.join(args.logdir, name)
    ckptdir = os.path.join(logdir, "checkpoints")
    os.makedirs(ckptdir, exist_ok=True)
    # 保存训练配置
    cfgdir = os.path.join(logdir, "configs")
    os.makedirs(cfgdir, exist_ok=True)
    OmegaConf.save(config, os.path.join(cfgdir, "config.yaml"))
    print(f"Logging to: {logdir}")

    # --- dataset ---
    batch_size = args.batch_size or config.data.params.batch_size
    data_cfg = config.data.params.train
    dataset = instantiate_from_config(data_cfg)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    print(f"Dataset: {len(dataset)} samples, batch_size={batch_size}")

    # --- VAE (frozen) ---
    vae = load_vae(model_cfg.first_stage_config, device)

    # --- scale_factor ---
    scale_factor = compute_scale_factor(vae, dataloader, device)

    # --- 解耦模块 ---
    transformer = instantiate_from_config(model_cfg.transformer_config).to(device)
    hemo_decoder = instantiate_from_config(model_cfg.hemo_decoder_config).to(device)
    anat_decoder = instantiate_from_config(model_cfg.anat_decoder_config).to(device)

    n_params_t = sum(p.numel() for p in transformer.parameters() if p.requires_grad)
    n_params_h = sum(p.numel() for p in hemo_decoder.parameters() if p.requires_grad)
    n_params_a = sum(p.numel() for p in anat_decoder.parameters() if p.requires_grad)
    print(f"Trainable params: Transformer={n_params_t:,}, HemoDecoder={n_params_h:,}, AnatDecoder={n_params_a:,}")
    print(f"Total trainable: {n_params_t + n_params_h + n_params_a:,}")

    # --- LPIPS ---
    lpips_fn = None
    lpips_weight = model_cfg.get("loss_anat_perceptual_weight", 0.1)
    try:
        from taming.modules.losses.lpips import LPIPS
        lpips_fn = LPIPS().eval().to(device)
        for p in lpips_fn.parameters():
            p.requires_grad = False
        print("LPIPS loss: enabled")
    except Exception as e:
        print(f"LPIPS unavailable ({e}), using L1 only for anatomical branch")

    # --- 损失权重 ---
    loss_hemo_w = model_cfg.get("loss_hemo_weight", 1.0)
    loss_anat_w = model_cfg.get("loss_anat_weight", 1.0)
    loss_phys_w = 2.0    # 物理一致性损失权重 (新增, 核心改进)
    loss_bg_w   = 0.5    # 背景正则化权重 (新增)
    loss_orth_w = 0.1    # 特征正交损失权重 (新增: 防止信息泄露)
    hemo_param_weights = tuple(model_cfg.get("hemo_param_weights", [1.0, 10.0, 10.0]))
    print(f"Loss weights: hemo={loss_hemo_w}, anat={loss_anat_w}, phys={loss_phys_w}, bg={loss_bg_w}, orth={loss_orth_w}")
    print(f"  hemo channel weights={hemo_param_weights}")

    # --- 优化器 ---
    trainable_params = (
        list(transformer.parameters()) +
        list(hemo_decoder.parameters()) +
        list(anat_decoder.parameters())
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)

    # # --- 学习率调度器: CosineAnnealing with warmup ---
    # total_steps = args.max_epochs * len(dataloader)
    # warmup_steps = min(1000, total_steps // 10)
    #
    # def lr_lambda(step):
    #     if step < warmup_steps:
    #         return step / max(warmup_steps, 1)
    #     progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    #     return 0.5 * (1 + np.cos(np.pi * progress))
    #
    # scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # --- Resume ---
    start_epoch = 0
    global_step = 0
    if args.resume and os.path.isfile(args.resume):
        print(f"Resuming from {args.resume}")
        ckpt = torch.load(args.resume, map_location=device)
        transformer.load_state_dict(ckpt['transformer'])
        hemo_decoder.load_state_dict(ckpt['hemo_decoder'])
        anat_decoder.load_state_dict(ckpt['anat_decoder'])
        optimizer.load_state_dict(ckpt['optimizer'])
        # scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt.get('epoch', 0) + 1
        global_step = ckpt.get('global_step', 0)
        print(f"  Resumed at epoch {start_epoch}, global_step {global_step}")

    # ====================== 训练循环 ======================
    print(f"\n{'='*60}")
    print(f"  Training decoupling branch: {args.max_epochs} epochs")
    print(f"  Log images every {args.log_every_n_steps} steps")
    print(f"  Save checkpoint every {args.save_every_n_epochs} epochs")
    print(f"{'='*60}\n")

    best_loss = float('inf')

    for epoch in range(start_epoch, args.max_epochs):
        transformer.train()
        hemo_decoder.train()
        anat_decoder.train()

        epoch_losses = {
            'total': 0, 'hemo': 0, 'anat': 0, 'phys': 0, 'bg': 0, 'orth': 0,
        }
        num_batches = 0
        t0 = time.time()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.max_epochs-1}")
        for batch_idx, batch in enumerate(pbar):
            x = batch['image'].to(device)
            if x.dim() == 4 and x.shape[-1] == 4:
                x = x.permute(0, 3, 1, 2)  # (B,4,H,W)

            B = x.shape[0]
            x_sp = x[:, 0:1]  # (B,1,H,W)

            # --- 编码所有期相 (VAE frozen, no_grad) ---
            with torch.no_grad():
                z_list = []
                for i in range(4):
                    z_list.append(encode_phase(vae, x[:, i:i+1], scale_factor))

            # --- 随机选择 SP + 1~2个增强期相 ---
            num_enh = np.random.randint(1, 3)  # 1 or 2
            enh = sorted(np.random.choice([1, 2, 3], num_enh, replace=False).tolist())
            phase_indices = [0] + enh
            z_cond = [z_list[idx] for idx in phase_indices]

            # --- Transformer 解耦 ---
            F_dyn, F_ana = transformer(z_cond, phase_indices)

            # --- 梯度平衡: 降低解剖分支对 Transformer 的梯度主导 ---
            # F_ana 用于解剖损失时降低梯度强度，给动力学分支更多学习空间
            # 注意: 仅对解剖分支的梯度缩放，不影响正向传播
            anat_grad_scale = 0.1  # 解剖分支梯度缩放因子
            F_ana_for_loss = F_ana * anat_grad_scale + F_ana.detach() * (1 - anat_grad_scale)

            # --- 动力学参数预测 ---
            hemo_pred = hemo_decoder(F_dyn)  # (B, 3, 256, 256) [0,1]

            # --- 特征正交损失: 强制 F_dyn 和 F_ana 编码不同信息 ---
            loss_orth = feature_orthogonality_loss(F_dyn, F_ana)

            # --- 动力学参数监督损失 ---
            hemo_gt_raw = batch.get('hemo_gt', None)
            if hemo_gt_raw is not None:
                hemo_gt_raw = hemo_gt_raw.to(device)
                if hemo_gt_raw.dim() == 4 and hemo_gt_raw.shape[-1] == 3:
                    hemo_gt_raw = hemo_gt_raw.permute(0, 3, 1, 2)
                # 数据加载时已归一化到 [0,1], 直接使用
                hemo_gt = hemo_gt_raw
                loss_hemo = masked_hemo_loss(hemo_pred, hemo_gt, hemo_param_weights)
                # 背景正则化
                loss_bg = background_reg_loss(hemo_pred, hemo_gt)
            else:
                hemo_gt = None
                loss_hemo = torch.tensor(0.0, device=device)
                loss_bg = torch.tensor(0.0, device=device)

            # --- 物理一致性损失: 预测参数 → 增强图像 vs 真实增强图像 ---
            scan_times = batch.get('scan_times', None)
            if scan_times is not None:
                scan_times = scan_times.to(device)
            loss_phys = physical_consistency_loss(hemo_pred, x_sp, x, scan_times)

            # --- 解剖损失 (使用梯度缩放的 F_ana) ---
            x_sp_recon = anat_decoder(F_ana_for_loss)
            loss_anat = anat_loss_fn(x_sp_recon, x_sp, lpips_fn, lpips_weight)

            # --- 总损失 ---
            loss = (loss_hemo_w * loss_hemo
                    + loss_anat_w * loss_anat
                    + loss_phys_w * loss_phys
                    + loss_bg_w * loss_bg
                    + loss_orth_w * loss_orth)

            optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            # scheduler.step()

            # --- 累积统计 ---
            epoch_losses['total'] += loss.item()
            epoch_losses['hemo'] += loss_hemo.item()
            epoch_losses['anat'] += loss_anat.item()
            epoch_losses['phys'] += loss_phys.item()
            epoch_losses['bg'] += loss_bg.item()
            epoch_losses['orth'] += loss_orth.item()
            num_batches += 1
            global_step += 1

            # --- 进度条 ---
            lr_now = optimizer.param_groups[0]['lr']
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                hemo=f"{loss_hemo.item():.4f}",
                phys=f"{loss_phys.item():.4f}",
                anat=f"{loss_anat.item():.4f}",
                orth=f"{loss_orth.item():.4f}",
                lr=f"{lr_now:.2e}",
            )

            # --- 保存可视化图像 ---
            if global_step % args.log_every_n_steps == 0:
                with torch.no_grad():
                    log_images(
                        vae, transformer, hemo_decoder, anat_decoder, scale_factor,
                        batch, device, logdir, global_step, epoch,
                    )
                print(f"  [Step {global_step}] Saved visualization images")

        # --- Epoch 统计 ---
        epoch_time = time.time() - t0
        avg_total = epoch_losses['total'] / max(num_batches, 1)
        avg_hemo  = epoch_losses['hemo']  / max(num_batches, 1)
        avg_anat  = epoch_losses['anat']  / max(num_batches, 1)
        avg_phys  = epoch_losses['phys']  / max(num_batches, 1)
        avg_bg    = epoch_losses['bg']    / max(num_batches, 1)
        avg_orth  = epoch_losses['orth']  / max(num_batches, 1)

        print(f"\nEpoch {epoch} | time={epoch_time:.1f}s | "
              f"loss={avg_total:.4f} | hemo={avg_hemo:.4f} | phys={avg_phys:.4f} | "
              f"anat={avg_anat:.4f} | bg={avg_bg:.4f} | orth={avg_orth:.4f} | "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        # --- 保存 checkpoint ---
        if (epoch + 1) % args.save_every_n_epochs == 0 or epoch == args.max_epochs - 1:
            ckpt_path = os.path.join(ckptdir, "last.ckpt")
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'transformer': transformer.state_dict(),
                'hemo_decoder': hemo_decoder.state_dict(),
                'anat_decoder': anat_decoder.state_dict(),
                'optimizer': optimizer.state_dict(),
                # 'scheduler': scheduler.state_dict(),
                'scale_factor': scale_factor,
                'config_path': args.config,
            }, ckpt_path)
            print(f"  Saved checkpoint → {ckpt_path}")

        # --- 最优模型 ---
        if avg_total < best_loss:
            best_loss = avg_total
            best_path = os.path.join(ckptdir, "best.ckpt")
            torch.save({
                'epoch': epoch,
                'global_step': global_step,
                'transformer': transformer.state_dict(),
                'hemo_decoder': hemo_decoder.state_dict(),
                'anat_decoder': anat_decoder.state_dict(),
                'scale_factor': scale_factor,
                'best_loss': best_loss,
            }, best_path)
            print(f"  New best loss={best_loss:.4f} → {best_path}")

    print(f"\nTraining finished. Best loss={best_loss:.4f}")
    print(f"Logs: {logdir}")


if __name__ == "__main__":
    main()
