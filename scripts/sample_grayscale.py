"""
Sampling script for grayscale latent diffusion model.
Generates images using trained model checkpoint.
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from PIL import Image
from omegaconf import OmegaConf
from tqdm import tqdm

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler


def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:")
        print(m)
    if len(u) > 0 and verbose:
        print("unexpected keys:")
        print(u)
    model.cuda()
    model.eval()
    return model


def save_images(images, output_dir, prefix="sample"):
    """Save generated images to disk."""
    os.makedirs(output_dir, exist_ok=True)
    for i, img in enumerate(images):
        # Convert from [-1, 1] to [0, 255]
        img = ((img + 1.0) / 2.0 * 255).clamp(0, 255).cpu().numpy().astype(np.uint8)
        # Handle grayscale (1 channel)
        if img.shape[0] == 1:
            img = img[0]  # Remove channel dimension
            pil_img = Image.fromarray(img, mode='L')
        else:
            img = img.transpose(1, 2, 0)  # CHW -> HWC
            pil_img = Image.fromarray(img)

        save_path = os.path.join(output_dir, f"{prefix}_{i:04d}.png")
        pil_img.save(save_path)
        print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/latent-diffusion/grayscale-ldm-kl-8.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="logs/2026-01-12T10-53-12_grayscale-ldm-kl-8/checkpoints/last.ckpt",
        help="Path to checkpoint",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="outputs/samples",
        help="Output directory",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=16,
        help="Number of samples to generate",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for sampling",
    )
    parser.add_argument(
        "--ddim_steps",
        type=int,
        default=200,
        help="Number of DDIM sampling steps",
    )
    parser.add_argument(
        "--ddim_eta",
        type=float,
        default=0.0,
        help="DDIM eta (0 for deterministic)",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Guidance scale (1.0 for unconditional)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    args = parser.parse_args()

    # Set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Load config and model
    config = OmegaConf.load(args.config)
    model = load_model_from_config(config, args.ckpt)

    # Create DDIM sampler
    sampler = DDIMSampler(model)

    # Get latent shape
    latent_channels = model.channels  # 4
    latent_size = model.image_size    # 64
    shape = [latent_channels, latent_size, latent_size]

    print(f"\nGenerating {args.n_samples} samples...")
    print(f"Latent shape: {shape}")
    print(f"DDIM steps: {args.ddim_steps}")
    print(f"Output directory: {args.outdir}")

    all_samples = []
    n_batches = (args.n_samples + args.batch_size - 1) // args.batch_size

    with torch.no_grad():
        for batch_idx in tqdm(range(n_batches), desc="Sampling"):
            # Calculate actual batch size for last batch
            current_batch_size = min(args.batch_size, args.n_samples - batch_idx * args.batch_size)

            # Sample latents using DDIM
            samples_ddim, _ = sampler.sample(
                S=args.ddim_steps,
                conditioning=None,
                batch_size=current_batch_size,
                shape=shape,
                verbose=False,
                unconditional_guidance_scale=args.scale,
                unconditional_conditioning=None,
                eta=args.ddim_eta,
            )

            # Decode latents to images
            x_samples = model.decode_first_stage(samples_ddim)
            all_samples.append(x_samples)

    # Concatenate all samples
    all_samples = torch.cat(all_samples, dim=0)

    # Save images
    save_images(all_samples, args.outdir)

    print(f"\nDone! Generated {len(all_samples)} images in {args.outdir}")


if __name__ == "__main__":
    main()
