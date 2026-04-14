import argparse, os, sys, datetime, glob, importlib, csv
import numpy as np
import time
import torch
import torchvision
import pytorch_lightning as pl

from packaging import version
from omegaconf import OmegaConf
from torch.utils.data import random_split, DataLoader, Dataset, Subset
from functools import partial
from PIL import Image

from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
try:
    from pytorch_lightning.utilities.distributed import rank_zero_only
    from pytorch_lightning.utilities import rank_zero_info
except ImportError:
    from pytorch_lightning.utilities.rank_zero import rank_zero_only, rank_zero_info

from ldm.data.base import Txt2ImgIterableBaseDataset
from ldm.util import instantiate_from_config


def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="postfix for logdir",
    )
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )
    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
             "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list(),
    )
    parser.add_argument(
        "-t",
        "--train",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="train",
    )
    parser.add_argument(
        "--no-test",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="disable test",
    )
    parser.add_argument(
        "-p",
        "--project",
        help="name of new or path to existing project"
    )
    parser.add_argument(
        "-d",
        "--debug",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="enable post-mortem debugging",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=23,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )
    parser.add_argument(
        "-l",
        "--logdir",
        type=str,
        default="logs",
        help="directory for logging dat shit",
    )
    parser.add_argument(
        "--scale_lr",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="scale base-lr by ngpu * batch_size * n_accumulate",
    )
    return parser


def nondefault_trainer_args(opt):
    # For PL 2.x, we don't use argparse args from Trainer
    return []


class WrappedDataset(Dataset):
    """Wraps an arbitrary object with __len__ and __getitem__ into a pytorch dataset"""

    def __init__(self, dataset):
        self.data = dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def worker_init_fn(_):
    worker_info = torch.utils.data.get_worker_info()

    dataset = worker_info.dataset
    worker_id = worker_info.id

    if isinstance(dataset, Txt2ImgIterableBaseDataset):
        split_size = dataset.num_records // worker_info.num_workers
        # reset num_records to the true number to retain reliable length information
        dataset.sample_ids = dataset.valid_ids[worker_id * split_size:(worker_id + 1) * split_size]
        current_id = np.random.choice(len(np.random.get_state()[1]), 1)
        return np.random.seed(np.random.get_state()[1][current_id] + worker_id)
    else:
        return np.random.seed(np.random.get_state()[1][0] + worker_id)


class DataModuleFromConfig(pl.LightningDataModule):
    def __init__(self, batch_size, train=None, validation=None, test=None, predict=None,
                 wrap=False, num_workers=None, shuffle_test_loader=False, use_worker_init_fn=False,
                 shuffle_val_dataloader=False):
        super().__init__()
        self.batch_size = batch_size
        self.dataset_configs = dict()
        self.num_workers = num_workers if num_workers is not None else batch_size * 2
        self.use_worker_init_fn = use_worker_init_fn
        if train is not None:
            self.dataset_configs["train"] = train
            self.train_dataloader = self._train_dataloader
        if validation is not None:
            self.dataset_configs["validation"] = validation
            self.val_dataloader = partial(self._val_dataloader, shuffle=shuffle_val_dataloader)
        if test is not None:
            self.dataset_configs["test"] = test
            self.test_dataloader = partial(self._test_dataloader, shuffle=shuffle_test_loader)
        if predict is not None:
            self.dataset_configs["predict"] = predict
            self.predict_dataloader = self._predict_dataloader
        self.wrap = wrap

    def prepare_data(self):
        for data_cfg in self.dataset_configs.values():
            instantiate_from_config(data_cfg)

    def setup(self, stage=None):
        self.datasets = dict(
            (k, instantiate_from_config(self.dataset_configs[k]))
            for k in self.dataset_configs)
        if self.wrap:
            for k in self.datasets:
                self.datasets[k] = WrappedDataset(self.datasets[k])

    def _train_dataloader(self):
        is_iterable_dataset = isinstance(self.datasets['train'], Txt2ImgIterableBaseDataset)
        if is_iterable_dataset or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["train"], batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=False if is_iterable_dataset else True,
                          worker_init_fn=init_fn)

    def _val_dataloader(self, shuffle=False):
        if isinstance(self.datasets['validation'], Txt2ImgIterableBaseDataset) or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["validation"],
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          worker_init_fn=init_fn,
                          shuffle=shuffle)

    def _test_dataloader(self, shuffle=False):
        is_iterable_dataset = isinstance(self.datasets['train'], Txt2ImgIterableBaseDataset)
        if is_iterable_dataset or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None

        # do not shuffle dataloader for iterable dataset
        shuffle = shuffle and (not is_iterable_dataset)

        return DataLoader(self.datasets["test"], batch_size=self.batch_size,
                          num_workers=self.num_workers, worker_init_fn=init_fn, shuffle=shuffle)

    def _predict_dataloader(self, shuffle=False):
        if isinstance(self.datasets['predict'], Txt2ImgIterableBaseDataset) or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["predict"], batch_size=self.batch_size,
                          num_workers=self.num_workers, worker_init_fn=init_fn)


class SetupCallback(Callback):
    def __init__(self, resume, now, logdir, ckptdir, cfgdir, config, lightning_config):
        super().__init__()
        self.resume = resume
        self.now = now
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.cfgdir = cfgdir
        self.config = config
        self.lightning_config = lightning_config

    def on_keyboard_interrupt(self, trainer, pl_module):
        if trainer.global_rank == 0:
            print("Summoning checkpoint.")
            ckpt_path = os.path.join(self.ckptdir, "last.ckpt")
            trainer.save_checkpoint(ckpt_path)

    def on_pretrain_routine_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            # Create logdirs and save configs
            os.makedirs(self.logdir, exist_ok=True)
            os.makedirs(self.ckptdir, exist_ok=True)
            os.makedirs(self.cfgdir, exist_ok=True)

            if "callbacks" in self.lightning_config:
                if 'metrics_over_trainsteps_checkpoint' in self.lightning_config['callbacks']:
                    os.makedirs(os.path.join(self.ckptdir, 'trainstep_checkpoints'), exist_ok=True)
            print("Project config")
            print(OmegaConf.to_yaml(self.config))
            OmegaConf.save(self.config,
                           os.path.join(self.cfgdir, "{}-project.yaml".format(self.now)))

            print("Lightning config")
            print(OmegaConf.to_yaml(self.lightning_config))
            OmegaConf.save(OmegaConf.create({"lightning": self.lightning_config}),
                           os.path.join(self.cfgdir, "{}-lightning.yaml".format(self.now)))

        else:
            # ModelCheckpoint callback created log directory --- remove it
            if not self.resume and os.path.exists(self.logdir):
                dst, name = os.path.split(self.logdir)
                dst = os.path.join(dst, "child_runs", name)
                os.makedirs(os.path.split(dst)[0], exist_ok=True)
                try:
                    os.rename(self.logdir, dst)
                except FileNotFoundError:
                    pass


class ImageLogger(Callback):
    def __init__(self, batch_frequency, max_images, clamp=True, increase_log_steps=True,
                 rescale=True, disabled=False, log_on_batch_idx=False, log_first_step=False,
                 log_images_kwargs=None):
        super().__init__()
        self.rescale = rescale
        self.batch_freq = batch_frequency
        self.max_images = max_images
        self.logger_log_images = {
            pl.loggers.TensorBoardLogger: self._tensorboard,
        }
        self.log_steps = [2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp
        self.disabled = disabled
        self.log_on_batch_idx = log_on_batch_idx
        self.log_images_kwargs = log_images_kwargs if log_images_kwargs else {}
        self.log_first_step = log_first_step

    @rank_zero_only
    def _tensorboard(self, pl_module, images, batch_idx, split):
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w

            tag = f"{split}/{k}"
            pl_module.logger.experiment.add_image(
                tag, grid,
                global_step=pl_module.global_step)

    @rank_zero_only
    def log_local(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "images", split)
        for k in images:
            grid = torchvision.utils.make_grid(images[k], nrow=4)
            if self.rescale:
                grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid * 255).astype(np.uint8)
            filename = "{}_gs-{:06}_e-{:06}_b-{:06}.png".format(
                k,
                global_step,
                current_epoch,
                batch_idx)
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            # Handle grayscale images (single channel)
            if len(grid.shape) == 2:
                Image.fromarray(grid, mode='L').save(path)
            else:
                Image.fromarray(grid).save(path)

    def log_img(self, pl_module, batch, batch_idx, split="train"):
        check_idx = batch_idx if self.log_on_batch_idx else pl_module.global_step
        if (self.check_frequency(check_idx) and  # batch_idx % self.batch_freq == 0
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split, **self.log_images_kwargs)

            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()
                    if self.clamp:
                        images[k] = torch.clamp(images[k], -1., 1.)

            self.log_local(pl_module.logger.save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            logger_log_images = self.logger_log_images.get(logger, lambda *args, **kwargs: None)
            logger_log_images(pl_module, images, pl_module.global_step, split)

            if is_train:
                pl_module.train()

    def check_frequency(self, check_idx):
        if ((check_idx % self.batch_freq) == 0 or (check_idx in self.log_steps)) and (
                check_idx > 0 or self.log_first_step):
            try:
                self.log_steps.pop(0)
            except IndexError as e:
                print(e)
                pass
            return True
        return False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.disabled and (pl_module.global_step > 0 or self.log_first_step):
            self.log_img(pl_module, batch, batch_idx, split="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.disabled and pl_module.global_step > 0:
            self.log_img(pl_module, batch, batch_idx, split="val")
        if hasattr(pl_module, 'calibrate_grad_norm'):
            if (pl_module.calibrate_grad_norm and batch_idx % 25 == 0) and batch_idx > 0:
                self.log_gradients(trainer, pl_module, batch_idx=batch_idx)


class CUDACallback(Callback):
    # see https://github.com/SeanNaren/minGPT/blob/master/mingpt/callback.py
    def on_train_epoch_start(self, trainer, pl_module):
        # Reset the memory use counter
        if torch.cuda.is_available() and trainer.strategy.root_device.type == "cuda":
            device = trainer.strategy.root_device
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        self.start_time = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        epoch_time = time.time() - self.start_time
        if torch.cuda.is_available() and trainer.strategy.root_device.type == "cuda":
            device = trainer.strategy.root_device
            torch.cuda.synchronize(device)
            max_memory = torch.cuda.max_memory_allocated(device) / 2 ** 20
            rank_zero_info(f"Average Epoch time: {epoch_time:.2f} seconds")
            rank_zero_info(f"Average Peak memory {max_memory:.2f}MiB")


class PeriodicCheckpoint(Callback):
    """每隔N个epoch保存一次last.ckpt"""
    def __init__(self, every_n_epochs=5, ckptdir=None):
        super().__init__()
        self.every_n_epochs = every_n_epochs
        self.ckptdir = ckptdir

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch
        # epoch从0开始，所以epoch+1是实际完成的epoch数
        if (epoch + 1) % self.every_n_epochs == 0:
            if trainer.global_rank == 0:
                ckpt_path = os.path.join(self.ckptdir, "last.ckpt")
                trainer.save_checkpoint(ckpt_path)
                rank_zero_info(f"Saved checkpoint at epoch {epoch + 1} to {ckpt_path}")


class ReconstructionMetricsLogger(Callback):
    """定期在训练集和测试集的固定子集上评估VAE重建质量。"""
    def __init__(self, every_n_steps=1000, n_samples=100, fold=0, size=256):
        super().__init__()
        self.every_n_steps = every_n_steps
        self.n_samples = n_samples
        self.fold = fold
        self.size = size
        self.train_subset = None
        self.test_subset = None
        self._setup_done = False

    def _setup_datasets(self):
        if self._setup_done:
            return

        from ldm.data.lsun import MultiPhaseCTDataset

        train_csv = f"dataset_splits/fold_{self.fold}_train.csv"
        test_csv = f"dataset_splits/fold_{self.fold}_test.csv"

        # 使用 flip_p=0.0 保证评估的确定性
        train_ds = MultiPhaseCTDataset(
            csv_file=train_csv, data_root=".", size=self.size, flip_p=0.0)
        test_ds = MultiPhaseCTDataset(
            csv_file=test_csv, data_root=".", size=self.size, flip_p=0.0)

        # 均匀采样固定子集
        n_train = min(self.n_samples, len(train_ds))
        n_test = min(self.n_samples, len(test_ds))
        train_indices = np.linspace(0, len(train_ds) - 1, n_train, dtype=int).tolist()
        test_indices = np.linspace(0, len(test_ds) - 1, n_test, dtype=int).tolist()

        self.train_subset = Subset(train_ds, train_indices)
        self.test_subset = Subset(test_ds, test_indices)
        self._setup_done = True
        rank_zero_info(f"ReconstructionMetricsLogger: {n_train} train + {n_test} test eval samples")

    @rank_zero_only
    @torch.no_grad()
    def _evaluate(self, pl_module, subset, device):
        from skimage.metrics import structural_similarity as ssim_func

        loader = DataLoader(subset, batch_size=16, shuffle=False, num_workers=0)

        psnr_list, ssim_list, mae_list = [], [], []
        for batch in loader:
            x = pl_module.get_input(batch, pl_module.image_key)
            x = x.to(device)
            xrec, _ = pl_module(x)
            xrec = xrec.clamp(-1, 1)

            # 转换到 [0, 1]
            x_01 = ((x + 1) / 2).cpu().numpy()
            r_01 = ((xrec + 1) / 2).cpu().numpy()

            for i in range(x_01.shape[0]):
                xi = x_01[i, 0]   # (H, W)
                ri = r_01[i, 0]
                mse_val = np.mean((xi - ri) ** 2)
                psnr_list.append(10 * np.log10(1.0 / (mse_val + 1e-10)))
                ssim_list.append(ssim_func(xi, ri, data_range=1.0))
                mae_list.append(np.mean(np.abs(xi - ri)))

        return {
            'psnr': float(np.mean(psnr_list)),
            'ssim': float(np.mean(ssim_list)),
            'mae':  float(np.mean(mae_list)),
        }

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = pl_module.global_step
        if step == 0 or step % self.every_n_steps != 0:
            return
        if trainer.global_rank != 0:
            return

        self._setup_datasets()

        was_training = pl_module.training
        pl_module.eval()

        device = pl_module.device
        train_m = self._evaluate(pl_module, self.train_subset, device)
        test_m  = self._evaluate(pl_module, self.test_subset, device)

        if was_training:
            pl_module.train()

        # 打印
        print(f"\n{'='*60}")
        print(f"[Step {step}] Reconstruction Metrics ({self.n_samples} samples):")
        print(f"  Train: PSNR={train_m['psnr']:.2f}  SSIM={train_m['ssim']:.4f}  MAE={train_m['mae']:.4f}")
        print(f"  Test:  PSNR={test_m['psnr']:.2f}  SSIM={test_m['ssim']:.4f}  MAE={test_m['mae']:.4f}")
        print(f"  Gap:   dPSNR={train_m['psnr'] - test_m['psnr']:.2f}")
        print(f"{'='*60}\n")

        # 记录到 TensorBoard
        for key in ['psnr', 'ssim', 'mae']:
            pl_module.log(f"metrics/train_{key}", train_m[key],
                          prog_bar=False, logger=True, on_step=True, on_epoch=False)
            pl_module.log(f"metrics/test_{key}", test_m[key],
                          prog_bar=False, logger=True, on_step=True, on_epoch=False)
        pl_module.log("metrics/psnr_gap", train_m['psnr'] - test_m['psnr'],
                      prog_bar=False, logger=True, on_step=True, on_epoch=False)


class DiffusionMetricsLogger(Callback):
    """定期在训练集和测试集上评估扩散模型生成缺失期相的质量。"""

    PHASE_NAMES = {0: 'SP', 1: 'AP', 2: 'VP', 3: 'DP'}
    PHASE_COLS  = {0: 'SP_path', 1: 'AP_path', 2: 'VP_path', 3: 'DP_path'}

    def __init__(self, every_n_steps=5000, n_samples=100, fold=0,
                 input_phases=None, target_phases=None,
                 image_size=256, num_inference_steps=50,
                 start_idx1=20, use_stage2=False,
                 gradient_scale=20.0, use_gradient_guidance=True,
                 use_physics_prior_init=True):
        """
        Args:
            every_n_steps: 每隔多少步评估一次
            n_samples: 训练集/测试集各取多少个切片
            input_phases: 输入期相索引列表, 默认 [0, 1] (SP+AP)
            target_phases: 目标期相索引列表, 默认 [2, 3] (VP+DP)
            use_stage2: 是否使用第二阶段精炼 (False更快, 适合训练中监控)
        """
        super().__init__()
        self.every_n_steps = every_n_steps
        self.n_samples = n_samples
        self.fold = fold
        self.input_phases = list(input_phases) if input_phases else [0, 1]
        self.target_phases = list(target_phases) if target_phases else [2, 3]
        self.image_size = image_size
        self.num_inference_steps = num_inference_steps
        self.start_idx1 = start_idx1
        self.use_stage2 = use_stage2
        self.gradient_scale = gradient_scale
        self.use_gradient_guidance = use_gradient_guidance
        self.use_physics_prior_init = use_physics_prior_init
        self.train_df = None
        self.test_df = None
        self._setup_done = False
        self._error_count = 0

    def _setup_data(self):
        if self._setup_done:
            return
        import pandas as pd

        train_csv = f"dataset_splits/fold_{self.fold}_train.csv"
        test_csv  = f"dataset_splits/fold_{self.fold}_test.csv"
        train_df = pd.read_csv(train_csv)
        test_df  = pd.read_csv(test_csv)

        n_train = min(self.n_samples, len(train_df))
        n_test  = min(self.n_samples, len(test_df))
        train_idx = np.linspace(0, len(train_df) - 1, n_train, dtype=int)
        test_idx  = np.linspace(0, len(test_df) - 1, n_test, dtype=int)

        self.train_df = train_df.iloc[train_idx].reset_index(drop=True)
        self.test_df  = test_df.iloc[test_idx].reset_index(drop=True)
        self._setup_done = True
        rank_zero_info(f"DiffusionMetricsLogger: {n_train} train + {n_test} test slices, "
                       f"{'→'.join([self.PHASE_NAMES[p] for p in self.input_phases])}"
                       f" → {'→'.join([self.PHASE_NAMES[p] for p in self.target_phases])}")

    @staticmethod
    def _load_phase_image(path, size=256):
        """加载单张期相图像, 返回 (1, H, W) tensor, 值域 [-1, 1]"""
        img = Image.open(path).convert('L')
        if img.size != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 127.5 - 1.0
        return torch.from_numpy(arr).unsqueeze(0)

    @torch.no_grad()
    def _evaluate(self, pl_module, df, device):
        from skimage.metrics import structural_similarity as ssim_func

        phase_psnr = {p: [] for p in self.target_phases}
        phase_ssim = {p: [] for p in self.target_phases}
        phase_mae  = {p: [] for p in self.target_phases}

        for _, row in df.iterrows():
            try:
                # 加载输入期相
                x_list = []
                for pi in self.input_phases:
                    x_list.append(self._load_phase_image(
                        row[self.PHASE_COLS[pi]], self.image_size))
                x_input = torch.stack(x_list, dim=1).to(device)  # (1, N, H, W)

                # 加载目标期相真值
                gt_list = []
                for pi in self.target_phases:
                    gt_list.append(self._load_phase_image(
                        row[self.PHASE_COLS[pi]], self.image_size))
                gt = torch.stack(gt_list, dim=1).to(device)  # (1, M, H, W)

                # 推理
                results = pl_module.inference_with_physics_prior(
                    x_input=x_input,
                    input_phase_indices=self.input_phases,
                    target_phase_indices=self.target_phases,
                    start_idx1=self.start_idx1,
                    use_stage2_refinement=self.use_stage2,
                    num_inference_steps=self.num_inference_steps,
                    gradient_scale=self.gradient_scale,
                    use_gradient_guidance=self.use_gradient_guidance,
                    use_physics_prior_init=self.use_physics_prior_init,
                    verbose=False,
                )

                gen = results['generated'].clamp(-1, 1)  # (1, M, H, W)
                gen_01 = ((gen + 1) / 2).cpu().numpy()
                gt_01  = ((gt + 1) / 2).cpu().numpy()

                for i, pi in enumerate(self.target_phases):
                    gi, ti = gen_01[0, i], gt_01[0, i]
                    mse_val = np.mean((gi - ti) ** 2)
                    phase_psnr[pi].append(10 * np.log10(1.0 / (mse_val + 1e-10)))
                    phase_ssim[pi].append(ssim_func(ti, gi, data_range=1.0))
                    phase_mae[pi].append(np.mean(np.abs(gi - ti)))

            except Exception as e:
                self._error_count += 1
                if self._error_count <= 3:
                    print(f"[DiffusionMetricsLogger] Error: {e}")
                continue

        # 汇总
        all_psnr = [v for lst in phase_psnr.values() for v in lst]
        all_ssim = [v for lst in phase_ssim.values() for v in lst]
        all_mae  = [v for lst in phase_mae.values() for v in lst]

        result = {
            'psnr': float(np.mean(all_psnr)) if all_psnr else 0,
            'ssim': float(np.mean(all_ssim)) if all_ssim else 0,
            'mae':  float(np.mean(all_mae))  if all_mae  else 0,
        }
        for pi in self.target_phases:
            pn = self.PHASE_NAMES[pi]
            result[f'psnr_{pn}'] = float(np.mean(phase_psnr[pi])) if phase_psnr[pi] else 0
            result[f'ssim_{pn}'] = float(np.mean(phase_ssim[pi])) if phase_ssim[pi] else 0
        return result

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = pl_module.global_step
        if step == 0 or step % self.every_n_steps != 0:
            return
        if trainer.global_rank != 0:
            return

        self._setup_data()

        was_training = pl_module.training
        pl_module.eval()
        device = pl_module.device

        # 使用 EMA 权重评估 (如果有)
        use_ema = hasattr(pl_module, 'use_ema') and pl_module.use_ema
        if use_ema:
            with pl_module.ema_scope("Metrics"):
                train_m = self._evaluate(pl_module, self.train_df, device)
                test_m  = self._evaluate(pl_module, self.test_df, device)
        else:
            train_m = self._evaluate(pl_module, self.train_df, device)
            test_m  = self._evaluate(pl_module, self.test_df, device)

        if was_training:
            pl_module.train()

        # 打印
        target_str = '+'.join([self.PHASE_NAMES[p] for p in self.target_phases])
        print(f"\n{'='*70}")
        print(f"[Step {step}] Generation Metrics — {target_str} ({self.n_samples} slices):")
        print(f"  Train: PSNR={train_m['psnr']:.2f}  SSIM={train_m['ssim']:.4f}  MAE={train_m['mae']:.4f}")
        print(f"  Test:  PSNR={test_m['psnr']:.2f}  SSIM={test_m['ssim']:.4f}  MAE={test_m['mae']:.4f}")
        print(f"  Gap:   dPSNR={train_m['psnr'] - test_m['psnr']:.2f}")
        for pi in self.target_phases:
            pn = self.PHASE_NAMES[pi]
            print(f"    {pn}: Train PSNR={train_m[f'psnr_{pn}']:.2f} SSIM={train_m[f'ssim_{pn}']:.4f}"
                  f"  |  Test PSNR={test_m[f'psnr_{pn}']:.2f} SSIM={test_m[f'ssim_{pn}']:.4f}")
        print(f"{'='*70}\n")

        # 记录到 TensorBoard
        for key in ['psnr', 'ssim', 'mae']:
            pl_module.log(f"gen_metrics/train_{key}", train_m[key],
                          prog_bar=False, logger=True, on_step=True, on_epoch=False)
            pl_module.log(f"gen_metrics/test_{key}", test_m[key],
                          prog_bar=False, logger=True, on_step=True, on_epoch=False)
        pl_module.log("gen_metrics/psnr_gap", train_m['psnr'] - test_m['psnr'],
                      prog_bar=False, logger=True, on_step=True, on_epoch=False)
        for pi in self.target_phases:
            pn = self.PHASE_NAMES[pi]
            pl_module.log(f"gen_metrics/train_psnr_{pn}", train_m[f'psnr_{pn}'],
                          prog_bar=False, logger=True, on_step=True, on_epoch=False)
            pl_module.log(f"gen_metrics/test_psnr_{pn}", test_m[f'psnr_{pn}'],
                          prog_bar=False, logger=True, on_step=True, on_epoch=False)


if __name__ == "__main__":
    # custom parser to specify config files, train, test and debug mode,
    # postfix, resume.
    # `--key value` arguments are interpreted as arguments to the trainer.
    # `nested.key=value` arguments are interpreted as config parameters.
    # configs are merged from left-to-right followed by command line parameters.

    # model:
    #   base_learning_rate: float
    #   target: path to lightning module
    #   params:
    #       key: value
    # data:
    #   target: main.DataModuleFromConfig
    #   params:
    #      batch_size: int
    #      wrap: bool
    #      train:
    #          target: path to train dataset
    #          params:
    #              key: value
    #      validation:
    #          target: path to validation dataset
    #          params:
    #              key: value
    #      test:
    #          target: path to test dataset
    #          params:
    #              key: value
    # lightning: (optional, has sane defaults and can be specified on cmdline)
    #   trainer:
    #       additional arguments to trainer
    #   logger:
    #       logger to instantiate
    #   modelcheckpoint:
    #       modelcheckpoint to instantiate
    #   callbacks:
    #       callback1:
    #           target: importpath
    #           params:
    #               key: value

    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")

    # add cwd for convenience and to make classes in this file available when
    # running as `python main.py`
    # (in particular `main.DataModuleFromConfig`)
    sys.path.append(os.getcwd())

    parser = get_parser()
    # Add trainer-related arguments manually for PL 2.x compatibility
    parser.add_argument("--gpus", type=str, default=None, help="GPU devices to use")
    parser.add_argument("--max_epochs", type=int, default=None, help="Max epochs")
    parser.add_argument("--max_steps", type=int, default=-1, help="Max steps")

    opt, unknown = parser.parse_known_args()
    if opt.name and opt.resume:
        raise ValueError(
            "-n/--name and -r/--resume cannot be specified both."
            "If you want to resume training in a new log folder, "
            "use -n/--name in combination with --resume_from_checkpoint"
        )
    if opt.resume:
        if not os.path.exists(opt.resume):
            raise ValueError("Cannot find {}".format(opt.resume))
        if os.path.isfile(opt.resume):
            paths = opt.resume.split("/")
            # idx = len(paths)-paths[::-1].index("logs")+1
            # logdir = "/".join(paths[:idx])
            logdir = "/".join(paths[:-2])
            ckpt = opt.resume
        else:
            assert os.path.isdir(opt.resume), opt.resume
            logdir = opt.resume.rstrip("/")
            ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")

        opt.resume_from_checkpoint = ckpt
        base_configs = sorted(glob.glob(os.path.join(logdir, "configs/*.yaml")))
        opt.base = base_configs + opt.base
        _tmp = logdir.split("/")
        nowname = _tmp[-1]
    else:
        if opt.name:
            name = "_" + opt.name
        elif opt.base:
            cfg_fname = os.path.split(opt.base[0])[-1]
            cfg_name = os.path.splitext(cfg_fname)[0]
            name = "_" + cfg_name
        else:
            name = ""
        nowname = now + name + opt.postfix
        logdir = os.path.join(opt.logdir, nowname)

    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    seed_everything(opt.seed)

    try:
        # init and save configs
        configs = [OmegaConf.load(cfg) for cfg in opt.base]
        cli = OmegaConf.from_dotlist(unknown)
        config = OmegaConf.merge(*configs, cli)
        lightning_config = config.pop("lightning", OmegaConf.create())
        # merge trainer cli with config
        trainer_config = lightning_config.get("trainer", OmegaConf.create())

        # Handle GPU configuration for PL 2.x
        if opt.gpus is not None:
            gpu_list = [int(g) for g in opt.gpus.strip(",").split(',') if g]
            trainer_config["devices"] = gpu_list
            trainer_config["accelerator"] = "gpu"
            trainer_config["strategy"] = "ddp" if len(gpu_list) > 1 else "auto"
            print(f"Running on GPUs {gpu_list}")
            cpu = False
            ngpu = len(gpu_list)
        elif "gpus" in trainer_config:
            gpuinfo = trainer_config.pop("gpus")
            gpu_list = [int(g) for g in str(gpuinfo).strip(",").split(',') if g]
            trainer_config["devices"] = gpu_list
            trainer_config["accelerator"] = "gpu"
            trainer_config["strategy"] = "ddp" if len(gpu_list) > 1 else "auto"
            print(f"Running on GPUs {gpu_list}")
            cpu = False
            ngpu = len(gpu_list)
        else:
            trainer_config["accelerator"] = "cpu"
            cpu = True
            ngpu = 1

        # Handle max_epochs and max_steps from command line
        if opt.max_epochs is not None:
            trainer_config["max_epochs"] = opt.max_epochs
        if opt.max_steps > 0:
            trainer_config["max_steps"] = opt.max_steps

        lightning_config.trainer = trainer_config

        # model
        model = instantiate_from_config(config.model)

        # trainer and callbacks
        trainer_kwargs = dict()

        # default logger configs
        default_logger_cfgs = {
            "wandb": {
                "target": "pytorch_lightning.loggers.WandbLogger",
                "params": {
                    "name": nowname,
                    "save_dir": logdir,
                    "offline": opt.debug,
                    "id": nowname,
                }
            },
            "tensorboard": {
                "target": "pytorch_lightning.loggers.TensorBoardLogger",
                "params": {
                    "name": "tensorboard",
                    "save_dir": logdir,
                }
            },
        }
        default_logger_cfg = default_logger_cfgs["tensorboard"]
        if "logger" in lightning_config:
            logger_cfg = lightning_config.logger
        else:
            logger_cfg = OmegaConf.create()
        logger_cfg = OmegaConf.merge(default_logger_cfg, logger_cfg)
        trainer_kwargs["logger"] = instantiate_from_config(logger_cfg)

        # modelcheckpoint - use TrainResult/EvalResult(checkpoint_on=metric) to
        # specify which metric is used to determine best models
        default_modelckpt_cfg = {
            "target": "pytorch_lightning.callbacks.ModelCheckpoint",
            "params": {
                "dirpath": ckptdir,
                "filename": "{epoch:06}",
                "verbose": True,
                "save_last": True,
            }
        }
        if hasattr(model, "monitor"):
            print(f"Monitoring {model.monitor} as checkpoint metric.")
            default_modelckpt_cfg["params"]["monitor"] = model.monitor
            default_modelckpt_cfg["params"]["save_top_k"] = 3

        if "modelcheckpoint" in lightning_config:
            modelckpt_cfg = lightning_config.modelcheckpoint
        else:
            modelckpt_cfg =  OmegaConf.create()
        modelckpt_cfg = OmegaConf.merge(default_modelckpt_cfg, modelckpt_cfg)
        print(f"Merged modelckpt-cfg: \n{modelckpt_cfg}")
        if version.parse(pl.__version__) < version.parse('1.4.0'):
            trainer_kwargs["checkpoint_callback"] = instantiate_from_config(modelckpt_cfg)

        # add callback which sets up log directory
        default_callbacks_cfg = {
            "setup_callback": {
                "target": "main.SetupCallback",
                "params": {
                    "resume": opt.resume,
                    "now": now,
                    "logdir": logdir,
                    "ckptdir": ckptdir,
                    "cfgdir": cfgdir,
                    "config": config,
                    "lightning_config": lightning_config,
                }
            },
            "image_logger": {
                "target": "main.ImageLogger",
                "params": {
                    "batch_frequency": 750,
                    "max_images": 4,
                    "clamp": True
                }
            },
            "learning_rate_logger": {
                "target": "main.LearningRateMonitor",
                "params": {
                    "logging_interval": "step",
                    # "log_momentum": True
                }
            },
            "cuda_callback": {
                "target": "main.CUDACallback"
            },
            "periodic_checkpoint": {
                "target": "main.PeriodicCheckpoint",
                "params": {
                    "every_n_epochs": 5,
                    "ckptdir": ckptdir,
                }
            },
        }
        if version.parse(pl.__version__) >= version.parse('1.4.0'):
            default_callbacks_cfg.update({'checkpoint_callback': modelckpt_cfg})

        if "callbacks" in lightning_config:
            callbacks_cfg = lightning_config.callbacks
        else:
            callbacks_cfg = OmegaConf.create()

        if 'metrics_over_trainsteps_checkpoint' in callbacks_cfg:
            print(
                'Caution: Saving checkpoints every n train steps without deleting. This might require some free space.')
            default_metrics_over_trainsteps_ckpt_dict = {
                'metrics_over_trainsteps_checkpoint':
                    {"target": 'pytorch_lightning.callbacks.ModelCheckpoint',
                     'params': {
                         "dirpath": os.path.join(ckptdir, 'trainstep_checkpoints'),
                         "filename": "{epoch:06}-{step:09}",
                         "verbose": True,
                         'save_top_k': -1,
                         'every_n_train_steps': 10000,
                         'save_weights_only': True
                     }
                     }
            }
            default_callbacks_cfg.update(default_metrics_over_trainsteps_ckpt_dict)

        callbacks_cfg = OmegaConf.merge(default_callbacks_cfg, callbacks_cfg)
        if 'ignore_keys_callback' in callbacks_cfg and hasattr(opt, 'resume_from_checkpoint') and opt.resume_from_checkpoint:
            callbacks_cfg.ignore_keys_callback.params['ckpt_path'] = opt.resume_from_checkpoint
        elif 'ignore_keys_callback' in callbacks_cfg:
            del callbacks_cfg['ignore_keys_callback']

        # 为 periodic_checkpoint 注入 ckptdir
        if 'periodic_checkpoint' in callbacks_cfg:
            if 'params' not in callbacks_cfg.periodic_checkpoint:
                callbacks_cfg.periodic_checkpoint.params = OmegaConf.create()
            callbacks_cfg.periodic_checkpoint.params.ckptdir = ckptdir

        trainer_kwargs["callbacks"] = [instantiate_from_config(callbacks_cfg[k]) for k in callbacks_cfg]

        # Create trainer with PL 2.x API
        trainer = Trainer(**trainer_config, **trainer_kwargs)
        trainer.logdir = logdir  ###

        # data
        data = instantiate_from_config(config.data)
        # NOTE according to https://pytorch-lightning.readthedocs.io/en/latest/datamodules.html
        # calling these ourselves should not be necessary but it is.
        # lightning still takes care of proper multiprocessing though
        data.prepare_data()
        data.setup()
        print("#### Data #####")
        for k in data.datasets:
            print(f"{k}, {data.datasets[k].__class__.__name__}, {len(data.datasets[k])}")

        # configure learning rate
        bs, base_lr = config.data.params.batch_size, config.model.base_learning_rate
        if 'accumulate_grad_batches' in lightning_config.trainer:
            accumulate_grad_batches = lightning_config.trainer.accumulate_grad_batches
        else:
            accumulate_grad_batches = 1
        print(f"accumulate_grad_batches = {accumulate_grad_batches}")
        lightning_config.trainer.accumulate_grad_batches = accumulate_grad_batches
        if opt.scale_lr:
            model.learning_rate = accumulate_grad_batches * ngpu * bs * base_lr
            print(
                "Setting learning rate to {:.2e} = {} (accumulate_grad_batches) * {} (num_gpus) * {} (batchsize) * {:.2e} (base_lr)".format(
                    model.learning_rate, accumulate_grad_batches, ngpu, bs, base_lr))
        else:
            model.learning_rate = base_lr
            print("++++ NOT USING LR SCALING ++++")
            print(f"Setting learning rate to {model.learning_rate:.2e}")


        # allow checkpointing via USR1
        def melk(*args, **kwargs):
            # run all checkpoint hooks
            if trainer.global_rank == 0:
                print("Summoning checkpoint.")
                ckpt_path = os.path.join(ckptdir, "last.ckpt")
                trainer.save_checkpoint(ckpt_path)


        def divein(*args, **kwargs):
            if trainer.global_rank == 0:
                import pudb;
                pudb.set_trace()


        import signal

        signal.signal(signal.SIGUSR1, melk)
        signal.signal(signal.SIGUSR2, divein)

        # run
        if opt.train:
            try:
                ckpt_path = getattr(opt, 'resume_from_checkpoint', None)
                trainer.fit(model, data, ckpt_path=ckpt_path)
            except Exception:
                melk()
                raise
        if not opt.no_test and not trainer.interrupted:
            # 只有当模型定义了test_step方法且数据模块有test_dataloader时才运行测试
            has_test_step = hasattr(model, 'test_step') and callable(getattr(model, 'test_step', None))
            # 检查test_step是否在模型类本身中定义（而非继承自基类的空实现）
            model_class = type(model)
            test_step_defined = 'test_step' in model_class.__dict__ or any(
                'test_step' in cls.__dict__ for cls in model_class.__mro__[1:-1] 
                if cls.__module__.startswith('ldm')
            )
            # 安全检查test_dataloader是否可用
            has_test_dataloader = False
            try:
                if hasattr(data, 'test_dataloader'):
                    test_dl = data.test_dataloader()
                    has_test_dataloader = test_dl is not None
            except Exception:
                has_test_dataloader = False
            
            if test_step_defined and has_test_dataloader:
                trainer.test(model, data)
            else:
                print("Skipping test: model does not have test_step() method defined or no test data available.")
    except Exception:
        if opt.debug and trainer.global_rank == 0:
            try:
                import pudb as debugger
            except ImportError:
                import pdb as debugger
            debugger.post_mortem()
        raise
    finally:
        # move newly created debug project to debug_runs
        if opt.debug and not opt.resume and trainer.global_rank == 0:
            dst, name = os.path.split(logdir)
            dst = os.path.join(dst, "debug_runs", name)
            os.makedirs(os.path.split(dst)[0], exist_ok=True)
            os.rename(logdir, dst)
