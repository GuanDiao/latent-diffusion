import os
import numpy as np
import PIL
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class LSUNBase(Dataset):
    def __init__(self,
                 txt_file,
                 data_root,
                 size=None,
                 interpolation="bicubic",
                 flip_p=0.5
                 ):
        self.data_paths = txt_file
        self.data_root = data_root
        with open(self.data_paths, "r") as f:
            self.image_paths = f.read().splitlines()
        self._length = len(self.image_paths)
        self.labels = {
            "relative_file_path_": [l for l in self.image_paths],
            "file_path_": [os.path.join(self.data_root, l)
                           for l in self.image_paths],
        }

        self.size = size
        self.interpolation = {"linear": PIL.Image.LINEAR,
                              "bilinear": PIL.Image.BILINEAR,
                              "bicubic": PIL.Image.BICUBIC,
                              "lanczos": PIL.Image.LANCZOS,
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = dict((k, self.labels[k][i]) for k in self.labels)
        image = Image.open(example["file_path_"])
        if not image.mode == "RGB":
            image = image.convert("RGB")

        # default to score-sde preprocessing
        img = np.array(image).astype(np.uint8)
        crop = min(img.shape[0], img.shape[1])
        h, w, = img.shape[0], img.shape[1]
        img = img[(h - crop) // 2:(h + crop) // 2,
              (w - crop) // 2:(w + crop) // 2]

        image = Image.fromarray(img)
        if self.size is not None:
            image = image.resize((self.size, self.size), resample=self.interpolation)

        image = self.flip(image)
        image = np.array(image).astype(np.uint8)
        example["image"] = (image / 127.5 - 1.0).astype(np.float32)
        return example


class LSUNChurchesTrain(LSUNBase):
    def __init__(self, **kwargs):
        super().__init__(txt_file="data/lsun/church_outdoor_train.txt", data_root="data/lsun/churches", **kwargs)


class LSUNChurchesValidation(LSUNBase):
    def __init__(self, flip_p=0., **kwargs):
        super().__init__(txt_file="data/lsun/church_outdoor_val.txt", data_root="data/lsun/churches",
                         flip_p=flip_p, **kwargs)


class LSUNBedroomsTrain(LSUNBase):
    def __init__(self, **kwargs):
        super().__init__(txt_file="data/lsun/bedrooms_train.txt", data_root="data/lsun/bedrooms", **kwargs)


class LSUNBedroomsValidation(LSUNBase):
    def __init__(self, flip_p=0.0, **kwargs):
        super().__init__(txt_file="data/lsun/bedrooms_val.txt", data_root="data/lsun/bedrooms",
                         flip_p=flip_p, **kwargs)


class LSUNCatsTrain(LSUNBase):
    def __init__(self, **kwargs):
        super().__init__(txt_file="data/lsun/cat_train.txt", data_root="data/lsun/cats", **kwargs)


class LSUNCatsValidation(LSUNBase):
    def __init__(self, flip_p=0., **kwargs):
        super().__init__(txt_file="data/lsun/cat_val.txt", data_root="data/lsun/cats",
                         flip_p=flip_p, **kwargs)


class GrayscaleImageDataset(Dataset):
    """Dataset for single-channel grayscale images."""
    def __init__(self,
                 txt_file,
                 data_root,
                 size=512,
                 interpolation="bicubic",
                 flip_p=0.5
                 ):
        self.data_paths = txt_file
        self.data_root = data_root
        with open(self.data_paths, "r") as f:
            self.image_paths = f.read().splitlines()
        self._length = len(self.image_paths)
        self.labels = {
            "relative_file_path_": [l for l in self.image_paths],
            "file_path_": [os.path.join(self.data_root, l)
                           for l in self.image_paths],
        }

        self.size = size
        self.interpolation = {"linear": PIL.Image.BILINEAR,
                              "bilinear": PIL.Image.BILINEAR,
                              "bicubic": PIL.Image.BICUBIC,
                              "lanczos": PIL.Image.LANCZOS,
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = dict((k, self.labels[k][i]) for k in self.labels)
        image = Image.open(example["file_path_"])
        # Convert to grayscale if not already
        if not image.mode == "L":
            image = image.convert("L")

        # Crop to square
        img = np.array(image).astype(np.uint8)
        crop = min(img.shape[0], img.shape[1])
        h, w = img.shape[0], img.shape[1]
        img = img[(h - crop) // 2:(h + crop) // 2,
              (w - crop) // 2:(w + crop) // 2]

        image = Image.fromarray(img)
        if self.size is not None:
            image = image.resize((self.size, self.size), resample=self.interpolation)

        image = self.flip(image)
        image = np.array(image).astype(np.uint8)
        # Normalize to [-1, 1] and add channel dimension
        image = (image / 127.5 - 1.0).astype(np.float32)
        # Add channel dimension: (H, W) -> (H, W, 1)
        image = image[:, :, np.newaxis]
        example["image"] = image
        return example


class GrayscaleTrain(GrayscaleImageDataset):
    """Training dataset for grayscale images using data_train directory."""
    def __init__(self, flip_p=0., **kwargs):
        super().__init__(
            txt_file="data_train/all_hpd_train.txt",
            data_root=".",
            flip_p=flip_p,
            **kwargs
        )


class GrayscaleValidation(GrayscaleImageDataset):
    """Validation dataset for grayscale images (uses same data with no flip)."""
    def __init__(self, flip_p=0., **kwargs):
        super().__init__(
            txt_file="data_train/all_hpd_train.txt",
            data_root=".",
            flip_p=flip_p,
            **kwargs
        )


class MultiPhaseCTDataset(Dataset):
    """
    Dataset for multi-phase CT images with 5-fold cross-validation.
    Loads all 4 phases (SP, AP, VP, DP) from each slice as separate training samples.
    """
    def __init__(self,
                 csv_file,
                 data_root=".",
                 size=256,
                 interpolation="bicubic",
                 flip_p=0.5,
                 flip_v_p=0.0,
                 rot90_p=0.0,
                 rotation_range=0,
                 scale_range=0.0,
                 ):
        """
        Args:
            csv_file: Path to CSV file (e.g., 'dataset_splits/fold_0_train.csv')
            data_root: Root directory for image paths
            size: Target image size (default 256)
            interpolation: Interpolation method for resizing
            flip_p: Probability of random horizontal flip
            flip_v_p: Probability of random vertical flip
            rot90_p: Probability of random 90°/180°/270° rotation
            rotation_range: Random rotation range in degrees (e.g. 10 means ±10°)
            scale_range: Random scale range (e.g. 0.1 means [0.9, 1.1])
        """
        import pandas as pd
        
        self.data_root = data_root
        self.size = size
        self.interpolation = {"linear": PIL.Image.BILINEAR,
                              "bilinear": PIL.Image.BILINEAR,
                              "bicubic": PIL.Image.BICUBIC,
                              "lanczos": PIL.Image.LANCZOS,
                              }[interpolation]
        self.flip_p = flip_p
        self.flip_v_p = flip_v_p
        self.rot90_p = rot90_p
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        
        # Read CSV file
        self.df = pd.read_csv(csv_file)
        
        # Build list of all image paths (4 phases per row)
        self.image_paths = []
        self.phase_names = ['SP', 'AP', 'VP', 'DP']
        self.phase_columns = ['SP_path', 'AP_path', 'VP_path', 'DP_path']
        
        for idx, row in self.df.iterrows():
            for phase_col, phase_name in zip(self.phase_columns, self.phase_names):
                img_path = os.path.join(self.data_root, row[phase_col])
                self.image_paths.append({
                    'path': img_path,
                    'patient_id': row['patient_id'],
                    'slice_id': row['slice_id'],
                    'phase': phase_name
                })
        
        self._length = len(self.image_paths)
        print(f"MultiPhaseCTDataset: Loaded {len(self.df)} slices × 4 phases = {self._length} images")

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        item = self.image_paths[i]
        example = {
            'file_path_': item['path'],
            'patient_id': item['patient_id'],
            'slice_id': item['slice_id'],
            'phase': item['phase']
        }
        
        # Load image
        image = Image.open(item['path'])
        
        # Convert to grayscale if not already
        if not image.mode == "L":
            image = image.convert("L")

        # Crop to square (if needed)
        img = np.array(image).astype(np.uint8)
        crop = min(img.shape[0], img.shape[1])
        h, w = img.shape[0], img.shape[1]
        img = img[(h - crop) // 2:(h + crop) // 2,
              (w - crop) // 2:(w + crop) // 2]

        image = Image.fromarray(img)
        
        # Resize if needed
        if self.size is not None and (image.size[0] != self.size or image.size[1] != self.size):
            image = image.resize((self.size, self.size), resample=self.interpolation)

        # Data augmentation
        image = np.array(image).astype(np.uint8)

        # 1. Random horizontal flip
        if self.flip_p > 0 and np.random.random() < self.flip_p:
            image = np.flip(image, axis=1).copy()

        # 2. Random vertical flip
        if self.flip_v_p > 0 and np.random.random() < self.flip_v_p:
            image = np.flip(image, axis=0).copy()

        # 3. Random 90° rotation (lossless)
        if self.rot90_p > 0 and np.random.random() < self.rot90_p:
            k = np.random.choice([1, 2, 3])
            image = np.rot90(image, k).copy()

        # 4. Random rotation + scale (affine transform)
        if self.rotation_range > 0 or self.scale_range > 0:
            import cv2
            angle = np.random.uniform(-self.rotation_range, self.rotation_range) if self.rotation_range > 0 else 0.0
            scale = np.random.uniform(1 - self.scale_range, 1 + self.scale_range) if self.scale_range > 0 else 1.0
            if abs(angle) > 0.01 or abs(scale - 1.0) > 0.001:
                H, W = image.shape[:2]
                M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), angle, scale)
                image = cv2.warpAffine(image, M, (W, H),
                                       flags=cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REFLECT_101)

        # Normalize to [-1, 1]
        image = image.astype(np.float32)
        image = (image / 127.5 - 1.0)
        
        # Add channel dimension: (H, W) -> (H, W, 1)
        image = image[:, :, np.newaxis]
        example["image"] = image
        
        return example


class MultiPhaseCTTrain(MultiPhaseCTDataset):
    """Training dataset for multi-phase CT using fold 0 training split."""
    def __init__(self, fold=0, flip_p=0., flip_v_p=0., rot90_p=0.,
                 rotation_range=0, scale_range=0., **kwargs):
        super().__init__(
            csv_file=f"dataset_splits/fold_{fold}_train.csv",
            data_root=".",
            flip_p=flip_p,
            flip_v_p=flip_v_p,
            rot90_p=rot90_p,
            rotation_range=rotation_range,
            scale_range=scale_range,
            **kwargs
        )


class MultiPhaseCTValidation(MultiPhaseCTDataset):
    """Validation dataset for multi-phase CT using fold 0 test split."""
    def __init__(self, fold=0, flip_p=0., flip_v_p=0., rot90_p=0.,
                 rotation_range=0, scale_range=0., **kwargs):
        super().__init__(
            csv_file=f"dataset_splits/fold_{fold}_test.csv",
            data_root=".",
            flip_p=flip_p,
            flip_v_p=flip_v_p,
            rot90_p=rot90_p,
            rotation_range=rotation_range,
            scale_range=scale_range,
            **kwargs
        )


class MultiPhaseCTJointDataset(Dataset):
    """
    Dataset for multi-phase CT images - returns all 4 phases concatenated.
    Used for training diffusion model on joint 4-phase representation.
    
    Each sample returns 4 phases stacked in channel dimension:
    Output shape: (H, W, 4) where channels are [SP, AP, VP, DP]
    """
    def __init__(self,
                 csv_file,
                 data_root=".",
                 size=256,
                 interpolation="bicubic",
                 flip_p=0.5
                 ):
        """
        Args:
            csv_file: Path to CSV file (e.g., 'dataset_splits/fold_0_train.csv')
            data_root: Root directory for image paths
            size: Target image size (default 256)
            interpolation: Interpolation method for resizing
            flip_p: Probability of random horizontal flip
        """
        import pandas as pd
        
        self.data_root = data_root
        self.size = size
        self.interpolation = {"linear": PIL.Image.BILINEAR,
                              "bilinear": PIL.Image.BILINEAR,
                              "bicubic": PIL.Image.BICUBIC,
                              "lanczos": PIL.Image.LANCZOS,
                              }[interpolation]
        self.flip_p = flip_p
        
        # Read CSV file
        self.df = pd.read_csv(csv_file)
        self.phase_columns = ['SP_path', 'AP_path', 'VP_path', 'DP_path']
        self.phase_names = ['SP', 'AP', 'VP', 'DP']
        
        self._length = len(self.df)
        print(f"MultiPhaseCTJointDataset: Loaded {self._length} slices (each with 4 phases)")

    def __len__(self):
        return self._length

    def _load_and_preprocess(self, img_path):
        """Load a single image and preprocess it."""
        image = Image.open(img_path)
        
        # Convert to grayscale if not already
        if not image.mode == "L":
            image = image.convert("L")

        # Crop to square (if needed)
        img = np.array(image).astype(np.uint8)
        crop = min(img.shape[0], img.shape[1])
        h, w = img.shape[0], img.shape[1]
        img = img[(h - crop) // 2:(h + crop) // 2,
              (w - crop) // 2:(w + crop) // 2]

        image = Image.fromarray(img)
        
        # Resize if needed
        if self.size is not None and (image.size[0] != self.size or image.size[1] != self.size):
            image = image.resize((self.size, self.size), resample=self.interpolation)
        
        return np.array(image).astype(np.uint8)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        
        example = {
            'patient_id': row['patient_id'],
            'slice_id': row['slice_id'],
        }
        
        # Load all 4 phases
        phases = []
        for phase_col in self.phase_columns:
            img_path = os.path.join(self.data_root, row[phase_col])
            img = self._load_and_preprocess(img_path)
            phases.append(img)
        
        # Stack phases: list of (H, W) -> (H, W, 4)
        stacked = np.stack(phases, axis=-1)  # (256, 256, 4)
        
        # Random horizontal flip (apply same flip to all phases)
        if np.random.random() < self.flip_p:
            stacked = np.flip(stacked, axis=1).copy()
        
        # Normalize to [-1, 1]
        stacked = (stacked / 127.5 - 1.0).astype(np.float32)
        
        example["image"] = stacked  # (H, W, 4)
        
        return example


class MultiPhaseCTJointTrain(MultiPhaseCTJointDataset):
    """Training dataset for joint 4-phase generation using specified fold."""
    def __init__(self, fold=0, flip_p=0., **kwargs):
        super().__init__(
            csv_file=f"dataset_splits/fold_{fold}_train.csv",
            data_root=".",
            flip_p=flip_p,
            **kwargs
        )


class MultiPhaseCTJointValidation(MultiPhaseCTJointDataset):
    """Validation dataset for joint 4-phase generation using specified fold."""
    def __init__(self, fold=0, flip_p=0., **kwargs):
        super().__init__(
            csv_file=f"dataset_splits/fold_{fold}_test.csv",
            data_root=".",
            flip_p=flip_p,
            **kwargs
        )
