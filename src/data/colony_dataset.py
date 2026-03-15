from __future__ import annotations

from pathlib import Path
from typing import Callable
import cv2
import numpy as np
from torch.utils.data import Dataset

from src.preprocessing.pipeline import ColonyPreprocessor
from src.data.transforms import random_flip, random_rotate, random_brightness, elastic_transform, to_tensor


class ColonyDataset(Dataset):
    def __init__(
        self,
        images_dir: str,
        masks_dir: str,
        image_size: int,
        preprocessing_cfg: dict,
        augmentation_cfg: dict,
        normalize_mean: list[float],
        normalize_std: list[float],
        train: bool = True,
    ):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.image_size = image_size
        self.augmentation_cfg = augmentation_cfg
        self.normalize_mean = np.array(normalize_mean).reshape(1, 1, 3)
        self.normalize_std = np.array(normalize_std).reshape(1, 1, 3)
        self.train = train
        self.preprocessor = ColonyPreprocessor(preprocessing_cfg)
        self.images = sorted([p for p in self.images_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}])

    def __len__(self) -> int:
        return len(self.images)

    def _read_pair(self, idx: int):
        img_path = self.images[idx]
        mask_path = self.masks_dir / f'{img_path.stem}.png'
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f'Cannot read image: {img_path}')
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f'Cannot read mask: {mask_path}')
        return img_path.name, image, mask

    def __getitem__(self, idx: int):
        image_name, image, mask = self._read_pair(idx)
        image = self.preprocessor(image)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        if self.train:
            image, mask = random_flip(image, mask, self.augmentation_cfg['hflip_prob'], self.augmentation_cfg['vflip_prob'])
            image, mask = random_rotate(image, mask, self.augmentation_cfg['rotation_deg'])
            image = random_brightness(image, self.augmentation_cfg['brightness_min'], self.augmentation_cfg['brightness_max'])
            image, mask = elastic_transform(image, mask, self.augmentation_cfg['elastic_alpha'], self.augmentation_cfg['elastic_sigma'])

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = (image - self.normalize_mean) / self.normalize_std
        image, mask = to_tensor((image * 255).astype(np.uint8), mask)
        image = (image / 255.0 - self.normalize_mean.squeeze()) / self.normalize_std.squeeze()
        return {
            'image': image.float(),
            'mask': mask.long(),
            'name': image_name,
        }
