from __future__ import annotations

import random
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates
import torch


def random_flip(image: np.ndarray, mask: np.ndarray, hflip_prob: float, vflip_prob: float):
    if random.random() < hflip_prob:
        image = cv2.flip(image, 1)
        mask = cv2.flip(mask, 1)
    if random.random() < vflip_prob:
        image = cv2.flip(image, 0)
        mask = cv2.flip(mask, 0)
    return image, mask


def random_rotate(image: np.ndarray, mask: np.ndarray, max_deg: float):
    angle = random.uniform(-max_deg, max_deg)
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT101)
    return image, mask


def random_brightness(image: np.ndarray, bmin: float, bmax: float):
    alpha = random.uniform(bmin, bmax)
    out = np.clip(image.astype(np.float32) * alpha, 0, 255)
    return out.astype(np.uint8)


def elastic_transform(image: np.ndarray, mask: np.ndarray, alpha: float, sigma: float):
    rng = np.random.RandomState(None)
    shape = image.shape[:2]
    dx = gaussian_filter((rng.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((rng.rand(*shape) * 2 - 1), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = (y + dy).reshape(-1), (x + dx).reshape(-1)

    warped_img = np.zeros_like(image)
    for c in range(image.shape[2]):
        warped_img[..., c] = map_coordinates(image[..., c], indices, order=1, mode='reflect').reshape(shape)
    warped_mask = map_coordinates(mask, indices, order=0, mode='reflect').reshape(shape)
    return warped_img, warped_mask


def to_tensor(image: np.ndarray, mask: np.ndarray | None = None):
    image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
    if mask is None:
        return image
    mask = torch.from_numpy((mask > 0).astype(np.int64))
    return image, mask
