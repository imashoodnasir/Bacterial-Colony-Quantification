from __future__ import annotations

import numpy as np
import cv2
from scipy.ndimage import gaussian_filter


class ColonyPreprocessor:
    def __init__(self, cfg: dict):
        self.cfg = cfg

    def non_local_means(self, image: np.ndarray) -> np.ndarray:
        return cv2.fastNlMeansDenoisingColored(image, None, 6, 6, 7, 21)

    def clahe(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def retinex(self, image: np.ndarray) -> np.ndarray:
        image_f = image.astype(np.float32) + 1.0
        sigma = self.cfg.get('retinex_sigma', 15)
        blur = gaussian_filter(image_f, sigma=(sigma, sigma, 0)) + 1.0
        reflectance = np.log(image_f) - np.log(blur)
        reflectance = cv2.normalize(reflectance, None, 0, 255, cv2.NORM_MINMAX)
        return reflectance.astype(np.uint8)

    def edge_smoothing(self, image: np.ndarray) -> np.ndarray:
        g_sigma = self.cfg.get('gaussian_sigma', 1.2)
        bilateral_d = self.cfg.get('bilateral_d', 7)
        bilateral_sigma_color = self.cfg.get('bilateral_sigma_color', 40)
        bilateral_sigma_space = self.cfg.get('bilateral_sigma_space', 15)
        g = cv2.GaussianBlur(image, (0, 0), g_sigma)
        b = cv2.bilateralFilter(image, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
        return np.maximum(g, b)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        x = image.copy()
        if self.cfg.get('use_nlm', True):
            x = self.non_local_means(x)
        if self.cfg.get('use_clahe', True):
            x = self.clahe(x)
        if self.cfg.get('use_retinex', True):
            x = self.retinex(x)
        if self.cfg.get('use_edge_smoothing', True):
            x = self.edge_smoothing(x)
        return x
