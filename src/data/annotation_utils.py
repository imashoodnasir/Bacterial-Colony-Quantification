from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np
import cv2


def build_mask_from_boxes(image_shape: tuple[int, int], boxes: pd.DataFrame, mode: str = 'ellipse') -> np.ndarray:
    h, w = image_shape
    mask = np.zeros((h, w), dtype=np.uint8)
    for _, row in boxes.iterrows():
        xmin, ymin, xmax, ymax = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(w - 1, xmax), min(h - 1, ymax)
        if xmax <= xmin or ymax <= ymin:
            continue
        if mode == 'ellipse':
            center = ((xmin + xmax) // 2, (ymin + ymax) // 2)
            axes = (max(1, (xmax - xmin) // 2), max(1, (ymax - ymin) // 2))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        else:
            cv2.rectangle(mask, (xmin, ymin), (xmax, ymax), 255, -1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def build_masks_from_csv(images_dir: str | Path, annotations_csv: str | Path, output_dir: str | Path, mode: str = 'ellipse') -> None:
    images_dir = Path(images_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(annotations_csv)
    for image_name, group in df.groupby('image'):
        image_path = images_dir / image_name
        image = cv2.imread(str(image_path))
        if image is None:
            print(f'[WARN] Missing image: {image_path}')
            continue
        h, w = image.shape[:2]
        mask = build_mask_from_boxes((h, w), group, mode=mode)
        out_path = output_dir / (Path(image_name).stem + '.png')
        cv2.imwrite(str(out_path), mask)
