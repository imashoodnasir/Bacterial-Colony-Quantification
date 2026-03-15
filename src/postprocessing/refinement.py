from __future__ import annotations

import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.measure import label, regionprops


def morphological_refinement(mask: np.ndarray, kernel_size: int = 5, min_area: int = 20) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    lbl = label(mask > 0)
    clean = np.zeros_like(mask)
    for region in regionprops(lbl):
        if region.area >= min_area:
            clean[lbl == region.label] = 255
    return clean


def watershed_separation(mask: np.ndarray, min_distance: int = 8) -> np.ndarray:
    binary = mask > 0
    distance = ndi.distance_transform_edt(binary)
    coords = peak_local_max(distance, min_distance=min_distance, labels=binary)
    markers = np.zeros_like(mask, dtype=np.int32)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    markers = ndi.label(markers > 0)[0]
    labels = watershed(-distance, markers, mask=binary)
    return labels.astype(np.int32)


def graph_based_refinement(labels: np.ndarray, centroid_distance: float = 35.0) -> np.ndarray:
    props = regionprops(labels)
    if len(props) <= 1:
        return labels

    refined = labels.copy()
    # Lightweight heuristic refinement: split elongated merged components using distance transform thresholds.
    for prop in props:
        if prop.area < 2:
            continue
        minr, minc, maxr, maxc = prop.bbox
        region = (labels[minr:maxr, minc:maxc] == prop.label).astype(np.uint8)
        if prop.eccentricity > 0.95 and prop.area > 2 * np.pi * max(1, prop.equivalent_diameter_area / 2):
            sub = watershed_separation(region * 255, min_distance=5)
            unique_sub = [u for u in np.unique(sub) if u != 0]
            if len(unique_sub) > 1:
                refined[minr:maxr, minc:maxc][region > 0] = 0
                next_label = refined.max() + 1
                for u in unique_sub:
                    refined[minr:maxr, minc:maxc][sub == u] = next_label
                    next_label += 1
    return refined


def labels_to_binary(labels: np.ndarray) -> np.ndarray:
    return (labels > 0).astype(np.uint8) * 255


def refine_mask(mask: np.ndarray, min_area: int = 20, kernel_size: int = 5, watershed_min_distance: int = 8, use_graph: bool = True, centroid_distance: float = 35.0):
    morph = morphological_refinement(mask, kernel_size=kernel_size, min_area=min_area)
    ws = watershed_separation(morph, min_distance=watershed_min_distance)
    if use_graph:
        ws = graph_based_refinement(ws, centroid_distance=centroid_distance)
    binary = labels_to_binary(ws)
    count = len([u for u in np.unique(ws) if u != 0])
    return binary, ws, count
