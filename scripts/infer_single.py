from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from src.utils.config import load_config
from src.preprocessing.pipeline import ColonyPreprocessor
from src.models.hat_unet import HATUNet
from src.postprocessing.refinement import refine_mask
from src.explainability.gradcam import GradCAM
from src.explainability.uncertainty import mc_dropout_predict
from src.utils.io import ensure_dir


def preprocess_image(image_path: str, cfg: dict):
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(image_path)
    proc = ColonyPreprocessor(cfg['preprocessing'])
    image_p = proc(image)
    image_p = cv2.resize(image_p, (cfg['data']['image_size'], cfg['data']['image_size']))
    rgb = cv2.cvtColor(image_p, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(cfg['data']['normalize_mean']).reshape(1, 1, 3)
    std = np.array(cfg['data']['normalize_std']).reshape(1, 1, 3)
    x = (rgb - mean) / std
    x = torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0)
    return image_p, x


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray) -> np.ndarray:
    heatmap = (heatmap * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    return cv2.addWeighted(image, 0.65, heatmap, 0.35, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--image', required=True)
    parser.add_argument('--save_dir', required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    save_dir = ensure_dir(args.save_dir)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    image_p, x = preprocess_image(args.image, cfg)
    x = x.to(device)

    model = HATUNet(**cfg['model']).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state['model'])
    model.eval()

    out = model(x)
    logits = out[0] if isinstance(out, tuple) else out
    pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8) * 255
    refined, labels, count = refine_mask(
        pred,
        min_area=cfg['postprocessing']['min_area'],
        kernel_size=cfg['postprocessing']['morph_kernel'],
        watershed_min_distance=cfg['postprocessing']['watershed_min_distance'],
        use_graph=cfg['postprocessing']['graph_refine'],
        centroid_distance=cfg['postprocessing']['graph_centroid_distance'],
    )

    gradcam = GradCAM(model, model.bottleneck)
    cam = gradcam(x)[0].cpu().numpy()
    overlay = overlay_heatmap(image_p, cam)

    mean, var = mc_dropout_predict(model, x, passes=cfg['uncertainty']['mc_passes'])
    uncertainty = var[0, 0].cpu().numpy()
    uncertainty = (uncertainty / (uncertainty.max() + 1e-8) * 255).astype(np.uint8)

    vis = image_p.copy()
    contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (0, 255, 0), 1)
    cv2.putText(vis, f'Count: {count}', (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imwrite(str(Path(save_dir) / 'preprocessed.png'), image_p)
    cv2.imwrite(str(Path(save_dir) / 'raw_mask.png'), pred)
    cv2.imwrite(str(Path(save_dir) / 'refined_mask.png'), refined)
    cv2.imwrite(str(Path(save_dir) / 'overlay_count.png'), vis)
    cv2.imwrite(str(Path(save_dir) / 'gradcam_overlay.png'), overlay)
    cv2.imwrite(str(Path(save_dir) / 'uncertainty.png'), uncertainty)
    print(f'Saved results to {save_dir}')


if __name__ == '__main__':
    main()
