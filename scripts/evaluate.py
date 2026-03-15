from __future__ import annotations

import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.utils.config import load_config
from src.data.colony_dataset import ColonyDataset
from src.models.hat_unet import HATUNet
from src.postprocessing.refinement import refine_mask
from src.utils.metrics import dice_score, iou_score, mae_count, connected_component_count
from src.utils.io import ensure_dir, save_json
from src.explainability.uncertainty import mc_dropout_predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_ds = ColonyDataset(
        cfg['data']['test_images'], cfg['data']['test_masks'], cfg['data']['image_size'],
        cfg['preprocessing'], cfg['augmentation'], cfg['data']['normalize_mean'], cfg['data']['normalize_std'], train=False
    )
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = HATUNet(**cfg['model']).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state['model'])
    model.eval()

    out_vis = ensure_dir(Path(cfg['output_dir']) / 'visualizations' / 'evaluation')
    metrics = {'dice': [], 'iou': [], 'mae_count': []}

    with torch.no_grad():
        for batch in loader:
            x = batch['image'].to(device)
            y = batch['mask'].to(device)
            name = batch['name'][0]
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8) * 255
            refined, labels, pred_count = refine_mask(
                pred,
                min_area=cfg['postprocessing']['min_area'],
                kernel_size=cfg['postprocessing']['morph_kernel'],
                watershed_min_distance=cfg['postprocessing']['watershed_min_distance'],
                use_graph=cfg['postprocessing']['graph_refine'],
                centroid_distance=cfg['postprocessing']['graph_centroid_distance'],
            )
            true_mask = y[0].cpu().numpy().astype(np.uint8)
            true_count = connected_component_count(true_mask, min_area=cfg['postprocessing']['min_area'])
            metrics['dice'].append(dice_score(torch.from_numpy(refined > 0), torch.from_numpy(true_mask > 0)))
            metrics['iou'].append(iou_score(torch.from_numpy(refined > 0), torch.from_numpy(true_mask > 0)))
            metrics['mae_count'].append(mae_count(pred_count, true_count))

            mean, var = mc_dropout_predict(model, x, passes=cfg['uncertainty']['mc_passes'])
            cv2.imwrite(str(out_vis / f'{Path(name).stem}_refined.png'), refined)
            cv2.imwrite(str(out_vis / f'{Path(name).stem}_uncertainty.png'), (var[0,0].cpu().numpy() * 255 / (var.max().item() + 1e-8)).astype(np.uint8))

    summary = {k: float(np.mean(v)) for k, v in metrics.items()}
    print(summary)
    save_json(summary, Path(cfg['output_dir']) / 'metrics.json')


if __name__ == '__main__':
    main()
