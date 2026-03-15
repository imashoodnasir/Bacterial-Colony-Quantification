from __future__ import annotations

import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

from src.utils.config import load_config
from src.utils.repro import set_seed
from src.utils.io import ensure_dir, save_json
from src.data.colony_dataset import ColonyDataset
from src.models.hat_unet import HATUNet
from src.losses.segmentation_losses import CompositeSegmentationLoss
from src.utils.metrics import dice_score, iou_score
from src.explainability.calibration import TemperatureScaler


def build_loaders(cfg):
    train_ds = ColonyDataset(
        cfg['data']['train_images'], cfg['data']['train_masks'], cfg['data']['image_size'],
        cfg['preprocessing'], cfg['augmentation'], cfg['data']['normalize_mean'], cfg['data']['normalize_std'], train=True
    )
    val_ds = ColonyDataset(
        cfg['data']['val_images'], cfg['data']['val_masks'], cfg['data']['image_size'],
        cfg['preprocessing'], cfg['augmentation'], cfg['data']['normalize_mean'], cfg['data']['normalize_std'], train=False
    )
    train_loader = DataLoader(train_ds, batch_size=cfg['train']['batch_size'], shuffle=True, num_workers=cfg['data']['num_workers'])
    val_loader = DataLoader(val_ds, batch_size=cfg['train']['batch_size'], shuffle=False, num_workers=cfg['data']['num_workers'])
    return train_loader, val_loader


def evaluate(model, loader, device):
    model.eval()
    dices, ious = [], []
    logits_cache, labels_cache = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch['image'].to(device)
            y = batch['mask'].to(device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            preds = torch.argmax(logits, dim=1)
            for p, t in zip(preds, y):
                dices.append(dice_score(p, t))
                ious.append(iou_score(p, t))
            pooled_logits = torch.mean(logits, dim=(2, 3))
            pooled_labels = (torch.mean(y.float(), dim=(1, 2)) > 0.01).long()
            logits_cache.append(pooled_logits.cpu())
            labels_cache.append(pooled_labels.cpu())
    return {'dice': sum(dices) / max(1, len(dices)), 'iou': sum(ious) / max(1, len(ious))}, logits_cache, labels_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg['seed'])

    out_dir = ensure_dir(cfg['output_dir'])
    ckpt_dir = ensure_dir(Path(out_dir) / 'checkpoints')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader = build_loaders(cfg)
    model = HATUNet(**cfg['model']).to(device)
    criterion = CompositeSegmentationLoss(cfg['train']['dice_weight'], cfg['train']['boundary_weight'])
    optimizer = AdamW(model.parameters(), lr=cfg['train']['learning_rate'], weight_decay=cfg['train']['weight_decay'])
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg['train']['amp']) and device.type == 'cuda')

    best_dice = -1.0
    patience = 0
    history = []

    for epoch in range(cfg['train']['epochs']):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{cfg["train"]["epochs"]}')
        for batch in pbar:
            x = batch['image'].to(device)
            y = batch['mask'].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(cfg['train']['amp']) and device.type == 'cuda'):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}')

        metrics, logits_cache, labels_cache = evaluate(model, val_loader, device)
        epoch_rec = {'epoch': epoch + 1, 'train_loss': running_loss / max(1, len(train_loader)), **metrics}
        history.append(epoch_rec)
        print(epoch_rec)

        if metrics['dice'] > best_dice:
            best_dice = metrics['dice']
            patience = 0
            torch.save({'model': model.state_dict(), 'config': cfg}, ckpt_dir / cfg['train']['checkpoint_name'])
            ts = TemperatureScaler()
            temperature = ts.fit(logits_cache, labels_cache)
            save_json({'temperature': temperature}, Path(out_dir) / 'temperature.json')
        else:
            patience += 1
            if patience >= cfg['train']['early_stopping_patience']:
                print('Early stopping triggered.')
                break

    save_json(history, Path(out_dir) / 'train_history.json')
    print(f'Best Dice: {best_dice:.4f}')


if __name__ == '__main__':
    main()
