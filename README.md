# Hybrid Swarm-Optimized Deep Segmentation for Bacterial Colony Quantification (Python)

This repository provides a **complete, practical Python implementation scaffold** for the paper:

**Hybrid Swarm-Optimized Deep Segmentation with Illumination Normalization for Accurate Bacterial Colony Quantification**

The code follows the paper pipeline:

1. Dataset preparation and annotation conversion
2. Preprocessing with denoising, CLAHE, Retinex illumination normalization, and smoothing
3. Hybrid Attention-Transformer segmentation model
4. Composite Dice + boundary loss
5. Optional swarm-based hyperparameter search (PSO / QPSO / DE-PSO)
6. Post-processing with morphology, watershed, and graph-based refinement
7. Counting connected components as final colonies
8. Explainability, uncertainty estimation, and calibration

## Important note about reproducibility

The paper describes several components conceptually but does **not fully specify every engineering detail**, especially:

- bounding-box to mask conversion for the Microbial Colony Recognition dataset
- exact boundary loss implementation
- exact coupling of swarm optimization with neural-network parameter refinement
- full graph-attention refinement details

This implementation therefore provides a **faithful and usable engineering approximation** in Python, while keeping the pipeline aligned with the paper.

## Repository structure

```text
colony_quant_python/
├── configs/
│   └── default.yaml
├── scripts/
│   ├── build_box_masks.py
│   ├── train.py
│   ├── evaluate.py
│   ├── run_swarm_search.py
│   └── infer_single.py
├── src/
│   ├── data/
│   ├── preprocessing/
│   ├── models/
│   ├── losses/
│   ├── optimization/
│   ├── postprocessing/
│   ├── explainability/
│   └── utils/
├── requirements.txt
└── README.md
```

## Expected dataset layout

```text
data/
├── train/
│   ├── images/
│   ├── masks/                 # optional pixel masks
│   └── annotations.csv        # if boxes are used
├── val/
│   ├── images/
│   ├── masks/
│   └── annotations.csv
└── test/
    ├── images/
    ├── masks/
    └── annotations.csv
```

### Annotation CSV format

If you are using box annotations, use a CSV with columns:

```text
image,xmin,ymin,xmax,ymax,class
```

Example:

```csv
plate_001.jpg,34,45,72,81,colony
plate_001.jpg,120,104,155,141,colony
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
pip install -r requirements.txt
```

## Step 1: Build approximate masks from box annotations

This step converts bounding boxes into ellipse-based or disk-like masks and optionally smooths them.

```bash
python scripts/build_box_masks.py \
  --images_dir data/train/images \
  --annotations data/train/annotations.csv \
  --output_dir data/train/masks
```

Repeat for `val` and `test` if needed.

## Step 2: Train the model

```bash
python scripts/train.py --config configs/default.yaml
```

This script handles:
- data loading
- preprocessing
- training
- validation
- checkpoint saving
- optional temperature fitting at the end

## Step 3: Evaluate

```bash
python scripts/evaluate.py --config configs/default.yaml --checkpoint outputs/best_model.pt
```

This computes:
- Dice
- IoU
- MAE for colony counts
- uncertainty summaries
- optional explainability outputs

## Step 4: Run swarm hyperparameter search

```bash
python scripts/run_swarm_search.py --config configs/default.yaml
```

This performs practical **hyperparameter-level optimization** instead of trying to swarm-optimize every neural weight directly, which would be computationally prohibitive.

## Step 5: Single-image inference

```bash
python scripts/infer_single.py \
  --config configs/default.yaml \
  --checkpoint outputs/best_model.pt \
  --image path/to/sample.jpg \
  --save_dir outputs/inference_demo
```

Outputs include:
- preprocessed image
- raw predicted mask
- refined mask
- count overlay
- Grad-CAM heatmap
- uncertainty map

## Main configurable parts

Inside `configs/default.yaml`, you can change:
- image size
- batch size
- learning rate
- Dice / boundary loss weights
- model depth
- attention settings
- Swin-like bottleneck settings
- post-processing thresholds
- swarm search ranges

## Suggestions for exact paper-style experimentation

1. Train baseline U-Net / SegNet / U-Net++ / Attention U-Net / Swin-based versions using the same splits.
2. Train the proposed HAT model.
3. Compare with and without post-processing.
4. Compare with and without swarm optimization.
5. Run cross-dataset validation.
6. Generate explainability maps and uncertainty maps for qualitative figures.

## Outputs

By default the scripts create:

```text
outputs/
├── checkpoints/
├── logs/
├── visualizations/
└── metrics.json
```

## Practical notes

- The graph-refinement module includes a lightweight heuristic fallback and an optional message-passing refinement block. It is intentionally simpler than a full research-grade GAT stack.
- The Swin-inspired bottleneck is implemented as a practical shifted-window transformer block for bottleneck feature maps.
- If GPU memory is limited, reduce the image size, model width, or batch size.

## Citation

If you use this implementation in academic work, please cite the original paper and clearly state any engineering adaptations you made.
