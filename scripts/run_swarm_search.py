from __future__ import annotations

import argparse
import copy
import subprocess
import tempfile
from pathlib import Path
import yaml

from src.utils.config import load_config
from src.optimization.swarm_search import PSOSearch


def score_config(base_cfg_path: str, params: dict) -> float:
    cfg = load_config(base_cfg_path)
    cfg['train']['learning_rate'] = float(params['learning_rate'])
    cfg['train']['dice_weight'] = float(params['dice_weight'])
    cfg['train']['boundary_weight'] = float(params['boundary_weight'])
    cfg['model']['dropout'] = float(params['dropout'])
    cfg['postprocessing']['min_area'] = int(params['min_area'])
    cfg['train']['epochs'] = min(cfg['train']['epochs'], 5)
    cfg['output_dir'] = 'outputs_swarm_tmp'

    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False) as f:
        yaml.safe_dump(cfg, f)
        tmp_path = f.name

    cmd = ['python', 'scripts/train.py', '--config', tmp_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        return 1e6

    history_path = Path(cfg['output_dir']) / 'train_history.json'
    import json
    hist = json.loads(history_path.read_text())
    best_dice = max(item['dice'] for item in hist)
    return 1.0 - best_dice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)

    search = PSOSearch(
        cfg['swarm']['search_space'],
        cfg['swarm']['particles'],
        cfg['swarm']['pso_w'],
        cfg['swarm']['pso_c1'],
        cfg['swarm']['pso_c2'],
        lambda p: score_config(args.config, p),
    )
    best_params, best_score = search.run(cfg['swarm']['iterations'])
    print('Best params:', best_params)
    print('Best score:', best_score)


if __name__ == '__main__':
    main()
