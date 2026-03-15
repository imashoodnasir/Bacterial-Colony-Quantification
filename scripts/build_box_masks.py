from __future__ import annotations

import argparse
from src.data.annotation_utils import build_masks_from_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_dir', required=True)
    parser.add_argument('--annotations', required=True)
    parser.add_argument('--output_dir', required=True)
    parser.add_argument('--mode', default='ellipse', choices=['ellipse', 'rectangle'])
    args = parser.parse_args()
    build_masks_from_csv(args.images_dir, args.annotations, args.output_dir, mode=args.mode)
    print('Masks generated successfully.')


if __name__ == '__main__':
    main()
