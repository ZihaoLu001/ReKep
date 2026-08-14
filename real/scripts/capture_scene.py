"""Capture one ZED observation packet (rgb/depth/points/seg/K/extrinsics)
to an .npz for offline keypoint-proposal and tracking tests.

    python real/scripts/capture_scene.py --out scene_001.npz
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from utils import get_config  # noqa: E402
from real.main_real import CONFIG_PATH  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, required=True)
    args = parser.parse_args()

    cfg = get_config(config_path=CONFIG_PATH)['env']
    from real.perception.camera import ZEDCamera
    cam = ZEDCamera(cfg['camera'][0], cfg['table_z'])
    obs = cam.get_obs()
    np.savez_compressed(args.out, **obs)
    print(f'saved {args.out}: rgb {obs["rgb"].shape}, '
          f'{len(np.unique(obs["seg"])) - 1} foreground masks')


if __name__ == '__main__':
    main()
