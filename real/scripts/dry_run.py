"""End-to-end hardware-free dry run: mock robot + mock camera + oracle
tracker + the hand-authored cached constraint program.

Verifies the full closed loop (keypoint registration, stage FSM, subgoal +
path solvers, interpolation, servoing, grasp/release, in-hand keypoint
propagation) and asserts the task physically succeeded in the mock scene:
the red eraser ends resting on top of the blue box.

Run from the repository root:
    OPENAI_API_KEY=dummy python real/scripts/dry_run.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

os.environ.setdefault('OPENAI_API_KEY', 'dummy-key-for-cached-run')

from real.main_real import Main, CONFIG_PATH  # noqa: E402
from utils import get_config  # noqa: E402


def main():
    cfg = get_config(config_path=CONFIG_PATH)
    assert cfg['env']['tracker']['backend'] in ('oracle', 'dinov2')
    # Force the plumbing-test configuration.
    cfg['env']['tracker']['backend'] = 'oracle'

    import real.main_real as mr
    orig_get_config = mr.get_config
    mr.get_config = lambda config_path=None: cfg

    try:
        runner = Main(visualize=False, robot_backend='mock', camera_backend='mock')
    finally:
        mr.get_config = orig_get_config

    program_dir = os.path.join(os.path.dirname(__file__), '..', 'configs', 'cached_program_mock')
    runner.perform_task('put the red eraser on top of the blue box',
                        rekep_program_dir=program_dir)

    scene = runner.env.robot.scene
    eraser = scene.objects[0]
    box = scene.objects[1]
    eraser_c = eraser.T[:3, 3]
    box_top = box.T[:3, 3] + np.array([0, 0, box.half[2]])
    xy_err = np.linalg.norm(eraser_c[:2] - box_top[:2])
    z_err = abs((eraser_c[2] - eraser.half[2]) - box_top[2])
    held = scene.attached_idx is not None
    print(f'\n=== DRY RUN RESULT ===')
    print(f'eraser center: {eraser_c.round(4)}')
    print(f'box top:       {box_top.round(4)}')
    print(f'xy error: {xy_err*1000:.1f} mm | bottom-to-top gap: {z_err*1000:.1f} mm | still held: {held}')
    ok = (xy_err < 0.05) and (z_err < 0.015) and not held
    print('DRY RUN: PASS' if ok else 'DRY RUN: FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
