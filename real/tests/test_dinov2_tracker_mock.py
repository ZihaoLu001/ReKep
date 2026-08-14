"""DINOv2 single-view tracker sanity on the mock scene: register keypoints,
move an object, verify tracked positions follow within coarse tolerance
(patch size 14 px at ~0.9 m ≈ 2-3 cm; this validates plumbing + rough
accuracy, not paper-level tracking quality)."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

torch = pytest.importorskip('torch')
if not torch.cuda.is_available():
    pytest.skip('needs CUDA', allow_module_level=True)

from utils import get_config
from real.main_real import CONFIG_PATH
from real.mock_scene import MockScene
from real.perception.camera import MockCamera
from real.perception.tracker import Dinov2Tracker


def test_dinov2_tracker_follows_moved_object():
    cfg = get_config(config_path=CONFIG_PATH)
    scene = MockScene(cfg['mock_scene'], cfg['env']['gripper'])
    camera = MockCamera(cfg['env']['camera'][0], scene, cfg['env']['table_z'])
    obs = camera.get_obs()

    eraser_top = np.array([0.55, -0.12, -0.001])
    box_top = np.array([0.55, 0.14, 0.029])
    tracker = Dinov2Tracker(cfg['env']['tracker'], device='cuda')
    tracker.register(np.stack([eraser_top, box_top]), obs['rgb'], obs['points'], obs['seg'])
    assert tracker.keypoint_object(0) == 2  # eraser seg id
    assert tracker.keypoint_object(1) == 3  # box seg id

    # Static frame: tracked positions should stay close to registration.
    pos = tracker.track(obs['rgb'], obs['points'])
    assert np.linalg.norm(pos[0] - eraser_top) < 0.04
    assert np.linalg.norm(pos[1] - box_top) < 0.05

    # Move the eraser 6 cm in -x; the smoothing window needs several frames.
    scene.objects[0].T[0, 3] -= 0.06
    scene.version += 1
    obs2 = camera.get_obs()
    for _ in range(10):
        pos = tracker.track(obs2['rgb'], obs2['points'])
    moved_expected = eraser_top + np.array([-0.06, 0, 0])
    err_moved = np.linalg.norm(pos[0] - moved_expected)
    err_static = np.linalg.norm(pos[1] - box_top)
    print(f'tracker error after move: eraser {err_moved*1000:.1f} mm, box {err_static*1000:.1f} mm')
    assert err_moved < 0.05, f'eraser keypoint did not follow: {err_moved*1000:.1f} mm off'
    assert err_static < 0.05
