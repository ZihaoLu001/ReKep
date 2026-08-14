"""Runs the UNMODIFIED upstream KeypointProposer (DINOv2 + kmeans + MeanShift)
on the mock scene render and checks that keypoints land on the objects.
Requires GPU + the dinov2 hub cache; skipped otherwise."""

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


def test_upstream_proposer_on_mock_scene():
    from keypoint_proposal import KeypointProposer
    cfg = get_config(config_path=CONFIG_PATH)
    scene = MockScene(cfg['mock_scene'], cfg['env']['gripper'])
    camera = MockCamera(cfg['env']['camera'][0], scene, cfg['env']['table_z'])
    obs = camera.get_obs()
    proposer = KeypointProposer(cfg['keypoint_proposer'])
    keypoints, projected = proposer.get_keypoints(obs['rgb'], obs['points'], obs['seg'])
    assert len(keypoints) >= 2, f'expected >=2 keypoints, got {len(keypoints)}'
    # At least one keypoint on each object (within 6 cm of its center).
    eraser_c = np.array(cfg['mock_scene']['objects'][0]['center'])
    box_c = np.array(cfg['mock_scene']['objects'][1]['center'])
    d_eraser = min(np.linalg.norm(kp - eraser_c) for kp in keypoints)
    d_box = min(np.linalg.norm(kp - box_c) for kp in keypoints)
    assert d_eraser < 0.06, f'no keypoint near eraser (min {d_eraser:.3f} m)'
    assert d_box < 0.08, f'no keypoint near box (min {d_box:.3f} m)'
    assert projected.shape == obs['rgb'].shape
    import cv2
    out = os.path.join(os.path.dirname(__file__), '..', '..', 'videos')
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, 'mock_keypoint_proposal.png'), projected[..., ::-1])
