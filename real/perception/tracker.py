"""Keypoint tracking for closed-loop replanning.

- Dinov2Tracker: the paper's own method (Appendix A.7) reduced to a single
  fixed camera: per-keypoint reference DINOv2 features aggregated at
  registration, per-frame cosine-similarity matching (top-k with cutoff),
  median-deviation outlier rejection, temporal smoothing.  The paper used 2-3
  cameras and still reported the tracker as its largest error source; with one
  camera expect worse under occlusion.  Keypoints on the grasped object are
  NOT tracked visually -- ReKepRealEnv propagates them rigidly with the EE
  (the paper's rigidity assumption), so in-hand occlusion is free.
- OracleTracker: ground truth from the MockScene (dry runs / plumbing tests).
"""

from collections import deque

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate


def dino_feature_map(model, rgb, device):
    """Per-pixel DINOv2 features, replicating the upstream proposer's recipe
    (resize to patch multiples, /255, bilinear upsample back). Returns a
    torch tensor [H*W, D] on the device."""
    H, W = rgb.shape[:2]
    patch = 14
    ph, pw = H // patch, W // patch
    resized = cv2.resize(rgb, (pw * patch, ph * patch)).astype(np.float32) / 255.0
    tens = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(device)
    with torch.inference_mode():
        feats = model.forward_features(tens)['x_norm_patchtokens']
    grid = feats.reshape(1, ph, pw, -1).permute(0, 3, 1, 2)
    up = interpolate(grid, size=(H, W), mode='bilinear').permute(0, 2, 3, 1).squeeze(0)
    return up.reshape(-1, up.shape[-1])


class Dinov2Tracker:

    def __init__(self, tracker_config, device='cuda', model=None):
        self.cfg = tracker_config
        self.device = torch.device(device)
        self.model = model if model is not None else torch.hub.load(
            'facebookresearch/dinov2', 'dinov2_vits14').eval().to(self.device)
        self.ref_features = None       # [N, D] torch
        self.positions = None          # [N, 3] np
        self.object_ids = None         # [N] int (seg id at registration)
        self._history = None

    def register(self, keypoints, rgb, points, seg):
        keypoints = np.asarray(keypoints, dtype=np.float64)
        feats = dino_feature_map(self.model, rgb, self.device)
        pts_flat = points.reshape(-1, 3)
        seg_flat = seg.reshape(-1)
        radius = float(self.cfg.get('register_radius', 0.02))
        refs, obj_ids = [], []
        pts_t = torch.from_numpy(np.nan_to_num(pts_flat, nan=1e6)).to(self.device).float()
        for kp in keypoints:
            d = torch.linalg.norm(pts_t - torch.tensor(kp, device=self.device).float(), dim=1)
            near = torch.nonzero(d < radius).squeeze(-1)
            if len(near) == 0:
                near = torch.topk(d, k=20, largest=False).indices
            ref = feats[near].mean(dim=0)
            refs.append(ref / ref.norm())
            near_ids = seg_flat[near.cpu().numpy()]
            obj_only = near_ids[near_ids >= 2]  # ignore table/background pixels
            vote_pool = obj_only if len(obj_only) else near_ids
            ids, counts = np.unique(vote_pool, return_counts=True)
            obj_ids.append(int(ids[np.argmax(counts)]))
        self.ref_features = torch.stack(refs)
        self.positions = keypoints.copy()
        self.object_ids = np.array(obj_ids)
        self._history = [deque([kp.copy()], maxlen=int(self.cfg.get('smooth_window', 10)))
                         for kp in keypoints]

    def track(self, rgb, points, skip_indices=()):
        feats = dino_feature_map(self.model, rgb, self.device)
        feats = feats / feats.norm(dim=1, keepdim=True)
        sim = self.ref_features @ feats.T          # [N, H*W]
        pts_flat = points.reshape(-1, 3)
        top_k = int(self.cfg.get('match_top_k', 100))
        cutoff = float(self.cfg.get('cosine_cutoff', 0.6))
        m = float(self.cfg.get('outlier_m', 2.0))
        vals, pix = torch.topk(sim, k=top_k, dim=1)
        vals = vals.cpu().numpy()
        pix = pix.cpu().numpy()
        for i in range(len(self.positions)):
            if i in skip_indices:
                continue
            keep = vals[i] > cutoff
            if not np.any(keep):
                continue  # lost this frame: hold last position
            cand = pts_flat[pix[i][keep]]
            cand = cand[np.isfinite(cand).all(axis=1) & (cand[:, 2] > -5.0)]
            if len(cand) == 0:
                continue
            med = np.median(cand, axis=0)
            dev = np.linalg.norm(cand - med, axis=1)
            mad = np.median(dev) + 1e-9
            inliers = cand[dev < m * mad] if np.any(dev < m * mad) else cand
            self._history[i].append(np.median(inliers, axis=0))
            self.positions[i] = np.mean(self._history[i], axis=0)
        return self.positions.copy()

    def override_position(self, idx, pos):
        """Rigid in-hand propagation writes through here so smoothing and the
        visual re-acquisition after release stay consistent."""
        self.positions[idx] = pos
        self._history[idx].clear()
        self._history[idx].append(np.asarray(pos, dtype=np.float64))

    def keypoint_object(self, idx):
        return int(self.object_ids[idx])


class OracleTracker:

    def __init__(self, scene):
        self.scene = scene
        self._object_ids = []

    def register(self, keypoints, rgb=None, points=None, seg=None):
        self._object_ids = [self.scene.register_keypoint(kp) for kp in keypoints]

    def track(self, rgb=None, points=None, skip_indices=()):
        return self.scene.keypoint_positions()

    def override_position(self, idx, pos):
        pass  # ground truth already follows attachment

    def keypoint_object(self, idx):
        obj = self.scene.keypoint_object(idx)
        return -1 if obj is None else int(obj)
