"""Object mask proposal for the single fixed RGB-D camera.

The upstream keypoint proposer consumes a per-pixel integer id map ('seg').
Two backends:

- 'geometric' (default, no extra models): tabletop foreground = points above
  the measured table plane, clustered into connected objects with DBSCAN on
  their world xy coordinates.  Robust for sparse tabletop scenes given the
  touch-validated extrinsics.
- 'sam': automatic mask generation with MobileSAM (optional dependency
  `mobile_sam` + checkpoint), closer to the paper's SAM-based proposal.
"""

import numpy as np


def _geometric_seg(rgb, points, table_z, fg_height=0.008, eps=0.03, min_samples=40):
    from sklearn.cluster import DBSCAN
    H, W = points.shape[:2]
    # id 1 = everything that is not an object (table + background), so the
    # upstream max_mask_ratio filter skips it as one large mask; objects 2+.
    # (Clustering featureless background can stall upstream's un-capped
    # kmeans loop and never yields useful keypoints.)
    seg = np.ones((H, W), dtype=np.int32)
    z = points[..., 2]
    fg = (z > table_z + fg_height) & (z < table_z + 0.5) & np.isfinite(z)
    idx = np.argwhere(fg)
    if len(idx) == 0:
        return seg
    # Subsample for DBSCAN, then assign every fg pixel to the nearest cluster.
    sub = idx[:: max(1, len(idx) // 20000)]
    xy = points[sub[:, 0], sub[:, 1], :2]
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(xy)
    valid = labels >= 0
    if not np.any(valid):
        return seg
    from scipy.spatial import cKDTree
    tree = cKDTree(xy[valid])
    all_xy = points[idx[:, 0], idx[:, 1], :2]
    dist, nearest = tree.query(all_xy, distance_upper_bound=0.05)
    lab = np.full(len(idx), -1)
    ok = np.isfinite(dist)
    lab[ok] = labels[valid][nearest[ok]]
    seg[idx[ok & (lab >= 0), 0], idx[ok & (lab >= 0), 1]] = lab[ok & (lab >= 0)] + 2
    return seg


def _sam_seg(rgb, points, table_z):
    import torch
    from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator
    import os
    ckpt = os.environ.get('MOBILE_SAM_CKPT', os.path.expanduser('~/.cache/mobile_sam.pt'))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sam = sam_model_registry['vit_t'](checkpoint=ckpt).to(device).eval()
    masks = SamAutomaticMaskGenerator(sam).generate(rgb)
    masks = sorted(masks, key=lambda m: m['area'], reverse=True)[:16]
    seg = np.zeros(rgb.shape[:2], dtype=np.int32)
    for i, m in enumerate(masks):
        seg[m['segmentation'] & (seg == 0)] = i + 1
    return seg


def propose_seg(rgb, points, table_z, backend='geometric'):
    if backend == 'sam':
        return _sam_seg(rgb, points, table_z)
    return _geometric_seg(rgb, points, table_z)
