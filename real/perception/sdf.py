"""Voxel SDF of the workspace from the single fixed RGB-D camera.

Upstream contract (environment.get_sdf_voxels): grid spanning exactly
bounds_min -> bounds_max, shape ceil((max-min)/res) per axis (x, y, z order),
sign convention POSITIVE INSIDE obstacles, negative in free space, meters.
Robot arm and any grasped object must be excluded.

Single-camera compromise vs the paper's multi-camera nvblox ESDF: obstacles
are the observed foreground surface voxels (points above the table plane),
slightly dilated; space shadowed by objects is treated as free.  The table
itself is excluded (as in the sim config, whose workspace floor sits at the
table surface); table protection is the robot-level hard z-floor.
"""

import numpy as np
from scipy import ndimage


def compute_sdf_voxels(points, bounds_min, bounds_max, resolution, table_z,
                       exclude_spheres=(), exclude_boxes=()):
    bounds_min = np.asarray(bounds_min, dtype=np.float64)
    bounds_max = np.asarray(bounds_max, dtype=np.float64)
    shape = np.ceil((bounds_max - bounds_min) / resolution).astype(int)
    occ = np.zeros(shape, dtype=bool)

    pts = points.reshape(-1, 3)
    valid = np.isfinite(pts).all(axis=1) & (pts[:, 2] > table_z + 0.008)
    pts = pts[valid]
    inside = np.all((pts >= bounds_min) & (pts < bounds_max - 1e-9), axis=1)
    pts = pts[inside]
    if len(pts):
        idx = np.floor((pts - bounds_min) / resolution).astype(int)
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        occ = ndimage.binary_dilation(occ, iterations=1)

    if np.any(occ) and (len(exclude_spheres) or len(exclude_boxes)):
        # Clear each sphere via a local cube slice (cheap even for many
        # spheres); ball masks are cached per voxel radius.
        ball_cache = {}
        for center, radius in exclude_spheres:
            r_vox = int(np.ceil(radius / resolution))
            if r_vox not in ball_cache:
                ax = np.arange(-r_vox, r_vox + 1)
                bx, by, bz = np.meshgrid(ax, ax, ax, indexing='ij')
                ball_cache[r_vox] = (bx**2 + by**2 + bz**2) <= r_vox**2
            c = np.floor((np.asarray(center) - bounds_min) / resolution).astype(int)
            lo = np.maximum(c - r_vox, 0)
            hi = np.minimum(c + r_vox + 1, shape)
            if np.any(lo >= hi):
                continue
            ball = ball_cache[r_vox][lo[0] - (c[0] - r_vox):hi[0] - (c[0] - r_vox),
                                     lo[1] - (c[1] - r_vox):hi[1] - (c[1] - r_vox),
                                     lo[2] - (c[2] - r_vox):hi[2] - (c[2] - r_vox)]
            region = occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            region[ball] = False
        for lo_w, hi_w in exclude_boxes:
            lo = np.clip(np.floor((np.asarray(lo_w) - bounds_min) / resolution).astype(int), 0, shape)
            hi = np.clip(np.ceil((np.asarray(hi_w) - bounds_min) / resolution).astype(int), 0, shape)
            occ[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = False

    if not np.any(occ):
        # All free: large negative everywhere (far from any obstacle).
        return np.full(shape, -1.0, dtype=np.float32)

    dist_out = ndimage.distance_transform_edt(~occ) * resolution
    dist_in = ndimage.distance_transform_edt(occ) * resolution
    sdf = np.where(occ, dist_in, -dist_out).astype(np.float32)
    return sdf


def arm_exclusion_spheres(link_points, radius=0.09):
    """Spheres along the arm's link chain (from FlexivIKSolver.link_positions),
    interpolated so consecutive spheres overlap."""
    spheres = []
    for a, b in zip(link_points[:-1], link_points[1:]):
        seg = np.linalg.norm(b - a)
        n = max(2, int(np.ceil(seg / (radius * 0.8))) + 1)
        for t in np.linspace(0, 1, n):
            spheres.append((a + t * (b - a), radius))
    return spheres
