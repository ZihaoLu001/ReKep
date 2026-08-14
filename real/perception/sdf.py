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
        xs = bounds_min[0] + (np.arange(shape[0]) + 0.5) * resolution
        ys = bounds_min[1] + (np.arange(shape[1]) + 0.5) * resolution
        zs = bounds_min[2] + (np.arange(shape[2]) + 0.5) * resolution
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
        for center, radius in exclude_spheres:
            d2 = (gx - center[0])**2 + (gy - center[1])**2 + (gz - center[2])**2
            occ[d2 < radius**2] = False
        for lo, hi in exclude_boxes:
            box = ((gx >= lo[0]) & (gx <= hi[0]) & (gy >= lo[1]) & (gy <= hi[1])
                   & (gz >= lo[2]) & (gz <= hi[2]))
            occ[box] = False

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
