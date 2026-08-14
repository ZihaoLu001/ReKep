"""Analytic mock scene for hardware-free dry runs.

Renders a synthetic tabletop RGB-D observation by ray casting (table plane +
oriented boxes + floor/back wall), simulates grasp attachment, and provides
ground-truth keypoint tracking (the 'oracle' tracker backend).

The robot arm is NOT rendered; the mock exercises the planning/execution
plumbing, not visual self-occlusion.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from . import frames


class MockObject:

    def __init__(self, name, center, size, color):
        self.name = name
        self.half = np.asarray(size, dtype=np.float64) / 2.0
        self.color = np.asarray(color, dtype=np.float64)
        self.T = np.eye(4)
        self.T[:3, 3] = np.asarray(center, dtype=np.float64)


class MockScene:

    def __init__(self, scene_config, gripper_config):
        self.table_z = float(scene_config['table_z'])
        self.table_x = list(scene_config['table_x_range'])
        self.table_y = list(scene_config['table_y_range'])
        self.objects = [MockObject(o['name'], o['center'], o['size'], o['color'])
                        for o in scene_config['objects']]
        self.air_close = float(gripper_config['air_close_width'])
        self.version = 0
        self.attached_idx = None      # index into self.objects
        self._T_tool_obj = None
        self._keypoints = []          # list of (obj_idx or None, p_local or p_world)

    # ------------------------------------------------------------- physics

    def capture_candidate(self, tool_pose7):
        """Object graspable from the current tool pose, or None."""
        grasp_center = np.asarray(tool_pose7[:3])
        best, best_d = None, 0.04  # 4 cm capture radius
        for i, obj in enumerate(self.objects):
            d = np.linalg.norm(obj.T[:3, 3] - grasp_center)
            if d < best_d:
                best, best_d = i, d
        return best

    def object_grasp_width(self, idx):
        # Approximate extent along the jaw-closing axis for an upright box.
        return 2.0 * float(min(self.objects[idx].half[0], self.objects[idx].half[1]))

    def on_gripper_close(self, tool_pose7, commanded_width):
        """Returns the width the jaws stall at; attaches the object if caught."""
        idx = self.capture_candidate(tool_pose7)
        if idx is None:
            return max(commanded_width, self.air_close)
        w = self.object_grasp_width(idx)
        if commanded_width < w:
            self.attached_idx = idx
            T_tool = frames.pose7_to_homo(tool_pose7)
            self._T_tool_obj = np.linalg.inv(T_tool) @ self.objects[idx].T
            self.version += 1
            return w
        return commanded_width

    def on_gripper_open(self):
        if self.attached_idx is not None:
            obj = self.objects[self.attached_idx]
            # Drop: level the object and settle it onto the highest supporting
            # surface under its footprint (table or another object's top).
            yaw = R.from_matrix(obj.T[:3, :3]).as_euler('zyx')[0]
            obj.T[:3, :3] = R.from_euler('z', yaw).as_matrix()
            support = self.table_z
            for j, other in enumerate(self.objects):
                if j == self.attached_idx:
                    continue
                top = other.T[2, 3] + other.half[2]
                xy_overlap = np.all(np.abs(obj.T[:2, 3] - other.T[:2, 3])
                                    < (obj.half[:2] + other.half[:2]))
                if xy_overlap and top > support and obj.T[2, 3] + 1e-6 >= top:
                    support = top
            obj.T[2, 3] = support + obj.half[2]
            self.attached_idx = None
            self._T_tool_obj = None
            self.version += 1

    def sync_attached(self, tool_pose7):
        if self.attached_idx is not None:
            T_tool = frames.pose7_to_homo(tool_pose7)
            self.objects[self.attached_idx].T = T_tool @ self._T_tool_obj
            self.version += 1

    # ------------------------------------------------------------- keypoints

    def register_keypoint(self, p_world):
        p = np.asarray(p_world, dtype=np.float64)
        for i, obj in enumerate(self.objects):
            p_local = np.linalg.inv(obj.T) @ np.append(p, 1.0)
            if np.all(np.abs(p_local[:3]) <= obj.half + 0.01):
                self._keypoints.append((i, p_local[:3].copy()))
                return i
        self._keypoints.append((None, p.copy()))
        return None

    def keypoint_positions(self):
        out = []
        for obj_idx, p in self._keypoints:
            if obj_idx is None:
                out.append(p)
            else:
                T = self.objects[obj_idx].T
                out.append(T[:3, :3] @ p + T[:3, 3])
        return np.array(out)

    def keypoint_object(self, idx):
        return self._keypoints[idx][0]

    def object_points(self, idx, n=200):
        """Surface point sample of an object (for held-object collision cloud)."""
        obj = self.objects[idx]
        rng = np.random.default_rng(0)
        pts = rng.uniform(-obj.half, obj.half, size=(n, 3))
        axis = rng.integers(0, 3, size=n)
        sign = rng.choice([-1.0, 1.0], size=n)
        pts[np.arange(n), axis] = sign * obj.half[axis]
        return (obj.T[:3, :3] @ pts.T).T + obj.T[:3, 3]

    # ------------------------------------------------------------- rendering

    def render(self, cam_pos, R_wc, K, width, height):
        """Ray-cast RGB-D from a pinhole camera. Returns rgb, z-depth, world
        points, seg (0 room, 1 table, 2+i object i)."""
        u, v = np.meshgrid(np.arange(width), np.arange(height))
        dirs_cam = np.stack([(u - K[0, 2]) / K[0, 0],
                             (v - K[1, 2]) / K[1, 1],
                             np.ones_like(u, dtype=np.float64)], axis=-1)
        norm = np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_cam_n = dirs_cam / norm
        dirs_w = dirs_cam_n @ R_wc.T
        o = cam_pos

        t_best = np.full((height, width), np.inf)
        seg = np.zeros((height, width), dtype=np.int32)
        color = np.zeros((height, width, 3))

        def consider(t, mask, seg_id, col):
            upd = mask & (t < t_best)
            t_best[upd] = t[upd]
            seg[upd] = seg_id
            color[upd] = col[upd] if col.ndim == 3 else col

        # Table plane (finite extent).
        dz = dirs_w[..., 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (self.table_z - o[2]) / dz
        p = o + t[..., None] * dirs_w
        on_table = (t > 0.05) & (p[..., 0] >= self.table_x[0]) & (p[..., 0] <= self.table_x[1]) \
            & (p[..., 1] >= self.table_y[0]) & (p[..., 1] <= self.table_y[1])
        wood = np.array([150.0, 120.0, 90.0]) * (0.85 + 0.15 * np.cos(40 * p[..., 0] + 23 * p[..., 1]))[..., None]
        consider(np.where(np.isfinite(t), t, np.inf), on_table, 1, wood)

        # Floor far below + back wall so every ray hits something.
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (-0.60 - o[2]) / dz
        consider(np.where(np.isfinite(t) & (t > 0.05), t, np.inf),
                 np.isfinite(t) & (t > 0.05), 0, np.array([70.0, 70.0, 75.0]))
        dx = dirs_w[..., 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            t = (1.8 - o[0]) / dx
        consider(np.where(np.isfinite(t) & (t > 0.05), t, np.inf),
                 np.isfinite(t) & (t > 0.05), 0, np.array([90.0, 90.0, 95.0]))

        # Oriented boxes (slab method in object frame).
        for i, obj in enumerate(self.objects):
            R_ow = obj.T[:3, :3]
            o_l = R_ow.T @ (o - obj.T[:3, 3])
            d_l = dirs_w @ R_ow
            with np.errstate(divide='ignore', invalid='ignore'):
                inv = 1.0 / d_l
                t1 = (-obj.half - o_l) * inv
                t2 = (obj.half - o_l) * inv
            tmin = np.max(np.minimum(t1, t2), axis=-1)
            tmax = np.min(np.maximum(t1, t2), axis=-1)
            hit = (tmax >= tmin) & (tmax > 0.05) & np.isfinite(tmin)
            t_obj = np.where(tmin > 0.05, tmin, tmax)
            p_l = o_l + t_obj[..., None] * d_l
            checker = (np.floor(p_l[..., 0] * 120) + np.floor(p_l[..., 1] * 120)
                       + np.floor(p_l[..., 2] * 120)) % 2
            shade = (0.75 + 0.25 * checker)[..., None]
            consider(np.where(hit, t_obj, np.inf), hit, 2 + i, obj.color * shade)

        points = o + t_best[..., None] * dirs_w
        zdepth = t_best * dirs_cam_n[..., 2]
        # Deterministic per-pixel noise: keeps DINOv2 features non-degenerate
        # on the flat synthetic surfaces (feature-space clustering hangs on
        # exactly-uniform textures).
        noise = np.random.default_rng(7).normal(0, 6.0, size=color.shape)
        rgb = np.clip(color + noise, 0, 255).astype(np.uint8)
        return rgb, zdepth.astype(np.float32), points.astype(np.float32), seg
