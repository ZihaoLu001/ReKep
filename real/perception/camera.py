"""Camera backends producing the upstream OGCamera observation contract:

    {rgb (H,W,3 uint8), depth (H,W float32 z-depth m), points (H,W,3 float32
     WORLD frame), seg (H,W int), intrinsic (3,3), extrinsic (4,4 world->cam)}

World frame = robot base frame; T_base_camera comes from the lab's
touch-validated hand-eye calibration.
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .. import frames
from .masks import propose_seg


def camera_transforms(cam_config):
    """Returns (T_base_cam 4x4 cam->base, K 3x3, width, height)."""
    pos = np.asarray(cam_config['extrinsics_pos'], dtype=np.float64)
    quat_wxyz = np.asarray(cam_config['extrinsics_quat_wxyz'], dtype=np.float64)
    T = np.eye(4)
    T[:3, :3] = R.from_quat(frames.quat_wxyz_to_xyzw(quat_wxyz)).as_matrix()
    T[:3, 3] = pos
    K = np.asarray(cam_config['intrinsics'], dtype=np.float64)
    width, height = cam_config['resolution']
    return T, K, int(width), int(height)


class MockCamera:
    """Renders the MockScene; caches by scene version. Uses the real ZED
    intrinsics/extrinsics scaled to a smaller render resolution."""

    RENDER_W, RENDER_H = 640, 360

    def __init__(self, cam_config, scene, table_z):
        T_base_cam, K, width, _ = camera_transforms(cam_config)
        scale = self.RENDER_W / width
        self.K = K.copy()
        self.K[:2, :] *= scale
        self.T_base_cam = T_base_cam
        self.extrinsic = np.linalg.inv(T_base_cam)  # world->cam
        self.scene = scene
        self.table_z = table_z
        self._cache_version = -1
        self._cache = None

    def _render(self):
        if self.scene.version != self._cache_version:
            rgb, depth, points, seg = self.scene.render(
                self.T_base_cam[:3, 3], self.T_base_cam[:3, :3],
                self.K, self.RENDER_W, self.RENDER_H)
            self._cache = (rgb, depth, points, seg)
            self._cache_version = self.scene.version
        return self._cache

    def get_obs(self):
        rgb, depth, points, seg = self._render()
        # Merge room background (0) into the table id (1): one large
        # non-object mask that the upstream max_mask_ratio filter skips.
        seg = np.where(seg == 0, 1, seg)
        return {
            'rgb': rgb.copy(),
            'depth': depth,
            'points': points,
            'seg': seg,
            'intrinsic': self.K,
            'extrinsic': self.extrinsic,
        }

    def get_rgb(self):
        return self._render()[0]


class ZEDCamera:
    """Fixed ZED 2i over pyzed.  Depth is back-projected manually with the
    factory-rectified left-camera K (OpenCV pixel convention -- consistent
    with the hand-eye calibration), then mapped to the base frame."""

    def __init__(self, cam_config, table_z, seg_backend='geometric'):
        self.T_base_cam, self.K_cfg, self.width, self.height = camera_transforms(cam_config)
        self.extrinsic = np.linalg.inv(self.T_base_cam)
        self.table_z = table_z
        self.seg_backend = seg_backend
        self.depth_mode = cam_config.get('depth_mode', 'NEURAL')
        self.zed_serial = cam_config.get('zed_serial')
        self._zed = None

    def connect(self):
        import pyzed.sl as sl
        self._sl = sl
        init = sl.InitParameters()
        init.camera_resolution = sl.RESOLUTION.HD720
        init.depth_mode = getattr(sl.DEPTH_MODE, self.depth_mode)
        init.coordinate_units = sl.UNIT.METER
        if self.zed_serial:
            init.set_from_serial_number(int(self.zed_serial))
        zed = sl.Camera()
        status = zed.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'ZED open failed: {status}')
        # Use the live factory-rectified K; warn if it drifts from the
        # calibration-time K stored in the config.
        calib = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        self.K = np.array([[calib.fx, 0, calib.cx], [0, calib.fy, calib.cy], [0, 0, 1.0]])
        if not np.allclose(self.K, self.K_cfg, atol=2.0):
            print(f'[zed] WARNING: live intrinsics differ from config:\n{self.K}\nvs\n{self.K_cfg}')
        self._zed = zed
        self._img = sl.Mat()
        self._depth = sl.Mat()
        self._rt = sl.RuntimeParameters()

    def _grab(self, retries=3):
        sl = self._sl
        for _ in range(retries):
            if self._zed.grab(self._rt) == sl.ERROR_CODE.SUCCESS:
                return True
        return False

    def get_obs(self):
        if self._zed is None:
            self.connect()
        sl = self._sl
        if not self._grab():
            raise RuntimeError('ZED grab failed after retries')
        self._zed.retrieve_image(self._img, sl.VIEW.LEFT)
        self._zed.retrieve_measure(self._depth, sl.MEASURE.DEPTH)
        bgra = self._img.get_data()
        rgb = np.ascontiguousarray(bgra[..., 2::-1])  # BGRA -> RGB
        depth = np.asarray(self._depth.get_data(), dtype=np.float32)
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        # Back-project to camera frame, then to world (= base) frame.
        u, v = np.meshgrid(np.arange(self.width), np.arange(self.height))
        z = depth
        x = (u - self.K[0, 2]) / self.K[0, 0] * z
        y = (v - self.K[1, 2]) / self.K[1, 1] * z
        p_cam = np.stack([x, y, z], axis=-1)
        points = p_cam @ self.T_base_cam[:3, :3].T + self.T_base_cam[:3, 3]
        points[depth <= 0] = np.array([0.0, 0.0, -10.0])  # invalid: far below workspace
        seg = propose_seg(rgb, points, self.table_z, backend=self.seg_backend)
        self._last_rgb = rgb
        return {
            'rgb': rgb,
            'depth': depth,
            'points': points.astype(np.float32),
            'seg': seg,
            'intrinsic': self.K,
            'extrinsic': self.extrinsic,
        }

    def get_rgb(self):
        """Lightweight video frame: image only, no depth back-projection or
        segmentation.  Called every control tick; a dropped frame returns the
        previous one instead of aborting the episode."""
        if self._zed is None:
            self.connect()
        sl = self._sl
        if not self._grab(retries=1):
            return getattr(self, '_last_rgb', None)
        self._zed.retrieve_image(self._img, sl.VIEW.LEFT)
        rgb = np.ascontiguousarray(self._img.get_data()[..., 2::-1])
        self._last_rgb = rgb
        return rgb
