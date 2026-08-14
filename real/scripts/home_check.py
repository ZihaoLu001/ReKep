"""Attended bring-up check.

Commands NO ARM MOTION, but is not fully passive: connect() clears faults,
energizes the arm, switches the active tool, and initializes the GN01
gripper (THE JAWS PHYSICALLY CYCLE once).  Keep hands clear of the gripper.

Connects to the robot and camera, then verifies against the calibrated
values in real_config.yaml:
  1. joint posture vs the calibrated home (warn > home_tolerance_rad)
  2. RDK TCP pose vs FK of the measured joints through our Rizon4s model
     (verifies the active tool is the calibrated GN01 grasp center)
  3. gripper telemetry (width readable, near the calibrated open width)
  4. ZED live intrinsics vs the calibration-time intrinsics
  5. table height: median z of points in the table region vs table_z

Run on the robot-network host:
    python real/scripts/home_check.py [--no-camera]
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from utils import get_config  # noqa: E402
from real.main_real import CONFIG_PATH  # noqa: E402
from real.ik import FlexivIKSolver  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-camera', action='store_true')
    args = parser.parse_args()

    cfg = get_config(config_path=CONFIG_PATH)['env']
    ik = FlexivIKSolver(reset_joint_pos=cfg['robot']['reset_joint_pos'])

    from real.robot.flexiv import FlexivRobot
    robot = FlexivRobot(cfg['robot'], cfg['bounds_min'], cfg['bounds_max'])
    robot.connect()
    try:
        q = robot.get_joint_positions()
        drift = np.max(np.abs(q - np.array(cfg['robot']['reset_joint_pos'])))
        print(f'[1] joint drift from calibrated home: {drift:.4f} rad '
              f'({"OK" if drift < cfg["robot"]["home_tolerance_rad"] else "EXCEEDS GATE"})')

        tcp_live = robot.get_tool_pose()
        tcp_fk = ik.fk_tool(q)
        err = np.linalg.norm(tcp_live[:3] - tcp_fk[:3])
        print(f'[2] live TCP vs model FK: {err*1000:.2f} mm '
              f'({"OK" if err < 0.005 else "CHECK ACTIVE TOOL / TCP CALIBRATION"})')

        w = robot.get_gripper_width()
        print(f'[3] gripper width: {w*1000:.1f} mm '
              f'(calibrated open: {cfg["gripper"]["open_width"]*1000:.0f} mm)')
    finally:
        robot.stop()

    if not args.no_camera:
        from real.perception.camera import ZEDCamera
        cam = ZEDCamera(cfg['camera'][0], cfg['table_z'])
        obs = cam.get_obs()
        print(f'[4] intrinsics fx={cam.K[0,0]:.2f} cx={cam.K[0,2]:.2f} '
              f'(config fx={cam.K_cfg[0,0]:.2f} cx={cam.K_cfg[0,2]:.2f})')
        pts = obs['points']
        region = (np.abs(pts[..., 0] - 0.55) < 0.15) & (np.abs(pts[..., 1]) < 0.25) \
            & (np.abs(pts[..., 2] - cfg['table_z']) < 0.05)
        if region.sum() > 500:
            med = float(np.median(pts[region][:, 2]))
            print(f'[5] table height (median of table region): {med:.4f} m '
                  f'(config {cfg["table_z"]:.4f}; '
                  f'{"OK" if abs(med - cfg["table_z"]) < 0.01 else "RECALIBRATE EXTRINSICS/TABLE"})')
        else:
            print('[5] table region not visible enough to verify table height')


if __name__ == '__main__':
    main()
