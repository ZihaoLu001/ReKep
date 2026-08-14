"""Phase-0 probe: discover the facts the ReKep port depends on, on the
actually-installed OmniGibson/Isaac Sim, before writing any port code.

Prints:
  1. omnigibson version, Isaac Sim version, gm.DATA_PATH
  2. Fetch robot action layout: controller_order, action_dim,
     controller_action_idx, arm_action_idx, gripper_action_idx
     (ReKep hardcodes a 12-dim vector with base/camera/arm/gripper slices;
     at OG 3.9.1 the order is dataset-defined, so it must be read, not assumed)
  3. Whether the trunk is subsumed by the OSC arm controller
  4. Return types of the getters ReKep calls (torch vs numpy)
  5. Availability of the asset model ids ReKep's scene JSON pins, and the
     current alternatives for pen / pencil_holder / breakfast_table

Run headless:
    OMNIGIBSON_HEADLESS=1 python sim/probe_og.py
"""

import os
import sys

os.environ.setdefault('OMNIGIBSON_HEADLESS', '1')
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isaac6_shims  # noqa: E402

isaac6_shims.stub_lerobot()

import omnigibson as og  # noqa: E402
from omnigibson.macros import gm  # noqa: E402

ISAAC_VERSION = isaac6_shims.install()


def section(title):
    print(f'\n{"=" * 70}\n{title}\n{"=" * 70}', flush=True)


def probe_assets():
    section('3. ASSET MODEL IDS')
    root = os.path.join(gm.DATA_PATH, 'behavior-1k-assets', 'objects')
    print(f'objects root: {root}  exists={os.path.isdir(root)}')
    wanted = {
        'pen': 'gqwdor',
        'pencil_holder': 'muqeud',
        'breakfast_table': 'dnsjnv',
    }
    for category, pinned in wanted.items():
        cdir = os.path.join(root, category)
        if not os.path.isdir(cdir):
            print(f'  {category:18s} CATEGORY MISSING')
            continue
        models = sorted(os.listdir(cdir))
        ok = pinned in models
        print(f'  {category:18s} pinned={pinned} present={ok}  available={models}')


def probe_robot():
    section('2. FETCH ROBOT ACTION LAYOUT')
    cfg = {
        'scene': {'type': 'Scene'},
        'robots': [{
            'type': 'Fetch',
            'obs_modalities': ['rgb', 'depth', 'seg_instance'],
            'controller_config': {
                'base': {'name': 'DifferentialDriveController'},
                'trunk': {'name': 'JointController'},
                'arm_0': {
                    'name': 'OperationalSpaceController',
                    'subsume_controllers': ['trunk'],
                    'kp': 250, 'kp_limits': [50, 400], 'damping_ratio': 0.6,
                },
                'gripper_0': {
                    'name': 'MultiFingerGripperController',
                    'command_input_limits': [0.0, 1.0], 'mode': 'smooth',
                },
                'camera': {'name': 'JointController'},
            },
        }],
    }
    env = og.Environment(configs=cfg)
    robot = env.robots[0]
    arm = robot.default_arm
    print(f'robot class            : {type(robot).__name__}')
    print(f'robot.model            : {getattr(robot, "model", "N/A")}')
    print(f'default_arm            : {arm}')
    print(f'controller_order       : {robot.controller_order}')
    print(f'action_dim             : {robot.action_dim}')
    print(f'controller_action_idx  : { {k: v.tolist() for k, v in robot.controller_action_idx.items()} }')
    print(f'arm_action_idx[{arm}]  : {robot.arm_action_idx[arm].tolist()}')
    print(f'gripper_action_idx[{arm}]: {robot.gripper_action_idx[arm].tolist()}')
    print(f'trunk_control_idx      : {robot.trunk_control_idx.tolist()}')
    print(f'arm_control_idx[{arm}] : {robot.arm_control_idx[arm].tolist()}')
    print(f'reset_joint_pos len    : {len(robot.reset_joint_pos)}')
    print(f'eef_link_names[{arm}]  : {robot.eef_link_names[arm]}')
    print(f'urdf_path              : {getattr(robot, "urdf_path", "N/A")}')
    print(f'has robot_arm_descriptor_yamls: {hasattr(robot, "robot_arm_descriptor_yamls")}')
    osc = robot.controllers.get('arm_' + arm)
    print(f'arm controller         : {type(osc).__name__}')
    print(f'  control dim          : {len(osc.dof_idx)} dofs -> {osc.dof_idx.tolist()}')

    section('4. GETTER RETURN TYPES (torch vs numpy)')
    for name, fn in [
        ('get_position_orientation', lambda: robot.get_position_orientation()),
        ('get_eef_position', lambda: robot.get_eef_position()),
        ('get_eef_orientation', lambda: robot.get_eef_orientation()),
        ('get_joint_positions', lambda: robot.get_joint_positions()),
        ('get_relative_eef_position', lambda: robot.get_relative_eef_position()),
    ]:
        try:
            v = fn()
            t = type(v[0]).__name__ if isinstance(v, tuple) else type(v).__name__
            print(f'  {name:28s} -> {t}')
        except Exception as exc:  # noqa: BLE001
            print(f'  {name:28s} -> ERROR {exc}')

    section('5. is_grasping / usd_utils symbols')
    import omnigibson.utils.usd_utils as uu
    for sym in ['PoseAPI', 'get_world_pose', 'get_world_pose_with_scale',
                'mesh_prim_mesh_to_trimesh_mesh', 'mesh_prim_shape_to_trimesh_mesh']:
        print(f'  usd_utils.{sym:34s} present={hasattr(uu, sym)}')
    from omnigibson.controllers import IsGraspingState
    print(f'  IsGraspingState importable: {IsGraspingState}')
    print(f'  robot.is_grasping()      : {robot.is_grasping()}')
    print(f'  scene.update_initial_file present: {hasattr(env.scene, "update_initial_file")}')
    print(f'  scene.update_initial_file present: {hasattr(env.scene, "update_initial_file")}')

    section('6. CAMERA / RGB-D RENDERING (what ReKep needs)')
    obs, _ = env.get_obs()
    robot_obs = obs[robot.name]
    keys = [k for k in robot_obs.keys()]
    print(f'  robot obs keys: {keys[:8]}')
    for k, v in robot_obs.items():
        if hasattr(v, 'shape'):
            print(f'    {k:38s} {tuple(v.shape)} {v.dtype}')
        elif isinstance(v, dict):
            for k2, v2 in list(v.items())[:4]:
                if hasattr(v2, 'shape'):
                    print(f'    {k}/{k2:30s} {tuple(v2.shape)} {v2.dtype}')


def main():
    section('1. VERSIONS AND PATHS')
    print(f'omnigibson    : {og.__version__}')
    print(f'isaac sim     : {ISAAC_VERSION}')
    try:
        import isaacsim
        print(f'isaacsim      : {isaacsim.__version__ if hasattr(isaacsim, "__version__") else "imported"}')
    except Exception as exc:  # noqa: BLE001
        print(f'isaacsim      : import failed: {exc}')
    import torch as th
    print(f'torch         : {th.__version__}  cuda={th.cuda.is_available()} '
          f'cap={th.cuda.get_device_capability(0) if th.cuda.is_available() else "n/a"}')
    print(f'gm.DATA_PATH  : {gm.DATA_PATH}')
    print(f'gm.USE_GPU_DYNAMICS present: {"USE_GPU_DYNAMICS" in dir(gm)}')
    print(f'gm.ENABLE_FLATCACHE present: {"ENABLE_FLATCACHE" in dir(gm)}')

    probe_assets()
    probe_robot()
    print('\nPROBE COMPLETE')


if __name__ == '__main__':
    sys.exit(main())
