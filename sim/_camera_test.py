"""Verify that RGB-D + segmentation rendering works for OmniGibson on
Isaac Sim 6.0.1 -- the capability ReKep's whole perception path needs."""

import os
import sys

os.environ.setdefault('OMNIGIBSON_HEADLESS', '1')
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isaac6_shims  # noqa: E402

isaac6_shims.stub_lerobot()

import omnigibson as og  # noqa: E402

version = isaac6_shims.install()
print(f'Isaac Sim {version}', flush=True)

env = og.Environment(configs={
    'scene': {'type': 'Scene'},
    'robots': [{
        'type': 'Fetch',
        'obs_modalities': ['rgb', 'depth', 'seg_instance'],
    }],
})
print('ENV CREATED', flush=True)
import torch as th
robot = env.robots[0]
zero_action = th.zeros(robot.action_dim)
for _ in range(5):
    env.step(zero_action)
print(f'STEPPED (action_dim={robot.action_dim})', flush=True)

obs, _ = env.get_obs()
found = 0
for key, val in obs[robot.name].items():
    if isinstance(val, dict):
        for k2, v2 in val.items():
            if hasattr(v2, 'shape'):
                import torch as th
                arr = v2.float() if isinstance(v2, th.Tensor) else v2
                print(f'  {key}/{k2:22s} shape={tuple(v2.shape)} dtype={v2.dtype} '
                      f'min={float(arr.min()):.3f} max={float(arr.max()):.3f}', flush=True)
                found += 1
    elif hasattr(val, 'shape'):
        print(f'  {key:30s} shape={tuple(val.shape)} dtype={val.dtype}', flush=True)
        found += 1

print(f'RENDER MODALITIES OK: {found}' if found >= 3 else f'RENDER INSUFFICIENT: {found}',
      flush=True)
print('CAMERA TEST DONE', flush=True)
os._exit(0)  # skip og.clear(); Kit teardown segfaults on this stack
