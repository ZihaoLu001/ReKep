"""Minimal Isaac Sim / OmniGibson boot test: launch an empty scene, step
once, exit.  Used to isolate the Blackwell + driver 595.x startup crash."""

import os
import sys

os.environ.setdefault('OMNIGIBSON_HEADLESS', '1')
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')

import omnigibson as og  # noqa: E402

print(f'omnigibson {og.__version__}', flush=True)
env = og.Environment(configs={'scene': {'type': 'Scene'}})
print('ENV CREATED OK', flush=True)
for _ in range(3):
    env.step(None)
print('STEPPED OK', flush=True)
og.clear()
print('BOOT TEST PASS', flush=True)
sys.exit(0)
