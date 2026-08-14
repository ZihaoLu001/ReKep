"""EXPERIMENT: can OmniGibson 3.9.1 run on Isaac Sim 6.0.1?

OmniGibson 3.9.1 pins Isaac Sim 5.1.0.0, whose RTX renderer crashes on
RTX 5080 + driver 595.x.  Isaac Sim 6.0.1 boots fine on that hardware, so
this probes how far the pin can be lifted with compatibility shims.
"""

import os
import sys

os.environ.setdefault('OMNIGIBSON_HEADLESS', '1')
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import isaac6_shims  # noqa: E402

isaac6_shims.stub_lerobot()

import omnigibson as og  # noqa: E402

version = isaac6_shims.install()
print(f'omnigibson {og.__version__} on python {sys.version.split()[0]}, '
      f'Isaac Sim {version}', flush=True)

env = og.Environment(configs={'scene': {'type': 'Scene'}})
print('ENV CREATED OK', flush=True)
for _ in range(3):
    env.step(None)
print('STEPPED OK', flush=True)
og.clear()
print('ISAAC6 + OMNIGIBSON BOOT PASS', flush=True)
