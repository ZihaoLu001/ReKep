# OmniGibson + Isaac Sim on the RTX 5080 workstation

Working simulation stack for this machine, plus the Phase-0 facts a ReKep
simulation port needs.

## TL;DR — what to use

```bash
conda activate og6
export OMNIGIBSON_HEADLESS=1 OMNI_KIT_ACCEPT_EULA=YES
python sim/_camera_test.py          # RGB-D + segmentation smoke test
```

`og6` = OmniGibson 3.9.1 on **Isaac Sim 6.0.1** with four compatibility
shims (`sim/isaac6_shims.py`).  Verified working headless on the RTX 5080:
physics stepping, Fetch robot with materials, and RGB-D + instance/semantic
segmentation rendering from both robot cameras.

Any script must call the shims **before** creating an environment:

```python
import sim.isaac6_shims as shims
shims.stub_lerobot()
import omnigibson as og
shims.install()                     # lifts the Isaac version pin, schedules shims
env = og.Environment(configs=...)
```

## Why not the officially paired combination

OmniGibson 3.9.1 pins **Isaac Sim 5.1.0.0** (hard `assert` in
`simulator.py`, plus a Python 3.11 requirement in `setup.sh`).  That
combination **cannot run on this machine**:

> `librtx.scenedb.plugin.so!carbOnPluginStartup` → SIGSEGV, ~205 ms after
> launch, on RTX 5080 + driver 595.84 + Ubuntu 24.04.

Ruled out as causes, each by direct experiment:

| Hypothesis | Test | Result |
|---|---|---|
| OmniGibson's fault | plain `SimulationApp({'headless': True})` | same crash |
| Windowing / X11 | `env -u DISPLAY -u WAYLAND_DISPLAY` | same crash |
| Multi-GPU Vulkan enumeration (RTX 5080 + Intel iGPU) | `VK_ICD_FILENAMES`/`VK_DRIVER_FILES` = NVIDIA only | same crash |
| Missing NVENC/NVCUVID libs | checked `/usr/lib/x86_64-linux-gnu` | all present |
| Kit UI/menu extensions | patched out menu build | crash moved in Python, native stack identical |

The last row is the important one: the visible Python frame varied
(menus, then viewport) because the fault happens on the **renderer thread**
while the main thread is elsewhere.  Enabling Kit's crash reporter showed
the same `librtx.scenedb` native stack in every case.  This matches
IsaacSim issue #651 and BEHAVIOR-1K issue #1903, the latter filed from an
identical Ubuntu 24.04.4 + driver 595.84 Blackwell machine.

**Isaac Sim 6.0.1 is the release NVIDIA validated for Blackwell + the R595
driver branch** (minimum driver 595.58.03; RTX 5080 named explicitly), and
it boots here without complaint.  So the fix is to move Isaac Sim *up*
rather than the driver *down* — which also avoids a reboot and leaves the
lab's other CUDA stacks (ActAhead, FoundationPose, MuJoCo/Warp) untouched.

## The four shims

Isaac Sim 6.0 is not a supported OmniGibson target (upstream issue #2316),
so `sim/isaac6_shims.py` bridges the API drift.  All four are small renames,
not behavioural changes:

| # | Symptom | Shim |
|---|---|---|
| 1 | `PhysicsContext has no attribute '_physx_interface'` | property → `omni.physx.get_physx_interface()` |
| 2 | `... no attribute '_physx_sim_interface'` | property → `omni.physx.get_physx_simulation_interface()` |
| 3 | `OmniSdrShaderNode has no attribute 'GetInputNames'` (breaks every asset with materials) | OpenUSD Sdr rename: `GetInputNames`→`GetShaderInputNames`, `GetInput`→`GetShaderInput`, applied to `MaterialPrim` |
| 4 | `carb ... Event has no attribute 'type'` on every `env.step()` | `ArticulationView._invalidate_physics_handle_callback` accepts carb's event-dispatcher Event |

`install()` also maps the installed Isaac Sim version onto OmniGibson's
`omnigibson_5_1_0.kit` (the kit file itself resolves fine under Kit 110)
and stubs the optional LeRobot data wrapper, whose PyAV pin conflicts here.

Nothing in `site-packages` or the BEHAVIOR-1K checkout is modified — the
shims are runtime monkeypatches, so `pip`/`git` state stays clean.

## Environments on this machine

| Env | Contents | Status |
|---|---|---|
| `og6` | Python 3.12, Isaac Sim 6.0.1, OmniGibson 3.9.1 (editable), shims | **use this** |
| `isaacsim6` | Python 3.12, Isaac Sim 6.0.1 only | pristine Isaac Sim, verified booting |
| `behavior` | Python 3.11, Isaac Sim 5.1, OmniGibson 3.9.1 — the official pairing | installed but **cannot run here** (renderer crash); keep only if the driver is ever downgraded |

Assets (37 GB, shared by all envs): `/home/lab/BEHAVIOR-1K/datasets`
(`behavior-1k-assets` 3.9.0 + robot assets 3.8.2 + 2026 challenge tasks).

## Phase-0 facts for a ReKep simulation port

Measured on the running stack (`sim/probe_og.py`), not inferred — ReKep's
`environment.py` hardcodes a Fetch action layout that has since changed:

| Fact | ReKep assumes | Measured (OG 3.9.1) |
|---|---|---|
| `action_dim` | 12 | **11** with `subsume_controllers: [trunk]`, 12 without |
| `controller_order` | base, camera, arm, gripper | same order ✓ |
| arm action slice | `[4:7]` pos + `[7:10]` axis-angle | `arm_0` → `[4,5,6,7,8,9]` ✓ |
| gripper action slice | `action[10:12] = [0, 0]` | `gripper_0` → **`[10]`, one dim** ✗ |
| `trunk_control_idx` | — | `[2]` |
| `arm_control_idx` | — | `[4, 6, 7, 8, 9, 10, 11]` |
| `reset_joint_pos` length | 8 (trunk + 7 arm) | **14** (full body) |
| EEF link name | — | `eef_link` (not `gripper_link`) |
| `robot_arm_descriptor_yamls` | used for Lula IK | **gone** — vendor a descriptor YAML |
| `urdf_path` | — | `datasets/omnigibson-robot-assets/models/fetch/urdf/fetch.urdf` ✓ |

Assets referenced by ReKep's `configs/og_scene_file_pen.json`:
`pen/gqwdor` ✓ present, `pencil_holder/muqeud` ✓ present,
`breakfast_table/dnsjnv` ✗ **retired** — substitute one of the 32 current
`breakfast_table` models.

Beyond the layout above, a port also has to handle the numpy→torch
migration (every OmniGibson getter now returns `th.Tensor`), the deletion
of the per-robot Python classes (`from omnigibson.robots.fetch import
Fetch` no longer exists), the removal of `PoseAPI`, and the scene-file
`state["registry"]` schema change.

## Known rough edges

- **First launch is slow** (~1–5 min) while Kit compiles shaders; later
  runs are much faster.  Do not mistake it for a hang.
- **Teardown**: `og.clear()` can segfault on this stack.  The smoke tests
  end with `os._exit(0)` instead; results are already collected by then.
- `--primitives` (cuRobo) was deliberately **not** installed: it has an
  unfixed sm_120 defect upstream and needs a CUDA 12.8 `nvcc` this machine
  does not have (it has 13.0).
- GUI mode is untested and expected to be worse than headless on this
  driver; use `OMNIGIBSON_REMOTE_STREAMING=webrtc` if you need to watch.
- These shims are a local bridge, not an upstream-supported configuration.
  When OmniGibson gains real Isaac Sim 6.0 support, drop them.
