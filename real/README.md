# ReKep on a real Flexiv Rizon 4s (GN01 gripper + fixed ZED 2i)

Real-world deployment of [ReKep](https://rekep-robot.github.io/)
(arXiv 2409.01652) for the Adaptive Robotics Lab setup, intended as a
**baseline for comparison experiments**.  The upstream algorithm files
(keypoint proposal, VLM constraint generation, subgoal/path solvers,
transform/opt utils) are **byte-identical to the official release**; only the
OmniGibson simulation environment is replaced, exactly along the seam the
authors describe in the upstream README ("Real-World Deployment") and paper
appendix.

## Hardware assumptions (from the lab's calibrated configuration)

| Item | Value |
|---|---|
| Arm | Flexiv Rizon 4s, serial `Rizon4s-062626`, firmware v3.x ↔ RDK v1.x |
| Gripper | Flexiv GN01 "Grav" (Elements device `Flexiv-GN01`), calibrated open width 0.085 m |
| Tool | `Flexiv-GN01_copy`: flange → grasp center 0.19812 m along flange-Z |
| Camera | Fixed (eye-to-hand) ZED 2i SN 38749953, HD720, factory-rectified left K |
| Extrinsics | Touch-validated `T_base_zed2i` (hand-eye + rigid touch correction, 3.9 mm) |
| Table | surface z ≈ −0.021 m in base frame |
| Home | calibrated raised home posture (arm clear of the camera view) |

All of these live in [`configs/real_config.yaml`](configs/real_config.yaml) —
**re-verify them on site before every experiment campaign** (see the runbook).

## Component mapping vs the paper's real-world system

| Paper (Franka, appendix A) | This port (Rizon 4s) |
|---|---|
| 2–3 Orbbec Femto Bolt RGB-D cams | one fixed ZED 2i (lab calibration reused) |
| Deoxys joint impedance + PyBullet IK @ 20 Hz | RDK `NRT_CARTESIAN_MOTION_FORCE` streaming; the robot runs its own real-time impedance + online trajectory generation |
| Reachability IK: PyBullet | damped-least-squares IK over a kinematics-only MuJoCo model (menagerie `flexiv_rizon4` + official flange transform); FK verified against the lab's calibrated home TCP to < 5 mm / 1° |
| Keypoint tracker: multi-view DINOv2 matching | same recipe, single view (`perception/tracker.py`), + rigid EE propagation for in-hand keypoints |
| SDF: nvblox multi-cam ESDF + cuRobo arm filter + Cutie masks | voxel SDF from the single depth image, arm excluded by FK capsules, held object by an EE-centered box |
| Masks: SAM | geometric tabletop clustering (default, no extra models) or MobileSAM (`seg_backend: sam`) |
| Grasping: AnyGrasp detector | ReKep's own solver grasp pose + force-limited GN01 `Move` (never blind `Grasp`) |
| VLM: GPT-4o | unchanged (`chatgpt-4o-latest`; `OPENAI_BASE_URL` respected for proxies) |

Frame/convention decisions (all enforced by tests in `tests/`):

- ReKep world frame = **robot base frame** (`world2robot_homo = I`).
- ReKep quaternions are **xyzw**; Flexiv RDK is **wxyz** — converted only in
  `real/frames.py` / the robot wrapper.
- ReKep's EE approach axis is **EE local +X**; the Flexiv tool approach axis
  is **+Z**.  The `tcp_rekep` frame is the grasp center rotated by Ry(−90°)
  so upstream's grasp advance and top-down-grasp cost work unmodified.
- SDF sign: positive **inside** obstacles (upstream convention).
- Gripper action encoding: −1 open / 0 null / +1 close, compared with `==`.

## Install

```bash
conda create -n rekep python=3.10 -y
conda activate rekep
pip install torch --index-url https://download.pytorch.org/whl/cu128   # >=2.7 for Blackwell GPUs
pip install "numpy<2" open3d omegaconf opencv-python hydra-core openai \
    kmeans_pytorch parse scipy numba scikit-learn "imageio[ffmpeg]" \
    matplotlib pillow mujoco pytest
```

`numpy<2` is required by upstream `transform_utils`.  On the **robot-network
host** additionally:

- `pip install "flexivrdk>=1.5,<2"` (RDK major must match robot software
  v3.x; the lab arm is hardware-verified with flexivrdk 1.7),
- ZED SDK 5.x, then run its bundled `get_python_api.py` for `pyzed`
  (do **not** `pip install pyzed`).

DINOv2 downloads via `torch.hub` on first use.

## Hardware-free verification (works on any CUDA machine)

```bash
# unit + contract tests (frames, IK/FK vs lab calibration, env contract, mock physics)
OPENAI_API_KEY=dummy python -m pytest real/tests -q

# full closed-loop dry run: mock robot + mock camera + cached constraint
# program; asserts the eraser physically ends up on the box in the mock scene
OPENAI_API_KEY=dummy python real/scripts/dry_run.py
```

## Real-robot runbook (attended operation only)

This port deliberately contains **no autonomous homing and no unattended
mode**.  Follow the lab's attended-operation practice: E-stop in hand,
workspace clear, one operator watching.

1. **Bring-up check** — `python real/scripts/home_check.py` commands no arm
   motion but DOES energize the arm, switch the active tool, and initialize
   the GN01 (the jaws cycle once — keep hands clear).  It verifies:
   home-posture drift < 0.09 rad, live TCP vs model FK < 5 mm (catches a
   wrong active tool), gripper telemetry, live vs calibrated intrinsics, and
   the measured table height.  Fix any failure before motion.
2. **First-motion verification** (one-time per RDK version): confirm the
   `SendCartesianMotionForce` keyword names against the installed RDK's
   `example_py/intermediate3_non_realtime_cartesian_pure_motion_control.py`
   (the wrapper falls back to the positional form and logs if the kwargs
   differ), and confirm `Gripper.Enable("Flexiv-GN01") → Init()` completes.
3. **Scene check** — `python real/scripts/capture_scene.py --out scene.npz`,
   then inspect the seg map / run the keypoint proposer offline on it.
4. **Run**:

```bash
export OPENAI_API_KEY=...        # GPT-4o access
python -m real.main_real --robot flexiv --camera zed \
    --instruction "put the red eraser into the box"
```

Safety layers active during execution: the `motion_bounds_*` clamp box on
every commanded target (tighter than the planning bounds; align the Flexiv
Elements safety zone with it at bring-up), hard TCP z-floor (`ee_z_min`,
default table + 5 mm), per-tick position AND rotation step caps anchored to
the **measured** pose (bounding speed even if the RDK velocity kwargs are
unavailable on the installed minor version), RDK `SetMaxContactWrench`
(30 N / 4 Nm, under the lab's 40 N / 5 Nm hard stop), speed caps
0.12 m/s / 0.40 rad/s (under the lab profile's 0.15 / 0.45), a controlled
`Stop()` on every exit path (the gripper is deliberately left as-is — it may
be holding an object), and the physical E-stop.

## Tuning knobs that matter on hardware

- `main.grasp_depth` (default 0.10 m, upstream value): the advance along the
  approach axis at grasp.  For low tabletop objects with a top-down approach
  this is too deep — the z-floor will clamp it, but 0.03–0.06 m is a better
  starting point.
- `tracker`: single-view DINOv2 matching is the paper's own recipe but was
  their largest error source even with 3 cameras.  If tracking dominates
  failures, swap in CoTracker/TAPNet behind the same `Dinov2Tracker`
  interface before touching anything else.
- `gripper.force` (15 N default) and `close_width`: the GN01 is always
  commanded with force-limited `Move`; a miss closes to air
  (width ≈ 0.6 mm) and `is_grasping()` correctly reads not-held, which is
  what triggers upstream's backtracking recovery.  Held detection is
  width-telemetry-based (`min_held_width`, default 3 mm): objects thinner
  than ~3.6 mm read as not held — lower it (resolution is 10 µm) or use a
  thicker test object.  A mid-transport width collapse (slip) automatically
  releases the in-hand keypoints so the tracker re-acquires the dropped
  object.
- `seg_backend`: `geometric` needs a reasonably clear table; switch to
  MobileSAM for cluttered scenes.

## Known deviations to report in a paper comparison

1. Single camera instead of 2–3 (keypoint proposal unaffected; tracking is
   weaker under occlusion; in-hand keypoints are rigidly propagated, as in
   the paper).
2. No AnyGrasp — grasps come from ReKep's constraint + top-down-grasp cost
   directly (upstream codebase behavior, rather than the paper's grasp
   detector special-case).
3. Single-view depth SDF instead of fused nvblox ESDF.
4. Cartesian streaming to the vendor controller instead of Deoxys joint
   impedance (strictly less custom; the robot's certified controller tracks
   the same interpolated pose sequence).

Solver configuration, costs, constraint prompt, and VLM are unchanged from
upstream.

## License note

The upstream ReKep repository has no license file; this fork keeps their code
unmodified and adds the `real/` package (plus the Rizon 4s kinematic model
derived from `mujoco_menagerie`, Apache-2.0).  Treat the combined work as
research-use, non-redistributable beyond GitHub's fork terms.
