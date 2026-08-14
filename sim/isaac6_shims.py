"""Compatibility shims letting OmniGibson 3.9.1 (written for Isaac Sim 5.1)
run on Isaac Sim 6.0.1.

Why this exists: on RTX 5080 + driver 595.x, Isaac Sim 5.1's RTX renderer
plugin (`librtx.scenedb.plugin.so`) segfaults at startup, so the version
OmniGibson pins cannot run on this hardware at all.  Isaac Sim 6.0.1 boots
fine there (it is the release NVIDIA validated for Blackwell + R595), and
OmniGibson's kit file does resolve under Kit 110 -- what breaks is Python
API drift between Isaac Sim 5.1 and 6.0.

`apply()` must be called AFTER the Kit app is running (omni.* modules only
import once SimulationApp exists) and BEFORE `Simulator()` is constructed.
`install()` wires that up by wrapping omnigibson.simulator._launch_app.
"""

import sys
import types

_APPLIED = False


def apply():
    """Patch Isaac Sim 6.0 objects back to the names OmniGibson 3.9.1 uses."""
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    applied = []

    # Isaac Sim 6.0 dropped PhysicsContext's private interface handles; both
    # are still reachable as module-level getters on omni.physx.
    try:
        from isaacsim.core.api.physics_context import PhysicsContext
        import omni.physx
        for attr, getter in [('_physx_interface', omni.physx.get_physx_interface),
                             ('_physx_sim_interface', omni.physx.get_physx_simulation_interface)]:
            if not hasattr(PhysicsContext, attr):
                setattr(PhysicsContext, attr, property(lambda self, g=getter: g()))
                applied.append(f'PhysicsContext.{attr}')
        # Report any public PhysicsContext method OmniGibson relies on that no
        # longer exists, so drift shows up as a message instead of a crash.
        needed = ['set_broadphase_type', 'enable_gpu_dynamics', 'enable_fabric',
                  'enable_ccd', 'set_gravity', 'set_invert_collision_group_filter',
                  'set_gpu_total_aggregate_pairs_capacity', 'set_gpu_max_rigid_patch_count',
                  'set_gpu_max_rigid_contact_count', 'set_gpu_max_particle_contacts',
                  'set_gpu_found_lost_pairs_capacity',
                  'set_gpu_found_lost_aggregate_pairs_capacity', '_step']
        missing = [n for n in needed if not hasattr(PhysicsContext, n)]
        if missing:
            print(f'[isaac6_shims] PhysicsContext methods MISSING in 6.0: {missing}', flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f'[isaac6_shims] PhysicsContext shim failed: {exc}')

    # OpenUSD's Sdr shader-node API was renamed in the USD that ships with
    # Isaac Sim 6.0: GetInputNames -> GetShaderInputNames, GetInput ->
    # GetShaderInput.  OmniGibson's MaterialPrim still uses the old names,
    # which breaks loading any asset that has materials (i.e. all of them).
    try:
        from omnigibson.prims.material_prim import MaterialPrim

        def _node_input(node, name):
            getter = getattr(node, 'GetInput', None) or node.GetShaderInput
            return getter(name)

        def _node_input_names(node):
            getter = getattr(node, 'GetInputNames', None) or node.GetShaderInputNames
            return getter()

        def shader_default_input_names(self):
            return set(_node_input_names(self._shader_node))

        def get_input(self, inp):
            non_default_inp = self._shader.GetInput(inp).Get()
            if non_default_inp is not None:
                return non_default_inp
            return _node_input(self._shader_node, inp).GetDefaultValue()

        def get_shader_input_names_by_type(self, input_type, include_default=False):
            names = {inp.GetBaseName() for inp in self._shader.GetInputs()
                     if inp.GetTypeName().cppTypeName == input_type}
            if not include_default:
                return names
            return names | {inp_name for inp_name in self.shader_default_input_names
                            if _node_input(self._shader_node, inp_name).GetType() == input_type}

        MaterialPrim.shader_default_input_names = property(shader_default_input_names)
        MaterialPrim.get_input = get_input
        MaterialPrim.get_shader_input_names_by_type = get_shader_input_names_by_type
        applied.append('MaterialPrim shader-node API (Sdr rename)')
    except Exception as exc:  # noqa: BLE001
        print(f'[isaac6_shims] MaterialPrim shim failed: {exc}')

    # Isaac Sim 6.0 delivers timeline events through carb's event dispatcher,
    # whose Event has no `.type` (it carries an event name instead).
    # OmniGibson's ArticulationView callback still reads `.type`, which makes
    # every env.step() with a loaded robot raise.
    try:
        import omni.timeline
        from omnigibson.utils.deprecated_utils import ArticulationView

        stop_type = int(omni.timeline.TimelineEventType.STOP)

        def _invalidate_physics_handle_callback(self, event):
            etype = getattr(event, 'type', None)
            if etype is not None:
                matched = etype == stop_type
            else:
                name = str(getattr(event, 'event_name', '')
                           or getattr(event, 'name', ''))
                matched = 'STOP' in name.upper()
            if matched:
                self._physics_view = None
                self._invalidate_physics_handle_event = None
                self._is_initialized = False

        ArticulationView._invalidate_physics_handle_callback = \
            _invalidate_physics_handle_callback
        applied.append('ArticulationView timeline-event callback')
    except Exception as exc:  # noqa: BLE001
        print(f'[isaac6_shims] timeline-event shim failed: {exc}')

    print(f'[isaac6_shims] applied: {applied}', flush=True)


def stub_lerobot():
    """OmniGibson imports an optional LeRobot data wrapper whose PyAV API
    pins conflict here; it is unused for simulation."""
    for name in ['lerobot', 'lerobot.configs', 'lerobot.datasets',
                 'lerobot.utils', 'lerobot.utils.constants']:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules['lerobot.configs'].DepthEncoderConfig = object
    sys.modules['lerobot.configs'].VideoEncoderConfig = object
    sys.modules['lerobot.datasets'].LeRobotDataset = object
    sys.modules['lerobot.utils.constants'].HF_LEROBOT_HOME = '/tmp'


def install():
    """Lift OmniGibson's Isaac-Sim version pin and schedule the shims."""
    import os
    import isaacsim  # noqa: F401  (sets ISAAC_PATH / EXP_PATH)
    import omnigibson.simulator as sim_mod

    version = open(os.path.join(os.environ['ISAAC_PATH'], 'VERSION')).read().strip()
    tup = tuple(int(x) for x in version.split('-')[0].split('.')[:3])
    if tup not in sim_mod.m.KIT_FILES:
        sim_mod.m.KIT_FILES[tup] = 'omnigibson_5_1_0.kit'

    original_launch_app = sim_mod._launch_app

    def _launch_app_with_shims():
        original_launch_app()
        apply()

    sim_mod._launch_app = _launch_app_with_shims
    return version
