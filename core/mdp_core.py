"""
MDP Core: Generic MDP factory for vectorized MDPs.

Provides a composable framework for building MDPs from separate
state factory, transition, reward, termination, reset, and observation components.

Convention-based module discovery:
    Required structs (with .allocate(config) method):
        - State
        - Obs
        - ActionMask
        - Info

    Required functions (postfixed with _f, data params named directly):
        - transition_f(state, action, config)
        - reward_f(state, reward, config)
        - termination_f(state, done, config)
        - reset_f(reset_flags, state, config)
        - obs_f(state, obs, config)
        - legal_actions_f(state, action_mask, config)

    Optional functions:
        - info_capture_f(done, state, info, config)
        - decode_action_f(action, state, config) - for wrap_action_space

Action Space Wrapper:
    Use wrap_action_space() to remap action representations without changing
    game logic. The inner MDP uses its native action format; the wrapper
    translates external actions (e.g., NESW integers) to native format
    (e.g., target positions).

    Example:
        # Inner MDP uses target positions as actions
        inner_mdp = create_mdp_from_module(gridworld_positions)

        # Wrap with NESW action interface
        wrapped_mdp = wrap_action_space(
            inner_mdp,
            decode_action=nesw_to_position,
            legal_actions=compute_nesw_legal_actions,
        )

    See docs/action_space.md for detailed patterns.

Wrapper utilities:
    - extend_struct(base_struct, **extra_fields) -> extended struct
    - copy_state_fields(src, dst, struct_type) -> copy fields between structs
"""

import warp as wp
import inspect
from types import ModuleType


# =============================================================================
# Struct Extension Utilities
# =============================================================================

def extend_struct(base_struct, **extra_fields):
    """Dynamically extend a wp.struct with additional fields.

    Automatically adds a .clone() method to the extended struct.

    Args:
        base_struct: The base wp.struct class to extend
        **extra_fields: Additional fields to add (name=wp.array(...))

    Returns:
        A new wp.struct class with all base fields plus extra fields

    Example:
        ExtendedState = extend_struct(
            gridworld.State,
            step_count=wp.array(dtype=wp.int32),
            episode_return=wp.array(dtype=wp.float32),
        )
        state_copy = state.clone()  # Works automatically
    """
    fields = dict(base_struct.__annotations__)
    fields.update(extra_fields)
    name = f'{base_struct.__name__}Extended'
    NewStruct = type(name, (), {'__annotations__': fields})
    NewStruct = wp.struct(NewStruct)
    add_clone_method(NewStruct)
    return NewStruct


def copy_state_fields(src, dst, struct_type):
    """Copy all fields from src struct to dst struct.

    Args:
        src: Source struct instance
        dst: Destination struct instance
        struct_type: The struct class (to get field names)
    """
    for field in struct_type.__annotations__:
        setattr(dst, field, getattr(src, field))


def get_spec(struct_class, config, backend='numpy'):
    """Get shape/dtype spec by introspecting an allocated struct.

    Args:
        struct_class: A wp.struct class with .allocate(config) method
        config: Config to pass to allocate
        backend: 'numpy', 'jax', or 'torch' for dtype conversion

    Returns:
        Dict mapping field names to {'shape': tuple, 'dtype': dtype}
        Shape excludes the batch (num_worlds) dimension.

    Example:
        spec = get_spec(gridworld.Obs, config)
        # {'x': {'shape': (), 'dtype': numpy.int32},
        #  'y': {'shape': (), 'dtype': numpy.int32}}

        spec = get_spec(gridworld.Obs, config, backend='torch')
        # {'x': {'shape': (), 'dtype': torch.int32}, ...}
    """
    dtype_fn = {
        'numpy': wp.dtype_to_numpy,
        'jax': wp.dtype_to_jax,
        'torch': wp.dtype_to_torch,
    }[backend]

    instance = struct_class.allocate(config)
    spec = {}

    for field in struct_class.__annotations__:
        value = getattr(instance, field)
        if hasattr(value, 'numpy'):  # wp.array
            np_arr = value.numpy()
            # Drop first dimension (num_worlds batch dim)
            shape = np_arr.shape[1:] if np_arr.ndim > 1 else ()
            spec[field] = {
                'shape': shape,
                'dtype': dtype_fn(value.dtype) if hasattr(value, 'dtype') else np_arr.dtype,
            }
        elif hasattr(value, '_cls'):  # Nested struct
            nested_spec = _get_nested_spec(value, value._cls, dtype_fn)
            spec[field] = {'nested': nested_spec}

    return spec


def _get_nested_spec(instance, struct_class, dtype_fn):
    """Get spec for nested struct fields."""
    spec = {}
    for field in struct_class.__annotations__:
        value = getattr(instance, field)
        if hasattr(value, 'numpy'):
            np_arr = value.numpy()
            shape = np_arr.shape[1:] if np_arr.ndim > 1 else ()
            spec[field] = {
                'shape': shape,
                'dtype': dtype_fn(value.dtype) if hasattr(value, 'dtype') else np_arr.dtype,
            }
        elif hasattr(value, '_cls'):
            spec[field] = {'nested': _get_nested_spec(value, value._cls, dtype_fn)}
    return spec


def _clone_struct_instance(instance, struct_class):
    """Recursively clone a wp.struct instance."""
    new_instance = struct_class()
    for field in struct_class.__annotations__:
        value = getattr(instance, field)
        if hasattr(value, 'numpy'):  # It's a wp.array
            setattr(new_instance, field, wp.clone(value))
        elif hasattr(value, '_cls'):  # Nested wp.struct instance
            nested_struct_class = value._cls
            nested_clone = _clone_struct_instance(value, nested_struct_class)
            setattr(new_instance, field, nested_clone)
        else:
            setattr(new_instance, field, value)
    return new_instance


def add_clone_method(struct_class):
    """Add a .clone() method to a wp.struct class.

    The clone method deep copies all wp.array fields.

    Args:
        struct_class: A wp.struct class to add .clone() to

    Returns:
        The same struct_class (for chaining)

    Usage:
        @wp.struct
        class State:
            pos: wp.array(dtype=wp.vec2i)
            vel: wp.array(dtype=wp.vec2i)

        add_clone_method(State)

        state = State.allocate(config)
        state_copy = state.clone()
    """
    def clone(self):
        """Create a deep copy of this struct with all arrays cloned."""
        new_instance = struct_class()
        for field in struct_class.__annotations__:
            value = getattr(self, field)
            if hasattr(value, 'numpy'):  # It's a wp.array
                setattr(new_instance, field, wp.clone(value))
            elif hasattr(value, '_cls'):  # Nested wp.struct instance
                # Recursively clone nested struct
                nested_struct_class = value._cls
                nested_clone = _clone_struct_instance(value, nested_struct_class)
                setattr(new_instance, field, nested_clone)
            elif hasattr(value, 'clone'):  # Has explicit clone method
                setattr(new_instance, field, value.clone())
            else:
                setattr(new_instance, field, value)
        return new_instance

    # Warp structs: the decorator returns a Struct object, not the class.
    # Instances are of a different class (NewStructInstance).
    # We need to add the method to the instance class.
    dummy_instance = struct_class()
    instance_class = dummy_instance.__class__
    instance_class.clone = clone

    # Also add to struct_class for hasattr checks
    struct_class.clone = clone
    return struct_class


def create_mdp(
    state_allocator,
    obs_allocator,
    action_mask_allocator,
    info_allocator,
    transition_f,
    reward_f,
    termination_f,
    reset_f,
    obs_f,
    legal_actions_f,
    info_capture_f=None,
):
    """Create an MDP with init and step functions by composing components.

    Args:
        state_allocator(config) -> state: Allocate state arrays
        obs_allocator(config) -> obs: Allocate observation buffer
        action_mask_allocator(config) -> action_mask: Allocate action mask buffer
        info_allocator(config) -> info: Allocate info buffer
        transition_f(state, action, config): Modify state based on action
        reward_f(state, reward, config): Compute rewards from state
        termination_f(state, done, config): Compute done flags from state
        reset_f(reset_flags, state, config): Reset flagged worlds from config
        obs_f(state, obs, config): Compute observations from state
        legal_actions_f(state, action_mask, config): Compute legal action mask from state
        info_capture_f(done, state, info, config): Optional - capture info before reset

    Returns:
        (init, step) tuple:
            init(config) -> (state, config, obs, action_mask, reward, done, info)
            step(state, action, config, obs, action_mask, reward, done, info) -> state
    """

    def init(config):
        """Allocate state and all buffers, reset all worlds."""
        state = state_allocator(config)
        obs = obs_allocator(config)
        action_mask = action_mask_allocator(config)
        reward = wp.zeros(config.num_worlds, dtype=wp.float32)
        done = wp.zeros(config.num_worlds, dtype=wp.int32)
        info = info_allocator(config)

        # Reset all worlds
        reset_flags = wp.ones(config.num_worlds, dtype=wp.int32)
        reset_f(reset_flags, state, config)

        # Compute initial observations
        obs_f(state, obs, config)
        legal_actions_f(state, action_mask, config)

        return state, config, obs, action_mask, reward, done, info

    def step(state, action, config, obs, action_mask, reward, done, info):
        """Execute one MDP step with auto-reset."""
        # 1. Transition (modifies state)
        transition_f(state, action, config)

        # 2. Compute reward and termination (read state)
        reward_f(state, reward, config)
        termination_f(state, done, config)

        # 3. Capture terminal info before reset (optional)
        if info_capture_f is not None:
            info_capture_f(done, state, info, config)

        # 4. Reset terminated worlds
        reset_f(done, state, config)

        # 5. Compute observations and legal actions (from post-reset state)
        obs_f(state, obs, config)
        legal_actions_f(state, action_mask, config)

        return state

    return init, step


def wrap_action_space(
    inner_mdp,
    decode_action_f,
    legal_actions_f,
    action_mask_allocator=None,
):
    """Wrap an MDP with action space remapping.

    The action wrapper remaps action representations without touching game logic.
    The inner MDP uses its native action format; the wrapper translates external
    actions to native format.

    Example: Inner MDP uses target positions, wrapper provides NESW interface:
        - decode_action_f: NESW (0,1,2,3) -> target position
        - legal_actions_f: generate NESW candidates, validate each

    Args:
        inner_mdp: (init, step) tuple from create_mdp
        decode_action_f(action, state, config) -> native_action: Translate action format
        legal_actions_f(state, action_mask, config): Compute legal actions for external format
        action_mask_allocator(config) -> action_mask: Optional allocator for wrapper's
            action mask. If None, reuses inner MDP's action mask (requires same size).

    Returns:
        (init, step) tuple with remapped action interface
    """
    inner_init, inner_step = inner_mdp

    def init(config):
        """Initialize MDP and compute initial legal actions."""
        state, config, obs, inner_action_mask, reward, done, info = inner_init(config)

        # Use wrapper's action mask if provided, otherwise reuse inner
        if action_mask_allocator is not None:
            action_mask = action_mask_allocator(config)
        else:
            action_mask = inner_action_mask

        legal_actions_f(state, action_mask, config)
        return state, config, obs, action_mask, reward, done, info

    def step(state, action, config, obs, action_mask, reward, done, info):
        """Execute step: decode action, call inner step, compute legal actions."""
        # 1. Decode external action to native format
        native_action = decode_action_f(action, state, config)

        # 2. Call inner step with native action
        inner_step(state, native_action, config, obs, action_mask, reward, done, info)

        # 3. Recompute legal actions for the wrapped action space
        legal_actions_f(state, action_mask, config)

        return state

    return init, step


def _check_signature(func, expected_params: list[str], func_name: str) -> str | None:
    """Check if function has expected parameter names.

    Args:
        func: The function to check
        expected_params: List of expected parameter names
        func_name: Name of function for error message

    Returns:
        Error message string if signature doesn't match, None if OK
    """
    try:
        sig = inspect.signature(func)
        actual_params = list(sig.parameters.keys())
        if actual_params != expected_params:
            return (f"{func_name} has signature ({', '.join(actual_params)}) "
                    f"but expected ({', '.join(expected_params)})")
    except (ValueError, TypeError):
        # Can't inspect signature (e.g., built-in), skip check
        pass
    return None


# Expected signatures for core MDP functions (postfixed with _f)
CORE_MDP_SIGNATURES = {
    'transition_f': ['state', 'action', 'config'],
    'reward_f': ['state', 'reward', 'config'],
    'termination_f': ['state', 'done', 'config'],
    'reset_f': ['reset_flags', 'state', 'config'],
    'obs_f': ['state', 'obs', 'config'],
    'legal_actions_f': ['state', 'action_mask', 'config'],
}

# Expected signatures for action space wrapper functions (optional)
ACTION_WRAPPER_SIGNATURES = {
    'decode_action_f': ['action', 'state', 'config'],
}

# Optional function signatures
OPTIONAL_SIGNATURES = {
    'info_capture_f': ['done', 'state', 'info', 'config'],
}


def validate_module_interface(module: ModuleType):
    """Validate that a module conforms to the MDP interface.

    Checks for required structs, functions, and their signatures.
    Raises AttributeError with helpful message if anything is missing or wrong.

    Args:
        module: Module to validate

    Returns:
        dict with module info: {
            'has_info_capture': bool,
            'has_decode_action': bool,
            'obs_types': list[str],  # available obs type names
            'default_obs_type': str,  # default obs type name
        }
    """
    errors = []

    # Required structs with .allocate method
    required_structs_with_allocate = ['State', 'Obs', 'ActionMask', 'Info']
    for struct_name in required_structs_with_allocate:
        if not hasattr(module, struct_name):
            errors.append(f"Missing struct: {struct_name}")
        else:
            struct = getattr(module, struct_name)
            if not hasattr(struct, 'allocate'):
                errors.append(f"Struct {struct_name} must have .allocate(config) method")

    # Required core MDP functions with signature checks
    for func_name, expected_params in CORE_MDP_SIGNATURES.items():
        if not hasattr(module, func_name):
            errors.append(f"Missing core function: {func_name}({', '.join(expected_params)})")
        else:
            func = getattr(module, func_name)
            sig_error = _check_signature(func, expected_params, func_name)
            if sig_error:
                errors.append(sig_error)

    # Required: OBS_TYPES dict of ObsType instances
    from core.spec import ObsType
    obs_types = []
    default_obs_type = None
    if not hasattr(module, 'OBS_TYPES'):
        errors.append("Missing OBS_TYPES: dict[str, ObsType]")
    else:
        obs_types_dict = getattr(module, 'OBS_TYPES')
        if not isinstance(obs_types_dict, dict):
            errors.append("OBS_TYPES must be a dict")
        elif len(obs_types_dict) == 0:
            errors.append("OBS_TYPES must contain at least one obs type")
        else:
            obs_types = list(obs_types_dict.keys())
            # Validate each value is an ObsType instance
            for name, ot in obs_types_dict.items():
                if not isinstance(ot, ObsType):
                    errors.append(f"OBS_TYPES['{name}'] must be an ObsType instance, got {type(ot).__name__}")

    # Required: DEFAULT_OBS_TYPE
    if not hasattr(module, 'DEFAULT_OBS_TYPE'):
        errors.append("Missing DEFAULT_OBS_TYPE: str (name of default obs type)")
    else:
        default_obs_type = getattr(module, 'DEFAULT_OBS_TYPE')
        if not isinstance(default_obs_type, str):
            errors.append("DEFAULT_OBS_TYPE must be a string")
        elif obs_types and default_obs_type not in obs_types:
            errors.append(f"DEFAULT_OBS_TYPE '{default_obs_type}' not in OBS_TYPES: {obs_types}")

    # Optional: action wrapper functions - check signature if present
    has_decode_action = hasattr(module, 'decode_action_f')
    if has_decode_action:
        func = getattr(module, 'decode_action_f')
        sig_error = _check_signature(func, ACTION_WRAPPER_SIGNATURES['decode_action_f'], 'decode_action_f')
        if sig_error:
            errors.append(sig_error)

    # Optional functions - check signature if present
    has_info_capture = hasattr(module, 'info_capture_f')
    if has_info_capture:
        func = getattr(module, 'info_capture_f')
        sig_error = _check_signature(func, OPTIONAL_SIGNATURES['info_capture_f'], 'info_capture_f')
        if sig_error:
            errors.append(sig_error)

    if errors:
        error_msg = f"Module {module.__name__} does not conform to MDP interface:\n"
        error_msg += "\n".join(f"  - {e}" for e in errors)
        raise AttributeError(error_msg)

    return {
        'has_info_capture': has_info_capture,
        'has_decode_action': has_decode_action,
        'obs_types': obs_types,
        'default_obs_type': default_obs_type,
    }


def create_mdp_from_module(
    module: ModuleType,
    obs_f=None,
    obs_allocator=None,
    legal_actions_f=None,
    reward_f=None,
):
    """Create an MDP from a module using naming conventions.

    Required module structs (with .allocate(config) method):
        - State
        - Obs
        - ActionMask
        - Info

    Required module functions (postfixed with _f, data params named directly):
        - transition_f(state, action, config)
        - reward_f(state, reward, config)
        - termination_f(state, done, config)
        - reset_f(reset_flags, state, config)
        - obs_f(state, obs, config)
        - legal_actions_f(state, action_mask, config)

    Optional module functions:
        - info_capture_f(done, state, info, config)
        - decode_action_f(action, state, config) - for wrap_action_space

    Args:
        module: Module containing MDP components
        obs_f: Override observation function (default: module.obs_f)
        obs_allocator: Override obs allocator (default: module.Obs.allocate)
        legal_actions_f: Override legal actions function (default: module.legal_actions_f)
        reward_f: Override reward function (default: module.reward_f)

    Automatically adds .clone() method to State and Obs if not present.

    Returns:
        (init, step) tuple:
            init(config) -> (state, config, obs, action_mask, reward, done, info)
            step(state, action, config, obs, action_mask, reward, done, info) -> state
    """
    # Validate module interface
    module_info = validate_module_interface(module)

    # Add clone method to structs if not already present
    for struct_name in ['State', 'Obs', 'Info']:
        if hasattr(module, struct_name):
            struct_class = getattr(module, struct_name)
            if not hasattr(struct_class, 'clone'):
                add_clone_method(struct_class)

    # Get allocators from module structs
    def get_allocator(struct_name):
        struct = getattr(module, struct_name)
        return struct.allocate

    state_allocator = get_allocator('State')
    _obs_allocator = obs_allocator if obs_allocator is not None else get_allocator('Obs')
    action_mask_allocator = get_allocator('ActionMask')
    info_allocator = get_allocator('Info')

    # Get required functions (all postfixed with _f)
    func_names = ['transition_f', 'reward_f', 'termination_f', 'reset_f', 'obs_f', 'legal_actions_f']
    funcs = {name: getattr(module, name) for name in func_names}

    # Apply overrides
    if obs_f is not None:
        funcs['obs_f'] = obs_f
    if legal_actions_f is not None:
        funcs['legal_actions_f'] = legal_actions_f
    if reward_f is not None:
        funcs['reward_f'] = reward_f

    # Optional info_capture_f
    info_capture_func = getattr(module, 'info_capture_f', None)

    return create_mdp(
        state_allocator=state_allocator,
        obs_allocator=_obs_allocator,
        action_mask_allocator=action_mask_allocator,
        info_allocator=info_allocator,
        transition_f=funcs['transition_f'],
        reward_f=funcs['reward_f'],
        termination_f=funcs['termination_f'],
        reset_f=funcs['reset_f'],
        obs_f=funcs['obs_f'],
        legal_actions_f=funcs['legal_actions_f'],
        info_capture_f=info_capture_func,
    )
