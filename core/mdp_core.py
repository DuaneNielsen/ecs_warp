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

    Required functions:
        - transition(state, action, config)
        - reward(state, reward_buf, config)
        - termination(state, done_buf, config)
        - reset(reset_flags, state, config)
        - obs(state, obs_buf, config)
        - legal_actions(state, action_mask, config)

    Optional functions:
        - info_capture(done_buf, state, info, config)
        - decode_action(action, state, config) - for wrap_action_space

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
    transition,
    reward,
    termination,
    reset,
    obs,
    legal_actions,
    info_capture=None,
):
    """Create an MDP with init and step functions by composing components.

    Args:
        state_allocator(config) -> state: Allocate state arrays
        obs_allocator(config) -> obs_buf: Allocate observation buffer
        action_mask_allocator(config) -> action_mask: Allocate action mask buffer
        info_allocator(config) -> info: Allocate info buffer
        transition(state, action, config): Modify state based on action
        reward(state, reward_buf, config): Compute rewards from state
        termination(state, done_buf, config): Compute done flags from state
        reset(reset_flags, state, config): Reset flagged worlds from config
        obs(state, obs_buf, config): Compute observations from state
        legal_actions(state, action_mask, config): Compute legal action mask from state
        info_capture(done_buf, state, info, config): Optional - capture info before reset

    Returns:
        (init, step) tuple:
            init(config) -> (state, config, obs, action_mask, reward, done, info)
            step(state, action, config, obs, action_mask, reward, done, info) -> state
    """

    def init(config):
        """Allocate state and all buffers, reset all worlds."""
        state = state_allocator(config)
        obs_buf = obs_allocator(config)
        action_mask = action_mask_allocator(config)
        reward_buf = wp.zeros(config.num_worlds, dtype=wp.float32)
        done_buf = wp.zeros(config.num_worlds, dtype=wp.int32)
        info_buf = info_allocator(config)

        # Reset all worlds
        reset_flags = wp.ones(config.num_worlds, dtype=wp.int32)
        reset(reset_flags, state, config)

        # Compute initial observations
        obs(state, obs_buf, config)
        legal_actions(state, action_mask, config)

        return state, config, obs_buf, action_mask, reward_buf, done_buf, info_buf

    def step(state, action, config, obs_buf, action_mask, reward_buf, done_buf, info_buf):
        """Execute one MDP step with auto-reset."""
        # 1. Transition (modifies state)
        transition(state, action, config)

        # 2. Compute reward and termination (read state)
        reward(state, reward_buf, config)
        termination(state, done_buf, config)

        # 3. Capture terminal info before reset (optional)
        if info_capture is not None:
            info_capture(done_buf, state, info_buf, config)

        # 4. Reset terminated worlds
        reset(done_buf, state, config)

        # 5. Compute observations and legal actions (from post-reset state)
        obs(state, obs_buf, config)
        legal_actions(state, action_mask, config)

        return state

    return init, step


def wrap_action_space(
    inner_mdp,
    decode_action,
    legal_actions,
    action_mask_allocator=None,
):
    """Wrap an MDP with action space remapping.

    The action wrapper remaps action representations without touching game logic.
    The inner MDP uses its native action format; the wrapper translates external
    actions to native format.

    Example: Inner MDP uses target positions, wrapper provides NESW interface:
        - decode_action: NESW (0,1,2,3) -> target position
        - legal_actions: generate NESW candidates, validate each

    Args:
        inner_mdp: (init, step) tuple from create_mdp
        decode_action(action, state, config) -> native_action: Translate action format
        legal_actions(state, action_mask, config): Compute legal actions for external format
        action_mask_allocator(config) -> action_mask: Optional allocator for wrapper's
            action mask. If None, reuses inner MDP's action mask (requires same size).

    Returns:
        (init, step) tuple with remapped action interface
    """
    inner_init, inner_step = inner_mdp

    def init(config):
        """Initialize MDP and compute initial legal actions."""
        state, config, obs_buf, inner_action_mask, reward_buf, done_buf, info_buf = inner_init(config)

        # Use wrapper's action mask if provided, otherwise reuse inner
        if action_mask_allocator is not None:
            action_mask = action_mask_allocator(config)
        else:
            action_mask = inner_action_mask

        legal_actions(state, action_mask, config)
        return state, config, obs_buf, action_mask, reward_buf, done_buf, info_buf

    def step(state, action, config, obs_buf, action_mask, reward_buf, done_buf, info_buf):
        """Execute step: decode action, call inner step, compute legal actions."""
        # 1. Decode external action to native format
        native_action = decode_action(action, state, config)

        # 2. Call inner step with native action
        inner_step(state, native_action, config, obs_buf, action_mask, reward_buf, done_buf, info_buf)

        # 3. Recompute legal actions for the wrapped action space
        legal_actions(state, action_mask, config)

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


# Expected signatures for core MDP functions
CORE_MDP_SIGNATURES = {
    'transition': ['state', 'action', 'config'],
    'reward': ['state', 'reward_buf', 'config'],
    'termination': ['state', 'done_buf', 'config'],
    'reset': ['reset_flags', 'state', 'config'],
    'obs': ['state', 'obs_buf', 'config'],
    'legal_actions': ['state', 'action_mask', 'config'],
}

# Expected signatures for action space wrapper functions (optional)
ACTION_WRAPPER_SIGNATURES = {
    'decode_action': ['action', 'state', 'config'],
}

# Optional function signatures
OPTIONAL_SIGNATURES = {
    'info_capture': ['done_buf', 'state', 'info', 'config'],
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

    # Optional: action wrapper functions - check signature if present
    has_decode_action = hasattr(module, 'decode_action')
    if has_decode_action:
        func = getattr(module, 'decode_action')
        sig_error = _check_signature(func, ACTION_WRAPPER_SIGNATURES['decode_action'], 'decode_action')
        if sig_error:
            errors.append(sig_error)

    # Optional functions - check signature if present
    has_info_capture = hasattr(module, 'info_capture')
    if has_info_capture:
        func = getattr(module, 'info_capture')
        sig_error = _check_signature(func, OPTIONAL_SIGNATURES['info_capture'], 'info_capture')
        if sig_error:
            errors.append(sig_error)

    if errors:
        error_msg = f"Module {module.__name__} does not conform to MDP interface:\n"
        error_msg += "\n".join(f"  - {e}" for e in errors)
        raise AttributeError(error_msg)

    return {
        'has_info_capture': has_info_capture,
        'has_decode_action': has_decode_action,
    }


def create_mdp_from_module(module: ModuleType, obs=None, legal_actions=None):
    """Create an MDP from a module using naming conventions.

    Required module structs (with .allocate(config) method):
        - State
        - Obs
        - ActionMask
        - Info

    Required module functions:
        - transition(state, action, config)
        - reward(state, reward_buf, config)
        - termination(state, done_buf, config)
        - reset(reset_flags, state, config)
        - obs(state, obs_buf, config)
        - legal_actions(state, action_mask, config)

    Optional module functions:
        - info_capture(done_buf, state, info, config)
        - decode_action(action, state, config) - for wrap_action_space

    Args:
        module: Module containing MDP components
        obs: Override observation function (default: module.obs)
        legal_actions: Override legal actions function (default: module.legal_actions)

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
    obs_allocator = get_allocator('Obs')
    action_mask_allocator = get_allocator('ActionMask')
    info_allocator = get_allocator('Info')

    # Get required functions
    funcs = {name: getattr(module, name) for name in
             ['transition', 'reward', 'termination', 'reset', 'obs', 'legal_actions']}

    # Apply overrides
    if obs is not None:
        funcs['obs'] = obs
    if legal_actions is not None:
        funcs['legal_actions'] = legal_actions

    # Optional info_capture
    info_capture = getattr(module, 'info_capture', None)

    return create_mdp(
        state_allocator=state_allocator,
        obs_allocator=obs_allocator,
        action_mask_allocator=action_mask_allocator,
        info_allocator=info_allocator,
        transition=funcs['transition'],
        reward=funcs['reward'],
        termination=funcs['termination'],
        reset=funcs['reset'],
        obs=funcs['obs'],
        legal_actions=funcs['legal_actions'],
        info_capture=info_capture,
    )
