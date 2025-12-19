"""
MDP Core: Generic MDP factory for vectorized MDPs.

Provides a composable framework for building MDPs from separate
state factory, transition, reward, termination, reset, and observation components.

Convention-based module discovery:
    Required functions in module:
        - state_allocator(config) -> state  (or State class with .allocate method)
        - transition(state, action, config)
        - reward(state, reward_buf, config)
        - termination(state, done_buf, config)
        - reset(reset_flags, state, config)
        - obs(state, obs_buf, config)

    Optional:
        - info_capture(done_buf, state, info, config)
"""

import warp as wp
from types import ModuleType


def create_mdp(
    state_allocator,
    transition,
    reward,
    termination,
    reset,
    obs,
    info_capture=None,
):
    """Create an MDP with init and step functions by composing components.

    Args:
        state_allocator(config) -> state: Allocate state arrays
        transition(state, action, config): Modify state based on action
        reward(state, reward_buf, config): Compute rewards from state
        termination(state, done_buf, config): Compute done flags from state
        reset(reset_flags, state, config): Reset flagged worlds from config
        obs(state, obs_buf, config): Compute observations from state
        info_capture(done_buf, state, info, config): Optional - capture info before reset

    Returns:
        (init, step) tuple:
            init(config) -> state: Allocate and reset all worlds
            step(state, action, config, obs_buf, reward_buf, done_buf, info=None) -> state
    """

    def init(config):
        """Allocate state and reset all worlds."""
        state = state_allocator(config)
        reset_flags = wp.ones(config.num_worlds, dtype=wp.int32)
        reset(reset_flags, state, config)
        return state

    def step(state, action, config, obs_buf, reward_buf, done_buf, info=None):
        """Execute one MDP step with auto-reset."""
        # 1. Transition (modifies state)
        transition(state, action, config)

        # 2. Compute reward and termination (read state)
        reward(state, reward_buf, config)
        termination(state, done_buf, config)

        # 3. Capture terminal info before reset (optional)
        if info is not None and info_capture is not None:
            info_capture(done_buf, state, info, config)

        # 4. Reset terminated worlds
        reset(done_buf, state, config)

        # 5. Compute observations (from post-reset state)
        obs(state, obs_buf, config)

        return state

    return init, step


def create_mdp_from_module(module: ModuleType):
    """Create an MDP from a module using naming conventions.

    Required module attributes:
        - state_allocator(config) OR State.allocate(config)
        - transition(state, action, config)
        - reward(state, reward_buf, config)
        - termination(state, done_buf, config)
        - reset(reset_flags, state, config)
        - obs(state, obs_buf, config)

    Optional:
        - info_capture(done_buf, state, info, config)

    Returns:
        (init, step) tuple
    """
    # Get state factory - try state_allocator first, then State.allocate
    if hasattr(module, 'state_allocator'):
        state_allocator = module.state_allocator
    elif hasattr(module, 'State') and hasattr(module.State, 'allocate'):
        state_allocator = module.State.allocate
    else:
        raise AttributeError(f"Module {module.__name__} must define 'state_allocator' or 'State.allocate'")

    # Required functions
    required = ['transition', 'reward', 'termination', 'reset', 'obs']
    funcs = {}
    for name in required:
        if not hasattr(module, name):
            raise AttributeError(f"Module {module.__name__} must define '{name}'")
        funcs[name] = getattr(module, name)

    # Optional info_capture
    info_capture = getattr(module, 'info_capture', None)

    return create_mdp(
        state_allocator=state_allocator,
        transition=funcs['transition'],
        reward=funcs['reward'],
        termination=funcs['termination'],
        reset=funcs['reset'],
        obs=funcs['obs'],
        info_capture=info_capture,
    )
