"""
MDP Wrappers: Composable wrappers for vectorized MDPs.

Wrappers extend MDP modules by:
1. Extending the State struct with additional fields
2. Wrapping MDP functions to add behavior
3. Returning a synthetic module compatible with create_mdp_from_module

Usage:
    from envs import gridworld
    from core.mdp_wrappers import time_limit, log_episodes
    from core.mdp_core import create_mdp_from_module

    wrapped = time_limit(gridworld, max_steps=1000)
    init, step = create_mdp_from_module(wrapped)

Wrappers compose:
    wrapped = log_episodes(time_limit(gridworld, max_steps=1000))
"""

import warp as wp
from types import SimpleNamespace

from .mdp_core import extend_struct, copy_state_fields


# =============================================================================
# TimeLimit Wrapper
# =============================================================================

@wp.kernel
def _increment_step_count(step_count: wp.array(dtype=wp.int32)):
    """Increment step counter for all worlds."""
    i = wp.tid()
    step_count[i] += 1


@wp.kernel
def _reset_step_count(
    reset_flags: wp.array(dtype=wp.int32),
    step_count: wp.array(dtype=wp.int32),
):
    """Reset step counter for flagged worlds."""
    i = wp.tid()
    if reset_flags[i] != 0:
        step_count[i] = 0


@wp.kernel
def _check_time_limit(
    step_count: wp.array(dtype=wp.int32),
    max_steps: int,
    done: wp.array(dtype=wp.int32),
):
    """Set done flag if step count exceeds max_steps."""
    i = wp.tid()
    if step_count[i] >= max_steps:
        done[i] = 1


def time_limit(base_module, max_steps: int = 1000):
    """Wrap an MDP module with a time limit.

    Adds a step counter to state and terminates episodes that exceed max_steps.

    Args:
        base_module: The base MDP module to wrap
        max_steps: Maximum steps per episode before forced termination

    Returns:
        A synthetic module with the wrapped MDP

    State extension:
        .step_count: wp.array(dtype=wp.int32) - steps taken this episode
    """
    # Extend state struct with step counter
    ExtendedState = extend_struct(
        base_module.State,
        step_count=wp.array(dtype=wp.int32),
    )

    # Wrap allocator to include step_count
    base_allocate = base_module.State.allocate

    def extended_allocate(config):
        base_state = base_allocate(config)
        ext_state = ExtendedState()
        copy_state_fields(base_state, ext_state, base_module.State)
        ext_state.step_count = wp.zeros(config.num_worlds, dtype=wp.int32)
        return ext_state

    ExtendedState.allocate = staticmethod(extended_allocate)

    # Wrap transition to increment counter
    def transition_f(state, action, config):
        base_module.transition_f(state, action, config)
        wp.launch(_increment_step_count, dim=config.num_worlds,
                  inputs=[state.step_count])

    # Wrap termination to check time limit
    def termination_f(state, done, config):
        base_module.termination_f(state, done, config)
        wp.launch(_check_time_limit, dim=config.num_worlds,
                  inputs=[state.step_count, max_steps, done])

    # Wrap reset to also reset step counter
    def reset_f(reset_flags, state, config):
        base_module.reset_f(reset_flags, state, config)
        wp.launch(_reset_step_count, dim=config.num_worlds,
                  inputs=[reset_flags, state.step_count])

    # Return synthetic module
    result = SimpleNamespace(
        __name__=f'{base_module.__name__}+TimeLimit({max_steps})',
        State=ExtendedState,
        Config=base_module.Config,
        Obs=base_module.Obs,
        ActionMask=base_module.ActionMask,
        Info=base_module.Info,
        transition_f=transition_f,
        reward_f=base_module.reward_f,
        termination_f=termination_f,
        reset_f=reset_f,
        obs_f=base_module.obs_f,
        legal_actions_f=base_module.legal_actions_f,
    )
    # Pass through optional attributes
    for attr in ("info_capture_f", "OBS_TYPES", "DEFAULT_OBS_TYPE"):
        if hasattr(base_module, attr):
            setattr(result, attr, getattr(base_module, attr))
    return result


# =============================================================================
# LogEpisodes Wrapper
# =============================================================================

@wp.kernel
def _update_episode_stats(
    reward: wp.array(dtype=wp.float32),
    done: wp.array(dtype=wp.int32),
    episode_return: wp.array(dtype=wp.float32),
    episode_length: wp.array(dtype=wp.int32),
    returned_episode_return: wp.array(dtype=wp.float32),
    returned_episode_length: wp.array(dtype=wp.int32),
):
    """Update episode statistics after each step."""
    i = wp.tid()

    # Accumulate return and length
    episode_return[i] = episode_return[i] + reward[i]
    episode_length[i] = episode_length[i] + 1

    # If done, save to returned stats and reset for next episode
    if done[i] != 0:
        returned_episode_return[i] = episode_return[i]
        returned_episode_length[i] = episode_length[i]
        # Reset for next episode (auto-reset already happened in step)
        episode_return[i] = 0.0
        episode_length[i] = 0


@wp.kernel
def _reset_episode_stats(
    reset_flags: wp.array(dtype=wp.int32),
    episode_return: wp.array(dtype=wp.float32),
    episode_length: wp.array(dtype=wp.int32),
):
    """Reset episode stats for flagged worlds."""
    i = wp.tid()
    if reset_flags[i] != 0:
        episode_return[i] = 0.0
        episode_length[i] = 0


def wrap_step_with_logging(init_fn, step_fn, state_cls, config):
    """Wrap init/step functions with episode logging.

    Unlike log_episodes (which wraps modules), this wraps already-created
    init/step functions. Useful for wrapping MDPSpec's pre-wrapped functions.

    Args:
        init_fn: Init function (config) -> (state, config, obs, ...)
        step_fn: Step function (state, action, config, ...) -> state
        state_cls: State struct class (for extending)
        config: Config struct (for num_worlds)

    Returns:
        (wrapped_init, wrapped_step, ExtendedState) tuple
    """
    from .mdp_core import extend_struct, copy_state_fields

    # Extend state with episode tracking fields
    ExtendedState = extend_struct(
        state_cls,
        episode_return=wp.array(dtype=wp.float32),
        episode_length=wp.array(dtype=wp.int32),
        returned_episode_return=wp.array(dtype=wp.float32),
        returned_episode_length=wp.array(dtype=wp.int32),
    )

    def wrapped_init(cfg):
        result = init_fn(cfg)
        base_state = result[0]

        # Create extended state
        ext_state = ExtendedState()
        copy_state_fields(base_state, ext_state, state_cls)
        ext_state.episode_return = wp.zeros(cfg.num_worlds, dtype=wp.float32)
        ext_state.episode_length = wp.zeros(cfg.num_worlds, dtype=wp.int32)
        ext_state.returned_episode_return = wp.zeros(cfg.num_worlds, dtype=wp.float32)
        ext_state.returned_episode_length = wp.zeros(cfg.num_worlds, dtype=wp.int32)

        # Return with extended state
        return (ext_state,) + result[1:]

    # Store buffers for stats update
    _reward_buf = [None]
    _done_buf = [None]

    def wrapped_step(state, action, cfg, obs, action_mask, reward, done, info):
        _reward_buf[0] = reward
        _done_buf[0] = done

        # Call original step
        new_state = step_fn(state, action, cfg, obs, action_mask, reward, done, info)

        # Update episode stats
        wp.launch(
            _update_episode_stats,
            dim=cfg.num_worlds,
            inputs=[
                reward, done,
                state.episode_return, state.episode_length,
                state.returned_episode_return, state.returned_episode_length,
            ],
        )

        return new_state

    return wrapped_init, wrapped_step, ExtendedState


def log_episodes(base_module):
    """Wrap an MDP module to track episode returns and lengths.

    Adds episode tracking to state, compatible with PureJaxRL's LogWrapper pattern.
    The returned_episode_* fields persist the last completed episode's stats
    until a new episode completes.

    Args:
        base_module: The base MDP module to wrap

    Returns:
        A synthetic module with episode tracking

    State extension:
        .episode_return: wp.array(dtype=wp.float32) - cumulative return this episode
        .episode_length: wp.array(dtype=wp.int32) - steps this episode
        .returned_episode_return: wp.array(dtype=wp.float32) - last completed episode return
        .returned_episode_length: wp.array(dtype=wp.int32) - last completed episode length
    """
    # Extend state struct with episode tracking
    ExtendedState = extend_struct(
        base_module.State,
        episode_return=wp.array(dtype=wp.float32),
        episode_length=wp.array(dtype=wp.int32),
        returned_episode_return=wp.array(dtype=wp.float32),
        returned_episode_length=wp.array(dtype=wp.int32),
    )

    base_allocate = base_module.State.allocate

    def extended_allocate(config):
        base_state = base_allocate(config)
        ext_state = ExtendedState()
        copy_state_fields(base_state, ext_state, base_module.State)
        ext_state.episode_return = wp.zeros(config.num_worlds, dtype=wp.float32)
        ext_state.episode_length = wp.zeros(config.num_worlds, dtype=wp.int32)
        ext_state.returned_episode_return = wp.zeros(config.num_worlds, dtype=wp.float32)
        ext_state.returned_episode_length = wp.zeros(config.num_worlds, dtype=wp.int32)
        return ext_state

    ExtendedState.allocate = staticmethod(extended_allocate)

    # Store reward buffer reference for use in custom info_capture
    _reward = [None]
    _done = [None]

    # Wrap reward to capture buffer reference and update stats
    def reward_f(state, reward, config):
        _reward[0] = reward
        base_module.reward_f(state, reward, config)

    # Wrap termination to capture done buffer and update stats
    def termination_f(state, done, config):
        _done[0] = done
        base_module.termination_f(state, done, config)
        # Update episode stats after reward and done are computed
        wp.launch(
            _update_episode_stats,
            dim=config.num_worlds,
            inputs=[
                _reward[0], done,
                state.episode_return, state.episode_length,
                state.returned_episode_return, state.returned_episode_length,
            ],
        )

    # Wrap reset to clear episode stats
    def reset_f(reset_flags, state, config):
        base_module.reset_f(reset_flags, state, config)
        wp.launch(
            _reset_episode_stats,
            dim=config.num_worlds,
            inputs=[reset_flags, state.episode_return, state.episode_length],
        )

    return SimpleNamespace(
        __name__=f'{base_module.__name__}+LogEpisodes',
        State=ExtendedState,
        Config=base_module.Config,
        Obs=base_module.Obs,
        ActionMask=base_module.ActionMask,
        Info=base_module.Info,
        OBS_TYPES=base_module.OBS_TYPES,
        DEFAULT_OBS_TYPE=base_module.DEFAULT_OBS_TYPE,
        transition_f=base_module.transition_f,
        reward_f=reward_f,
        termination_f=termination_f,
        reset_f=reset_f,
        obs_f=base_module.obs_f,
        legal_actions_f=base_module.legal_actions_f,
        **({"info_capture_f": base_module.info_capture_f}
           if hasattr(base_module, "info_capture_f") else {}),
    )
