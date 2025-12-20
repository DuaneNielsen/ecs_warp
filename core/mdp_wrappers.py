"""
MDP Wrappers: Composable wrappers for vectorized MDPs.

Wrappers extend MDP modules by:
1. Extending the State struct with additional fields
2. Wrapping MDP functions to add behavior
3. Returning a synthetic module compatible with create_mdp_from_module

Usage:
    from envs import gridworld
    from core.mdp_wrappers import time_limit
    from core.mdp_core import create_mdp_from_module

    wrapped = time_limit(gridworld, max_steps=1000)
    init, step = create_mdp_from_module(wrapped)

Wrappers compose:
    wrapped = time_limit(episode_stats(gridworld), max_steps=1000)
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
    def transition(state, action, config):
        base_module.transition(state, action, config)
        wp.launch(_increment_step_count, dim=config.num_worlds,
                  inputs=[state.step_count])

    # Wrap termination to check time limit
    def termination(state, done_buf, config):
        base_module.termination(state, done_buf, config)
        wp.launch(_check_time_limit, dim=config.num_worlds,
                  inputs=[state.step_count, max_steps, done_buf])

    # Wrap reset to also reset step counter
    def reset(reset_flags, state, config):
        base_module.reset(reset_flags, state, config)
        wp.launch(_reset_step_count, dim=config.num_worlds,
                  inputs=[reset_flags, state.step_count])

    # Return synthetic module
    return SimpleNamespace(
        __name__=f'{base_module.__name__}+TimeLimit({max_steps})',
        State=ExtendedState,
        Config=base_module.Config,
        Obs=base_module.Obs,
        transition=transition,
        reward=base_module.reward,
        termination=termination,
        reset=reset,
        obs=base_module.obs,
        legal_actions=base_module.legal_actions,
        # Pass through optional info_capture if present
        **({"info_capture": base_module.info_capture}
           if hasattr(base_module, "info_capture") else {}),
    )
