"""
Core MDP Framework

Stateless MDP architecture for GPU-accelerated reinforcement learning.

Key Modules:
    - mdp_core: MDP factory functions (create_mdp, create_mdp_from_module)
    - mdp_wrappers: Common wrappers (time_limit, log_episodes)
    - jax_wrapper: JAX integration (create_jax_step, WarpEnvWrapper)
    - spec: Observation and action specs (ObsType, ActionSpec)

Usage:
    from registry import make
    from core.jax_wrapper import create_jax_step

    mdp = make("gridworld-maze-v0", num_envs=64)
    state, obs, action_mask, step_fn = create_jax_step(mdp)
"""

from .mdp_core import (
    create_mdp,
    create_mdp_from_module,
    extend_struct,
    copy_state_fields,
    add_clone_method,
    get_spec,
)
from .mdp_wrappers import (
    time_limit,
)
from .spec import (
    ObsType,
    ActionSpec,
    action_spec,
    ObservationSpec,
    infer_obs_spec,
)

__all__ = [
    # MDP Core
    "create_mdp",
    "create_mdp_from_module",
    "extend_struct",
    "copy_state_fields",
    "add_clone_method",
    "get_spec",
    # MDP Wrappers
    "time_limit",
    # Specs
    "ObsType",
    "ActionSpec",
    "action_spec",
    "ObservationSpec",
    "infer_obs_spec",
]
