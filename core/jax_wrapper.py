"""JAX wrappers for Warp-based MDPs.

Two interfaces:

1. Native jax_callable (GPU-only, no CPU round-trip):
    from core.jax_wrapper import create_jax_step

    initial_obs, step_fn = create_jax_step(mdp, obs_dim)
    next_obs, reward, done, returned_returns = step_fn(action)

2. Gymnax-compatible (for PureJaxRL):
    from core.jax_wrapper import GymnaxEnvWrapper, LogWrapper

    env = GymnaxEnvWrapper(mdp_module=gridworld, config=config, obs_dim=2)
    env = LogWrapper(env)
    obs, state = env.reset(jax.random.PRNGKey(0))
    obs, state, reward, done, info = env.step(key, state, action)
"""

import jax
import jax.numpy as jnp
import warp as wp
from warp.jax_experimental import jax_callable
from typing import Any, Tuple, Optional, Callable
from dataclasses import dataclass

from core.mdp_core import create_mdp_from_module
from core.mdp_wrappers import log_episodes
from registry import MDPSpec


# =============================================================================
# Kernel for int32 to float32 conversion (done flags)
# =============================================================================

@wp.kernel
def _copy_int_to_float(src: wp.array(dtype=wp.int32), dst: wp.array(dtype=wp.float32)):
    """Convert int32 done flags to float32 for JAX."""
    i = wp.tid()
    dst[i] = wp.float32(src[i])


# =============================================================================
# Native jax_callable wrapper (GPU-only integration)
# =============================================================================

def create_jax_step(
    mdp: MDPSpec,
    obs_fn: Optional[Callable] = None,
    obs_struct: Optional[Any] = None,
) -> Tuple[jnp.ndarray, Callable]:
    """Create a JAX-callable step function from an MDPSpec.

    Uses jax_callable for GPU-only integration (no CPU round-trips).
    Automatically wraps with log_episodes for episode tracking.

    Args:
        mdp: MDPSpec from registry.make()
        obs_fn: Optional observation function override (default: module.obs_flat_f)
        obs_struct: Optional observation struct override (default: module.FlatObs)

    Returns:
        (initial_obs, step_fn) where:
            initial_obs: JAX array (num_envs, obs_dim)
            step_fn(action) -> (obs, reward, done, returned_returns)

    Example:
        from registry import make
        from core.jax_wrapper import create_jax_step

        mdp = make("gridworld-maze-v0", num_envs=64)
        initial_obs, step_fn = create_jax_step(mdp)

        # In training loop:
        next_obs, reward, done, returned_returns = step_fn(action)
    """
    num_envs = mdp.num_envs
    obs_dim = mdp.obs_dim

    # Wrap with log_episodes for episode tracking
    wrapped_module = log_episodes(mdp.module)

    # Use flat obs by default (for JAX integration)
    if obs_fn is None:
        obs_fn = mdp.module.obs_flat_f
    if obs_struct is None:
        obs_struct = mdp.module.FlatObs

    # Override Obs struct for allocator
    wrapped_module.Obs = obs_struct

    # Create MDP functions with obs override
    init_fn, step_fn = create_mdp_from_module(wrapped_module, obs_f=obs_fn)

    # Initialize MDP - allocates state and all buffers
    state, mdp_config, obs_buf, action_mask_buf, reward_buf, done_buf, info_buf = init_fn(mdp.config)
    warp_state = [state]  # Mutable reference for step updates

    # Define jax_callable step function
    def jax_step_func(
        action: wp.array(dtype=wp.int32),
        # Outputs (allocated by jax_callable)
        obs_out: wp.array2d(dtype=wp.float32),
        reward_out: wp.array(dtype=wp.float32),
        done_out: wp.array(dtype=wp.float32),
        returned_returns_out: wp.array(dtype=wp.float32),
    ):
        """Step MDP and copy outputs to JAX-allocated buffers."""
        warp_state[0] = step_fn(
            warp_state[0], action, mdp_config,
            obs_buf, action_mask_buf, reward_buf, done_buf, info_buf
        )
        wp.copy(obs_out, obs_buf.data)
        wp.copy(reward_out, reward_buf)
        wp.launch(_copy_int_to_float, dim=num_envs, inputs=[done_buf, done_out])
        wp.copy(returned_returns_out, warp_state[0].returned_episode_return)

    jax_step = jax_callable(jax_step_func, num_outputs=4)

    output_dims = {
        "obs_out": (num_envs, obs_dim),
        "reward_out": (num_envs,),
        "done_out": (num_envs,),
        "returned_returns_out": (num_envs,),
    }

    def env_step(action: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Step environment via jax_callable (GPU-only).

        Args:
            action: JAX int32 array (num_envs,)

        Returns:
            obs: (num_envs, obs_dim) float32
            reward: (num_envs,) float32
            done: (num_envs,) float32
            returned_returns: (num_envs,) float32 - episode returns when done
        """
        obs, reward, done, returned_returns = jax_step(action, output_dims=output_dims)
        return obs, reward, done, returned_returns

    # Initial observation via DLPack (stays on GPU)
    initial_obs = jax.dlpack.from_dlpack(obs_buf.data)

    return initial_obs, env_step


# =============================================================================
# Gymnax-compatible wrapper (for PureJaxRL)
# =============================================================================


@dataclass
class EnvParams:
    """Static environment parameters (placeholder for Gymnax compatibility)."""
    pass


class GymnaxEnvWrapper:
    """Wraps a Warp MDP module to Gymnax-compatible interface.

    Gymnax interface:
        reset(key, params) -> (obs, state)
        step(key, state, action, params) -> (obs, state, reward, done, info)

    Note: The key parameter is ignored since Warp MDPs are deterministic.
    Vectorization is built into the Warp kernels (num_worlds), not via vmap.

    For GPU-only integration without Gymnax overhead, use create_jax_step() instead.
    """

    def __init__(
        self,
        mdp_module,
        config,
        obs_dim: int,
        num_actions: int = 4,
        action_dtype=jnp.int32,
    ):
        """Initialize wrapper.

        Args:
            mdp_module: Module with MDP functions (e.g., gridworld)
            config: Warp config struct (already allocated and configured)
            obs_dim: Observation dimension (flattened)
            num_actions: Number of discrete actions
            action_dtype: JAX dtype for actions
        """
        self.mdp_module = mdp_module
        self.config = config
        self.num_envs = config.num_worlds
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.action_dtype = action_dtype

        # Create MDP functions
        self.init_fn, self.step_fn = create_mdp_from_module(mdp_module)

        # Allocate output buffers (reused each step)
        self._obs_buf = mdp_module.Obs.allocate(config)
        self._action_mask_buf = wp.zeros((self.num_envs, num_actions), dtype=wp.int32)
        self._reward_buf = wp.zeros(self.num_envs, dtype=wp.float32)
        self._done_buf = wp.zeros(self.num_envs, dtype=wp.int32)
        self._info_buf = None
        if hasattr(mdp_module, 'Info'):
            self._info_buf = mdp_module.Info.allocate(config)

        # Preallocate action buffer
        self._action_buf = wp.zeros(self.num_envs, dtype=wp.int32)

    def _obs_to_jax(self) -> jnp.ndarray:
        """Convert observation buffer to JAX array (zero-copy via DLPack)."""
        # Warp arrays support __dlpack__ protocol directly
        obs_x = jnp.from_dlpack(self._obs_buf.x)
        obs_y = jnp.from_dlpack(self._obs_buf.y)
        return jnp.stack([obs_x, obs_y], axis=-1)

    def _action_to_warp(self, action: jnp.ndarray):
        """Convert JAX action array to Warp buffer (zero-copy via DLPack)."""
        action_int = action.astype(jnp.int32)
        action_wp = wp.from_dlpack(action_int)
        wp.copy(self._action_buf, action_wp)

    def reset(
        self,
        key: jax.random.PRNGKey,
        params: Optional[EnvParams] = None
    ) -> Tuple[jnp.ndarray, Any]:
        """Reset all environments.

        Args:
            key: JAX PRNG key (ignored - Warp MDPs are deterministic)
            params: Environment parameters (ignored)

        Returns:
            obs: Initial observations (num_envs, obs_dim)
            state: Warp state struct
        """
        state = self.init_fn(self.config)

        # Get initial observations
        self.mdp_module.obs_f(state, self._obs_buf, self.config)
        wp.synchronize()

        obs = self._obs_to_jax()
        return obs, state

    def step(
        self,
        key: jax.random.PRNGKey,
        state: Any,
        action: jnp.ndarray,
        params: Optional[EnvParams] = None,
    ) -> Tuple[jnp.ndarray, Any, jnp.ndarray, jnp.ndarray, dict]:
        """Step all environments.

        Args:
            key: JAX PRNG key (ignored)
            state: Warp state struct
            action: Actions (num_envs,) int32
            params: Environment parameters (ignored)

        Returns:
            obs: Observations (num_envs, obs_dim)
            state: Updated Warp state
            reward: Rewards (num_envs,)
            done: Done flags (num_envs,) as float for JAX compatibility
            info: Info dict
        """
        # Convert action to Warp
        self._action_to_warp(action)

        # Step MDP
        state = self.step_fn(
            state,
            self._action_buf,
            self.config,
            self._obs_buf,
            self._action_mask_buf,
            self._reward_buf,
            self._done_buf,
            self._info_buf,
        )
        wp.synchronize()

        # Convert outputs to JAX (Warp arrays support __dlpack__ directly)
        obs = self._obs_to_jax()
        reward = jnp.from_dlpack(self._reward_buf)
        done = jnp.from_dlpack(self._done_buf).astype(jnp.float32)

        # Build info dict
        info = {}
        if self._info_buf is not None:
            info["final_episode_length"] = jnp.from_dlpack(
                self._info_buf.final_episode_length
            )

        return obs, state, reward, done, info

    def observation_space(self, params: Optional[EnvParams] = None):
        """Return observation space (for Gymnax compatibility)."""
        # Lazy import to avoid dependency if not using Gymnax
        try:
            from gymnax.environments.spaces import Box
            return Box(
                low=0.0,
                high=1.0,
                shape=(self.obs_dim,),
                dtype=jnp.float32,
            )
        except ImportError:
            return {"shape": (self.obs_dim,), "dtype": jnp.float32}

    def action_space(self, params: Optional[EnvParams] = None):
        """Return action space (for Gymnax compatibility)."""
        try:
            from gymnax.environments.spaces import Discrete
            return Discrete(num_categories=4)  # up, down, left, right
        except ImportError:
            return {"n": 4, "dtype": jnp.int32}



class LogWrapper:
    """Wraps environment to log episode returns and lengths.

    Compatible with PureJaxRL's LogWrapper pattern.
    For use with GymnaxEnvWrapper only.

    Note: create_jax_step() has built-in episode logging via log_episodes wrapper.
    """

    def __init__(self, env: GymnaxEnvWrapper):
        self._env = env
        self.num_envs = env.num_envs
        self.obs_dim = env.obs_dim

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(
        self,
        key: jax.random.PRNGKey,
        params: Optional[EnvParams] = None
    ) -> Tuple[jnp.ndarray, dict]:
        """Reset with logging state."""
        obs, env_state = self._env.reset(key, params)

        log_state = {
            "env_state": env_state,
            "episode_returns": jnp.zeros(self.num_envs),
            "episode_lengths": jnp.zeros(self.num_envs, dtype=jnp.int32),
            "returned_episode_returns": jnp.zeros(self.num_envs),
            "returned_episode_lengths": jnp.zeros(self.num_envs, dtype=jnp.int32),
            "timestep": jnp.zeros(self.num_envs, dtype=jnp.int32),
        }
        return obs, log_state

    def step(
        self,
        key: jax.random.PRNGKey,
        state: dict,
        action: jnp.ndarray,
        params: Optional[EnvParams] = None,
    ) -> Tuple[jnp.ndarray, dict, jnp.ndarray, jnp.ndarray, dict]:
        """Step with logging."""
        obs, env_state, reward, done, info = self._env.step(
            key, state["env_state"], action, params
        )

        new_episode_return = state["episode_returns"] + reward
        new_episode_length = state["episode_lengths"] + 1

        # Update log state
        log_state = {
            "env_state": env_state,
            "episode_returns": new_episode_return * (1 - done),
            "episode_lengths": (new_episode_length * (1 - done)).astype(jnp.int32),
            "returned_episode_returns": (
                state["returned_episode_returns"] * (1 - done) +
                new_episode_return * done
            ),
            "returned_episode_lengths": (
                state["returned_episode_lengths"] * (1 - done) +
                new_episode_length * done
            ).astype(jnp.int32),
            "timestep": state["timestep"] + 1,
        }

        # Add logging info
        info["returned_episode_returns"] = log_state["returned_episode_returns"]
        info["returned_episode_lengths"] = log_state["returned_episode_lengths"]
        info["timestep"] = log_state["timestep"]
        info["returned_episode"] = done

        return obs, log_state, reward, done, info
