"""JAX wrapper for Warp-based MDPs.

Adapts our stateless MDP interface to the Gymnax interface used by PureJaxRL.

Usage:
    from envs.jax_wrapper import GridworldImageWrapper
    from envs import gridworld, gridworld_levels

    # Create wrapper with image observations
    env = GridworldImageWrapper(config)

    # Use with PureJaxRL
    obs, state = env.reset(jax.random.PRNGKey(0))
    # obs shape: (num_envs, 4, grid_height, grid_width)
    # channels: 0=walls, 1=agent, 2=goals, 3=lava

    obs, state, reward, done, info = env.step(key, state, action)
"""

import jax
import jax.numpy as jnp
import warp as wp
from typing import Any, Tuple, Optional
from dataclasses import dataclass

from core.mdp_core import create_mdp_from_module


@dataclass
class EnvParams:
    """Static environment parameters (placeholder for Gymnax compatibility)."""
    pass


class WarpEnvWrapper:
    """Wraps a Warp MDP module to Gymnax-compatible interface.

    Gymnax interface:
        reset(key, params) -> (obs, state)
        step(key, state, action, params) -> (obs, state, reward, done, info)

    Note: The key parameter is ignored since Warp MDPs are deterministic.
    Vectorization is built into the Warp kernels (num_worlds), not via vmap.
    """

    def __init__(
        self,
        mdp_module,
        config,
        obs_dim: int,
        action_dtype=jnp.int32,
    ):
        """Initialize wrapper.

        Args:
            mdp_module: Module with MDP functions (e.g., gridworld)
            config: Warp config struct (already allocated and configured)
            obs_dim: Observation dimension (flattened)
            action_dtype: JAX dtype for actions
        """
        self.mdp_module = mdp_module
        self.config = config
        self.num_envs = config.num_worlds
        self.obs_dim = obs_dim
        self.action_dtype = action_dtype

        # Create MDP functions
        self.init_fn, self.step_fn = create_mdp_from_module(mdp_module)

        # Allocate output buffers (reused each step)
        self._obs_buf = mdp_module.Obs.allocate(config)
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
        self.mdp_module.obs(state, self._obs_buf, self.config)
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

    @property
    def num_actions(self) -> int:
        """Number of discrete actions."""
        return 4


class LogWrapper:
    """Wraps environment to log episode returns and lengths.

    Compatible with PureJaxRL's LogWrapper pattern.
    """

    def __init__(self, env: WarpEnvWrapper):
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


class GridworldImageWrapper:
    """Gridworld wrapper with multi-channel image observations.

    Observation shape: (num_envs, 4, grid_height, grid_width)
    Channels:
        0 = walls (1 where wall, 0 elsewhere)
        1 = agent (1 at agent position, 0 elsewhere)
        2 = goals (1 at goal positions, 0 elsewhere)
        3 = lava (1 where lava, 0 elsewhere)

    Compatible with PureJaxRL's Gymnax interface.
    """

    def __init__(self, config):
        """Initialize wrapper.

        Args:
            config: Gridworld Config struct (already allocated and configured)
        """
        from envs import gridworld
        from core.mdp_core import create_mdp_from_module

        self.mdp_module = gridworld
        self.config = config
        self.num_envs = config.num_worlds
        self.grid_height = config.grid_height
        self.grid_width = config.grid_width
        self.num_channels = gridworld.NUM_IMG_CHANNELS

        # Observation shape for Gymnax
        self.obs_shape = (self.num_channels, self.grid_height, self.grid_width)
        self.obs_dim = self.num_channels * self.grid_height * self.grid_width

        # Create MDP functions
        self.init_fn, self.step_fn = create_mdp_from_module(gridworld)

        # Allocate output buffers
        self._obs_buf = gridworld.ImageObs.allocate(config)
        self._reward_buf = wp.zeros(self.num_envs, dtype=wp.float32)
        self._done_buf = wp.zeros(self.num_envs, dtype=wp.int32)
        self._info_buf = gridworld.Info.allocate(config)

        # Preallocate action buffer
        self._action_buf = wp.zeros(self.num_envs, dtype=wp.int32)

    def _obs_to_jax(self) -> jnp.ndarray:
        """Convert image observation buffer to JAX array."""
        # Get flattened data and reshape to (N, C, H, W)
        obs_flat = jnp.from_dlpack(self._obs_buf.data)
        return obs_flat.reshape(
            self.num_envs, self.num_channels, self.grid_height, self.grid_width
        )

    def _action_to_warp(self, action: jnp.ndarray):
        """Convert JAX action array to Warp buffer."""
        action_int = action.astype(jnp.int32)
        action_wp = wp.from_dlpack(action_int)
        wp.copy(self._action_buf, action_wp)

    def reset(
        self,
        key: jax.random.PRNGKey,
        params: Optional[EnvParams] = None
    ) -> Tuple[jnp.ndarray, Any]:
        """Reset all environments.

        Returns:
            obs: Image observations (num_envs, 4, H, W)
            state: Warp state struct
        """
        state = self.init_fn(self.config)

        # Get initial observations
        self.mdp_module.image_obs(state, self._obs_buf, self.config)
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

        Returns:
            obs: Image observations (num_envs, 4, H, W)
            state: Updated Warp state
            reward: Rewards (num_envs,)
            done: Done flags (num_envs,)
            info: Info dict
        """
        # Convert action to Warp
        self._action_to_warp(action)

        # Step MDP (uses standard obs internally, we compute image obs separately)
        # We need a dummy obs buffer for the step function
        dummy_obs = self.mdp_module.Obs.allocate(self.config)
        state = self.step_fn(
            state,
            self._action_buf,
            self.config,
            dummy_obs,
            self._reward_buf,
            self._done_buf,
            self._info_buf,
        )

        # Compute image observations
        self.mdp_module.image_obs(state, self._obs_buf, self.config)
        wp.synchronize()

        # Convert outputs to JAX
        obs = self._obs_to_jax()
        reward = jnp.from_dlpack(self._reward_buf)
        done = jnp.from_dlpack(self._done_buf).astype(jnp.float32)

        info = {
            "final_episode_length": jnp.from_dlpack(
                self._info_buf.final_episode_length
            )
        }

        return obs, state, reward, done, info

    def observation_space(self, params: Optional[EnvParams] = None):
        """Return observation space."""
        try:
            from gymnax.environments.spaces import Box
            return Box(
                low=0,
                high=1,
                shape=self.obs_shape,
                dtype=jnp.int32,
            )
        except ImportError:
            return {"shape": self.obs_shape, "dtype": jnp.int32}

    def action_space(self, params: Optional[EnvParams] = None):
        """Return action space."""
        try:
            from gymnax.environments.spaces import Discrete
            return Discrete(num_categories=4)
        except ImportError:
            return {"n": 4, "dtype": jnp.int32}

    @property
    def num_actions(self) -> int:
        """Number of discrete actions."""
        return 4
