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
import numpy as np
import warp as wp
from warp.jax_experimental import jax_callable
from typing import Any, Tuple, Optional, Callable
from dataclasses import dataclass

from core.mdp_core import create_mdp_from_module
from core.mdp_wrappers import wrap_step_with_logging
from registry import MDPSpec


# =============================================================================
# Warp struct <-> JAX pytree conversion
# =============================================================================

def warp_struct_to_pytree(struct):
    """Recursively convert a Warp struct to a JAX pytree (nested dict of arrays).

    Uses DLPack for zero-copy GPU transfer where possible.

    Args:
        struct: A Warp struct instance

    Returns:
        A nested dict where leaf values are JAX arrays
    """
    result = {}

    if hasattr(struct, '_cls') and hasattr(struct._cls, 'vars'):
        for name, var in struct._cls.vars.items():
            value = getattr(struct, name)

            if value is None:
                result[name] = None
            elif isinstance(value, wp.array):
                # Zero-copy via DLPack (Warp -> JAX)
                # Note: contiguous() ensures DLPack works with strided views
                result[name] = jax.dlpack.from_dlpack(value.contiguous())
            elif hasattr(value, '_cls'):
                # Nested struct - recurse
                result[name] = warp_struct_to_pytree(value)
            else:
                # Scalar or other type
                try:
                    result[name] = jnp.array(value)
                except:
                    result[name] = value

    return result


def pytree_to_numpy(pytree):
    """Convert JAX pytree to numpy pytree (for CPU storage)."""
    def convert(x):
        if isinstance(x, jnp.ndarray):
            return np.array(x)
        elif isinstance(x, dict):
            return {k: convert(v) for k, v in x.items()}
        elif isinstance(x, (list, tuple)):
            return type(x)(convert(v) for v in x)
        else:
            return x
    return convert(pytree)


def pytree_to_warp_struct(pytree, struct):
    """Copy values from pytree back into a Warp struct (in-place).

    Uses DLPack for zero-copy GPU transfer where possible.

    Args:
        pytree: Nested dict of JAX arrays
        struct: Target Warp struct to copy into

    Returns:
        The same struct (modified in place)
    """
    if hasattr(struct, '_cls') and hasattr(struct._cls, 'vars'):
        for name, var in struct._cls.vars.items():
            if name not in pytree:
                continue

            value = pytree[name]
            target = getattr(struct, name)

            if value is None:
                continue
            elif isinstance(target, wp.array):
                # Zero-copy via DLPack (JAX -> Warp)
                src = wp.from_dlpack(value)
                wp.copy(target, src)
            elif hasattr(target, '_cls'):
                # Nested struct - recurse
                pytree_to_warp_struct(value, target)

    return struct


# =============================================================================
# Generic struct leaf extraction and dynamic jax_callable builder
# =============================================================================

def get_struct_leaves(struct, prefix="", path_prefix=""):
    """Recursively get all array leaves from a Warp struct in sorted order.

    This is used to build jax_callable functions dynamically for any struct.
    Returns leaves in sorted key order to match JAX pytree traversal.

    Args:
        struct: Warp struct instance
        prefix: Current prefix for flattened param names (uses __ separator)
        path_prefix: Current accessor path (uses . separator for struct access)

    Returns:
        List of (flat_name, accessor_path, wp_array, dtype, ndim) tuples where:
            flat_name: Name for JAX params (e.g., "agents__pos__x")
            accessor_path: Python accessor path (e.g., "agents.pos.x")
            wp_array: The Warp array instance
            dtype: Warp dtype (e.g., wp.float32)
            ndim: Number of dimensions (1 for array, 2 for array2d, etc.)

    Note:
        Uses double underscore (__) for nesting to avoid collisions with
        field names containing single underscores (e.g., pos_x).
    """
    leaves = []
    if hasattr(struct, '_cls') and hasattr(struct._cls, 'vars'):
        for name in sorted(struct._cls.vars.keys()):
            value = getattr(struct, name)
            # Use __ for nesting to avoid collision with field names like pos_x
            flat_name = f"{prefix}__{name}" if prefix else name
            accessor = f"{path_prefix}.{name}" if path_prefix else name
            if isinstance(value, wp.array):
                leaves.append((flat_name, accessor, value, value.dtype, len(value.shape)))
            elif hasattr(value, '_cls'):
                leaves.extend(get_struct_leaves(value, flat_name, accessor))
    return leaves


def build_stateless_jax_step(struct, step_kernel, launch_dim, extra_inputs=None):
    """Build a jax_callable that passes state arrays through inputs/outputs.

    This enables truly stateless operation where state flows as JAX pytrees
    through jax.lax.scan (no tracer issues since arrays are passed through
    jax_callable inputs/outputs, not converted via DLPack during tracing).

    Args:
        struct: Warp struct instance (for shape/dtype info)
        step_kernel: Warp kernel that takes the struct as its first input
        launch_dim: Dimension for wp.launch (typically num_envs)
        extra_inputs: Optional list of (name, wp_array) for additional kernel inputs

    Returns:
        (jax_step, output_dims, leaves) tuple where:
            jax_step: jax_callable function taking flattened state arrays
            output_dims: Dict mapping output param names to shapes
            leaves: List of leaf info from get_struct_leaves
    """
    leaves = get_struct_leaves(struct)
    num_leaves = len(leaves)

    # Build function parameters
    input_params = []
    output_params = []
    copy_in = []
    copy_out = []

    for name, accessor, arr, dtype, ndim in leaves:
        # Type annotation for Warp
        if ndim == 1:
            arr_type = f"wp.array(dtype=wp.{dtype.__name__})"
        elif ndim == 2:
            arr_type = f"wp.array2d(dtype=wp.{dtype.__name__})"
        else:
            arr_type = f"wp.array{ndim}d(dtype=wp.{dtype.__name__})"

        input_params.append(f"    {name}_in: {arr_type},")
        output_params.append(f"    {name}_out: {arr_type},")

        # Use accessor path for struct access
        copy_in.append(f"    wp.copy(struct.{accessor}, {name}_in)")
        copy_out.append(f"    wp.copy({name}_out, struct.{accessor})")

    # Generate function code
    func_code = f'''
def step_func(
{chr(10).join(input_params)}
{chr(10).join(output_params)}
):
{chr(10).join(copy_in)}
    wp.launch(step_kernel, dim=launch_dim, inputs=[struct])
{chr(10).join(copy_out)}
'''

    # Compile with struct and kernel in scope
    local_vars = {
        'wp': wp,
        'struct': struct,
        'step_kernel': step_kernel,
        'launch_dim': launch_dim
    }
    exec(func_code, local_vars)
    step_func = local_vars['step_func']

    # Create jax_callable
    jax_step = jax_callable(step_func, num_outputs=num_leaves)

    # Output dimensions
    output_dims = {f"{name}_out": arr.shape for name, _, arr, _, _ in leaves}

    return jax_step, output_dims, leaves


def make_pytree_step_wrapper(jax_step_raw, output_dims):
    """Create a pytree-in/pytree-out wrapper for a jax_callable.

    This takes a jax_callable that expects flattened arrays and returns
    a function that accepts/returns nested pytrees (dicts).

    The wrapper:
    1. Flattens the input pytree to arrays (sorted key order)
    2. Calls jax_callable with flattened inputs
    3. Unflattens outputs back to pytree structure

    Args:
        jax_step_raw: jax_callable from build_stateless_jax_step
        output_dims: Output dimensions dict from build_stateless_jax_step

    Returns:
        Function: (state_pytree) -> new_state_pytree
    """
    def jax_step(state_pytree):
        leaves, treedef = jax.tree_util.tree_flatten(state_pytree)
        new_leaves = jax_step_raw(*leaves, output_dims=output_dims)
        return jax.tree_util.tree_unflatten(treedef, new_leaves)
    return jax_step


def build_scannable_mdp_step(
    state,
    step_fn,
    config,
    obs_buf,
    action_mask_buf,
    reward_buf,
    done_buf,
    info_buf,
    num_envs: int,
    obs_dim: int,
    num_actions: int = 4,
):
    """Build a jax_callable for MDP step that's compatible with jax.lax.scan.

    This creates a truly stateless step function where ALL state arrays flow
    through jax_callable inputs/outputs, enabling use with jax.lax.scan.

    Args:
        state: Warp State struct instance
        step_fn: MDP step function
        config: Warp Config struct
        obs_buf: Observation buffer
        action_mask_buf: Action mask buffer
        reward_buf: Reward buffer
        done_buf: Done buffer
        info_buf: Info buffer
        num_envs: Number of environments
        obs_dim: Observation dimension

    Returns:
        (jax_step, output_dims, leaves) where:
            jax_step: Function (state_pytree, action) -> (new_state_pytree, obs, reward, done, info)
            output_dims: Dict of output dimensions
            leaves: State leaf info
    """
    leaves = get_struct_leaves(state)
    num_state_leaves = len(leaves)

    # Build state input parameters
    state_input_params = []
    state_output_params = []
    copy_state_in = []
    copy_state_out = []

    for name, accessor, arr, dtype, ndim in leaves:
        if ndim == 1:
            arr_type = f"wp.array(dtype=wp.{dtype.__name__})"
        elif ndim == 2:
            arr_type = f"wp.array2d(dtype=wp.{dtype.__name__})"
        else:
            arr_type = f"wp.array{ndim}d(dtype=wp.{dtype.__name__})"

        state_input_params.append(f"    {name}_in: {arr_type},")
        state_output_params.append(f"    {name}_out: {arr_type},")
        copy_state_in.append(f"    wp.copy(state.{accessor}, {name}_in)")
        copy_state_out.append(f"    wp.copy({name}_out, state.{accessor})")

    # Generate function with action input and obs/reward/done/action_mask outputs
    # obs_in flows through to restore parent state's observation (enables MCTS branching)
    func_code = f'''
def step_func(
    action_in: wp.array(dtype=wp.int32),
    obs_in: wp.array2d(dtype=wp.float32),
{chr(10).join(state_input_params)}
{chr(10).join(state_output_params)}
    obs_out: wp.array2d(dtype=wp.float32),
    reward_out: wp.array(dtype=wp.float32),
    done_out: wp.array(dtype=wp.float32),
    returned_returns_out: wp.array(dtype=wp.float32),
    action_mask_out: wp.array2d(dtype=wp.int32),
):
    # Restore observation buffer from parent state (critical for MCTS branching)
    wp.copy(obs_buf, obs_in)

    # Copy state arrays from JAX into Warp struct
{chr(10).join(copy_state_in)}

    # Call MDP step
    new_state = step_fn(
        state, action_in, config,
        obs_buf, action_mask_buf, reward_buf, done_buf, info_buf
    )

    # Copy state arrays back
{chr(10).join(copy_state_out)}

    # Copy MDP outputs
    wp.copy(obs_out, obs_buf)
    wp.copy(reward_out, reward_buf)
    wp.launch(termination_to_binary, dim=num_envs, inputs=[done_buf, done_out])
    wp.copy(returned_returns_out, state.returned_episode_return)
    wp.copy(action_mask_out, action_mask_buf.mask)
'''

    # Compile function
    local_vars = {
        'wp': wp,
        'state': state,
        'step_fn': step_fn,
        'config': config,
        'obs_buf': obs_buf,
        'action_mask_buf': action_mask_buf,
        'reward_buf': reward_buf,
        'done_buf': done_buf,
        'info_buf': info_buf,
        'num_envs': num_envs,
        'termination_to_binary': _termination_to_binary,
    }
    exec(func_code, local_vars)
    step_func = local_vars['step_func']

    # Total outputs: state arrays + obs + reward + done + returned_returns + action_mask
    num_outputs = num_state_leaves + 5
    jax_step_raw = jax_callable(step_func, num_outputs=num_outputs)

    # Build output_dims
    output_dims = {}
    for name, _, arr, _, _ in leaves:
        output_dims[f"{name}_out"] = arr.shape
    output_dims["obs_out"] = (num_envs, obs_dim)
    output_dims["reward_out"] = (num_envs,)
    output_dims["done_out"] = (num_envs,)
    output_dims["returned_returns_out"] = (num_envs,)
    output_dims["action_mask_out"] = (num_envs, num_actions)

    # Create pytree wrapper
    def jax_step(state_pytree: dict, obs: jnp.ndarray, action: jnp.ndarray):
        """Step MDP - compatible with jax.lax.scan.

        Args:
            state_pytree: State as nested dict of JAX arrays
            obs: (num_envs, obs_dim) current observation (flows through for MCTS)
            action: (num_envs,) int32 actions

        Returns:
            new_state_pytree: Updated state pytree
            obs: (num_envs, obs_dim) observations
            reward: (num_envs,) rewards
            done: (num_envs,) done flags (float32)
            returned_returns: (num_envs,) episode returns when done
            action_mask: (num_envs, num_actions) legal action mask (int32)
        """
        # Flatten state pytree (sorted key order matches our leaves)
        state_leaves, treedef = jax.tree_util.tree_flatten(state_pytree)

        # Call jax_callable: action, obs_in, state_in..., state_out..., obs, reward, done, returns, action_mask
        all_outputs = jax_step_raw(action, obs, *state_leaves, output_dims=output_dims)

        # Split outputs: first num_state_leaves are state, rest are obs/reward/done/returns/action_mask
        new_state_leaves = all_outputs[:num_state_leaves]
        new_obs, reward, done, returned_returns, action_mask = all_outputs[num_state_leaves:]

        # Unflatten state back to pytree
        new_state_pytree = jax.tree_util.tree_unflatten(treedef, new_state_leaves)

        return new_state_pytree, new_obs, reward, done, returned_returns, action_mask

    return jax_step, output_dims, leaves


# =============================================================================
# Kernel for termination signal normalization
# =============================================================================

@wp.kernel
def _termination_to_binary(src: wp.array(dtype=wp.int32), dst: wp.array(dtype=wp.float32)):
    """Convert termination signal to binary float (0.0 or 1.0)."""
    i = wp.tid()
    dst[i] = wp.float32(wp.min(src[i], 1))


# =============================================================================
# Native jax_callable wrapper (GPU-only integration)
# =============================================================================

def create_jax_step(
    mdp: MDPSpec,
    scannable: bool = True,
) -> Tuple[dict, jnp.ndarray, jnp.ndarray, Callable]:
    """Create a stateless JAX step function from an MDPSpec.

    State and observation flow as pytrees - truly stateless. Observation flows
    through step_fn to enable correct MCTS branching (each branch gets its own
    observation buffer via JAX's copy-on-write semantics).

    Args:
        mdp: MDPSpec from registry.make()
        scannable: If True (default), returns a step function compatible with
            jax.lax.scan. If False, uses DLPack conversion (Python loop only).

    Returns:
        (initial_state, initial_obs, initial_action_mask, step_fn) where:
            initial_state: State as pytree (nested dict of JAX arrays)
            initial_obs: JAX array (num_envs, obs_dim)
            initial_action_mask: JAX array (num_envs, num_actions) legal action mask
            step_fn(state, obs, action) -> (new_state, obs, reward, done, returned_returns, action_mask)

    Example with jax.lax.scan:
        from registry import make
        from core.jax_wrapper import create_jax_step

        mdp = make("gridworld-maze-v0", num_envs=64)
        state, obs, action_mask, step_fn = create_jax_step(mdp)

        # With jax.lax.scan (fast, no Python overhead):
        def scan_step(carry, action):
            state, obs, action_mask = carry
            new_state, new_obs, reward, done, returns, action_mask = step_fn(state, obs, action)
            return (new_state, new_obs, action_mask), (new_obs, reward, done)

        actions = jnp.zeros((100, 64), dtype=jnp.int32)
        (final_state, final_obs, _), trajectory = jax.lax.scan(
            scan_step, (state, obs, action_mask), actions
        )
    """
    num_envs = mdp.num_envs
    obs_dim = mdp.obs_type.spec.size
    num_actions = mdp.action_spec.n

    # Wrap mdp.init/step with episode logging (preserves action wrapping)
    init_fn, step_fn, ExtendedState = wrap_step_with_logging(
        mdp.init, mdp.step, mdp.module.State, mdp.config
    )

    # Initialize MDP - allocates state and all buffers
    # Order: state, config, obs, action_mask, reward, done, info
    result = init_fn(mdp.config)
    warp_state = result[0]
    mdp_config = result[1]
    obs_buf = result[2]
    action_mask_buf = result[3]
    reward_buf = result[4]
    done_buf = result[5]
    info_buf = result[6]

    if scannable:
        # Build scannable step function (state arrays flow through jax_callable)
        env_step, _, _ = build_scannable_mdp_step(
            warp_state,
            step_fn,
            mdp_config,
            obs_buf,
            action_mask_buf,
            reward_buf,
            done_buf,
            info_buf,
            num_envs,
            obs_dim,
            num_actions,
        )
    else:
        # Legacy: DLPack conversion (Python loop only, no scan)
        warp_state_ref = [warp_state]

        def jax_step_func(
            action: wp.array(dtype=wp.int32),
            obs_in: wp.array2d(dtype=wp.float32),
            obs_out: wp.array2d(dtype=wp.float32),
            reward_out: wp.array(dtype=wp.float32),
            done_out: wp.array(dtype=wp.float32),
            returned_returns_out: wp.array(dtype=wp.float32),
            action_mask_out: wp.array2d(dtype=wp.int32),
        ):
            wp.copy(obs_buf, obs_in)
            warp_state_ref[0] = step_fn(
                warp_state_ref[0], action, mdp_config,
                obs_buf, action_mask_buf, reward_buf, done_buf, info_buf
            )
            wp.copy(obs_out, obs_buf)
            wp.copy(reward_out, reward_buf)
            wp.launch(_termination_to_binary, dim=num_envs, inputs=[done_buf, done_out])
            wp.copy(returned_returns_out, warp_state_ref[0].returned_episode_return)
            wp.copy(action_mask_out, action_mask_buf.mask)

        jax_step = jax_callable(jax_step_func, num_outputs=5)
        output_dims = {
            "obs_out": (num_envs, obs_dim),
            "reward_out": (num_envs,),
            "done_out": (num_envs,),
            "returned_returns_out": (num_envs,),
            "action_mask_out": (num_envs, num_actions),
        }

        def env_step(state_pytree: dict, obs: jnp.ndarray, action: jnp.ndarray):
            pytree_to_warp_struct(state_pytree, warp_state_ref[0])
            new_obs, reward, done, returned_returns, action_mask = jax_step(action, obs, output_dims=output_dims)
            new_state_pytree = warp_struct_to_pytree(warp_state_ref[0])
            return new_state_pytree, new_obs, reward, done, returned_returns, action_mask

    # Initial observation via DLPack (stays on GPU)
    initial_obs = jax.dlpack.from_dlpack(obs_buf)

    # Initial action mask via DLPack (stays on GPU)
    # action_mask_buf is a struct with .mask field containing the actual array
    initial_action_mask = jax.dlpack.from_dlpack(action_mask_buf.mask)

    # Initial state as pytree
    initial_state = warp_struct_to_pytree(warp_state)

    return initial_state, initial_obs, initial_action_mask, env_step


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
