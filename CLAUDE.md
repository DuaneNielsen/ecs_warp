# Project Context

Stateless MDP architecture for GPU-accelerated reinforcement learning.

## Core Framework
- `core/mdp_core.py` - MDP factory: create_mdp_from_module, wrap_action_space, extend_struct
- `core/jax_wrapper.py` - JAX integration: create_jax_step, WarpEnvWrapper
- `core/mdp_wrappers.py` - Wrappers: time_limit
- `core/spec.py` - Observation and action specs: ObsType, ActionSpec

## Registry & Algorithms
- `registry.py` - MDP registry: make(), register(), list_mdps()
- `algos/ppo.py` - PPO training
- `algos/mcts_train.py` - MCTS (AlphaZero-style) training
- `algos/benchmarks.md` - Training benchmark results

## Gridworld Environment
- `envs/gridworld.py` - Vectorized gridworld: Config, State, Obs, kernels
- `envs/gridworld_levels.py` - Level registry: LEVELS dict, apply_level()
- `envs/gridworld_render.py` - ASCII rendering
- `envs/gridworld_gpu_render.py` - GPU rendering
- `envs/benchmark_gridworld.py` - Raw Warp performance benchmark
- `envs/benchmark_gridworld_jax.py` - JAX wrapper performance benchmark
- `envs/gridworld_demo.py` - Interactive demo
- `envs/benchmarks.md` - Environment benchmark results

## Key Patterns

Native Warp (in-place mutation):
```python
from registry import make
import warp as wp

mdp = make("gridworld-tmaze-v0", num_envs=64)
state, config, obs, action_mask, reward, done, info = mdp.init(mdp.config)
actions = wp.zeros(64, dtype=wp.int32)

for _ in range(100):
    mdp.step(state, actions, config, obs, action_mask, reward, done, info)
    wp.synchronize()
```

JAX wrapped (pure functional):
```python
from registry import make
from core.jax_wrapper import create_jax_step
import jax.numpy as jnp

mdp = make("gridworld-tmaze-v0", num_envs=64)
state, obs, action_mask, step_fn = create_jax_step(mdp)
action = jnp.zeros(64, dtype=jnp.int32)

for _ in range(100):
    state, obs, reward, done, returns, action_mask = step_fn(state, obs, action)
```

JAX with jax.lax.scan:
```python
import jax

def scan_step(carry, _):
    state, obs = carry
    action = jnp.zeros(64, dtype=jnp.int32)
    state, obs, reward, done, returns, mask = step_fn(state, obs, action)
    return (state, obs), reward

(final_state, final_obs), rewards = jax.lax.scan(scan_step, (state, obs), None, length=100)
```

Observations flow through step_fn to support MCTS tree search with JAX copy-on-write.
