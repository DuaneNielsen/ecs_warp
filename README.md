# ECS Warp

GPU-accelerated environments for reinforcement learning using NVIDIA Warp.

## Quick Start

```python
from registry import make
from core.jax_wrapper import create_jax_step

# Create environment
mdp = make("gridworld-tmaze-lava-v0", num_envs=64)

# Get JAX-compatible step function
state, obs, action_mask, step_fn = create_jax_step(mdp)

# Step the environment
action = jnp.zeros(64, dtype=jnp.int32)  # All agents go North
new_state, new_obs, reward, done, returned_returns, new_action_mask = step_fn(state, obs, action)
```

## Available Environments

```python
from registry import list_mdps
print(list_mdps())
```

- `gridworld-maze-v0` - Simple maze navigation
- `gridworld-tmaze-v0` - T-maze with goal at one end
- `gridworld-tmaze-lava-v0` - T-maze with lava penalty and goal reward
- `gridworld-tmaze-lava-goalonly-v0` - T-maze with goal reward only (for PPO)
- `gridworld-empty-v0`, `gridworld-corridor-v0`, `gridworld-delayed-v0`
- Size variants: `gridworld-32x32-v0` through `gridworld-512x512-v0`

## Training Algorithms

### PPO

```bash
uv run python algos/ppo.py
```

### MCTS (AlphaZero-style)

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-lava-v0 --num-envs 64
```

See `algos/benchmarks.md` for training results.

## Project Structure

```
algos/              # Training algorithms (PPO, MCTS)
core/               # MDP framework
  mdp_core.py       # MDP factory: create_mdp_from_module, wrap_action_space
  jax_wrapper.py    # JAX integration: create_jax_step, WarpEnvWrapper
  mdp_wrappers.py   # Wrappers: time_limit
  spec.py           # Observation and action specs
envs/               # Environments
  gridworld.py      # Vectorized gridworld implementation
  gridworld_levels.py  # Level registry
  gridworld_render.py  # ASCII rendering
  gridworld_gpu_render.py  # GPU rendering
registry.py         # MDP registry: make(), register(), list_mdps()
```

## Design Principles

### 1. Stateless, Clean Separation Between Data and Functions

State is pure data (wp.struct of arrays). Functions are stateless transforms:

```python
@wp.struct
class State:
    pos: wp.array(dtype=wp.vec2i)
    terrain: wp.array(dtype=wp.int32)

def transition_f(state, action, config):
    wp.launch(move_kernel, ...)  # Modifies state in place

def reward_f(state, reward, config):
    wp.launch(reward_kernel, ...)  # Pure function of state
```

No hidden state. No side effects beyond explicit outputs.

### 2. In-Place Updates, Minimal Memory Footprint

Memory is allocated once at init. All operations modify state in place:

```python
state = init(config)           # Allocate once
for _ in range(1000):
    step(state, action, ...)   # Mutates state in place
```

If you need history, clone before stepping:

```python
state_copy = state.clone()     # Deep copy - user's responsibility
step(state, action, ...)       # Only mutates original
```

### 3. JAX Integration

The `create_jax_step` function wraps Warp MDPs for use with JAX:

```python
from core.jax_wrapper import create_jax_step

state, obs, action_mask, step_fn = create_jax_step(mdp)

# Compatible with jax.lax.scan
def scan_step(carry, _):
    state, obs = carry
    new_state, new_obs, reward, done, returns, mask = step_fn(state, obs, action)
    return (new_state, new_obs), (reward, done)

final_carry, outputs = jax.lax.scan(scan_step, (state, obs), None, length=100)
```

Observations flow through the step function to support MCTS tree search with JAX's copy-on-write semantics.

### 4. MDP Functions are Separate, Stateless Concerns

Each MDP component is an independent stateless function:

```
transition_f(state, action, config)         # S x A -> S'
reward_f(state, reward, config)             # S -> R
termination_f(state, done, config)          # S -> {0,1}
obs_f(state, obs, config)                   # S -> O
legal_actions_f(state, action_mask, config) # S -> valid actions
reset_f(reset_flags, state, config)         # Reset flagged worlds
```

Compose via `create_mdp_from_module`:

```python
init, step = create_mdp_from_module(gridworld)
```

Wrap to extend behavior:

```python
wrapped = time_limit(gridworld, max_steps=1000)
init, step = create_mdp_from_module(wrapped)
```

## MDP Module Interface

Modules must conform to this interface for `create_mdp_from_module`:

### Required Structs

| Struct | Requirements |
|--------|--------------|
| State | `.allocate(config)` method |
| Obs | `.allocate(config)` method |
| ActionMask | `.allocate(config)` method |
| Info | `.allocate(config)` method |

### Required Functions

| Function | Signature |
|----------|-----------|
| transition_f | `(state, action, config)` |
| reward_f | `(state, reward, config)` |
| termination_f | `(state, done, config)` |
| reset_f | `(reset_flags, state, config)` |
| obs_f | `(state, obs, config)` |
| legal_actions_f | `(state, action_mask, config)` |

### Optional Functions

| Function | Signature |
|----------|-----------|
| info_capture_f | `(done, state, info, config)` |
| decode_action_f | `(action, state, config)` |

## Benchmarks

See `envs/benchmarks.md` for environment performance and `algos/benchmarks.md` for training results.

Peak throughput: **9M world-steps/sec** (raw Warp), **1.5M world-steps/sec** (JAX wrapper).
