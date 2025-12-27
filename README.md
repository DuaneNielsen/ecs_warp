# ECS Warp

GPU-accelerated environments for reinforcement learning using NVIDIA Warp.

## DESIGN PRINCIPLES

### 1. Stateless, Clean Separation Between Data and Functions

State is pure data (wp.struct of arrays). Functions are stateless transforms:

```python
@wp.struct
class State:
    pos: wp.array(dtype=wp.vec2i)
    terrain: wp.array(dtype=wp.int32)

def transition(state, action, config):
    wp.launch(move_kernel, ...)  # Modifies state in place

def reward(state, reward_buf, config):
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

Clone is automatically added to State, Obs, and Info structs. It deep-copies all arrays, including nested structs.

### 3. ECS Design with SoA Data Layout

Structure of Arrays (SoA) with world dimension first:

```
# Array shapes: (num_worlds, ...)
state.pos       # (num_worlds,) of vec2i
state.terrain   # (num_worlds, grid_size) of int32
state.goals     # (num_worlds, max_goals) of vec2i
```

Enables coalesced GPU memory access across parallel worlds.

### 4. Rendering is a Separate Concern

Rendering is decoupled from simulation. Can be based on state or observations:

```python
# Option A: Render from state (full fidelity)
render(state, config)

# Option B: Render from observations (agent's view)
render_obs(obs_buf, config)
```

Simulation runs without rendering. Rendering is optional visualization layer.

### 5. MDP Functions are Separate, Stateless Concerns

Each MDP component is an independent stateless function:

```
transition(state, action, config)         # S x A -> S'
reward(state, reward_buf, config)         # S -> R
termination(state, done_buf, config)      # S -> {0,1}
obs(state, obs_buf, config)               # S -> O
legal_actions(state, action_mask, config) # S -> valid actions
reset(reset_flags, state, config)         # Reset flagged worlds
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

### 6. Actions and Legal Action Masks

Actions are always arrays. The `legal_actions` function computes valid actions from state.

**Discrete actions**: `int32` array, one-hot mask
```python
# action_mask: (num_worlds, num_actions) int32
# Values: 1 = legal, 0 = illegal
[[1, 0, 1, 1]]  # action 1 is blocked
```

**Continuous actions**: `float32` array, all ones
```python
# action_mask: (num_worlds, action_dim) float32
# Values: all 1.0, meaning [-1, 1] valid for each dimension
[[1.0, 1.0, 1.0]]  # 3D continuous action, all dims valid
```

The dtype encodes the action type:
- `int32` → discrete (mask is 0/1)
- `float32` → continuous (always [-1, 1], environment scales internally)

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
| transition | `(state, action, config)` |
| reward | `(state, reward_buf, config)` |
| termination | `(state, done_buf, config)` |
| reset | `(reset_flags, state, config)` |
| obs | `(state, obs_buf, config)` |
| legal_actions | `(state, action_mask, config)` |

### Optional Functions

| Function | Signature |
|----------|-----------|
| info_capture | `(done_buf, state, info, config)` |
| decode_action | `(action, state, config)` |

### Action Space Wrapper

Use `wrap_action_space()` to remap action representations without changing game logic:

```python
# Inner MDP uses target positions as actions
inner_mdp = create_mdp_from_module(gridworld_positions)

# Wrap with NESW action interface
wrapped_mdp = wrap_action_space(
    inner_mdp,
    decode_action=nesw_to_position,
    legal_actions=compute_nesw_legal_actions,
)
```

See `docs/action_space.md` for the composable action space pattern.

## MDP Registry

Standard experiment configurations packaged as ready-to-use MDPs.

```python
from registry import register, make, list_mdps

# Create MDP by name
env = make("gridworld-maze-v0", num_envs=64)

# List available
print(list_mdps())
```
