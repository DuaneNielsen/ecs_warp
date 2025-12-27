# Action Space Design Patterns

Composable patterns for action encoding in vectorized MDPs using Warp.

## Core Concepts

### The MDP Action Flow

```
State × Action → State'
```

An action in RL must be an integer. The challenge is designing how that integer maps to state transitions in a way that is:
- Composable (swap components without rewriting)
- GPU-efficient (parallel validation)
- Scalable (cost proportional to branching factor, not action space size)

### The Factorization

```
Action (int) → Decoder → Intent → Validator → legal?
                              → Applier   → state'
```

| Component | Responsibility |
|-----------|----------------|
| **Decoder** | Maps action index to semantic intent |
| **Intent** | Intermediate representation (e.g., target position) |
| **Validator** | Checks if intent is legal given state |
| **Applier** | Updates state based on intent |
| **Candidates** | Generates actions to validate (sparse) |

## Action Space Representations

### Relative Actions (e.g., NESW)

```python
# Action space: {0, 1, 2, 3} = {N, E, S, W}
# Decoder: action → delta
# Transition: pos' = pos + delta[action]

ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3

ACTION_DELTA = wp.array([
    [0, 1],   # UP: +Y
    [0, -1],  # DOWN: -Y
    [-1, 0],  # LEFT: -X
    [1, 0],   # RIGHT: +X
], dtype=wp.int32)
```

Pros:
- Small action space (4 actions)
- Dense legal mask (all 4 always checked)
- Simple decoder

Cons:
- Doesn't scale to variable-length moves
- Network must learn position-dependent behavior

### Absolute Actions (every position)

```python
# Action space: {0, 1, ..., W*H - 1}
# Decoder: action → (x, y) target
# Transition: pos' = decode(action)

def decode_absolute(action, config):
    x = action % config.grid_width
    y = action // config.grid_width
    return x, y
```

Pros:
- Spatially congruent with conv/transformer architectures
- Action directly encodes destination
- Network outputs spatial logits

Cons:
- Large action space (W × H)
- Sparse legal mask (most actions illegal)
- Requires candidate generation for efficiency

## Intent: The Invariant

Both representations decode to the same **Intent**:

```python
@wp.struct
class MoveIntent:
    target_x: int
    target_y: int
```

The Intent is action-space agnostic. Validator and Applier work on Intent, not raw action indices.

```python
# Relative decoder
def decode_relative(action, state, config) -> MoveIntent:
    return MoveIntent(
        state.pos.x + DELTA[action, 0],
        state.pos.y + DELTA[action, 1]
    )

# Absolute decoder
def decode_absolute(action, state, config) -> MoveIntent:
    return MoveIntent(
        action % config.grid_width,
        action // config.grid_width
    )

# Shared validator - works with either decoder
def is_valid_move(state, intent, config) -> bool:
    return not is_blocked(intent.target_x, intent.target_y, ...)

# Shared applier - works with either decoder
def apply_move(state, intent, config):
    state.pos.x = intent.target_x
    state.pos.y = intent.target_y
```

## Candidate Generation

For large action spaces, don't validate every action. Generate candidates (potentially legal actions) and only validate those.

### The Problem

```python
# Bad: O(action_space_size) per world
for a in range(W * H):
    mask[a] = validate(decode(a))  # checking 1024 actions for 4 legal moves

# Good: O(branching_factor) per world
mask[:] = 0  # default illegal
for a in generate_candidates(state):
    mask[a] = validate(decode(a))  # checking only 4 candidates
```

### Candidate Delta Tables

Define movement rules as delta tables:

```python
# NESW: 4 candidates
NESW_DELTA = wp.array([
    [0, 1], [0, -1], [-1, 0], [1, 0]
], dtype=wp.int32)  # (4, 2)

# Manhattan distance 2: 12 candidates
MANHATTAN_2_DELTA = wp.array([
    [0, 1], [0, 2], [0, -1], [0, -2],
    [1, 0], [2, 0], [-1, 0], [-2, 0],
    [1, 1], [1, -1], [-1, 1], [-1, -1],
], dtype=wp.int32)  # (12, 2)

# Knight moves: 8 candidates
KNIGHT_DELTA = wp.array([
    [1, 2], [2, 1], [2, -1], [1, -2],
    [-1, -2], [-2, -1], [-2, 1], [-1, 2],
], dtype=wp.int32)  # (8, 2)
```

Just swap the delta table to change movement rules.

## GPU Implementation (Warp)

### Generate Candidates Kernel

```python
@wp.kernel
def generate_candidates(
    state: State,
    config: Config,
    delta: wp.array2d(dtype=wp.int32),       # (num_candidates, 2)
    candidates: wp.array3d(dtype=wp.int32),  # (num_worlds, num_candidates, 2)
):
    """Generate candidate target positions from current position + deltas."""
    world, d = wp.tid()  # dim=(num_worlds, num_candidates)

    px = state.pos.x[world, 0]
    py = state.pos.y[world, 0]

    candidates[world, d, 0] = px + delta[d, 0]  # target x
    candidates[world, d, 1] = py + delta[d, 1]  # target y
```

### Validate Candidates Kernel

```python
@wp.kernel
def validate_candidates(
    candidates: wp.array3d(dtype=wp.int32),  # (num_worlds, num_candidates, 2)
    state: State,
    config: Config,
    valid: wp.array2d(dtype=wp.int32),       # (num_worlds, num_candidates)
):
    """Check which candidates are legal (not blocked)."""
    world, c = wp.tid()

    tx = candidates[world, c, 0]
    ty = candidates[world, c, 1]

    blocked = is_blocked(state.terrain, config.grid_width, config.grid_height,
                         world, tx, ty)
    valid[world, c] = wp.where(blocked, 0, 1)
```

### Write Action Mask Kernel

```python
@wp.kernel
def write_action_mask_relative(
    valid: wp.array2d(dtype=wp.int32),   # (num_worlds, num_candidates)
    mask: wp.array2d(dtype=wp.int32),    # (num_worlds, num_actions)
):
    """Write valid candidates to action mask (relative: candidate = action)."""
    world, c = wp.tid()
    mask[world, c] = valid[world, c]


@wp.kernel
def write_action_mask_absolute(
    valid: wp.array2d(dtype=wp.int32),       # (num_worlds, num_candidates)
    candidates: wp.array3d(dtype=wp.int32),  # (num_worlds, num_candidates, 2)
    config: Config,
    mask: wp.array2d(dtype=wp.int32),        # (num_worlds, grid_width * grid_height)
):
    """Write valid candidates to action mask (absolute: target pos → action)."""
    world, c = wp.tid()

    if valid[world, c] != 0:
        tx = candidates[world, c, 0]
        ty = candidates[world, c, 1]
        # Bounds check for safety
        if tx >= 0 and tx < config.grid_width and ty >= 0 and ty < config.grid_height:
            action_idx = ty * config.grid_width + tx
            mask[world, action_idx] = 1
```

### Fused Single-Kernel Version

For simple cases, fuse all steps:

```python
@wp.kernel
def legal_mask_fused(
    state: State,
    config: Config,
    delta: wp.array2d(dtype=wp.int32),   # (num_candidates, 2)
    mask: wp.array2d(dtype=wp.int32),    # (num_worlds, num_actions)
):
    """Fused: generate + validate + write in one kernel."""
    world, c = wp.tid()  # dim=(num_worlds, num_candidates)

    # Generate candidate
    px = state.pos.x[world, 0]
    py = state.pos.y[world, 0]
    tx = px + delta[c, 0]
    ty = py + delta[c, 1]

    # Validate
    blocked = is_blocked(state.terrain, config.grid_width, config.grid_height,
                         world, tx, ty)

    # Write (for relative actions: c = action index)
    mask[world, c] = wp.where(blocked, 0, 1)
```

## Complexity Analysis

| Approach | Threads Launched | Work per Thread |
|----------|------------------|-----------------|
| Naive (all actions) | num_worlds × action_space | O(1) |
| Candidate-based | num_worlds × branching_factor | O(1) |

For gridworld 32×32 with NESW movement:
- Naive: N × 1024 threads, mostly writing zeros
- Candidate: N × 4 threads, all useful work

For chess with ~30 legal moves from 1858 possible:
- Naive: N × 1858 threads
- Candidate: N × ~30 threads (per piece × moves)

## Transition Function

The transition uses the same decoder and applier:

```python
@wp.kernel
def movement_system(
    action: wp.array(dtype=wp.int32),
    state: State,
    config: Config,
    delta: wp.array2d(dtype=wp.int32),
):
    """Apply action: decode to intent, validate, apply."""
    i = wp.tid()
    a = action[i]

    # Decode: action → intent (target position)
    new_x = state.pos.x[i, 0] + delta[a, 0]
    new_y = state.pos.y[i, 0] + delta[a, 1]

    # Validate + Apply (only if valid)
    if not is_blocked(state.terrain, config.grid_width, config.grid_height,
                      i, new_x, new_y):
        state.pos.x[i, 0] = new_x
        state.pos.y[i, 0] = new_y
```

Note: The transition still validates because the policy might output an illegal action (exploration, numerical issues, etc.). The legal mask is for the policy; the transition check is for safety.

## Comparison with Chess Architectures

| System | Action Space | Decoder | Candidates |
|--------|-------------|---------|------------|
| Gridworld NESW | 4 | `pos + delta[a]` | All 4 |
| Gridworld absolute | W×H | `(a % W, a // W)` | 4 neighbors |
| AlphaZero CNN | 8×8×73 | Move-type planes | Per piece |
| Leela Transformer | 1858 | Move lookup table | Per piece |
| Chessformer | 64×64 | Source-dest attention | Attention scores |

The same Intent concept applies:
- Gridworld Intent: `(target_x, target_y)`
- Chess Intent: `(from_square, to_square, promotion)`

## Extending to Other Action Types

The pattern generalizes beyond movement:

```python
@wp.struct
class ActionIntent:
    kind: int       # 0=move, 1=pickup, 2=use, 3=attack
    target_x: int
    target_y: int
    item_id: int    # for pickup/use

# Dispatcher based on intent kind
@wp.kernel
def apply_intent(state: State, intent: ActionIntent, config: Config):
    if intent.kind == ACTION_MOVE:
        apply_move(state, intent, config)
    elif intent.kind == ACTION_PICKUP:
        apply_pickup(state, intent, config)
    # ...
```

Different action types can have different candidate generators, validators, and appliers, but share the Intent dispatch pattern.
