# Archetypes and Entity Pooling in Warp

GPU-friendly patterns for ECS with dynamic entity counts.

## Archetype Pattern

Each entity type is a `wp.struct` with arrays for its components:

```python
@wp.struct
class Balls:
    """Ball archetype - multiple balls per world."""
    pos_x: wp.array2d(dtype=wp.float32)    # (num_worlds, max_balls)
    pos_y: wp.array2d(dtype=wp.float32)
    vel_x: wp.array2d(dtype=wp.float32)
    vel_y: wp.array2d(dtype=wp.float32)
    active: wp.array2d(dtype=wp.int32)     # 1 = alive, 0 = dead
    count: wp.array(dtype=wp.int32)        # active count per world

    @staticmethod
    def create(num_worlds: int, max_balls: int) -> 'Balls':
        b = Balls()
        b.pos_x = wp.zeros((num_worlds, max_balls), dtype=wp.float32)
        b.pos_y = wp.zeros((num_worlds, max_balls), dtype=wp.float32)
        b.vel_x = wp.zeros((num_worlds, max_balls), dtype=wp.float32)
        b.vel_y = wp.zeros((num_worlds, max_balls), dtype=wp.float32)
        b.active = wp.zeros((num_worlds, max_balls), dtype=wp.int32)
        b.count = wp.zeros(num_worlds, dtype=wp.int32)
        return b


@wp.struct
class Paddles:
    """Paddle archetype - fixed 2 per world."""
    pos_y: wp.array2d(dtype=wp.float32)    # (num_worlds, 2)
    vel_y: wp.array2d(dtype=wp.float32)
    height: wp.array2d(dtype=wp.float32)

    @staticmethod
    def create(num_worlds: int) -> 'Paddles':
        p = Paddles()
        p.pos_y = wp.zeros((num_worlds, 2), dtype=wp.float32)
        p.vel_y = wp.zeros((num_worlds, 2), dtype=wp.float32)
        p.height = wp.full((num_worlds, 2), 2.0, dtype=wp.float32)
        return p
```

## World Container

```python
class World:
    def __init__(self, num_worlds: int, max_balls: int = 10):
        self.num_worlds = num_worlds
        self.balls = Balls.create(num_worlds, max_balls)
        self.paddles = Paddles.create(num_worlds)
```

## Systems Operate on Archetypes

```python
@wp.kernel
def physics_balls(balls: Balls, dt: float, max_balls: int):
    """System: Update ball positions (only active)."""
    i = wp.tid()  # world index
    for b in range(max_balls):
        if balls.active[i, b] == 1:
            balls.pos_x[i, b] += balls.vel_x[i, b] * dt
            balls.pos_y[i, b] += balls.vel_y[i, b] * dt


@wp.kernel
def physics_paddles(paddles: Paddles, dt: float):
    """System: Update paddle positions."""
    i = wp.tid()  # world index
    for p in range(2):
        paddles.pos_y[i, p] += paddles.vel_y[i, p] * dt
```

## Entity Pooling: Spawn/Despawn

### Strategy 1: Sparse (active mask)

```python
@wp.kernel
def spawn_ball(
    balls: Balls,
    world_idx: wp.array(dtype=wp.int32),
    spawn_x: wp.array(dtype=wp.float32),
    spawn_y: wp.array(dtype=wp.float32),
    max_balls: int,
):
    """Spawn: find first inactive slot."""
    i = wp.tid()
    w = world_idx[i]

    for slot in range(max_balls):
        if balls.active[w, slot] == 0:
            balls.pos_x[w, slot] = spawn_x[i]
            balls.pos_y[w, slot] = spawn_y[i]
            balls.vel_x[w, slot] = 0.0
            balls.vel_y[w, slot] = 0.0
            balls.active[w, slot] = 1
            balls.count[w] += 1
            return


@wp.kernel
def despawn_ball_sparse(balls: Balls, world_idx: int, ball_idx: int):
    """Despawn: mark inactive (leaves gap)."""
    i = wp.tid()
    if i == 0:
        balls.active[world_idx, ball_idx] = 0
        balls.count[world_idx] -= 1
```

**Iteration:** Check active flag for every slot

```python
for b in range(max_balls):
    if balls.active[i, b] == 1:
        # process
```

### Strategy 2: Compact (swap with last)

```python
@wp.kernel
def despawn_ball_compact(balls: Balls, world_idx: int, ball_idx: int):
    """Despawn: swap with last active, decrement count."""
    i = wp.tid()
    if i == 0:
        w = world_idx
        last = balls.count[w] - 1

        if ball_idx != last:
            # Swap all components with last active
            balls.pos_x[w, ball_idx] = balls.pos_x[w, last]
            balls.pos_y[w, ball_idx] = balls.pos_y[w, last]
            balls.vel_x[w, ball_idx] = balls.vel_x[w, last]
            balls.vel_y[w, ball_idx] = balls.vel_y[w, last]

        balls.count[w] -= 1
```

**Iteration:** Only loop up to count (all slots guaranteed active)

```python
for b in range(balls.count[i]):
    # process - no active check needed
```

## Trade-offs

| Approach | Spawn | Despawn | Iterate | Stable Entity IDs |
|----------|-------|---------|---------|-------------------|
| Sparse + active mask | O(n) scan | O(1) | Check every slot | Yes |
| Compact + swap | O(1) append | O(1) swap | Only active slots | No |

## Recommendations

- **RL environments:** Use **compact** - entity identity usually doesn't matter,
  and you want maximum iteration efficiency
- **Games/simulations with references:** Use **sparse** - stable entity IDs needed
  for relationships, targeting, etc.
- **Mixed:** Could use compact for physics entities, sparse for things with
  external references

## Memory Layout

```
Sparse (with gaps):
  World 0: [Ball0, _____, Ball2, _____, Ball4]  count=3, check active[]
  World 1: [Ball0, Ball1, _____, Ball3, _____]  count=3, check active[]

Compact (no gaps):
  World 0: [Ball0, Ball2, Ball4, _____, _____]  count=3, iterate 0..count
  World 1: [Ball0, Ball1, Ball3, _____, _____]  count=3, iterate 0..count
```
