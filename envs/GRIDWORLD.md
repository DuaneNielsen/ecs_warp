# Gridworld Environment

Vectorized 2D gridworld MDP for reinforcement learning using NVIDIA Warp.

## Overview

- **Terrain types**: Empty, Wall, Lava
- **Actions**: Up, Down, Left, Right
- **Rewards**: +1 goal, -1 lava, 0 otherwise
- **Termination**: Goal reached or lava death

## Quick Start

```python
from envs import gridworld, gridworld_levels
from core.mdp_core import create_mdp_from_module

# Create MDP
init, step = create_mdp_from_module(gridworld)

# Allocate config with level dimensions
w, h = gridworld_levels.get_level_dimensions("maze_simple")
config = gridworld.Config.allocate(
    num_worlds=1024,
    grid_width=w,
    grid_height=h,
    max_goals=3,
)

# Apply level to all worlds
for i in range(config.num_worlds):
    gridworld_levels.apply_level(config, i, "maze_simple")

# Initialize state
state = init(config)

# Allocate buffers
obs = gridworld.Obs.allocate(config)
reward = wp.zeros(config.num_worlds, dtype=wp.float32)
done = wp.zeros(config.num_worlds, dtype=wp.int32)

# Step
action = wp.zeros(config.num_worlds, dtype=wp.int32)  # all UP
state = step(state, action, config, obs, reward, done)
```

## Level Registry

Built-in levels in `gridworld_levels`:

| Level | Description |
|-------|-------------|
| `maze_simple` | 8x8 maze with single goal |
| `maze_lava` | 8x8 maze with lava trap |
| `simple_walls` | 8x8 horizontal barrier, 3 goals |
| `open_lava` | 8x8 open area with lava |
| `empty_8x8` | 8x8 empty grid |
| `corridor` | 8x8 narrow passage |
| `delayed_goal` | 11x3 corridor, agent center, goal 5 right |

### Registry API

```python
from envs import gridworld_levels

# List levels
gridworld_levels.list_levels()  # ['maze_simple', ...]

# Get dimensions
w, h = gridworld_levels.get_level_dimensions("corridor")

# Get raw level data
level = gridworld_levels.get_level("maze_simple")
# {'terrain': [[...]], 'goals': [(7, 4)], 'spawn': (1, 4)}

# Apply to world
gridworld_levels.apply_level(config, world_idx, "maze_simple")

# Register custom level
gridworld_levels.register_level("my_level", terrain, goals, spawn)
```

## Custom Level Configuration

### Array-based (recommended)

```python
W = gridworld.TERRAIN_WALL
L = gridworld.TERRAIN_LAVA
_ = gridworld.TERRAIN_EMPTY

terrain = [
    [_, _, _, _],
    [_, W, W, _],
    [_, _, L, _],
    [_, _, _, _],
]
gridworld.configure_world_from_array(config, world_idx, terrain,
                                      goals=[(3, 0)], spawn=(0, 3))
```

Note: Array is `[y][x]` with y=0 at top. Coordinates are flipped internally.

### Low-level API

```python
gridworld.set_spawn(config, world_idx, x, y)
gridworld.add_goal(config, world_idx, x, y)
gridworld.set_walls(config, world_idx, [(x1, y1), (x2, y2)])
gridworld.set_lava(config, world_idx, [(x1, y1), (x2, y2)])
```

## Data Structures

### Config (immutable)

```python
config = gridworld.Config.allocate(
    num_worlds=1024,
    grid_width=8,
    grid_height=8,
    max_goals=3,
)
```

Fields: `num_worlds`, `grid_width`, `grid_height`, `max_goals`, `terrain`, `spawn`, `goals`

### State (mutable)

Allocated via `State.allocate(config)` or `init(config)`.

Fields: `pos`, `episode`, `terrain`, `spawn`, `goals`, `on_goal`

### Output Buffers

| Buffer | Type | Description |
|--------|------|-------------|
| `Obs` | x, y (float32) | Normalized position [0, 1] |
| `Info` | episode length, terminal pos | Captured at termination |
| `ActionMask` | mask (int32, 4) | 1=legal, 0=blocked |

## Terminal Signals

| Value | Meaning |
|-------|---------|
| 0 | Not terminated |
| 1 | Goal reached |
| 2 | Truncated (max length) |
| 3 | Dead (lava) |

## Visualization

```python
gridworld.print_grid(state, config, world_idx=0)
```

Output:
```
  +--------+
  |........|
  |..####..|
  |..#..#..|
  |.A#..#.G|
  |..#..#..|
  |..####..|
  |........|
  |........|
  +--------+
```

Legend: `A`=agent, `G`=goal, `#`=wall, `~`=lava, `.`=empty
