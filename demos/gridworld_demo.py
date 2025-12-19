"""Gridworld environment demo."""

import warp as wp
from envs import gridworld
from core.mdp_core import create_mdp_from_module

wp.init()

# Create MDP from gridworld module using naming conventions
init, step = create_mdp_from_module(gridworld)

# Create config with dimensions
config = gridworld.Config.allocate(
    num_worlds=4,
    grid_width=8,
    grid_height=8,
    max_goals=3,
)

# Configure level layouts in config
# Legend: 0=empty, 1=wall, 2=lava
W = gridworld.TERRAIN_WALL
L = gridworld.TERRAIN_LAVA
_ = gridworld.TERRAIN_EMPTY

# World 0: Maze with single goal
# fmt: off
maze = [
    [_, _, _, _, _, _, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, _, _, W, _, _],  # goal at (7,4), spawn at (1,4)
    [_, _, W, _, _, W, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
]
# fmt: on
gridworld.configure_world_from_array(config, 0, maze, goals=[(7, 4)], spawn=(1, 4))

# World 1: Maze with lava trap
# fmt: off
maze_lava = [
    [_, _, _, _, _, _, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, _, L, L, L, _, _],
    [_, _, _, _, _, _, _, _],
]
# fmt: on
gridworld.configure_world_from_array(config, 1, maze_lava, goals=[(7, 4)], spawn=(1, 4))

# World 2: Simple walls with multiple goals
# fmt: off
simple = [
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
]
# fmt: on
gridworld.configure_world_from_array(config, 2, simple, goals=[(7, 4), (7, 6), (7, 2)], spawn=(1, 4))

# World 3: Open with lava
# fmt: off
open_lava = [
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, L, L, L, _, _],
    [_, _, _, _, _, _, _, _],
]
# fmt: on
gridworld.configure_world_from_array(config, 3, open_lava, goals=[(7, 4)], spawn=(1, 4))

# Initialize state (allocate and reset all worlds)
state = init(config)
wp.synchronize()

print("Vectorized MDP: Convention-based Module Pattern")
print(f"  Config: {config.num_worlds} worlds, {config.grid_width}x{config.grid_height} grid, max_goals={config.max_goals}")
print()
print("  init, step = create_mdp_from_module(gridworld)")
print("  state = init(config)  # allocate and reset all worlds")
print("  step(state, action, config, obs, reward, done, info)")
print("    -> moves, computes reward, auto-resets, returns new obs")
print("    -> done=1 means episode just ended (obs is from new episode)")
print("=" * 60)

# Allocate output buffers
obs_buf = gridworld.Obs.allocate(config)
info_buf = gridworld.Info.allocate(config)
action_mask_buf = gridworld.ActionMask.allocate(config)
reward_buf = wp.zeros(config.num_worlds, dtype=wp.float32)
done_buf = wp.zeros(config.num_worlds, dtype=wp.int32)

# Get initial observations and action mask
gridworld.obs(state, obs_buf, config)
gridworld.action_mask(state, action_mask_buf, config)
wp.synchronize()

print("\nInitial world layouts:")
for i in range(config.num_worlds):
    print(f"\nWorld {i}:")
    gridworld.print_grid(state, config, i)

# Show action masks for initial positions
ACTION_NAMES = ["up", "down", "left", "right"]
print("\nInitial action masks (spawn at (1,4)):")
mask_np = action_mask_buf.mask.numpy()
for w in range(config.num_worlds):
    legal = [ACTION_NAMES[a] for a in range(gridworld.NUM_ACTIONS) if mask_np[w, a] == 1]
    print(f"  World {w}: {legal}")

# Navigate - step includes auto-reset
actions = [
    gridworld.ACTION_DOWN, gridworld.ACTION_DOWN, gridworld.ACTION_DOWN,
    gridworld.ACTION_RIGHT, gridworld.ACTION_RIGHT, gridworld.ACTION_RIGHT,
    gridworld.ACTION_RIGHT, gridworld.ACTION_RIGHT,
    gridworld.ACTION_UP, gridworld.ACTION_UP, gridworld.ACTION_UP,
    gridworld.ACTION_RIGHT,
]

print("\n" + "=" * 60)
print("Navigating (step with auto-reset):")

for i, a in enumerate(actions):
    action = wp.full(config.num_worlds, a, dtype=wp.int32)
    step(state, action, config, obs_buf, reward_buf, done_buf, info_buf)

    # Check if any world terminated
    dones = done_buf.numpy()
    rewards = reward_buf.numpy()
    if dones.any():
        for w in range(config.num_worlds):
            if dones[w]:
                term_str = ["", "GOAL", "", "DEAD"][dones[w]]
                print(f"  Step {i+1}: World {w} -> {term_str} (reward={rewards[w]:.1f}, auto-reset)")

print("\nFinal positions (after auto-resets):")
pos_x_np = state.pos.x.numpy()
pos_y_np = state.pos.y.numpy()

for i in range(config.num_worlds):
    print(f"  World {i}: pos=({pos_x_np[i, 0]}, {pos_y_np[i, 0]})")

print("\nWorld 0 (maze with goal):")
gridworld.print_grid(state, config, 0)

print("\nWorld 1 (maze with lava):")
gridworld.print_grid(state, config, 1)

print("\nWorld 2 (multi-goal):")
gridworld.print_grid(state, config, 2)

print("\nWorld 3 (open with lava):")
gridworld.print_grid(state, config, 3)
