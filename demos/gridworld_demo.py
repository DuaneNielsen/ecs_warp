"""Gridworld T-Maze demo with GPU rendering.

Demonstrates:
- Registry-based MDP creation
- T-maze navigation (lava left, goal right)
- Auto-reset on death and goal
- GPU-accelerated rendering
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
import warp as wp
import numpy as np
from registry import make

wp.init()

# Create MDP from registry
mdp = make("gridworld-tmaze-v0", num_envs=4)

print("T-Maze Demo")
print("=" * 50)
print(f"  MDP: gridworld-tmaze-v0")
print(f"  Envs: {mdp.num_envs}")
print(f"  Grid: {mdp.config.grid_width}x{mdp.config.grid_height}")
print(f"  Actions: {mdp.action_spec.n} (NESW: up/down/left/right)")
print()

# Initialize
result = mdp.init(mdp.config)
state, config, obs, action_mask, info = result[0], result[1], result[2], result[3], result[6]

# Show ASCII layout
ascii_renderer = mdp.create_renderer("ascii")
print("T-Maze Layout:")
print(ascii_renderer.render(state))
print()
print("Legend: @ = agent, G = goal, ~ = lava, # = wall")
print("Task: Go up the stem, choose left (lava=death) or right (goal=win)")
print()

# Create GPU renderer
gpu_renderer = mdp.create_renderer("gpu", tile_size=32, grid_cols=2)

# Allocate step buffers
reward = wp.zeros(mdp.num_envs, dtype=wp.float32)
done = wp.zeros(mdp.num_envs, dtype=wp.int32)
action = wp.zeros(mdp.num_envs, dtype=wp.int32)

# NESW: 0=up, 1=down, 2=left, 3=right
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3

# Demo: lava death -> reset -> goal success -> reset
path_to_lava = [UP]*4 + [LEFT]*3   # up stem, turn left to lava
path_to_goal = [UP]*4 + [RIGHT]*3  # up stem, turn right to goal

print("=" * 50)
print("Running demo: Lava (death) -> Goal (success)")
print()

for phase, (path, target) in enumerate([
    (path_to_lava, "LAVA"),
    (path_to_goal, "GOAL"),
]):
    print(f"Phase {phase+1}: Navigating to {target}...")

    for i, move in enumerate(path):
        # Render
        gpu_renderer.render(state)
        time.sleep(0.2)

        if not gpu_renderer.is_running():
            break

        # Step
        wp.copy(action, wp.array([move]*mdp.num_envs, dtype=wp.int32))
        mdp.step(state, action, config, obs, action_mask, reward, done, info)
        wp.synchronize()

        r = reward.numpy()
        d = done.numpy()

        if np.any(d != 0):
            outcome = "DEAD" if d[0] == 3 else "GOAL"
            print(f"  -> {outcome}! reward={r[0]:+.1f}, auto-reset to spawn")
            gpu_renderer.render(state)
            time.sleep(0.5)
            break

    if not gpu_renderer.is_running():
        break
    print()

gpu_renderer.close()
print("Demo complete!")
