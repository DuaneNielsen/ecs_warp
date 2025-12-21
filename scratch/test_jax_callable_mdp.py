"""Prototype: MDP step using jax_callable.

jax_callable wraps a Python function that can launch multiple Warp kernels,
keeping everything on GPU.
"""

import jax
import jax.numpy as jnp
import warp as wp
from functools import partial

from warp.jax_experimental import jax_callable

wp.init()

# =============================================================================
# Simple inline MDP (not using gridworld to keep it simple)
# =============================================================================

NUM_ENVS = 64
GRID_SIZE = 8
GOAL_X = 6
GOAL_Y = 4
SPAWN_X = 1
SPAWN_Y = 4

# Action deltas: up, down, left, right
ACTION_DELTA_X = wp.constant(wp.vec4i(0, 0, -1, 1))
ACTION_DELTA_Y = wp.constant(wp.vec4i(1, -1, 0, 0))

@wp.kernel
def move_kernel(
    action: wp.array(dtype=wp.int32),
    pos_x: wp.array(dtype=wp.int32),
    pos_y: wp.array(dtype=wp.int32),
    grid_size: int,
):
    """Move agent based on action, clamp to grid bounds."""
    i = wp.tid()
    a = action[i]
    dx = ACTION_DELTA_X[a]
    dy = ACTION_DELTA_Y[a]
    new_x = wp.clamp(pos_x[i] + dx, 0, grid_size - 1)
    new_y = wp.clamp(pos_y[i] + dy, 0, grid_size - 1)
    pos_x[i] = new_x
    pos_y[i] = new_y


@wp.kernel
def compute_reward_done_kernel(
    pos_x: wp.array(dtype=wp.int32),
    pos_y: wp.array(dtype=wp.int32),
    goal_x: int,
    goal_y: int,
    reward: wp.array(dtype=wp.float32),
    done: wp.array(dtype=wp.int32),
):
    """Compute reward and done based on position."""
    i = wp.tid()
    on_goal = (pos_x[i] == goal_x) and (pos_y[i] == goal_y)
    reward[i] = wp.where(on_goal, 1.0, 0.0)
    done[i] = wp.where(on_goal, 1, 0)


@wp.kernel
def reset_kernel(
    done: wp.array(dtype=wp.int32),
    pos_x: wp.array(dtype=wp.int32),
    pos_y: wp.array(dtype=wp.int32),
    spawn_x: int,
    spawn_y: int,
):
    """Reset position if done."""
    i = wp.tid()
    if done[i] != 0:
        pos_x[i] = spawn_x
        pos_y[i] = spawn_y


@wp.kernel
def compute_obs_kernel(
    pos_x: wp.array(dtype=wp.int32),
    pos_y: wp.array(dtype=wp.int32),
    grid_size: int,
    obs_x: wp.array(dtype=wp.float32),
    obs_y: wp.array(dtype=wp.float32),
):
    """Compute normalized observations."""
    i = wp.tid()
    obs_x[i] = wp.float32(pos_x[i]) / wp.float32(grid_size - 1)
    obs_y[i] = wp.float32(pos_y[i]) / wp.float32(grid_size - 1)


# =============================================================================
# MDP step function with Warp annotations (for jax_callable)
# =============================================================================

def mdp_step_func(
    # Inputs
    action: wp.array(dtype=wp.int32),
    pos_x_in: wp.array(dtype=wp.int32),
    pos_y_in: wp.array(dtype=wp.int32),
    # Outputs
    pos_x_out: wp.array(dtype=wp.int32),
    pos_y_out: wp.array(dtype=wp.int32),
    obs_x: wp.array(dtype=wp.float32),
    obs_y: wp.array(dtype=wp.float32),
    reward: wp.array(dtype=wp.float32),
    done: wp.array(dtype=wp.int32),
):
    """MDP step: move, compute reward/done, reset, compute obs.

    Launches multiple Warp kernels internally.
    """
    n = action.shape[0]

    # Copy input state to output (we'll modify output in place)
    wp.copy(pos_x_out, pos_x_in)
    wp.copy(pos_y_out, pos_y_in)

    # Move
    wp.launch(move_kernel, dim=n, inputs=[action, pos_x_out, pos_y_out, GRID_SIZE])

    # Reward & done
    wp.launch(compute_reward_done_kernel, dim=n,
              inputs=[pos_x_out, pos_y_out, GOAL_X, GOAL_Y, reward, done])

    # Reset if done
    wp.launch(reset_kernel, dim=n, inputs=[done, pos_x_out, pos_y_out, SPAWN_X, SPAWN_Y])

    # Compute obs
    wp.launch(compute_obs_kernel, dim=n, inputs=[pos_x_out, pos_y_out, GRID_SIZE, obs_x, obs_y])


# Wrap with jax_callable
jax_mdp_step = jax_callable(mdp_step_func, num_outputs=6)


# =============================================================================
# Test
# =============================================================================

print("Testing jax_callable MDP step...")

# Initial state
pos_x = jnp.full(NUM_ENVS, SPAWN_X, dtype=jnp.int32)
pos_y = jnp.full(NUM_ENVS, SPAWN_Y, dtype=jnp.int32)

print(f"Initial pos: x={pos_x[0]}, y={pos_y[0]}")

# Define output shapes
output_dims = {
    "pos_x_out": (NUM_ENVS,),
    "pos_y_out": (NUM_ENVS,),
    "obs_x": (NUM_ENVS,),
    "obs_y": (NUM_ENVS,),
    "reward": (NUM_ENVS,),
    "done": (NUM_ENVS,),
}

# Step 1: move right
action = jnp.full(NUM_ENVS, 3, dtype=jnp.int32)  # right
pos_x, pos_y, obs_x, obs_y, reward, done = jax_mdp_step(action, pos_x, pos_y, output_dims=output_dims)

print(f"After step 1 (right): pos=({pos_x[0]}, {pos_y[0]}), obs=({obs_x[0]:.2f}, {obs_y[0]:.2f}), r={reward[0]}, d={done[0]}")

# Step 2-5: keep moving right
for i in range(4):
    pos_x, pos_y, obs_x, obs_y, reward, done = jax_mdp_step(action, pos_x, pos_y, output_dims=output_dims)
    print(f"After step {i+2}: pos=({pos_x[0]}, {pos_y[0]}), r={reward[0]}, d={done[0]}")

# =============================================================================
# Test with jax.lax.scan
# =============================================================================

print("\n" + "=" * 60)
print("Testing with jax.lax.scan...")

# Reset state
pos_x = jnp.full(NUM_ENVS, SPAWN_X, dtype=jnp.int32)
pos_y = jnp.full(NUM_ENVS, SPAWN_Y, dtype=jnp.int32)

def scan_step(carry, action):
    pos_x, pos_y = carry
    pos_x, pos_y, obs_x, obs_y, reward, done = jax_mdp_step(
        action, pos_x, pos_y, output_dims=output_dims
    )
    return (pos_x, pos_y), {"obs_x": obs_x, "reward": reward, "done": done}

# Run 10 steps, all moving right
actions = jnp.full((10, NUM_ENVS), 3, dtype=jnp.int32)

(final_pos_x, final_pos_y), trajectory = jax.lax.scan(scan_step, (pos_x, pos_y), actions)

print(f"Trajectory shape: {trajectory['obs_x'].shape}")
print(f"Trajectory obs_x:\n{trajectory['obs_x'][:, 0]}")  # First env
print(f"Trajectory reward:\n{trajectory['reward'][:, 0]}")
print(f"Trajectory done:\n{trajectory['done'][:, 0]}")

# =============================================================================
# Benchmark
# =============================================================================

print("\n" + "=" * 60)
print("Benchmarking jax_callable vs io_callback...")

import time
from jax.experimental import io_callback
import numpy as np

NUM_STEPS = 500
NUM_WARMUP = 10

# jax_callable version
def benchmark_jax_callable():
    pos_x = jnp.full(NUM_ENVS, SPAWN_X, dtype=jnp.int32)
    pos_y = jnp.full(NUM_ENVS, SPAWN_Y, dtype=jnp.int32)

    def scan_step(carry, action):
        pos_x, pos_y = carry
        pos_x, pos_y, obs_x, obs_y, reward, done = jax_mdp_step(
            action, pos_x, pos_y, output_dims=output_dims
        )
        return (pos_x, pos_y), {"reward": reward}

    actions = jnp.full((NUM_STEPS, NUM_ENVS), 3, dtype=jnp.int32)

    # Warmup
    for _ in range(NUM_WARMUP):
        _, traj = jax.lax.scan(scan_step, (pos_x, pos_y), actions[:10])
        _ = traj["reward"].block_until_ready()

    # Benchmark
    t0 = time.perf_counter()
    _, trajectory = jax.lax.scan(scan_step, (pos_x, pos_y), actions)
    _ = trajectory["reward"].block_until_ready()
    elapsed = time.perf_counter() - t0

    return elapsed

# io_callback version for comparison
warp_pos_x = wp.zeros(NUM_ENVS, dtype=wp.int32)
warp_pos_y = wp.zeros(NUM_ENVS, dtype=wp.int32)
warp_obs_x = wp.zeros(NUM_ENVS, dtype=wp.float32)
warp_obs_y = wp.zeros(NUM_ENVS, dtype=wp.float32)
warp_reward = wp.zeros(NUM_ENVS, dtype=wp.float32)
warp_done = wp.zeros(NUM_ENVS, dtype=wp.int32)

def io_callback_step_impl(action_np, pos_x_np, pos_y_np):
    wp.copy(warp_pos_x, wp.array(pos_x_np, dtype=wp.int32))
    wp.copy(warp_pos_y, wp.array(pos_y_np, dtype=wp.int32))
    action_wp = wp.array(action_np, dtype=wp.int32)

    wp.launch(move_kernel, dim=NUM_ENVS, inputs=[action_wp, warp_pos_x, warp_pos_y, GRID_SIZE])
    wp.launch(compute_reward_done_kernel, dim=NUM_ENVS,
              inputs=[warp_pos_x, warp_pos_y, GOAL_X, GOAL_Y, warp_reward, warp_done])
    wp.launch(reset_kernel, dim=NUM_ENVS, inputs=[warp_done, warp_pos_x, warp_pos_y, SPAWN_X, SPAWN_Y])
    wp.launch(compute_obs_kernel, dim=NUM_ENVS, inputs=[warp_pos_x, warp_pos_y, GRID_SIZE, warp_obs_x, warp_obs_y])
    wp.synchronize()

    return (
        warp_pos_x.numpy().astype(np.int32),
        warp_pos_y.numpy().astype(np.int32),
        warp_reward.numpy().astype(np.float32),
    )

def io_callback_step(action, pos_x, pos_y):
    result_shape = (
        jax.ShapeDtypeStruct((NUM_ENVS,), jnp.int32),
        jax.ShapeDtypeStruct((NUM_ENVS,), jnp.int32),
        jax.ShapeDtypeStruct((NUM_ENVS,), jnp.float32),
    )
    return io_callback(io_callback_step_impl, result_shape, action, pos_x, pos_y, ordered=True)

def benchmark_io_callback():
    pos_x = jnp.full(NUM_ENVS, SPAWN_X, dtype=jnp.int32)
    pos_y = jnp.full(NUM_ENVS, SPAWN_Y, dtype=jnp.int32)

    def scan_step(carry, action):
        pos_x, pos_y = carry
        pos_x, pos_y, reward = io_callback_step(action, pos_x, pos_y)
        return (pos_x, pos_y), {"reward": reward}

    actions = jnp.full((NUM_STEPS, NUM_ENVS), 3, dtype=jnp.int32)

    # Warmup
    for _ in range(NUM_WARMUP):
        _, traj = jax.lax.scan(scan_step, (pos_x, pos_y), actions[:10])
        _ = traj["reward"].block_until_ready()

    # Benchmark
    t0 = time.perf_counter()
    _, trajectory = jax.lax.scan(scan_step, (pos_x, pos_y), actions)
    _ = trajectory["reward"].block_until_ready()
    elapsed = time.perf_counter() - t0

    return elapsed

elapsed_callable = benchmark_jax_callable()
elapsed_io = benchmark_io_callback()

sps_callable = (NUM_STEPS * NUM_ENVS) / elapsed_callable
sps_io = (NUM_STEPS * NUM_ENVS) / elapsed_io

print(f"  jax_callable:  {elapsed_callable:.3f}s ({sps_callable:,.0f} steps/sec)")
print(f"  io_callback:   {elapsed_io:.3f}s ({sps_io:,.0f} steps/sec)")
print(f"  Speedup:       {sps_callable/sps_io:.2f}x")

print("\nDone!")
