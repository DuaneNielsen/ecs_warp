"""Benchmark gridworld environment at different scales."""

import warp as wp
import time
from envs import gridworld
from core.mdp_core import create_mdp_from_module

wp.init()

NUM_WORLDS = 2048
NUM_STEPS = 1000
WARMUP_STEPS = 100

# Grid configurations: (width, height, max_goals, name)
# Grids <= 1024 use tiled ops, larger use 2D kernel
CONFIGS = [
    (8, 8, 4, "8x8"),        # 64 cells (tiled)
    (16, 16, 8, "16x16"),    # 256 cells (tiled)
    (32, 32, 16, "32x32"),   # 1024 cells (tiled, max)
    (64, 64, 32, "64x64"),   # 4096 cells (2D kernel)
    (128, 128, 32, "128x128"),  # 16384 cells (2D kernel)
]


def benchmark_config(grid_width, grid_height, max_goals, name):
    """Benchmark a single grid configuration."""
    grid_size = grid_width * grid_height
    method = "tiled" if grid_size <= gridworld.MAX_GRID_SIZE else "2D"

    # Create MDP
    init, step = create_mdp_from_module(gridworld)

    # Create config
    config = gridworld.Config.allocate(
        num_worlds=NUM_WORLDS,
        grid_width=grid_width,
        grid_height=grid_height,
        max_goals=max_goals,
    )

    # Setup simple level for all worlds: spawn at (1,1), goal at (width-2, height-2)
    for w in range(NUM_WORLDS):
        gridworld.set_spawn(config, w, 1, 1)
        gridworld.add_goal(config, w, grid_width - 2, grid_height - 2)

    # Initialize state
    state = init(config)

    # Allocate buffers
    obs_buf = gridworld.Obs.allocate(config)
    reward_buf = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    done_buf = wp.zeros(NUM_WORLDS, dtype=wp.int32)

    # Random actions
    actions = wp.array([i % 4 for i in range(NUM_WORLDS)], dtype=wp.int32)

    wp.synchronize()

    # Warmup
    for _ in range(WARMUP_STEPS):
        step(state, actions, config, obs_buf, reward_buf, done_buf)
    wp.synchronize()

    # Benchmark
    start = time.perf_counter()
    for _ in range(NUM_STEPS):
        step(state, actions, config, obs_buf, reward_buf, done_buf)
    wp.synchronize()
    elapsed = time.perf_counter() - start

    steps_per_sec = NUM_STEPS / elapsed
    world_steps_per_sec = NUM_WORLDS * NUM_STEPS / elapsed

    return {
        "name": name,
        "grid_size": grid_size,
        "method": method,
        "steps_per_sec": steps_per_sec,
        "world_steps_per_sec": world_steps_per_sec,
        "elapsed": elapsed,
    }


def main():
    print(f"Gridworld Benchmark")
    print(f"  Worlds: {NUM_WORLDS}")
    print(f"  Steps: {NUM_STEPS}")
    print(f"  Warmup: {WARMUP_STEPS}")
    print("=" * 60)

    results = []
    for grid_width, grid_height, max_goals, name in CONFIGS:
        print(f"\n{name} ({max_goals} goals):")
        result = benchmark_config(grid_width, grid_height, max_goals, name)
        if result:
            results.append(result)
            print(f"  Grid cells: {result['grid_size']} ({result['method']})")
            print(f"  Time: {result['elapsed']:.3f}s")
            print(f"  Steps/sec: {result['steps_per_sec']:,.0f}")
            print(f"  World-steps/sec: {result['world_steps_per_sec']:,.0f}")

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"{'Config':<10} {'Grid':>6} {'Method':<6} {'Steps/s':>10} {'World-steps/s':>15}")
    print("-" * 55)
    for r in results:
        print(f"{r['name']:<10} {r['grid_size']:>6} {r['method']:<6} {r['steps_per_sec']:>10,.0f} {r['world_steps_per_sec']:>15,.0f}")


if __name__ == "__main__":
    main()
