"""Benchmark gridworld environment at different scales."""

import argparse
import warp as wp
import time
from envs import gridworld
from core.mdp_core import create_mdp_from_module

# Grid configurations: (width, height, max_goals, name)
CONFIGS = {
    "8x8": (8, 8, 4),
    "32x32": (32, 32, 16),
    "64x64": (64, 64, 32),
    "128x128": (128, 128, 32),
    "256x256": (256, 256, 32),
    "512x512": (512, 512, 32),
}

DEFAULT_CONFIGS = ["8x8", "32x32", "64x64", "128x128", "256x256", "512x512"]


def benchmark_config(name, grid_width, grid_height, max_goals, num_worlds, num_steps, warmup_steps):
    """Benchmark a single grid configuration."""
    grid_size = grid_width * grid_height

    # Create MDP
    init, step = create_mdp_from_module(gridworld)

    # Create config
    config = gridworld.Config.allocate(
        num_worlds=num_worlds,
        grid_width=grid_width,
        grid_height=grid_height,
        max_goals=max_goals,
    )

    # Setup simple level for all worlds: spawn at (1,1), goal at (width-2, height-2)
    for w in range(num_worlds):
        gridworld.set_spawn(config, w, 1, 1)
        gridworld.add_goal(config, w, grid_width - 2, grid_height - 2)

    # Initialize state
    state = init(config)

    # Allocate buffers
    obs_buf = gridworld.Obs.allocate(config)
    reward_buf = wp.zeros(num_worlds, dtype=wp.float32)
    done_buf = wp.zeros(num_worlds, dtype=wp.int32)

    # Random actions
    actions = wp.array([i % 4 for i in range(num_worlds)], dtype=wp.int32)

    wp.synchronize()

    # Warmup
    for _ in range(warmup_steps):
        step(state, actions, config, obs_buf, reward_buf, done_buf)
    wp.synchronize()

    # Benchmark
    start = time.perf_counter()
    for _ in range(num_steps):
        step(state, actions, config, obs_buf, reward_buf, done_buf)
    wp.synchronize()
    elapsed = time.perf_counter() - start

    steps_per_sec = num_steps / elapsed
    world_steps_per_sec = num_worlds * num_steps / elapsed

    return {
        "name": name,
        "grid_size": grid_size,
        "steps_per_sec": steps_per_sec,
        "world_steps_per_sec": world_steps_per_sec,
        "elapsed": elapsed,
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark gridworld environment")
    parser.add_argument("configs", nargs="*", default=DEFAULT_CONFIGS,
                        choices=list(CONFIGS.keys()), metavar="CONFIG",
                        help=f"Grid configs to run: {', '.join(CONFIGS.keys())}")
    parser.add_argument("-n", "--num-steps", type=int, default=1000,
                        help="Number of steps per benchmark (default: 1000)")
    parser.add_argument("-w", "--num-worlds", type=int, default=2048,
                        help="Number of parallel worlds (default: 2048)")
    parser.add_argument("--warmup", type=int, default=100,
                        help="Warmup steps (default: 100)")
    args = parser.parse_args()

    # Handle empty configs (argparse quirk with nargs="*")
    configs_to_run = args.configs if args.configs else DEFAULT_CONFIGS

    wp.init()

    print(f"Gridworld Benchmark")
    print(f"  Worlds: {args.num_worlds}")
    print(f"  Steps: {args.num_steps}")
    print(f"  Warmup: {args.warmup}")
    print("=" * 60)

    results = []
    for name in configs_to_run:
        grid_width, grid_height, max_goals = CONFIGS[name]
        print(f"\n{name} ({max_goals} goals):")
        result = benchmark_config(name, grid_width, grid_height, max_goals,
                                   args.num_worlds, args.num_steps, args.warmup)
        if result:
            results.append(result)
            print(f"  Grid cells: {result['grid_size']:,}")
            print(f"  Time: {result['elapsed']:.3f}s")
            print(f"  Steps/sec: {result['steps_per_sec']:,.0f}")
            print(f"  World-steps/sec: {result['world_steps_per_sec']:,.0f}")

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"{'Config':<10} {'Grid':>10} {'Steps/s':>10} {'World-steps/s':>15}")
    print("-" * 50)
    for r in results:
        print(f"{r['name']:<10} {r['grid_size']:>10,} {r['steps_per_sec']:>10,.0f} {r['world_steps_per_sec']:>15,.0f}")


if __name__ == "__main__":
    main()
