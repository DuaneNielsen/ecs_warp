"""Benchmark gridworld environment with JAX wrapper using jax.lax.scan."""

import argparse
import os
import time

# Disable CUDA graphs before importing JAX (don't work with Warp FFI)
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer="
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import jax
import jax.numpy as jnp
import warp as wp

from registry import make
from core.jax_wrapper import create_jax_step


# Grid configurations: (width, height, max_goals, env_name)
CONFIGS = {
    "8x8": (8, 8, 4, "gridworld-empty-v0"),
    "32x32": (32, 32, 16, "gridworld-32x32-v0"),
    "64x64": (64, 64, 32, "gridworld-64x64-v0"),
    "128x128": (128, 128, 32, "gridworld-128x128-v0"),
    "256x256": (256, 256, 32, "gridworld-256x256-v0"),
    "512x512": (512, 512, 32, "gridworld-512x512-v0"),
}

DEFAULT_CONFIGS = ["8x8", "32x32", "64x64", "128x128", "256x256", "512x512"]


def benchmark_config(name, grid_width, grid_height, max_goals, env_name, num_worlds, num_steps, warmup_steps):
    """Benchmark a single grid configuration using JAX wrapper with scan."""
    grid_size = grid_width * grid_height

    # Create MDP via registry
    try:
        mdp = make(env_name, num_envs=num_worlds)
    except KeyError:
        # Env not registered, skip
        print(f"  Environment {env_name} not registered, skipping")
        return None
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "Failed to allocate" in str(e):
            print(f"  Out of memory, skipping")
            return None
        raise

    try:
        # Create JAX step function
        initial_state, initial_obs, initial_action_mask, env_step = create_jax_step(mdp)

        # Fixed actions (cycle through 0-3)
        actions = jnp.array([i % 4 for i in range(num_worlds)], dtype=jnp.int32)

        # Define scan step function
        def scan_step(carry, _):
            state = carry
            new_state, obs, reward, done, returned_returns, action_mask = env_step(state, actions)
            return new_state, None

        # Create JIT-compiled step functions with fixed lengths
        @jax.jit
        def run_warmup(state):
            final_state, _ = jax.lax.scan(scan_step, state, None, length=warmup_steps)
            return final_state

        @jax.jit
        def run_benchmark(state):
            final_state, _ = jax.lax.scan(scan_step, state, None, length=num_steps)
            return final_state

        # Warmup (compile + warm caches)
        state = initial_state
        state = run_warmup(state)
        jax.block_until_ready(state)

        # Benchmark
        state = initial_state
        start = time.perf_counter()
        state = run_benchmark(state)
        jax.block_until_ready(state)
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
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "Failed to allocate" in str(e):
            print(f"  Out of memory, skipping")
            return None
        raise


def main():
    parser = argparse.ArgumentParser(description="Benchmark gridworld with JAX wrapper")
    parser.add_argument("configs", nargs="*", default=None,
                        choices=list(CONFIGS.keys()), metavar="CONFIG",
                        help=f"Grid configs to run: {', '.join(CONFIGS.keys())}")
    parser.add_argument("-n", "--num-steps", type=int, default=1000,
                        help="Number of steps per benchmark (default: 1000)")
    parser.add_argument("-w", "--num-worlds", type=int, default=2048,
                        help="Number of parallel worlds (default: 2048)")
    parser.add_argument("--warmup", type=int, default=100,
                        help="Warmup steps (default: 100)")
    args = parser.parse_args()

    # Use defaults if no configs specified
    configs_to_run = args.configs if args.configs else DEFAULT_CONFIGS

    wp.init()

    # Set JAX cache
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
    jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")

    print(f"Gridworld JAX Benchmark (using jax.lax.scan)")
    print(f"  Worlds: {args.num_worlds}")
    print(f"  Steps: {args.num_steps}")
    print(f"  Warmup: {args.warmup}")
    print("=" * 60)

    results = []
    for name in configs_to_run:
        grid_width, grid_height, max_goals, env_name = CONFIGS[name]
        print(f"\n{name} ({max_goals} goals):")
        result = benchmark_config(name, grid_width, grid_height, max_goals, env_name,
                                   args.num_worlds, args.num_steps, args.warmup)
        if result:
            results.append(result)
            print(f"  Grid cells: {result['grid_size']:,}")
            print(f"  Time: {result['elapsed']:.3f}s")
            print(f"  Steps/sec: {result['steps_per_sec']:,.0f}")
            print(f"  World-steps/sec: {result['world_steps_per_sec']:,.0f}")

        # Clear caches between benchmarks to free memory
        jax.clear_caches()
        wp.synchronize()

    if results:
        print("\n" + "=" * 60)
        print("Summary:")
        print(f"{'Config':<10} {'Grid':>10} {'Steps/s':>10} {'World-steps/s':>15}")
        print("-" * 50)
        for r in results:
            print(f"{r['name']:<10} {r['grid_size']:>10,} {r['steps_per_sec']:>10,.0f} {r['world_steps_per_sec']:>15,.0f}")


if __name__ == "__main__":
    main()
