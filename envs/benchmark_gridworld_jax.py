"""Benchmark gridworld environment with JAX wrapper using jax.lax.scan."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import os
import time
from collections import defaultdict

# Disable CUDA graphs before importing JAX (don't work with Warp FFI)
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer="
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import jax
import jax.numpy as jnp
import warp as wp

from registry import make
from core.jax_wrapper import create_jax_step


def print_kernel_breakdown(timing_results, num_steps):
    """Print per-kernel timing breakdown."""
    # Aggregate by kernel name
    kernel_times = defaultdict(float)
    kernel_counts = defaultdict(int)

    for r in timing_results:
        # Extract short kernel name (remove hash suffix)
        name = r.name
        if "_cuda_kernel_forward" in name:
            name = name.split("_cuda_kernel_forward")[0]
        # Further clean up module prefix
        if "." in name:
            name = name.split(".")[-1]
        kernel_times[name] += r.elapsed
        kernel_counts[name] += 1

    total_time = sum(kernel_times.values())

    print(f"  Kernel breakdown ({len(timing_results)} launches):")
    # Sort by time descending
    for name, elapsed in sorted(kernel_times.items(), key=lambda x: -x[1]):
        pct = 100 * elapsed / total_time if total_time > 0 else 0
        per_step_us = 1e6 * elapsed / num_steps
        count = kernel_counts[name]
        print(f"    {name:<30} {elapsed*1000:>8.2f}ms ({pct:>5.1f}%) {per_step_us:>6.1f}us/step  x{count}")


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


def benchmark_config(name, grid_width, grid_height, max_goals, env_name, num_worlds, num_steps, warmup_steps, profile=False):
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
            state, obs = carry
            new_state, new_obs, reward, done, returned_returns, action_mask = env_step(state, obs, actions)
            return (new_state, new_obs), None

        # Create JIT-compiled step functions with fixed lengths
        @jax.jit
        def run_warmup(carry):
            final_carry, _ = jax.lax.scan(scan_step, carry, None, length=warmup_steps)
            return final_carry

        @jax.jit
        def run_benchmark(carry):
            final_carry, _ = jax.lax.scan(scan_step, carry, None, length=num_steps)
            return final_carry

        # Warmup (compile + warm caches)
        carry = (initial_state, initial_obs)
        carry = run_warmup(carry)
        jax.block_until_ready(carry)

        # Benchmark with optional profiling
        carry = (initial_state, initial_obs)
        if profile:
            with wp.ScopedTimer(name, cuda_filter=wp.TIMING_KERNEL, synchronize=True, print=False) as timer:
                carry = run_benchmark(carry)
                jax.block_until_ready(carry)
            elapsed = timer.elapsed
            timing_results = timer.timing_results
        else:
            start = time.perf_counter()
            carry = run_benchmark(carry)
            jax.block_until_ready(carry)
            elapsed = time.perf_counter() - start
            timing_results = None

        steps_per_sec = num_steps / elapsed
        world_steps_per_sec = num_worlds * num_steps / elapsed

        return {
            "name": name,
            "grid_size": grid_size,
            "steps_per_sec": steps_per_sec,
            "world_steps_per_sec": world_steps_per_sec,
            "elapsed": elapsed,
            "timing_results": timing_results,
            "num_steps": num_steps,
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
    parser.add_argument("--profile", action="store_true",
                        help="Enable per-kernel profiling breakdown")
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
    if args.profile:
        print(f"  Profiling: enabled")
    print("=" * 60)

    results = []
    for name in configs_to_run:
        grid_width, grid_height, max_goals, env_name = CONFIGS[name]
        print(f"\n{name} ({max_goals} goals):")
        result = benchmark_config(name, grid_width, grid_height, max_goals, env_name,
                                   args.num_worlds, args.num_steps, args.warmup,
                                   profile=args.profile)
        if result:
            results.append(result)
            print(f"  Grid cells: {result['grid_size']:,}")
            print(f"  Time: {result['elapsed']:.3f}s")
            print(f"  Steps/sec: {result['steps_per_sec']:,.0f}")
            print(f"  World-steps/sec: {result['world_steps_per_sec']:,.0f}")
            if result.get("timing_results"):
                print_kernel_breakdown(result["timing_results"], result["num_steps"])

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
