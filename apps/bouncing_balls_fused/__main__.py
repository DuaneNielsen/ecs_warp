#!/usr/bin/env python
"""
Fused Bouncing Balls Demo

Megakernel architecture with @wp.func composition.
Run with: python -m apps.bouncing_balls_fused
          python -m apps.bouncing_balls_fused --headless --frames 1000
"""

import argparse
import time
import warp as wp

from .simulation import FusedBouncingBalls, SimConfig

# Initialize Warp
wp.init()


def main():
    parser = argparse.ArgumentParser(description="Fused Bouncing Balls Demo")
    parser.add_argument("--headless", action="store_true", help="Run without rendering")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0=unlimited)")
    parser.add_argument("--worlds", type=int, default=64, help="Number of worlds")
    parser.add_argument("--balls", type=int, default=32, help="Balls per world")
    parser.add_argument("--gravity", type=float, default=0.0, help="Gravity (default: 0 for pure bouncing)")
    args = parser.parse_args()

    config = SimConfig(
        num_worlds=args.worlds,
        balls_per_world=args.balls,
        gravity=args.gravity,
        headless=args.headless,
    )

    sim = FusedBouncingBalls(config)
    sim.initialize()

    print(f"Fused Bouncing Balls:")
    print(f"  Worlds: {config.num_worlds}")
    print(f"  Balls: {sim.total_balls} ({config.balls_per_world} per world)")
    print(f"  Headless: {config.headless}")
    print()
    print("Architecture:")
    print("  - SoA component arrays (coalesced memory access)")
    print("  - Systems as @wp.func (inlined into megakernels)")
    print("  - Pass 1: physics (gravity + integrate + wall collision)")
    print("  - Pass 2: ball-ball collision (requires hash grid)")
    print()

    # Warmup
    for _ in range(10):
        sim.step(1.0 / 60.0)
    wp.synchronize()

    # Main loop
    start_time = time.perf_counter()
    last_time = start_time
    frame_count = 0
    fps_timer = start_time
    total_frames = 0
    max_frames = args.frames

    dt = 1.0 / 60.0

    while sim.is_running():
        now = time.perf_counter()

        sim.update(dt, now - start_time)

        frame_count += 1
        total_frames += 1

        if now - fps_timer >= 1.0:
            throughput = frame_count * config.num_worlds
            if config.headless:
                wp.synchronize()
                elapsed = time.perf_counter() - fps_timer
                actual_throughput = int(frame_count * config.num_worlds / elapsed)
                print(f"FPS: {frame_count} | Throughput: {actual_throughput:,} env steps/sec")
            else:
                print(f"FPS: {frame_count} | Throughput: {throughput:,} env steps/sec")
            frame_count = 0
            fps_timer = now

        if max_frames > 0 and total_frames >= max_frames:
            break

    # Final stats
    wp.synchronize()
    elapsed = time.perf_counter() - start_time
    print()
    print(f"Total frames: {total_frames}")
    print(f"Total time: {elapsed:.2f}s")
    print(f"Average FPS: {total_frames / elapsed:.1f}")
    print(f"Average throughput: {int(total_frames * config.num_worlds / elapsed):,} env steps/sec")

    sim.cleanup()


if __name__ == "__main__":
    main()
