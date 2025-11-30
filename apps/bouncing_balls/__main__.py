#!/usr/bin/env python
"""
ECS Bouncing Balls Demo

Demonstrates the ECS framework with a physics simulation.
Run with: python -m apps.bouncing_balls
         python -m apps.bouncing_balls --headless
"""

import argparse
import time
import warp as wp

from .simulation import BouncingBallsSimulation, SimulationConfig

# Initialize Warp
wp.init()


def main():
    parser = argparse.ArgumentParser(description="ECS Bouncing Balls Demo")
    parser.add_argument("--headless", action="store_true", help="Run without rendering")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames (0=unlimited)")
    parser.add_argument("--worlds", type=int, default=64, help="Number of worlds (default: 64)")
    parser.add_argument("--balls", type=int, default=32, help="Balls per world (default: 32)")
    args = parser.parse_args()

    # Compute grid dimensions (as square as possible)
    import math
    grid_cols = int(math.ceil(math.sqrt(args.worlds)))
    grid_rows = int(math.ceil(args.worlds / grid_cols))

    # Configure simulation
    config = SimulationConfig(
        num_worlds=args.worlds,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        screen_width=1920,
        screen_height=1080,
        balls_per_world=args.balls,
        headless=args.headless,
    )

    # Create and initialize simulation
    sim = BouncingBallsSimulation(config)
    sim.initialize()

    print(f"ECS Bouncing Balls:")
    print(f"  Worlds: {config.num_worlds} ({config.grid_cols}x{config.grid_rows} grid)")
    print(f"  Balls: {sim.total_balls} ({config.balls_per_world} per world)")
    print(f"  Walls: {sim.total_walls} (4 per world)")
    print(f"  Total entities: {sim.total_balls + sim.total_walls}")

    # Main loop
    start_time = time.perf_counter()
    last_time = start_time
    frame_count = 0
    fps_timer = start_time

    total_frames = 0
    max_frames = args.frames

    while sim.is_running():
        now = time.perf_counter()
        dt = now - last_time
        last_time = now

        sim.update(dt, now - start_time)  # Physics + render timed together

        frame_count += 1
        total_frames += 1
        if now - fps_timer >= 1.0:
            throughput = frame_count * config.num_worlds
            print(f"FPS: {frame_count} | Throughput: {throughput:,} env steps/sec")
            frame_count = 0
            fps_timer = now

        if max_frames > 0 and total_frames >= max_frames:
            break

    sim.cleanup()


if __name__ == "__main__":
    main()
