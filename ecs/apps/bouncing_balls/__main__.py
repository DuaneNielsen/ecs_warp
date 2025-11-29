#!/usr/bin/env python
"""
ECS Bouncing Balls Demo

Demonstrates the ECS framework with a physics simulation.
Run with: python -m ecs.apps.bouncing_balls
"""

import time
import warp as wp

from .simulation import BouncingBallsSimulation, SimulationConfig

# Initialize Warp
wp.init()


def main():
    # Configure simulation
    config = SimulationConfig(
        num_worlds=64,
        grid_cols=8,
        grid_rows=8,
        screen_width=1920,
        screen_height=1080,
        balls_per_world=32,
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
    last_time = time.perf_counter()
    sim_time = 0.0
    frame_count = 0
    fps_timer = time.perf_counter()

    while sim.is_running():
        now = time.perf_counter()
        dt = now - last_time
        last_time = now

        sim.step(dt)
        sim.render(sim_time)
        sim_time += 1.0 / 60.0

        frame_count += 1
        if now - fps_timer >= 1.0:
            print(f"FPS: {frame_count}")
            frame_count = 0
            fps_timer = now

    sim.cleanup()


if __name__ == "__main__":
    main()
