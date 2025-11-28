#!/usr/bin/env python
"""
Warp-accelerated Bouncing Ball Demo

GPU-accelerated physics using NVIDIA Warp.
All ball physics (movement + collision) runs on the GPU.
"""

import sys
import time
import random

from config import WIDTH, HEIGHT, NUM_WORLDS
from warp_ecs import WarpWorld
from renderer import VulkanRenderer


# Ball radius range in pixels
BALL_RADIUS_MIN = 10.0
BALL_RADIUS_MAX = 40.0

# Number of balls per world
BALLS_PER_WORLD = 32

# Wall thickness in pixels
WALL_THICKNESS = 10.0


def create_boundary_walls(world: WarpWorld, world_id: int) -> int:
    """Create 4 boundary walls around the screen for a given world."""
    # Scale factors for wall rendering
    h_scale_x = 10.0  # Horizontal walls: span full cell width
    h_scale_y = 0.15  # Horizontal walls: thin
    v_scale_x = 0.15  # Vertical walls: thin
    v_scale_y = 10.0  # Vertical walls: span full cell height

    wall_color = (0.4, 0.4, 0.5, 1.0)

    # Bottom wall
    world.add_wall(
        pos_x=WIDTH / 2, pos_y=WALL_THICKNESS / 2,
        width=WIDTH, height=WALL_THICKNESS, rotation=0.0,
        r=wall_color[0], g=wall_color[1], b=wall_color[2], a=wall_color[3],
        scale_x=h_scale_x, scale_y=h_scale_y, world_id=world_id
    )

    # Top wall
    world.add_wall(
        pos_x=WIDTH / 2, pos_y=HEIGHT - WALL_THICKNESS / 2,
        width=WIDTH, height=WALL_THICKNESS, rotation=0.0,
        r=wall_color[0], g=wall_color[1], b=wall_color[2], a=wall_color[3],
        scale_x=h_scale_x, scale_y=h_scale_y, world_id=world_id
    )

    # Left wall
    world.add_wall(
        pos_x=WALL_THICKNESS / 2, pos_y=HEIGHT / 2,
        width=WALL_THICKNESS, height=HEIGHT, rotation=0.0,
        r=wall_color[0], g=wall_color[1], b=wall_color[2], a=wall_color[3],
        scale_x=v_scale_x, scale_y=v_scale_y, world_id=world_id
    )

    # Right wall
    world.add_wall(
        pos_x=WIDTH - WALL_THICKNESS / 2, pos_y=HEIGHT / 2,
        width=WALL_THICKNESS, height=HEIGHT, rotation=0.0,
        r=wall_color[0], g=wall_color[1], b=wall_color[2], a=wall_color[3],
        scale_x=v_scale_x, scale_y=v_scale_y, world_id=world_id
    )

    return 4


def main():
    total_balls = NUM_WORLDS * BALLS_PER_WORLD
    total_walls = NUM_WORLDS * 4

    print("=== Warp-Accelerated Bouncing Balls ===\n")
    print(f"Window: {WIDTH}x{HEIGHT}")
    print(f"{NUM_WORLDS} worlds, {BALLS_PER_WORLD} balls each = {total_balls} total balls")
    print("Press ESC or close window to exit.\n")

    # Initialize renderer
    renderer = VulkanRenderer()
    if not renderer.initialize("Warp Physics: Bouncing Balls"):
        print("Failed to initialize renderer!")
        sys.exit(1)

    # Create Warp world with fixed-size arrays
    world = WarpWorld(
        max_balls=total_balls,
        max_walls=total_walls,
        device="cuda"
    )

    # Create boundary walls and balls in each world
    for world_id in range(NUM_WORLDS):
        create_boundary_walls(world, world_id)

        for _ in range(BALLS_PER_WORLD):
            radius = random.uniform(BALL_RADIUS_MIN, BALL_RADIUS_MAX)
            scale = radius * 0.004

            world.add_ball(
                pos_x=random.uniform(radius + WALL_THICKNESS, WIDTH - radius - WALL_THICKNESS),
                pos_y=random.uniform(radius + WALL_THICKNESS, HEIGHT - radius - WALL_THICKNESS),
                vel_x=random.uniform(-300, 300),
                vel_y=random.uniform(-300, 300),
                radius=radius,
                r=random.uniform(0.3, 1.0),
                g=random.uniform(0.3, 1.0),
                b=random.uniform(0.3, 1.0),
                a=1.0,
                scale=scale,
                world_id=world_id
            )

    print(f"Created {total_balls} balls and {total_walls} walls on GPU")

    # Main loop
    clock = time.perf_counter
    last_time = clock() * 1000
    last_frame = clock()
    fps = 0

    while renderer.running:
        now = clock()
        delta_time = now - last_frame
        last_frame = now

        # FPS counter
        fps += 1
        if clock() * 1000 - last_time >= 1000:
            last_time = clock() * 1000
            print(f"FPS: {fps}")
            fps = 0

        # Process window events
        if not renderer.process_events():
            break

        # GPU physics update
        world.update(delta_time)

        # Get render data and draw
        instances = world.get_all_render_data()
        renderer.update_instance_data(instances)
        renderer.draw_frame()

    renderer.cleanup()
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
