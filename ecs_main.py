#!/usr/bin/env python
"""
ECS-based Warp + OpenGL demo.

Refactored from bouncing_ball_opengl.py into an archetype-based ECS system.

Architecture:
- Components: GPU arrays storing entity data (SoA layout)
- Archetypes: Ball (dynamic) and Wall (static) entity types
- Systems: Warp kernels for physics, collision, and rendering
- Worlds: 64 independent simulations rendered as tiles

All worlds share the same systems, which process all entities simultaneously.
"""

import time
import warp as wp

from ecs.world import WorldManager

# Initialize Warp
wp.init()

# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    "num_worlds": 64,
    "grid_cols": 8,
    "grid_rows": 8,
    "screen_width": 1920,
    "screen_height": 1080,
    "scale": 0.01,
    "wall_thickness": 3.0,
    "balls_per_world": 32,
    "ball_radii": [4.0, 6.0, 8.0, 10.0],
    "velocity_range": (-200, 200),
    "world_scale_range": (0.4, 0.9),
    "rotation_speed_range": (0.3, 1.5),
}


def main():
    # Create world manager
    manager = WorldManager(
        num_worlds=CONFIG["num_worlds"],
        grid_cols=CONFIG["grid_cols"],
        grid_rows=CONFIG["grid_rows"],
        screen_width=CONFIG["screen_width"],
        screen_height=CONFIG["screen_height"],
        scale=CONFIG["scale"],
        wall_thickness=CONFIG["wall_thickness"],
    )

    # Configure worlds with random parameters
    manager.configure_worlds(
        balls_per_world=CONFIG["balls_per_world"],
        world_scale_range=CONFIG["world_scale_range"],
        rotation_speed_range=CONFIG["rotation_speed_range"],
    )

    # Initialize components
    manager.initialize_world_components()

    # Initialize entities (balls and walls)
    manager.initialize_entities(
        ball_radii=CONFIG["ball_radii"],
        velocity_range=CONFIG["velocity_range"],
    )

    # Initialize renderer
    manager.initialize_renderer(
        title=f"ECS Demo - {CONFIG['num_worlds']} Worlds, {manager.total_balls} Balls"
    )

    # Initialize systems
    manager.initialize_systems(max_ball_radius=max(CONFIG["ball_radii"]))

    print(f"ECS Initialized:")
    print(f"  Worlds: {CONFIG['num_worlds']} ({CONFIG['grid_cols']}x{CONFIG['grid_rows']} grid)")
    print(f"  Balls: {manager.total_balls} ({CONFIG['balls_per_world']} per world)")
    print(f"  Walls: {manager.total_walls} (4 per world)")
    print(f"  Total entities: {manager.total_balls + manager.total_walls}")

    # =============================================================================
    # Main Loop
    # =============================================================================

    last_time = time.perf_counter()
    sim_time = 0.0
    frame_count = 0
    fps_timer = time.perf_counter()

    while manager.is_running():
        now = time.perf_counter()
        dt = now - last_time
        last_time = now

        # Step simulation (all systems process all worlds)
        manager.step(dt)

        # Render
        manager.render(sim_time)
        sim_time += 1.0 / 60.0

        # FPS counter
        frame_count += 1
        if now - fps_timer >= 1.0:
            print(f"FPS: {frame_count}")
            frame_count = 0
            fps_timer = now


if __name__ == "__main__":
    main()
