#!/usr/bin/env python
"""
Physics Step 1: Simple Bouncing Ball

A single ball that bounces off the walls of the screen.
No gravity yet - just constant velocity with wall collisions.

Key concepts:
- Position: where the ball is
- Velocity: how fast it's moving (pixels/second)
- Collision: reverse velocity when hitting walls
"""

import sys
import time

from config import WIDTH, HEIGHT
from timer import timer
from ecs import World, System
from components import Position, Velocity, Scale, Color, Renderable, WorldId
from systems import RenderSystem
from renderer import VulkanRenderer


# Ball radius in NDC space (for collision detection)
BALL_RADIUS_PIXELS = 30


class BallPhysicsSystem(System):
    """
    Simple physics system for bouncing balls.

    Step 1: Just move the ball and bounce off walls.
    - Update position based on velocity
    - Reverse velocity component when hitting a wall
    - Keep ball inside screen bounds
    """

    def __init__(self):
        super().__init__()
        self.ball_radius = BALL_RADIUS_PIXELS

    def update(self, delta_time: float) -> None:
        for entity, pos, vel in self.world.query(Position, Velocity):
            # Update position based on velocity
            pos.x += vel.dx * delta_time
            pos.y += vel.dy * delta_time

            # Bounce off left/right walls
            if pos.x - self.ball_radius < 0:
                pos.x = self.ball_radius  # Keep inside
                vel.dx = -vel.dx          # Reverse horizontal velocity
            elif pos.x + self.ball_radius > WIDTH:
                pos.x = WIDTH - self.ball_radius
                vel.dx = -vel.dx

            # Bounce off top/bottom walls
            if pos.y - self.ball_radius < 0:
                pos.y = self.ball_radius
                vel.dy = -vel.dy
            elif pos.y + self.ball_radius > HEIGHT:
                pos.y = HEIGHT - self.ball_radius
                vel.dy = -vel.dy


def main():
    print("=== Physics Step 1: Bouncing Ball ===\n")
    print(f"Window: {WIDTH}x{HEIGHT}")
    print("A single ball bouncing off the walls.")
    print("Press ESC or close window to exit.\n")

    # Initialize renderer
    renderer = VulkanRenderer()
    if not renderer.initialize("Physics Step 1: Bouncing Ball"):
        print("Failed to initialize renderer!")
        sys.exit(1)

    # Create ECS world
    world = World()

    # Create a single bouncing ball
    ball = world.create_entity()
    world.add_component(ball, WorldId(0))  # World 0 (top-left viewport)
    world.add_component(ball, Position(WIDTH / 2, HEIGHT / 2))  # Center of screen
    world.add_component(ball, Velocity(300, 200))  # Moving diagonally (pixels/sec)
    world.add_component(ball, Scale(0.15, 0.15))  # Size of the triangle
    world.add_component(ball, Color(1.0, 0.5, 0.2, 1.0))  # Orange
    world.add_component(ball, Renderable())

    print(f"Created ball at center with velocity (300, 200) px/sec")

    # Add systems - physics first, then render
    world.add_system(BallPhysicsSystem())
    world.add_system(RenderSystem(renderer, show_boundaries=False))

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

        # Update all systems (physics + render)
        world.update(delta_time)

    renderer.cleanup()
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
