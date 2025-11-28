#!/usr/bin/env python
"""
Physics Step 1: Simple Bouncing Ball

Balls that bounce off the walls of the screen.
No gravity yet - just constant velocity with wall collisions.

Key concepts:
- Position: where the ball is
- Velocity: how fast it's moving (pixels/second)
- Collision: reverse velocity when hitting walls
"""

import sys
import time
import random

from config import WIDTH, HEIGHT, NUM_WORLDS
from timer import timer
from ecs import World, System
from components import Position, Velocity, Scale, Color, Renderable, WorldId, Ball, Wall, Shape, ShapeType
from systems import RenderSystem
from renderer import VulkanRenderer


# Ball radius range in pixels (for collision detection)
BALL_RADIUS_MIN = 10.0
BALL_RADIUS_MAX = 40.0

# Number of balls per world
BALLS_PER_WORLD = 32

# Wall thickness in pixels
WALL_THICKNESS = 10.0


class BallPhysicsSystem(System):
    """
    Physics system for bouncing balls off wall entities.

    Collides Ball entities with Wall entities using AABB collision
    for axis-aligned walls (rotation=0).
    """

    def update(self, delta_time: float) -> None:
        # Cache all walls for collision checks
        walls = [(pos, wall) for _, pos, wall in self.world.query(Position, Wall)]

        # Update each ball
        for entity, pos, vel, ball in self.world.query(Position, Velocity, Ball):
            # Update position based on velocity
            pos.x += vel.dx * delta_time
            pos.y += vel.dy * delta_time

            # Check collision with each wall
            for wall_pos, wall in walls:
                self._collide_ball_wall(pos, vel, ball, wall_pos, wall)

    def _collide_ball_wall(self, ball_pos, ball_vel, ball, wall_pos, wall):
        """Handle collision between a ball and an axis-aligned wall."""
        # For now, only handle axis-aligned walls (rotation=0)
        # Wall bounds
        half_w = wall.width / 2
        half_h = wall.height / 2
        wall_left = wall_pos.x - half_w
        wall_right = wall_pos.x + half_w
        wall_bottom = wall_pos.y - half_h
        wall_top = wall_pos.y + half_h

        # Find closest point on wall to ball center
        closest_x = max(wall_left, min(ball_pos.x, wall_right))
        closest_y = max(wall_bottom, min(ball_pos.y, wall_top))

        # Distance from ball center to closest point
        dx = ball_pos.x - closest_x
        dy = ball_pos.y - closest_y
        dist_sq = dx * dx + dy * dy

        # Check if collision
        if dist_sq < ball.radius * ball.radius:
            # Collision! Determine which side and push out
            if dist_sq > 0:
                dist = dist_sq ** 0.5
                # Normal from wall to ball
                nx = dx / dist
                ny = dy / dist
                # Push ball out of wall
                overlap = ball.radius - dist
                ball_pos.x += nx * overlap
                ball_pos.y += ny * overlap
                # Reflect velocity
                dot = ball_vel.dx * nx + ball_vel.dy * ny
                if dot < 0:  # Only reflect if moving towards wall
                    ball_vel.dx -= 2 * dot * nx
                    ball_vel.dy -= 2 * dot * ny
            else:
                # Ball center is inside wall - push out based on minimum penetration
                pen_left = ball_pos.x - wall_left + ball.radius
                pen_right = wall_right - ball_pos.x + ball.radius
                pen_bottom = ball_pos.y - wall_bottom + ball.radius
                pen_top = wall_top - ball_pos.y + ball.radius

                min_pen = min(pen_left, pen_right, pen_bottom, pen_top)
                if min_pen == pen_left:
                    ball_pos.x = wall_left - ball.radius
                    if ball_vel.dx > 0:
                        ball_vel.dx = -ball_vel.dx
                elif min_pen == pen_right:
                    ball_pos.x = wall_right + ball.radius
                    if ball_vel.dx < 0:
                        ball_vel.dx = -ball_vel.dx
                elif min_pen == pen_bottom:
                    ball_pos.y = wall_bottom - ball.radius
                    if ball_vel.dy > 0:
                        ball_vel.dy = -ball_vel.dy
                else:
                    ball_pos.y = wall_top + ball.radius
                    if ball_vel.dy < 0:
                        ball_vel.dy = -ball_vel.dy


def create_boundary_walls(world, world_id):
    """Create 4 boundary walls around the screen for a given world."""
    # Scale factors for wall rendering
    # Quad base is 0.2 NDC, grid scales by 0.25, so effective = 0.05 * scale
    # Cell size is 0.5 NDC, so to span full cell: scale = 0.5 / 0.05 = 10
    h_scale_x = 10.0  # Horizontal walls: span full cell width
    h_scale_y = 0.15  # Horizontal walls: thin
    v_scale_x = 0.15  # Vertical walls: thin
    v_scale_y = 10.0  # Vertical walls: span full cell height

    # Bottom wall
    bottom = world.create_entity()
    world.add_component(bottom, WorldId(world_id))
    world.add_component(bottom, Position(WIDTH / 2, WALL_THICKNESS / 2))
    world.add_component(bottom, Wall(WIDTH, WALL_THICKNESS, 0.0))
    world.add_component(bottom, Scale(h_scale_x, h_scale_y))
    world.add_component(bottom, Color(0.4, 0.4, 0.5, 1.0))
    world.add_component(bottom, Shape(ShapeType.QUAD))
    world.add_component(bottom, Renderable())

    # Top wall
    top = world.create_entity()
    world.add_component(top, WorldId(world_id))
    world.add_component(top, Position(WIDTH / 2, HEIGHT - WALL_THICKNESS / 2))
    world.add_component(top, Wall(WIDTH, WALL_THICKNESS, 0.0))
    world.add_component(top, Scale(h_scale_x, h_scale_y))
    world.add_component(top, Color(0.4, 0.4, 0.5, 1.0))
    world.add_component(top, Shape(ShapeType.QUAD))
    world.add_component(top, Renderable())

    # Left wall
    left = world.create_entity()
    world.add_component(left, WorldId(world_id))
    world.add_component(left, Position(WALL_THICKNESS / 2, HEIGHT / 2))
    world.add_component(left, Wall(WALL_THICKNESS, HEIGHT, 0.0))
    world.add_component(left, Scale(v_scale_x, v_scale_y))
    world.add_component(left, Color(0.4, 0.4, 0.5, 1.0))
    world.add_component(left, Shape(ShapeType.QUAD))
    world.add_component(left, Renderable())

    # Right wall
    right = world.create_entity()
    world.add_component(right, WorldId(world_id))
    world.add_component(right, Position(WIDTH - WALL_THICKNESS / 2, HEIGHT / 2))
    world.add_component(right, Wall(WALL_THICKNESS, HEIGHT, 0.0))
    world.add_component(right, Scale(v_scale_x, v_scale_y))
    world.add_component(right, Color(0.4, 0.4, 0.5, 1.0))
    world.add_component(right, Shape(ShapeType.QUAD))
    world.add_component(right, Renderable())

    return 4  # Number of walls created


def main():
    total_balls = NUM_WORLDS * BALLS_PER_WORLD
    print("=== Physics Step 2: Bouncing Balls with Wall Entities ===\n")
    print(f"Window: {WIDTH}x{HEIGHT}")
    print(f"{NUM_WORLDS} worlds, {BALLS_PER_WORLD} balls each = {total_balls} total balls")
    print("Press ESC or close window to exit.\n")

    # Initialize renderer
    renderer = VulkanRenderer()
    if not renderer.initialize("Physics Step 2: Wall Collisions"):
        print("Failed to initialize renderer!")
        sys.exit(1)

    # Create ECS world
    world = World()

    # Create boundary walls and balls in each of the 16 worlds
    total_walls = 0
    for world_id in range(NUM_WORLDS):
        # Create boundary walls
        total_walls += create_boundary_walls(world, world_id)

        # Create balls with varying sizes
        for _ in range(BALLS_PER_WORLD):
            # Random radius for this ball
            radius = random.uniform(BALL_RADIUS_MIN, BALL_RADIUS_MAX)
            # Scale proportional to radius (0.08 scale = 20px radius)
            scale = radius * 0.004

            ball_entity = world.create_entity()
            world.add_component(ball_entity, WorldId(world_id))
            world.add_component(ball_entity, Position(
                random.uniform(radius + WALL_THICKNESS, WIDTH - radius - WALL_THICKNESS),
                random.uniform(radius + WALL_THICKNESS, HEIGHT - radius - WALL_THICKNESS)
            ))
            world.add_component(ball_entity, Velocity(
                random.uniform(-300, 300),
                random.uniform(-300, 300)
            ))
            world.add_component(ball_entity, Ball(radius))
            world.add_component(ball_entity, Scale(scale, scale))
            world.add_component(ball_entity, Color(
                random.uniform(0.3, 1.0),
                random.uniform(0.3, 1.0),
                random.uniform(0.3, 1.0),
                1.0
            ))
            world.add_component(ball_entity, Shape(ShapeType.CIRCLE))
            world.add_component(ball_entity, Renderable())

    print(f"Created {total_balls} balls and {total_walls} walls across {NUM_WORLDS} worlds")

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
