"""
Pong - ECS Systems

Systems orchestrate kernel launches for game logic.
"""

import warp as wp

from core import System, World

from . import kernels


class BallPhysicsSystem(System):
    """Move balls and bounce off top/bottom walls."""

    name = "ball_physics"
    components = {"ball_x", "ball_y", "ball_vel_x", "ball_vel_y", "ball_radius", "ball_active", "world_id", "instance_id"}

    def __init__(self, transforms: wp.array):
        super().__init__()
        self.transforms = transforms

    def run(self, world: World, dt: float) -> None:
        balls = world.get_archetype("ball")
        world_data = world.get_resource_storage("world_data")

        wp.launch(
            kernels.ball_physics,
            dim=balls.count,
            inputs=[
                balls["ball_x"],
                balls["ball_y"],
                balls["ball_vel_x"],
                balls["ball_vel_y"],
                balls["ball_radius"],
                balls["ball_active"],
                balls["world_id"],
                balls["instance_id"],
                world_data["arena_half_h"],
                self.transforms,
                dt,
            ],
            device=world.device,
        )


class PaddlePhysicsSystem(System):
    """Move paddles based on velocity, clamp to bounds."""

    name = "paddle_physics"
    components = {"paddle_y", "paddle_vel", "paddle_half_height", "paddle_side"}

    def __init__(self, transforms: wp.array):
        super().__init__()
        self.transforms = transforms

    def run(self, world: World, dt: float) -> None:
        paddles = world.get_archetype("paddle")
        world_data = world.get_resource_storage("world_data")

        wp.launch(
            kernels.paddle_physics,
            dim=paddles.count,
            inputs=[
                paddles["paddle_y"],
                paddles["paddle_vel"],
                paddles["paddle_half_height"],
                paddles["paddle_side"],
                paddles["world_id"],
                paddles["instance_id"],
                world_data["arena_half_h"],
                world_data["paddle_x"],
                self.transforms,
                dt,
            ],
            device=world.device,
        )


class BallPaddleCollisionSystem(System):
    """Handle ball-paddle collisions."""

    name = "ball_paddle_collision"
    components = {"ball_x", "ball_y", "ball_vel_x", "ball_vel_y", "ball_radius", "ball_active"}

    def __init__(self, transforms: wp.array, paddles_per_world: int = 2):
        super().__init__()
        self.transforms = transforms
        self.paddles_per_world = paddles_per_world

    def run(self, world: World, dt: float) -> None:
        balls = world.get_archetype("ball")
        paddles = world.get_archetype("paddle")
        world_data = world.get_resource_storage("world_data")

        wp.launch(
            kernels.ball_paddle_collision,
            dim=balls.count,
            inputs=[
                balls["ball_x"],
                balls["ball_y"],
                balls["ball_vel_x"],
                balls["ball_vel_y"],
                balls["ball_radius"],
                balls["ball_active"],
                balls["world_id"],
                balls["instance_id"],
                paddles["paddle_y"],
                paddles["paddle_half_height"],
                world_data["paddle_x"],
                world_data["paddle_width"],
                self.transforms,
                self.paddles_per_world,
            ],
            device=world.device,
        )


class GoalSystem(System):
    """Check for goals, deactivate balls, and update flags."""

    name = "goal_check"
    components = {"ball_x", "ball_y", "ball_radius", "ball_active", "world_id", "instance_id"}

    def __init__(self, transforms: wp.array):
        super().__init__()
        self.transforms = transforms

    def run(self, world: World, dt: float) -> None:
        balls = world.get_archetype("ball")
        world_data = world.get_resource_storage("world_data")

        wp.launch(
            kernels.check_goals,
            dim=balls.count,
            inputs=[
                balls["ball_x"],
                balls["ball_y"],
                balls["ball_radius"],
                balls["ball_active"],
                balls["world_id"],
                balls["instance_id"],
                world_data["arena_half_w"],
                world_data["goal_scored_left"],
                world_data["goal_scored_right"],
                world_data["active_balls"],
                self.transforms,
            ],
            device=world.device,
        )


class AIPaddleSystem(System):
    """AI paddle that tracks the nearest ball (for right/player 2 paddles)."""

    name = "ai_paddle"
    components = {"paddle_y", "paddle_vel", "paddle_side", "world_id"}

    def __init__(
        self,
        transforms: wp.array,
        balls_per_world: int,
        paddle_speed: float,
    ):
        super().__init__()
        self.transforms = transforms
        self.balls_per_world = balls_per_world
        self.paddle_speed = paddle_speed

    def run(self, world: World, dt: float) -> None:
        paddles = world.get_archetype("paddle")
        balls = world.get_archetype("ball")
        world_data = world.get_resource_storage("world_data")

        wp.launch(
            kernels.ai_track_nearest_ball,
            dim=paddles.count,
            inputs=[
                paddles["paddle_y"],
                paddles["paddle_vel"],
                paddles["paddle_side"],
                paddles["world_id"],
                balls["ball_active"],
                balls["world_id"],
                balls["instance_id"],
                self.transforms,
                world_data["paddle_x"],
                self.balls_per_world,
                self.paddle_speed,
            ],
            device=world.device,
        )
