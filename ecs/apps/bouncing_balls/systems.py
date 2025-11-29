"""
Bouncing Balls - ECS Systems

Application-specific systems for game logic (physics and collision).
Transform computation is handled by the View layer, not here.
"""

from typing import TYPE_CHECKING
import warp as wp

from ecs.core import System

from . import kernels

if TYPE_CHECKING:
    from ecs.core import World


class RotationSystem(System):
    """Updates world rotation angles."""

    name = "rotation"
    components = set()  # Operates on world resources, not entities

    def run(self, world: "World", dt: float) -> None:
        world_data = world.get_resource_storage("world_data")

        wp.launch(
            kernels.update_rotation,
            dim=world_data.count,
            inputs=[
                world_data["world_angle"],
                world_data["world_rot_speed"],
                world_data["world_cos"],
                world_data["world_sin"],
                dt,
            ],
            device=self.device,
        )


class PhysicsSystem(System):
    """Handles ball-wall collision physics."""

    name = "physics"
    components = {"position_x", "position_y", "velocity_x", "velocity_y", "radius", "world_id"}

    def run(self, world: "World", dt: float) -> None:
        balls = world.get_archetype("ball")
        world_data = world.get_resource_storage("world_data")

        wp.launch(
            kernels.physics_step,
            dim=balls.count,
            inputs=[
                balls["position_x"],
                balls["position_y"],
                balls["velocity_x"],
                balls["velocity_y"],
                balls["radius"],
                balls["world_id"],
                world_data["world_half_w"],
                world_data["world_half_h"],
                world_data["world_cos"],
                world_data["world_sin"],
                dt,
            ],
            device=self.device,
        )


class CollisionSystem(System):
    """Handles ball-ball collisions using spatial hashing."""

    name = "collision"
    components = {"position_x", "position_y", "velocity_x", "velocity_y", "radius", "world_id"}

    def __init__(
        self,
        num_balls: int,
        num_worlds: int,
        spring_k: float = 800.0,
        damping: float = 0.2,
        max_radius: float = 10.0,
        device: str = "cuda",
    ):
        super().__init__(device)
        self.spring_k = spring_k
        self.damping = damping
        self.world_separation = 1000.0
        self.query_radius = max_radius * 2.5

        # Allocate collision detection resources
        self.hash_grid = wp.HashGrid(dim_x=128, dim_y=128, dim_z=num_worlds, device=device)
        self.positions_3d = wp.zeros(num_balls, dtype=wp.vec3, device=device)

    def run(self, world: "World", dt: float) -> None:
        balls = world.get_archetype("ball")

        # Pack 2D positions into 3D (Z separates worlds)
        wp.launch(
            kernels.pack_positions_3d,
            dim=balls.count,
            inputs=[
                balls["position_x"],
                balls["position_y"],
                balls["world_id"],
                self.positions_3d,
                self.world_separation,
            ],
            device=self.device,
        )

        # Build hash grid
        self.hash_grid.build(self.positions_3d, self.query_radius)

        # Apply collision response
        wp.launch(
            kernels.ball_collision,
            dim=balls.count,
            inputs=[
                self.hash_grid.id,
                self.positions_3d,
                balls["velocity_x"],
                balls["velocity_y"],
                balls["radius"],
                balls["world_id"],
                self.spring_k,
                self.damping,
                self.query_radius,
                dt,
            ],
            device=self.device,
        )

    def cleanup(self) -> None:
        pass
