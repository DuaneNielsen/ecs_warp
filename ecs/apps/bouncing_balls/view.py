"""
Bouncing Balls - View/Presentation Layer

Converts ECS state (positions) → Renderer state (transforms).
This is app-specific: knows how balls/walls map to render transforms.
"""

import warp as wp

from ecs.core import World


# =============================================================================
# Transform Computation Kernels
# =============================================================================

@wp.kernel
def compute_ball_transforms(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    instance_id: wp.array(dtype=int),
    scale: float,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Convert ball positions to render transforms."""
    tid = wp.tid()
    iid = instance_id[tid]

    # Scale from physics to render coordinates
    render_x = pos_x[tid] * scale
    render_z = pos_y[tid] * scale

    out_transforms[iid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def compute_wall_transforms(
    local_x: wp.array(dtype=float),
    local_y: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    instance_id: wp.array(dtype=int),
    world_angle: wp.array(dtype=float),
    scale: float,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Convert wall positions to render transforms (with world rotation)."""
    tid = wp.tid()
    wid = world_id[tid]
    iid = instance_id[tid]

    angle = world_angle[wid]
    lx = local_x[tid]
    ly = local_y[tid]

    # Rotate by world angle
    cos_a = wp.cos(angle)
    sin_a = wp.sin(angle)
    rotated_x = lx * cos_a - ly * sin_a
    rotated_y = lx * sin_a + ly * cos_a

    # Scale to render coordinates
    render_x = rotated_x * scale
    render_z = rotated_y * scale

    # Quaternion for Y-axis rotation
    qw = wp.cos(-angle / 2.0)
    qy = wp.sin(-angle / 2.0)

    out_transforms[iid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, qy, 0.0, qw)
    )


class BouncingBallsView:
    """
    Presentation layer for bouncing balls simulation.

    Converts ECS entity positions to renderer transforms.
    """

    def __init__(self, scale: float = 0.01, device: str = "cuda"):
        self.scale = scale
        self.device = device

    def update_transforms(
        self,
        world: World,
        transforms: wp.array,
    ) -> None:
        """
        Update transform buffer from current ECS state.

        Args:
            world: ECS world with ball/wall entities
            transforms: GPU array to write transforms into
        """
        balls = world.get_archetype("ball")
        walls = world.get_archetype("wall")
        world_data = world.get_resource_storage("world_data")

        # Update ball transforms
        if balls.count > 0:
            wp.launch(
                compute_ball_transforms,
                dim=balls.count,
                inputs=[
                    balls["position_x"],
                    balls["position_y"],
                    balls["instance_id"],
                    self.scale,
                    transforms,
                ],
                device=self.device,
            )

        # Update wall transforms
        if walls.count > 0:
            wp.launch(
                compute_wall_transforms,
                dim=walls.count,
                inputs=[
                    walls["local_offset_x"],
                    walls["local_offset_y"],
                    walls["world_id"],
                    walls["instance_id"],
                    world_data["world_angle"],
                    self.scale,
                    transforms,
                ],
                device=self.device,
            )
