"""
WarpWorld - GPU-accelerated ECS world using Warp.

Systems are Warp kernels that process component arrays in parallel.
"""

import warp as wp
from .components import ComponentArrays


# =============================================================================
# Physics Kernels
# =============================================================================

@wp.kernel
def integrate_balls(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    dt: float,
    num_balls: int
):
    """Update ball positions based on velocity."""
    tid = wp.tid()
    if tid >= num_balls:
        return

    pos_x[tid] = pos_x[tid] + vel_x[tid] * dt
    pos_y[tid] = pos_y[tid] + vel_y[tid] * dt


@wp.kernel
def collide_balls_walls(
    # Ball arrays
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    num_balls: int,
    # Wall arrays
    wall_pos_x: wp.array(dtype=float),
    wall_pos_y: wp.array(dtype=float),
    wall_width: wp.array(dtype=float),
    wall_height: wp.array(dtype=float),
    wall_world_id: wp.array(dtype=int),
    num_walls: int
):
    """Check and resolve ball-wall collisions."""
    tid = wp.tid()
    if tid >= num_balls:
        return

    # Load ball data
    bx = ball_pos_x[tid]
    by = ball_pos_y[tid]
    bvx = ball_vel_x[tid]
    bvy = ball_vel_y[tid]
    br = ball_radius[tid]
    bwid = ball_world_id[tid]

    # Check against all walls
    for w in range(num_walls):
        # Only collide with walls in same world
        if wall_world_id[w] != bwid:
            continue

        # Wall bounds
        wx = wall_pos_x[w]
        wy = wall_pos_y[w]
        half_w = wall_width[w] / 2.0
        half_h = wall_height[w] / 2.0

        wall_left = wx - half_w
        wall_right = wx + half_w
        wall_bottom = wy - half_h
        wall_top = wy + half_h

        # Find closest point on wall to ball center
        closest_x = wp.max(wall_left, wp.min(bx, wall_right))
        closest_y = wp.max(wall_bottom, wp.min(by, wall_top))

        # Distance from ball center to closest point
        dx = bx - closest_x
        dy = by - closest_y
        dist_sq = dx * dx + dy * dy

        # Check if collision
        if dist_sq < br * br:
            if dist_sq > 0.0:
                dist = wp.sqrt(dist_sq)
                # Normal from wall to ball
                nx = dx / dist
                ny = dy / dist
                # Push ball out of wall
                overlap = br - dist
                bx = bx + nx * overlap
                by = by + ny * overlap
                # Reflect velocity
                dot = bvx * nx + bvy * ny
                if dot < 0.0:  # Only reflect if moving towards wall
                    bvx = bvx - 2.0 * dot * nx
                    bvy = bvy - 2.0 * dot * ny
            else:
                # Ball center is inside wall - push out based on minimum penetration
                pen_left = bx - wall_left + br
                pen_right = wall_right - bx + br
                pen_bottom = by - wall_bottom + br
                pen_top = wall_top - by + br

                min_pen = wp.min(wp.min(pen_left, pen_right), wp.min(pen_bottom, pen_top))

                if min_pen == pen_left:
                    bx = wall_left - br
                    if bvx > 0.0:
                        bvx = -bvx
                elif min_pen == pen_right:
                    bx = wall_right + br
                    if bvx < 0.0:
                        bvx = -bvx
                elif min_pen == pen_bottom:
                    by = wall_bottom - br
                    if bvy > 0.0:
                        bvy = -bvy
                else:
                    by = wall_top + br
                    if bvy < 0.0:
                        bvy = -bvy

    # Write back
    ball_pos_x[tid] = bx
    ball_pos_y[tid] = by
    ball_vel_x[tid] = bvx
    ball_vel_y[tid] = bvy


class WarpWorld:
    """
    GPU-accelerated ECS world using Warp.

    Components are stored as parallel arrays (SoA pattern).
    Systems are Warp kernels launched on the GPU.
    """

    def __init__(self, max_balls: int, max_walls: int, device: str = "cuda"):
        wp.init()
        self.device = device
        self.components = ComponentArrays(max_balls, max_walls, device)

    def add_ball(self, pos_x: float, pos_y: float, vel_x: float, vel_y: float,
                 radius: float, r: float, g: float, b: float, a: float,
                 scale: float, world_id: int) -> int:
        """Add a ball entity."""
        return self.components.add_ball(
            pos_x, pos_y, vel_x, vel_y, radius, r, g, b, a, scale, world_id
        )

    def add_wall(self, pos_x: float, pos_y: float, width: float, height: float,
                 rotation: float, r: float, g: float, b: float, a: float,
                 scale_x: float, scale_y: float, world_id: int) -> int:
        """Add a wall entity."""
        return self.components.add_wall(
            pos_x, pos_y, width, height, rotation, r, g, b, a, scale_x, scale_y, world_id
        )

    def update(self, dt: float):
        """Run all physics systems."""
        c = self.components
        num_balls = c.num_balls
        num_walls = c.num_walls

        if num_balls == 0:
            return

        # Integration kernel
        wp.launch(
            integrate_balls,
            dim=num_balls,
            inputs=[
                c.ball_pos_x, c.ball_pos_y,
                c.ball_vel_x, c.ball_vel_y,
                dt, num_balls
            ],
            device=self.device
        )

        # Collision kernel
        if num_walls > 0:
            wp.launch(
                collide_balls_walls,
                dim=num_balls,
                inputs=[
                    c.ball_pos_x, c.ball_pos_y,
                    c.ball_vel_x, c.ball_vel_y,
                    c.ball_radius, c.ball_world_id,
                    num_balls,
                    c.wall_pos_x, c.wall_pos_y,
                    c.wall_width, c.wall_height,
                    c.wall_world_id, num_walls
                ],
                device=self.device
            )

    def get_ball_render_data(self):
        """
        Get ball data for rendering.
        Returns list of tuples: (ndc_x, ndc_y, scale_x, scale_y, r, g, b, a, world_id, shape_type)
        """
        from config import WIDTH, HEIGHT

        c = self.components
        instances = []

        # Sync GPU -> CPU
        pos_x = c.ball_pos_x.numpy()
        pos_y = c.ball_pos_y.numpy()
        scale = c.ball_scale.numpy()
        r = c.ball_color_r.numpy()
        g = c.ball_color_g.numpy()
        b = c.ball_color_b.numpy()
        a = c.ball_color_a.numpy()
        world_id = c.ball_world_id.numpy()

        for i in range(c.num_balls):
            # Convert pixel position to NDC
            ndc_x = (pos_x[i] / WIDTH) * 2.0 - 1.0
            ndc_y = (pos_y[i] / HEIGHT) * 2.0 - 1.0
            # Shape type 2 = circle
            instances.append((
                ndc_x, ndc_y, scale[i], scale[i],
                r[i], g[i], b[i], a[i],
                float(world_id[i]), 2.0  # circle
            ))

        return instances

    def get_wall_render_data(self):
        """
        Get wall data for rendering.
        Returns list of tuples: (ndc_x, ndc_y, scale_x, scale_y, r, g, b, a, world_id, shape_type)
        """
        from config import WIDTH, HEIGHT

        c = self.components
        instances = []

        pos_x = c.wall_pos_x.numpy()
        pos_y = c.wall_pos_y.numpy()
        scale_x = c.wall_scale_x.numpy()
        scale_y = c.wall_scale_y.numpy()
        r = c.wall_color_r.numpy()
        g = c.wall_color_g.numpy()
        b = c.wall_color_b.numpy()
        a = c.wall_color_a.numpy()
        world_id = c.wall_world_id.numpy()

        for i in range(c.num_walls):
            ndc_x = (pos_x[i] / WIDTH) * 2.0 - 1.0
            ndc_y = (pos_y[i] / HEIGHT) * 2.0 - 1.0
            # Shape type 1 = quad
            instances.append((
                ndc_x, ndc_y, scale_x[i], scale_y[i],
                r[i], g[i], b[i], a[i],
                float(world_id[i]), 1.0  # quad
            ))

        return instances

    def get_all_render_data(self):
        """Get combined render data for all entities."""
        return self.get_wall_render_data() + self.get_ball_render_data()
