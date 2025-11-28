"""
Component arrays using Structure of Arrays (SoA) pattern.

Each component type is a separate Warp array. Entities are indices into these arrays.
"""

import warp as wp


@wp.struct
class BallData:
    """Per-ball data packed for GPU access."""
    pos_x: float
    pos_y: float
    vel_x: float
    vel_y: float
    radius: float
    color_r: float
    color_g: float
    color_b: float
    color_a: float
    scale: float
    world_id: int
    active: int  # 1 = active, 0 = inactive


@wp.struct
class WallData:
    """Per-wall data packed for GPU access."""
    pos_x: float
    pos_y: float
    width: float
    height: float
    rotation: float
    color_r: float
    color_g: float
    color_b: float
    color_a: float
    scale_x: float
    scale_y: float
    world_id: int
    active: int


class ComponentArrays:
    """
    Container for all component arrays.

    Uses fixed-size arrays allocated at initialization.
    Entity count is tracked separately from array capacity.
    """

    def __init__(self, max_balls: int, max_walls: int, device: str = "cuda"):
        self.device = device
        self.max_balls = max_balls
        self.max_walls = max_walls

        # Active entity counts
        self.num_balls = 0
        self.num_walls = 0

        # Ball arrays (SoA)
        self.ball_pos_x = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_pos_y = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_vel_x = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_vel_y = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_radius = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_color_r = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_color_g = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_color_b = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_color_a = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_scale = wp.zeros(max_balls, dtype=float, device=device)
        self.ball_world_id = wp.zeros(max_balls, dtype=int, device=device)

        # Wall arrays (SoA)
        self.wall_pos_x = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_pos_y = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_width = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_height = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_rotation = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_color_r = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_color_g = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_color_b = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_color_a = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_scale_x = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_scale_y = wp.zeros(max_walls, dtype=float, device=device)
        self.wall_world_id = wp.zeros(max_walls, dtype=int, device=device)

    def add_ball(self, pos_x: float, pos_y: float, vel_x: float, vel_y: float,
                 radius: float, r: float, g: float, b: float, a: float,
                 scale: float, world_id: int) -> int:
        """Add a ball and return its index."""
        if self.num_balls >= self.max_balls:
            raise RuntimeError(f"Max balls ({self.max_balls}) exceeded")

        idx = self.num_balls
        self.num_balls += 1

        # Write to CPU, will sync to GPU
        self.ball_pos_x.numpy()[idx] = pos_x
        self.ball_pos_y.numpy()[idx] = pos_y
        self.ball_vel_x.numpy()[idx] = vel_x
        self.ball_vel_y.numpy()[idx] = vel_y
        self.ball_radius.numpy()[idx] = radius
        self.ball_color_r.numpy()[idx] = r
        self.ball_color_g.numpy()[idx] = g
        self.ball_color_b.numpy()[idx] = b
        self.ball_color_a.numpy()[idx] = a
        self.ball_scale.numpy()[idx] = scale
        self.ball_world_id.numpy()[idx] = world_id

        return idx

    def add_wall(self, pos_x: float, pos_y: float, width: float, height: float,
                 rotation: float, r: float, g: float, b: float, a: float,
                 scale_x: float, scale_y: float, world_id: int) -> int:
        """Add a wall and return its index."""
        if self.num_walls >= self.max_walls:
            raise RuntimeError(f"Max walls ({self.max_walls}) exceeded")

        idx = self.num_walls
        self.num_walls += 1

        self.wall_pos_x.numpy()[idx] = pos_x
        self.wall_pos_y.numpy()[idx] = pos_y
        self.wall_width.numpy()[idx] = width
        self.wall_height.numpy()[idx] = height
        self.wall_rotation.numpy()[idx] = rotation
        self.wall_color_r.numpy()[idx] = r
        self.wall_color_g.numpy()[idx] = g
        self.wall_color_b.numpy()[idx] = b
        self.wall_color_a.numpy()[idx] = a
        self.wall_scale_x.numpy()[idx] = scale_x
        self.wall_scale_y.numpy()[idx] = scale_y
        self.wall_world_id.numpy()[idx] = world_id

        return idx
