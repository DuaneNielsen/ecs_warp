"""
Pong - SoA Megakernel Architecture using Core ECS

Demonstrates the core ECS pattern for game simulation:
- ComponentType defines array metadata
- Archetype groups components into entity types
- World manages archetypes and provides launch() helper
- Systems as @wp.func composed into megakernels
- Reset kernels with world_id mask expansion
"""

from dataclasses import dataclass
from typing import Optional, List
import random
import numpy as np
import warp as wp

from core import World, Archetype, ComponentType, AssetLibrary
from renderer import OpenGLRenderer, TileConfig


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PongConfig:
    """Configuration for Pong simulation."""
    num_worlds: int = 64
    balls_per_world: int = 1
    paddles_per_world: int = 2

    # Arena dimensions
    arena_half_w: float = 200.0
    arena_half_h: float = 150.0

    # Paddle settings
    paddle_x: float = 180.0  # Distance from center
    paddle_width: float = 10.0
    paddle_half_height: float = 30.0
    paddle_speed: float = 200.0

    # Ball settings
    ball_radius: float = 8.0
    ball_speed_min: float = 150.0
    ball_speed_max: float = 250.0

    # Game settings
    win_score: int = 5
    dt: float = 1.0 / 60.0

    # Rendering settings
    screen_width: int = 1920
    screen_height: int = 1080
    grid_cols: int = 8
    grid_rows: int = 8


# =============================================================================
# Archetypes - Define entity component structure
# =============================================================================

BALL_ARCHETYPE = Archetype("ball", [
    ComponentType("pos_x", float),
    ComponentType("pos_y", float),
    ComponentType("vel_x", float),
    ComponentType("vel_y", float),
    ComponentType("radius", float),
    ComponentType("active", int),
    ComponentType("world_id", int),
])

PADDLE_ARCHETYPE = Archetype("paddle", [
    ComponentType("pos_y", float),
    ComponentType("vel", float),
    ComponentType("half_height", float),
    ComponentType("side", int),  # 0 = left, 1 = right
    ComponentType("world_id", int),
])

ARENA_ARCHETYPE = Archetype("arena", [
    ComponentType("half_w", float),
    ComponentType("half_h", float),
    ComponentType("paddle_x", float),
    ComponentType("paddle_width", float),
    ComponentType("score_left", int),
    ComponentType("score_right", int),
    ComponentType("goal_left", int),
    ComponentType("goal_right", int),
    ComponentType("active_balls", int),
])


# =============================================================================
# Systems (@wp.func - inlined into megakernels)
# =============================================================================

@wp.func
def ball_move_system(
    pos_x: float, pos_y: float,
    vel_x: float, vel_y: float,
    dt: float
) -> wp.vec2:
    """Move ball by velocity."""
    return wp.vec2(pos_x + vel_x * dt, pos_y + vel_y * dt)


@wp.func
def ball_wall_bounce_system(
    pos_y: float, vel_y: float,
    radius: float, arena_half_h: float
) -> wp.vec2:
    """Bounce ball off top/bottom walls. Returns (pos_y, vel_y)."""
    new_pos_y = pos_y
    new_vel_y = vel_y

    if pos_y - radius < -arena_half_h:
        new_pos_y = -arena_half_h + radius
        if vel_y < 0.0:
            new_vel_y = -vel_y
    elif pos_y + radius > arena_half_h:
        new_pos_y = arena_half_h - radius
        if vel_y > 0.0:
            new_vel_y = -vel_y

    return wp.vec2(new_pos_y, new_vel_y)


@wp.func
def paddle_move_system(
    pos_y: float, vel: float,
    half_height: float, arena_half_h: float,
    dt: float
) -> float:
    """Move paddle and clamp to bounds."""
    new_y = pos_y + vel * dt
    max_y = arena_half_h - half_height
    if new_y < -max_y:
        new_y = -max_y
    elif new_y > max_y:
        new_y = max_y
    return new_y


# =============================================================================
# Megakernel: Ball Physics
# =============================================================================

@wp.kernel
def ball_physics_kernel(
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    # Arena components (per-world)
    arena_half_h: wp.array(dtype=float),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
    # Constants
    dt: float,
):
    """Move balls and bounce off top/bottom walls."""
    tid = wp.tid()

    # Skip inactive balls
    if ball_active[tid] == 0:
        return

    wid = ball_world_id[tid]
    hh = arena_half_h[wid]

    # Load components
    px = ball_pos_x[tid]
    py = ball_pos_y[tid]
    vx = ball_vel_x[tid]
    vy = ball_vel_y[tid]
    r = ball_radius[tid]

    # Move
    new_pos = ball_move_system(px, py, vx, vy, dt)

    # Wall bounce
    bounce = ball_wall_bounce_system(new_pos[1], vy, r, hh)

    # Store
    ball_pos_x[tid] = new_pos[0]
    ball_pos_y[tid] = bounce[0]
    ball_vel_y[tid] = bounce[1]

    transforms[tid] = wp.transform(
        wp.vec3(new_pos[0], 0.0, bounce[0]),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# Megakernel: Paddle Physics
# =============================================================================

@wp.kernel
def paddle_physics_kernel(
    # Paddle components (SoA)
    paddle_pos_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    # Arena components (per-world)
    arena_half_h: wp.array(dtype=float),
    arena_paddle_x: wp.array(dtype=float),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
    transform_offset: int,
    # Constants
    dt: float,
):
    """Move paddles and clamp to bounds."""
    tid = wp.tid()
    wid = paddle_world_id[tid]
    side = paddle_side[tid]

    # Load components
    py = paddle_pos_y[tid]
    vel = paddle_vel[tid]
    half_h = paddle_half_height[tid]
    arena_hh = arena_half_h[wid]
    paddle_x_dist = arena_paddle_x[wid]

    # Move with clamping
    new_y = paddle_move_system(py, vel, half_h, arena_hh, dt)
    paddle_pos_y[tid] = new_y

    # Compute X position based on side
    px = -paddle_x_dist if side == 0 else paddle_x_dist

    # Store transform
    transforms[transform_offset + tid] = wp.transform(
        wp.vec3(px, 0.0, new_y),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# Megakernel: Ball-Paddle Collision
# =============================================================================

@wp.kernel
def ball_paddle_collision_kernel(
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    # Paddle components (SoA)
    paddle_pos_y: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    # Arena components (per-world)
    arena_paddle_x: wp.array(dtype=float),
    arena_paddle_width: wp.array(dtype=float),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
    # Constants
    paddles_per_world: int,
):
    """Check ball-paddle collisions and bounce."""
    tid = wp.tid()

    if ball_active[tid] == 0:
        return

    wid = ball_world_id[tid]

    # Load ball state
    bx = ball_pos_x[tid]
    by = ball_pos_y[tid]
    vx = ball_vel_x[tid]
    vy = ball_vel_y[tid]
    r = ball_radius[tid]

    px_dist = arena_paddle_x[wid]
    pw = arena_paddle_width[wid]

    # Check collision with each paddle
    for side in range(2):
        paddle_idx = wid * paddles_per_world + side
        py = paddle_pos_y[paddle_idx]
        phh = paddle_half_height[paddle_idx]

        # Paddle X position
        paddle_px = -px_dist if side == 0 else px_dist

        # Check if ball is in paddle's Y range
        if by + r >= py - phh and by - r <= py + phh:
            if side == 0:  # Left paddle
                paddle_right = paddle_px + pw / 2.0
                if bx - r <= paddle_right and bx + r >= paddle_px - pw / 2.0 and vx < 0.0:
                    bx = paddle_right + r
                    hit_pos = (by - py) / phh
                    angle_factor = hit_pos * 0.5
                    speed = wp.sqrt(vx * vx + vy * vy)
                    vx = speed * wp.cos(angle_factor)
                    vy = speed * wp.sin(angle_factor) + vy * 0.5
            else:  # Right paddle
                paddle_left = paddle_px - pw / 2.0
                if bx + r >= paddle_left and bx - r <= paddle_px + pw / 2.0 and vx > 0.0:
                    bx = paddle_left - r
                    hit_pos = (by - py) / phh
                    angle_factor = hit_pos * 0.5
                    speed = wp.sqrt(vx * vx + vy * vy)
                    vx = -speed * wp.cos(angle_factor)
                    vy = speed * wp.sin(angle_factor) + vy * 0.5

    # Store
    ball_pos_x[tid] = bx
    ball_pos_y[tid] = by
    ball_vel_x[tid] = vx
    ball_vel_y[tid] = vy
    transforms[tid] = wp.transform(
        wp.vec3(bx, 0.0, by),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# Megakernel: Goal Detection
# =============================================================================

@wp.kernel
def goal_detection_kernel(
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    # Arena components (per-world)
    arena_half_w: wp.array(dtype=float),
    arena_goal_left: wp.array(dtype=int),
    arena_goal_right: wp.array(dtype=int),
    arena_active_balls: wp.array(dtype=int),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
):
    """Detect goals and deactivate balls."""
    tid = wp.tid()

    if ball_active[tid] == 0:
        return

    wid = ball_world_id[tid]
    bx = ball_pos_x[tid]
    r = ball_radius[tid]
    hw = arena_half_w[wid]

    # Ball passed left edge -> right player scored
    if bx + r < -hw:
        wp.atomic_add(arena_goal_right, wid, 1)
        wp.atomic_sub(arena_active_balls, wid, 1)
        ball_active[tid] = 0
        ball_pos_x[tid] = 0.0
        ball_pos_y[tid] = -1000.0
        transforms[tid] = wp.transform(
            wp.vec3(0.0, -1000.0, 0.0),
            wp.quat(0.0, 0.0, 0.0, 1.0)
        )
    # Ball passed right edge -> left player scored
    elif bx - r > hw:
        wp.atomic_add(arena_goal_left, wid, 1)
        wp.atomic_sub(arena_active_balls, wid, 1)
        ball_active[tid] = 0
        ball_pos_x[tid] = 0.0
        ball_pos_y[tid] = -1000.0
        transforms[tid] = wp.transform(
            wp.vec3(0.0, -1000.0, 0.0),
            wp.quat(0.0, 0.0, 0.0, 1.0)
        )


# =============================================================================
# Megakernel: AI Paddle Control
# =============================================================================

@wp.kernel
def ai_paddle_kernel(
    # Paddle components (SoA)
    paddle_pos_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    # Arena components (per-world)
    arena_paddle_x: wp.array(dtype=float),
    # Constants
    balls_per_world: int,
    paddle_speed: float,
):
    """AI paddle tracking: move right paddle toward nearest ball."""
    tid = wp.tid()

    # Only process AI paddles (side == 1, right side)
    side = paddle_side[tid]
    if side != 1:
        return

    wid = paddle_world_id[tid]
    py = paddle_pos_y[tid]
    px_dist = arena_paddle_x[wid]

    # Find nearest active ball
    nearest_dist = float(1e10)
    nearest_ball_y = float(0.0)
    found_ball = int(0)

    start_idx = wid * balls_per_world
    end_idx = start_idx + balls_per_world

    for ball_idx in range(start_idx, end_idx):
        if ball_active[ball_idx] == 0:
            continue

        bx = ball_pos_x[ball_idx]
        by = ball_pos_y[ball_idx]
        dist = wp.abs(px_dist - bx)

        if dist < nearest_dist:
            nearest_dist = dist
            nearest_ball_y = by
            found_ball = 1

    # Set velocity to track nearest ball
    if found_ball == 1:
        diff = nearest_ball_y - py
        if diff > 0.0:
            paddle_vel[tid] = wp.min(diff * 5.0, paddle_speed)
        elif diff < 0.0:
            paddle_vel[tid] = wp.max(diff * 5.0, -paddle_speed)
        else:
            paddle_vel[tid] = 0.0
    else:
        paddle_vel[tid] = 0.0


# =============================================================================
# Action Kernels
# =============================================================================

@wp.kernel
def apply_player1_actions_kernel(
    actions: wp.array(dtype=float),  # Shape: (num_worlds,)
    paddle_vel: wp.array(dtype=float),
    paddle_world_id: wp.array(dtype=int),
    paddle_side: wp.array(dtype=int),
):
    """Apply action velocities to player 1 paddles (side == 0, left side)."""
    tid = wp.tid()
    side = paddle_side[tid]
    if side != 0:
        return
    wid = paddle_world_id[tid]
    paddle_vel[tid] = actions[wid]


# =============================================================================
# Score/Reward/Done Kernels
# =============================================================================

@wp.kernel
def update_scores_kernel(
    arena_goal_left: wp.array(dtype=int),
    arena_goal_right: wp.array(dtype=int),
    arena_score_left: wp.array(dtype=int),
    arena_score_right: wp.array(dtype=int),
):
    """Add goal counts to scores."""
    wid = wp.tid()
    arena_score_left[wid] = arena_score_left[wid] + arena_goal_left[wid]
    arena_score_right[wid] = arena_score_right[wid] + arena_goal_right[wid]


@wp.kernel
def compute_rewards_kernel(
    arena_goal_left: wp.array(dtype=int),
    arena_goal_right: wp.array(dtype=int),
    reward: wp.array(dtype=float),
):
    """Compute per-world rewards (for left player)."""
    wid = wp.tid()
    reward[wid] = float(arena_goal_left[wid]) - float(arena_goal_right[wid])


@wp.kernel
def check_done_kernel(
    arena_active_balls: wp.array(dtype=int),
    done: wp.array(dtype=wp.bool),
):
    """Check if game is over (all balls gone)."""
    wid = wp.tid()
    done[wid] = arena_active_balls[wid] <= 0


@wp.kernel
def clear_goal_flags_kernel(
    mask: wp.array(dtype=wp.bool),
    arena_goal_left: wp.array(dtype=int),
    arena_goal_right: wp.array(dtype=int),
):
    """Clear goal flags after processing rewards."""
    wid = wp.tid()
    if not mask[wid]:
        return
    arena_goal_left[wid] = 0
    arena_goal_right[wid] = 0


# =============================================================================
# Reset Kernels
# =============================================================================

@wp.kernel
def reset_arena_kernel(
    mask: wp.array(dtype=wp.bool),
    # Arena components (SoA)
    arena_half_w: wp.array(dtype=float),
    arena_half_h: wp.array(dtype=float),
    arena_paddle_x: wp.array(dtype=float),
    arena_paddle_width: wp.array(dtype=float),
    arena_score_left: wp.array(dtype=int),
    arena_score_right: wp.array(dtype=int),
    arena_goal_left: wp.array(dtype=int),
    arena_goal_right: wp.array(dtype=int),
    arena_active_balls: wp.array(dtype=int),
    # Config values
    half_w_val: float,
    half_h_val: float,
    paddle_x_val: float,
    paddle_width_val: float,
    balls_per_world: int,
):
    """Reset arena (per-world) data."""
    wid = wp.tid()
    if not mask[wid]:
        return

    arena_half_w[wid] = half_w_val
    arena_half_h[wid] = half_h_val
    arena_paddle_x[wid] = paddle_x_val
    arena_paddle_width[wid] = paddle_width_val
    arena_score_left[wid] = 0
    arena_score_right[wid] = 0
    arena_goal_left[wid] = 0
    arena_goal_right[wid] = 0
    arena_active_balls[wid] = balls_per_world


@wp.kernel
def reset_balls_kernel(
    mask: wp.array(dtype=wp.bool),
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    # Arena data (for spawn bounds)
    arena_half_h: wp.array(dtype=float),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
    # Config values
    seed: int,
    balls_per_world: int,
    ball_radius_val: float,
    vel_min: float,
    vel_max: float,
):
    """Reset ball positions and velocities."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // balls_per_world
    rng = wp.rand_init(seed, tid)

    hh = arena_half_h[wid]
    spawn_radius = hh * 0.25

    # Random position near center
    px = 0.0
    py = 0.0
    for _ in range(3):
        px = px + (wp.randf(rng) - 0.5)
        py = py + (wp.randf(rng) - 0.5)
    px = px / 1.5
    py = py / 1.5
    dist = wp.sqrt(px * px + py * py)
    if dist > 1.0:
        px = px / dist
        py = py / dist
    px = px * spawn_radius
    py = py * spawn_radius

    # Random velocity
    vel_range = vel_max - vel_min
    speed = wp.randf(rng) * vel_range + vel_min
    angle = 0.0
    for _ in range(3):
        angle = angle + (wp.randf(rng) - 0.5)
    angle = angle * 0.7
    if wp.randf(rng) < 0.5:
        angle = angle + 3.14159
    vx = speed * wp.cos(angle)
    vy = speed * wp.sin(angle)

    # Store
    ball_pos_x[tid] = px
    ball_pos_y[tid] = py
    ball_vel_x[tid] = vx
    ball_vel_y[tid] = vy
    ball_radius[tid] = ball_radius_val
    ball_active[tid] = 1
    ball_world_id[tid] = wid

    transforms[tid] = wp.transform(
        wp.vec3(px, 0.0, py),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def reset_paddles_kernel(
    mask: wp.array(dtype=wp.bool),
    # Paddle components (SoA)
    paddle_pos_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    # Arena data
    arena_paddle_x: wp.array(dtype=float),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
    transform_offset: int,
    # Config values
    paddles_per_world: int,
    paddle_half_height_val: float,
):
    """Reset paddle positions."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // paddles_per_world
    side = tid % paddles_per_world
    px_dist = arena_paddle_x[wid]
    px = -px_dist if side == 0 else px_dist

    paddle_pos_y[tid] = 0.0
    paddle_vel[tid] = 0.0
    paddle_half_height[tid] = paddle_half_height_val
    paddle_side[tid] = side
    paddle_world_id[tid] = wid

    transforms[transform_offset + tid] = wp.transform(
        wp.vec3(px, 0.0, 0.0),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# Observation Normalization Kernels
# =============================================================================

@wp.kernel
def normalize_ball_obs_kernel(
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    arena_half_w: wp.array(dtype=float),
    arena_half_h: wp.array(dtype=float),
    ball_x_norm: wp.array(dtype=float),
    ball_y_norm: wp.array(dtype=float),
):
    """Normalize ball positions to [0, 1] range."""
    tid = wp.tid()
    wid = ball_world_id[tid]
    hw = arena_half_w[wid]
    hh = arena_half_h[wid]
    x_norm = (ball_pos_x[tid] + hw) / (2.0 * hw)
    y_norm = (ball_pos_y[tid] + hh) / (2.0 * hh)
    ball_x_norm[tid] = wp.clamp(x_norm, 0.0, 1.0)
    ball_y_norm[tid] = wp.clamp(y_norm, 0.0, 1.0)


@wp.kernel
def normalize_paddle_obs_kernel(
    paddle_pos_y: wp.array(dtype=float),
    paddle_world_id: wp.array(dtype=int),
    arena_half_h: wp.array(dtype=float),
    paddle_y_norm: wp.array(dtype=float),
):
    """Normalize paddle Y position to [0, 1] range."""
    tid = wp.tid()
    wid = paddle_world_id[tid]
    hh = arena_half_h[wid]
    y_norm = (paddle_pos_y[tid] + hh) / (2.0 * hh)
    paddle_y_norm[tid] = wp.clamp(y_norm, 0.0, 1.0)


# =============================================================================
# Rendering Kernels
# =============================================================================

@wp.kernel
def set_wall_transforms_kernel(
    wall_instance_ids: wp.array(dtype=int),
    wall_z_positions: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
):
    """Set wall transforms at fixed positions."""
    tid = wp.tid()
    iid = wall_instance_ids[tid]
    z = wall_z_positions[tid]
    transforms[iid] = wp.transform(
        wp.vec3(0.0, 0.0, z),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# PongWorld - Extends World Base Class
# =============================================================================

class PongWorld(World):
    """
    Pong simulation using core ECS framework.

    Architecture:
    - Extends World base class for archetype management
    - Uses register_archetype() for SoA storage
    - Uses self.launch() helper for kernel launches
    - Uses storage.inputs() for clean kernel arguments
    - Registers reset kernels with world_id mask expansion
    """

    def __init__(self, config: Optional[PongConfig] = None):
        self.config = config or PongConfig()
        cfg = self.config

        # Initialize World base class
        super().__init__(
            num_worlds=cfg.num_worlds,
            device="cuda"
        )

        # Counts
        self.balls_per_world = cfg.balls_per_world
        self.paddles_per_world = cfg.paddles_per_world
        self.total_balls = self.num_worlds * self.balls_per_world
        self.total_paddles = self.num_worlds * self.paddles_per_world

        # Compute tile dimensions and derive arena dimensions from them
        # This ensures world coordinates match tile pixel coordinates for proper rendering
        grid_cols = cfg.grid_cols
        grid_rows = cfg.grid_rows
        tile_width = cfg.screen_width // grid_cols
        tile_height = cfg.screen_height // grid_rows

        # Arena dimensions derived from tile size (90% to leave margin)
        self._arena_half_w = tile_width / 2.0 * 0.9
        self._arena_half_h = tile_height / 2.0 * 0.9

        # Scale paddle position proportionally (90% of arena half-width)
        self._paddle_x = self._arena_half_w * 0.9

        # Scale other dimensions proportionally to arena size
        # Original: arena=200, ball_radius=8, paddle_half_height=30
        scale = self._arena_half_w / 200.0
        self._ball_radius = cfg.ball_radius * scale
        self._paddle_half_height = cfg.paddle_half_height * scale
        self._paddle_width = cfg.paddle_width * scale

        # Scale speeds proportionally
        self._ball_speed_min = cfg.ball_speed_min * scale
        self._ball_speed_max = cfg.ball_speed_max * scale
        self._paddle_speed = cfg.paddle_speed * scale

        # Rendering
        self.renderer: Optional[OpenGLRenderer] = None
        self.assets: Optional[AssetLibrary] = None
        self._wall_instance_ids: List[tuple] = []

        # Reset seed (incremented each reset for variety)
        self._reset_seed: int = random.randint(0, 2**31 - 1)

    def _get_and_increment_seed(self) -> int:
        """Get current seed and increment for next use."""
        seed = self._reset_seed
        self._reset_seed = (self._reset_seed + 1) % (2**31)
        return seed

    def initialize(self) -> None:
        """Initialize archetypes and register reset kernels."""
        cfg = self.config

        # Register archetypes (creates SoA storage)
        # IMPORTANT: Order matters for reset - arenas first since balls/paddles depend on arena data
        self.arenas = self.register_archetype(ARENA_ARCHETYPE, count=self.num_worlds)
        self.balls = self.register_archetype(BALL_ARCHETYPE, count=self.total_balls)
        self.paddles = self.register_archetype(PADDLE_ARCHETYPE, count=self.total_paddles)

        # Allocate transforms (balls + paddles + walls)
        # Walls: 2 per world (top and bottom)
        self.total_walls = self.num_worlds * 2
        total_entities = self.total_balls + self.total_paddles + self.total_walls
        self.allocate_transforms(total_entities)

        # Register reset kernels using computed (scaled) dimensions
        self.arenas.register_reset(
            reset_arena_kernel,
            lambda: [
                *self.arenas.inputs(
                    "half_w", "half_h", "paddle_x", "paddle_width",
                    "score_left", "score_right", "goal_left", "goal_right", "active_balls"
                ),
                self._arena_half_w,
                self._arena_half_h,
                self._paddle_x,
                self._paddle_width,
                cfg.balls_per_world,
            ],
            world_id_component=None,
        )

        self.balls.register_reset(
            reset_balls_kernel,
            lambda: [
                *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "active", "world_id"),
                self.arenas["half_h"],
                self.transforms,
                self._get_and_increment_seed(),
                self.balls_per_world,
                self._ball_radius,
                self._ball_speed_min,
                self._ball_speed_max,
            ],
            world_id_component="world_id",
        )

        self.paddles.register_reset(
            reset_paddles_kernel,
            lambda: [
                *self.paddles.inputs("pos_y", "vel", "half_height", "side", "world_id"),
                self.arenas["paddle_x"],
                self.transforms,
                self.total_balls,  # transform_offset
                self.paddles_per_world,
                self._paddle_half_height,
            ],
            world_id_component="world_id",
        )

        # Run initial reset
        super().initialize()
        wp.synchronize()

    def step(self, dt: float, actions: Optional[wp.array] = None) -> None:
        """
        Execute one simulation step using megakernels.

        Args:
            dt: Time step
            actions: Player 1 paddle velocities, shape (num_worlds,)
        """
        cfg = self.config

        # Apply player 1 actions
        if actions is not None:
            self.launch(apply_player1_actions_kernel, self.total_paddles, [
                actions,
                *self.paddles.inputs("vel", "world_id", "side"),
            ])

        # AI paddle control (player 2)
        self.launch(ai_paddle_kernel, self.total_paddles, [
            *self.paddles.inputs("pos_y", "vel", "side", "world_id"),
            *self.balls.inputs("pos_x", "pos_y", "active", "world_id"),
            self.arenas["paddle_x"],
            self.balls_per_world,
            cfg.paddle_speed,
        ])

        # Ball physics (move + wall bounce)
        self.launch(ball_physics_kernel, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "active", "world_id"),
            self.arenas["half_h"],
            self.transforms,
            dt,
        ])

        # Paddle physics (move + clamp)
        self.launch(paddle_physics_kernel, self.total_paddles, [
            *self.paddles.inputs("pos_y", "vel", "half_height", "side", "world_id"),
            self.arenas["half_h"],
            self.arenas["paddle_x"],
            self.transforms,
            self.total_balls,  # transform_offset
            dt,
        ])

        # Ball-paddle collision
        self.launch(ball_paddle_collision_kernel, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "active", "world_id"),
            self.paddles["pos_y"],
            self.paddles["half_height"],
            self.arenas["paddle_x"],
            self.arenas["paddle_width"],
            self.transforms,
            self.paddles_per_world,
        ])

        # Goal detection
        self.launch(goal_detection_kernel, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "radius", "active", "world_id"),
            self.arenas["half_w"],
            self.arenas["goal_left"],
            self.arenas["goal_right"],
            self.arenas["active_balls"],
            self.transforms,
        ])

    def setup_renderer(self, render: bool = True) -> Optional[OpenGLRenderer]:
        """Setup visualization with the OpenGL renderer."""
        if not render:
            return None

        cfg = self.config

        # Compute grid layout
        grid_cols = cfg.grid_cols
        grid_rows = cfg.grid_rows
        tile_width = cfg.screen_width // grid_cols
        tile_height = cfg.screen_height // grid_rows

        tile_config = TileConfig(
            num_tiles=self.num_worlds,
            tile_width=tile_width,
            tile_height=tile_height,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
            draw_borders=False,
        )

        # No world_bounds - use tile-based projection for proper multi-world rendering
        self.renderer = OpenGLRenderer(
            width=cfg.screen_width,
            height=cfg.screen_height,
            title=f"Pong - {self.num_worlds} Worlds",
            tile_config=tile_config,
        )

        # Create asset library using computed (scaled) dimensions
        self.assets = AssetLibrary()

        # Ball asset
        ball_asset = self.assets.create_sphere("ball", radius=self._ball_radius)
        self.renderer.register_asset(ball_asset, color=(1.0, 1.0, 1.0))

        # Paddle asset
        paddle_extents = (self._paddle_width / 2, 10.0, self._paddle_half_height)
        paddle_asset = self.assets.create_box("paddle", extents=paddle_extents)
        self.renderer.register_asset(paddle_asset, color=(0.5, 0.5, 0.5))

        # Wall assets
        wall_half_w = self._arena_half_w + 10.0
        wall_thickness = 5.0
        wall_extents = (wall_half_w, 10.0, wall_thickness)
        wall_asset = self.assets.create_box("wall", extents=wall_extents)
        self.renderer.register_asset(wall_asset, color=(0.3, 0.3, 0.4))

        # Create ball instances
        ball_instance_ids = []
        for i in range(self.total_balls):
            wid = i // self.balls_per_world
            ids = self.renderer.create_instances(
                ball_asset.id, count=1, tile_id=wid,
                colors=[(1.0, 1.0, 1.0)]
            )
            ball_instance_ids.extend(ids)

        # Create paddle instances with colors
        paddle_colors = {
            0: (1.0, 0.2, 0.2),  # Red for player 1 (left)
            1: (0.2, 1.0, 0.2),  # Green for AI (right)
        }
        paddle_instance_ids = []
        for i in range(self.total_paddles):
            wid = i // self.paddles_per_world
            side = i % self.paddles_per_world
            color = paddle_colors[side]
            ids = self.renderer.create_instances(
                paddle_asset.id, count=1, tile_id=wid,
                colors=[color]
            )
            paddle_instance_ids.extend(ids)

        # Create wall instances (2 per world: top and bottom)
        self._wall_instance_ids = []
        for wid in range(self.num_worlds):
            top_ids = self.renderer.create_instances(
                wall_asset.id, count=1, tile_id=wid,
                colors=[(0.3, 0.3, 0.4)]
            )
            bottom_ids = self.renderer.create_instances(
                wall_asset.id, count=1, tile_id=wid,
                colors=[(0.3, 0.3, 0.4)]
            )
            self._wall_instance_ids.append((top_ids[0], bottom_ids[0]))

        # Finalize renderer
        self.renderer.finalize()

        # Set wall transforms (static)
        self._set_wall_transforms()

        # Create score labels
        self.renderer.create_tile_labels(font_size=16, color=(255, 255, 255, 255))

        return self.renderer

    def _set_wall_transforms(self) -> None:
        """Set static wall transforms in the main transforms array."""
        wall_y_offset = self._arena_half_h + 5.0

        # Wall transform offset in main transforms array
        wall_offset = self.total_balls + self.total_paddles

        num_walls = len(self._wall_instance_ids) * 2
        wall_indices = np.zeros(num_walls, dtype=np.int32)
        wall_z = np.zeros(num_walls, dtype=np.float32)

        for i, (top_iid, bottom_iid) in enumerate(self._wall_instance_ids):
            # Use sequential indices relative to wall_offset
            wall_indices[i * 2] = wall_offset + i * 2
            wall_indices[i * 2 + 1] = wall_offset + i * 2 + 1
            wall_z[i * 2] = wall_y_offset
            wall_z[i * 2 + 1] = -wall_y_offset

        wall_indices_gpu = wp.array(wall_indices, dtype=int, device="cuda")
        wall_z_gpu = wp.array(wall_z, dtype=float, device="cuda")

        # Write wall transforms directly to main transforms array
        self.launch(set_wall_transforms_kernel, num_walls, [
            wall_indices_gpu,
            wall_z_gpu,
            self.transforms,
        ])

    def render(self, time: float) -> None:
        """Render current state."""
        if self.renderer is None:
            return
        self.renderer.render(time, self.transforms)

    def is_running(self) -> bool:
        """Check if simulation should continue."""
        if self.renderer is None:
            return True
        return self.renderer.is_running()

    def cleanup(self) -> None:
        """Cleanup resources."""
        pass
