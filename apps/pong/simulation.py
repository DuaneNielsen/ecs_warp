"""
Pong - SoA Megakernel Architecture using Core ECS

Demonstrates the core ECS pattern for game simulation:
- ComponentType defines array metadata
- Archetype groups components into entity types
- World manages archetypes and provides launch() helper
- Systems as @wp.func composed into megakernels
- Reset kernels with world_id mask expansion

Coordinate System:
    Physics uses normalized coordinates [-1, 1] for optimal FP precision.
    Rendering uses tile-based coordinates (pixels).
    CoordinateMapper transforms between the two spaces.
"""

from dataclasses import dataclass
from typing import Optional, List
import random
import numpy as np
import warp as wp

from core import World, Archetype, ComponentType, AssetLibrary, CoordinateSpace, CoordinateMapper
from renderer import OpenGLRenderer, TileConfig


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class PongConfig:
    """
    Configuration for Pong simulation.

    Physics parameters use normalized coordinates [-1, 1].
    This provides optimal FP precision for simulation.
    Rendering coordinates are derived from tile dimensions.
    """
    num_worlds: int = 64
    balls_per_world: int = 1
    paddles_per_world: int = 2

    # Arena dimensions (normalized, typically [-1, 1] x [-aspect, aspect])
    # Aspect ratio matches typical screen (4:3)
    arena_half_w: float = 1.0  # X in [-1, 1]
    arena_half_h: float = 0.75  # Y in [-0.75, 0.75] (4:3 aspect)

    # Paddle settings (normalized)
    paddle_x: float = 0.9  # Distance from center (was 180/200)
    paddle_width: float = 0.05  # (was 10/200)
    paddle_half_height: float = 0.15  # (was 30/200)
    paddle_speed: float = 2.0  # units per second - fast enough to react

    # Ball settings (normalized)
    ball_radius: float = 0.04  # (was 8/200)
    ball_speed_min: float = 0.4  # Slower for human playability
    ball_speed_max: float = 0.7  # Slower for human playability

    # Game settings
    win_score: int = 5
    dt: float = 1.0 / 60.0

    # Rendering settings (pixels)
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
    # Constants
    dt: float,
):
    """Move balls and bounce off top/bottom walls (physics space only)."""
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

    # Store physics state (no transform - done separately)
    ball_pos_x[tid] = new_pos[0]
    ball_pos_y[tid] = bounce[0]
    ball_vel_y[tid] = bounce[1]


# =============================================================================
# Megakernel: Paddle Physics
# =============================================================================

@wp.kernel
def paddle_physics_kernel(
    # Paddle components (SoA)
    paddle_pos_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    paddle_world_id: wp.array(dtype=int),
    # Arena components (per-world)
    arena_half_h: wp.array(dtype=float),
    # Constants
    dt: float,
):
    """Move paddles and clamp to bounds (physics space only)."""
    tid = wp.tid()
    wid = paddle_world_id[tid]

    # Load components
    py = paddle_pos_y[tid]
    vel = paddle_vel[tid]
    half_h = paddle_half_height[tid]
    arena_hh = arena_half_h[wid]

    # Move with clamping
    new_y = paddle_move_system(py, vel, half_h, arena_hh, dt)
    paddle_pos_y[tid] = new_y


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
    # Constants
    paddles_per_world: int,
):
    """Check ball-paddle collisions and bounce (physics space only)."""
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

    # Store physics state (no transform - done separately)
    ball_pos_x[tid] = bx
    ball_pos_y[tid] = by
    ball_vel_x[tid] = vx
    ball_vel_y[tid] = vy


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
):
    """Detect goals and deactivate balls (physics space only)."""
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
        ball_pos_y[tid] = -1000.0  # Off-screen in physics space
    # Ball passed right edge -> left player scored
    elif bx - r > hw:
        wp.atomic_add(arena_goal_left, wid, 1)
        wp.atomic_sub(arena_active_balls, wid, 1)
        ball_active[tid] = 0
        ball_pos_x[tid] = 0.0
        ball_pos_y[tid] = -1000.0  # Off-screen in physics space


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
    # Config values
    seed: int,
    balls_per_world: int,
    ball_radius_val: float,
    vel_min: float,
    vel_max: float,
):
    """Reset ball positions and velocities (physics space only)."""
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

    # Store physics state (no transform - done separately)
    ball_pos_x[tid] = px
    ball_pos_y[tid] = py
    ball_vel_x[tid] = vx
    ball_vel_y[tid] = vy
    ball_radius[tid] = ball_radius_val
    ball_active[tid] = 1
    ball_world_id[tid] = wid


@wp.kernel
def reset_paddles_kernel(
    mask: wp.array(dtype=wp.bool),
    # Paddle components (SoA)
    paddle_pos_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    # Config values
    paddles_per_world: int,
    paddle_half_height_val: float,
):
    """Reset paddle positions (physics space only)."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // paddles_per_world
    side = tid % paddles_per_world

    paddle_pos_y[tid] = 0.0
    paddle_vel[tid] = 0.0
    paddle_half_height[tid] = paddle_half_height_val
    paddle_side[tid] = side
    paddle_world_id[tid] = wid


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
# Transform Sync Kernels (Physics -> Render Space)
# =============================================================================

@wp.kernel
def sync_ball_transforms_kernel(
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
    # Coordinate mapping parameters
    phys_x_min: float, phys_x_max: float,
    phys_y_min: float, phys_y_max: float,
    render_x_min: float, render_x_max: float,
    render_y_min: float, render_y_max: float,
    inactive_y: float,
):
    """Transform ball positions from physics to render space."""
    tid = wp.tid()

    # Check active flag
    if ball_active[tid] == 0:
        transforms[tid] = wp.transform(
            wp.vec3(0.0, inactive_y, 0.0),
            wp.quat(0.0, 0.0, 0.0, 1.0)
        )
        return

    px = ball_pos_x[tid]
    py = ball_pos_y[tid]

    # Normalize to [0, 1] in physics space
    phys_w = phys_x_max - phys_x_min
    phys_h = phys_y_max - phys_y_min
    nx = (px - phys_x_min) / phys_w
    ny = (py - phys_y_min) / phys_h

    # Map to render space
    render_w = render_x_max - render_x_min
    render_h = render_y_max - render_y_min
    rx = nx * render_w + render_x_min
    ry = ny * render_h + render_y_min

    # Store as transform (physics X -> 3D X, physics Y -> 3D Z for top-down)
    transforms[tid] = wp.transform(
        wp.vec3(rx, 0.0, ry),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def sync_paddle_transforms_kernel(
    # Paddle components (SoA)
    paddle_pos_y: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    # Arena components (per-world)
    paddle_world_id: wp.array(dtype=int),
    arena_paddle_x: wp.array(dtype=float),
    # Transform output
    transforms: wp.array(dtype=wp.transform),
    transform_offset: int,
    # Coordinate mapping parameters
    phys_x_min: float, phys_x_max: float,
    phys_y_min: float, phys_y_max: float,
    render_x_min: float, render_x_max: float,
    render_y_min: float, render_y_max: float,
):
    """Transform paddle positions from physics to render space."""
    tid = wp.tid()
    wid = paddle_world_id[tid]
    side = paddle_side[tid]

    # Get paddle X position in physics space
    px_dist = arena_paddle_x[wid]
    px = -px_dist if side == 0 else px_dist
    py = paddle_pos_y[tid]

    # Normalize to [0, 1] in physics space
    phys_w = phys_x_max - phys_x_min
    phys_h = phys_y_max - phys_y_min
    nx = (px - phys_x_min) / phys_w
    ny = (py - phys_y_min) / phys_h

    # Map to render space
    render_w = render_x_max - render_x_min
    render_h = render_y_max - render_y_min
    rx = nx * render_w + render_x_min
    ry = ny * render_h + render_y_min

    # Store as transform
    transforms[transform_offset + tid] = wp.transform(
        wp.vec3(rx, 0.0, ry),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def sync_wall_transforms_kernel(
    wall_instance_ids: wp.array(dtype=int),
    wall_y_physics: wp.array(dtype=float),  # Y position in physics space
    transforms: wp.array(dtype=wp.transform),
    # Coordinate mapping parameters
    phys_y_min: float, phys_y_max: float,
    render_y_min: float, render_y_max: float,
):
    """Transform wall positions from physics to render space."""
    tid = wp.tid()
    iid = wall_instance_ids[tid]
    py = wall_y_physics[tid]

    # Normalize Y to [0, 1] in physics space
    phys_h = phys_y_max - phys_y_min
    ny = (py - phys_y_min) / phys_h

    # Map to render space
    render_h = render_y_max - render_y_min
    ry = ny * render_h + render_y_min

    # X stays at 0 (walls span full width)
    transforms[iid] = wp.transform(
        wp.vec3(0.0, 0.0, ry),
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

    Coordinate System:
    - Physics uses normalized coordinates from config (default [-1, 1])
    - Rendering uses tile-based coordinates (pixels)
    - CoordinateMapper transforms between spaces for rendering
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

        # Physics uses normalized coordinates from config
        # These are the values used in physics simulation
        self._arena_half_w = cfg.arena_half_w  # e.g., 1.0
        self._arena_half_h = cfg.arena_half_h  # e.g., 0.75
        self._paddle_x = cfg.paddle_x  # e.g., 0.9
        self._paddle_width = cfg.paddle_width
        self._paddle_half_height = cfg.paddle_half_height
        self._ball_radius = cfg.ball_radius
        self._ball_speed_min = cfg.ball_speed_min
        self._ball_speed_max = cfg.ball_speed_max
        self._paddle_speed = cfg.paddle_speed

        # Compute tile dimensions for rendering
        grid_cols = cfg.grid_cols
        grid_rows = cfg.grid_rows
        tile_width = cfg.screen_width // grid_cols
        tile_height = cfg.screen_height // grid_rows

        # Create coordinate spaces
        # Physics space: normalized coordinates from config
        self.physics_space = CoordinateSpace.centered(
            cfg.arena_half_w, cfg.arena_half_h
        )

        # Render space: preserves physics aspect ratio while fitting in tile
        # This ensures uniform scaling (no distortion)
        self.render_space = CoordinateSpace.from_physics_and_tile(
            self.physics_space, tile_width, tile_height, margin=0.9
        )

        # Create coordinate mapper for physics -> render transformation
        self.coord_mapper = CoordinateMapper(
            physics=self.physics_space,
            render=self.render_space,
        )

        # Store render-scaled sizes for asset creation
        self._render_ball_radius = self.coord_mapper.scale_physics_to_render(cfg.ball_radius)
        self._render_paddle_half_height = self.coord_mapper.scale_physics_to_render(cfg.paddle_half_height)
        self._render_paddle_width = self.coord_mapper.scale_physics_to_render(cfg.paddle_width)

        # Rendering
        self.renderer: Optional[OpenGLRenderer] = None
        self.assets: Optional[AssetLibrary] = None
        self._wall_instance_ids: List[tuple] = []
        self._wall_indices_gpu: Optional[wp.array] = None
        self._wall_y_physics_gpu: Optional[wp.array] = None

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

        # Register reset kernels - physics only, no transforms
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
                self.paddles_per_world,
                self._paddle_half_height,
            ],
            world_id_component="world_id",
        )

        # Register visual hook to sync transforms after reset
        self.add_visual_hook(self._sync_transforms_hook)

        # Run initial reset
        super().initialize()
        wp.synchronize()

    def _sync_transforms_hook(self, world_mask: wp.array) -> None:
        """Visual hook called after reset to sync transforms."""
        self.sync_transforms()

    def step(self, dt: float, actions: Optional[wp.array] = None) -> None:
        """
        Execute one simulation step using megakernels.

        Physics kernels update positions in normalized physics space.
        Transforms are synced separately for rendering.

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

        # Ball physics (move + wall bounce) - physics space only
        self.launch(ball_physics_kernel, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "active", "world_id"),
            self.arenas["half_h"],
            dt,
        ])

        # Paddle physics (move + clamp) - physics space only
        self.launch(paddle_physics_kernel, self.total_paddles, [
            *self.paddles.inputs("pos_y", "vel", "half_height", "world_id"),
            self.arenas["half_h"],
            dt,
        ])

        # Ball-paddle collision - physics space only
        self.launch(ball_paddle_collision_kernel, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "active", "world_id"),
            self.paddles["pos_y"],
            self.paddles["half_height"],
            self.arenas["paddle_x"],
            self.arenas["paddle_width"],
            self.paddles_per_world,
        ])

        # Goal detection - physics space only
        self.launch(goal_detection_kernel, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "radius", "active", "world_id"),
            self.arenas["half_w"],
            self.arenas["goal_left"],
            self.arenas["goal_right"],
            self.arenas["active_balls"],
        ])

        # Sync physics positions to render transforms
        self.sync_transforms()

    def sync_transforms(self) -> None:
        """
        Sync physics positions to render transforms.

        Transforms all entity positions from physics space to render space.
        Called after physics step and after reset.
        """
        phys = self.physics_space
        render = self.render_space

        # Sync ball transforms
        self.launch(sync_ball_transforms_kernel, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "active"),
            self.transforms,
            phys.x_min, phys.x_max, phys.y_min, phys.y_max,
            render.x_min, render.x_max, render.y_min, render.y_max,
            -1000.0,  # inactive_y
        ])

        # Sync paddle transforms
        self.launch(sync_paddle_transforms_kernel, self.total_paddles, [
            *self.paddles.inputs("pos_y", "side", "world_id"),
            self.arenas["paddle_x"],
            self.transforms,
            self.total_balls,  # transform_offset
            phys.x_min, phys.x_max, phys.y_min, phys.y_max,
            render.x_min, render.x_max, render.y_min, render.y_max,
        ])

        # Sync wall transforms (if initialized)
        if self._wall_indices_gpu is not None:
            self.launch(sync_wall_transforms_kernel, len(self._wall_instance_ids) * 2, [
                self._wall_indices_gpu,
                self._wall_y_physics_gpu,
                self.transforms,
                phys.y_min, phys.y_max,
                render.y_min, render.y_max,
            ])

        # Ensure all GPU operations complete before rendering reads transforms
        wp.synchronize()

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

        # Create asset library using RENDER-SCALED dimensions
        # Physics uses normalized coords, assets need render-space sizes
        self.assets = AssetLibrary()

        # Ball asset (render-scaled radius)
        ball_asset = self.assets.create_sphere("ball", radius=self._render_ball_radius)
        self.renderer.register_asset(ball_asset, color=(1.0, 1.0, 1.0))

        # Paddle asset (render-scaled size)
        paddle_extents = (self._render_paddle_width / 2, 10.0, self._render_paddle_half_height)
        paddle_asset = self.assets.create_box("paddle", extents=paddle_extents)
        self.renderer.register_asset(paddle_asset, color=(0.5, 0.5, 0.5))

        # Wall assets (render-scaled size)
        render_arena_half_w = self.render_space.half_width
        wall_half_w = render_arena_half_w + 10.0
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

        # Setup wall transform data (physics Y positions + indices for sync)
        self._setup_wall_transform_data()

        # Create score labels
        self.renderer.create_tile_labels(font_size=16, color=(255, 255, 255, 255))

        return self.renderer

    def _setup_wall_transform_data(self) -> None:
        """
        Setup wall transform data for sync_transforms.

        Walls are static - their physics Y positions don't change.
        We store indices and physics Y values for the sync kernel.
        """
        # Wall Y position in physics space (just outside arena)
        wall_y_physics = self._arena_half_h + 0.05  # Slightly outside in normalized space

        # Wall transform offset in main transforms array
        wall_offset = self.total_balls + self.total_paddles

        num_walls = len(self._wall_instance_ids) * 2
        wall_indices = np.zeros(num_walls, dtype=np.int32)
        wall_y = np.zeros(num_walls, dtype=np.float32)

        for i, (top_iid, bottom_iid) in enumerate(self._wall_instance_ids):
            # Use sequential indices relative to wall_offset
            wall_indices[i * 2] = wall_offset + i * 2
            wall_indices[i * 2 + 1] = wall_offset + i * 2 + 1
            wall_y[i * 2] = wall_y_physics       # Top wall
            wall_y[i * 2 + 1] = -wall_y_physics  # Bottom wall

        self._wall_indices_gpu = wp.array(wall_indices, dtype=int, device="cuda")
        self._wall_y_physics_gpu = wp.array(wall_y, dtype=float, device="cuda")

        # Sync wall transforms immediately
        self.sync_transforms()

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
