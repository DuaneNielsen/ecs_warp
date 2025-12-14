"""
Multi-Ball Pong with Ball-Ball Collisions

Demonstrates:
- New ECS core (functions-first design)
- World-level parallelism (multiple worlds)
- Self-entity systems (motion, wall bounce)
- Cross-entity interactions (ball-ball collision)
- Physics coords -> Render coords transform

Usage:
    uv run python scratch/multiball_pong.py
"""

import sys
from pathlib import Path
from typing import Optional

# Add project root for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
# Add scratch dir for local ecs_core
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
import warp as wp

from ecs_core import (
    ComponentType, Archetype, World,
    system, create_phase,
    physics_to_render, make_transform,
)
from renderer.opengl import OpenGLRenderer, TileConfig
from core import CoordinateSpace, AssetLibrary

wp.init()


# =============================================================================
# Archetypes
# =============================================================================

BALL = Archetype("ball", [
    ComponentType("pos_x", float),
    ComponentType("pos_y", float),
    ComponentType("vel_x", float),
    ComponentType("vel_y", float),
    ComponentType("radius", float),
    ComponentType("world_id", int),
])

PADDLE = Archetype("paddle", [
    ComponentType("pos_y", float),
    ComponentType("vel", float),
    ComponentType("half_height", float),
    ComponentType("side", int),  # 0=left, 1=right
    ComponentType("world_id", int),
])

ARENA = Archetype("arena", [
    ComponentType("half_w", float),
    ComponentType("half_h", float),
    ComponentType("paddle_x", float),
])


# =============================================================================
# Systems (Pure functions - self-entity only)
# =============================================================================

@system(BALL, returns=["pos_x", "pos_y"])
def ball_integrate(pos_x: float, pos_y: float, vel_x: float, vel_y: float, dt: float):
    """Move ball by velocity."""
    return pos_x + vel_x * dt, pos_y + vel_y * dt


@system(BALL, returns=["pos_y", "vel_y"])
def ball_wall_bounce(pos_y: float, vel_y: float, radius: float, half_h: float):
    """Bounce off top/bottom walls."""
    new_y = pos_y
    new_vy = vel_y
    if pos_y - radius < -half_h:
        new_y = -half_h + radius
        if vel_y < 0.0:
            new_vy = -vel_y
    elif pos_y + radius > half_h:
        new_y = half_h - radius
        if vel_y > 0.0:
            new_vy = -vel_y
    return new_y, new_vy


@system(PADDLE, returns="pos_y")
def paddle_move(pos_y: float, vel: float, half_height: float, arena_half_h: float, dt: float):
    """Move paddle and clamp to arena bounds."""
    new_y = pos_y + vel * dt
    max_y = arena_half_h - half_height
    if new_y < -max_y:
        new_y = -max_y
    elif new_y > max_y:
        new_y = max_y
    return new_y


# =============================================================================
# Kernels - Motion Phase (fusable systems)
# =============================================================================

@wp.kernel
def ball_motion_kernel(
    # Ball components
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # Arena (read-only)
    arena_half_h: wp.array(dtype=float),
    # Params
    dt: float,
):
    """Ball motion phase: integrate + wall bounce (fused)."""
    tid = wp.tid()
    wid = world_id[tid]

    # Read
    px0 = pos_x[tid]
    py0 = pos_y[tid]
    vx = vel_x[tid]
    vy0 = vel_y[tid]
    r = radius[tid]
    hh = arena_half_h[wid]

    # System 1: Integrate
    px1, py1 = ball_integrate(px0, py0, vx, vy0, dt)

    # System 2: Wall bounce
    py2, vy1 = ball_wall_bounce(py1, vy0, r, hh)

    # Write
    pos_x[tid] = px1
    pos_y[tid] = py2
    vel_y[tid] = vy1


@wp.kernel
def paddle_motion_kernel(
    pos_y: wp.array(dtype=float),
    vel: wp.array(dtype=float),
    half_height: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    arena_half_h: wp.array(dtype=float),
    dt: float,
):
    """Paddle motion phase."""
    tid = wp.tid()
    wid = world_id[tid]
    pos_y[tid] = paddle_move(pos_y[tid], vel[tid], half_height[tid], arena_half_h[wid], dt)


# =============================================================================
# Kernels - Ball-Ball Collision (cross-entity interaction)
# =============================================================================

@wp.func
def circle_circle_collision(
    ax: float, ay: float, ar: float,
    bx: float, by: float, br: float,
) -> int:
    """Check if two circles overlap. Returns 1 if collision."""
    dx = bx - ax
    dy = by - ay
    dist_sq = dx * dx + dy * dy
    min_dist = ar + br
    if dist_sq < min_dist * min_dist and dist_sq > 0.0:
        return 1
    return 0


@wp.func
def resolve_ball_ball(
    ax: float, ay: float, avx: float, avy: float, ar: float,
    bx: float, by: float, bvx: float, bvy: float, br: float,
) -> wp.vec4:
    """
    Resolve elastic collision between two balls.
    Returns vec4(new_vx, new_vy, push_x, push_y) for ball A.
    push_x/push_y is the position correction to separate balls.
    """
    dx = bx - ax
    dy = by - ay
    dist_sq = dx * dx + dy * dy
    dist = wp.sqrt(dist_sq)

    if dist < 0.0001:
        # Balls exactly overlapping - push apart in random direction
        return wp.vec4(avx, avy, -0.01, 0.0)

    # Normal from A to B
    nx = dx / dist
    ny = dy / dist

    # Calculate overlap
    min_dist = ar + br
    overlap = min_dist - dist

    # Position correction: push A away from B by half the overlap
    push_x = float(0.0)
    push_y = float(0.0)
    if overlap > 0.0:
        push_x = -nx * overlap * 0.5
        push_y = -ny * overlap * 0.5

    # Relative velocity
    dvx = avx - bvx
    dvy = avy - bvy

    # Relative velocity along normal
    dvn = dvx * nx + dvy * ny

    # Only change velocity if approaching
    if dvn > 0.0:
        return wp.vec4(avx, avy, push_x, push_y)

    # Elastic collision (equal mass)
    new_vx = avx - dvn * nx
    new_vy = avy - dvn * ny

    return wp.vec4(new_vx, new_vy, push_x, push_y)


# Max balls per world for loop unrolling
MAX_BALLS_PER_WORLD = 16


@wp.kernel
def ball_ball_collision_kernel(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # Output: new state (double buffer)
    new_pos_x: wp.array(dtype=float),
    new_pos_y: wp.array(dtype=float),
    new_vel_x: wp.array(dtype=float),
    new_vel_y: wp.array(dtype=float),
    # Config
    balls_per_world: int,
    total_balls: int,
):
    """
    Ball-ball collision detection and resolution.

    Uses double-buffering for both positions and velocities.
    This avoids race conditions when multiple balls collide.
    """
    tid = wp.tid()
    wid = world_id[tid]

    # This ball's state
    ax = pos_x[tid]
    ay = pos_y[tid]
    avx = vel_x[tid]
    avy = vel_y[tid]
    ar = radius[tid]

    # Start with current state
    result_x = ax
    result_y = ay
    result_vx = avx
    result_vy = avy

    # Check collision with all other balls in same world
    world_start = wid * balls_per_world

    # Static loop with runtime bounds check
    for i in range(MAX_BALLS_PER_WORLD):
        if i >= balls_per_world:
            break
        other = world_start + i
        if other == tid or other >= total_balls:
            continue

        bx = pos_x[other]
        by = pos_y[other]
        br = radius[other]

        if circle_circle_collision(ax, ay, ar, bx, by, br) == 1:
            bvx = vel_x[other]
            bvy = vel_y[other]
            result = resolve_ball_ball(ax, ay, result_vx, result_vy, ar, bx, by, bvx, bvy, br)
            result_vx = result[0]
            result_vy = result[1]
            result_x = result_x + result[2]  # Add position correction
            result_y = result_y + result[3]

    # Write to double buffer
    new_pos_x[tid] = result_x
    new_pos_y[tid] = result_y
    new_vel_x[tid] = result_vx
    new_vel_y[tid] = result_vy


@wp.kernel
def copy_ball_state_kernel(
    src_pos_x: wp.array(dtype=float),
    src_pos_y: wp.array(dtype=float),
    src_vel_x: wp.array(dtype=float),
    src_vel_y: wp.array(dtype=float),
    dst_pos_x: wp.array(dtype=float),
    dst_pos_y: wp.array(dtype=float),
    dst_vel_x: wp.array(dtype=float),
    dst_vel_y: wp.array(dtype=float),
):
    """Copy ball state from double buffer back to main arrays."""
    tid = wp.tid()
    dst_pos_x[tid] = src_pos_x[tid]
    dst_pos_y[tid] = src_pos_y[tid]
    dst_vel_x[tid] = src_vel_x[tid]
    dst_vel_y[tid] = src_vel_y[tid]


# =============================================================================
# Kernels - Ball-Paddle Collision
# =============================================================================

@wp.kernel
def ball_paddle_collision_kernel(
    # Ball
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    # Paddle
    paddle_pos_y: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    # Arena
    arena_paddle_x: wp.array(dtype=float),
    # Config
    paddles_per_world: int,
    paddle_width: float,
):
    """Ball-paddle collision (ball owns the collision)."""
    tid = wp.tid()
    wid = ball_world_id[tid]

    px, py = ball_pos_x[tid], ball_pos_y[tid]
    vx, vy = ball_vel_x[tid], ball_vel_y[tid]
    r = ball_radius[tid]
    paddle_x = arena_paddle_x[wid]

    # Check both paddles
    for side in range(2):
        paddle_idx = wid * paddles_per_world + side
        paddle_y = paddle_pos_y[paddle_idx]
        paddle_hh = paddle_half_height[paddle_idx]

        # Paddle x position
        if side == 0:
            pad_x = -paddle_x  # Left paddle
        else:
            pad_x = paddle_x   # Right paddle

        # Check vertical overlap
        if py + r >= paddle_y - paddle_hh and py - r <= paddle_y + paddle_hh:
            # Check horizontal collision
            if side == 0 and px - r <= pad_x + paddle_width / 2.0 and vx < 0.0:
                # Hit left paddle
                ball_pos_x[tid] = pad_x + paddle_width / 2.0 + r
                # Angle based on hit position
                hit_pos = (py - paddle_y) / paddle_hh
                speed = wp.sqrt(vx * vx + vy * vy)
                ball_vel_x[tid] = speed * wp.cos(hit_pos * 0.5)
                ball_vel_y[tid] = speed * wp.sin(hit_pos * 0.5) + vy * 0.3

            elif side == 1 and px + r >= pad_x - paddle_width / 2.0 and vx > 0.0:
                # Hit right paddle
                ball_pos_x[tid] = pad_x - paddle_width / 2.0 - r
                hit_pos = (py - paddle_y) / paddle_hh
                speed = wp.sqrt(vx * vx + vy * vy)
                ball_vel_x[tid] = -speed * wp.cos(hit_pos * 0.5)
                ball_vel_y[tid] = speed * wp.sin(hit_pos * 0.5) + vy * 0.3


# =============================================================================
# Kernels - Goal Detection & Reset
# =============================================================================

@wp.kernel
def goal_reset_kernel(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    arena_half_w: wp.array(dtype=float),
    seed: int,
    ball_radius: float,
    speed_min: float,
    speed_max: float,
):
    """Check for goals and reset balls that scored."""
    tid = wp.tid()
    wid = world_id[tid]
    half_w = arena_half_w[wid]
    r = radius[tid]

    # Check if ball passed goal
    if pos_x[tid] + r < -half_w or pos_x[tid] - r > half_w:
        # Reset ball
        rng = wp.rand_init(seed, tid)
        pos_x[tid] = (wp.randf(rng) - 0.5) * 0.2
        pos_y[tid] = (wp.randf(rng) - 0.5) * 0.2

        speed = wp.randf(rng) * (speed_max - speed_min) + speed_min
        angle = (wp.randf(rng) - 0.5) * 1.0
        if wp.randf(rng) < 0.5:
            angle = angle + 3.14159

        vel_x[tid] = speed * wp.cos(angle)
        vel_y[tid] = speed * wp.sin(angle)
        radius[tid] = ball_radius


# =============================================================================
# Kernels - Transform Sync (physics -> render)
# =============================================================================

@wp.kernel
def sync_ball_transforms_kernel(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
    # Physics bounds
    phys_min_x: float, phys_max_x: float,
    phys_min_y: float, phys_max_y: float,
    # Render bounds
    render_min_x: float, render_max_x: float,
    render_min_y: float, render_max_y: float,
):
    tid = wp.tid()
    rpos = physics_to_render(
        pos_x[tid], pos_y[tid],
        phys_min_x, phys_max_x, phys_min_y, phys_max_y,
        render_min_x, render_max_x, render_min_y, render_max_y,
    )
    transforms[tid] = make_transform(rpos[0], 0.0, rpos[1])


@wp.kernel
def sync_paddle_transforms_kernel(
    pos_y: wp.array(dtype=float),
    side: wp.array(dtype=int),
    world_id: wp.array(dtype=int),
    paddle_x: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
    transform_offset: int,
    phys_min_x: float, phys_max_x: float,
    phys_min_y: float, phys_max_y: float,
    render_min_x: float, render_max_x: float,
    render_min_y: float, render_max_y: float,
):
    tid = wp.tid()
    wid = world_id[tid]
    base_x = paddle_x[wid]
    px = base_x
    if side[tid] == 0:
        px = -base_x
    rpos = physics_to_render(
        px, pos_y[tid],
        phys_min_x, phys_max_x, phys_min_y, phys_max_y,
        render_min_x, render_max_x, render_min_y, render_max_y,
    )
    transforms[transform_offset + tid] = make_transform(rpos[0], 0.0, rpos[1])


# =============================================================================
# Kernels - Initialization
# =============================================================================

@wp.kernel
def init_balls_kernel(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    balls_per_world: int,
    ball_radius: float,
    speed_min: float,
    speed_max: float,
    seed: int,
):
    tid = wp.tid()
    wid = tid // balls_per_world

    rng = wp.rand_init(seed, tid)

    # Spread balls in center area
    pos_x[tid] = (wp.randf(rng) - 0.5) * 0.4
    pos_y[tid] = (wp.randf(rng) - 0.5) * 0.4

    # Random velocity
    speed = wp.randf(rng) * (speed_max - speed_min) + speed_min
    angle = wp.randf(rng) * 6.28318
    vel_x[tid] = speed * wp.cos(angle)
    vel_y[tid] = speed * wp.sin(angle)

    radius[tid] = ball_radius
    world_id[tid] = wid


@wp.kernel
def init_paddles_kernel(
    pos_y: wp.array(dtype=float),
    vel: wp.array(dtype=float),
    half_height: wp.array(dtype=float),
    side: wp.array(dtype=int),
    world_id: wp.array(dtype=int),
    paddles_per_world: int,
    paddle_half_height: float,
):
    tid = wp.tid()
    wid = tid // paddles_per_world

    pos_y[tid] = 0.0
    vel[tid] = 0.0
    half_height[tid] = paddle_half_height
    side[tid] = tid % paddles_per_world
    world_id[tid] = wid


@wp.kernel
def init_arena_kernel(
    half_w: wp.array(dtype=float),
    half_h: wp.array(dtype=float),
    paddle_x: wp.array(dtype=float),
    arena_half_w: float,
    arena_half_h: float,
    arena_paddle_x: float,
):
    wid = wp.tid()
    half_w[wid] = arena_half_w
    half_h[wid] = arena_half_h
    paddle_x[wid] = arena_paddle_x


# =============================================================================
# Player Input
# =============================================================================

@wp.kernel
def apply_player_input_kernel(
    paddle_vel: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    player_action: wp.array(dtype=float),  # shape (num_worlds,)
):
    """Apply player input to left paddles (side=0)."""
    tid = wp.tid()
    if paddle_side[tid] == 0:
        wid = paddle_world_id[tid]
        paddle_vel[tid] = player_action[wid]


# =============================================================================
# AI Paddle Control
# =============================================================================

@wp.kernel
def ai_paddle_kernel(
    paddle_pos_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    balls_per_world: int,
    paddle_speed: float,
    total_balls: int,
):
    """AI tracks nearest ball."""
    tid = wp.tid()
    wid = paddle_world_id[tid]
    py = paddle_pos_y[tid]

    # Find nearest ball
    nearest_y = float(0.0)
    nearest_dist = float(1e10)

    world_start = wid * balls_per_world
    # Static loop with runtime bounds check
    for i in range(MAX_BALLS_PER_WORLD):
        if i >= balls_per_world:
            break
        ball_idx = world_start + i
        if ball_idx >= total_balls:
            break
        by = ball_pos_y[ball_idx]
        dist = wp.abs(by - py)
        if dist < nearest_dist:
            nearest_dist = dist
            nearest_y = by

    # Move toward ball
    diff = nearest_y - py
    if diff > 0.01:
        paddle_vel[tid] = paddle_speed
    elif diff < -0.01:
        paddle_vel[tid] = -paddle_speed
    else:
        paddle_vel[tid] = 0.0


# =============================================================================
# Simulation
# =============================================================================

class MultiballPong:
    """Multi-ball Pong simulation with ball-ball collisions."""

    def __init__(
        self,
        num_worlds: int = 16,
        balls_per_world: int = 4,
        paddles_per_world: int = 2,
    ):
        self.num_worlds = num_worlds
        self.balls_per_world = balls_per_world
        self.paddles_per_world = paddles_per_world

        # Totals
        self.total_balls = num_worlds * balls_per_world
        self.total_paddles = num_worlds * paddles_per_world

        # Physics config (normalized coords)
        self.arena_half_w = 1.0
        self.arena_half_h = 0.75
        self.paddle_x = 0.9
        self.paddle_width = 0.05
        self.paddle_half_height = 0.12
        self.paddle_speed = 1.5
        self.ball_radius = 0.03
        self.ball_speed_min = 0.3
        self.ball_speed_max = 0.6

        # Create world
        self.world = World(num_worlds, device="cuda")

        # Register archetypes
        self.balls = self.world.register(BALL, self.total_balls)
        self.paddles = self.world.register(PADDLE, self.total_paddles)
        self.arenas = self.world.register(ARENA, num_worlds)

        # Double buffer for ball-ball collision (positions + velocities)
        self.new_pos_x = wp.zeros(self.total_balls, dtype=float, device="cuda")
        self.new_pos_y = wp.zeros(self.total_balls, dtype=float, device="cuda")
        self.new_vel_x = wp.zeros(self.total_balls, dtype=float, device="cuda")
        self.new_vel_y = wp.zeros(self.total_balls, dtype=float, device="cuda")

        # Coordinate spaces
        self.physics_space = CoordinateSpace.centered(self.arena_half_w, self.arena_half_h)

        # Rendering (setup later)
        self.renderer = None
        self.render_space = None
        self.seed = 42

    def initialize(self):
        """Initialize all entities."""
        # Initialize arenas
        self.world.launch(init_arena_kernel, self.num_worlds, [
            self.arenas["half_w"],
            self.arenas["half_h"],
            self.arenas["paddle_x"],
            self.arena_half_w,
            self.arena_half_h,
            self.paddle_x,
        ])

        # Initialize balls
        self.world.launch(init_balls_kernel, self.total_balls, [
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.balls["vel_x"],
            self.balls["vel_y"],
            self.balls["radius"],
            self.balls["world_id"],
            self.balls_per_world,
            self.ball_radius,
            self.ball_speed_min,
            self.ball_speed_max,
            self.seed,
        ])

        # Initialize paddles
        self.world.launch(init_paddles_kernel, self.total_paddles, [
            self.paddles["pos_y"],
            self.paddles["vel"],
            self.paddles["half_height"],
            self.paddles["side"],
            self.paddles["world_id"],
            self.paddles_per_world,
            self.paddle_half_height,
        ])

        wp.synchronize()

    def step(self, dt: float, player_actions: Optional[wp.array] = None):
        """Execute one simulation step.

        Args:
            dt: Time step
            player_actions: Optional array of shape (num_worlds,) with player paddle velocities.
                           If provided, controls left paddles (side=0). AI controls right paddles.
        """
        # Phase 1a: AI paddle control (controls all paddles by default)
        self.world.launch(ai_paddle_kernel, self.total_paddles, [
            self.paddles["pos_y"],
            self.paddles["vel"],
            self.paddles["side"],
            self.paddles["world_id"],
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.balls["world_id"],
            self.balls_per_world,
            self.paddle_speed,
            self.total_balls,
        ])

        # Phase 1b: Apply player input (overwrites left paddle velocity)
        if player_actions is not None:
            self.world.launch(apply_player_input_kernel, self.total_paddles, [
                self.paddles["vel"],
                self.paddles["side"],
                self.paddles["world_id"],
                player_actions,
            ])

        # Phase 2: Ball motion (integrate + wall bounce) - FUSED
        self.world.launch(ball_motion_kernel, self.total_balls, [
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.balls["vel_x"],
            self.balls["vel_y"],
            self.balls["radius"],
            self.balls["world_id"],
            self.arenas["half_h"],
            dt,
        ])

        # Phase 3: Paddle motion
        self.world.launch(paddle_motion_kernel, self.total_paddles, [
            self.paddles["pos_y"],
            self.paddles["vel"],
            self.paddles["half_height"],
            self.paddles["world_id"],
            self.arenas["half_h"],
            dt,
        ])

        # Phase 4: Ball-ball collision (cross-entity, double buffered)
        self.world.launch(ball_ball_collision_kernel, self.total_balls, [
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.balls["vel_x"],
            self.balls["vel_y"],
            self.balls["radius"],
            self.balls["world_id"],
            self.new_pos_x,
            self.new_pos_y,
            self.new_vel_x,
            self.new_vel_y,
            self.balls_per_world,
            self.total_balls,
        ])

        # Copy new state back (positions + velocities)
        self.world.launch(copy_ball_state_kernel, self.total_balls, [
            self.new_pos_x,
            self.new_pos_y,
            self.new_vel_x,
            self.new_vel_y,
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.balls["vel_x"],
            self.balls["vel_y"],
        ])

        # Phase 5: Ball-paddle collision
        self.world.launch(ball_paddle_collision_kernel, self.total_balls, [
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.balls["vel_x"],
            self.balls["vel_y"],
            self.balls["radius"],
            self.balls["world_id"],
            self.paddles["pos_y"],
            self.paddles["half_height"],
            self.arenas["paddle_x"],
            self.paddles_per_world,
            self.paddle_width,
        ])

        # Phase 6: Goal detection & reset
        self.seed += 1
        self.world.launch(goal_reset_kernel, self.total_balls, [
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.balls["vel_x"],
            self.balls["vel_y"],
            self.balls["radius"],
            self.balls["world_id"],
            self.arenas["half_w"],
            self.seed,
            self.ball_radius,
            self.ball_speed_min,
            self.ball_speed_max,
        ])

    def setup_renderer(self):
        """Setup visualization."""
        # Grid layout
        grid_cols = int(np.ceil(np.sqrt(self.num_worlds)))
        grid_rows = int(np.ceil(self.num_worlds / grid_cols))
        tile_width = 240
        tile_height = 180

        self.render_space = CoordinateSpace.from_physics_and_tile(
            self.physics_space, tile_width, tile_height, margin=0.9
        )

        tile_config = TileConfig(
            num_tiles=self.num_worlds,
            tile_width=tile_width,
            tile_height=tile_height,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
            draw_borders=True,
        )

        self.renderer = OpenGLRenderer(
            width=tile_width * grid_cols,
            height=tile_height * grid_rows,
            title=f"Multi-Ball Pong ({self.num_worlds} worlds, {self.balls_per_world} balls each)",
            tile_config=tile_config,
        )

        # Create assets
        assets = AssetLibrary()

        # Scale for rendering
        scale = (self.render_space.half_width / self.physics_space.half_width)
        render_ball_radius = self.ball_radius * scale
        render_paddle_hh = self.paddle_half_height * scale
        render_paddle_w = self.paddle_width * scale

        ball_asset = assets.create_sphere("ball", radius=render_ball_radius)
        paddle_asset = assets.create_box("paddle", extents=(render_paddle_w/2, 10, render_paddle_hh))

        self.renderer.register_asset(ball_asset, color=(1.0, 1.0, 1.0))
        self.renderer.register_asset(paddle_asset, color=(0.5, 0.5, 0.5))

        # Create instances
        for i in range(self.total_balls):
            wid = i // self.balls_per_world
            self.renderer.create_instances(ball_asset.id, count=1, tile_id=wid)

        paddle_colors = [(1.0, 0.3, 0.3), (0.3, 1.0, 0.3)]
        for i in range(self.total_paddles):
            wid = i // self.paddles_per_world
            side = i % self.paddles_per_world
            self.renderer.create_instances(
                paddle_asset.id, count=1, tile_id=wid,
                colors=[paddle_colors[side]]
            )

        self.renderer.finalize()

        # Allocate transforms
        total_transforms = self.total_balls + self.total_paddles
        self.world.allocate_transforms(total_transforms)

    def sync_transforms(self):
        """Sync physics positions to render transforms."""
        if self.renderer is None:
            return

        phys = self.physics_space
        render = self.render_space

        # Balls
        self.world.launch(sync_ball_transforms_kernel, self.total_balls, [
            self.balls["pos_x"],
            self.balls["pos_y"],
            self.world.transforms,
            phys.x_min, phys.x_max, phys.y_min, phys.y_max,
            render.x_min, render.x_max, render.y_min, render.y_max,
        ])

        # Paddles
        self.world.launch(sync_paddle_transforms_kernel, self.total_paddles, [
            self.paddles["pos_y"],
            self.paddles["side"],
            self.paddles["world_id"],
            self.arenas["paddle_x"],
            self.world.transforms,
            self.total_balls,  # offset
            phys.x_min, phys.x_max, phys.y_min, phys.y_max,
            render.x_min, render.x_max, render.y_min, render.y_max,
        ])

        wp.synchronize()

    def render(self, time: float):
        """Render current state."""
        if self.renderer:
            self.renderer.render(time, self.world.transforms)

    def is_running(self) -> bool:
        if self.renderer:
            return self.renderer.is_running()
        return True


# =============================================================================
# Main
# =============================================================================

def run_demo():
    """Run in demo mode with AI controlling all paddles."""
    import time

    sim = MultiballPong(
        num_worlds=16,
        balls_per_world=4,
        paddles_per_world=2,
    )

    sim.initialize()
    sim.setup_renderer()
    sim.sync_transforms()

    print("=" * 50)
    print("Multi-Ball Pong - Demo Mode")
    print("=" * 50)
    print(f"Worlds: {sim.num_worlds}")
    print(f"Balls per world: {sim.balls_per_world}")
    print("All paddles AI-controlled.")
    print("Close window to exit.")
    print("=" * 50)

    dt = 1.0 / 60.0
    frame_time = 0.0

    while sim.is_running():
        start = time.perf_counter()
        sim.step(dt)
        sim.sync_transforms()
        sim.render(frame_time)
        frame_time += dt
        elapsed = time.perf_counter() - start
        if elapsed < dt:
            time.sleep(dt - elapsed)


def run_human():
    """Run in human play mode with keyboard controls."""
    import time
    from pyglet.window import key

    # Single world for human play
    sim = MultiballPong(
        num_worlds=1,
        balls_per_world=4,
        paddles_per_world=2,
    )

    sim.initialize()
    sim.setup_renderer()
    sim.sync_transforms()

    # Get keyboard state from renderer window
    window = sim.renderer._renderer.window
    keys = key.KeyStateHandler()
    window.push_handlers(keys)

    # Player action buffer
    player_action = wp.zeros(1, dtype=float, device="cuda")
    paddle_speed = sim.paddle_speed

    print("=" * 50)
    print("Multi-Ball Pong - Human Play")
    print("=" * 50)
    print(f"Balls: {sim.balls_per_world}")
    print()
    print("Controls:")
    print("  W / UP    - Move paddle up")
    print("  S / DOWN  - Move paddle down")
    print()
    print("You control the RED paddle on the left.")
    print("AI controls the GREEN paddle on the right.")
    print("Close window to exit.")
    print("=" * 50)

    dt = 1.0 / 60.0
    frame_time = 0.0

    while sim.is_running():
        start = time.perf_counter()

        # Read keyboard input
        vel = 0.0
        if keys[key.W] or keys[key.UP]:
            vel = paddle_speed
        elif keys[key.S] or keys[key.DOWN]:
            vel = -paddle_speed

        # Update action buffer
        player_action.fill_(vel)

        # Step with player input
        sim.step(dt, player_action)
        sim.sync_transforms()
        sim.render(frame_time)

        frame_time += dt
        elapsed = time.perf_counter() - start
        if elapsed < dt:
            time.sleep(dt - elapsed)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Multi-Ball Pong")
    parser.add_argument("--demo", action="store_true", help="Demo mode (AI vs AI)")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    else:
        run_human()


if __name__ == "__main__":
    main()
