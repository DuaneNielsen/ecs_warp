"""
Pong - Warp Kernels

GPU kernels for Pong physics simulation.

Key kernels:
- ball_physics: Move balls, bounce off top/bottom walls
- paddle_physics: Move paddles, clamp to bounds
- ball_paddle_collision: Bounce balls off paddles
- check_goals: Detect scoring, set goal flags
- reset_*: Reset state for new episodes
"""

import warp as wp


# =============================================================================
# Physics Kernels
# =============================================================================


@wp.kernel
def ball_physics(
    # Ball state
    ball_x: wp.array(dtype=float),
    ball_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    ball_instance_id: wp.array(dtype=int),
    # World bounds
    arena_half_h: wp.array(dtype=float),
    # Transforms (position storage)
    transforms: wp.array(dtype=wp.transform),
    dt: float,
):
    """
    Move balls and bounce off top/bottom walls.

    Left/right edges are goals, handled by check_goals kernel.
    Inactive balls are skipped.
    """
    tid = wp.tid()

    # Skip inactive balls
    if ball_active[tid] == 0:
        return

    iid = ball_instance_id[tid]
    wid = ball_world_id[tid]

    # Read position from component
    px = ball_x[tid]
    py = ball_y[tid]

    vx = ball_vel_x[tid]
    vy = ball_vel_y[tid]
    r = ball_radius[tid]
    hh = arena_half_h[wid]

    # Update position
    px = px + vx * dt
    py = py + vy * dt

    # Bounce off top/bottom walls
    if py - r < -hh:
        py = -hh + r
        vy = -vy
    elif py + r > hh:
        py = hh - r
        vy = -vy

    # Write back position to component and transform
    ball_x[tid] = px
    ball_y[tid] = py
    ball_vel_y[tid] = vy
    transforms[iid] = wp.transform(
        wp.vec3(px, 0.0, py),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def paddle_physics(
    # Paddle state
    paddle_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    paddle_instance_id: wp.array(dtype=int),
    # World data
    arena_half_h: wp.array(dtype=float),
    paddle_x: wp.array(dtype=float),
    # Transforms
    transforms: wp.array(dtype=wp.transform),
    dt: float,
):
    """Move paddles based on velocity, clamp to arena bounds."""
    tid = wp.tid()
    iid = paddle_instance_id[tid]
    wid = paddle_world_id[tid]

    y = paddle_y[tid]
    vel = paddle_vel[tid]
    half_h = paddle_half_height[tid]
    side = paddle_side[tid]

    hh = arena_half_h[wid]
    px_dist = paddle_x[wid]

    # Update position
    y = y + vel * dt

    # Clamp to bounds
    max_y = hh - half_h
    if y < -max_y:
        y = -max_y
    elif y > max_y:
        y = max_y

    paddle_y[tid] = y

    # Compute X position based on side
    px = -px_dist if side == 0 else px_dist

    # Write transform
    transforms[iid] = wp.transform(
        wp.vec3(px, 0.0, y),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def ball_paddle_collision(
    # Ball state
    ball_x: wp.array(dtype=float),
    ball_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    ball_instance_id: wp.array(dtype=int),
    # Paddle state (2 per world: left=0, right=1)
    paddle_y: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    # World data
    paddle_x: wp.array(dtype=float),
    paddle_width: wp.array(dtype=float),
    # Transforms
    transforms: wp.array(dtype=wp.transform),
    paddles_per_world: int,
):
    """
    Check ball-paddle collisions and bounce.

    Uses dot product for reflection with angle based on hit position.
    Inactive balls are skipped.
    """
    tid = wp.tid()

    # Skip inactive balls
    if ball_active[tid] == 0:
        return

    iid = ball_instance_id[tid]
    wid = ball_world_id[tid]

    # Read ball position from component
    bx = ball_x[tid]
    by = ball_y[tid]

    vx = ball_vel_x[tid]
    vy = ball_vel_y[tid]
    r = ball_radius[tid]

    px_dist = paddle_x[wid]
    pw = paddle_width[wid]

    # Check collision with each paddle
    for side in range(2):
        paddle_idx = wid * paddles_per_world + side
        py = paddle_y[paddle_idx]
        phh = paddle_half_height[paddle_idx]

        # Paddle X position
        paddle_px = -px_dist if side == 0 else px_dist

        # Check if ball is in paddle's Y range
        if by + r >= py - phh and by - r <= py + phh:
            # Check X collision
            if side == 0:  # Left paddle
                paddle_right = paddle_px + pw / 2.0
                if bx - r <= paddle_right and bx + r >= paddle_px - pw / 2.0 and vx < 0.0:
                    # Bounce off left paddle
                    bx = paddle_right + r

                    # Add angle based on where ball hits paddle
                    hit_pos = (by - py) / phh  # -1 to 1
                    angle_factor = hit_pos * 0.5  # Max 30 degree deflection

                    speed = wp.sqrt(vx * vx + vy * vy)
                    vx = speed * wp.cos(angle_factor)
                    vy = speed * wp.sin(angle_factor) + vy * 0.5

            else:  # Right paddle
                paddle_left = paddle_px - pw / 2.0
                if bx + r >= paddle_left and bx - r <= paddle_px + pw / 2.0 and vx > 0.0:
                    # Bounce off right paddle
                    bx = paddle_left - r

                    # Add angle based on where ball hits paddle
                    hit_pos = (by - py) / phh
                    angle_factor = hit_pos * 0.5

                    speed = wp.sqrt(vx * vx + vy * vy)
                    vx = -speed * wp.cos(angle_factor)
                    vy = speed * wp.sin(angle_factor) + vy * 0.5

    # Write back to component and transform
    ball_x[tid] = bx
    ball_y[tid] = by
    ball_vel_x[tid] = vx
    ball_vel_y[tid] = vy
    transforms[iid] = wp.transform(
        wp.vec3(bx, 0.0, by),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def check_goals(
    # Ball state
    ball_x: wp.array(dtype=float),
    ball_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    ball_instance_id: wp.array(dtype=int),
    # World data
    arena_half_w: wp.array(dtype=float),
    goal_scored_left: wp.array(dtype=int),
    goal_scored_right: wp.array(dtype=int),
    active_balls: wp.array(dtype=int),
    # Transforms
    transforms: wp.array(dtype=wp.transform),
):
    """
    Check if ball has passed a paddle (goal scored).

    When a ball exits, it is deactivated and moved off-screen.
    Sets goal flags and decrements active ball count.
    """
    tid = wp.tid()

    # Skip already inactive balls
    if ball_active[tid] == 0:
        return

    iid = ball_instance_id[tid]
    wid = ball_world_id[tid]

    bx = ball_x[tid]
    r = ball_radius[tid]
    hw = arena_half_w[wid]

    # Ball passed left edge -> right player scored, deactivate ball
    if bx + r < -hw:
        wp.atomic_add(goal_scored_right, wid, 1)
        wp.atomic_sub(active_balls, wid, 1)
        ball_active[tid] = 0
        # Move ball off-screen so it doesn't render
        ball_x[tid] = 0.0
        ball_y[tid] = -1000.0
        transforms[iid] = wp.transform(
            wp.vec3(0.0, -1000.0, 0.0),
            wp.quat(0.0, 0.0, 0.0, 1.0)
        )

    # Ball passed right edge -> left player scored, deactivate ball
    elif bx - r > hw:
        wp.atomic_add(goal_scored_left, wid, 1)
        wp.atomic_sub(active_balls, wid, 1)
        ball_active[tid] = 0
        # Move ball off-screen so it doesn't render
        ball_x[tid] = 0.0
        ball_y[tid] = -1000.0
        transforms[iid] = wp.transform(
            wp.vec3(0.0, -1000.0, 0.0),
            wp.quat(0.0, 0.0, 0.0, 1.0)
        )


@wp.kernel
def apply_paddle_actions(
    actions: wp.array(dtype=float),  # Shape: (num_worlds * 2,) - velocity per paddle
    paddle_vel: wp.array(dtype=float),
    paddle_world_id: wp.array(dtype=int),
    paddle_side: wp.array(dtype=int),
    paddles_per_world: int,
):
    """Apply action velocities to paddles (both players)."""
    tid = wp.tid()
    wid = paddle_world_id[tid]
    side = paddle_side[tid]

    # Action index: world * 2 + side
    action_idx = wid * paddles_per_world + side
    paddle_vel[tid] = actions[action_idx]


@wp.kernel
def apply_player1_actions(
    actions: wp.array(dtype=float),  # Shape: (num_worlds,) - velocity for left paddle only
    paddle_vel: wp.array(dtype=float),
    paddle_world_id: wp.array(dtype=int),
    paddle_side: wp.array(dtype=int),
):
    """Apply action velocities to player 1 paddles (side == 0, left side)."""
    tid = wp.tid()

    # Only apply to left paddles (side == 0, player 1)
    side = paddle_side[tid]
    if side != 0:
        return

    wid = paddle_world_id[tid]
    paddle_vel[tid] = actions[wid]


# =============================================================================
# Reset Kernels
# =============================================================================


@wp.kernel
def reset_balls(
    mask: wp.array(dtype=wp.bool),
    seed: int,
    balls_per_world: int,
    ball_radius_val: float,
    vel_min: float,
    vel_max: float,
    arena_half_w: wp.array(dtype=float),
    arena_half_h: wp.array(dtype=float),
    # Outputs
    ball_x: wp.array(dtype=float),
    ball_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    ball_instance_id: wp.array(dtype=int),
    transforms: wp.array(dtype=wp.transform),
):
    """Reset ball positions, velocities, and set active."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // balls_per_world
    ball_idx = tid % balls_per_world

    rng = wp.rand_init(seed, tid)

    hh = arena_half_h[wid]

    # Spawn radius = quarter of arena height
    spawn_radius = hh * 0.25

    # Random position in circle using rejection sampling
    # Generate normal-ish distribution by averaging uniform samples
    px = 0.0
    py = 0.0
    for _ in range(3):
        px = px + (wp.randf(rng) - 0.5)
        py = py + (wp.randf(rng) - 0.5)
    px = px / 1.5  # Normalize to roughly [-1, 1]
    py = py / 1.5

    # Clamp to circle
    dist = wp.sqrt(px * px + py * py)
    if dist > 1.0:
        px = px / dist
        py = py / dist

    # Scale to spawn radius
    px = px * spawn_radius
    py = py * spawn_radius

    # Random speed
    vel_range = vel_max - vel_min
    speed = wp.randf(rng) * vel_range + vel_min

    # Random angle with horizontal bias
    # Use normal-ish distribution centered at 0 (horizontal)
    angle = 0.0
    for _ in range(3):
        angle = angle + (wp.randf(rng) - 0.5)
    angle = angle * 0.7  # Scale to roughly +/- 1 radian (60 degrees)

    # Randomly go left or right
    if wp.randf(rng) < 0.5:
        angle = angle + 3.14159

    vx = speed * wp.cos(angle)
    vy = speed * wp.sin(angle)

    # Write outputs
    ball_x[tid] = px
    ball_y[tid] = py
    ball_vel_x[tid] = vx
    ball_vel_y[tid] = vy
    ball_radius[tid] = ball_radius_val
    ball_active[tid] = 1  # Ball is active on reset
    ball_world_id[tid] = wid
    ball_instance_id[tid] = tid

    transforms[tid] = wp.transform(
        wp.vec3(px, 0.0, py),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def reset_paddles(
    mask: wp.array(dtype=wp.bool),
    paddles_per_world: int,
    paddle_half_height_val: float,
    paddle_x: wp.array(dtype=float),
    # Outputs
    paddle_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_half_height: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    paddle_instance_id: wp.array(dtype=int),  # Read existing, don't overwrite
    transforms: wp.array(dtype=wp.transform),
):
    """Reset paddle positions to center."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // paddles_per_world
    side = tid % paddles_per_world

    px_dist = paddle_x[wid]
    px = -px_dist if side == 0 else px_dist

    # Write outputs (instance_id is preserved from initial setup)
    paddle_y[tid] = 0.0
    paddle_vel[tid] = 0.0
    paddle_half_height[tid] = paddle_half_height_val
    paddle_side[tid] = side
    paddle_world_id[tid] = wid
    # Don't overwrite paddle_instance_id - it was set correctly during renderer setup

    iid = paddle_instance_id[tid]
    transforms[iid] = wp.transform(
        wp.vec3(px, 0.0, 0.0),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def reset_world_data(
    mask: wp.array(dtype=wp.bool),
    arena_half_w_val: float,
    arena_half_h_val: float,
    paddle_x_val: float,
    paddle_width_val: float,
    balls_per_world: int,
    # Outputs
    arena_half_w: wp.array(dtype=float),
    arena_half_h: wp.array(dtype=float),
    paddle_x: wp.array(dtype=float),
    paddle_width: wp.array(dtype=float),
    score_left: wp.array(dtype=int),
    score_right: wp.array(dtype=int),
    goal_scored_left: wp.array(dtype=int),
    goal_scored_right: wp.array(dtype=int),
    active_balls: wp.array(dtype=int),
):
    """Reset per-world data."""
    wid = wp.tid()
    if not mask[wid]:
        return

    arena_half_w[wid] = arena_half_w_val
    arena_half_h[wid] = arena_half_h_val
    paddle_x[wid] = paddle_x_val
    paddle_width[wid] = paddle_width_val
    score_left[wid] = 0
    score_right[wid] = 0
    goal_scored_left[wid] = 0
    goal_scored_right[wid] = 0
    active_balls[wid] = balls_per_world  # All balls active on reset


@wp.kernel
def clear_goal_flags(
    mask: wp.array(dtype=wp.bool),
    goal_scored_left: wp.array(dtype=int),
    goal_scored_right: wp.array(dtype=int),
):
    """Clear goal flags after processing rewards."""
    wid = wp.tid()
    if not mask[wid]:
        return
    goal_scored_left[wid] = 0
    goal_scored_right[wid] = 0


@wp.kernel
def update_scores(
    goal_scored_left: wp.array(dtype=int),
    goal_scored_right: wp.array(dtype=int),
    score_left: wp.array(dtype=int),
    score_right: wp.array(dtype=int),
):
    """Add goal counts to scores."""
    wid = wp.tid()
    score_left[wid] = score_left[wid] + goal_scored_left[wid]
    score_right[wid] = score_right[wid] + goal_scored_right[wid]


@wp.kernel
def compute_rewards(
    goal_scored_left: wp.array(dtype=int),
    goal_scored_right: wp.array(dtype=int),
    reward_left: wp.array(dtype=float),
    reward_right: wp.array(dtype=float),
):
    """Compute per-player rewards from goal flags."""
    wid = wp.tid()
    # Left player scores when ball passes right
    reward_left[wid] = float(goal_scored_left[wid]) - float(goal_scored_right[wid])
    # Right player scores when ball passes left (opposite)
    reward_right[wid] = float(goal_scored_right[wid]) - float(goal_scored_left[wid])


@wp.kernel
def check_done(
    active_balls: wp.array(dtype=int),
    done: wp.array(dtype=wp.bool),
):
    """Check if game is over (all balls are gone)."""
    wid = wp.tid()
    done[wid] = active_balls[wid] <= 0


# =============================================================================
# Observation Normalization Kernels
# =============================================================================


@wp.kernel
def normalize_ball_obs(
    ball_x: wp.array(dtype=float),
    ball_y: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    arena_half_w: wp.array(dtype=float),
    arena_half_h: wp.array(dtype=float),
    # Outputs (normalized to 0..1)
    ball_x_norm: wp.array(dtype=float),
    ball_y_norm: wp.array(dtype=float),
):
    """Normalize ball positions to [0, 1] range (clamped)."""
    tid = wp.tid()
    wid = ball_world_id[tid]
    hw = arena_half_w[wid]
    hh = arena_half_h[wid]

    # Map from [-half, half] to [0, 1] and clamp to handle out-of-bounds balls
    x_norm = (ball_x[tid] + hw) / (2.0 * hw)
    y_norm = (ball_y[tid] + hh) / (2.0 * hh)
    ball_x_norm[tid] = wp.clamp(x_norm, 0.0, 1.0)
    ball_y_norm[tid] = wp.clamp(y_norm, 0.0, 1.0)


@wp.kernel
def normalize_paddle_obs(
    paddle_y: wp.array(dtype=float),
    paddle_world_id: wp.array(dtype=int),
    arena_half_h: wp.array(dtype=float),
    # Output (normalized to 0..1)
    paddle_y_norm: wp.array(dtype=float),
):
    """Normalize paddle Y position to [0, 1] range (clamped)."""
    tid = wp.tid()
    wid = paddle_world_id[tid]
    hh = arena_half_h[wid]

    # Map from [-half_h, half_h] to [0, 1] and clamp
    y_norm = (paddle_y[tid] + hh) / (2.0 * hh)
    paddle_y_norm[tid] = wp.clamp(y_norm, 0.0, 1.0)


# =============================================================================
# AI Kernels
# =============================================================================


@wp.kernel
def ai_track_nearest_ball(
    # Paddle state (for right paddles only, side == 1)
    paddle_y: wp.array(dtype=float),
    paddle_vel: wp.array(dtype=float),
    paddle_side: wp.array(dtype=int),
    paddle_world_id: wp.array(dtype=int),
    # Ball state
    ball_active: wp.array(dtype=int),
    ball_world_id: wp.array(dtype=int),
    ball_instance_id: wp.array(dtype=int),
    # Transforms (for ball positions)
    transforms: wp.array(dtype=wp.transform),
    # World data
    paddle_x: wp.array(dtype=float),
    # Config
    balls_per_world: int,
    paddle_speed: float,
):
    """
    AI paddle tracking: move AI paddle (side=1, right side) toward nearest ball.

    For each AI paddle, find the nearest active ball in its world
    and set velocity to move toward the ball's Y position.
    """
    tid = wp.tid()

    # Only process AI paddles (side == 1, right side)
    side = paddle_side[tid]
    if side != 1:
        return

    wid = paddle_world_id[tid]
    py = paddle_y[tid]
    # Side 1 is at +paddle_x in world coordinates
    px_dist = paddle_x[wid]

    # Find nearest active ball in this world
    # Use float/int() to declare mutable variables for dynamic loop
    nearest_dist = float(1e10)
    nearest_ball_y = float(0.0)
    found_ball = int(0)

    # Ball indices for this world: [wid * balls_per_world, (wid + 1) * balls_per_world)
    start_idx = wid * balls_per_world
    end_idx = start_idx + balls_per_world

    for ball_idx in range(start_idx, end_idx):
        if ball_active[ball_idx] == 0:
            continue

        iid = ball_instance_id[ball_idx]
        t = transforms[iid]
        pos = wp.transform_get_translation(t)
        bx = pos[0]
        by = pos[2]  # Z in 3D = Y in 2D

        # Distance from AI paddle X position to ball
        dist = wp.abs(px_dist - bx)

        if dist < nearest_dist:
            nearest_dist = dist
            nearest_ball_y = by
            found_ball = 1

    # Set velocity to track the nearest ball
    if found_ball == 1:
        diff = nearest_ball_y - py

        # Move toward ball at paddle speed, proportional to distance
        if diff > 0.0:
            paddle_vel[tid] = wp.min(diff * 5.0, paddle_speed)
        elif diff < 0.0:
            paddle_vel[tid] = wp.max(diff * 5.0, -paddle_speed)
        else:
            paddle_vel[tid] = 0.0
    else:
        # No active balls, stay still
        paddle_vel[tid] = 0.0
