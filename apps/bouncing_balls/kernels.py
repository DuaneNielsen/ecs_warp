"""
Bouncing Balls - Warp Kernels

GPU kernels for physics simulation.
"""

import warp as wp


@wp.kernel
def update_rotation(
    world_angle: wp.array(dtype=float),
    world_rot_speed: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """Update per-world rotation angles and trig values."""
    wid = wp.tid()
    angle = world_angle[wid] + world_rot_speed[wid] * dt
    world_angle[wid] = angle
    world_cos[wid] = wp.cos(angle)
    world_sin[wid] = wp.sin(angle)


@wp.kernel
def physics_step(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """Physics step with rotating box collision in local coordinates."""
    tid = wp.tid()

    vx = vel_x[tid]
    vy = vel_y[tid]
    r = radius[tid]
    wid = world_id[tid]

    px = pos_x[tid] + vx * dt
    py = pos_y[tid] + vy * dt

    hw = world_half_w[wid]
    hh = world_half_h[wid]
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]

    # Transform to box-aligned space
    local_x = px * cos_a + py * sin_a
    local_y = -px * sin_a + py * cos_a
    local_vx = vx * cos_a + vy * sin_a
    local_vy = -vx * sin_a + vy * cos_a

    # Collision in axis-aligned space
    if local_x - r < -hw:
        local_x = -hw + r
        local_vx = -local_vx
    elif local_x + r > hw:
        local_x = hw - r
        local_vx = -local_vx

    if local_y - r < -hh:
        local_y = -hh + r
        local_vy = -local_vy
    elif local_y + r > hh:
        local_y = hh - r
        local_vy = -local_vy

    # Transform back to world space
    px = local_x * cos_a - local_y * sin_a
    py = local_x * sin_a + local_y * cos_a
    vx = local_vx * cos_a - local_vy * sin_a
    vy = local_vx * sin_a + local_vy * cos_a

    pos_x[tid] = px
    pos_y[tid] = py
    vel_x[tid] = vx
    vel_y[tid] = vy


@wp.kernel
def pack_positions_3d(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    out_pos: wp.array(dtype=wp.vec3),
    world_separation: float,
):
    """Pack 2D positions into vec3 for HashGrid. Z separates worlds."""
    tid = wp.tid()
    out_pos[tid] = wp.vec3(pos_x[tid], pos_y[tid], float(world_id[tid]) * world_separation)


@wp.kernel
def ball_collision(
    grid: wp.uint64,
    positions: wp.array(dtype=wp.vec3),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    spring_k: float,
    damping: float,
    query_radius: float,
    dt: float,
):
    """Apply spring repulsion between overlapping balls."""
    tid = wp.tid()

    pos = positions[tid]
    r1 = radius[tid]
    wid1 = world_id[tid]
    vx1 = vel_x[tid]
    vy1 = vel_y[tid]

    dvx = float(0.0)
    dvy = float(0.0)

    query = wp.hash_grid_query(grid, pos, query_radius)
    index = int(0)

    while wp.hash_grid_query_next(query, index):
        if index != tid:
            wid2 = world_id[index]
            if wid1 == wid2:
                other_pos = positions[index]
                r2 = radius[index]

                dx = pos[0] - other_pos[0]
                dy = pos[1] - other_pos[1]
                dist_sq = dx * dx + dy * dy
                min_dist = r1 + r2

                if dist_sq < min_dist * min_dist and dist_sq > 0.0:
                    dist = wp.sqrt(dist_sq)
                    overlap = min_dist - dist

                    nx = dx / dist
                    ny = dy / dist

                    force = spring_k * overlap

                    vx2 = vel_x[index]
                    vy2 = vel_y[index]
                    rel_vn = (vx1 - vx2) * nx + (vy1 - vy2) * ny

                    if rel_vn < 0.0:
                        force = force - damping * rel_vn * spring_k * 0.1

                    dvx = dvx + nx * force * dt * 0.5
                    dvy = dvy + ny * force * dt * 0.5

    vel_x[tid] = vx1 + dvx
    vel_y[tid] = vy1 + dvy


@wp.kernel
def compute_wall_transforms(
    world_angle: wp.array(dtype=float),
    wall_local_x: wp.array(dtype=float),
    wall_local_y: wp.array(dtype=float),
    wall_world_id: wp.array(dtype=int),
    scale: float,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Compute wall transforms in local space."""
    tid = wp.tid()
    wid = wall_world_id[tid]

    angle = world_angle[wid]
    local_x = wall_local_x[tid]
    local_y = wall_local_y[tid]

    cos_a = wp.cos(angle)
    sin_a = wp.sin(angle)
    rotated_x = local_x * cos_a - local_y * sin_a
    rotated_y = local_x * sin_a + local_y * cos_a

    render_x = rotated_x * scale
    render_z = rotated_y * scale

    qw = wp.cos(-angle / 2.0)
    qy = wp.sin(-angle / 2.0)

    out_transforms[tid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, qy, 0.0, qw)
    )


@wp.kernel
def compute_ball_transforms(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    scale: float,
    offset: int,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Compute ball transforms in local space."""
    tid = wp.tid()
    render_x = pos_x[tid] * scale
    render_z = pos_y[tid] * scale

    out_transforms[offset + tid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )
