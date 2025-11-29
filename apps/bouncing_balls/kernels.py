"""
Bouncing Balls - Warp Kernels

GPU kernels for physics simulation.
Physics operates directly on the transforms array (shared with renderer).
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
def update_wall_transforms(
    instance_id: wp.array(dtype=int),
    local_x: wp.array(dtype=float),
    local_y: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    world_angle: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    scale: float,
    transforms: wp.array(dtype=wp.transform),
):
    """Compute wall transforms from local offsets + world rotation."""
    tid = wp.tid()
    iid = instance_id[tid]
    wid = world_id[tid]

    lx = local_x[tid]
    ly = local_y[tid]
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]
    angle = world_angle[wid]

    # Rotate local offset by world angle
    world_x = lx * cos_a - ly * sin_a
    world_y = lx * sin_a + ly * cos_a

    # Scale to render coordinates
    render_x = world_x * scale
    render_z = world_y * scale

    # Quaternion for Y-axis rotation (negative for visual)
    qw = wp.cos(-angle / 2.0)
    qy = wp.sin(-angle / 2.0)

    transforms[iid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, qy, 0.0, qw)
    )


@wp.kernel
def physics_step(
    instance_id: wp.array(dtype=int),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    scale: float,
    dt: float,
    transforms: wp.array(dtype=wp.transform),
):
    """Physics step with rotating box collision. Reads/writes transforms directly."""
    tid = wp.tid()
    iid = instance_id[tid]

    # Read current position from transform (render coords → physics coords)
    t = transforms[iid]
    pos = wp.transform_get_translation(t)
    px = pos[0] / scale  # render → physics
    py = pos[2] / scale  # Z in render = Y in physics

    vx = vel_x[tid]
    vy = vel_y[tid]
    r = radius[tid]
    wid = world_id[tid]

    # Update position
    px = px + vx * dt
    py = py + vy * dt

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

    # Write back velocity
    vel_x[tid] = vx
    vel_y[tid] = vy

    # Write position to transform (physics → render coords)
    transforms[iid] = wp.transform(
        wp.vec3(px * scale, 0.0, py * scale),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def pack_positions_3d(
    instance_id: wp.array(dtype=int),
    world_id: wp.array(dtype=int),
    scale: float,
    world_separation: float,
    transforms: wp.array(dtype=wp.transform),
    out_pos: wp.array(dtype=wp.vec3),
):
    """Pack positions from transforms into vec3 for HashGrid. Z separates worlds."""
    tid = wp.tid()
    iid = instance_id[tid]

    t = transforms[iid]
    pos = wp.transform_get_translation(t)

    # Convert render coords to physics coords for collision
    px = pos[0] / scale
    py = pos[2] / scale

    out_pos[tid] = wp.vec3(px, py, float(world_id[tid]) * world_separation)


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
