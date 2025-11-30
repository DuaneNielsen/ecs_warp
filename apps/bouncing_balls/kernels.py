"""
Bouncing Balls - Warp Kernels

GPU kernels for physics simulation.
Physics operates directly on the transforms array (shared with renderer).
All coordinates are in physics units (no scale conversion).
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

    # Quaternion for Y-axis rotation (negative for visual)
    qw = wp.cos(-angle / 2.0)
    qy = wp.sin(-angle / 2.0)

    transforms[iid] = wp.transform(
        wp.vec3(world_x, 0.0, world_y),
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
    dt: float,
    transforms: wp.array(dtype=wp.transform),
):
    """Physics step with rotating box collision. Reads/writes transforms directly."""
    tid = wp.tid()
    iid = instance_id[tid]

    # Read current position from transform
    t = transforms[iid]
    pos = wp.transform_get_translation(t)
    px = pos[0]  # X in 3D = X in 2D
    py = pos[2]  # Z in 3D = Y in 2D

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

    # Write position to transform
    transforms[iid] = wp.transform(
        wp.vec3(px, 0.0, py),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def pack_positions_3d(
    instance_id: wp.array(dtype=int),
    world_id: wp.array(dtype=int),
    world_separation: float,
    transforms: wp.array(dtype=wp.transform),
    out_pos: wp.array(dtype=wp.vec3),
):
    """Pack positions from transforms into vec3 for HashGrid. Z separates worlds."""
    tid = wp.tid()
    iid = instance_id[tid]

    t = transforms[iid]
    pos = wp.transform_get_translation(t)

    # X,Z from transform (Y is up)
    px = pos[0]
    py = pos[2]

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


# =============================================================================
# Reset/Initialization Kernels
# =============================================================================


@wp.kernel
def expand_world_mask(
    world_mask: wp.array(dtype=wp.bool),
    entities_per_world: int,
    entity_mask: wp.array(dtype=wp.bool),
):
    """Expand a per-world mask to a per-entity mask."""
    tid = wp.tid()
    wid = tid // entities_per_world
    entity_mask[tid] = world_mask[wid]


@wp.kernel
def reset_world_angles(
    mask: wp.array(dtype=wp.bool),
    world_angle: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
):
    """Reset world rotation angles to zero (keeps box sizes intact)."""
    wid = wp.tid()
    if not mask[wid]:
        return
    world_angle[wid] = 0.0
    world_cos[wid] = 1.0
    world_sin[wid] = 0.0


@wp.kernel
def reset_wall_geometry(
    mask: wp.array(dtype=wp.bool),
    wall_thickness: float,
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_angle: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    instance_id: wp.array(dtype=int),  # Read-only
    # Output arrays
    local_offset_x: wp.array(dtype=float),
    local_offset_y: wp.array(dtype=float),
    extent_w: wp.array(dtype=float),
    extent_h: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
):
    """Reset wall geometry for new box sizes, preserving instance_id mapping."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // 4
    wall_idx = tid % 4
    iid = instance_id[tid]

    hw = world_half_w[wid]
    hh = world_half_h[wid]

    # Compute box dimensions
    box_w = (hw + wall_thickness) * 2.0
    box_h = (hh + wall_thickness) * 2.0
    outer_half_w = box_w / 2.0
    outer_half_h = box_h / 2.0

    # Local offset and extent based on wall position
    lx = float(0.0)
    ly = float(0.0)
    ew = float(0.0)
    eh = float(0.0)

    if wall_idx == 0:  # Bottom
        lx = 0.0
        ly = -outer_half_h + wall_thickness / 2.0
        ew = box_w
        eh = wall_thickness
    elif wall_idx == 1:  # Top
        lx = 0.0
        ly = outer_half_h - wall_thickness / 2.0
        ew = box_w
        eh = wall_thickness
    elif wall_idx == 2:  # Left
        lx = -outer_half_w + wall_thickness / 2.0
        ly = 0.0
        ew = wall_thickness
        eh = box_h
    else:  # Right
        lx = outer_half_w - wall_thickness / 2.0
        ly = 0.0
        ew = wall_thickness
        eh = box_h

    # Write geometry
    local_offset_x[tid] = lx
    local_offset_y[tid] = ly
    extent_w[tid] = ew
    extent_h[tid] = eh

    # Compute transform (rotated by world angle)
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]
    angle = world_angle[wid]

    world_x = lx * cos_a - ly * sin_a
    world_y = lx * sin_a + ly * cos_a

    qw = wp.cos(-angle / 2.0)
    qy = wp.sin(-angle / 2.0)

    transforms[iid] = wp.transform(
        wp.vec3(world_x, 0.0, world_y),
        wp.quat(0.0, qy, 0.0, qw)
    )


@wp.kernel
def reset_ball_state(
    mask: wp.array(dtype=wp.bool),
    seed: int,
    balls_per_world: int,
    num_radii: int,
    radii: wp.array(dtype=float),
    vel_min: float,
    vel_max: float,
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    instance_id: wp.array(dtype=int),  # Read-only, use for transform index
    # Output arrays
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
):
    """Reset ball positions/velocities without changing instance_id mapping."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // balls_per_world
    iid = instance_id[tid]  # Use existing instance_id

    rng = wp.rand_init(seed, tid)

    # Random radius
    r_idx = wp.randi(rng) % num_radii
    r = radii[r_idx]

    # World bounds
    hw = world_half_w[wid]
    hh = world_half_h[wid]

    # Random position within bounds
    margin_w = hw - r
    margin_h = hh - r
    px = wp.randf(rng) * 2.0 * margin_w - margin_w
    py = wp.randf(rng) * 2.0 * margin_h - margin_h

    # Random velocity
    vel_range = vel_max - vel_min
    vx = wp.randf(rng) * vel_range + vel_min
    vy = wp.randf(rng) * vel_range + vel_min

    # Write outputs
    vel_x[tid] = vx
    vel_y[tid] = vy
    radius[tid] = r

    # Write transform using correct instance_id
    transforms[iid] = wp.transform(
        wp.vec3(px, 0.0, py),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def reset_balls(
    mask: wp.array(dtype=wp.bool),
    seed: int,
    balls_per_world: int,
    num_radii: int,
    radii: wp.array(dtype=float),
    vel_min: float,
    vel_max: float,
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    # Output arrays
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    instance_id: wp.array(dtype=int),
    transforms: wp.array(dtype=wp.transform),
):
    """Reset ball entities on GPU. Only resets where mask[tid] == True."""
    tid = wp.tid()
    if not mask[tid]:
        return

    # Compute world ID from thread index
    wid = tid // balls_per_world

    # Initialize RNG for this thread
    rng = wp.rand_init(seed, tid)

    # Random radius from choices
    r_idx = wp.randi(rng) % num_radii
    r = radii[r_idx]

    # World bounds
    hw = world_half_w[wid]
    hh = world_half_h[wid]

    # Random position within bounds (accounting for radius)
    margin_w = hw - r
    margin_h = hh - r
    px = wp.randf(rng) * 2.0 * margin_w - margin_w
    py = wp.randf(rng) * 2.0 * margin_h - margin_h

    # Random velocity
    vel_range = vel_max - vel_min
    vx = wp.randf(rng) * vel_range + vel_min
    vy = wp.randf(rng) * vel_range + vel_min

    # Write outputs
    vel_x[tid] = vx
    vel_y[tid] = vy
    radius[tid] = r
    world_id[tid] = wid
    instance_id[tid] = tid  # For headless, instance_id = tid

    # Write transform
    transforms[tid] = wp.transform(
        wp.vec3(px, 0.0, py),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def reset_walls(
    mask: wp.array(dtype=wp.bool),
    wall_thickness: float,
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    # Output arrays
    local_offset_x: wp.array(dtype=float),
    local_offset_y: wp.array(dtype=float),
    extent_w: wp.array(dtype=float),
    extent_h: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    instance_id: wp.array(dtype=int),
    num_balls: int,  # Offset for instance IDs
):
    """Reset wall entities on GPU. 4 walls per world."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // 4
    wall_idx = tid % 4  # 0=bottom, 1=top, 2=left, 3=right

    hw = world_half_w[wid]
    hh = world_half_h[wid]

    # Compute box dimensions
    box_w = (hw + wall_thickness) * 2.0
    box_h = (hh + wall_thickness) * 2.0
    outer_half_w = box_w / 2.0
    outer_half_h = box_h / 2.0

    # Local offset and extent based on wall position
    lx = float(0.0)
    ly = float(0.0)
    ew = float(0.0)
    eh = float(0.0)

    if wall_idx == 0:  # Bottom
        lx = 0.0
        ly = -outer_half_h + wall_thickness / 2.0
        ew = box_w
        eh = wall_thickness
    elif wall_idx == 1:  # Top
        lx = 0.0
        ly = outer_half_h - wall_thickness / 2.0
        ew = box_w
        eh = wall_thickness
    elif wall_idx == 2:  # Left
        lx = -outer_half_w + wall_thickness / 2.0
        ly = 0.0
        ew = wall_thickness
        eh = box_h
    else:  # Right
        lx = outer_half_w - wall_thickness / 2.0
        ly = 0.0
        ew = wall_thickness
        eh = box_h

    # Write outputs
    local_offset_x[tid] = lx
    local_offset_y[tid] = ly
    extent_w[tid] = ew
    extent_h[tid] = eh
    world_id[tid] = wid
    instance_id[tid] = num_balls + tid  # Walls come after balls


@wp.kernel
def reset_world_data(
    mask: wp.array(dtype=wp.bool),
    seed: int,
    tile_width: float,
    tile_height: float,
    wall_thickness: float,
    scale_min: float,
    scale_max: float,
    rot_speed_min: float,
    rot_speed_max: float,
    # Output arrays
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_angle: wp.array(dtype=float),
    world_rot_speed: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
):
    """Reset per-world data on GPU."""
    wid = wp.tid()
    if not mask[wid]:
        return

    rng = wp.rand_init(seed, wid)

    # Random scale
    scale_range = scale_max - scale_min
    scale_x = wp.randf(rng) * scale_range + scale_min
    scale_y = wp.randf(rng) * scale_range + scale_min

    box_w = tile_width * scale_x
    box_h = tile_height * scale_y

    inner_half_w = (box_w - 2.0 * wall_thickness) / 2.0
    inner_half_h = (box_h - 2.0 * wall_thickness) / 2.0

    # Random rotation speed (positive or negative)
    rot_range = rot_speed_max - rot_speed_min
    rot_speed = wp.randf(rng) * rot_range + rot_speed_min
    if wp.randf(rng) < 0.5:
        rot_speed = -rot_speed

    # Write outputs
    world_half_w[wid] = inner_half_w
    world_half_h[wid] = inner_half_h
    world_angle[wid] = 0.0
    world_rot_speed[wid] = rot_speed
    world_cos[wid] = 1.0
    world_sin[wid] = 0.0
