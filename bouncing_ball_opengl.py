#!/usr/bin/env python
"""
Warp + OpenGL demo - 64 worlds (8x8) with GPU physics and zero-copy rendering.

Physics uses LOCAL coordinates per world (0 to box_width, 0 to box_height).
Boxes rotate around their centers with proper collision physics.
Rendering transforms local -> global on GPU.
"""

import random
import numpy as np
import warp as wp
import warp.render

wp.init()

# Config
WIDTH = 1920
HEIGHT = 1080
NUM_WORLDS = 64
GRID_COLS = 8
GRID_ROWS = 8
TILE_WIDTH = WIDTH / GRID_COLS    # 240
TILE_HEIGHT = HEIGHT / GRID_ROWS  # 135
WALL_THICKNESS = 3.0
SCALE = 0.01  # 1 pixel = 0.01 world units

BALLS_PER_WORLD = 16
TOTAL_BALLS = NUM_WORLDS * BALLS_PER_WORLD
BALL_RADIUS_MIN = 4.0
BALL_RADIUS_MAX = 12.0

# Random scale factors for each world (0.4 to 0.9 of tile size)
WORLD_SCALE_MIN = 0.4
WORLD_SCALE_MAX = 0.9
world_scale_x = [random.uniform(WORLD_SCALE_MIN, WORLD_SCALE_MAX) for _ in range(NUM_WORLDS)]
world_scale_y = [random.uniform(WORLD_SCALE_MIN, WORLD_SCALE_MAX) for _ in range(NUM_WORLDS)]

# Per-world rotation speeds (radians/second)
ROTATION_SPEED_MIN = 0.3
ROTATION_SPEED_MAX = 1.5
world_rot_speed = [random.uniform(ROTATION_SPEED_MIN, ROTATION_SPEED_MAX) * random.choice([-1, 1])
                   for _ in range(NUM_WORLDS)]

# Benchmarking flag
RENDER_ENABLED = True
BENCHMARK_FRAMES = 1000


# =============================================================================
# Warp Kernels for GPU Physics (LOCAL COORDINATES + ROTATION)
# =============================================================================

@wp.kernel
def physics_step_rotating(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # Per-world LOCAL bounds (half-widths from center)
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    # Per-world rotation (precomputed cos/sin)
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """
    Physics with rotating boxes in LOCAL coordinates.
    Ball positions are in LOCAL space (centered at world center).
    Collision uses dot product to rotate ball into box-aligned space.
    """
    tid = wp.tid()

    # Load
    vx = vel_x[tid]
    vy = vel_y[tid]
    r = radius[tid]
    wid = world_id[tid]

    # Integrate in local space
    px = pos_x[tid] + vx * dt
    py = pos_y[tid] + vy * dt

    # Get per-world bounds and rotation
    hw = world_half_w[wid]
    hh = world_half_h[wid]
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]

    # Transform ball position to BOX-ALIGNED space (rotate by -angle)
    # This is the inverse rotation: rotate ball coords as if box is axis-aligned
    local_x = px * cos_a + py * sin_a
    local_y = -px * sin_a + py * cos_a

    # Also transform velocity to box-aligned space
    local_vx = vx * cos_a + vy * sin_a
    local_vy = -vx * sin_a + vy * cos_a

    # Collision in axis-aligned space (simple AABB)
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

    # Transform back to LOCAL world space (rotate by +angle)
    px = local_x * cos_a - local_y * sin_a
    py = local_x * sin_a + local_y * cos_a
    vx = local_vx * cos_a - local_vy * sin_a
    vy = local_vx * sin_a + local_vy * cos_a

    # Store
    pos_x[tid] = px
    pos_y[tid] = py
    vel_x[tid] = vx
    vel_y[tid] = vy


@wp.kernel
def local_to_global_render(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # Per-world center in global pixels
    world_center_x: wp.array(dtype=float),
    world_center_y: wp.array(dtype=float),
    scale: float,
    out_positions: wp.array(dtype=wp.vec3),
):
    """Transform LOCAL positions (centered at 0,0) to GLOBAL render positions."""
    tid = wp.tid()
    wid = world_id[tid]

    # Local position + world center = global position
    global_x = (pos_x[tid] + world_center_x[wid]) * scale
    global_z = -(pos_y[tid] + world_center_y[wid]) * scale

    out_positions[tid] = wp.vec3(global_x, 0.0, global_z)


@wp.kernel
def update_rotation(
    world_angle: wp.array(dtype=float),
    world_rot_speed: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """Update per-world rotation angles and precompute cos/sin."""
    wid = wp.tid()
    angle = world_angle[wid] + world_rot_speed[wid] * dt
    world_angle[wid] = angle
    world_cos[wid] = wp.cos(angle)
    world_sin[wid] = wp.sin(angle)


@wp.kernel
def compute_wall_transforms(
    world_center_x: wp.array(dtype=float),
    world_center_y: wp.array(dtype=float),
    world_angle: wp.array(dtype=float),
    wall_local_x: wp.array(dtype=float),
    wall_local_y: wp.array(dtype=float),
    scale: float,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Compute wall body transforms from world rotation."""
    wall_id = wp.tid()
    wid = wall_id // 4  # 4 walls per world

    # Get world center and rotation
    cx = world_center_x[wid]
    cy = world_center_y[wid]
    angle = world_angle[wid]

    # Get wall's local offset from world center
    local_x = wall_local_x[wall_id]
    local_y = wall_local_y[wall_id]

    # Rotate wall position around world center
    cos_a = wp.cos(angle)
    sin_a = wp.sin(angle)
    rotated_x = local_x * cos_a - local_y * sin_a
    rotated_y = local_x * sin_a + local_y * cos_a

    # Global position in render coords
    global_x = (cx + rotated_x) * scale
    global_z = -(cy + rotated_y) * scale

    # Rotation quaternion (around Y axis) - same angle as position rotation
    qw = wp.cos(angle / 2.0)
    qy = wp.sin(angle / 2.0)

    out_transforms[wall_id] = wp.transform(
        wp.vec3(global_x, 0.0, global_z),
        wp.quat(0.0, qy, 0.0, qw)
    )


# =============================================================================
# Create Renderer
# =============================================================================

renderer = warp.render.OpenGLRenderer(
    title="64 Worlds - Rotating Boxes",
    screen_width=WIDTH,
    screen_height=HEIGHT,
    vsync=False,
    draw_grid=False,
    draw_axis=False,
    show_info=True,
    background_color=(0.1, 0.1, 0.15),
)

# Camera to see all 64 worlds
center_x = (WIDTH / 2) * SCALE
center_z = -(HEIGHT / 2) * SCALE
camera_height = 15.0

renderer.camera_pos = (center_x, camera_height, center_z)
renderer.camera_front = (0.0, -0.9999, -0.0001)
renderer.camera_up = (0.0, 0.0001, -0.9999)

print(f"Camera pos: {renderer.camera_pos}")
print(f"{NUM_WORLDS} worlds ({GRID_COLS}x{GRID_ROWS}), {BALLS_PER_WORLD} balls each = {TOTAL_BALLS} total balls")
print("Physics: LOCAL coordinates + rotating boxes")


# =============================================================================
# Create Walls with Body Transforms
# =============================================================================

wall_color = (0.4, 0.4, 0.5)
NUM_WALLS = NUM_WORLDS * 4  # 4 walls per world

# Register bodies for each wall
wall_bodies = []
for i in range(NUM_WALLS):
    body_id = renderer.register_body(f"wall_body_{i}")
    wall_bodies.append(body_id)

# Per-world data for physics (LOCAL coordinates, centered at origin)
np_world_half_w = np.zeros(NUM_WORLDS, dtype=np.float32)   # Half-width
np_world_half_h = np.zeros(NUM_WORLDS, dtype=np.float32)   # Half-height
np_world_center_x = np.zeros(NUM_WORLDS, dtype=np.float32)  # Center X (global pixels)
np_world_center_y = np.zeros(NUM_WORLDS, dtype=np.float32)  # Center Y (global pixels)
np_world_angle = np.zeros(NUM_WORLDS, dtype=np.float32)     # Rotation angle
np_world_rot_speed = np.array(world_rot_speed, dtype=np.float32)

# Per-wall local offsets (from world center)
np_wall_local_x = np.zeros(NUM_WALLS, dtype=np.float32)
np_wall_local_y = np.zeros(NUM_WALLS, dtype=np.float32)

# Build wall data
wall_extents = []

for wid in range(NUM_WORLDS):
    col = wid % GRID_COLS
    row = wid // GRID_COLS

    # Tile center in global pixel coords
    tile_cx = (col + 0.5) * TILE_WIDTH
    tile_cy = (row + 0.5) * TILE_HEIGHT

    # Scaled box dimensions for this world
    box_w = TILE_WIDTH * world_scale_x[wid]
    box_h = TILE_HEIGHT * world_scale_y[wid]

    # Store world center and half-sizes (inner, accounting for wall thickness)
    inner_half_w = (box_w - 2 * WALL_THICKNESS) / 2
    inner_half_h = (box_h - 2 * WALL_THICKNESS) / 2
    np_world_half_w[wid] = inner_half_w
    np_world_half_h[wid] = inner_half_h
    np_world_center_x[wid] = tile_cx
    np_world_center_y[wid] = tile_cy

    # Half sizes for wall placement (from center)
    outer_half_w = box_w / 2
    outer_half_h = box_h / 2

    # 4 walls per world: bottom, top, left, right
    # Local offsets from world center
    wall_specs = [
        (0.0, -outer_half_h + WALL_THICKNESS/2, box_w, WALL_THICKNESS),  # bottom
        (0.0, outer_half_h - WALL_THICKNESS/2, box_w, WALL_THICKNESS),   # top
        (-outer_half_w + WALL_THICKNESS/2, 0.0, WALL_THICKNESS, box_h),  # left
        (outer_half_w - WALL_THICKNESS/2, 0.0, WALL_THICKNESS, box_h),   # right
    ]

    for i, (lx, ly, w, h) in enumerate(wall_specs):
        wall_idx = wid * 4 + i
        np_wall_local_x[wall_idx] = lx
        np_wall_local_y[wall_idx] = ly

        extents = (w * SCALE / 2, 0.1, h * SCALE / 2)
        wall_extents.append(extents)

# Create wall shapes (initial position at origin, body transform will position them)
renderer.begin_frame(0.0)
for i in range(NUM_WALLS):
    renderer.render_box(
        name=f"wall_{i}",
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        extents=wall_extents[i],
        color=wall_color,
        parent_body=f"wall_body_{i}",
    )
renderer.end_frame()

# Create GPU arrays
gpu_world_half_w = wp.array(np_world_half_w, dtype=float, device="cuda")
gpu_world_half_h = wp.array(np_world_half_h, dtype=float, device="cuda")
gpu_world_center_x = wp.array(np_world_center_x, dtype=float, device="cuda")
gpu_world_center_y = wp.array(np_world_center_y, dtype=float, device="cuda")
gpu_world_angle = wp.array(np_world_angle, dtype=float, device="cuda")
gpu_world_rot_speed = wp.array(np_world_rot_speed, dtype=float, device="cuda")
gpu_world_cos = wp.ones(NUM_WORLDS, dtype=float, device="cuda")  # cos(0) = 1
gpu_world_sin = wp.zeros(NUM_WORLDS, dtype=float, device="cuda")  # sin(0) = 0

gpu_wall_local_x = wp.array(np_wall_local_x, dtype=float, device="cuda")
gpu_wall_local_y = wp.array(np_wall_local_y, dtype=float, device="cuda")
body_transforms = wp.zeros(NUM_WALLS, dtype=wp.transform, device="cuda")


# =============================================================================
# Create Balls on GPU (LOCAL coordinates, centered at origin)
# =============================================================================

ball_pos_x = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_pos_y = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_vel_x = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_vel_y = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_radius = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_world_id = wp.zeros(TOTAL_BALLS, dtype=int, device="cuda")

# Initialize ball data in LOCAL coordinates (centered at 0,0)
np_pos_x = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_pos_y = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_vel_x = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_vel_y = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_radius = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_world_id = np.zeros(TOTAL_BALLS, dtype=np.int32)
np_colors = []

for wid in range(NUM_WORLDS):
    # LOCAL bounds: (-half_w, -half_h) to (half_w, half_h)
    hw = np_world_half_w[wid]
    hh = np_world_half_h[wid]

    for i in range(BALLS_PER_WORLD):
        idx = wid * BALLS_PER_WORLD + i
        r = random.uniform(BALL_RADIUS_MIN, BALL_RADIUS_MAX)

        # Position in LOCAL coords (centered at origin)
        np_pos_x[idx] = random.uniform(-hw + r, hw - r)
        np_pos_y[idx] = random.uniform(-hh + r, hh - r)
        np_vel_x[idx] = random.uniform(-200, 200)
        np_vel_y[idx] = random.uniform(-200, 200)
        np_radius[idx] = r
        np_world_id[idx] = wid
        np_colors.append((random.uniform(0.3, 1.0), random.uniform(0.3, 1.0), random.uniform(0.3, 1.0)))

# Copy to GPU
wp.copy(ball_pos_x, wp.array(np_pos_x, dtype=float, device="cuda"))
wp.copy(ball_pos_y, wp.array(np_pos_y, dtype=float, device="cuda"))
wp.copy(ball_vel_x, wp.array(np_vel_x, dtype=float, device="cuda"))
wp.copy(ball_vel_y, wp.array(np_vel_y, dtype=float, device="cuda"))
wp.copy(ball_radius, wp.array(np_radius, dtype=float, device="cuda"))
wp.copy(ball_world_id, wp.array(np_world_id, dtype=int, device="cuda"))

# Render arrays
render_positions = wp.zeros(TOTAL_BALLS, dtype=wp.vec3, device="cuda")
render_radii = (np_radius * SCALE).tolist()


# =============================================================================
# Main Loop
# =============================================================================

import time

if RENDER_ENABLED:
    last_time = time.perf_counter()
    t = 0.0
    frame_count = 0
    fps_timer = time.perf_counter()

    while renderer.is_running():
        now = time.perf_counter()
        dt = now - last_time
        last_time = now

        # Update world rotations
        wp.launch(update_rotation, dim=NUM_WORLDS,
                  inputs=[gpu_world_angle, gpu_world_rot_speed, gpu_world_cos, gpu_world_sin, dt],
                  device="cuda")

        # GPU physics with rotating boxes
        wp.launch(physics_step_rotating, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          gpu_world_half_w, gpu_world_half_h, gpu_world_cos, gpu_world_sin, dt],
                  device="cuda")

        # Transform LOCAL -> GLOBAL for rendering
        wp.launch(local_to_global_render, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_world_id,
                          gpu_world_center_x, gpu_world_center_y, SCALE, render_positions],
                  device="cuda")

        # Compute wall transforms (rotation + position)
        wp.launch(compute_wall_transforms, dim=NUM_WALLS,
                  inputs=[gpu_world_center_x, gpu_world_center_y, gpu_world_angle,
                          gpu_wall_local_x, gpu_wall_local_y, SCALE, body_transforms],
                  device="cuda")

        # Update wall body transforms
        renderer.update_body_transforms(body_transforms)

        renderer.begin_frame(t)

        # Render balls - zero-copy
        renderer.render_points(
            name="balls",
            points=render_positions,
            radius=render_radii,
            colors=np_colors,
        )

        renderer.end_frame()
        t += 1.0 / 60.0

        # FPS counter
        frame_count += 1
        if now - fps_timer >= 1.0:
            print(f"FPS: {frame_count}")
            frame_count = 0
            fps_timer = now
else:
    # Benchmark mode - physics only
    print(f"\n=== BENCHMARK MODE: {BENCHMARK_FRAMES} frames, {TOTAL_BALLS} balls ===")
    dt = 1.0 / 60.0

    # Warm-up
    for _ in range(10):
        wp.launch(update_rotation, dim=NUM_WORLDS,
                  inputs=[gpu_world_angle, gpu_world_rot_speed, gpu_world_cos, gpu_world_sin, dt],
                  device="cuda")
        wp.launch(physics_step_rotating, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          gpu_world_half_w, gpu_world_half_h, gpu_world_cos, gpu_world_sin, dt],
                  device="cuda")
    wp.synchronize()

    # Timed run
    start = time.perf_counter()
    for _ in range(BENCHMARK_FRAMES):
        wp.launch(update_rotation, dim=NUM_WORLDS,
                  inputs=[gpu_world_angle, gpu_world_rot_speed, gpu_world_cos, gpu_world_sin, dt],
                  device="cuda")
        wp.launch(physics_step_rotating, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          gpu_world_half_w, gpu_world_half_h, gpu_world_cos, gpu_world_sin, dt],
                  device="cuda")
    wp.synchronize()
    elapsed = time.perf_counter() - start

    fps = BENCHMARK_FRAMES / elapsed
    ms_per_frame = elapsed / BENCHMARK_FRAMES * 1000
    print(f"Time: {elapsed:.3f}s")
    print(f"FPS: {fps:.0f}")
    print(f"ms/frame: {ms_per_frame:.3f}")
