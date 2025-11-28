#!/usr/bin/env python
"""
Warp + OpenGL demo - 64 worlds (8x8) with GPU physics and zero-copy rendering.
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

# Benchmarking flag
RENDER_ENABLED = True
BENCHMARK_FRAMES = 1000  # Run this many frames in benchmark mode


# =============================================================================
# Warp Kernels for GPU Physics (fused for minimal launch overhead)
# =============================================================================

@wp.kernel
def physics_step(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # Per-world bounds (precomputed)
    world_min_x: wp.array(dtype=float),
    world_max_x: wp.array(dtype=float),
    world_min_y: wp.array(dtype=float),
    world_max_y: wp.array(dtype=float),
    dt: float,
):
    """Fused integrate + collide kernel for minimal launch overhead."""
    tid = wp.tid()

    # Load
    vx = vel_x[tid]
    vy = vel_y[tid]
    r = radius[tid]
    wid = world_id[tid]

    # Integrate
    px = pos_x[tid] + vx * dt
    py = pos_y[tid] + vy * dt

    # Get per-world bounds
    wall_min_x = world_min_x[wid]
    wall_max_x = world_max_x[wid]
    wall_min_y = world_min_y[wid]
    wall_max_y = world_max_y[wid]

    # Collide walls
    if px - r < wall_min_x:
        px = wall_min_x + r
        vx = -vx
    elif px + r > wall_max_x:
        px = wall_max_x - r
        vx = -vx

    if py - r < wall_min_y:
        py = wall_min_y + r
        vy = -vy
    elif py + r > wall_max_y:
        py = wall_max_y - r
        vy = -vy

    # Store
    pos_x[tid] = px
    pos_y[tid] = py
    vel_x[tid] = vx
    vel_y[tid] = vy


@wp.kernel
def pack_positions_for_render(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    scale: float,
    out_positions: wp.array(dtype=wp.vec3),
):
    """Pack 2D positions into vec3 for render_points (on GPU, no copy)."""
    tid = wp.tid()
    world_x = pos_x[tid] * scale
    world_z = -pos_y[tid] * scale
    out_positions[tid] = wp.vec3(world_x, 0.0, world_z)


# =============================================================================
# Create Renderer
# =============================================================================

renderer = warp.render.OpenGLRenderer(
    title="64 Worlds - Zero-Copy GPU",
    screen_width=WIDTH,
    screen_height=HEIGHT,
    vsync=False,
    draw_grid=False,
    draw_axis=False,
    show_info=True,
    background_color=(0.1, 0.1, 0.15),
)

# Camera to see all 64 worlds
# Full grid spans [0, WIDTH] x [0, HEIGHT] in pixels -> [0, 19.2] x [0, -10.8] in world
center_x = (WIDTH / 2) * SCALE
center_z = -(HEIGHT / 2) * SCALE
camera_height = 15.0

renderer.camera_pos = (center_x, camera_height, center_z)
# Slight tilt to avoid degenerate normalize in pyglet (straight down causes div-by-zero)
renderer.camera_front = (0.0, -0.9999, -0.0001)
renderer.camera_up = (0.0, 0.0001, -0.9999)

print(f"Camera pos: {renderer.camera_pos}")
print(f"{NUM_WORLDS} worlds ({GRID_COLS}x{GRID_ROWS}), {BALLS_PER_WORLD} balls each = {TOTAL_BALLS} total balls")


# =============================================================================
# Create Walls with Body Transforms (for GPU-accelerated updates)
# =============================================================================

wall_color = (0.4, 0.4, 0.5)
NUM_WALLS = NUM_WORLDS * 4  # 4 walls per world

# Register bodies for each wall (one body per wall for independent animation)
wall_bodies = []
for i in range(NUM_WALLS):
    body_id = renderer.register_body(f"wall_body_{i}")
    wall_bodies.append(body_id)

# Per-world bounds for physics (will be copied to GPU)
np_world_min_x = np.zeros(NUM_WORLDS, dtype=np.float32)
np_world_max_x = np.zeros(NUM_WORLDS, dtype=np.float32)
np_world_min_y = np.zeros(NUM_WORLDS, dtype=np.float32)
np_world_max_y = np.zeros(NUM_WORLDS, dtype=np.float32)

# Build wall data and create shapes attached to bodies
wall_extents = []  # Store extents for each wall
wall_transforms = []  # Initial transforms (pos, rot as quaternion)

for wid in range(NUM_WORLDS):
    col = wid % GRID_COLS
    row = wid // GRID_COLS

    # Tile center in pixel coords
    tile_cx = (col + 0.5) * TILE_WIDTH
    tile_cy = (row + 0.5) * TILE_HEIGHT

    # Scaled box dimensions for this world
    box_w = TILE_WIDTH * world_scale_x[wid]
    box_h = TILE_HEIGHT * world_scale_y[wid]

    # Box bounds in pixel coords
    box_min_x = tile_cx - box_w / 2
    box_max_x = tile_cx + box_w / 2
    box_min_y = tile_cy - box_h / 2
    box_max_y = tile_cy + box_h / 2

    # Store bounds for physics (inner edge, accounting for wall thickness)
    np_world_min_x[wid] = box_min_x + WALL_THICKNESS
    np_world_max_x[wid] = box_max_x - WALL_THICKNESS
    np_world_min_y[wid] = box_min_y + WALL_THICKNESS
    np_world_max_y[wid] = box_max_y - WALL_THICKNESS

    # 4 walls per world: bottom, top, left, right
    wall_specs = [
        (tile_cx, box_min_y + WALL_THICKNESS/2, box_w, WALL_THICKNESS),  # bottom
        (tile_cx, box_max_y - WALL_THICKNESS/2, box_w, WALL_THICKNESS),  # top
        (box_min_x + WALL_THICKNESS/2, tile_cy, WALL_THICKNESS, box_h),  # left
        (box_max_x - WALL_THICKNESS/2, tile_cy, WALL_THICKNESS, box_h),  # right
    ]

    for cx, cy, w, h in wall_specs:
        extents = (w * SCALE / 2, 0.1, h * SCALE / 2)
        wall_extents.append(extents)

        # Transform: position in world coords
        pos = (cx * SCALE, 0.0, -cy * SCALE)
        rot = (0.0, 0.0, 0.0, 1.0)  # Identity quaternion
        wall_transforms.append((*pos, *rot))  # 7 floats: px, py, pz, qx, qy, qz, qw

# Create wall shapes attached to their bodies
renderer.begin_frame(0.0)
for i in range(NUM_WALLS):
    renderer.render_box(
        name=f"wall_{i}",
        pos=(0.0, 0.0, 0.0),  # Local origin - body transform positions it
        rot=(0.0, 0.0, 0.0, 1.0),
        extents=wall_extents[i],
        color=wall_color,
        parent_body=f"wall_body_{i}",
    )
renderer.end_frame()

# Create GPU arrays for body transforms and world bounds
body_transforms = wp.array(wall_transforms, dtype=wp.transform, device="cuda")
gpu_world_min_x = wp.array(np_world_min_x, dtype=float, device="cuda")
gpu_world_max_x = wp.array(np_world_max_x, dtype=float, device="cuda")
gpu_world_min_y = wp.array(np_world_min_y, dtype=float, device="cuda")
gpu_world_max_y = wp.array(np_world_max_y, dtype=float, device="cuda")


# =============================================================================
# Create Balls on GPU
# =============================================================================

ball_pos_x = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_pos_y = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_vel_x = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_vel_y = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_radius = wp.zeros(TOTAL_BALLS, dtype=float, device="cuda")
ball_world_id = wp.zeros(TOTAL_BALLS, dtype=int, device="cuda")

# Initialize ball data
np_pos_x = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_pos_y = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_vel_x = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_vel_y = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_radius = np.zeros(TOTAL_BALLS, dtype=np.float32)
np_world_id = np.zeros(TOTAL_BALLS, dtype=np.int32)
np_colors = []

for wid in range(NUM_WORLDS):
    # Use precomputed per-world bounds
    min_x = np_world_min_x[wid]
    max_x = np_world_max_x[wid]
    min_y = np_world_min_y[wid]
    max_y = np_world_max_y[wid]

    for i in range(BALLS_PER_WORLD):
        idx = wid * BALLS_PER_WORLD + i
        r = random.uniform(BALL_RADIUS_MIN, BALL_RADIUS_MAX)

        np_pos_x[idx] = random.uniform(min_x + r, max_x - r)
        np_pos_y[idx] = random.uniform(min_y + r, max_y - r)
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

        # GPU physics (single fused kernel)
        wp.launch(physics_step, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          gpu_world_min_x, gpu_world_max_x, gpu_world_min_y, gpu_world_max_y, dt], device="cuda")

        # Pack for rendering (GPU, no copy)
        wp.launch(pack_positions_for_render, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, SCALE, render_positions], device="cuda")

        # Update wall body transforms (GPU kernel - no Python loop!)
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
    dt = 1.0 / 60.0  # Fixed timestep

    # Warm-up
    for _ in range(10):
        wp.launch(physics_step, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          gpu_world_min_x, gpu_world_max_x, gpu_world_min_y, gpu_world_max_y, dt], device="cuda")
    wp.synchronize()

    # Timed run
    start = time.perf_counter()
    for _ in range(BENCHMARK_FRAMES):
        wp.launch(physics_step, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          gpu_world_min_x, gpu_world_max_x, gpu_world_min_y, gpu_world_max_y, dt], device="cuda")
    wp.synchronize()
    elapsed = time.perf_counter() - start

    fps = BENCHMARK_FRAMES / elapsed
    ms_per_frame = elapsed / BENCHMARK_FRAMES * 1000
    print(f"Time: {elapsed:.3f}s")
    print(f"FPS: {fps:.0f}")
    print(f"ms/frame: {ms_per_frame:.3f}")
