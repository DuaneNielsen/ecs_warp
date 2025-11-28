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
    dt: float,
    tile_width: float,
    tile_height: float,
    wall_thickness: float,
    grid_cols: int,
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

    # Calculate world bounds
    col = wid % grid_cols
    row = wid / grid_cols
    world_offset_x = float(col) * tile_width
    world_offset_y = float(row) * tile_height
    wall_min_x = world_offset_x + wall_thickness
    wall_max_x = world_offset_x + tile_width - wall_thickness
    wall_min_y = world_offset_y + wall_thickness
    wall_max_y = world_offset_y + tile_height - wall_thickness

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
    title="16 Worlds - Zero-Copy GPU",
    screen_width=WIDTH,
    screen_height=HEIGHT,
    vsync=True,
    draw_grid=False,
    draw_axis=False,
    show_info=True,
    background_color=(0.1, 0.1, 0.15),
)

# Camera to see all 16 worlds
# Full grid spans [0, WIDTH] x [0, HEIGHT] in pixels -> [0, 19.2] x [0, -10.8] in world
center_x = (WIDTH / 2) * SCALE
center_z = -(HEIGHT / 2) * SCALE
camera_height = 15.0

renderer.camera_pos = (center_x, camera_height, center_z)
renderer.camera_front = (0.0, -1.0, 0.0)
renderer.camera_up = (0.0, 0.0, -1.0)

print(f"Camera pos: {renderer.camera_pos}")
print(f"{NUM_WORLDS} worlds ({GRID_COLS}x{GRID_ROWS}), {BALLS_PER_WORLD} balls each = {TOTAL_BALLS} total balls")


# =============================================================================
# Create Walls for Each World
# =============================================================================

walls = []
wall_color = (0.4, 0.4, 0.5)

for wid in range(NUM_WORLDS):
    col = wid % GRID_COLS
    row = wid // GRID_COLS
    ox = col * TILE_WIDTH
    oy = row * TILE_HEIGHT

    # Bottom wall
    walls.append((ox + TILE_WIDTH/2, oy + WALL_THICKNESS/2, TILE_WIDTH, WALL_THICKNESS, wall_color))
    # Top wall
    walls.append((ox + TILE_WIDTH/2, oy + TILE_HEIGHT - WALL_THICKNESS/2, TILE_WIDTH, WALL_THICKNESS, wall_color))
    # Left wall
    walls.append((ox + WALL_THICKNESS/2, oy + TILE_HEIGHT/2, WALL_THICKNESS, TILE_HEIGHT, wall_color))
    # Right wall
    walls.append((ox + TILE_WIDTH - WALL_THICKNESS/2, oy + TILE_HEIGHT/2, WALL_THICKNESS, TILE_HEIGHT, wall_color))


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
    col = wid % GRID_COLS
    row = wid // GRID_COLS
    ox = col * TILE_WIDTH
    oy = row * TILE_HEIGHT

    for i in range(BALLS_PER_WORLD):
        idx = wid * BALLS_PER_WORLD + i
        r = random.uniform(BALL_RADIUS_MIN, BALL_RADIUS_MAX)

        np_pos_x[idx] = ox + random.uniform(WALL_THICKNESS + r, TILE_WIDTH - WALL_THICKNESS - r)
        np_pos_y[idx] = oy + random.uniform(WALL_THICKNESS + r, TILE_HEIGHT - WALL_THICKNESS - r)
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
    # Render walls once (they're static)
    renderer.begin_frame(0.0)
    for i, (cx, cy, w, h, color) in enumerate(walls):
        renderer.render_box(
            name=f"wall_{i}",
            pos=(cx * SCALE, 0.0, -cy * SCALE),
            rot=(0.0, 0.0, 0.0, 1.0),
            extents=(w * SCALE / 2, 0.1, h * SCALE / 2),
            color=color,
        )
    renderer.end_frame()

    last_time = time.perf_counter()
    t = 0.0
    while renderer.is_running():
        now = time.perf_counter()
        dt = now - last_time
        last_time = now

        # GPU physics (single fused kernel)
        wp.launch(physics_step, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          dt, TILE_WIDTH, TILE_HEIGHT, WALL_THICKNESS, GRID_COLS], device="cuda")

        # Pack for rendering (GPU, no copy)
        wp.launch(pack_positions_for_render, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, SCALE, render_positions], device="cuda")

        renderer.begin_frame(t)

        # Render balls - zero-copy (walls already rendered once, stay visible)
        renderer.render_points(
            name="balls",
            points=render_positions,
            radius=render_radii,
            colors=np_colors,
        )

        renderer.end_frame()
        t += 1.0 / 60.0
else:
    # Benchmark mode - physics only
    print(f"\n=== BENCHMARK MODE: {BENCHMARK_FRAMES} frames, {TOTAL_BALLS} balls ===")
    dt = 1.0 / 60.0  # Fixed timestep

    # Warm-up
    for _ in range(10):
        wp.launch(physics_step, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          dt, TILE_WIDTH, TILE_HEIGHT, WALL_THICKNESS, GRID_COLS], device="cuda")
    wp.synchronize()

    # Timed run
    start = time.perf_counter()
    for _ in range(BENCHMARK_FRAMES):
        wp.launch(physics_step, dim=TOTAL_BALLS,
                  inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, ball_world_id,
                          dt, TILE_WIDTH, TILE_HEIGHT, WALL_THICKNESS, GRID_COLS], device="cuda")
    wp.synchronize()
    elapsed = time.perf_counter() - start

    fps = BENCHMARK_FRAMES / elapsed
    ms_per_frame = elapsed / BENCHMARK_FRAMES * 1000
    print(f"Time: {elapsed:.3f}s")
    print(f"FPS: {fps:.0f}")
    print(f"ms/frame: {ms_per_frame:.3f}")
