#!/usr/bin/env python
"""
Warp + OpenGL demo - walls and balls with GPU physics.
"""

import random
import warp as wp
import warp.render

wp.init()

# Config
WIDTH = 1920
HEIGHT = 1080
WALL_THICKNESS = 10.0
SCALE = 0.01  # 1 pixel = 0.01 world units


# =============================================================================
# Warp Kernels for GPU Physics
# =============================================================================

@wp.kernel
def integrate_balls(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    dt: float,
):
    tid = wp.tid()
    pos_x[tid] = pos_x[tid] + vel_x[tid] * dt
    pos_y[tid] = pos_y[tid] + vel_y[tid] * dt


@wp.kernel
def collide_walls(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    wall_min_x: float,
    wall_max_x: float,
    wall_min_y: float,
    wall_max_y: float,
):
    tid = wp.tid()
    px = pos_x[tid]
    py = pos_y[tid]
    vx = vel_x[tid]
    vy = vel_y[tid]
    r = radius[tid]

    # Left/right walls
    if px - r < wall_min_x:
        px = wall_min_x + r
        vx = -vx
    elif px + r > wall_max_x:
        px = wall_max_x - r
        vx = -vx

    # Bottom/top walls
    if py - r < wall_min_y:
        py = wall_min_y + r
        vy = -vy
    elif py + r > wall_max_y:
        py = wall_max_y - r
        vy = -vy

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
    # Convert to world coords: X stays, Y=0, Z=-pos_y (for top-down view)
    world_x = pos_x[tid] * scale
    world_z = -pos_y[tid] * scale
    out_positions[tid] = wp.vec3(world_x, 0.0, world_z)

# Create renderer with default camera
renderer = warp.render.OpenGLRenderer(
    title="Bouncing Balls - OpenGL",
    screen_width=WIDTH,
    screen_height=HEIGHT,
    vsync=True,
    draw_grid=True,
    draw_axis=True,
    show_info=True,
    background_color=(0.1, 0.1, 0.15),
)

print(f"Default camera pos: {renderer.camera_pos}")
print(f"Default camera front: {renderer.camera_front}")

# Set up top-down camera looking at the scene
# Walls centered around X=9.6, Z=-5.4
center_x = (WIDTH / 2) * SCALE   # 9.6
center_z = -(HEIGHT / 2) * SCALE # -5.4
camera_height = 15.0

renderer.camera_pos = (center_x, camera_height, center_z)
renderer.camera_front = (0.0, -1.0, 0.0)  # Looking down
renderer.camera_up = (0.0, 0.0, -1.0)     # -Z is screen-up

print(f"New camera pos: {renderer.camera_pos}")
print(f"New camera front: {renderer.camera_front}")

# Define 4 boundary walls in pixel coordinates
walls = [
    # (center_x, center_y, width, height, color)
    (WIDTH/2, WALL_THICKNESS/2, WIDTH, WALL_THICKNESS, (0.5, 0.3, 0.3)),          # Bottom
    (WIDTH/2, HEIGHT - WALL_THICKNESS/2, WIDTH, WALL_THICKNESS, (0.3, 0.5, 0.3)), # Top
    (WALL_THICKNESS/2, HEIGHT/2, WALL_THICKNESS, HEIGHT, (0.3, 0.3, 0.5)),        # Left
    (WIDTH - WALL_THICKNESS/2, HEIGHT/2, WALL_THICKNESS, HEIGHT, (0.5, 0.5, 0.3)), # Right
]

# Create balls on GPU
NUM_BALLS = 20
BALL_RADIUS_MIN = 20.0
BALL_RADIUS_MAX = 50.0

# Allocate GPU arrays
ball_pos_x = wp.zeros(NUM_BALLS, dtype=float, device="cuda")
ball_pos_y = wp.zeros(NUM_BALLS, dtype=float, device="cuda")
ball_vel_x = wp.zeros(NUM_BALLS, dtype=float, device="cuda")
ball_vel_y = wp.zeros(NUM_BALLS, dtype=float, device="cuda")
ball_radius = wp.zeros(NUM_BALLS, dtype=float, device="cuda")

# Initialize with random values (CPU side, then copy)
import numpy as np
np_pos_x = np.array([random.uniform(BALL_RADIUS_MAX + WALL_THICKNESS, WIDTH - BALL_RADIUS_MAX - WALL_THICKNESS) for _ in range(NUM_BALLS)], dtype=np.float32)
np_pos_y = np.array([random.uniform(BALL_RADIUS_MAX + WALL_THICKNESS, HEIGHT - BALL_RADIUS_MAX - WALL_THICKNESS) for _ in range(NUM_BALLS)], dtype=np.float32)
np_vel_x = np.array([random.uniform(-300, 300) for _ in range(NUM_BALLS)], dtype=np.float32)
np_vel_y = np.array([random.uniform(-300, 300) for _ in range(NUM_BALLS)], dtype=np.float32)
np_radius = np.array([random.uniform(BALL_RADIUS_MIN, BALL_RADIUS_MAX) for _ in range(NUM_BALLS)], dtype=np.float32)
np_colors = [(random.uniform(0.3, 1.0), random.uniform(0.3, 1.0), random.uniform(0.3, 1.0)) for _ in range(NUM_BALLS)]

# Copy to GPU
wp.copy(ball_pos_x, wp.array(np_pos_x, dtype=float, device="cuda"))
wp.copy(ball_pos_y, wp.array(np_pos_y, dtype=float, device="cuda"))
wp.copy(ball_vel_x, wp.array(np_vel_x, dtype=float, device="cuda"))
wp.copy(ball_vel_y, wp.array(np_vel_y, dtype=float, device="cuda"))
wp.copy(ball_radius, wp.array(np_radius, dtype=float, device="cuda"))

# Wall bounds
WALL_MIN_X = WALL_THICKNESS
WALL_MAX_X = WIDTH - WALL_THICKNESS
WALL_MIN_Y = WALL_THICKNESS
WALL_MAX_Y = HEIGHT - WALL_THICKNESS

# Allocate vec3 array for render_points (stays on GPU)
render_positions = wp.zeros(NUM_BALLS, dtype=wp.vec3, device="cuda")

# Scale radii for rendering
render_radii = (np_radius * SCALE).tolist()

import time
last_time = time.perf_counter()

t = 0.0
while renderer.is_running():
    # Delta time
    now = time.perf_counter()
    dt = now - last_time
    last_time = now

    # GPU physics update
    wp.launch(integrate_balls, dim=NUM_BALLS, inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, dt], device="cuda")
    wp.launch(collide_walls, dim=NUM_BALLS, inputs=[ball_pos_x, ball_pos_y, ball_vel_x, ball_vel_y, ball_radius, WALL_MIN_X, WALL_MAX_X, WALL_MIN_Y, WALL_MAX_Y], device="cuda")

    # Pack positions for rendering (GPU kernel, no CPU copy!)
    wp.launch(pack_positions_for_render, dim=NUM_BALLS, inputs=[ball_pos_x, ball_pos_y, SCALE, render_positions], device="cuda")

    renderer.begin_frame(t)

    for i, (cx, cy, w, h, color) in enumerate(walls):
        # Convert pixel coords to world coords
        # Place walls on XZ plane (Y=0), with X=pixel_x, Z=-pixel_y (so +Y goes up on screen)
        world_x = cx * SCALE
        world_z = -cy * SCALE  # Negate so screen-up is +Y in 2D

        renderer.render_box(
            name=f"wall_{i}",
            pos=(world_x, 0.0, world_z),
            rot=(0.0, 0.0, 0.0, 1.0),
            extents=(w * SCALE / 2, 0.1, h * SCALE / 2),  # half-sizes
            color=color,
        )

    # Render balls - zero-copy! Warp array passed directly to GPU
    renderer.render_points(
        name="balls",
        points=render_positions,  # Warp array on GPU
        radius=render_radii,
        colors=np_colors,
    )

    renderer.end_frame()
    t += 1.0 / 60.0
