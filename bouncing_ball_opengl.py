#!/usr/bin/env python
"""
Warp + OpenGL demo - walls and balls.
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

# Create some balls (pixel coords) with velocity
NUM_BALLS = 20
BALL_RADIUS_MIN = 20.0
BALL_RADIUS_MAX = 50.0

# Ball data: [x, y, vx, vy, radius, color]
balls = []
for i in range(NUM_BALLS):
    radius = random.uniform(BALL_RADIUS_MIN, BALL_RADIUS_MAX)
    x = random.uniform(radius + WALL_THICKNESS, WIDTH - radius - WALL_THICKNESS)
    y = random.uniform(radius + WALL_THICKNESS, HEIGHT - radius - WALL_THICKNESS)
    vx = random.uniform(-300, 300)
    vy = random.uniform(-300, 300)
    color = (random.uniform(0.3, 1.0), random.uniform(0.3, 1.0), random.uniform(0.3, 1.0))
    balls.append([x, y, vx, vy, radius, color])  # list so we can mutate

import time
last_time = time.perf_counter()

t = 0.0
while renderer.is_running():
    # Delta time
    now = time.perf_counter()
    dt = now - last_time
    last_time = now

    # Update ball physics
    for ball in balls:
        x, y, vx, vy, radius, color = ball

        # Integrate position
        x += vx * dt
        y += vy * dt

        # Wall collisions
        if x - radius < WALL_THICKNESS:
            x = WALL_THICKNESS + radius
            vx = -vx
        elif x + radius > WIDTH - WALL_THICKNESS:
            x = WIDTH - WALL_THICKNESS - radius
            vx = -vx

        if y - radius < WALL_THICKNESS:
            y = WALL_THICKNESS + radius
            vy = -vy
        elif y + radius > HEIGHT - WALL_THICKNESS:
            y = HEIGHT - WALL_THICKNESS - radius
            vy = -vy

        # Update ball data
        ball[0], ball[1], ball[2], ball[3] = x, y, vx, vy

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

    # Render balls
    for i, ball in enumerate(balls):
        bx, by, vx, vy, radius, color = ball
        world_x = bx * SCALE
        world_z = -by * SCALE
        world_radius = radius * SCALE

        renderer.render_sphere(
            name=f"ball_{i}",
            pos=(world_x, 0.0, world_z),
            rot=(0.0, 0.0, 0.0, 1.0),
            radius=world_radius,
            color=color,
        )

    renderer.end_frame()
    t += 1.0 / 60.0
