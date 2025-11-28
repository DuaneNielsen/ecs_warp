#!/usr/bin/env python
"""
Minimal Warp + OpenGL demo - start with just walls.
"""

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

t = 0.0
while renderer.is_running():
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

    renderer.end_frame()
    t += 1.0 / 60.0
