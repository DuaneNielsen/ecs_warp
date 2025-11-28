#!/usr/bin/env python
"""
Test script to understand Warp OpenGLRenderer coordinate system.

3 spheres at (1,0,0), (0,1,0), (0,0,1) with colors R, G, B respectively.
Camera at default position - see which colors are visible to understand orientation.
"""

import warp as wp
import warp.render
import time

wp.init()

# Create renderer with defaults
renderer = warp.render.OpenGLRenderer(
    title="Coordinate Test",
    screen_width=800,
    screen_height=600,
    vsync=True,
    draw_grid=True,   # Show grid for reference
    draw_axis=True,   # Show axis for reference
    draw_sky=False,
    show_info=True,   # Show camera info
    background_color=(0.2, 0.2, 0.2),
)

print(f"Default camera_pos: {renderer.camera_pos}")
print(f"Default camera_front: {renderer.camera_front}")
print(f"Default camera_up: {renderer.camera_up}")
print(f"Default camera_fov: {renderer.camera_fov}")

# Set up top-down view: camera above origin, looking down at XZ plane
renderer.camera_pos = (0.0, 5.0, 0.0)   # 5 units up on Y
renderer.camera_front = (0.0, -1.0, 0.0)  # looking down (-Y)
renderer.camera_up = (0.0, 0.0, -1.0)     # "up" on screen is -Z

print(f"\nTop-down camera_pos: {renderer.camera_pos}")
print(f"Top-down camera_front: {renderer.camera_front}")
print(f"Top-down camera_up: {renderer.camera_up}")

t = 0.0
while renderer.is_running():
    renderer.begin_frame(t)

    # Red sphere at +X
    renderer.render_sphere(
        name="x_red",
        pos=(1.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        radius=0.3,
        color=(1.0, 0.0, 0.0),  # RED
    )

    # Green sphere at +Y
    renderer.render_sphere(
        name="y_green",
        pos=(0.0, 1.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        radius=0.3,
        color=(0.0, 1.0, 0.0),  # GREEN
    )

    # Blue sphere at +Z
    renderer.render_sphere(
        name="z_blue",
        pos=(0.0, 0.0, 1.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        radius=0.3,
        color=(0.0, 0.0, 1.0),  # BLUE
    )

    # White sphere at origin for reference
    renderer.render_sphere(
        name="origin",
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),
        radius=0.15,
        color=(1.0, 1.0, 1.0),  # WHITE
    )

    renderer.end_frame()
    t += 1.0 / 60.0

    # Exit after a few seconds or on window close
    if t > 30.0:
        break

print("Done")
