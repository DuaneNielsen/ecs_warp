#!/usr/bin/env python
"""
Minimal test: render a single box with OpenGLRenderer.
"""

import warp as wp
import warp.render

wp.init()

renderer = warp.render.OpenGLRenderer(
    title="Single Box Test",
    screen_width=800,
    screen_height=600,
    vsync=True,
    draw_grid=True,
    draw_axis=True,
    show_info=True,
    background_color=(0.2, 0.2, 0.2),
)

print(f"Camera pos: {renderer.camera_pos}")
print(f"Camera front: {renderer.camera_front}")

t = 0.0
while renderer.is_running():
    renderer.begin_frame(t)

    # Single red box at origin
    renderer.render_box(
        name="box1",
        pos=(0.0, 0.0, 0.0),
        rot=(0.0, 0.0, 0.0, 1.0),  # identity quaternion
        extents=(0.5, 0.5, 0.5),   # half-sizes
        color=(1.0, 0.0, 0.0),
    )

    renderer.end_frame()
    t += 1.0 / 60.0
