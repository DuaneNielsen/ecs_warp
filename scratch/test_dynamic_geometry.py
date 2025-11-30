#!/usr/bin/env python
"""
Test different approaches for dynamic geometry updates in Warp's OpenGL renderer.

Goal: Find a reliable way to change box sizes at runtime.
"""

import warp as wp
import warp.render
import numpy as np
import time

wp.init()


def create_box_vertices(extents):
    """Create box vertices in Warp's format (24 vertices, 8 floats each)."""
    x, y, z = extents
    return np.array([
        # -X face
        [-x, -y, -z, -1, 0, 0, 0, 0],
        [-x, -y,  z, -1, 0, 0, 1, 0],
        [-x,  y,  z, -1, 0, 0, 1, 1],
        [-x,  y, -z, -1, 0, 0, 0, 1],
        # +X face
        [ x, -y, -z,  1, 0, 0, 0, 0],
        [ x, -y,  z,  1, 0, 0, 1, 0],
        [ x,  y,  z,  1, 0, 0, 1, 1],
        [ x,  y, -z,  1, 0, 0, 0, 1],
        # -Y face
        [-x, -y, -z,  0, -1, 0, 0, 0],
        [-x, -y,  z,  0, -1, 0, 1, 0],
        [ x, -y,  z,  0, -1, 0, 1, 1],
        [ x, -y, -z,  0, -1, 0, 0, 1],
        # +Y face
        [-x,  y, -z,  0,  1, 0, 0, 0],
        [-x,  y,  z,  0,  1, 0, 1, 0],
        [ x,  y,  z,  0,  1, 0, 1, 1],
        [ x,  y, -z,  0,  1, 0, 0, 1],
        # -Z face
        [-x, -y, -z,  0, 0, -1, 0, 0],
        [ x, -y, -z,  0, 0, -1, 1, 0],
        [ x,  y, -z,  0, 0, -1, 1, 1],
        [-x,  y, -z,  0, 0, -1, 0, 1],
        # +Z face
        [-x, -y,  z,  0, 0,  1, 0, 0],
        [ x, -y,  z,  0, 0,  1, 1, 0],
        [ x,  y,  z,  0, 0,  1, 1, 1],
        [-x,  y,  z,  0, 0,  1, 0, 1],
    ], dtype=np.float32)


def setup_top_down_camera(renderer, height=500):
    """Set up a top-down camera via internal state."""
    from pyglet.math import Vec3
    renderer._camera_pos = Vec3(0.0, height, 0.001)
    renderer._camera_front = Vec3(0.0, -1.0, 0.0)
    renderer._camera_up = Vec3(0.0, 0.0, 1.0)


def test_update_shape_vertices():
    """Test 1: Use update_shape_vertices (current broken approach)."""
    print("\n=== Test 1: update_shape_vertices ===")
    print("Use mouse to look around, WASD to move")
    print("Box starts SMALL (1,1,1), after 2s becomes LARGE (3,1,3)")

    renderer = wp.render.OpenGLRenderer(
        title="Test 1: update_shape_vertices",
        screen_width=800,
        screen_height=600,
    )

    # Create initial box - small
    renderer.register_body("box_body")
    renderer.begin_frame(0)
    renderer.render_box("box1", pos=(0, 0, 0), rot=(0, 0, 0, 1),
                        extents=(1, 1, 1), color=(0.4, 0.4, 0.8),
                        parent_body="box_body")
    renderer.end_frame()

    shape_idx = renderer._instances["box1"][2]
    print(f"Shape index: {shape_idx}")

    start = time.perf_counter()
    resize_time = 2.0
    resized = False

    while renderer.is_running() and time.perf_counter() - start < 10.0:
        t = time.perf_counter() - start
        renderer.begin_frame(t)
        renderer.end_frame()

        if t > resize_time and not resized:
            print("Resizing box using update_shape_vertices...")
            # Use Warp's own box mesh function to get correct vertex order
            new_verts, _ = wp.render.OpenGLRenderer._create_box_mesh((3, 1, 3))
            new_positions = new_verts[:, :3]  # Just positions
            renderer.update_shape_vertices(shape_idx, new_positions)
            resized = True
            print("Done - box should now be 3x larger")

    renderer.close()


def test_deregister_register():
    """Test 2: Deregister shape and create new one."""
    print("\n=== Test 2: deregister_shape + new shape ===")

    renderer = wp.render.OpenGLRenderer(
        title="Test 2: deregister + register",
        screen_width=800,
        screen_height=600,
        draw_grid=False,
        draw_axis=False,
        draw_sky=False,
    )
    setup_top_down_camera(renderer)

    renderer.register_body("box_body")
    renderer.begin_frame(0)
    renderer.render_box("box1", pos=(0, 0, 0), rot=(0, 0, 0, 1),
                        extents=(50, 10, 50), color=(0.4, 0.4, 0.8),
                        parent_body="box_body")
    renderer.end_frame()

    start = time.perf_counter()
    resize_time = 2.0
    resized = False

    while renderer.is_running() and time.perf_counter() - start < 6.0:
        t = time.perf_counter() - start
        renderer.begin_frame(t)
        renderer.end_frame()

        if t > resize_time and not resized:
            print("Removing old shape and creating new one...")
            old_shape = renderer._instances["box1"][2]

            # Try to remove old instance
            renderer.remove_shape_instance("box1")

            # Create new box with different size
            renderer.begin_frame(t)
            renderer.render_box("box1", pos=(0, 0, 0), rot=(0, 0, 0, 1),
                                extents=(100, 10, 100), color=(0.8, 0.4, 0.4),
                                parent_body="box_body")
            renderer.end_frame()

            resized = True
            print("Done")

    renderer.close()


def test_multiple_boxes_switch():
    """Test 3: Create multiple boxes, toggle visibility."""
    print("\n=== Test 3: Multiple boxes with visibility toggle ===")

    renderer = wp.render.OpenGLRenderer(
        title="Test 3: Visibility toggle",
        screen_width=800,
        screen_height=600,
        draw_grid=False,
        draw_axis=False,
        draw_sky=False,
    )
    setup_top_down_camera(renderer)

    renderer.register_body("box_body")
    renderer.begin_frame(0)

    # Create small and large boxes
    renderer.render_box("box_small", pos=(0, 0, 0), rot=(0, 0, 0, 1),
                        extents=(50, 10, 50), color=(0.4, 0.4, 0.8),
                        parent_body="box_body", visible=True)
    renderer.render_box("box_large", pos=(0, 0, 0), rot=(0, 0, 0, 1),
                        extents=(100, 10, 100), color=(0.8, 0.4, 0.4),
                        parent_body="box_body", visible=False)
    renderer.end_frame()

    start = time.perf_counter()
    resize_time = 2.0
    resized = False

    while renderer.is_running() and time.perf_counter() - start < 6.0:
        t = time.perf_counter() - start
        renderer.begin_frame(t)
        renderer.end_frame()

        if t > resize_time and not resized:
            print("Switching visibility...")
            # Check if there's a way to toggle visibility
            if hasattr(renderer, 'update_shape_instance'):
                # Try updating visibility via update_shape_instance
                small_inst = renderer._instances["box_small"]
                large_inst = renderer._instances["box_large"]
                print(f"Small instance: {small_inst}")
                print(f"Large instance: {large_inst}")

                # Modify visibility in the tuple
                renderer._instances["box_small"] = (*small_inst[:7], False)
                renderer._instances["box_large"] = (*large_inst[:7], True)

            resized = True
            print("Done")

    renderer.close()


def test_render_mesh_update():
    """Test 4: Use render_mesh with update_topology."""
    print("\n=== Test 4: render_mesh with update_topology ===")

    renderer = wp.render.OpenGLRenderer(
        title="Test 4: render_mesh update",
        screen_width=800,
        screen_height=600,
        draw_grid=False,
        draw_axis=False,
        draw_sky=False,
    )
    setup_top_down_camera(renderer)

    renderer.register_body("box_body")

    # Create initial mesh
    verts1 = create_box_vertices((50, 10, 50))
    indices = np.array([
        0, 1, 2, 0, 2, 3,  # -X
        4, 6, 5, 4, 7, 6,  # +X
        8, 10, 9, 8, 11, 10,  # -Y
        12, 13, 14, 12, 14, 15,  # +Y
        16, 17, 18, 16, 18, 19,  # -Z
        20, 22, 21, 20, 23, 22,  # +Z
    ], dtype=np.int32)

    renderer.begin_frame(0)
    renderer.render_mesh("mesh1", points=verts1[:, :3], indices=indices,
                         pos=(0, 0, 0), rot=(0, 0, 0, 1),
                         parent_body="box_body")
    renderer.end_frame()

    start = time.perf_counter()
    resize_time = 2.0
    resized = False

    while renderer.is_running() and time.perf_counter() - start < 6.0:
        t = time.perf_counter() - start
        renderer.begin_frame(t)

        if t > resize_time and not resized:
            print("Updating mesh with new vertices...")
            verts2 = create_box_vertices((100, 10, 100))
            renderer.render_mesh("mesh1", points=verts2[:, :3], indices=indices,
                                 pos=(0, 0, 0), rot=(0, 0, 0, 1),
                                 update_topology=True,
                                 parent_body="box_body")
            resized = True
            print("Done")

        renderer.end_frame()

    renderer.close()


def test_new_instance_each_frame():
    """Test 5: Remove and recreate instance each resize."""
    print("\n=== Test 5: Remove + recreate instance ===")

    renderer = wp.render.OpenGLRenderer(
        title="Test 5: Recreate instance",
        screen_width=800,
        screen_height=600,
        draw_grid=False,
        draw_axis=False,
        draw_sky=False,
    )
    setup_top_down_camera(renderer)

    renderer.register_body("box_body")
    renderer.begin_frame(0)
    renderer.render_box("box1", pos=(0, 0, 0), rot=(0, 0, 0, 1),
                        extents=(50, 10, 50), color=(0.4, 0.4, 0.8),
                        parent_body="box_body")
    renderer.end_frame()

    start = time.perf_counter()
    resize_time = 2.0
    resized = False
    box_name = "box1"
    box_counter = 1

    while renderer.is_running() and time.perf_counter() - start < 6.0:
        t = time.perf_counter() - start
        renderer.begin_frame(t)

        if t > resize_time and not resized:
            print("Removing instance and creating new one with new name...")
            renderer.remove_shape_instance(box_name)

            box_counter += 1
            box_name = f"box{box_counter}"

            renderer.render_box(box_name, pos=(0, 0, 0), rot=(0, 0, 0, 1),
                                extents=(100, 10, 100), color=(0.8, 0.4, 0.4),
                                parent_body="box_body")
            resized = True
            print(f"Created new instance: {box_name}")

        renderer.end_frame()

    renderer.close()


if __name__ == "__main__":
    import sys

    tests = {
        "1": test_update_shape_vertices,
        "2": test_deregister_register,
        "3": test_multiple_boxes_switch,
        "4": test_render_mesh_update,
        "5": test_new_instance_each_frame,
    }

    if len(sys.argv) > 1:
        test_num = sys.argv[1]
        if test_num in tests:
            tests[test_num]()
        else:
            print(f"Unknown test: {test_num}")
            print(f"Available tests: {list(tests.keys())}")
    else:
        print("Dynamic Geometry Tests")
        print("Usage: python test_dynamic_geometry.py <test_number>")
        print("\nTests:")
        print("  1 - update_shape_vertices (current broken approach)")
        print("  2 - deregister_shape + new shape")
        print("  3 - Multiple boxes with visibility toggle")
        print("  4 - render_mesh with update_topology")
        print("  5 - Remove + recreate instance")
        print("\nRun 'all' to run all tests in sequence")

        if len(sys.argv) > 1 and sys.argv[1] == "all":
            for name, test in tests.items():
                test()
