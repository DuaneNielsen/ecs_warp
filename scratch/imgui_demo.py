#!/usr/bin/env python
"""
ImGui Demo - Shows various UI controls available in Warp's OpenGL renderer.

Requires: pip install "imgui[pyglet]" setuptools
"""

import warp as wp
wp.init()
import warp.render
from warp.render.imgui_manager import ImGuiManager


class DemoUI(ImGuiManager):
    def __init__(self, renderer):
        super().__init__(renderer)

        # Sliders
        self.bounce_height = 50.0
        self.speed = 20.0
        self.ball_count = 3

        # Checkboxes
        self.show_ground = True
        self.animate = True
        self.rainbow_mode = False

        # Color picker
        self.ball_color = [0.8, 0.3, 0.2]

        # Combo box
        self.shape_options = ["Sphere", "Box", "Capsule", "Cone"]
        self.current_shape = 0

        # Radio buttons
        self.pattern = 0  # 0=line, 1=circle, 2=wave

        # Input text
        self.title_text = "Warp Demo"

        # Collapsible state
        self.show_advanced = False

    def draw_ui(self):
        self.imgui.set_next_window_size(350, 500, self.imgui.ONCE)
        self.imgui.set_next_window_position(10, 10, self.imgui.ONCE)

        self.imgui.begin("Demo Controls")

        # === Header with colored text ===
        self.imgui.text_colored(self.title_text, 0.4, 0.8, 1.0)
        self.imgui.separator()

        # === Checkboxes ===
        _, self.animate = self.imgui.checkbox("Animate", self.animate)
        self.imgui.same_line()
        _, self.show_ground = self.imgui.checkbox("Ground", self.show_ground)
        self.imgui.same_line()
        _, self.rainbow_mode = self.imgui.checkbox("Rainbow", self.rainbow_mode)

        self.imgui.spacing()

        # === Sliders ===
        if self.imgui.collapsing_header("Animation", self.imgui.TREE_NODE_DEFAULT_OPEN)[0]:
            _, self.bounce_height = self.imgui.slider_float("Height", self.bounce_height, 0.0, 100.0)
            _, self.speed = self.imgui.slider_float("Speed", self.speed, 1.0, 50.0)
            _, self.ball_count = self.imgui.slider_int("Count", self.ball_count, 1, 10)

        # === Combo box (dropdown) ===
        if self.imgui.collapsing_header("Shape", self.imgui.TREE_NODE_DEFAULT_OPEN)[0]:
            _, self.current_shape = self.imgui.combo("Type", self.current_shape, self.shape_options)

        # === Radio buttons ===
        if self.imgui.collapsing_header("Pattern")[0]:
            if self.imgui.radio_button("Line", self.pattern == 0):
                self.pattern = 0
            self.imgui.same_line()
            if self.imgui.radio_button("Circle", self.pattern == 1):
                self.pattern = 1
            self.imgui.same_line()
            if self.imgui.radio_button("Wave", self.pattern == 2):
                self.pattern = 2

        # === Color picker ===
        if self.imgui.collapsing_header("Color")[0]:
            if not self.rainbow_mode:
                _, self.ball_color = self.imgui.color_edit3("Ball Color", *self.ball_color)
            else:
                self.imgui.text_colored("(Rainbow mode active)", 1.0, 1.0, 0.0)

        # === Buttons ===
        self.imgui.spacing()
        self.imgui.separator()

        if self.imgui.button("Reset All"):
            self.bounce_height = 50.0
            self.speed = 20.0
            self.ball_count = 3
            self.current_shape = 0
            self.pattern = 0
            self.ball_color = [0.8, 0.3, 0.2]
            self.rainbow_mode = False

        self.imgui.same_line()
        if self.imgui.button("Randomize"):
            import random
            self.bounce_height = random.uniform(20, 80)
            self.speed = random.uniform(5, 40)
            self.ball_count = random.randint(1, 10)
            self.ball_color = [random.random(), random.random(), random.random()]

        # === Progress bar (just for show) ===
        self.imgui.spacing()
        progress = (wp.sin(self.renderer.clock_time * 2) + 1) / 2
        self.imgui.progress_bar(progress, (-1, 0), f"{progress*100:.0f}%")

        # === Collapsible advanced section ===
        if self.imgui.collapsing_header("Advanced")[0]:
            _, self.title_text = self.imgui.input_text("Window Title", self.title_text, 256)

            self.imgui.text("Drag Controls:")
            _, self.speed = self.imgui.drag_float("Drag Me", self.speed, 0.5, 0, 100)

            # Plot some data (needs numpy array)
            import math
            import numpy as np
            data = np.array([math.sin(i * 0.2 + self.renderer.clock_time) for i in range(50)], dtype=np.float32)
            self.imgui.plot_lines("Sin Wave", data, graph_size=(0, 60))

        # === Footer ===
        self.imgui.spacing()
        self.imgui.separator()
        self.imgui.text_colored(f"FPS: {self.imgui.get_io().framerate:.0f}", 0.5, 1.0, 0.5)

        self.imgui.end()


def main():
    import math

    renderer = wp.render.OpenGLRenderer(vsync=False)
    ui = DemoUI(renderer)

    if ui.is_available:
        renderer.render_2d_callbacks.append(ui.render_frame)
        print("ImGui enabled - control panel in top-left corner")
    else:
        print("ImGui not available - install with: pip install 'imgui[pyglet]' setuptools")
        return

    while renderer.is_running():
        t = renderer.clock_time
        renderer.begin_frame(t)

        # Ground
        if ui.show_ground:
            renderer.render_ground()

        # Animation parameters from UI
        bounce = ui.bounce_height * 0.02 if ui.animate else 0
        speed = ui.speed * 0.1

        # Render shapes based on UI settings
        for i in range(ui.ball_count):
            # Position based on pattern
            if ui.pattern == 0:  # Line
                x = (i - ui.ball_count / 2) * 1.5
                z = 0
            elif ui.pattern == 1:  # Circle
                angle = (i / ui.ball_count) * math.pi * 2 + (t * 0.5 if ui.animate else 0)
                x = math.cos(angle) * 3
                z = math.sin(angle) * 3
            else:  # Wave
                x = (i - ui.ball_count / 2) * 1.5
                z = math.sin(i + t * 2) * 2 if ui.animate else 0

            # Y position (bounce)
            phase = i * 0.5
            y = 1 + bounce * abs(math.sin(t * speed + phase))

            # Color
            if ui.rainbow_mode:
                hue = (i / ui.ball_count + t * 0.1) % 1.0
                # Simple HSV to RGB
                h = hue * 6
                c = 1.0
                x_c = c * (1 - abs(h % 2 - 1))
                if h < 1: color = (c, x_c, 0)
                elif h < 2: color = (x_c, c, 0)
                elif h < 3: color = (0, c, x_c)
                elif h < 4: color = (0, x_c, c)
                elif h < 5: color = (x_c, 0, c)
                else: color = (c, 0, x_c)
            else:
                color = tuple(ui.ball_color)

            # Render all shape types at animated positions (keeps renderer updating)
            # Hidden shapes animate below ground so they stay "warm"
            rot = [0, 0, 0, 1]
            visible_pos = (x, y, z)
            hidden_y = -100 + y  # Still animates, but below ground

            # Sphere
            renderer.render_sphere(f"sphere_{i}",
                visible_pos if ui.current_shape == 0 else (x, hidden_y, z),
                rot, radius=0.5, color=color)

            # Box
            renderer.render_box(f"box_{i}",
                visible_pos if ui.current_shape == 1 else (x, hidden_y - 10, z),
                rot, extents=(0.4, 0.4, 0.4), color=color)

            # Capsule
            renderer.render_capsule(f"capsule_{i}",
                visible_pos if ui.current_shape == 2 else (x, hidden_y - 20, z),
                rot, radius=0.3, half_height=0.4, color=color)

            # Cone
            renderer.render_cone(f"cone_{i}",
                visible_pos if ui.current_shape == 3 else (x, hidden_y - 30, z),
                rot, radius=0.4, half_height=0.5, color=color)

        renderer.end_frame()

    if ui.is_available:
        ui.shutdown()
    renderer.clear()


if __name__ == "__main__":
    main()
