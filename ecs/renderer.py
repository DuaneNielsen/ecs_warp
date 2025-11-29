"""
Tiled Renderer for ECS system.

Separates rendering concerns from ECS logic.
Handles per-world viewports, camera setup, and tile borders.
"""

from typing import List, Dict, Tuple, Optional, Callable
import numpy as np
import warp as wp
import warp.render

import pyglet
from pyglet import shapes
from pyglet.math import Mat4 as PyMat4, Vec3 as PyVec3


class TiledRenderer:
    """
    Manages tiled rendering with per-world viewports.
    Each world gets its own tile in the grid layout.
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        num_worlds: int = 64,
        grid_cols: int = 8,
        grid_rows: int = 8,
        scale: float = 0.01,
        title: str = "ECS Tiled Renderer",
        vsync: bool = False,
        background_color: Tuple[float, float, float] = (0.1, 0.1, 0.15),
    ):
        self.width = width
        self.height = height
        self.num_worlds = num_worlds
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.scale = scale

        self.tile_width = width // grid_cols
        self.tile_height = height // grid_rows

        # Instance tracking per world
        self._world_instances: Dict[int, List[int]] = {i: [] for i in range(num_worlds)}
        self._instance_map: Dict[str, int] = {}

        # Body registration order (walls first, then balls)
        self._body_names: List[str] = []
        self._body_to_world: Dict[str, int] = {}

        # Pending shape creation (batched)
        self._pending_walls: List[Tuple[str, str, Tuple, Tuple, int]] = []
        self._pending_balls: List[Tuple[str, str, float, Tuple, int]] = []

        # Create OpenGL renderer
        self._renderer = warp.render.OpenGLRenderer(
            title=title,
            screen_width=width,
            screen_height=height,
            vsync=vsync,
            draw_grid=False,
            draw_axis=False,
            show_info=True,
            background_color=background_color,
        )

        # Setup tile borders
        self._setup_borders()

        # Compute view/projection matrices
        self._setup_matrices()

    def _setup_borders(self) -> None:
        """Create tile border lines for visual separation."""
        self._border_batch = pyglet.graphics.Batch()
        self._border_lines = []

        border_color = (80, 80, 100)
        line_thickness = 2

        # Vertical lines
        for col in range(self.grid_cols + 1):
            x = col * self.tile_width
            line = shapes.Line(
                x, 0, x, self.height,
                thickness=line_thickness,
                color=border_color,
                batch=self._border_batch
            )
            self._border_lines.append(line)

        # Horizontal lines
        for row in range(self.grid_rows + 1):
            y = row * self.tile_height
            line = shapes.Line(
                0, y, self.width, y,
                thickness=line_thickness,
                color=border_color,
                batch=self._border_batch
            )
            self._border_lines.append(line)

        # Register border drawing callback
        self._renderer.render_2d_callbacks.append(self._draw_borders)

    def _draw_borders(self) -> None:
        """Draw tile borders (called as 2D overlay)."""
        import pyglet.gl as gl
        gl.glViewport(0, 0, self.width, self.height)
        self._border_batch.draw()

    def _setup_matrices(self) -> None:
        """Setup view and projection matrices for tiled rendering."""
        cam_height = 5.0
        view_matrix = np.array(PyMat4.look_at(
            position=PyVec3(0.0, cam_height, 0.001),
            target=PyVec3(0.0, 0.0, 0.0),
            up=PyVec3(0.0, 0.0, 1.0)
        )).flatten()

        half_w = (self.tile_width / 2) * self.scale * 1.1
        half_h = (self.tile_height / 2) * self.scale * 1.1
        proj_matrix = np.array(PyMat4.orthogonal_projection(
            left=-half_w, right=half_w,
            bottom=-half_h, top=half_h,
            z_near=0.1, z_far=100.0
        )).flatten()

        self._view_matrices = [view_matrix] * self.num_worlds
        self._projection_matrices = [proj_matrix] * self.num_worlds

    def register_body(self, name: str, world_id: int) -> None:
        """Register a body for a specific world."""
        self._renderer.register_body(name)
        self._body_names.append(name)
        self._body_to_world[name] = world_id

    def add_wall(
        self,
        name: str,
        world_id: int,
        extents: Tuple[float, float, float],
        color: Tuple[float, float, float],
    ) -> None:
        """Queue a wall shape for batched creation."""
        body_name = f"{name}_body"
        self.register_body(body_name, world_id)
        self._pending_walls.append((name, body_name, extents, color, world_id))

    def add_ball(
        self,
        name: str,
        world_id: int,
        radius: float,
        color: Tuple[float, float, float],
    ) -> None:
        """Queue a ball shape for batched creation."""
        body_name = f"{name}_body"
        self.register_body(body_name, world_id)
        self._pending_balls.append((name, body_name, radius, color, world_id))

    def finalize(self) -> None:
        """Create all shapes in a single batch and setup tiled rendering."""
        # Create all shapes in one begin_frame/end_frame block
        self._renderer.begin_frame(0.0)

        # Create walls first
        for name, body_name, extents, color, world_id in self._pending_walls:
            self._renderer.render_box(
                name=name,
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                extents=extents,
                color=color,
                parent_body=body_name,
            )

        # Create balls
        for name, body_name, radius, color, world_id in self._pending_balls:
            self._renderer.render_sphere(
                name=name,
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                radius=radius,
                color=color,
                parent_body=body_name,
            )

        self._renderer.end_frame()

        # Collect instance IDs for walls
        for name, body_name, extents, color, world_id in self._pending_walls:
            instance_id = self._renderer._instances[name][0]
            self._instance_map[name] = instance_id
            self._world_instances[world_id].append(instance_id)

        # Collect instance IDs for balls
        for name, body_name, radius, color, world_id in self._pending_balls:
            instance_id = self._renderer._instances[name][0]
            self._instance_map[name] = instance_id
            self._world_instances[world_id].append(instance_id)

        # Setup tiled rendering
        tile_instances = [
            self._world_instances[wid]
            for wid in range(self.num_worlds)
        ]

        self._renderer.setup_tiled_rendering(
            instances=tile_instances,
            tile_width=self.tile_width,
            tile_height=self.tile_height,
            tile_ncols=self.grid_cols,
            tile_nrows=self.grid_rows,
            view_matrices=self._view_matrices,
            projection_matrices=self._projection_matrices,
        )

        # Clear pending lists
        self._pending_walls.clear()
        self._pending_balls.clear()

    def update_transforms(self, transforms: wp.array) -> None:
        """Update all body transforms from GPU array."""
        self._renderer.update_body_transforms(transforms)

    def begin_frame(self, time: float) -> None:
        """Begin a render frame."""
        self._renderer.begin_frame(time)

    def end_frame(self) -> None:
        """End the render frame."""
        self._renderer.end_frame()

    def is_running(self) -> bool:
        """Check if renderer window is still open."""
        return self._renderer.is_running()

    @property
    def num_bodies(self) -> int:
        """Total number of registered bodies."""
        return len(self._body_names)

    def get_world_instance_count(self, world_id: int) -> int:
        """Get number of instances in a world."""
        return len(self._world_instances[world_id])
