"""
OpenGL Renderer

Generic asset-based renderer using Warp's OpenGLRenderer.
Draws asset instances at given transforms. No app-specific knowledge.
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Set
import numpy as np
import warp as wp
import warp.render

from core.asset import (
    Asset, AssetType, AssetLibrary,
    SphereAsset, BoxAsset, PlaneAsset, SpriteAsset, MeshAsset,
)

try:
    import pyglet
    from pyglet import shapes, text
    from pyglet.math import Mat4 as PyMat4, Vec3 as PyVec3
    HAS_PYGLET = True
except ImportError:
    HAS_PYGLET = False


@dataclass
class TileConfig:
    """Configuration for tiled rendering."""
    num_tiles: int
    tile_width: int
    tile_height: int
    grid_cols: int
    grid_rows: int
    draw_borders: bool = True
    border_color: Tuple[int, int, int] = (80, 80, 100)
    border_thickness: int = 2


@dataclass
class Instance:
    """A renderable instance (asset + transform slot)."""
    instance_id: int
    asset_id: int
    body_name: str
    color: Tuple[float, float, float]
    tile_id: int  # Which tile this instance belongs to


class OpenGLRenderer:
    """
    Generic asset-based renderer.

    Usage:
        renderer = OpenGLRenderer(width=1920, height=1080)

        # Register assets
        renderer.register_asset(sphere_asset, color=(1, 0, 0))
        renderer.register_asset(box_asset, color=(0.5, 0.5, 0.5))

        # Create instances (returns instance IDs)
        ball_ids = renderer.create_instances(sphere_asset.id, count=100, tile_id=0)
        wall_ids = renderer.create_instances(box_asset.id, count=4, tile_id=0)

        # Finalize setup
        renderer.finalize()

        # Each frame:
        renderer.update_transforms(transforms_gpu_array)
        renderer.render(time)
    """

    def __init__(
        self,
        width: int = 1920,
        height: int = 1080,
        title: str = "ECS Renderer",
        vsync: bool = False,
        background_color: Tuple[float, float, float] = (0.1, 0.1, 0.15),
        tile_config: Optional[TileConfig] = None,
        camera_height: float = 500.0,
        headless: bool = False,
        world_bounds: Optional[Tuple[float, float]] = None,
    ):
        self.width = width
        self.height = height
        self.camera_height = camera_height
        self.tile_config = tile_config
        self.headless = headless
        self.world_bounds = world_bounds  # (half_w, half_h) in physics units

        # Asset registry
        self._assets: Dict[int, Asset] = {}
        self._asset_colors: Dict[int, Tuple[float, float, float]] = {}

        # Instance management
        self._instances: List[Instance] = []
        self._next_instance_id: int = 0
        self._instance_ids_by_asset: Dict[int, List[int]] = {}
        self._instance_ids_by_tile: Dict[int, List[int]] = {}

        # Body names for transform updates
        self._body_names: List[str] = []

        # Warp renderer
        self._renderer = warp.render.OpenGLRenderer(
            title=title,
            screen_width=width,
            screen_height=height,
            vsync=vsync,
            draw_grid=False,
            draw_axis=False,
            draw_sky=False,
            show_info=True,
            background_color=background_color,
            headless=headless,
        )

        # Set light direction for top-down view
        # Camera looks from -Y toward origin, so surfaces visible have normals toward -Y
        # Light direction in shader is toward the light source
        # Mirror the default direction (0.2, 0.8, 0.3) by negating Y
        self._set_sun_direction(0.2, -0.8, 0.3)

        # Tile border rendering
        self._border_batch = None
        self._border_lines = []

        # Tile text labels
        self._label_batch = None
        self._tile_labels: List[any] = []  # pyglet.text.Label objects

        if tile_config and tile_config.draw_borders and HAS_PYGLET and not headless:
            self._setup_tile_borders()

        # View/projection setup
        self._setup_camera()

    def _set_sun_direction(self, x: float, y: float, z: float) -> None:
        """Set the sun/light direction and update the shader uniform."""
        import pyglet.gl as gl

        # Normalize the direction
        length = (x*x + y*y + z*z) ** 0.5
        if length > 0:
            x, y, z = x/length, y/length, z/length

        # Update the internal state
        self._renderer._sun_direction = np.array([x, y, z])

        # Update the shader uniform
        # Need to use the shader and set the uniform
        shader = self._renderer._shape_shader
        gl.glUseProgram(shader.id)

        # Create a buffer for the string (Warp's approach)
        loc = gl.glGetUniformLocation(shader.id, b"sunDirection")
        gl.glUniform3f(loc, x, y, z)

        gl.glUseProgram(0)

    def _setup_tile_borders(self) -> None:
        """Create tile border lines."""
        tc = self.tile_config
        self._border_batch = pyglet.graphics.Batch()

        # Vertical lines
        for col in range(tc.grid_cols + 1):
            x = col * tc.tile_width
            line = shapes.Line(
                x, 0, x, self.height,
                thickness=tc.border_thickness,
                color=tc.border_color,
                batch=self._border_batch,
            )
            self._border_lines.append(line)

        # Horizontal lines
        for row in range(tc.grid_rows + 1):
            y = row * tc.tile_height
            line = shapes.Line(
                0, y, self.width, y,
                thickness=tc.border_thickness,
                color=tc.border_color,
                batch=self._border_batch,
            )
            self._border_lines.append(line)

        self._renderer.render_2d_callbacks.append(self._draw_borders)

    def _draw_borders(self) -> None:
        """Draw tile borders."""
        import pyglet.gl as gl
        gl.glViewport(0, 0, self.width, self.height)
        self._border_batch.draw()

    def create_tile_labels(
        self,
        font_name: str = "Arial",
        font_size: int = 14,
        color: Tuple[int, int, int, int] = (255, 255, 255, 255),
        y_offset: int = 5,
    ) -> None:
        """
        Create text labels for each tile (centered at top).

        Args:
            font_name: Font to use
            font_size: Font size in points
            color: RGBA color tuple
            y_offset: Pixels from top of tile
        """
        if not HAS_PYGLET or not self.tile_config or self.headless:
            return

        tc = self.tile_config
        self._label_batch = pyglet.graphics.Batch()

        for tile_id in range(tc.num_tiles):
            # Warp uses column-major ordering: for i in range(ncols) for j in range(nrows)
            col = tile_id // tc.grid_rows
            row = tile_id % tc.grid_rows

            # Center of tile, near top (pyglet y=0 is bottom, same as OpenGL)
            x = col * tc.tile_width + tc.tile_width // 2
            y = (row + 1) * tc.tile_height - y_offset - font_size

            label = text.Label(
                "",
                font_name=font_name,
                font_size=font_size,
                x=x,
                y=y,
                anchor_x="center",
                anchor_y="top",
                color=color,
                batch=self._label_batch,
            )
            self._tile_labels.append(label)

        # Register draw callback
        self._renderer.render_2d_callbacks.append(self._draw_labels)

    def update_tile_label(self, tile_id: int, label_text: str) -> None:
        """Update the text of a tile's label."""
        if tile_id < len(self._tile_labels):
            self._tile_labels[tile_id].text = label_text

    def _draw_labels(self) -> None:
        """Draw tile labels."""
        if self._label_batch:
            import pyglet.gl as gl
            gl.glViewport(0, 0, self.width, self.height)
            self._label_batch.draw()

    def _render_box_with_color(
        self,
        name: str,
        pos: Tuple[float, float, float],
        rot: Tuple[float, float, float, float],
        extents: Tuple[float, float, float],
        color: Tuple[float, float, float],
        parent_body: str,
    ) -> int:
        """
        Render a box with proper per-instance color support.

        WORKAROUND for Warp bug: render_box doesn't pass colors to add_shape_instance,
        so all boxes with the same extents get the first registered color.

        This method includes color in the geometry hash so different colors
        get different shapes, ensuring correct per-instance colors.
        """
        r = self._renderer

        # Include color in hash (rounded to avoid float precision issues)
        color_key = tuple(round(c * 1000) for c in color)
        geo_hash = hash(("box_colored", tuple(extents), color_key))

        # Check if shape already exists
        if geo_hash in r._shape_geo_hash:
            shape = r._shape_geo_hash[geo_hash]
        else:
            # Create new shape with color
            vertices, indices = r._create_box_mesh(extents)
            shape = r.register_shape(geo_hash, vertices, indices, color1=color, color2=color)

        # Add instance with explicit colors
        body = r._resolve_body_id(parent_body)
        r.add_shape_instance(name, shape, body, pos, rot, color1=color, color2=color)

        return shape

    def _setup_camera(self) -> None:
        """Setup view and projection matrices."""
        if not HAS_PYGLET:
            return

        # Top-down view (looking from -Y so +X is screen right, +Z is screen up)
        self._view_matrix = np.array(PyMat4.look_at(
            position=PyVec3(0.0, -self.camera_height, 0.001),
            target=PyVec3(0.0, 0.0, 0.0),
            up=PyVec3(0.0, 0.0, 1.0),
        )).flatten()

        # Projection: use world_bounds if provided, else tile/screen dimensions
        if self.world_bounds:
            half_w = self.world_bounds[0] * 1.1
            half_h = self.world_bounds[1] * 1.1
        elif self.tile_config:
            tc = self.tile_config
            half_w = (tc.tile_width / 2) * 1.1
            half_h = (tc.tile_height / 2) * 1.1
        else:
            half_w = (self.width / 2) * 1.1
            half_h = (self.height / 2) * 1.1

        self._proj_matrix = np.array(PyMat4.orthogonal_projection(
            left=-half_w, right=half_w,
            bottom=-half_h, top=half_h,
            z_near=0.1, z_far=1000.0,
        )).flatten()

    def register_asset(
        self,
        asset: Asset,
        color: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> None:
        """Register an asset for rendering."""
        self._assets[asset.id] = asset
        self._asset_colors[asset.id] = color
        self._instance_ids_by_asset[asset.id] = []

    def create_instances(
        self,
        asset_id: int,
        count: int,
        tile_id: int = 0,
        colors: Optional[List[Tuple[float, float, float]]] = None,
    ) -> List[int]:
        """
        Create multiple instances of an asset.
        Returns list of instance IDs (indices into transform array).
        """
        if asset_id not in self._assets:
            raise ValueError(f"Asset {asset_id} not registered")

        if tile_id not in self._instance_ids_by_tile:
            self._instance_ids_by_tile[tile_id] = []

        default_color = self._asset_colors[asset_id]
        instance_ids = []

        for i in range(count):
            instance_id = self._next_instance_id
            self._next_instance_id += 1

            color = colors[i] if colors else default_color
            body_name = f"body_{instance_id}"

            instance = Instance(
                instance_id=instance_id,
                asset_id=asset_id,
                body_name=body_name,
                color=color,
                tile_id=tile_id,
            )

            self._instances.append(instance)
            self._body_names.append(body_name)
            self._instance_ids_by_asset[asset_id].append(instance_id)
            self._instance_ids_by_tile[tile_id].append(instance_id)
            instance_ids.append(instance_id)

            # Register body with Warp renderer
            self._renderer.register_body(body_name)

        return instance_ids

    def finalize(self) -> None:
        """Finalize renderer setup. Call after all instances are created."""
        # Create all shapes in one batch
        self._renderer.begin_frame(0.0)

        for instance in self._instances:
            asset = self._assets[instance.asset_id]
            self._create_shape(instance, asset)

        self._renderer.end_frame()

        # Setup tiled rendering if configured
        if self.tile_config:
            self._setup_tiled_rendering()

    def _create_shape(self, instance: Instance, asset: Asset) -> None:
        """Create the visual shape for an instance."""
        shape_name = f"shape_{instance.instance_id}"

        if asset.asset_type == AssetType.SPHERE:
            sphere = asset  # type: SphereAsset
            self._renderer.render_sphere(
                name=shape_name,
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                radius=sphere.radius,
                color=instance.color,
                parent_body=instance.body_name,
            )

        elif asset.asset_type == AssetType.BOX:
            box = asset  # type: BoxAsset
            # WORKAROUND for Warp bug: render_box doesn't pass colors to add_shape_instance
            # We include color in geo_hash to ensure different colors get different shapes
            self._render_box_with_color(
                name=shape_name,
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                extents=box.extents,
                color=instance.color,
                parent_body=instance.body_name,
            )

        elif asset.asset_type == AssetType.PLANE:
            plane = asset  # type: PlaneAsset
            # Render as thin box (using color-aware method)
            self._render_box_with_color(
                name=shape_name,
                pos=(0.0, 0.0, 0.0),
                rot=(0.0, 0.0, 0.0, 1.0),
                extents=(plane.width / 2, 0.01, plane.height / 2),
                color=instance.color,
                parent_body=instance.body_name,
            )

        # TODO: Add SPRITE and MESH support

    def _setup_tiled_rendering(self) -> None:
        """Setup tiled rendering with per-tile viewports."""
        tc = self.tile_config

        # Build instance lists per tile
        tile_instances = []
        for tile_id in range(tc.num_tiles):
            instance_ids = self._instance_ids_by_tile.get(tile_id, [])
            # Get warp renderer instance IDs
            warp_ids = []
            for iid in instance_ids:
                shape_name = f"shape_{iid}"
                if shape_name in self._renderer._instances:
                    warp_ids.append(self._renderer._instances[shape_name][0])
            tile_instances.append(warp_ids)

        # All tiles use same view/projection
        view_matrices = [self._view_matrix] * tc.num_tiles
        proj_matrices = [self._proj_matrix] * tc.num_tiles

        self._renderer.setup_tiled_rendering(
            instances=tile_instances,
            tile_width=tc.tile_width,
            tile_height=tc.tile_height,
            tile_ncols=tc.grid_cols,
            tile_nrows=tc.grid_rows,
            view_matrices=view_matrices,
            projection_matrices=proj_matrices,
        )

    def update_transforms(self, transforms: wp.array) -> None:
        """Update all instance transforms from GPU array."""
        self._renderer.update_body_transforms(transforms)

    def begin_frame(self, time: float) -> None:
        """Begin a frame (for manual frame timing control)."""
        self._renderer.begin_frame(time)

    def render_frame(self, transforms: wp.array) -> None:
        """Update transforms and end frame (call after begin_frame)."""
        self._renderer.update_body_transforms(transforms)
        self._renderer.end_frame()

    def render(self, time: float, transforms: wp.array = None) -> None:
        """Render a frame. Optionally update transforms inside frame timing."""
        self._renderer.begin_frame(time)
        if transforms is not None:
            self._renderer.update_body_transforms(transforms)
        self._renderer.end_frame()

    def is_running(self) -> bool:
        """Check if the renderer window is still open."""
        return self._renderer.is_running()

    @property
    def instance_count(self) -> int:
        """Total number of instances."""
        return len(self._instances)

    def get_instances_for_asset(self, asset_id: int) -> List[int]:
        """Get all instance IDs for a given asset."""
        return self._instance_ids_by_asset.get(asset_id, [])

    def get_instances_for_tile(self, tile_id: int) -> List[int]:
        """Get all instance IDs for a given tile."""
        return self._instance_ids_by_tile.get(tile_id, [])

    # =========================================================================
    # Window and Viewport Management (Facade methods)
    # =========================================================================

    def set_window_size(self, width: int, height: int) -> None:
        """Resize the renderer window."""
        self._renderer.window.set_size(width, height)

    def set_tile_position(self, tile_id: int, x: int, y: int) -> None:
        """
        Set the viewport position for a tile.

        Args:
            tile_id: Which tile to reposition
            x: X offset in pixels from left edge
            y: Y offset in pixels from bottom edge
        """
        self._renderer.update_tile(tile_id=tile_id, tile_position=(x, y))

    def add_overlay_callback(self, callback) -> None:
        """
        Register a callback for 2D overlay rendering.

        The callback will be called after 3D rendering completes.
        It should handle its own GL state setup/restore.

        Args:
            callback: Function with signature () -> None
        """
        self._renderer.render_2d_callbacks.append(callback)

    def register_key_press_callback(self, callback) -> None:
        """
        Register a callback for key press events.

        Args:
            callback: Function with signature (symbol, modifiers) -> None
        """
        self._renderer.register_key_press_callback(callback)

    def register_key_release_callback(self, callback) -> None:
        """
        Register a callback for key release events.

        Args:
            callback: Function with signature (symbol, modifiers) -> None
        """
        window = self._renderer.window

        @window.event
        def on_key_release(symbol, modifiers):
            callback(symbol, modifiers)

    @property
    def window(self):
        """Access the underlying pyglet window (for advanced use)."""
        return self._renderer.window
