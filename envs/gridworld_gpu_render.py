"""
GPU-accelerated gridworld renderer using Warp kernels and pyglet.

Renders Layer (dense terrain) and Positions (sparse entities) to a pixel buffer,
then displays via OpenGL texture. Supports tiled layout for multiple worlds.
"""

from dataclasses import dataclass
from typing import Optional
import numpy as np
import warp as wp

try:
    import pyglet
    HAS_PYGLET = True
except ImportError:
    HAS_PYGLET = False

from envs.gridworld import (
    Layer, Positions, Config, State,
    TERRAIN_EMPTY, TERRAIN_WALL, TERRAIN_LAVA,
)


@dataclass
class TileAsset:
    """A simple colored square asset for rendering grid cells.

    Args:
        color: RGBA tuple (0-255 per channel)
    """
    color: tuple[int, int, int, int]

    # Future: sprite_id, texture_coords for sprite-based rendering


# Default assets for gridworld terrain types
DEFAULT_TERRAIN_ASSETS = {
    TERRAIN_EMPTY: TileAsset((40, 40, 40, 255)),
    TERRAIN_WALL: TileAsset((100, 100, 100, 255)),
    TERRAIN_LAVA: TileAsset((200, 50, 30, 255)),
}
DEFAULT_AGENT_ASSET = TileAsset((50, 150, 250, 255))  # blue
DEFAULT_GOAL_ASSET = TileAsset((50, 200, 50, 255))    # green


# =============================================================================
# Warp Kernels
# =============================================================================

@wp.kernel
def render_layer_kernel(
    layer_data: wp.array2d(dtype=wp.int32),
    pixel_buffer: wp.array3d(dtype=wp.uint8),
    asset_colors: wp.array2d(dtype=wp.uint8),
    grid_width: int,
    grid_height: int,
    tile_size: int,
    grid_cols: int,
    border_width: int,
    world_pixel_width: int,
    world_pixel_height: int,
):
    """Render terrain layer to pixel buffer.

    2D kernel: (num_worlds, grid_cells)
    Each thread writes tile_size × tile_size pixels for one cell.
    """
    world_idx, cell_idx = wp.tid()

    # Cell coordinates
    cell_x = cell_idx % grid_width
    cell_y = cell_idx // grid_width

    # World tile position in grid
    tile_col = world_idx % grid_cols
    tile_row = world_idx // grid_cols

    # Pixel offset for this world (including borders)
    world_offset_x = tile_col * (world_pixel_width + border_width)
    world_offset_y = tile_row * (world_pixel_height + border_width)

    # Get terrain type for this cell
    terrain_type = layer_data[world_idx, cell_idx]

    # Write pixels for this cell (tile_size × tile_size)
    for py in range(tile_size):
        for px in range(tile_size):
            # Flip y for screen coordinates (0 at bottom in grid, 0 at top in image)
            pixel_x = world_offset_x + cell_x * tile_size + px
            pixel_y = world_offset_y + (grid_height - 1 - cell_y) * tile_size + py

            # Copy color from asset
            pixel_buffer[pixel_y, pixel_x, 0] = asset_colors[terrain_type, 0]
            pixel_buffer[pixel_y, pixel_x, 1] = asset_colors[terrain_type, 1]
            pixel_buffer[pixel_y, pixel_x, 2] = asset_colors[terrain_type, 2]
            pixel_buffer[pixel_y, pixel_x, 3] = asset_colors[terrain_type, 3]


@wp.kernel
def render_positions_kernel(
    pos_x: wp.array2d(dtype=wp.int32),
    pos_y: wp.array2d(dtype=wp.int32),
    pos_count: wp.array(dtype=wp.int32),
    pixel_buffer: wp.array3d(dtype=wp.uint8),
    asset_colors: wp.array2d(dtype=wp.uint8),
    grid_width: int,
    grid_height: int,
    tile_size: int,
    grid_cols: int,
    border_width: int,
    world_pixel_width: int,
    world_pixel_height: int,
    per_position_colors: int,
):
    """Render positions to pixel buffer (overlay on terrain).

    2D kernel: (num_worlds, max_positions)
    Each thread writes tile_size × tile_size pixels for one position.
    """
    world_idx, pos_idx = wp.tid()

    # Skip if this position doesn't exist
    if pos_idx >= pos_count[world_idx]:
        return

    # Get position
    x = pos_x[world_idx, pos_idx]
    y = pos_y[world_idx, pos_idx]

    # World tile position in grid
    tile_col = world_idx % grid_cols
    tile_row = world_idx // grid_cols

    # Pixel offset for this world (including borders)
    world_offset_x = tile_col * (world_pixel_width + border_width)
    world_offset_y = tile_row * (world_pixel_height + border_width)

    # Select color (per-position or single)
    color_idx = pos_idx if per_position_colors == 1 else 0

    # Write pixels for this position (tile_size × tile_size)
    for py in range(tile_size):
        for px in range(tile_size):
            # Flip y for screen coordinates
            pixel_x = world_offset_x + x * tile_size + px
            pixel_y = world_offset_y + (grid_height - 1 - y) * tile_size + py

            # Copy color from asset
            pixel_buffer[pixel_y, pixel_x, 0] = asset_colors[color_idx, 0]
            pixel_buffer[pixel_y, pixel_x, 1] = asset_colors[color_idx, 1]
            pixel_buffer[pixel_y, pixel_x, 2] = asset_colors[color_idx, 2]
            pixel_buffer[pixel_y, pixel_x, 3] = asset_colors[color_idx, 3]


@wp.kernel
def clear_buffer_kernel(
    pixel_buffer: wp.array3d(dtype=wp.uint8),
    color: wp.vec4b,
):
    """Clear pixel buffer to a solid color."""
    y, x = wp.tid()
    pixel_buffer[y, x, 0] = wp.uint8(color[0])
    pixel_buffer[y, x, 1] = wp.uint8(color[1])
    pixel_buffer[y, x, 2] = wp.uint8(color[2])
    pixel_buffer[y, x, 3] = wp.uint8(color[3])


# =============================================================================
# GridRenderer Class
# =============================================================================

class GridRenderer:
    """GPU-accelerated renderer for gridworld environments.

    Renders terrain layers and entity positions to a pixel buffer using Warp
    kernels, then displays via pyglet/OpenGL.

    Args:
        config: Gridworld Config (provides grid_width, grid_height, num_worlds)
        tile_size: Pixels per cell (default 8)
        grid_cols: Worlds per row in tiled layout (default: auto)
        border_width: Pixels between worlds (default 2)
        background: Background RGBA color (default dark gray)
        title: Window title

    Example:
        renderer = GridRenderer(config, tile_size=8, grid_cols=4)

        # Render loop (uses default assets)
        while renderer.is_running():
            renderer.render(state)

        # Or with custom assets:
        while renderer.is_running():
            renderer.clear()
            renderer.draw_layer(state.terrain, renderer.config, terrain_assets)
            renderer.draw_positions(state.pos, renderer.config, agent_asset)
            renderer.present()
    """

    def __init__(
        self,
        config: Config,
        tile_size: int = 8,
        grid_cols: Optional[int] = None,
        border_width: int = 2,
        background: tuple[int, int, int, int] = (30, 30, 30, 255),
        title: str = "Gridworld",
    ):
        if not HAS_PYGLET:
            raise ImportError("pyglet is required for GridRenderer")

        self.config = config
        self.grid_width = config.grid_width
        self.grid_height = config.grid_height
        self.num_worlds = config.num_worlds
        self.tile_size = tile_size
        self.border_width = border_width
        self.background = background

        # Calculate grid layout
        if grid_cols is None:
            grid_cols = int(np.ceil(np.sqrt(self.num_worlds)))
        self.grid_cols = grid_cols
        self.grid_rows = int(np.ceil(self.num_worlds / grid_cols))

        # Calculate pixel dimensions
        self.world_pixel_width = self.grid_width * tile_size
        self.world_pixel_height = self.grid_height * tile_size

        # Total image size (including borders between worlds, not on edges)
        self.total_width = (
            self.grid_cols * self.world_pixel_width +
            (self.grid_cols - 1) * border_width
        )
        self.total_height = (
            self.grid_rows * self.world_pixel_height +
            (self.grid_rows - 1) * border_width
        )

        # Allocate GPU pixel buffer
        self.pixel_buffer = wp.zeros(
            (self.total_height, self.total_width, 4),
            dtype=wp.uint8
        )

        # Create pyglet window
        self.window = pyglet.window.Window(
            width=self.total_width,
            height=self.total_height,
            caption=title,
            resizable=False,
            style=pyglet.window.Window.WINDOW_STYLE_TOOL,  # Tool windows stay on top
        )

        # Cache for asset color arrays
        self._asset_color_cache: dict[int, wp.array] = {}

        # Register window close handler
        @self.window.event
        def on_close():
            self._running = False

        self._running = True

    def is_running(self) -> bool:
        """Check if the renderer window is still open."""
        return self._running and not self.window.has_exit

    def clear(self, color: Optional[tuple[int, int, int, int]] = None):
        """Clear the pixel buffer to background color."""
        if color is None:
            color = self.background

        color_vec = wp.vec4b(color[0], color[1], color[2], color[3])
        wp.launch(
            clear_buffer_kernel,
            dim=(self.total_height, self.total_width),
            inputs=[self.pixel_buffer, color_vec],
        )

    def draw_layer(
        self,
        layer: Layer,
        config: Config,
        tile_assets: dict[int, TileAsset],
    ):
        """Draw a terrain layer using the specified assets per terrain type.

        Args:
            layer: Layer struct with terrain data
            config: Gridworld config
            tile_assets: Dict mapping terrain type (int) to TileAsset
        """
        # Build asset color array
        max_type = max(tile_assets.keys()) + 1
        colors_np = np.zeros((max_type, 4), dtype=np.uint8)
        for terrain_type, asset in tile_assets.items():
            colors_np[terrain_type] = asset.color

        # Cache or create GPU array
        cache_key = id(tile_assets)
        if cache_key not in self._asset_color_cache:
            self._asset_color_cache[cache_key] = wp.array(colors_np, dtype=wp.uint8)
        asset_colors = self._asset_color_cache[cache_key]

        # Launch kernel
        grid_cells = config.grid_width * config.grid_height
        wp.launch(
            render_layer_kernel,
            dim=(self.num_worlds, grid_cells),
            inputs=[
                layer.data,
                self.pixel_buffer,
                asset_colors,
                config.grid_width,
                config.grid_height,
                self.tile_size,
                self.grid_cols,
                self.border_width,
                self.world_pixel_width,
                self.world_pixel_height,
            ],
        )

    def draw_positions(
        self,
        positions: Positions,
        config: Config,
        asset: TileAsset | list[TileAsset],
    ):
        """Draw positions (entities) using the specified asset(s).

        Args:
            positions: Positions struct with x, y, count arrays
            config: Gridworld config
            asset: Single TileAsset for all positions, or list of assets
                   (one per position index)
        """
        # Build asset color array
        if isinstance(asset, TileAsset):
            colors_np = np.array([asset.color], dtype=np.uint8)
            per_position_colors = 0
        else:
            colors_np = np.array([a.color for a in asset], dtype=np.uint8)
            per_position_colors = 1

        # Create GPU array (not cached since positions may change)
        asset_colors = wp.array(colors_np, dtype=wp.uint8)

        # Get max positions from array shape
        max_positions = positions.x.shape[1]

        # Launch kernel
        wp.launch(
            render_positions_kernel,
            dim=(self.num_worlds, max_positions),
            inputs=[
                positions.x,
                positions.y,
                positions.count,
                self.pixel_buffer,
                asset_colors,
                config.grid_width,
                config.grid_height,
                self.tile_size,
                self.grid_cols,
                self.border_width,
                self.world_pixel_width,
                self.world_pixel_height,
                per_position_colors,
            ],
        )

    def present(self):
        """Display the pixel buffer to the window."""
        # Dispatch pyglet events
        self.window.dispatch_events()

        if not self.is_running():
            return

        # Make this window the active OpenGL context (required for multiple windows)
        self.window.switch_to()

        # Copy pixel buffer to numpy (GPU -> CPU)
        pixels_np = self.pixel_buffer.numpy()

        # Flip vertically for pyglet (pyglet expects bottom-up)
        pixels_np = np.ascontiguousarray(np.flipud(pixels_np))

        # Create pyglet ImageData and blit to window
        image_data = pyglet.image.ImageData(
            self.total_width,
            self.total_height,
            'RGBA',
            pixels_np.tobytes(),
        )

        self.window.clear()
        image_data.blit(0, 0)
        self.window.flip()

    def render(
        self,
        state: State,
        terrain_assets: Optional[dict[int, TileAsset]] = None,
        agent_asset: Optional[TileAsset] = None,
        goal_asset: Optional[TileAsset] = None,
    ):
        """Render a complete frame with terrain, goals, and agents.

        Convenience method that calls clear, draw_layer, draw_positions, present.

        Args:
            state: Current gridworld state
            terrain_assets: Optional custom terrain assets (default: DEFAULT_TERRAIN_ASSETS)
            agent_asset: Optional custom agent asset (default: DEFAULT_AGENT_ASSET)
            goal_asset: Optional custom goal asset (default: DEFAULT_GOAL_ASSET)
        """
        if terrain_assets is None:
            terrain_assets = DEFAULT_TERRAIN_ASSETS
        if agent_asset is None:
            agent_asset = DEFAULT_AGENT_ASSET
        if goal_asset is None:
            goal_asset = DEFAULT_GOAL_ASSET

        self.clear()
        self.draw_layer(state.terrain, self.config, terrain_assets)
        self.draw_positions(state.goals, self.config, goal_asset)
        self.draw_positions(state.pos, self.config, agent_asset)
        self.present()

    def close(self):
        """Close the renderer window."""
        self._running = False
        self.window.close()
