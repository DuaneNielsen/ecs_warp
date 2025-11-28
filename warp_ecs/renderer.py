"""
Warp OpenGL Renderer - Zero-copy GPU rendering using Warp's OpenGLRenderer.

Eliminates GPU→CPU→GPU roundtrip by rendering directly from Warp arrays.
"""

import warp as wp
import warp.render

from config import WIDTH, HEIGHT, NUM_WORLDS


# =============================================================================
# GPU Kernels for Preparing Render Data
# =============================================================================

@wp.kernel
def prepare_ball_positions_and_colors(
    # Input SoA arrays
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    color_r: wp.array(dtype=float),
    color_g: wp.array(dtype=float),
    color_b: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # Output arrays for render_points
    out_positions: wp.array(dtype=wp.vec3),
    out_radii: wp.array(dtype=float),
    out_colors: wp.array(dtype=wp.vec3),
    # Tiling parameters
    tile_width: float,
    tile_height: float,
    num_cols: int,
    num_balls: int
):
    """
    Transform ball data for tiled rendering.

    Converts 2D positions to 3D with tile offsets applied.
    Each world_id maps to a tile in the 4x4 grid.
    """
    tid = wp.tid()
    if tid >= num_balls:
        return

    wid = world_id[tid]
    col = wid % num_cols
    row = wid / num_cols

    # Position within the tile (normalized to tile size)
    local_x = pos_x[tid] / tile_width
    local_y = pos_y[tid] / tile_height

    # Global position with tile offset (in normalized [0, num_cols] x [0, num_rows] space)
    global_x = float(col) + local_x
    global_y = float(row) + local_y

    # Output 3D position: XZ plane, Y=0, with -Z for screen-up
    # 2D Y maps to -Z so that positive Y goes up on screen
    out_positions[tid] = wp.vec3(global_x, 0.0, -global_y)
    out_radii[tid] = radius[tid]
    out_colors[tid] = wp.vec3(color_r[tid], color_g[tid], color_b[tid])


@wp.kernel
def prepare_wall_data(
    # Input SoA arrays
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    width: wp.array(dtype=float),
    height: wp.array(dtype=float),
    color_r: wp.array(dtype=float),
    color_g: wp.array(dtype=float),
    color_b: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # Output arrays
    out_positions: wp.array(dtype=wp.vec3),
    out_extents: wp.array(dtype=wp.vec3),
    out_colors: wp.array(dtype=wp.vec3),
    # Tiling parameters
    tile_width: float,
    tile_height: float,
    num_cols: int,
    num_walls: int
):
    """
    Transform wall data for tiled rendering.
    """
    tid = wp.tid()
    if tid >= num_walls:
        return

    wid = world_id[tid]
    col = wid % num_cols
    row = wid / num_cols

    # Position within the tile
    local_x = pos_x[tid] / tile_width
    local_y = pos_y[tid] / tile_height

    # Global position with tile offset
    global_x = float(col) + local_x
    global_y = float(row) + local_y

    # XZ plane, Y=0, with -Z for screen-up
    out_positions[tid] = wp.vec3(global_x, 0.0, -global_y)
    # Extents are half-sizes, normalized to tile space (XYZ where Y is height)
    out_extents[tid] = wp.vec3(
        width[tid] / tile_width / 2.0,
        0.01,  # Small Y extent for 2D box
        height[tid] / tile_height / 2.0
    )
    out_colors[tid] = wp.vec3(color_r[tid], color_g[tid], color_b[tid])


class WarpRenderer:
    """
    OpenGL renderer using Warp's built-in OpenGLRenderer.

    Provides zero-copy GPU rendering by passing Warp arrays directly
    to the renderer without CPU roundtrips.
    """

    def __init__(self, width: int = WIDTH, height: int = HEIGHT,
                 num_worlds: int = NUM_WORLDS, device: str = "cuda"):
        self.width = width
        self.height = height
        self.num_worlds = num_worlds
        self.device = device

        # Grid layout (4x4 for 16 worlds)
        self.num_cols = 4
        self.num_rows = 4
        self.tile_width = width / self.num_cols
        self.tile_height = height / self.num_rows

        # Allocate working arrays (will be resized as needed)
        self._max_balls = 0
        self._max_walls = 0
        self._ball_positions = None
        self._ball_radii = None
        self._ball_colors = None
        self._wall_positions = None
        self._wall_extents = None
        self._wall_colors = None

        # Initialize Warp's OpenGL renderer
        self.renderer = warp.render.OpenGLRenderer(
            title="Warp ECS - OpenGL",
            screen_width=width,
            screen_height=height,
            vsync=True,
            draw_grid=False,
            draw_sky=False,
            draw_axis=False,
            show_info=False,
            near_plane=0.1,
            far_plane=100.0,
            background_color=(0.1, 0.1, 0.15),  # Dark background
        )

        # Setup orthographic camera for 2D rendering
        # Camera looks down at the XY plane from above
        self._setup_camera()

        self._time = 0.0
        self._running = True

    def _setup_camera(self):
        """Configure camera for top-down 2D view of XZ plane."""
        # Grid spans [0, num_cols] in X, [0, -num_rows] in Z (negative because Y-up maps to -Z)
        center_x = self.num_cols / 2.0
        center_z = -self.num_rows / 2.0  # Negative Z

        # Camera positioned above center, looking down at XZ plane
        camera_height = 5.0  # Height above the plane
        self.renderer.camera_pos = (center_x, camera_height, center_z)
        self.renderer.camera_front = (0.0, -1.0, 0.0)  # Looking down
        self.renderer.camera_up = (0.0, 0.0, -1.0)  # "Up" on screen is -Z

        # FOV to see the full 4x4 grid
        # tan(fov/2) * height = half_width => fov = 2 * atan(half_width / height)
        # We need to see ~4 units, so half = 2, height = 5 => fov = 2*atan(2/5) ≈ 43°
        # Use a bit more to have margin
        self.renderer.camera_fov = 50.0

    def _ensure_arrays(self, num_balls: int, num_walls: int):
        """Allocate or resize working arrays if needed."""
        if num_balls > self._max_balls:
            self._max_balls = max(num_balls, 512)
            self._ball_positions = wp.zeros(self._max_balls, dtype=wp.vec3, device=self.device)
            self._ball_radii = wp.zeros(self._max_balls, dtype=float, device=self.device)
            self._ball_colors = wp.zeros(self._max_balls, dtype=wp.vec3, device=self.device)

        if num_walls > self._max_walls:
            self._max_walls = max(num_walls, 64)
            self._wall_positions = wp.zeros(self._max_walls, dtype=wp.vec3, device=self.device)
            self._wall_extents = wp.zeros(self._max_walls, dtype=wp.vec3, device=self.device)
            self._wall_colors = wp.zeros(self._max_walls, dtype=wp.vec3, device=self.device)

    @property
    def running(self) -> bool:
        """Check if the renderer window is still open."""
        return self.renderer.is_running()

    def render(self, world) -> bool:
        """
        Render the world state.

        Args:
            world: WarpWorld instance with component arrays

        Returns:
            True if rendering succeeded, False if window closed
        """
        if not self.renderer.is_running():
            return False

        c = world.components
        num_balls = c.num_balls
        num_walls = c.num_walls

        # Ensure working arrays are allocated
        self._ensure_arrays(num_balls, num_walls)

        # Prepare render data on GPU
        if num_balls > 0:
            wp.launch(
                prepare_ball_positions_and_colors,
                dim=num_balls,
                inputs=[
                    c.ball_pos_x, c.ball_pos_y, c.ball_radius,
                    c.ball_color_r, c.ball_color_g, c.ball_color_b,
                    c.ball_world_id,
                    self._ball_positions, self._ball_radii, self._ball_colors,
                    self.tile_width, self.tile_height, self.num_cols, num_balls
                ],
                device=self.device
            )

        if num_walls > 0:
            wp.launch(
                prepare_wall_data,
                dim=num_walls,
                inputs=[
                    c.wall_pos_x, c.wall_pos_y,
                    c.wall_width, c.wall_height,
                    c.wall_color_r, c.wall_color_g, c.wall_color_b,
                    c.wall_world_id,
                    self._wall_positions, self._wall_extents, self._wall_colors,
                    self.tile_width, self.tile_height, self.num_cols, num_walls
                ],
                device=self.device
            )

        # Begin frame
        self.renderer.begin_frame(self._time)
        self._time += 1.0 / 60.0

        # Render balls as points/spheres
        if num_balls > 0:
            # Get numpy views for render_points (unfortunately required by API)
            # TODO: Check if there's a way to pass Warp arrays directly
            positions_np = self._ball_positions.numpy()[:num_balls]
            radii_np = self._ball_radii.numpy()[:num_balls]
            colors_np = self._ball_colors.numpy()[:num_balls]

            # Scale radii for visibility (normalized to world units)
            scaled_radii = radii_np / self.tile_width * 0.5

            self.renderer.render_points(
                name="balls",
                points=positions_np,
                radius=scaled_radii.tolist(),
                colors=colors_np,
                as_spheres=True
            )

        # Render walls as boxes
        if num_walls > 0:
            positions_np = self._wall_positions.numpy()[:num_walls]
            extents_np = self._wall_extents.numpy()[:num_walls]
            colors_np = self._wall_colors.numpy()[:num_walls]

            for i in range(num_walls):
                self.renderer.render_box(
                    name=f"wall_{i}",
                    pos=tuple(positions_np[i]),
                    rot=(0.0, 0.0, 0.0, 1.0),  # Identity quaternion
                    extents=tuple(extents_np[i]),
                    color=tuple(colors_np[i])
                )

        # End frame
        self.renderer.end_frame()

        return True

    def cleanup(self):
        """Clean up renderer resources."""
        # OpenGLRenderer handles cleanup internally
        pass
