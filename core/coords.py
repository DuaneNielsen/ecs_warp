"""
Coordinate Space Transformation System

Decouples physics coordinates from rendering coordinates.

Physics can use any coordinate range optimal for FP precision (e.g., [-1, 1]),
while rendering uses coordinates matching tile/screen dimensions.

Key Concepts:
    - CoordinateSpace: Defines bounds of a 2D coordinate system
    - CoordinateMapper: Maps between physics and render spaces
    - GPU kernels for batch transformation of positions to transforms

Usage:
    # Define coordinate spaces
    physics_space = CoordinateSpace.normalized()  # [-1, 1]
    render_space = CoordinateSpace.from_tile(tile_width, tile_height)

    # Create mapper
    mapper = CoordinateMapper(physics_space, render_space)

    # In World class, use physics coordinates for simulation
    # Before rendering, transform to render coordinates
    mapper.physics_to_transforms_2d(
        physics_x, physics_y, transforms,
        device="cuda"
    )

FP Precision Notes:
    - Using normalized [-1, 1] or [0, 1] coordinates for physics keeps values
      small, maximizing precision for add/multiply operations
    - Render coordinates can be large (e.g., 0-1920 pixels) without loss
      because transformation is done only at render time
    - Velocities, forces, etc. all stay in physics space
"""

from dataclasses import dataclass
from typing import Tuple, Optional
import warp as wp


@dataclass
class CoordinateSpace:
    """
    Defines a 2D coordinate space with bounds.

    The space represents a rectangular region with X in [x_min, x_max]
    and Y in [y_min, y_max].

    Common presets:
        - normalized(): [-1, 1] x [-1, 1] - centered, symmetric
        - unit(): [0, 1] x [0, 1] - positive only
        - centered(half_w, half_h): [-half_w, half_w] x [-half_h, half_h]
        - from_tile(width, height): centered around origin, sized to tile
    """
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    @property
    def width(self) -> float:
        """Width of the coordinate space."""
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        """Height of the coordinate space."""
        return self.y_max - self.y_min

    @property
    def half_width(self) -> float:
        """Half-width (for centered spaces)."""
        return self.width / 2.0

    @property
    def half_height(self) -> float:
        """Half-height (for centered spaces)."""
        return self.height / 2.0

    @property
    def center(self) -> Tuple[float, float]:
        """Center point of the coordinate space."""
        return (
            (self.x_min + self.x_max) / 2.0,
            (self.y_min + self.y_max) / 2.0,
        )

    @property
    def aspect_ratio(self) -> float:
        """Width / height ratio."""
        return self.width / self.height if self.height > 0 else 1.0

    @classmethod
    def normalized(cls) -> "CoordinateSpace":
        """
        Create normalized coordinate space [-1, 1] x [-1, 1].

        Optimal for FP precision - all values near 0.
        """
        return cls(-1.0, 1.0, -1.0, 1.0)

    @classmethod
    def unit(cls) -> "CoordinateSpace":
        """
        Create unit coordinate space [0, 1] x [0, 1].

        Useful for texture-like coordinates or probability spaces.
        """
        return cls(0.0, 1.0, 0.0, 1.0)

    @classmethod
    def centered(cls, half_width: float, half_height: float) -> "CoordinateSpace":
        """
        Create centered coordinate space [-half_w, half_w] x [-half_h, half_h].

        Args:
            half_width: Distance from center to left/right edge
            half_height: Distance from center to top/bottom edge
        """
        return cls(-half_width, half_width, -half_height, half_height)

    @classmethod
    def from_tile(cls, tile_width: int, tile_height: int, margin: float = 0.9) -> "CoordinateSpace":
        """
        Create coordinate space from tile dimensions.

        Centers the space at origin with dimensions derived from tile size.

        Args:
            tile_width: Tile width in pixels
            tile_height: Tile height in pixels
            margin: Scale factor (0.9 = 90% of tile, leaving margin)
        """
        half_w = (tile_width / 2.0) * margin
        half_h = (tile_height / 2.0) * margin
        return cls(-half_w, half_w, -half_h, half_h)

    @classmethod
    def from_physics_and_tile(
        cls,
        physics_space: "CoordinateSpace",
        tile_width: int,
        tile_height: int,
        margin: float = 0.9
    ) -> "CoordinateSpace":
        """
        Create render space that preserves physics aspect ratio while fitting in tile.

        This ensures uniform scaling between physics and render coordinates,
        preventing distortion. The render space will be centered in the tile
        and fit the physics aspect ratio within the available space.

        Args:
            physics_space: The physics coordinate space to match aspect ratio
            tile_width: Tile width in pixels
            tile_height: Tile height in pixels
            margin: Scale factor (0.9 = 90% of tile, leaving margin)

        Returns:
            CoordinateSpace that fits in tile with same aspect ratio as physics
        """
        # Available space after margin
        avail_w = tile_width * margin
        avail_h = tile_height * margin

        # Physics aspect ratio
        phys_aspect = physics_space.width / physics_space.height if physics_space.height > 0 else 1.0

        # Fit physics aspect ratio within available space
        # Try fitting to width first
        fit_w = avail_w
        fit_h = avail_w / phys_aspect

        # If height exceeds available, fit to height instead
        if fit_h > avail_h:
            fit_h = avail_h
            fit_w = avail_h * phys_aspect

        half_w = fit_w / 2.0
        half_h = fit_h / 2.0
        return cls(-half_w, half_w, -half_h, half_h)

    def normalize(self, x: float, y: float) -> Tuple[float, float]:
        """
        Normalize coordinates to [0, 1] range within this space.

        Returns (nx, ny) where values outside bounds are not clamped.
        """
        nx = (x - self.x_min) / self.width if self.width > 0 else 0.0
        ny = (y - self.y_min) / self.height if self.height > 0 else 0.0
        return (nx, ny)

    def denormalize(self, nx: float, ny: float) -> Tuple[float, float]:
        """
        Convert [0, 1] normalized coordinates to this space.

        Returns (x, y) in this coordinate space.
        """
        x = nx * self.width + self.x_min
        y = ny * self.height + self.y_min
        return (x, y)

    def contains(self, x: float, y: float) -> bool:
        """Check if point is within bounds."""
        return (self.x_min <= x <= self.x_max and
                self.y_min <= y <= self.y_max)


@dataclass
class CoordinateMapper:
    """
    Maps between physics and render coordinate spaces.

    Physics space: Where simulation runs (optimized for FP precision)
    Render space: Where renderer expects coordinates (tile pixels)

    Provides both Python methods and GPU kernels for batch transformation.

    Example:
        # Setup
        physics = CoordinateSpace.normalized()  # [-1, 1]
        render = CoordinateSpace.from_tile(300, 225)  # 300x225 tile
        mapper = CoordinateMapper(physics, render)

        # Transform single point (Python)
        rx, ry = mapper.physics_to_render(0.5, 0.5)

        # Transform batch (GPU)
        mapper.physics_to_transforms_2d(pos_x, pos_y, transforms)
    """
    physics: CoordinateSpace
    render: CoordinateSpace

    @property
    def scale_x(self) -> float:
        """X scale factor: render_width / physics_width."""
        return self.render.width / self.physics.width if self.physics.width > 0 else 1.0

    @property
    def scale_y(self) -> float:
        """Y scale factor: render_height / physics_height."""
        return self.render.height / self.physics.height if self.physics.height > 0 else 1.0

    @property
    def uniform_scale(self) -> float:
        """Uniform scale (uses min of X/Y to preserve aspect ratio)."""
        return min(self.scale_x, self.scale_y)

    def physics_to_render(self, x: float, y: float) -> Tuple[float, float]:
        """
        Transform physics coordinates to render coordinates.

        Args:
            x, y: Position in physics space

        Returns:
            (rx, ry): Position in render space
        """
        # Normalize to [0, 1] in physics space
        nx, ny = self.physics.normalize(x, y)
        # Denormalize to render space
        return self.render.denormalize(nx, ny)

    def render_to_physics(self, rx: float, ry: float) -> Tuple[float, float]:
        """
        Transform render coordinates to physics coordinates.

        Args:
            rx, ry: Position in render space

        Returns:
            (x, y): Position in physics space
        """
        # Normalize to [0, 1] in render space
        nx, ny = self.render.normalize(rx, ry)
        # Denormalize to physics space
        return self.physics.denormalize(nx, ny)

    def scale_physics_to_render(self, value: float) -> float:
        """
        Scale a physics-space value (like radius) to render space.

        Uses uniform scale to preserve aspect ratio.
        """
        return value * self.uniform_scale

    def scale_render_to_physics(self, value: float) -> float:
        """
        Scale a render-space value to physics space.

        Uses uniform scale to preserve aspect ratio.
        """
        return value / self.uniform_scale if self.uniform_scale > 0 else value

    def physics_to_transforms_2d(
        self,
        physics_x: wp.array,
        physics_y: wp.array,
        transforms: wp.array,
        transform_offset: int = 0,
        device: str = "cuda",
    ) -> None:
        """
        Transform physics positions to render transforms (GPU).

        Converts 2D physics positions to 3D transforms for rendering.
        Physics X -> Render X (3D X axis)
        Physics Y -> Render Y (3D Z axis, for top-down view)

        Args:
            physics_x: X positions in physics space
            physics_y: Y positions in physics space
            transforms: Output transform array
            transform_offset: Offset into transforms array
            device: GPU device
        """
        count = physics_x.shape[0]
        wp.launch(
            _physics_to_transforms_kernel,
            dim=count,
            inputs=[
                physics_x, physics_y, transforms, transform_offset,
                self.physics.x_min, self.physics.x_max,
                self.physics.y_min, self.physics.y_max,
                self.render.x_min, self.render.x_max,
                self.render.y_min, self.render.y_max,
            ],
            device=device,
        )

    def physics_to_transforms_2d_masked(
        self,
        physics_x: wp.array,
        physics_y: wp.array,
        active: wp.array,
        transforms: wp.array,
        transform_offset: int = 0,
        inactive_y: float = -1000.0,
        device: str = "cuda",
    ) -> None:
        """
        Transform physics positions to render transforms with active mask.

        Inactive entities are placed off-screen (at inactive_y).

        Args:
            physics_x: X positions in physics space
            physics_y: Y positions in physics space
            active: Boolean/int mask (0 = inactive)
            transforms: Output transform array
            transform_offset: Offset into transforms array
            inactive_y: Y position for inactive entities (off-screen)
            device: GPU device
        """
        count = physics_x.shape[0]
        wp.launch(
            _physics_to_transforms_masked_kernel,
            dim=count,
            inputs=[
                physics_x, physics_y, active, transforms, transform_offset,
                inactive_y,
                self.physics.x_min, self.physics.x_max,
                self.physics.y_min, self.physics.y_max,
                self.render.x_min, self.render.x_max,
                self.render.y_min, self.render.y_max,
            ],
            device=device,
        )


# =============================================================================
# GPU Kernels
# =============================================================================

@wp.kernel
def _physics_to_transforms_kernel(
    physics_x: wp.array(dtype=float),
    physics_y: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
    transform_offset: int,
    # Physics space bounds
    phys_x_min: float, phys_x_max: float,
    phys_y_min: float, phys_y_max: float,
    # Render space bounds
    render_x_min: float, render_x_max: float,
    render_y_min: float, render_y_max: float,
):
    """Transform physics 2D positions to 3D render transforms."""
    tid = wp.tid()

    px = physics_x[tid]
    py = physics_y[tid]

    # Normalize to [0, 1] in physics space
    phys_w = phys_x_max - phys_x_min
    phys_h = phys_y_max - phys_y_min
    nx = (px - phys_x_min) / phys_w
    ny = (py - phys_y_min) / phys_h

    # Map to render space
    render_w = render_x_max - render_x_min
    render_h = render_y_max - render_y_min
    rx = nx * render_w + render_x_min
    ry = ny * render_h + render_y_min

    # Store as transform (physics X -> 3D X, physics Y -> 3D Z for top-down)
    transforms[transform_offset + tid] = wp.transform(
        wp.vec3(rx, 0.0, ry),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def _physics_to_transforms_masked_kernel(
    physics_x: wp.array(dtype=float),
    physics_y: wp.array(dtype=float),
    active: wp.array(dtype=int),
    transforms: wp.array(dtype=wp.transform),
    transform_offset: int,
    inactive_y: float,
    # Physics space bounds
    phys_x_min: float, phys_x_max: float,
    phys_y_min: float, phys_y_max: float,
    # Render space bounds
    render_x_min: float, render_x_max: float,
    render_y_min: float, render_y_max: float,
):
    """Transform physics 2D positions to 3D render transforms with active mask."""
    tid = wp.tid()

    # Check active flag
    if active[tid] == 0:
        transforms[transform_offset + tid] = wp.transform(
            wp.vec3(0.0, inactive_y, 0.0),
            wp.quat(0.0, 0.0, 0.0, 1.0)
        )
        return

    px = physics_x[tid]
    py = physics_y[tid]

    # Normalize to [0, 1] in physics space
    phys_w = phys_x_max - phys_x_min
    phys_h = phys_y_max - phys_y_min
    nx = (px - phys_x_min) / phys_w
    ny = (py - phys_y_min) / phys_h

    # Map to render space
    render_w = render_x_max - render_x_min
    render_h = render_y_max - render_y_min
    rx = nx * render_w + render_x_min
    ry = ny * render_h + render_y_min

    # Store as transform
    transforms[transform_offset + tid] = wp.transform(
        wp.vec3(rx, 0.0, ry),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# Warp Function Versions (for inline use in megakernels)
# =============================================================================

@wp.func
def physics_to_render_2d(
    px: float, py: float,
    phys_x_min: float, phys_x_max: float,
    phys_y_min: float, phys_y_max: float,
    render_x_min: float, render_x_max: float,
    render_y_min: float, render_y_max: float,
) -> wp.vec2:
    """
    Transform 2D physics position to 2D render position.

    Use this inline in megakernels when you need the transformed position
    for other calculations (not just storing to transforms).
    """
    # Normalize to [0, 1]
    phys_w = phys_x_max - phys_x_min
    phys_h = phys_y_max - phys_y_min
    nx = (px - phys_x_min) / phys_w
    ny = (py - phys_y_min) / phys_h

    # Map to render space
    render_w = render_x_max - render_x_min
    render_h = render_y_max - render_y_min
    rx = nx * render_w + render_x_min
    ry = ny * render_h + render_y_min

    return wp.vec2(rx, ry)


@wp.func
def physics_to_transform(
    px: float, py: float,
    phys_x_min: float, phys_x_max: float,
    phys_y_min: float, phys_y_max: float,
    render_x_min: float, render_x_max: float,
    render_y_min: float, render_y_max: float,
) -> wp.transform:
    """
    Transform 2D physics position to 3D render transform.

    Inline version for use in megakernels.
    """
    render_pos = physics_to_render_2d(
        px, py,
        phys_x_min, phys_x_max, phys_y_min, phys_y_max,
        render_x_min, render_x_max, render_y_min, render_y_max,
    )
    return wp.transform(
        wp.vec3(render_pos[0], 0.0, render_pos[1]),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.func
def scale_physics_to_render(
    value: float,
    phys_x_min: float, phys_x_max: float,
    phys_y_min: float, phys_y_max: float,
    render_x_min: float, render_x_max: float,
    render_y_min: float, render_y_max: float,
) -> float:
    """
    Scale a physics-space value to render space (uniform scale).

    Useful for scaling radius, thickness, etc.
    """
    phys_w = phys_x_max - phys_x_min
    phys_h = phys_y_max - phys_y_min
    render_w = render_x_max - render_x_min
    render_h = render_y_max - render_y_min

    scale_x = render_w / phys_w
    scale_y = render_h / phys_h

    # Use min for uniform scaling (preserve aspect ratio)
    uniform_scale = wp.min(scale_x, scale_y)
    return value * uniform_scale
