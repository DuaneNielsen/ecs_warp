"""
Bouncing Balls - SoA Megakernel Architecture using Core ECS

Demonstrates the core ECS pattern:
- ComponentType defines array metadata
- Archetype groups components into entity types
- World manages archetypes and provides launch() helper
- Systems as @wp.func composed into megakernels
- Reset kernels with world_id mask expansion
"""

from dataclasses import dataclass
from typing import Optional, Dict, List
import random
import warp as wp
import warp.render

from core import World, Archetype, ComponentType, AssetLibrary
from renderer import OpenGLRenderer, TileConfig


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class SimConfig:
    """Simulation configuration."""
    num_worlds: int = 64
    balls_per_world: int = 32

    # World geometry
    world_width: float = 200.0
    world_height: float = 150.0

    # Physics
    gravity: float = 0.0
    restitution: float = 0.95

    # Ball properties
    min_radius: float = 4.0
    max_radius: float = 10.0
    max_velocity: float = 150.0

    # Collision
    spring_k: float = 2000.0
    damping: float = 0.5

    # Rendering
    screen_width: int = 1920
    screen_height: int = 1080
    headless: bool = False


# =============================================================================
# Archetypes - Define entity component structure
# =============================================================================

BALL_ARCHETYPE = Archetype("ball", [
    ComponentType("pos_x", float),
    ComponentType("pos_y", float),
    ComponentType("vel_x", float),
    ComponentType("vel_y", float),
    ComponentType("radius", float),
    ComponentType("world_id", int),
])

WORLD_ARCHETYPE = Archetype("world", [
    ComponentType("half_w", float),
    ComponentType("half_h", float),
    ComponentType("angle", float),
    ComponentType("rot_speed", float),
    ComponentType("cos_a", float),
    ComponentType("sin_a", float),
])


# =============================================================================
# Systems (@wp.func - inlined into megakernels)
# =============================================================================

@wp.func
def gravity_system(vel_y: float, gravity: float, dt: float) -> float:
    """Apply gravity to vertical velocity."""
    return vel_y + gravity * dt


@wp.func
def integrate_system(
    pos_x: float, pos_y: float,
    vel_x: float, vel_y: float,
    dt: float
) -> wp.vec2:
    """Integrate position from velocity."""
    return wp.vec2(pos_x + vel_x * dt, pos_y + vel_y * dt)


@wp.func
def wall_collision_system(
    pos_x: float, pos_y: float,
    vel_x: float, vel_y: float,
    radius: float,
    half_w: float, half_h: float,
    cos_a: float, sin_a: float,
    restitution: float,
) -> wp.vec4:
    """
    Collide with rotating box walls.
    Returns vec4(pos_x, pos_y, vel_x, vel_y).
    """
    # Transform to box-local space
    local_x = pos_x * cos_a + pos_y * sin_a
    local_y = -pos_x * sin_a + pos_y * cos_a
    local_vx = vel_x * cos_a + vel_y * sin_a
    local_vy = -vel_x * sin_a + vel_y * cos_a

    # Collision in axis-aligned space
    # Only reverse velocity if moving INTO the wall (prevents corner trapping)
    if local_x - radius < -half_w:
        local_x = -half_w + radius
        if local_vx < 0.0:
            local_vx = -local_vx * restitution
    elif local_x + radius > half_w:
        local_x = half_w - radius
        if local_vx > 0.0:
            local_vx = -local_vx * restitution

    if local_y - radius < -half_h:
        local_y = -half_h + radius
        if local_vy < 0.0:
            local_vy = -local_vy * restitution
    elif local_y + radius > half_h:
        local_y = half_h - radius
        if local_vy > 0.0:
            local_vy = -local_vy * restitution

    # Transform back to world space
    new_pos_x = local_x * cos_a - local_y * sin_a
    new_pos_y = local_x * sin_a + local_y * cos_a
    new_vel_x = local_vx * cos_a - local_vy * sin_a
    new_vel_y = local_vx * sin_a + local_vy * cos_a

    return wp.vec4(new_pos_x, new_pos_y, new_vel_x, new_vel_y)


@wp.func
def world_rotation_system(
    angle: float,
    rot_speed: float,
    dt: float
) -> wp.vec3:
    """Update world rotation. Returns vec3(angle, cos, sin)."""
    new_angle = angle + rot_speed * dt
    return wp.vec3(new_angle, wp.cos(new_angle), wp.sin(new_angle))


# =============================================================================
# Megakernel Pass 1: Physics (gravity + integrate + wall collision)
# =============================================================================

@wp.kernel
def physics_pass(
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    # World components (SoA)
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_angle: wp.array(dtype=float),
    world_rot_speed: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    # Constants
    gravity: float,
    restitution: float,
    dt: float,
    # Flags
    update_worlds: int,  # Only thread 0 of each world updates rotation
    balls_per_world: int,
):
    """
    Fused megakernel: world rotation + gravity + integrate + wall collision.
    All systems inlined via @wp.func.
    """
    tid = wp.tid()

    # Load ball components (coalesced)
    px = ball_pos_x[tid]
    py = ball_pos_y[tid]
    vx = ball_vel_x[tid]
    vy = ball_vel_y[tid]
    r = ball_radius[tid]
    wid = ball_world_id[tid]

    # Update world rotation (first ball in each world does this)
    if update_worlds != 0 and (tid % balls_per_world) == 0:
        rot = world_rotation_system(world_angle[wid], world_rot_speed[wid], dt)
        world_angle[wid] = rot[0]
        world_cos[wid] = rot[1]
        world_sin[wid] = rot[2]

    # Load world data
    hw = world_half_w[wid]
    hh = world_half_h[wid]
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]

    # System: gravity
    vy = gravity_system(vy, gravity, dt)

    # System: integrate
    new_pos = integrate_system(px, py, vx, vy, dt)

    # System: wall collision
    result = wall_collision_system(
        new_pos[0], new_pos[1], vx, vy, r,
        hw, hh, cos_a, sin_a, restitution
    )

    # Store ball components (coalesced)
    ball_pos_x[tid] = result[0]
    ball_pos_y[tid] = result[1]
    ball_vel_x[tid] = result[2]
    ball_vel_y[tid] = result[3]


# =============================================================================
# Megakernel Pass 2: Ball-Ball Collision
# =============================================================================

@wp.kernel
def collision_pass(
    # Ball components (SoA)
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_vel_x: wp.array(dtype=float),
    ball_vel_y: wp.array(dtype=float),
    ball_radius: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    # Hash grid
    grid: wp.uint64,
    positions_3d: wp.array(dtype=wp.vec3),
    # Constants
    spring_k: float,
    damping: float,
    query_radius: float,
    dt: float,
    max_velocity: float,
):
    """Ball-ball collision using spatial hash grid."""
    tid = wp.tid()

    # Load components
    px = ball_pos_x[tid]
    py = ball_pos_y[tid]
    vx = ball_vel_x[tid]
    vy = ball_vel_y[tid]
    r1 = ball_radius[tid]
    wid1 = ball_world_id[tid]

    pos = positions_3d[tid]

    dvx = float(0.0)
    dvy = float(0.0)

    # Query neighbors
    query = wp.hash_grid_query(grid, pos, query_radius)
    index = int(0)

    while wp.hash_grid_query_next(query, index):
        if index != tid:
            wid2 = ball_world_id[index]
            if wid1 == wid2:
                # Same world - check collision
                other_pos = positions_3d[index]
                r2 = ball_radius[index]

                dx = px - other_pos[0]
                dy = py - other_pos[1]
                dist_sq = dx * dx + dy * dy
                min_dist = r1 + r2

                if dist_sq < min_dist * min_dist and dist_sq > 0.0:
                    dist = wp.sqrt(dist_sq)
                    overlap = min_dist - dist

                    nx = dx / dist
                    ny = dy / dist

                    # Spring force
                    force = spring_k * overlap

                    # Damping
                    other_vx = ball_vel_x[index]
                    other_vy = ball_vel_y[index]
                    rel_vn = (vx - other_vx) * nx + (vy - other_vy) * ny

                    if rel_vn < 0.0:
                        force = force - damping * rel_vn * spring_k * 0.1

                    dvx = dvx + nx * force * dt * 0.5
                    dvy = dvy + ny * force * dt * 0.5

    # Store updated velocity with clamping
    new_vx = vx + dvx
    new_vy = vy + dvy
    speed = wp.sqrt(new_vx * new_vx + new_vy * new_vy)
    if speed > max_velocity:
        scale = max_velocity / speed
        new_vx = new_vx * scale
        new_vy = new_vy * scale
    ball_vel_x[tid] = new_vx
    ball_vel_y[tid] = new_vy


@wp.kernel
def pack_positions(
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    ball_world_id: wp.array(dtype=int),
    world_separation: float,
    positions_3d: wp.array(dtype=wp.vec3),
):
    """Pack positions for hash grid (Z separates worlds)."""
    tid = wp.tid()
    positions_3d[tid] = wp.vec3(
        ball_pos_x[tid],
        ball_pos_y[tid],
        float(ball_world_id[tid]) * world_separation
    )


# =============================================================================
# Reset Kernels (used by World.reset() with mask expansion)
# =============================================================================

@wp.kernel
def reset_world_kernel(
    mask: wp.array(dtype=wp.bool),
    # World components (SoA)
    half_w: wp.array(dtype=float),
    half_h: wp.array(dtype=float),
    angle: wp.array(dtype=float),
    rot_speed: wp.array(dtype=float),
    cos_a: wp.array(dtype=float),
    sin_a: wp.array(dtype=float),
    # Init params
    seed: int,
    base_half_w: float,
    base_half_h: float,
    scale_min: float,
    scale_max: float,
    rot_speed_min: float,
    rot_speed_max: float,
):
    """Reset world components (mask[wid] = True means reset)."""
    wid = wp.tid()
    if not mask[wid]:
        return

    rng = wp.rand_init(seed, wid)

    scale_range = scale_max - scale_min
    scale_x = wp.randf(rng) * scale_range + scale_min
    scale_y = wp.randf(rng) * scale_range + scale_min

    rot_range = rot_speed_max - rot_speed_min
    rs = wp.randf(rng) * rot_range + rot_speed_min
    if wp.randf(rng) < 0.5:
        rs = -rs

    half_w[wid] = base_half_w * scale_x
    half_h[wid] = base_half_h * scale_y
    angle[wid] = 0.0
    rot_speed[wid] = rs
    cos_a[wid] = 1.0
    sin_a[wid] = 0.0


@wp.kernel
def reset_ball_kernel(
    mask: wp.array(dtype=wp.bool),
    # Ball components (SoA)
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    # World components (read-only)
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    # Init params
    seed: int,
    balls_per_world: int,
    min_radius: float,
    max_radius: float,
    max_velocity: float,
):
    """Reset ball components (mask[tid] = True means reset this ball)."""
    tid = wp.tid()
    if not mask[tid]:
        return

    wid = tid // balls_per_world
    rng = wp.rand_init(seed, tid)

    # Random radius
    r = wp.randf(rng) * (max_radius - min_radius) + min_radius

    # World bounds
    hw = world_half_w[wid]
    hh = world_half_h[wid]

    # Random position within bounds
    margin_w = hw - r
    margin_h = hh - r
    px = wp.randf(rng) * 2.0 * margin_w - margin_w
    py = wp.randf(rng) * 2.0 * margin_h - margin_h

    # Random velocity
    vx = (wp.randf(rng) * 2.0 - 1.0) * max_velocity
    vy = (wp.randf(rng) * 2.0 - 1.0) * max_velocity

    # Store components
    pos_x[tid] = px
    pos_y[tid] = py
    vel_x[tid] = vx
    vel_y[tid] = vy
    radius[tid] = r
    world_id[tid] = wid


# =============================================================================
# Rendering Kernels
# =============================================================================

@wp.kernel
def copy_to_transforms(
    ball_pos_x: wp.array(dtype=float),
    ball_pos_y: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
):
    """Copy ball positions to transform array for rendering."""
    tid = wp.tid()
    # 2D physics: X->X, Y->Z (Y is up in 3D)
    transforms[tid] = wp.transform(
        wp.vec3(ball_pos_x[tid], 0.0, ball_pos_y[tid]),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


@wp.kernel
def compute_wall_transforms(
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_angle: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    wall_thickness: float,
    wall_transforms: wp.array(dtype=wp.transform),
):
    """Compute wall transforms from world rotation. 4 walls per world."""
    tid = wp.tid()
    wid = tid // 4
    wall_idx = tid % 4

    hw = world_half_w[wid]
    hh = world_half_h[wid]
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]
    ang = world_angle[wid]

    # Compute box dimensions
    box_w = (hw + wall_thickness) * 2.0
    box_h = (hh + wall_thickness) * 2.0
    outer_half_w = box_w / 2.0
    outer_half_h = box_h / 2.0

    # Local offset based on wall position
    lx = float(0.0)
    ly = float(0.0)

    if wall_idx == 0:  # Bottom
        lx = 0.0
        ly = -outer_half_h + wall_thickness / 2.0
    elif wall_idx == 1:  # Top
        lx = 0.0
        ly = outer_half_h - wall_thickness / 2.0
    elif wall_idx == 2:  # Left
        lx = -outer_half_w + wall_thickness / 2.0
        ly = 0.0
    else:  # Right
        lx = outer_half_w - wall_thickness / 2.0
        ly = 0.0

    # Rotate local offset by world angle
    world_x = lx * cos_a - ly * sin_a
    world_y = lx * sin_a + ly * cos_a

    # Quaternion for Y-axis rotation (negative for visual)
    qw = wp.cos(-ang / 2.0)
    qy = wp.sin(-ang / 2.0)

    wall_transforms[tid] = wp.transform(
        wp.vec3(world_x, 0.0, world_y),
        wp.quat(0.0, qy, 0.0, qw)
    )


# =============================================================================
# Simulation Class - Extends World
# =============================================================================

class BouncingBalls(World):
    """
    Bouncing balls simulation using core ECS framework.

    Architecture:
    - Extends World base class for archetype management
    - Uses register_archetype() for SoA storage
    - Uses self.launch() helper for kernel launches
    - Uses storage.inputs() for clean kernel arguments
    - Registers reset kernels with world_id mask expansion
    """

    def __init__(self, config: Optional[SimConfig] = None):
        self.config = config or SimConfig()

        # Initialize World base class
        super().__init__(
            num_worlds=self.config.num_worlds,
            device="cuda"
        )

        # Counts
        self.balls_per_world = self.config.balls_per_world
        self.total_balls = self.num_worlds * self.balls_per_world

        # Collision detection
        self.hash_grid: Optional[wp.HashGrid] = None
        self.positions_3d: Optional[wp.array] = None
        self.world_separation = 1000.0
        self.query_radius = self.config.max_radius * 2.5

        # Rendering
        self.wall_transforms: Optional[wp.array] = None
        self.renderer: Optional[OpenGLRenderer] = None
        self.assets: Optional[AssetLibrary] = None
        self._ball_colors: List[tuple] = []
        self._ball_radii_list: List[float] = []
        self._wall_thickness: float = 3.0

        # Wall shape indices for dynamic geometry updates
        self._wall_shape_indices: List[int] = []

        # Reset parameters (stored for reset kernel)
        self._base_half_w: float = 0.0
        self._base_half_h: float = 0.0
        self._reset_seed: int = 0

    def _get_and_increment_seed(self) -> int:
        """Get current seed and increment for next use (ensures different random values each reset)."""
        seed = self._reset_seed
        self._reset_seed = (self._reset_seed + 1) % (2**31)
        return seed

    def initialize(self) -> None:
        """Initialize archetypes, register reset kernels, and setup rendering."""
        cfg = self.config

        # Register archetypes (creates SoA storage)
        self.balls = self.register_archetype(BALL_ARCHETYPE, count=self.total_balls)
        self.worlds = self.register_archetype(WORLD_ARCHETYPE, count=self.num_worlds)

        # Collision detection
        self.hash_grid = wp.HashGrid(
            dim_x=128, dim_y=128, dim_z=self.num_worlds,
            device=self.device
        )
        self.positions_3d = wp.zeros(self.total_balls, dtype=wp.vec3, device=self.device)

        # Allocate transforms for rendering
        self.allocate_transforms(self.total_balls)

        # Compute base world size from screen
        grid_cols = int(self.num_worlds ** 0.5)
        if grid_cols == 0:
            grid_cols = 1
        tile_width = cfg.screen_width / grid_cols
        tile_height = cfg.screen_height / (self.num_worlds / grid_cols)
        self._base_half_w = tile_width / 2.0 * 0.9
        self._base_half_h = tile_height / 2.0 * 0.9
        self._reset_seed = random.randint(0, 2**31 - 1)

        # Register reset kernels with world_id mask expansion
        # Note: _reset_seed is incremented on each reset for different random values
        self.worlds.register_reset(
            reset_world_kernel,
            lambda: [
                *self.worlds.inputs("half_w", "half_h", "angle", "rot_speed", "cos_a", "sin_a"),
                self._get_and_increment_seed(),
                self._base_half_w,
                self._base_half_h,
                0.5, 0.95,  # scale range
                0.3, 1.2,   # rot speed range
            ],
            world_id_component=None,  # Worlds don't need expansion
        )

        self.balls.register_reset(
            reset_ball_kernel,
            lambda: [
                *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "world_id"),
                self.worlds["half_w"],
                self.worlds["half_h"],
                self._get_and_increment_seed(),
                self.balls_per_world,
                cfg.min_radius,
                cfg.max_radius,
                cfg.max_velocity,
            ],
            world_id_component="world_id",  # Enables per-world reset
        )

        # Run initial reset (initializes all entities)
        super().initialize()

        # Sync transforms
        self.launch(copy_to_transforms, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y"),
            self.transforms,
        ])

        wp.synchronize()

        # Setup rendering if not headless
        if not cfg.headless:
            self._setup_renderer()

    def step(self, dt: float) -> None:
        """
        Execute one simulation step using megakernels.

        Two-pass approach:
        1. physics_pass: gravity + integrate + wall collision (fused)
        2. collision_pass: ball-ball collision (requires hash grid)
        """
        cfg = self.config

        # Pass 1: Physics megakernel
        self.launch(physics_pass, self.total_balls, [
            # Ball components
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "world_id"),
            # World components
            *self.worlds.inputs("half_w", "half_h", "angle", "rot_speed", "cos_a", "sin_a"),
            # Constants
            cfg.gravity,
            cfg.restitution,
            dt,
            1,  # update_worlds
            self.balls_per_world,
        ])

        # Build hash grid (between passes)
        self.launch(pack_positions, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "world_id"),
            self.world_separation,
            self.positions_3d,
        ])
        self.hash_grid.build(self.positions_3d, self.query_radius)

        # Pass 2: Collision megakernel
        self.launch(collision_pass, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius", "world_id"),
            self.hash_grid.id,
            self.positions_3d,
            cfg.spring_k,
            cfg.damping,
            self.query_radius,
            dt,
            cfg.max_velocity,
        ])

    def _setup_renderer(self) -> None:
        """Setup visualization with the OpenGL renderer."""
        cfg = self.config

        # Compute grid layout
        grid_cols = int(self.num_worlds ** 0.5)
        if grid_cols == 0:
            grid_cols = 1
        grid_rows = (self.num_worlds + grid_cols - 1) // grid_cols
        tile_width = cfg.screen_width // grid_cols
        tile_height = cfg.screen_height // grid_rows

        tile_config = TileConfig(
            num_tiles=self.num_worlds,
            tile_width=tile_width,
            tile_height=tile_height,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
        )

        # Create asset library
        self.assets = AssetLibrary()

        # Create sphere assets for different radii
        radius_set = set()
        ball_radii_np = self.balls["radius"].numpy()
        for r in ball_radii_np:
            radius_set.add(round(r, 2))

        ball_assets: Dict[float, int] = {}
        for radius in sorted(radius_set):
            asset = self.assets.create_sphere(f"ball_r{radius:.2f}", radius=radius)
            ball_assets[radius] = asset.id

        # Create renderer
        self.renderer = OpenGLRenderer(
            width=cfg.screen_width,
            height=cfg.screen_height,
            title=f"Bouncing Balls - {self.num_worlds} worlds, {self.total_balls} balls",
            tile_config=tile_config,
        )

        # Register ball assets
        for asset in self.assets.all():
            self.renderer.register_asset(asset, color=(0.5, 0.5, 0.5))

        # Get world data for wall creation
        world_half_w_np = self.worlds["half_w"].numpy()
        world_half_h_np = self.worlds["half_h"].numpy()

        # Create wall assets and instances (4 walls per world)
        total_walls = self.num_worlds * 4
        wall_color = (0.4, 0.4, 0.5)

        for wid in range(self.num_worlds):
            hw = world_half_w_np[wid]
            hh = world_half_h_np[wid]
            box_w = (hw + self._wall_thickness) * 2.0
            box_h = (hh + self._wall_thickness) * 2.0

            # Wall specs: (extent_w, extent_h) for each wall
            wall_specs = [
                (box_w / 2.0, self._wall_thickness / 2.0),  # Bottom
                (box_w / 2.0, self._wall_thickness / 2.0),  # Top
                (self._wall_thickness / 2.0, box_h / 2.0),  # Left
                (self._wall_thickness / 2.0, box_h / 2.0),  # Right
            ]

            for wall_idx, (ew, eh) in enumerate(wall_specs):
                wall_name = f"wall_{wid}_{wall_idx}"
                wall_asset = self.assets.create_box(wall_name, extents=(ew, 10.0, eh))
                self.renderer.register_asset(wall_asset, color=wall_color)
                self.renderer.create_instances(
                    wall_asset.id, count=1, tile_id=wid, colors=[wall_color]
                )

        # Get ball data from GPU
        ball_world_ids = self.balls["world_id"].numpy()

        # Generate colors and create ball instances
        for i in range(self.total_balls):
            radius = round(ball_radii_np[i], 2)
            world_id = ball_world_ids[i]
            color = (
                random.uniform(0.4, 1.0),
                random.uniform(0.4, 1.0),
                random.uniform(0.4, 1.0),
            )
            self._ball_colors.append(color)
            self._ball_radii_list.append(radius)

            asset_id = ball_assets[radius]
            self.renderer.create_instances(
                asset_id, count=1, tile_id=world_id, colors=[color]
            )

        # Finalize renderer
        self.renderer.finalize()

        # Track wall shape indices for dynamic geometry updates
        # After finalize, each instance has a shape index we can use to update vertices
        self._wall_shape_indices = []
        warp_renderer = self.renderer._renderer
        for wall_idx in range(total_walls):
            shape_name = f"shape_{wall_idx}"
            shape_idx = warp_renderer._instances[shape_name][2]  # tuple[2] is shape index
            self._wall_shape_indices.append(shape_idx)

        # Register visual hook for wall geometry updates on reset
        self.add_visual_hook(self._update_wall_geometry)

        # Allocate wall transforms
        self.wall_transforms = wp.zeros(total_walls, dtype=wp.transform, device=self.device)

        # Compute initial wall transforms
        self.launch(compute_wall_transforms, total_walls, [
            *self.worlds.inputs("half_w", "half_h", "angle", "cos_a", "sin_a"),
            self._wall_thickness,
            self.wall_transforms,
        ])

    def _update_wall_geometry(self, world_mask: wp.array) -> None:
        """
        Update wall mesh vertices for new box sizes (visual hook called on reset).

        This uses Warp's update_shape_vertices to dynamically resize walls
        when worlds are reset with new dimensions.
        """
        if self.renderer is None or not self._wall_shape_indices:
            return

        # Get reset mask and world dimensions from GPU
        mask_np = world_mask.numpy()
        half_w_np = self.worlds["half_w"].numpy()
        half_h_np = self.worlds["half_h"].numpy()

        warp_renderer = self.renderer._renderer

        # Update each wall's shape vertices for reset worlds
        for wall_idx in range(self.num_worlds * 4):
            wid = wall_idx // 4
            wall_type = wall_idx % 4

            if not mask_np[wid]:
                continue

            hw = half_w_np[wid]
            hh = half_h_np[wid]
            box_w = (hw + self._wall_thickness) * 2.0
            box_h = (hh + self._wall_thickness) * 2.0

            # Compute wall extents based on wall type
            if wall_type in (0, 1):  # Bottom/Top
                extent_w = box_w / 2.0
                extent_h = self._wall_thickness / 2.0
            else:  # Left/Right
                extent_w = self._wall_thickness / 2.0
                extent_h = box_h / 2.0

            # Use Warp's box mesh function to get correct vertex order
            # Box extents: (half_w, half_height_visual, half_depth)
            new_verts, _ = warp.render.OpenGLRenderer._create_box_mesh(
                (extent_w, 10.0, extent_h)
            )
            new_positions = new_verts[:, :3]  # Just positions

            shape_idx = self._wall_shape_indices[wall_idx]
            warp_renderer.update_shape_vertices(shape_idx, new_positions)

    def sync_transforms(self) -> None:
        """Sync ball and wall positions to transform arrays for rendering."""
        # Update ball transforms
        self.launch(copy_to_transforms, self.total_balls, [
            *self.balls.inputs("pos_x", "pos_y"),
            self.transforms,
        ])

        # Update wall transforms
        if self.wall_transforms is not None:
            total_walls = self.num_worlds * 4
            self.launch(compute_wall_transforms, total_walls, [
                *self.worlds.inputs("half_w", "half_h", "angle", "cos_a", "sin_a"),
                self._wall_thickness,
                self.wall_transforms,
            ])

    def _get_combined_transforms(self) -> wp.array:
        """Get combined wall + ball transforms for rendering."""
        if self.wall_transforms is None:
            return self.transforms

        # Concatenate wall transforms + ball transforms
        total_walls = self.num_worlds * 4
        total_instances = total_walls + self.total_balls

        combined = wp.zeros(total_instances, dtype=wp.transform, device=self.device)

        # Copy walls first (they have instance IDs 0 to num_walls-1)
        wp.copy(combined, self.wall_transforms, count=total_walls)

        # Copy balls after
        wp.copy(combined, self.transforms, dest_offset=total_walls, count=self.total_balls)

        return combined

    def render(self, time: float) -> None:
        """Render current state."""
        if self.renderer is None:
            return

        self.sync_transforms()
        combined = self._get_combined_transforms()
        self.renderer.render(time, combined)

    def update(self, dt: float, time: float) -> None:
        """Combined step + render."""
        if self.renderer is None:
            self.step(dt)
        else:
            self.renderer.begin_frame(time)
            self.step(dt)
            self.sync_transforms()
            combined = self._get_combined_transforms()
            self.renderer.render_frame(combined)

    def is_running(self) -> bool:
        """Check if simulation should continue."""
        if self.renderer is None:
            return True
        return self.renderer.is_running()

    def cleanup(self) -> None:
        """Cleanup resources."""
        pass
