"""
Bouncing Balls - Simulation

Main orchestration using the ECS framework with asset-based rendering.
Physics operates directly on the shared transforms array.
All coordinates in physics units - no scale conversion.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import random
import numpy as np
import warp as wp
import warp.render

from core import World, AssetLibrary
from renderer import OpenGLRenderer, TileConfig

from .components import (
    VELOCITY_X, VELOCITY_Y, RADIUS,
    LOCAL_OFFSET_X, LOCAL_OFFSET_Y, EXTENT_W, EXTENT_H,
    WORLD_ID, COLOR_R, COLOR_G, COLOR_B, INSTANCE_ID,
    WORLD_HALF_W, WORLD_HALF_H, WORLD_ANGLE, WORLD_ROT_SPEED,
    WORLD_COS, WORLD_SIN,
)
from .archetypes import BALL_ARCHETYPE, WALL_ARCHETYPE
from .systems import RotationSystem, PhysicsSystem, CollisionSystem
from .assets import create_ball_assets, create_wall_instance_asset
from . import kernels


@dataclass
class SimulationConfig:
    """Configuration for the bouncing balls simulation."""
    num_worlds: int = 64
    grid_cols: int = 8
    grid_rows: int = 8
    screen_width: int = 1920
    screen_height: int = 1080
    wall_thickness: float = 3.0
    balls_per_world: int = 32
    ball_radii: Tuple[float, ...] = (4.0, 6.0, 8.0, 10.0)
    velocity_range: Tuple[float, float] = (-200.0, 200.0)
    world_scale_range: Tuple[float, float] = (0.4, 0.9)
    rotation_speed_range: Tuple[float, float] = (0.3, 1.5)
    spring_k: float = 800.0
    damping: float = 0.2
    headless: bool = False


class BouncingBallsSimulation:
    """
    Bouncing balls simulation using the ECS framework.

    Architecture:
    - ECS World: entities with instance_id (index into transforms), velocity, etc.
    - Assets: sphere/box primitives registered in AssetLibrary
    - Systems: physics operates directly on shared transforms array
    - Renderer: draws asset instances at transforms (generic)

    All coordinates are in physics units (derived from tile pixel dimensions).
    """

    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()

        # Core objects
        self.world: Optional[World] = None
        self.assets: Optional[AssetLibrary] = None
        self.renderer: Optional[OpenGLRenderer] = None

        # Computed values (in physics units, derived from pixel dimensions)
        self.tile_width = self.config.screen_width // self.config.grid_cols
        self.tile_height = self.config.screen_height // self.config.grid_rows
        self.total_balls = self.config.num_worlds * self.config.balls_per_world
        self.total_walls = self.config.num_worlds * 4

        # Per-world configurations
        self._world_half_w: List[float] = []
        self._world_half_h: List[float] = []
        self._world_rot_speed: List[float] = []

        # Asset IDs (will be set during asset creation)
        self._ball_assets: Dict[float, int] = {}  # radius -> asset_id

        # Shared transform buffer (used by physics and renderer)
        self._transforms: Optional[wp.array] = None

        # Wall shape indices for geometry updates (rendered mode only)
        self._wall_shape_indices: List[int] = []

        # Initial ball positions for setting up transforms
        self._ball_initial_positions: List[Tuple[float, float]] = []

    def initialize(self) -> None:
        """Initialize the entire simulation."""
        self._create_assets()
        self._create_world()

        if self.config.headless:
            self._init_headless_gpu()
        else:
            self._generate_world_configs()
            self._init_world_data_cpu()
            self._create_entities()
            self._create_renderer()
            self._initialize_transforms()

        self._create_systems()

    def _generate_world_configs(self) -> None:
        """Generate random configurations for each world."""
        cfg = self.config

        for _ in range(cfg.num_worlds):
            scale_x = random.uniform(*cfg.world_scale_range)
            scale_y = random.uniform(*cfg.world_scale_range)

            box_w = self.tile_width * scale_x
            box_h = self.tile_height * scale_y

            inner_half_w = (box_w - 2 * cfg.wall_thickness) / 2
            inner_half_h = (box_h - 2 * cfg.wall_thickness) / 2

            rot_speed = random.uniform(*cfg.rotation_speed_range) * random.choice([-1, 1])

            self._world_half_w.append(inner_half_w)
            self._world_half_h.append(inner_half_h)
            self._world_rot_speed.append(rot_speed)

    def _create_assets(self) -> None:
        """Create reusable assets for balls and walls."""
        self.assets = AssetLibrary()
        self._ball_assets = create_ball_assets(self.assets, self.config.ball_radii)
        # Radii array on GPU (for reset kernel)
        self._radii_gpu = wp.array(list(self.config.ball_radii), dtype=float, device="cuda")

    def _create_world(self) -> None:
        """Create the ECS world and register archetypes."""
        cfg = self.config
        self.world = World(device="cuda", num_worlds=cfg.num_worlds)

        # Register archetypes
        self.world.register_archetype(BALL_ARCHETYPE, self.total_balls)
        self.world.register_archetype(WALL_ARCHETYPE, self.total_walls)

        # Create world-level resource storage
        self.world.add_resource_storage(
            "world_data",
            cfg.num_worlds,
            [WORLD_HALF_W, WORLD_HALF_H, WORLD_ANGLE, WORLD_ROT_SPEED, WORLD_COS, WORLD_SIN]
        )

    def _init_world_data_cpu(self) -> None:
        """Initialize world data from CPU (for rendered mode)."""
        world_data = self.world.get_resource_storage("world_data")
        world_data.set_data("world_half_w", np.array(self._world_half_w, dtype=np.float32))
        world_data.set_data("world_half_h", np.array(self._world_half_h, dtype=np.float32))
        world_data.set_data("world_angle", np.zeros(self.config.num_worlds, dtype=np.float32))
        world_data.set_data("world_rot_speed", np.array(self._world_rot_speed, dtype=np.float32))
        world_data.set_data("world_cos", np.ones(self.config.num_worlds, dtype=np.float32))
        world_data.set_data("world_sin", np.zeros(self.config.num_worlds, dtype=np.float32))

    def _create_entities(self) -> None:
        """Create ball and wall entities."""
        cfg = self.config
        balls = self.world.get_archetype("ball")
        walls = self.world.get_archetype("wall")

        # ----- Ball entity data -----
        # Note: positions live in transforms, not in components
        np_vel_x = np.zeros(self.total_balls, dtype=np.float32)
        np_vel_y = np.zeros(self.total_balls, dtype=np.float32)
        np_radius = np.zeros(self.total_balls, dtype=np.float32)
        np_world_id = np.zeros(self.total_balls, dtype=np.int32)
        np_color_r = np.zeros(self.total_balls, dtype=np.float32)
        np_color_g = np.zeros(self.total_balls, dtype=np.float32)
        np_color_b = np.zeros(self.total_balls, dtype=np.float32)

        # Store initial positions and ball data for renderer
        self._ball_data = []
        self._ball_initial_positions = []

        idx = 0
        for wid in range(cfg.num_worlds):
            hw, hh = self._world_half_w[wid], self._world_half_h[wid]
            for _ in range(cfg.balls_per_world):
                r = random.choice(cfg.ball_radii)
                color = (random.uniform(0.3, 1.0), random.uniform(0.3, 1.0), random.uniform(0.3, 1.0))

                # Store initial position (will be written to transforms later)
                px = random.uniform(-hw + r, hw - r)
                py = random.uniform(-hh + r, hh - r)
                self._ball_initial_positions.append((px, py))

                np_vel_x[idx] = random.uniform(*cfg.velocity_range)
                np_vel_y[idx] = random.uniform(*cfg.velocity_range)
                np_radius[idx] = r
                np_world_id[idx] = wid
                np_color_r[idx] = color[0]
                np_color_g[idx] = color[1]
                np_color_b[idx] = color[2]

                self._ball_data.append((wid, r, color))
                idx += 1

        balls.set_data("velocity_x", np_vel_x)
        balls.set_data("velocity_y", np_vel_y)
        balls.set_data("radius", np_radius)
        balls.set_data("world_id", np_world_id)
        balls.set_data("color_r", np_color_r)
        balls.set_data("color_g", np_color_g)
        balls.set_data("color_b", np_color_b)
        balls.set_count(self.total_balls)

        # ----- Wall entity data -----
        np_wall_local_x = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_local_y = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_extent_w = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_extent_h = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_world_id = np.zeros(self.total_walls, dtype=np.int32)

        # Store for renderer
        self._wall_data = []

        for wid in range(cfg.num_worlds):
            hw, hh = self._world_half_w[wid], self._world_half_h[wid]
            box_w = (hw + cfg.wall_thickness) * 2
            box_h = (hh + cfg.wall_thickness) * 2
            outer_half_w = box_w / 2
            outer_half_h = box_h / 2

            wall_specs = [
                (0.0, -outer_half_h + cfg.wall_thickness / 2, box_w, cfg.wall_thickness),
                (0.0, outer_half_h - cfg.wall_thickness / 2, box_w, cfg.wall_thickness),
                (-outer_half_w + cfg.wall_thickness / 2, 0.0, cfg.wall_thickness, box_h),
                (outer_half_w - cfg.wall_thickness / 2, 0.0, cfg.wall_thickness, box_h),
            ]

            for i, (lx, ly, w, h) in enumerate(wall_specs):
                wall_idx = wid * 4 + i
                np_wall_local_x[wall_idx] = lx
                np_wall_local_y[wall_idx] = ly
                np_wall_extent_w[wall_idx] = w
                np_wall_extent_h[wall_idx] = h
                np_wall_world_id[wall_idx] = wid

                # Store extents in physics units
                self._wall_data.append((wid, (w / 2, 10.0, h / 2)))

        walls.set_data("local_offset_x", np_wall_local_x)
        walls.set_data("local_offset_y", np_wall_local_y)
        walls.set_data("extent_w", np_wall_extent_w)
        walls.set_data("extent_h", np_wall_extent_h)
        walls.set_data("world_id", np_wall_world_id)
        walls.set_count(self.total_walls)

    def _create_renderer(self) -> None:
        """Create the renderer and allocate shared transforms array."""
        cfg = self.config

        tile_config = TileConfig(
            num_tiles=cfg.num_worlds,
            tile_width=self.tile_width,
            tile_height=self.tile_height,
            grid_cols=cfg.grid_cols,
            grid_rows=cfg.grid_rows,
        )

        self.renderer = OpenGLRenderer(
            width=cfg.screen_width,
            height=cfg.screen_height,
            title=f"ECS Bouncing Balls - {cfg.num_worlds} Worlds, {self.total_balls} Balls",
            tile_config=tile_config,
            headless=cfg.headless,
        )

        # Register assets with renderer
        for asset in self.assets.all():
            self.renderer.register_asset(asset, color=(0.5, 0.5, 0.5))

        # Create wall instances (first, so they get lower instance IDs)
        wall_color = (0.4, 0.4, 0.5)
        walls = self.world.get_archetype("wall")
        np_wall_instance_id = np.zeros(self.total_walls, dtype=np.int32)
        self._wall_instance_ids = []  # Track for shape index lookup after finalize

        for i, (wid, extents) in enumerate(self._wall_data):
            wall_asset_id = create_wall_instance_asset(self.assets, f"wall_{i}", extents)
            self.renderer.register_asset(self.assets[wall_asset_id], color=wall_color)
            instance_ids = self.renderer.create_instances(
                wall_asset_id, count=1, tile_id=wid, colors=[wall_color]
            )
            np_wall_instance_id[i] = instance_ids[0]
            self._wall_instance_ids.append(instance_ids[0])

        walls.set_data("instance_id", np_wall_instance_id)

        # Create ball instances
        balls = self.world.get_archetype("ball")
        np_ball_instance_id = np.zeros(self.total_balls, dtype=np.int32)

        for i, (wid, radius, color) in enumerate(self._ball_data):
            asset_id = self._ball_assets[radius]
            instance_ids = self.renderer.create_instances(
                asset_id, count=1, tile_id=wid, colors=[color]
            )
            np_ball_instance_id[i] = instance_ids[0]

        balls.set_data("instance_id", np_ball_instance_id)

        # Finalize renderer setup
        self.renderer.finalize()

        # Now that shapes are created, get shape indices for wall geometry updates
        # Instance tuple: (instance_idx, body_idx, shape_idx, transform, scale, color1, color2, visible)
        self._wall_shape_indices = []
        for iid in self._wall_instance_ids:
            shape_name = f"shape_{iid}"
            shape_idx = self.renderer._renderer._instances[shape_name][2]  # tuple[2] is shape index
            self._wall_shape_indices.append(shape_idx)

        # Allocate shared transform buffer
        self._transforms = wp.zeros(
            self.renderer.instance_count,
            dtype=wp.transform,
            device="cuda"
        )

    def _initialize_transforms(self) -> None:
        """Set initial ball positions in the transforms array."""
        balls = self.world.get_archetype("ball")

        # Get instance IDs
        instance_ids = balls["instance_id"].numpy()

        # Build initial transforms on CPU
        transforms_np = self._transforms.numpy()

        for i, (px, py) in enumerate(self._ball_initial_positions):
            iid = instance_ids[i]
            # Transform format: (px, py, pz, qx, qy, qz, qw)
            # 2D physics: X maps to X, Y maps to Z (Y is up in 3D)
            transforms_np[iid] = (px, 0.0, py, 0.0, 0.0, 0.0, 1.0)

        # Copy back to GPU
        self._transforms = wp.array(transforms_np, dtype=wp.transform, device="cuda")

    def _init_headless_gpu(self) -> None:
        """GPU-accelerated initialization for headless mode."""
        cfg = self.config

        # Allocate transforms array (balls + walls)
        total_instances = self.total_balls + self.total_walls
        self._transforms = wp.zeros(total_instances, dtype=wp.transform, device="cuda")

        # Get archetype storages
        balls = self.world.get_archetype("ball")
        walls = self.world.get_archetype("wall")
        world_data = self.world.get_resource_storage("world_data")

        # Set entity counts
        balls.set_count(self.total_balls)
        walls.set_count(self.total_walls)

        # Random seed (could be configurable)
        seed = random.randint(0, 2**31 - 1)

        # Step 1: Initialize world data on GPU
        world_mask = wp.ones(cfg.num_worlds, dtype=wp.bool, device="cuda")
        wp.launch(
            kernels.reset_world_data,
            dim=cfg.num_worlds,
            inputs=[
                world_mask,
                seed,
                float(self.tile_width),
                float(self.tile_height),
                cfg.wall_thickness,
                cfg.world_scale_range[0],
                cfg.world_scale_range[1],
                cfg.rotation_speed_range[0],
                cfg.rotation_speed_range[1],
                world_data["world_half_w"],
                world_data["world_half_h"],
                world_data["world_angle"],
                world_data["world_rot_speed"],
                world_data["world_cos"],
                world_data["world_sin"],
            ],
            device="cuda",
        )

        # Step 2: Initialize balls on GPU
        ball_mask = wp.ones(self.total_balls, dtype=wp.bool, device="cuda")
        wp.launch(
            kernels.reset_balls,
            dim=self.total_balls,
            inputs=[
                ball_mask,
                seed + 1,  # Different seed for balls
                cfg.balls_per_world,
                len(cfg.ball_radii),
                self._radii_gpu,
                cfg.velocity_range[0],
                cfg.velocity_range[1],
                world_data["world_half_w"],
                world_data["world_half_h"],
                balls["velocity_x"],
                balls["velocity_y"],
                balls["radius"],
                balls["world_id"],
                balls["instance_id"],
                self._transforms,
            ],
            device="cuda",
        )

        # Step 3: Initialize walls on GPU
        wall_mask = wp.ones(self.total_walls, dtype=wp.bool, device="cuda")
        wp.launch(
            kernels.reset_walls,
            dim=self.total_walls,
            inputs=[
                wall_mask,
                cfg.wall_thickness,
                world_data["world_half_w"],
                world_data["world_half_h"],
                walls["local_offset_x"],
                walls["local_offset_y"],
                walls["extent_w"],
                walls["extent_h"],
                walls["world_id"],
                walls["instance_id"],
                self.total_balls,  # Offset for wall instance IDs
            ],
            device="cuda",
        )

        wp.synchronize()

    def _create_systems(self) -> None:
        """Create ECS systems with shared transforms."""
        cfg = self.config

        self.world.add_system(RotationSystem(
            transforms=self._transforms,
        ))
        self.world.add_system(PhysicsSystem(
            transforms=self._transforms,
        ))
        self.world.add_system(CollisionSystem(
            transforms=self._transforms,
            num_balls=self.total_balls,
            num_worlds=cfg.num_worlds,
            spring_k=cfg.spring_k,
            damping=cfg.damping,
            max_radius=max(cfg.ball_radii),
        ))

        # Register reset handlers using framework patterns
        self._register_reset_handlers()

    def _register_reset_handlers(self) -> None:
        """
        Register reset kernels using the ECS framework patterns.

        This demonstrates the recommended way to set up domain randomization:
        1. Register resource reset for world-level data (runs first)
        2. Register archetype resets with entities_per_world (auto mask expansion)
        3. Register visual hooks for renderer updates (runs last)
        """
        cfg = self.config
        balls = self.world.get_archetype("ball")
        walls = self.world.get_archetype("wall")
        world_data = self.world.get_resource_storage("world_data")

        # 1. Resource reset: world-level data (box sizes, rotation speeds)
        self.world.register_resource_reset(
            "world_data",
            kernels.reset_world_data,
            lambda: [
                random.randint(0, 2**31 - 1),  # seed
                float(self.tile_width),
                float(self.tile_height),
                cfg.wall_thickness,
                cfg.world_scale_range[0],
                cfg.world_scale_range[1],
                cfg.rotation_speed_range[0],
                cfg.rotation_speed_range[1],
                world_data["world_half_w"],
                world_data["world_half_h"],
                world_data["world_angle"],
                world_data["world_rot_speed"],
                world_data["world_cos"],
                world_data["world_sin"],
            ],
        )

        # 2. Archetype reset: walls (auto mask expansion via world_id component)
        walls.register_reset(
            kernels.reset_wall_geometry,
            lambda: [
                cfg.wall_thickness,
                world_data["world_half_w"],
                world_data["world_half_h"],
                world_data["world_angle"],
                world_data["world_cos"],
                world_data["world_sin"],
                walls["instance_id"],
                walls["local_offset_x"],
                walls["local_offset_y"],
                walls["extent_w"],
                walls["extent_h"],
                self._transforms,
            ],
            world_id_component="world_id",
        )

        # 3. Archetype reset: balls (auto mask expansion via world_id component)
        balls.register_reset(
            kernels.reset_ball_state,
            lambda: [
                random.randint(0, 2**31 - 1),  # seed
                cfg.balls_per_world,
                len(cfg.ball_radii),
                self._radii_gpu,
                cfg.velocity_range[0],
                cfg.velocity_range[1],
                world_data["world_half_w"],
                world_data["world_half_h"],
                balls["instance_id"],
                balls["velocity_x"],
                balls["velocity_y"],
                balls["radius"],
                self._transforms,
            ],
            world_id_component="world_id",
        )

        # 4. Visual hook: update wall mesh geometry (rendered mode only)
        if not cfg.headless and self._wall_shape_indices:
            self.world.add_visual_hook(self._update_wall_geometry)

    def step(self, dt: float) -> None:
        """Execute one simulation step."""
        self.world.step(dt)

    def reset(self, world_mask: wp.array = None) -> None:
        """
        Reset specified worlds (or all if mask is None).

        Uses the framework's reset pattern:
        1. Resource storages are reset first (world-level data)
        2. Archetypes are reset with automatic mask expansion
        3. Visual hooks update renderer geometry

        Args:
            world_mask: Boolean array of shape (num_worlds,).
                        True = reset that world. None = reset all.
        """
        self.world.reset(world_mask)

    def _update_wall_geometry(self, world_mask: wp.array) -> None:
        """Update wall mesh vertices for new box sizes (rendered mode only)."""
        cfg = self.config
        walls = self.world.get_archetype("wall")

        # Get updated data from GPU
        mask_np = world_mask.numpy()
        extent_w = walls["extent_w"].numpy()
        extent_h = walls["extent_h"].numpy()
        world_ids = walls["world_id"].numpy()

        # Update each wall's shape vertices
        warp_renderer = self.renderer._renderer
        for wall_idx in range(self.total_walls):
            wid = world_ids[wall_idx]
            if not mask_np[wid]:
                continue

            # Wall extents: extent_w is width, extent_h is depth (in 2D)
            # In 3D: X = extent_w/2, Y = fixed height (10), Z = extent_h/2
            half_w = extent_w[wall_idx] / 2.0
            half_h = 10.0  # Fixed visual height
            half_d = extent_h[wall_idx] / 2.0

            # Use Warp's own box mesh function to get correct vertex order
            new_verts, _ = warp.render.OpenGLRenderer._create_box_mesh((half_w, half_h, half_d))
            new_positions = new_verts[:, :3]  # Just positions
            shape_idx = self._wall_shape_indices[wall_idx]
            warp_renderer.update_shape_vertices(shape_idx, new_positions)

    def render(self, time: float) -> None:
        """Render the current state."""
        self.renderer.render(time, self._transforms)

    def update(self, dt: float, time: float) -> None:
        """Combined step + render for accurate frame timing."""
        if self.config.headless:
            self.world.step(dt)
        else:
            self.renderer.begin_frame(time)
            self.world.step(dt)
            self.renderer.render_frame(self._transforms)

    def is_running(self) -> bool:
        """Check if simulation should continue."""
        if self.config.headless:
            return True  # Run until frame limit
        return self.renderer.is_running()

    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.world:
            self.world.cleanup()
