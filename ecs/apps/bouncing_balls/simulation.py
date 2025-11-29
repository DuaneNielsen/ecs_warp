"""
Bouncing Balls - Simulation

Main orchestration using the ECS framework with asset-based rendering.
"""

from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict
import random
import numpy as np
import warp as wp

from ecs.core import World, AssetLibrary
from ecs.renderer import OpenGLRenderer, TileConfig

from .components import (
    POSITION_X, POSITION_Y, VELOCITY_X, VELOCITY_Y, RADIUS,
    LOCAL_OFFSET_X, LOCAL_OFFSET_Y, EXTENT_W, EXTENT_H,
    WORLD_ID, COLOR_R, COLOR_G, COLOR_B, ASSET_ID, INSTANCE_ID,
    WORLD_HALF_W, WORLD_HALF_H, WORLD_ANGLE, WORLD_ROT_SPEED,
    WORLD_COS, WORLD_SIN,
)
from .archetypes import BALL_ARCHETYPE, WALL_ARCHETYPE
from .systems import RotationSystem, PhysicsSystem, CollisionSystem
from .view import BouncingBallsView


@dataclass
class SimulationConfig:
    """Configuration for the bouncing balls simulation."""
    num_worlds: int = 64
    grid_cols: int = 8
    grid_rows: int = 8
    screen_width: int = 1920
    screen_height: int = 1080
    scale: float = 0.01
    wall_thickness: float = 3.0
    balls_per_world: int = 32
    ball_radii: Tuple[float, ...] = (4.0, 6.0, 8.0, 10.0)
    velocity_range: Tuple[float, float] = (-200.0, 200.0)
    world_scale_range: Tuple[float, float] = (0.4, 0.9)
    rotation_speed_range: Tuple[float, float] = (0.3, 1.5)
    spring_k: float = 800.0
    damping: float = 0.2


class BouncingBallsSimulation:
    """
    Bouncing balls simulation using the ECS framework.

    Architecture:
    - ECS World: entities with position, velocity, asset_id, instance_id
    - Assets: sphere/box primitives registered in AssetLibrary
    - Systems: physics and collision (game logic only)
    - View: converts positions → transforms (presentation)
    - Renderer: draws asset instances at transforms (generic)
    """

    def __init__(self, config: Optional[SimulationConfig] = None):
        self.config = config or SimulationConfig()

        # Core objects
        self.world: Optional[World] = None
        self.assets: Optional[AssetLibrary] = None
        self.renderer: Optional[OpenGLRenderer] = None
        self.view: Optional[BouncingBallsView] = None

        # Computed values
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
        self._wall_asset_id: int = 0

        # Transform buffer
        self._transforms: Optional[wp.array] = None

    def initialize(self) -> None:
        """Initialize the entire simulation."""
        self._generate_world_configs()
        self._create_assets()
        self._create_world()
        self._create_entities()
        self._create_renderer()
        self._create_systems()
        self._create_view()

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
        cfg = self.config
        self.assets = AssetLibrary()

        # Create sphere assets for each ball radius
        for radius in cfg.ball_radii:
            asset = self.assets.create_sphere(f"ball_r{radius}", radius=radius)
            self._ball_assets[radius] = asset.id

        # Create a single box asset for walls (extents set per-instance isn't supported,
        # so we'll create wall assets dynamically per unique size)
        # For simplicity, we'll use a unit box and scale via extents
        self._wall_asset_id = self.assets.create_box("wall", extents=(1.0, 0.1, 1.0)).id

    def _create_world(self) -> None:
        """Create the ECS world and register archetypes."""
        self.world = World(device="cuda")

        # Register archetypes
        self.world.register_archetype(BALL_ARCHETYPE, self.total_balls)
        self.world.register_archetype(WALL_ARCHETYPE, self.total_walls)

        # Create world-level resource storage
        world_data = self.world.add_resource_storage(
            "world_data",
            self.config.num_worlds,
            [WORLD_HALF_W, WORLD_HALF_H, WORLD_ANGLE, WORLD_ROT_SPEED, WORLD_COS, WORLD_SIN]
        )

        # Set world data
        world_data.set_data("world_half_w", np.array(self._world_half_w, dtype=np.float32))
        world_data.set_data("world_half_h", np.array(self._world_half_h, dtype=np.float32))
        world_data.set_data("world_angle", np.zeros(self.config.num_worlds, dtype=np.float32))
        world_data.set_data("world_rot_speed", np.array(self._world_rot_speed, dtype=np.float32))
        world_data.set_data("world_cos", np.ones(self.config.num_worlds, dtype=np.float32))
        world_data.set_data("world_sin", np.zeros(self.config.num_worlds, dtype=np.float32))

    def _create_entities(self) -> None:
        """Create ball and wall entities with asset references."""
        cfg = self.config
        balls = self.world.get_archetype("ball")
        walls = self.world.get_archetype("wall")

        # ----- Ball entity data -----
        np_pos_x = np.zeros(self.total_balls, dtype=np.float32)
        np_pos_y = np.zeros(self.total_balls, dtype=np.float32)
        np_vel_x = np.zeros(self.total_balls, dtype=np.float32)
        np_vel_y = np.zeros(self.total_balls, dtype=np.float32)
        np_radius = np.zeros(self.total_balls, dtype=np.float32)
        np_world_id = np.zeros(self.total_balls, dtype=np.int32)
        np_asset_id = np.zeros(self.total_balls, dtype=np.int32)
        np_instance_id = np.zeros(self.total_balls, dtype=np.int32)
        np_color_r = np.zeros(self.total_balls, dtype=np.float32)
        np_color_g = np.zeros(self.total_balls, dtype=np.float32)
        np_color_b = np.zeros(self.total_balls, dtype=np.float32)

        # Store for renderer
        self._ball_data = []

        idx = 0
        for wid in range(cfg.num_worlds):
            hw, hh = self._world_half_w[wid], self._world_half_h[wid]
            for _ in range(cfg.balls_per_world):
                r = random.choice(cfg.ball_radii)
                color = (random.uniform(0.3, 1.0), random.uniform(0.3, 1.0), random.uniform(0.3, 1.0))

                np_pos_x[idx] = random.uniform(-hw + r, hw - r)
                np_pos_y[idx] = random.uniform(-hh + r, hh - r)
                np_vel_x[idx] = random.uniform(*cfg.velocity_range)
                np_vel_y[idx] = random.uniform(*cfg.velocity_range)
                np_radius[idx] = r
                np_world_id[idx] = wid
                np_asset_id[idx] = self._ball_assets[r]
                np_color_r[idx] = color[0]
                np_color_g[idx] = color[1]
                np_color_b[idx] = color[2]

                self._ball_data.append((wid, r, color))
                idx += 1

        balls.set_data("position_x", np_pos_x)
        balls.set_data("position_y", np_pos_y)
        balls.set_data("velocity_x", np_vel_x)
        balls.set_data("velocity_y", np_vel_y)
        balls.set_data("radius", np_radius)
        balls.set_data("world_id", np_world_id)
        balls.set_data("asset_id", np_asset_id)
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
        np_wall_asset_id = np.zeros(self.total_walls, dtype=np.int32)
        np_wall_instance_id = np.zeros(self.total_walls, dtype=np.int32)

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
                np_wall_asset_id[wall_idx] = self._wall_asset_id

                # Store extents in physics units (renderer will scale)
                # Y extent (height) is 10 physics units -> 0.1 render units
                self._wall_data.append((wid, (w / 2, 10.0, h / 2)))

        walls.set_data("local_offset_x", np_wall_local_x)
        walls.set_data("local_offset_y", np_wall_local_y)
        walls.set_data("extent_w", np_wall_extent_w)
        walls.set_data("extent_h", np_wall_extent_h)
        walls.set_data("world_id", np_wall_world_id)
        walls.set_data("asset_id", np_wall_asset_id)
        walls.set_count(self.total_walls)

    def _create_renderer(self) -> None:
        """Create the generic renderer with assets."""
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
            scale=cfg.scale,
        )

        # Register assets with renderer
        for asset in self.assets.all():
            self.renderer.register_asset(asset, color=(0.5, 0.5, 0.5))

        # Create wall instances (first, so they get lower instance IDs)
        wall_color = (0.4, 0.4, 0.5)
        walls = self.world.get_archetype("wall")
        np_wall_instance_id = np.zeros(self.total_walls, dtype=np.int32)

        for i, (wid, extents) in enumerate(self._wall_data):
            # Create a unique box asset for this wall's extents
            wall_asset = self.assets.create_box(f"wall_{i}", extents=extents)
            self.renderer.register_asset(wall_asset, color=wall_color)
            instance_ids = self.renderer.create_instances(
                wall_asset.id, count=1, tile_id=wid, colors=[wall_color]
            )
            np_wall_instance_id[i] = instance_ids[0]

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

        # Allocate transform buffer
        self._transforms = wp.zeros(
            self.renderer.instance_count,
            dtype=wp.transform,
            device="cuda"
        )

    def _create_systems(self) -> None:
        """Create ECS systems (game logic only, no transform systems)."""
        cfg = self.config

        self.world.add_system(RotationSystem())
        self.world.add_system(PhysicsSystem())
        self.world.add_system(CollisionSystem(
            num_balls=self.total_balls,
            num_worlds=cfg.num_worlds,
            spring_k=cfg.spring_k,
            damping=cfg.damping,
            max_radius=max(cfg.ball_radii),
        ))

    def _create_view(self) -> None:
        """Create the presentation layer."""
        self.view = BouncingBallsView(scale=self.config.scale)

    def step(self, dt: float) -> None:
        """Execute one simulation step."""
        self.world.step(dt)

    def render(self, time: float) -> None:
        """Render the current state."""
        # View converts positions → transforms
        self.view.update_transforms(self.world, self._transforms)

        # Renderer draws asset instances at transforms
        self.renderer.update_transforms(self._transforms)
        self.renderer.render(time)

    def is_running(self) -> bool:
        """Check if simulation should continue."""
        return self.renderer.is_running()

    def cleanup(self) -> None:
        """Cleanup resources."""
        if self.world:
            self.world.cleanup()
