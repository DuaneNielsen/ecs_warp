"""
World Manager for ECS system.

Coordinates entities across multiple worlds.
All worlds share the same systems but can have different entity counts.
Systems process all worlds simultaneously.
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import random
import numpy as np
import warp as wp

from .components import (
    ComponentStorage, WorldComponentStorage,
    POSITION_X, POSITION_Y, VELOCITY_X, VELOCITY_Y,
    RADIUS, WORLD_ID, LOCAL_OFFSET_X, LOCAL_OFFSET_Y,
    EXTENT_W, EXTENT_H, COLOR_R, COLOR_G, COLOR_B, INSTANCE_ID,
    WORLD_HALF_W, WORLD_HALF_H, WORLD_ANGLE, WORLD_ROT_SPEED,
    WORLD_COS, WORLD_SIN,
)
from .archetype import (
    Archetype, ArchetypeStorage, ArchetypeRegistry,
    BALL_ARCHETYPE, WALL_ARCHETYPE,
)
from .systems import (
    System, SystemScheduler,
    RotationSystem, PhysicsSystem, CollisionSystem,
    WallTransformSystem, BallTransformSystem,
)
from .renderer import TiledRenderer


@dataclass
class WorldConfig:
    """Configuration for a single world."""
    half_width: float
    half_height: float
    rotation_speed: float
    num_balls: int = 32
    walls_per_world: int = 4


class WorldManager:
    """
    Manages multiple worlds with shared systems.
    Each world has the same component types but potentially different entities.
    Systems process all worlds simultaneously.
    """

    def __init__(
        self,
        num_worlds: int = 64,
        grid_cols: int = 8,
        grid_rows: int = 8,
        screen_width: int = 1920,
        screen_height: int = 1080,
        scale: float = 0.01,
        wall_thickness: float = 3.0,
        device: str = "cuda",
    ):
        self.num_worlds = num_worlds
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.scale = scale
        self.wall_thickness = wall_thickness
        self.device = device

        self.tile_width = screen_width // grid_cols
        self.tile_height = screen_height // grid_rows

        # World configurations
        self._world_configs: List[WorldConfig] = []

        # Archetype registry
        self._archetypes = ArchetypeRegistry(device)

        # World-level components
        self._world_components: Optional[WorldComponentStorage] = None

        # Systems
        self._systems: Dict[str, System] = {}

        # Renderer
        self._renderer: Optional[TiledRenderer] = None

        # GPU transform buffer
        self._transforms: Optional[wp.array] = None

        # Entity counts
        self.total_balls = 0
        self.total_walls = 0

    def configure_worlds(
        self,
        balls_per_world: int = 32,
        world_scale_range: Tuple[float, float] = (0.4, 0.9),
        rotation_speed_range: Tuple[float, float] = (0.3, 1.5),
    ) -> None:
        """Configure all worlds with random parameters."""
        self._world_configs = []

        for wid in range(self.num_worlds):
            scale_x = random.uniform(*world_scale_range)
            scale_y = random.uniform(*world_scale_range)

            box_w = self.tile_width * scale_x
            box_h = self.tile_height * scale_y

            inner_half_w = (box_w - 2 * self.wall_thickness) / 2
            inner_half_h = (box_h - 2 * self.wall_thickness) / 2

            rot_speed = random.uniform(*rotation_speed_range) * random.choice([-1, 1])

            self._world_configs.append(WorldConfig(
                half_width=inner_half_w,
                half_height=inner_half_h,
                rotation_speed=rot_speed,
                num_balls=balls_per_world,
            ))

        self.total_balls = sum(cfg.num_balls for cfg in self._world_configs)
        self.total_walls = self.num_worlds * 4  # 4 walls per world

    def initialize_world_components(self) -> None:
        """Initialize per-world component storage."""
        self._world_components = WorldComponentStorage(self.num_worlds, self.device)

        # Register world components
        self._world_components.add_component(WORLD_HALF_W)
        self._world_components.add_component(WORLD_HALF_H)
        self._world_components.add_component(WORLD_ANGLE)
        self._world_components.add_component(WORLD_ROT_SPEED)
        self._world_components.add_component(WORLD_COS)
        self._world_components.add_component(WORLD_SIN)

        # Set initial values
        np_half_w = np.array([cfg.half_width for cfg in self._world_configs], dtype=np.float32)
        np_half_h = np.array([cfg.half_height for cfg in self._world_configs], dtype=np.float32)
        np_angle = np.zeros(self.num_worlds, dtype=np.float32)
        np_rot_speed = np.array([cfg.rotation_speed for cfg in self._world_configs], dtype=np.float32)
        np_cos = np.ones(self.num_worlds, dtype=np.float32)
        np_sin = np.zeros(self.num_worlds, dtype=np.float32)

        self._world_components.set_data("world_half_w", np_half_w)
        self._world_components.set_data("world_half_h", np_half_h)
        self._world_components.set_data("world_angle", np_angle)
        self._world_components.set_data("world_rot_speed", np_rot_speed)
        self._world_components.set_data("world_cos", np_cos)
        self._world_components.set_data("world_sin", np_sin)

    def initialize_entities(
        self,
        ball_radii: List[float] = [4.0, 6.0, 8.0, 10.0],
        velocity_range: Tuple[float, float] = (-200, 200),
    ) -> None:
        """Initialize ball and wall entities."""
        # Register archetypes
        ball_storage = self._archetypes.register(BALL_ARCHETYPE, self.total_balls)
        wall_storage = self._archetypes.register(WALL_ARCHETYPE, self.total_walls)

        # Initialize ball data
        np_pos_x = np.zeros(self.total_balls, dtype=np.float32)
        np_pos_y = np.zeros(self.total_balls, dtype=np.float32)
        np_vel_x = np.zeros(self.total_balls, dtype=np.float32)
        np_vel_y = np.zeros(self.total_balls, dtype=np.float32)
        np_radius = np.zeros(self.total_balls, dtype=np.float32)
        np_world_id = np.zeros(self.total_balls, dtype=np.int32)
        np_color_r = np.zeros(self.total_balls, dtype=np.float32)
        np_color_g = np.zeros(self.total_balls, dtype=np.float32)
        np_color_b = np.zeros(self.total_balls, dtype=np.float32)

        ball_idx = 0
        for wid, cfg in enumerate(self._world_configs):
            hw, hh = cfg.half_width, cfg.half_height
            for _ in range(cfg.num_balls):
                r = random.choice(ball_radii)
                np_pos_x[ball_idx] = random.uniform(-hw + r, hw - r)
                np_pos_y[ball_idx] = random.uniform(-hh + r, hh - r)
                np_vel_x[ball_idx] = random.uniform(*velocity_range)
                np_vel_y[ball_idx] = random.uniform(*velocity_range)
                np_radius[ball_idx] = r
                np_world_id[ball_idx] = wid
                np_color_r[ball_idx] = random.uniform(0.3, 1.0)
                np_color_g[ball_idx] = random.uniform(0.3, 1.0)
                np_color_b[ball_idx] = random.uniform(0.3, 1.0)
                ball_idx += 1

        ball_storage.set_data("position_x", np_pos_x)
        ball_storage.set_data("position_y", np_pos_y)
        ball_storage.set_data("velocity_x", np_vel_x)
        ball_storage.set_data("velocity_y", np_vel_y)
        ball_storage.set_data("radius", np_radius)
        ball_storage.set_data("world_id", np_world_id)
        ball_storage.set_data("color_r", np_color_r)
        ball_storage.set_data("color_g", np_color_g)
        ball_storage.set_data("color_b", np_color_b)
        ball_storage.set_count(self.total_balls)

        # Store ball data for renderer creation
        self._ball_radii = np_radius
        self._ball_colors = list(zip(np_color_r, np_color_g, np_color_b))
        self._ball_world_ids = np_world_id

        # Initialize wall data
        np_wall_local_x = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_local_y = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_extent_w = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_extent_h = np.zeros(self.total_walls, dtype=np.float32)
        np_wall_world_id = np.zeros(self.total_walls, dtype=np.int32)

        self._wall_extents: List[Tuple[float, float, float]] = []

        for wid, cfg in enumerate(self._world_configs):
            box_w = (cfg.half_width + self.wall_thickness) * 2
            box_h = (cfg.half_height + self.wall_thickness) * 2
            outer_half_w = box_w / 2
            outer_half_h = box_h / 2

            wall_specs = [
                (0.0, -outer_half_h + self.wall_thickness / 2, box_w, self.wall_thickness),
                (0.0, outer_half_h - self.wall_thickness / 2, box_w, self.wall_thickness),
                (-outer_half_w + self.wall_thickness / 2, 0.0, self.wall_thickness, box_h),
                (outer_half_w - self.wall_thickness / 2, 0.0, self.wall_thickness, box_h),
            ]

            for i, (lx, ly, w, h) in enumerate(wall_specs):
                wall_idx = wid * 4 + i
                np_wall_local_x[wall_idx] = lx
                np_wall_local_y[wall_idx] = ly
                np_wall_extent_w[wall_idx] = w
                np_wall_extent_h[wall_idx] = h
                np_wall_world_id[wall_idx] = wid
                self._wall_extents.append((w * self.scale / 2, 0.1, h * self.scale / 2))

        wall_storage.set_data("local_offset_x", np_wall_local_x)
        wall_storage.set_data("local_offset_y", np_wall_local_y)
        wall_storage.set_data("extent_w", np_wall_extent_w)
        wall_storage.set_data("extent_h", np_wall_extent_h)
        wall_storage.set_data("world_id", np_wall_world_id)
        wall_storage.set_count(self.total_walls)

        self._wall_world_ids = np_wall_world_id

    def initialize_renderer(self, title: str = "ECS Bouncing Balls") -> None:
        """Initialize the tiled renderer and create visual shapes."""
        self._renderer = TiledRenderer(
            width=self.screen_width,
            height=self.screen_height,
            num_worlds=self.num_worlds,
            grid_cols=self.grid_cols,
            grid_rows=self.grid_rows,
            scale=self.scale,
            title=title,
        )

        wall_color = (0.4, 0.4, 0.5)

        # Queue walls (first in transform order)
        for i in range(self.total_walls):
            wid = int(self._wall_world_ids[i])
            self._renderer.add_wall(
                name=f"wall_{i}",
                world_id=wid,
                extents=self._wall_extents[i],
                color=wall_color,
            )

        # Queue balls (after walls in transform order)
        for i in range(self.total_balls):
            wid = int(self._ball_world_ids[i])
            self._renderer.add_ball(
                name=f"ball_{i}",
                world_id=wid,
                radius=float(self._ball_radii[i]) * self.scale,
                color=self._ball_colors[i],
            )

        # Batch create all shapes and setup tiled rendering
        self._renderer.finalize()

        # Allocate transform buffer
        total_bodies = self.total_walls + self.total_balls
        self._transforms = wp.zeros(total_bodies, dtype=wp.transform, device=self.device)

    def initialize_systems(self, max_ball_radius: float = 10.0) -> None:
        """Initialize all ECS systems."""
        self._systems["rotation"] = RotationSystem(self.device)
        self._systems["physics"] = PhysicsSystem(self.device)
        self._systems["collision"] = CollisionSystem(
            num_balls=self.total_balls,
            num_worlds=self.num_worlds,
            max_radius=max_ball_radius,
            device=self.device,
        )
        self._systems["wall_transform"] = WallTransformSystem(self.scale, self.device)
        self._systems["ball_transform"] = BallTransformSystem(self.scale, self.device)

    def step(self, dt: float) -> None:
        """Execute one simulation step - all systems process all worlds."""
        ball_storage = self._archetypes.get_storage("ball")
        wall_storage = self._archetypes.get_storage("wall")

        # Update world rotations
        self._systems["rotation"].run(
            world_components=self._world_components,
            dt=dt,
        )

        # Physics (ball-wall collisions)
        self._systems["physics"].run(
            ball_storage=ball_storage,
            world_components=self._world_components,
            dt=dt,
        )

        # Ball-ball collisions
        self._systems["collision"].run(
            ball_storage=ball_storage,
            dt=dt,
        )

        # Compute render transforms (walls first, then balls)
        self._systems["wall_transform"].run(
            wall_storage=wall_storage,
            world_components=self._world_components,
            out_transforms=self._transforms,
        )

        self._systems["ball_transform"].run(
            ball_storage=ball_storage,
            out_transforms=self._transforms,
            offset=self.total_walls,
        )

    def render(self, time: float) -> None:
        """Render all worlds."""
        self._renderer.update_transforms(self._transforms)
        self._renderer.begin_frame(time)
        self._renderer.end_frame()

    def is_running(self) -> bool:
        """Check if simulation should continue."""
        return self._renderer.is_running()

    @property
    def world_components(self) -> WorldComponentStorage:
        """Access world-level components."""
        return self._world_components

    @property
    def archetypes(self) -> ArchetypeRegistry:
        """Access archetype registry."""
        return self._archetypes
