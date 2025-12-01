"""
Pong - RL Environment

Implements the POMDP interface using the core Environment class.
Provides zero-copy observations via DLPack.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import random
import math

import numpy as np
import warp as wp

from core import World, Environment, ObservationSpec, Observation, AssetLibrary
from renderer import OpenGLRenderer, TileConfig

from .components import (
    BALL_X, BALL_Y, BALL_VEL_X, BALL_VEL_Y, BALL_RADIUS, BALL_ACTIVE,
    PADDLE_Y, PADDLE_VEL, PADDLE_HALF_HEIGHT, PADDLE_SIDE,
    WORLD_ID, INSTANCE_ID,
    ARENA_HALF_W, ARENA_HALF_H, PADDLE_X, PADDLE_WIDTH,
    SCORE_LEFT, SCORE_RIGHT, GOAL_SCORED_LEFT, GOAL_SCORED_RIGHT, ACTIVE_BALLS,
)
from .archetypes import BALL_ARCHETYPE, PADDLE_ARCHETYPE
from .systems import (
    BallPhysicsSystem,
    PaddlePhysicsSystem,
    BallPaddleCollisionSystem,
    GoalSystem,
    AIPaddleSystem,
)
from . import kernels


@dataclass
class PongConfig:
    """Configuration for Pong environment."""
    num_worlds: int = 64
    balls_per_world: int = 1
    paddles_per_world: int = 2

    # Arena dimensions
    arena_half_w: float = 200.0
    arena_half_h: float = 150.0

    # Paddle settings
    paddle_x: float = 180.0  # Distance from center
    paddle_width: float = 10.0
    paddle_half_height: float = 30.0
    paddle_speed: float = 200.0  # Max paddle velocity

    # Ball settings
    ball_radius: float = 8.0
    ball_speed_min: float = 150.0
    ball_speed_max: float = 250.0

    # Game settings
    win_score: int = 5
    dt: float = 1.0 / 60.0

    # Rendering settings
    screen_width: int = 1920
    screen_height: int = 1080
    grid_cols: int = 8
    grid_rows: int = 8


class PongEnvironment(Environment):
    """
    Multi-world Pong environment for RL training.

    Observation space (per world):
        Raw positions:
        - ball_x, ball_y: Ball position in world coordinates
        - paddle_y: Paddle Y positions

        Normalized positions (0.0 to 1.0):
        - ball_x_norm, ball_y_norm: Ball position normalized to [0, 1]
        - paddle_y_norm: Paddle Y position normalized to [0, 1]

        Other:
        - ball_vel_x, ball_vel_y: Ball velocity
        - ball_radius: Ball radius
        - paddle_side: Paddle side (0 = left, 1 = right)
        - arena_half_w, arena_half_h: Arena dimensions
        - score_left, score_right: Current scores

    Action space (per world):
        - 1 continuous value in [-1, 1] for player 1 (left) paddle velocity
        - Player 2 (right) paddle is AI-controlled

    Reward:
        - +1 for scoring a goal
        - -1 for opponent scoring

    Args:
        config: PongConfig with environment settings
        render: If True, create a visualization window
    """

    def __init__(self, config: Optional[PongConfig] = None, render: bool = False):
        self.config = config or PongConfig()
        self._render_mode = render

        # Build world first (needed before super().__init__)
        self._build_world()

        # Define observation spec (raw positions - normalized versions provided via _gather_observation)
        obs_spec = ObservationSpec(
            components={
                "ball_x": ("ball", "ball_x"),
                "ball_y": ("ball", "ball_y"),
                "ball_vel_x": ("ball", "ball_vel_x"),
                "ball_vel_y": ("ball", "ball_vel_y"),
                "ball_radius": ("ball", "ball_radius"),
                "paddle_y": ("paddle", "paddle_y"),
                "paddle_side": ("paddle", "paddle_side"),
            },
            resources={
                "arena_half_w": "world_data.arena_half_w",
                "arena_half_h": "world_data.arena_half_h",
                "score_left": "world_data.score_left",
                "score_right": "world_data.score_right",
            },
        )

        # Asset library for rendering
        self._assets: Optional[AssetLibrary] = None

        super().__init__(self.world, obs_spec, dt=self.config.dt, render=render)

        # Allocate reward and done buffers
        self._reward_left = wp.zeros(self.config.num_worlds, dtype=float, device="cuda")
        self._reward_right = wp.zeros(self.config.num_worlds, dtype=float, device="cuda")
        self._done = wp.zeros(self.config.num_worlds, dtype=wp.bool, device="cuda")

        # Action buffer (single player: only player 1/left paddle)
        self._actions = wp.zeros(
            self.config.num_worlds,
            dtype=float,
            device="cuda",
        )

        # Normalized observation buffers
        total_balls = self.config.num_worlds * self.config.balls_per_world
        total_paddles = self.config.num_worlds * self.config.paddles_per_world
        self._ball_x_norm = wp.zeros(total_balls, dtype=float, device="cuda")
        self._ball_y_norm = wp.zeros(total_balls, dtype=float, device="cuda")
        self._paddle_y_norm = wp.zeros(total_paddles, dtype=float, device="cuda")

    def _build_world(self) -> None:
        """Construct the ECS world."""
        cfg = self.config

        self.world = World(device="cuda", num_worlds=cfg.num_worlds)

        # Calculate capacities
        total_balls = cfg.num_worlds * cfg.balls_per_world
        total_paddles = cfg.num_worlds * cfg.paddles_per_world
        total_walls = cfg.num_worlds * 2 if self._render_mode else 0  # 2 walls per world
        total_entities = total_balls + total_paddles + total_walls

        # Register archetypes
        self.world.register_archetype(BALL_ARCHETYPE, total_balls)
        self.world.register_archetype(PADDLE_ARCHETYPE, total_paddles)

        # Create world-level resource storage
        self.world.add_resource_storage(
            "world_data",
            cfg.num_worlds,
            [
                ARENA_HALF_W, ARENA_HALF_H,
                PADDLE_X, PADDLE_WIDTH,
                SCORE_LEFT, SCORE_RIGHT,
                GOAL_SCORED_LEFT, GOAL_SCORED_RIGHT,
                ACTIVE_BALLS,
            ],
        )

        # Allocate transforms (extra space for walls when rendering)
        self._transforms = wp.zeros(total_entities, dtype=wp.transform, device="cuda")

        # Set entity counts
        self.world.get_archetype("ball").set_count(total_balls)
        self.world.get_archetype("paddle").set_count(total_paddles)

        # Add systems
        self.world.add_system(BallPhysicsSystem(self._transforms))
        self.world.add_system(PaddlePhysicsSystem(self._transforms))
        self.world.add_system(BallPaddleCollisionSystem(
            self._transforms, cfg.paddles_per_world
        ))
        self.world.add_system(GoalSystem(self._transforms))

        # AI system for player 2 (right paddle) - runs after other systems
        self.world.add_system(AIPaddleSystem(
            self._transforms,
            cfg.balls_per_world,
            cfg.paddle_speed,
        ))

        # Register reset kernels
        self._register_resets()

    def _register_resets(self) -> None:
        """Register reset kernels for all archetypes."""
        cfg = self.config
        balls = self.world.get_archetype("ball")
        paddles = self.world.get_archetype("paddle")
        world_data = self.world.get_resource_storage("world_data")

        # World data reset
        self.world.register_resource_reset(
            "world_data",
            kernels.reset_world_data,
            lambda: [
                cfg.arena_half_w,
                cfg.arena_half_h,
                cfg.paddle_x,
                cfg.paddle_width,
                cfg.balls_per_world,
                world_data["arena_half_w"],
                world_data["arena_half_h"],
                world_data["paddle_x"],
                world_data["paddle_width"],
                world_data["score_left"],
                world_data["score_right"],
                world_data["goal_scored_left"],
                world_data["goal_scored_right"],
                world_data["active_balls"],
            ],
        )

        # Ball reset
        balls.register_reset(
            kernels.reset_balls,
            lambda: [
                random.randint(0, 2**31 - 1),
                cfg.balls_per_world,
                cfg.ball_radius,
                cfg.ball_speed_min,
                cfg.ball_speed_max,
                world_data["arena_half_w"],
                world_data["arena_half_h"],
                balls["ball_x"],
                balls["ball_y"],
                balls["ball_vel_x"],
                balls["ball_vel_y"],
                balls["ball_radius"],
                balls["ball_active"],
                balls["world_id"],
                balls["instance_id"],
                self._transforms,
            ],
            world_id_component="world_id",
        )

        # Paddle reset
        paddles.register_reset(
            kernels.reset_paddles,
            lambda: [
                cfg.paddles_per_world,
                cfg.paddle_half_height,
                world_data["paddle_x"],
                paddles["paddle_y"],
                paddles["paddle_vel"],
                paddles["paddle_half_height"],
                paddles["paddle_side"],
                paddles["world_id"],
                paddles["instance_id"],  # Read existing, don't overwrite
                self._transforms,
            ],
            world_id_component="world_id",
        )

    def reset(self, world_mask: Optional[wp.array] = None) -> Observation:
        """
        Reset environments and return initial observation.

        Args:
            world_mask: Boolean array of shape (num_worlds,).
                        True = reset that world. None = reset all.

        Returns:
            Initial observation (zero-copy GPU arrays)
        """
        self.world.reset(world_mask)
        return self._gather_observation()

    def _gather_observation(self) -> Observation:
        """
        Gather observation with normalized positions.

        Returns observation with normalized ball/paddle positions in [0, 1]:
        - ball_x_norm, ball_y_norm: Ball position normalized
        - paddle_y_norm: Paddle Y position normalized
        """
        # Get base observation from parent
        obs = super()._gather_observation()

        balls = self.world.get_archetype("ball")
        paddles = self.world.get_archetype("paddle")
        world_data = self.world.get_resource_storage("world_data")

        # Normalize ball positions
        wp.launch(
            kernels.normalize_ball_obs,
            dim=balls.count,
            inputs=[
                balls["ball_x"],
                balls["ball_y"],
                balls["world_id"],
                world_data["arena_half_w"],
                world_data["arena_half_h"],
                self._ball_x_norm,
                self._ball_y_norm,
            ],
            device="cuda",
        )

        # Normalize paddle positions
        wp.launch(
            kernels.normalize_paddle_obs,
            dim=paddles.count,
            inputs=[
                paddles["paddle_y"],
                paddles["world_id"],
                world_data["arena_half_h"],
                self._paddle_y_norm,
            ],
            device="cuda",
        )

        # Add normalized arrays to observation
        obs.arrays["ball_x_norm"] = self._ball_x_norm
        obs.arrays["ball_y_norm"] = self._ball_y_norm
        obs.arrays["paddle_y_norm"] = self._paddle_y_norm

        return obs

    def step(
        self,
        actions: wp.array,
    ) -> tuple[Observation, wp.array, wp.array]:
        """
        Step simulation with given actions.

        Args:
            actions: Player 1 paddle velocities, shape (num_worlds,).
                     Values in [-1, 1] are scaled by paddle_speed.
                     Player 2 (right paddle) is AI-controlled.

        Returns:
            observation: Current state (zero-copy)
            reward: Per-world reward for left player, shape (num_worlds,)
            done: Per-world termination flags, shape (num_worlds,)
        """
        cfg = self.config
        paddles = self.world.get_archetype("paddle")
        world_data = self.world.get_resource_storage("world_data")

        # Apply actions to player 1 (left paddle) only
        # Player 2 (right paddle) is controlled by AIPaddleSystem
        wp.launch(
            kernels.apply_player1_actions,
            dim=paddles.count,
            inputs=[
                actions,
                paddles["paddle_vel"],
                paddles["world_id"],
                paddles["paddle_side"],
            ],
            device="cuda",
        )

        # Run physics step
        self.world.step(self.dt)

        # Update scores from goal flags
        wp.launch(
            kernels.update_scores,
            dim=cfg.num_worlds,
            inputs=[
                world_data["goal_scored_left"],
                world_data["goal_scored_right"],
                world_data["score_left"],
                world_data["score_right"],
            ],
            device="cuda",
        )

        # Compute rewards
        wp.launch(
            kernels.compute_rewards,
            dim=cfg.num_worlds,
            inputs=[
                world_data["goal_scored_left"],
                world_data["goal_scored_right"],
                self._reward_left,
                self._reward_right,
            ],
            device="cuda",
        )

        # Check for game over (all balls gone)
        wp.launch(
            kernels.check_done,
            dim=cfg.num_worlds,
            inputs=[
                world_data["active_balls"],
                self._done,
            ],
            device="cuda",
        )

        # Clear goal flags for next step
        all_mask = wp.ones(cfg.num_worlds, dtype=wp.bool, device="cuda")
        wp.launch(
            kernels.clear_goal_flags,
            dim=cfg.num_worlds,
            inputs=[
                all_mask,
                world_data["goal_scored_left"],
                world_data["goal_scored_right"],
            ],
            device="cuda",
        )

        return self._gather_observation(), self._reward_left, self._done

    def get_ball_positions(self) -> wp.array:
        """Get ball positions from transforms (for rendering or additional obs)."""
        return self._transforms

    @property
    def transforms(self) -> wp.array:
        """Access transform buffer (for rendering)."""
        return self._transforms

    @property
    def reward_right(self) -> wp.array:
        """Get right player rewards (opposite of left)."""
        return self._reward_right

    def render(self) -> None:
        """Render frame."""
        super().render()

    # =========================================================================
    # Rendering
    # =========================================================================

    def _setup_renderer(self) -> OpenGLRenderer:
        """Setup the renderer with Pong assets."""
        cfg = self.config

        # Compute tile dimensions
        tile_width = cfg.screen_width // cfg.grid_cols
        tile_height = cfg.screen_height // cfg.grid_rows

        # Create tile config
        tile_config = TileConfig(
            num_tiles=cfg.num_worlds,
            tile_width=tile_width,
            tile_height=tile_height,
            grid_cols=cfg.grid_cols,
            grid_rows=cfg.grid_rows,
            draw_borders=False,
        )

        # Create renderer with world bounds for correct camera projection
        renderer = OpenGLRenderer(
            width=cfg.screen_width,
            height=cfg.screen_height,
            title=f"Pong - {cfg.num_worlds} Worlds",
            tile_config=tile_config,
            world_bounds=(cfg.arena_half_w, cfg.arena_half_h),
        )

        # Create asset library
        self._assets = AssetLibrary()

        # Ball asset
        ball_asset = self._assets.create_sphere("ball", radius=cfg.ball_radius)
        renderer.register_asset(ball_asset, color=(1.0, 1.0, 1.0))

        # Paddle asset (single asset, per-instance colors via create_instances)
        paddle_extents = (cfg.paddle_width / 2, 10.0, cfg.paddle_half_height)
        paddle_asset = self._assets.create_box("paddle", extents=paddle_extents)
        renderer.register_asset(paddle_asset, color=(0.5, 0.5, 0.5))  # Default (overridden per-instance)

        # Wall assets (top and bottom)
        wall_half_w = cfg.arena_half_w + 10.0
        wall_thickness = 5.0
        wall_extents = (wall_half_w, 10.0, wall_thickness)
        wall_asset = self._assets.create_box("wall", extents=wall_extents)
        renderer.register_asset(wall_asset, color=(0.3, 0.3, 0.4))

        # Create ball instances
        balls = self.world.get_archetype("ball")
        total_balls = cfg.num_worlds * cfg.balls_per_world
        ball_instance_ids = []

        for i in range(total_balls):
            wid = i // cfg.balls_per_world
            ids = renderer.create_instances(
                ball_asset.id, count=1, tile_id=wid,
                colors=[(1.0, 1.0, 1.0)]
            )
            ball_instance_ids.extend(ids)

        # Update ball instance_id component
        balls.set_data("instance_id", np.array(ball_instance_ids, dtype=np.int32))

        # Create paddle instances with per-instance colors
        paddles = self.world.get_archetype("paddle")
        total_paddles = cfg.num_worlds * cfg.paddles_per_world
        paddle_instance_ids = []

        # Define colors for each side
        paddle_colors = {
            0: (1.0, 0.2, 0.2),  # Red for player 1 (left side)
            1: (0.2, 1.0, 0.2),  # Green for AI (right side)
        }

        for i in range(total_paddles):
            wid = i // cfg.paddles_per_world
            side = i % cfg.paddles_per_world
            color = paddle_colors[side]
            ids = renderer.create_instances(
                paddle_asset.id, count=1, tile_id=wid,
                colors=[color]
            )
            paddle_instance_ids.extend(ids)

        # Update paddle instance_id component
        paddles.set_data("instance_id", np.array(paddle_instance_ids, dtype=np.int32))

        # Create wall instances (2 per world: top and bottom)
        # We'll create static walls and set their transforms once
        self._wall_instance_ids = []
        for wid in range(cfg.num_worlds):
            # Top wall
            top_ids = renderer.create_instances(
                wall_asset.id, count=1, tile_id=wid,
                colors=[(0.3, 0.3, 0.4)]
            )
            # Bottom wall
            bottom_ids = renderer.create_instances(
                wall_asset.id, count=1, tile_id=wid,
                colors=[(0.3, 0.3, 0.4)]
            )
            self._wall_instance_ids.append((top_ids[0], bottom_ids[0]))

        # Finalize renderer
        renderer.finalize()

        # Set wall transforms (static)
        self._set_wall_transforms(cfg.arena_half_h)

        # Create score labels for each tile
        renderer.create_tile_labels(font_size=16, color=(255, 255, 255, 255))

        return renderer

    def _set_wall_transforms(self, arena_half_h: float) -> None:
        """Set static wall transforms."""
        cfg = self.config
        wall_y_offset = arena_half_h + 5.0  # Wall thickness / 2

        # Build wall transforms on CPU
        num_walls = len(self._wall_instance_ids) * 2
        wall_iids = np.zeros(num_walls, dtype=np.int32)
        wall_z = np.zeros(num_walls, dtype=np.float32)

        for i, (top_iid, bottom_iid) in enumerate(self._wall_instance_ids):
            wall_iids[i * 2] = top_iid
            wall_iids[i * 2 + 1] = bottom_iid
            wall_z[i * 2] = wall_y_offset
            wall_z[i * 2 + 1] = -wall_y_offset

        # Copy to GPU
        wall_iids_gpu = wp.array(wall_iids, dtype=int, device="cuda")
        wall_z_gpu = wp.array(wall_z, dtype=float, device="cuda")

        # Launch kernel to set transforms
        wp.launch(
            _set_wall_transform_kernel,
            dim=num_walls,
            inputs=[wall_iids_gpu, wall_z_gpu, self._transforms],
            device="cuda",
        )

    def _get_transforms(self) -> wp.array:
        """Return transforms array for rendering."""
        return self._transforms


@wp.kernel
def _set_wall_transform_kernel(
    wall_iids: wp.array(dtype=int),
    wall_z: wp.array(dtype=float),
    transforms: wp.array(dtype=wp.transform),
):
    """Set wall transforms at fixed positions."""
    tid = wp.tid()
    iid = wall_iids[tid]
    z = wall_z[tid]
    transforms[iid] = wp.transform(
        wp.vec3(0.0, 0.0, z),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )
