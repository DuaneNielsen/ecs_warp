"""
Pong - RL Environment

Implements the POMDP interface using the core Environment class.
Provides zero-copy observations via DLPack with auto-reset support.
"""

from typing import Optional
import warp as wp

from core import Environment, ObservationSpec, Observation, StepResult
from renderer import OpenGLRenderer

from .simulation import (
    PongWorld,
    PongConfig,
    update_scores_kernel,
    compute_rewards_kernel,
    check_done_kernel,
    clear_goal_flags_kernel,
    normalize_ball_obs_kernel,
    normalize_paddle_obs_kernel,
)


class PongEnvironment(Environment):
    """
    Multi-world Pong environment for RL training.

    Observation space (per world):
        Raw positions:
        - ball_pos_x, ball_pos_y: Ball position in world coordinates
        - paddle_pos_y: Paddle Y positions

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

    Auto-Reset:
        Uses the Environment._auto_reset_step() pattern to preserve S A S' triples.
        When a world terminates (all balls gone), the terminal observation is
        captured before reset and returned in info["terminal_observation"].

    Args:
        config: PongConfig with environment settings
        render: If True, create a visualization window
    """

    def __init__(self, config: Optional[PongConfig] = None, render: bool = False):
        self.config = config or PongConfig()
        self._render_mode = render

        # Build world
        self._pong_world = PongWorld(self.config)
        self._pong_world.initialize()

        # Define observation spec
        obs_spec = ObservationSpec(
            components={
                "ball_pos_x": ("ball", "pos_x"),
                "ball_pos_y": ("ball", "pos_y"),
                "ball_vel_x": ("ball", "vel_x"),
                "ball_vel_y": ("ball", "vel_y"),
                "ball_radius": ("ball", "radius"),
                "ball_active": ("ball", "active"),
                "paddle_pos_y": ("paddle", "pos_y"),
                "paddle_side": ("paddle", "side"),
            },
            resources={},
        )

        super().__init__(
            self._pong_world,
            obs_spec,
            dt=self.config.dt,
            render=render,
        )

        # Allocate reward and done buffers
        self._reward = wp.zeros(self.config.num_worlds, dtype=float, device="cuda")
        self._done = wp.zeros(self.config.num_worlds, dtype=wp.bool, device="cuda")

        # All-true mask for clearing goal flags
        self._all_mask = wp.ones(self.config.num_worlds, dtype=wp.bool, device="cuda")

        # Normalized observation buffers
        total_balls = self.config.num_worlds * self.config.balls_per_world
        total_paddles = self.config.num_worlds * self.config.paddles_per_world
        self._ball_x_norm = wp.zeros(total_balls, dtype=float, device="cuda")
        self._ball_y_norm = wp.zeros(total_balls, dtype=float, device="cuda")
        self._paddle_y_norm = wp.zeros(total_paddles, dtype=float, device="cuda")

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

        balls = self._pong_world.balls
        paddles = self._pong_world.paddles
        arenas = self._pong_world.arenas

        # Normalize ball positions
        wp.launch(
            normalize_ball_obs_kernel,
            dim=balls.count,
            inputs=[
                balls["pos_x"],
                balls["pos_y"],
                balls["world_id"],
                arenas["half_w"],
                arenas["half_h"],
                self._ball_x_norm,
                self._ball_y_norm,
            ],
            device="cuda",
        )

        # Normalize paddle positions
        wp.launch(
            normalize_paddle_obs_kernel,
            dim=paddles.count,
            inputs=[
                paddles["pos_y"],
                paddles["world_id"],
                arenas["half_h"],
                self._paddle_y_norm,
            ],
            device="cuda",
        )

        # Add normalized arrays to observation
        obs.arrays["ball_x_norm"] = self._ball_x_norm
        obs.arrays["ball_y_norm"] = self._ball_y_norm
        obs.arrays["paddle_y_norm"] = self._paddle_y_norm

        # Add arena data
        obs.arrays["arena_half_w"] = arenas["half_w"]
        obs.arrays["arena_half_h"] = arenas["half_h"]
        obs.arrays["score_left"] = arenas["score_left"]
        obs.arrays["score_right"] = arenas["score_right"]

        return obs

    def step(self, actions: wp.array) -> StepResult:
        """
        Step simulation with given actions.

        Args:
            actions: Player 1 paddle velocities, shape (num_worlds,).
                     Values in [-1, 1] are scaled by paddle_speed.
                     Player 2 (right paddle) is AI-controlled.

        Returns:
            StepResult containing:
            - observation: Current state (initial for reset worlds)
            - reward: Per-world reward for left player
            - done: Per-world termination flags
            - info: Contains "terminal_observation" for done worlds
        """
        arenas = self._pong_world.arenas

        # Run physics step (includes action application and AI)
        self._pong_world.step(self.dt, actions)

        # Update scores from goal flags
        wp.launch(
            update_scores_kernel,
            dim=self.config.num_worlds,
            inputs=[
                arenas["goal_left"],
                arenas["goal_right"],
                arenas["score_left"],
                arenas["score_right"],
            ],
            device="cuda",
        )

        # Compute rewards
        wp.launch(
            compute_rewards_kernel,
            dim=self.config.num_worlds,
            inputs=[
                arenas["goal_left"],
                arenas["goal_right"],
                self._reward,
            ],
            device="cuda",
        )

        # Check for game over (all balls gone)
        wp.launch(
            check_done_kernel,
            dim=self.config.num_worlds,
            inputs=[
                arenas["active_balls"],
                self._done,
            ],
            device="cuda",
        )

        # Clear goal flags for next step
        wp.launch(
            clear_goal_flags_kernel,
            dim=self.config.num_worlds,
            inputs=[
                self._all_mask,
                arenas["goal_left"],
                arenas["goal_right"],
            ],
            device="cuda",
        )

        # Auto-reset with S A S' preservation
        return self._auto_reset_step(self._done, self._reward)

    @property
    def transforms(self) -> wp.array:
        """Access transform buffer (for rendering)."""
        return self._pong_world.transforms

    # =========================================================================
    # Rendering
    # =========================================================================

    def _setup_renderer(self) -> OpenGLRenderer:
        """Setup the renderer with Pong assets."""
        return self._pong_world.setup_renderer(render=True)

    def _get_transforms(self) -> wp.array:
        """Return transforms array for rendering."""
        return self._pong_world.transforms


# Re-export PongConfig for convenience
__all__ = ["PongEnvironment", "PongConfig"]
