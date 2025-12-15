"""
Multi-ball Pong using Newton Physics Engine

A simple 2D pong game demonstrating Newton's rigid body physics.
Uses XPBD solver for collision resolution.

Controls:
- W/S: Move left paddle up/down
- I/K: Move right paddle up/down
- SPACE: Pause/resume
- R: Reset balls
- ESC/Q: Quit
"""

import time
import warnings
import numpy as np
import warp as wp

wp.config.enable_backward = False

import newton


class PongGame:
    """Multi-ball Pong game using Newton physics."""

    def __init__(
        self,
        viewer=None,
        num_balls: int = 5,
        arena_width: float = 20.0,
        arena_height: float = 12.0,
        ball_radius: float = 0.3,
        paddle_width: float = 0.4,
        paddle_height: float = 2.0,
        paddle_depth: float = 0.4,
        wall_thickness: float = 0.5,
        ball_speed: float = 8.0,
        paddle_speed: float = 10.0,
    ):
        self.viewer = viewer
        self.num_balls = num_balls
        self.arena_width = arena_width
        self.arena_height = arena_height
        self.ball_radius = ball_radius
        self.paddle_speed = paddle_speed
        self.ball_speed = ball_speed

        # Simulation parameters
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 8
        self.sim_dt = self.frame_dt / self.sim_substeps
        self.sim_time = 0.0

        # Score tracking
        self.score_left = 0
        self.score_right = 0

        # Performance tracking
        self.step_times = []

        # Key state tracking for reset
        self.r_key_was_pressed = False

        # Build the physics model
        builder = newton.ModelBuilder(up_axis="Z", gravity=0.0)  # No gravity for 2D pong

        # Shape configs
        wall_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,  # Static
            ke=1.0e5,
            kd=100.0,
            restitution=1.0,  # Perfect bounce
            mu=0.0,  # No friction
        )

        ball_cfg = newton.ModelBuilder.ShapeConfig(
            density=100.0,
            ke=1.0e5,
            kd=100.0,
            restitution=1.0,  # Perfect bounce
            mu=0.0,  # No friction
        )

        paddle_cfg = newton.ModelBuilder.ShapeConfig(
            density=500.0,  # Heavy paddles
            ke=1.0e5,
            kd=100.0,
            restitution=1.0,
            mu=0.0,
        )

        # Half dimensions
        hw = arena_width / 2
        hh = arena_height / 2
        wt = wall_thickness / 2

        # Create walls (static bodies - density=0 makes them immovable)
        # Top wall
        top_wall = builder.add_body(xform=wp.transform((0.0, hh + wt, 0.0), wp.quat_identity()))
        builder.add_shape_box(top_wall, hx=hw + wall_thickness, hy=wt, hz=wt, cfg=wall_cfg)

        # Bottom wall
        bottom_wall = builder.add_body(xform=wp.transform((0.0, -hh - wt, 0.0), wp.quat_identity()))
        builder.add_shape_box(bottom_wall, hx=hw + wall_thickness, hy=wt, hz=wt, cfg=wall_cfg)

        # Left wall (goal wall for right player)
        left_wall = builder.add_body(xform=wp.transform((-hw - wt, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_box(left_wall, hx=wt, hy=hh, hz=wt, cfg=wall_cfg)

        # Right wall (goal wall for left player)
        right_wall = builder.add_body(xform=wp.transform((hw + wt, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_box(right_wall, hx=wt, hy=hh, hz=wt, cfg=wall_cfg)

        # Store wall body indices for goal detection
        self.left_wall_idx = left_wall
        self.right_wall_idx = right_wall

        # Create paddles (dynamic bodies)
        paddle_x_offset = hw - 1.5  # Distance from center

        # Left paddle (body index 4)
        self.left_paddle_idx = builder.add_body(
            xform=wp.transform((-paddle_x_offset, 0.0, 0.0), wp.quat_identity())
        )
        builder.add_shape_box(
            self.left_paddle_idx,
            hx=paddle_width / 2,
            hy=paddle_height / 2,
            hz=paddle_depth / 2,
            cfg=paddle_cfg,
        )

        # Right paddle (body index 5)
        self.right_paddle_idx = builder.add_body(
            xform=wp.transform((paddle_x_offset, 0.0, 0.0), wp.quat_identity())
        )
        builder.add_shape_box(
            self.right_paddle_idx,
            hx=paddle_width / 2,
            hy=paddle_height / 2,
            hz=paddle_depth / 2,
            cfg=paddle_cfg,
        )

        # Create balls (dynamic bodies)
        self.ball_indices = []
        for i in range(num_balls):
            # Spread balls across the center
            y_offset = (i - num_balls / 2) * (ball_radius * 3)
            ball_idx = builder.add_body(
                xform=wp.transform((0.0, y_offset, 0.0), wp.quat_identity())
            )
            builder.add_shape_sphere(ball_idx, radius=ball_radius, cfg=ball_cfg)
            self.ball_indices.append(ball_idx)

        # Finalize model (suppress inertia warning for static bodies)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = builder.finalize()

        # Create solver with more iterations for stable collisions
        self.solver = newton.solvers.SolverXPBD(
            self.model,
            iterations=4,
            rigid_contact_relaxation=0.9,
            enable_restitution=True,
        )

        # Create states
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()

        # Initialize ball velocities
        self._initialize_ball_velocities()

        # Set up viewer if provided
        if self.viewer is not None:
            self.viewer.set_model(self.model)
            # Configure camera for top-down view (only for viewers with camera)
            if hasattr(self.viewer, 'camera') and self.viewer.camera is not None:
                from pyglet.math import Vec3 as PyVec3
                self.viewer.camera.pos = PyVec3(0.0, 0.0, 30.0)
                self.viewer.camera.pitch = -90.0
                self.viewer.camera.yaw = -90.0

    def _initialize_ball_velocities(self):
        """Give balls random initial velocities."""
        body_qd = self.state_0.body_qd.numpy()

        for i, ball_idx in enumerate(self.ball_indices):
            # Random angle
            angle = np.random.uniform(-np.pi / 4, np.pi / 4)
            direction = 1 if np.random.random() > 0.5 else -1

            vx = direction * self.ball_speed * np.cos(angle)
            vy = self.ball_speed * np.sin(angle)

            # body_qd is [wx, wy, wz, vx, vy, vz] (angular then linear)
            body_qd[ball_idx, 3] = vx
            body_qd[ball_idx, 4] = vy
            body_qd[ball_idx, 5] = 0.0

        self.state_0.body_qd.assign(body_qd)

    def reset_balls(self):
        """Reset all balls to center with new velocities."""
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()

        for i, ball_idx in enumerate(self.ball_indices):
            # Reset position to center
            y_offset = (i - self.num_balls / 2) * (self.ball_radius * 3)
            body_q[ball_idx] = [0.0, y_offset, 0.0, 0.0, 0.0, 0.0, 1.0]  # pos + quaternion

            # Random velocity
            angle = np.random.uniform(-np.pi / 4, np.pi / 4)
            direction = 1 if np.random.random() > 0.5 else -1
            vx = direction * self.ball_speed * np.cos(angle)
            vy = self.ball_speed * np.sin(angle)
            body_qd[ball_idx, 3] = vx
            body_qd[ball_idx, 4] = vy
            body_qd[ball_idx, 5] = 0.0

        self.state_0.body_q.assign(body_q)
        self.state_0.body_qd.assign(body_qd)

    def _apply_paddle_control(self):
        """Apply velocity-based control to paddles based on keyboard input."""
        if self.viewer is None or not hasattr(self.viewer, 'is_key_down'):
            return

        body_qd = self.state_0.body_qd.numpy()

        # Left paddle: W/S keys - direct velocity control
        # Note: Y axis is inverted in top-down view, so W (up on screen) = -Y
        left_vel = 0.0
        if self.viewer.is_key_down("w"):
            left_vel = -self.paddle_speed  # W = up on screen = -Y in world
        if self.viewer.is_key_down("s"):
            left_vel = self.paddle_speed   # S = down on screen = +Y in world
        body_qd[self.left_paddle_idx, 4] = left_vel

        # Right paddle: I/K keys - direct velocity control
        right_vel = 0.0
        if self.viewer.is_key_down("i"):
            right_vel = -self.paddle_speed  # I = up on screen = -Y in world
        if self.viewer.is_key_down("k"):
            right_vel = self.paddle_speed   # K = down on screen = +Y in world
        body_qd[self.right_paddle_idx, 4] = right_vel

        self.state_0.body_qd.assign(body_qd)

        # Reset balls with R key (edge-triggered)
        r_pressed = self.viewer.is_key_down("r")
        if r_pressed and not self.r_key_was_pressed:
            self.reset_balls()
            print("Balls reset!")
        self.r_key_was_pressed = r_pressed

    def _constrain_paddles(self):
        """Keep paddles within arena bounds and on their X position."""
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()

        max_y = self.arena_height / 2 - 1.0  # Paddle half-height margin

        for paddle_idx in [self.left_paddle_idx, self.right_paddle_idx]:
            # Clamp Y position
            y = body_q[paddle_idx, 1]
            if abs(y) > max_y:
                body_q[paddle_idx, 1] = np.sign(y) * max_y
                body_qd[paddle_idx, 4] = 0.0  # Stop Y velocity

            # Lock Z position and all rotations
            body_q[paddle_idx, 2] = 0.0  # Z = 0
            body_qd[paddle_idx, 0:3] = 0.0  # No angular velocity
            body_qd[paddle_idx, 3] = 0.0  # No X velocity
            body_qd[paddle_idx, 5] = 0.0  # No Z velocity

            # Reset orientation to identity
            body_q[paddle_idx, 3:7] = [0.0, 0.0, 0.0, 1.0]

        # Also constrain balls to Z=0 plane
        for ball_idx in self.ball_indices:
            body_q[ball_idx, 2] = 0.0
            body_qd[ball_idx, 5] = 0.0

        self.state_0.body_q.assign(body_q)
        self.state_0.body_qd.assign(body_qd)

    def _check_goals(self):
        """Check if any ball has gone past the goal lines."""
        body_q = self.state_0.body_q.numpy()

        goal_x = self.arena_width / 2 - 0.5

        for ball_idx in self.ball_indices:
            x = body_q[ball_idx, 0]

            if x < -goal_x:
                self.score_right += 1
                print(f"GOAL! Score: Left {self.score_left} - Right {self.score_right}")
                self._reset_single_ball(ball_idx, direction=1)
            elif x > goal_x:
                self.score_left += 1
                print(f"GOAL! Score: Left {self.score_left} - Right {self.score_right}")
                self._reset_single_ball(ball_idx, direction=-1)

    def _reset_single_ball(self, ball_idx: int, direction: int):
        """Reset a single ball to center."""
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()

        # Reset position
        idx_in_balls = self.ball_indices.index(ball_idx)
        y_offset = (idx_in_balls - self.num_balls / 2) * (self.ball_radius * 3)
        body_q[ball_idx, 0:3] = [0.0, y_offset, 0.0]
        body_q[ball_idx, 3:7] = [0.0, 0.0, 0.0, 1.0]

        # New velocity toward the scorer
        angle = np.random.uniform(-np.pi / 4, np.pi / 4)
        vx = direction * self.ball_speed * np.cos(angle)
        vy = self.ball_speed * np.sin(angle)
        body_qd[ball_idx] = [0.0, 0.0, 0.0, vx, vy, 0.0]

        self.state_0.body_q.assign(body_q)
        self.state_0.body_qd.assign(body_qd)

    def step(self):
        """Advance simulation by one frame."""
        start_time = time.perf_counter()

        # Apply paddle control before simulation (velocity-based)
        self._apply_paddle_control()

        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            # Collision detection and solver step
            contacts = self.model.collide(self.state_0, rigid_contact_margin=0.05)
            self.solver.step(self.state_0, self.state_1, None, contacts, self.sim_dt)

            # Swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

        # Post-simulation constraints
        self._constrain_paddles()
        self._check_goals()

        self.sim_time += self.frame_dt

        # Track step time
        elapsed = (time.perf_counter() - start_time) * 1000  # ms
        self.step_times.append(elapsed)

    def render(self):
        """Render the current state."""
        if self.viewer is None:
            return

        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.end_frame()

    def test(self):
        """Test method for compatibility with newton.examples.run."""
        pass

    def print_performance_stats(self):
        """Print performance statistics."""
        if len(self.step_times) < 10:
            return

        times = np.array(self.step_times[10:])  # Skip warmup
        print(f"\nRigid Body Pong Performance:")
        print(f"  Mean step time: {np.mean(times):.3f} ms")
        print(f"  Std step time:  {np.std(times):.3f} ms")
        print(f"  Min step time:  {np.min(times):.3f} ms")
        print(f"  Max step time:  {np.max(times):.3f} ms")
        print(f"  Steps/second:   {1000 / np.mean(times):.1f}")


def main():
    import argparse
    import ctypes
    import newton.examples

    # Use newton's example parser as base
    base_parser = newton.examples.create_parser()
    parser = argparse.ArgumentParser(
        parents=[base_parser],
        description="Multi-ball Pong using Newton Physics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num-balls", type=int, default=3, help="Number of balls")
    parser.add_argument("--ball-speed", type=float, default=8.0, help="Initial ball speed")
    parser.add_argument("--paddle-speed", type=float, default=10.0, help="Paddle movement speed")

    # Initialize viewer using newton's pattern
    viewer, args = newton.examples.init(parser)

    # Create game
    game = PongGame(
        viewer=viewer,
        num_balls=args.num_balls,
        ball_speed=args.ball_speed,
        paddle_speed=args.paddle_speed,
    )

    # Run with graceful window close handling
    try:
        headless = hasattr(args, 'headless') and args.headless
        num_frames = getattr(args, 'num_frames', 0)

        if headless and num_frames > 0:
            # Benchmark mode - run fixed number of frames
            for _ in range(num_frames):
                game.step()
                game.render()
        else:
            # Interactive mode
            while viewer.is_running():
                game.step()
                game.render()
    except (ctypes.ArgumentError, Exception) as e:
        # Handle X11 window close race condition
        if "NoneType" in str(e):
            pass  # Window was closed, exit gracefully
        else:
            raise

    game.print_performance_stats()
    print(f"\nFinal Score: Left {game.score_left} - Right {game.score_right}")


if __name__ == "__main__":
    main()
