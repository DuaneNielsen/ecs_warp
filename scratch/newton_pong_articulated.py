"""
Multi-ball Pong using Newton Physics Engine - Articulated Version

Uses prismatic joints for balls and paddles to get normalized coordinates.
Compare performance with rigid body version (newton_pong.py).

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


class PongGameArticulated:
    """Multi-ball Pong game using Newton physics with articulated joints."""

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
        self.paddle_height = paddle_height

        # Simulation parameters
        self.fps = 60
        self.frame_dt = 1.0 / self.fps
        self.sim_substeps = 16  # More substeps for joint stability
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
        builder = newton.ModelBuilder(up_axis="Z", gravity=0.0)

        # Shape configs
        wall_cfg = newton.ModelBuilder.ShapeConfig(
            density=0.0,
            ke=1.0e5,
            kd=100.0,
            restitution=1.0,
            mu=0.0,
        )

        ball_cfg = newton.ModelBuilder.ShapeConfig(
            density=100.0,
            ke=1.0e5,
            kd=100.0,
            restitution=1.0,
            mu=0.0,
        )

        paddle_cfg = newton.ModelBuilder.ShapeConfig(
            density=500.0,
            ke=1.0e5,
            kd=100.0,
            restitution=1.0,
            mu=0.0,
        )

        # Half dimensions
        hw = arena_width / 2
        hh = arena_height / 2
        wt = wall_thickness / 2

        # Create walls (static bodies)
        top_wall = builder.add_body(xform=wp.transform((0.0, hh + wt, 0.0), wp.quat_identity()))
        builder.add_shape_box(top_wall, hx=hw + wall_thickness, hy=wt, hz=wt, cfg=wall_cfg)

        bottom_wall = builder.add_body(xform=wp.transform((0.0, -hh - wt, 0.0), wp.quat_identity()))
        builder.add_shape_box(bottom_wall, hx=hw + wall_thickness, hy=wt, hz=wt, cfg=wall_cfg)

        left_wall = builder.add_body(xform=wp.transform((-hw - wt, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_box(left_wall, hx=wt, hy=hh, hz=wt, cfg=wall_cfg)

        right_wall = builder.add_body(xform=wp.transform((hw + wt, 0.0, 0.0), wp.quat_identity()))
        builder.add_shape_box(right_wall, hx=wt, hy=hh, hz=wt, cfg=wall_cfg)

        # =====================
        # Create paddles as articulations with prismatic joints
        # =====================
        paddle_x_offset = hw - 1.5

        # Left paddle: world -> prismatic Y -> paddle body
        # Body at origin - joint positions it
        self.left_paddle_body = builder.add_body()
        builder.add_shape_box(
            self.left_paddle_body,
            hx=paddle_width / 2,
            hy=paddle_height / 2,
            hz=paddle_depth / 2,
            cfg=paddle_cfg,
        )

        # Prismatic joint along Y axis, parent=-1 means world
        self.left_paddle_joint = builder.add_joint_prismatic(
            parent=-1,
            child=self.left_paddle_body,
            parent_xform=wp.transform((-paddle_x_offset, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform_identity(),
            axis=(0.0, 1.0, 0.0),
            limit_lower=-hh + paddle_height / 2 + 0.1,
            limit_upper=hh - paddle_height / 2 - 0.1,
        )

        # Right paddle: world -> prismatic Y -> paddle body
        self.right_paddle_body = builder.add_body()
        builder.add_shape_box(
            self.right_paddle_body,
            hx=paddle_width / 2,
            hy=paddle_height / 2,
            hz=paddle_depth / 2,
            cfg=paddle_cfg,
        )

        self.right_paddle_joint = builder.add_joint_prismatic(
            parent=-1,
            child=self.right_paddle_body,
            parent_xform=wp.transform((paddle_x_offset, 0.0, 0.0), wp.quat_identity()),
            child_xform=wp.transform_identity(),
            axis=(0.0, 1.0, 0.0),
            limit_lower=-hh + paddle_height / 2 + 0.1,
            limit_upper=hh - paddle_height / 2 - 0.1,
        )

        # =====================
        # Create balls with D6 joint (X,Y translation only = planar)
        # =====================
        self.ball_bodies = []
        self.ball_joints = []  # D6 joint indices (each has 2 DOFs: X, Y)

        for i in range(num_balls):
            y_offset = (i - num_balls / 2) * (ball_radius * 3)

            # Ball body
            ball_body = builder.add_body()
            builder.add_shape_sphere(ball_body, radius=ball_radius, cfg=ball_cfg)
            self.ball_bodies.append(ball_body)

            # D6 joint with only X and Y linear axes (planar motion)
            x_axis = newton.ModelBuilder.JointDofConfig(
                axis=newton.Axis.X,
                limit_lower=-hw + ball_radius,
                limit_upper=hw - ball_radius,
            )
            y_axis = newton.ModelBuilder.JointDofConfig(
                axis=newton.Axis.Y,
                limit_lower=-hh + ball_radius,
                limit_upper=hh - ball_radius,
            )

            joint = builder.add_joint_d6(
                parent=-1,
                child=ball_body,
                linear_axes=[x_axis, y_axis],
                angular_axes=[],  # No rotation allowed
                parent_xform=wp.transform((0.0, y_offset, 0.0), wp.quat_identity()),
                child_xform=wp.transform_identity(),
            )
            self.ball_joints.append(joint)

        # Finalize model
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model = builder.finalize()

        # Create solver - SemiImplicit handles both articulations and contacts
        # Very high stiffness to make joints act rigid
        self.solver = newton.solvers.SolverSemiImplicit(
            self.model,
            joint_attach_ke=1e6,
            joint_attach_kd=1e4,
        )

        # Create states and control
        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()

        # Initialize ball velocities via joint velocities
        self._initialize_ball_velocities()

        # Evaluate forward kinematics to sync body positions with joint positions
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

        # Set up viewer if provided
        if self.viewer is not None:
            self.viewer.set_model(self.model)
            if hasattr(self.viewer, 'camera') and self.viewer.camera is not None:
                from pyglet.math import Vec3 as PyVec3
                self.viewer.camera.pos = PyVec3(0.0, 0.0, 30.0)
                self.viewer.camera.pitch = -90.0
                self.viewer.camera.yaw = -90.0

    def _initialize_ball_velocities(self):
        """Give balls random initial velocities via joint velocities."""
        joint_qd = self.state_0.joint_qd.numpy()

        print(f"Joint qd shape: {joint_qd.shape}")
        print(f"Ball joint indices: {self.ball_joints}")
        print(f"Model joint_qd_start: {self.model.joint_qd_start.numpy()}")

        for i in range(self.num_balls):
            angle = np.random.uniform(-np.pi / 4, np.pi / 4)
            direction = 1 if np.random.random() > 0.5 else -1

            vx = direction * self.ball_speed * np.cos(angle)
            vy = self.ball_speed * np.sin(angle)

            # D6 joint: get the start index for this joint's velocities
            joint_idx = self.ball_joints[i]
            qd_start = self.model.joint_qd_start.numpy()[joint_idx]

            joint_qd[qd_start] = vx      # X velocity
            joint_qd[qd_start + 1] = vy  # Y velocity
            print(f"Ball {i}: qd_start={qd_start}, vx={vx:.2f}, vy={vy:.2f}")

        self.state_0.joint_qd.assign(joint_qd)
        print(f"After assign: {self.state_0.joint_qd.numpy()}")

    def reset_balls(self):
        """Reset all balls to center with new velocities."""
        joint_q = self.state_0.joint_q.numpy()
        joint_qd = self.state_0.joint_qd.numpy()

        for i in range(self.num_balls):
            joint_idx = self.ball_joints[i]
            q_start = self.model.joint_q_start.numpy()[joint_idx]
            qd_start = self.model.joint_qd_start.numpy()[joint_idx]

            # Reset positions
            joint_q[q_start] = 0.0      # X
            joint_q[q_start + 1] = 0.0  # Y

            # Random velocity
            angle = np.random.uniform(-np.pi / 4, np.pi / 4)
            direction = 1 if np.random.random() > 0.5 else -1
            vx = direction * self.ball_speed * np.cos(angle)
            vy = self.ball_speed * np.sin(angle)

            joint_qd[qd_start] = vx
            joint_qd[qd_start + 1] = vy

        self.state_0.joint_q.assign(joint_q)
        self.state_0.joint_qd.assign(joint_qd)

        # Update body positions from joint positions
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

    def _apply_paddle_control(self):
        """Apply velocity-based control to paddles via joint velocities."""
        if self.viewer is None or not hasattr(self.viewer, 'is_key_down'):
            return

        joint_qd = self.state_0.joint_qd.numpy()

        # Left paddle: W/S keys
        left_vel = 0.0
        if self.viewer.is_key_down("w"):
            left_vel = -self.paddle_speed
        if self.viewer.is_key_down("s"):
            left_vel = self.paddle_speed
        joint_qd[self.left_paddle_joint] = left_vel

        # Right paddle: I/K keys
        right_vel = 0.0
        if self.viewer.is_key_down("i"):
            right_vel = -self.paddle_speed
        if self.viewer.is_key_down("k"):
            right_vel = self.paddle_speed
        joint_qd[self.right_paddle_joint] = right_vel

        self.state_0.joint_qd.assign(joint_qd)

        # Reset balls with R key (edge-triggered)
        r_pressed = self.viewer.is_key_down("r")
        if r_pressed and not self.r_key_was_pressed:
            self.reset_balls()
            print("Balls reset!")
        self.r_key_was_pressed = r_pressed

    def _check_goals(self):
        """Check if any ball has gone past the goal lines."""
        joint_q = self.state_0.joint_q.numpy()

        goal_x = self.arena_width / 2 - 0.5

        for i in range(self.num_balls):
            joint_idx = self.ball_joints[i]
            q_start = self.model.joint_q_start.numpy()[joint_idx]
            x = joint_q[q_start]  # X is first DOF

            if x < -goal_x:
                self.score_right += 1
                print(f"GOAL! Score: Left {self.score_left} - Right {self.score_right}")
                self._reset_single_ball(i, direction=1)
            elif x > goal_x:
                self.score_left += 1
                print(f"GOAL! Score: Left {self.score_left} - Right {self.score_right}")
                self._reset_single_ball(i, direction=-1)

    def _reset_single_ball(self, ball_idx: int, direction: int):
        """Reset a single ball to center."""
        joint_q = self.state_0.joint_q.numpy()
        joint_qd = self.state_0.joint_qd.numpy()

        joint_idx = self.ball_joints[ball_idx]
        q_start = self.model.joint_q_start.numpy()[joint_idx]
        qd_start = self.model.joint_qd_start.numpy()[joint_idx]

        # Reset position
        joint_q[q_start] = 0.0      # X
        joint_q[q_start + 1] = 0.0  # Y

        # New velocity
        angle = np.random.uniform(-np.pi / 4, np.pi / 4)
        vx = direction * self.ball_speed * np.cos(angle)
        vy = self.ball_speed * np.sin(angle)
        joint_qd[qd_start] = vx
        joint_qd[qd_start + 1] = vy

        self.state_0.joint_q.assign(joint_q)
        self.state_0.joint_qd.assign(joint_qd)

        # Update body positions
        newton.eval_fk(self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0)

    def step(self):
        """Advance simulation by one frame."""
        start_time = time.perf_counter()

        # Apply paddle control
        self._apply_paddle_control()

        for _ in range(self.sim_substeps):
            self.state_0.clear_forces()

            # Collision detection and solver step
            contacts = self.model.collide(self.state_0, rigid_contact_margin=0.05)
            self.solver.step(self.state_0, self.state_1, self.control, contacts, self.sim_dt)

            # Swap states
            self.state_0, self.state_1 = self.state_1, self.state_0

        # Check goals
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

    def get_normalized_observations(self):
        """
        Get ball and paddle positions in normalized arena coordinates.
        This is the main benefit of the articulated approach!
        """
        joint_q = self.state_0.joint_q.numpy()

        # Paddle joints are simple 1-DOF prismatic
        left_q_start = self.model.joint_q_start.numpy()[self.left_paddle_joint]
        right_q_start = self.model.joint_q_start.numpy()[self.right_paddle_joint]

        obs = {
            'left_paddle_y': joint_q[left_q_start],
            'right_paddle_y': joint_q[right_q_start],
            'balls': []
        }

        for i in range(self.num_balls):
            joint_idx = self.ball_joints[i]
            q_start = self.model.joint_q_start.numpy()[joint_idx]
            obs['balls'].append({
                'x': joint_q[q_start],
                'y': joint_q[q_start + 1],
            })

        return obs

    def print_performance_stats(self):
        """Print performance statistics."""
        if len(self.step_times) < 10:
            return

        times = np.array(self.step_times[10:])  # Skip warmup
        print(f"\nArticulated Pong Performance:")
        print(f"  Mean step time: {np.mean(times):.3f} ms")
        print(f"  Std step time:  {np.std(times):.3f} ms")
        print(f"  Min step time:  {np.min(times):.3f} ms")
        print(f"  Max step time:  {np.max(times):.3f} ms")
        print(f"  Steps/second:   {1000 / np.mean(times):.1f}")


def main():
    import argparse
    import ctypes
    import newton.examples

    base_parser = newton.examples.create_parser()
    parser = argparse.ArgumentParser(
        parents=[base_parser],
        description="Multi-ball Pong using Newton Physics (Articulated Version)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--num-balls", type=int, default=3, help="Number of balls")
    parser.add_argument("--ball-speed", type=float, default=8.0, help="Initial ball speed")
    parser.add_argument("--paddle-speed", type=float, default=10.0, help="Paddle movement speed")

    viewer, args = newton.examples.init(parser)

    game = PongGameArticulated(
        viewer=viewer,
        num_balls=args.num_balls,
        ball_speed=args.ball_speed,
        paddle_speed=args.paddle_speed,
    )

    try:
        frame_count = 0
        headless = hasattr(args, 'headless') and args.headless
        num_frames = getattr(args, 'num_frames', 0)

        if headless and num_frames > 0:
            # Benchmark mode - run fixed number of frames
            for _ in range(num_frames):
                game.step()
                game.render()
                frame_count += 1
        else:
            # Interactive mode
            while viewer.is_running():
                game.step()
                game.render()
                frame_count += 1

                # Print observations periodically to show normalized coords work
                if frame_count % 300 == 0:
                    obs = game.get_normalized_observations()
                    print(f"\nNormalized observations at frame {frame_count}:")
                    print(f"  Left paddle Y: {obs['left_paddle_y']:.2f}")
                    print(f"  Right paddle Y: {obs['right_paddle_y']:.2f}")
                    for i, ball in enumerate(obs['balls']):
                        print(f"  Ball {i}: ({ball['x']:.2f}, {ball['y']:.2f})")

    except (ctypes.ArgumentError, Exception) as e:
        if "NoneType" in str(e):
            pass
        else:
            raise

    game.print_performance_stats()
    print(f"\nFinal Score: Left {game.score_left} - Right {game.score_right}")


if __name__ == "__main__":
    main()
