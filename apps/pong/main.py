#!/usr/bin/env python3
"""
Pong - Multi-ball Pong Game

A GPU-accelerated Pong game with parallel worlds.
Balls disappear when they exit past paddles.
Game resets when all balls are gone.

Usage:
    python -m apps.pong.main [options]

    # Or directly:
    python apps/pong/main.py [options]

By default, runs in human play mode (single world with keyboard controls).
Use --demo for multi-world AI demonstration mode.
"""

import argparse
import time

import numpy as np
import warp as wp
from pyglet.window import key

from .environment import PongEnvironment
from .simulation import PongConfig
from core.human_player import HumanPlayer, KeyBinding


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-ball Pong Game")

    # World settings
    parser.add_argument("--num-worlds", type=int, default=16,
                        help="Number of parallel game worlds (default: 16)")
    parser.add_argument("--balls", type=int, default=4,
                        help="Balls per world (default: 4)")

    # Display settings
    parser.add_argument("--width", type=int, default=1200,
                        help="Window width (default: 1200)")
    parser.add_argument("--height", type=int, default=900,
                        help="Window height (default: 900)")
    parser.add_argument("--cols", type=int, default=4,
                        help="Grid columns (default: 4)")
    parser.add_argument("--rows", type=int, default=4,
                        help="Grid rows (default: 4)")

    # Game settings (normalized coordinates: arena is [-1,1] x [-0.75,0.75])
    parser.add_argument("--ball-speed-min", type=float, default=0.4,
                        help="Minimum ball speed in normalized units (default: 0.4)")
    parser.add_argument("--ball-speed-max", type=float, default=0.7,
                        help="Maximum ball speed in normalized units (default: 0.7)")
    parser.add_argument("--paddle-speed", type=float, default=2.0,
                        help="Paddle speed in normalized units (default: 2.0)")

    # Control mode
    parser.add_argument("--no-ai", action="store_true",
                        help="Disable AI paddle movement (paddles stay still)")
    parser.add_argument("--human", action="store_true", default=True,
                        help="Human play mode - single world with keyboard controls (default)")
    parser.add_argument("--demo", action="store_true",
                        help="Demo mode - multiple AI-controlled worlds")

    return parser.parse_args()


def run_human(args):
    """Run in human play mode with keyboard controls."""
    # Force single world for human play
    config = PongConfig(
        num_worlds=1,
        balls_per_world=args.balls,
        screen_width=args.width,
        screen_height=args.height,
        grid_cols=1,
        grid_rows=1,
        ball_speed_min=args.ball_speed_min,
        ball_speed_max=args.ball_speed_max,
        paddle_speed=args.paddle_speed,
    )

    env = PongEnvironment(config, render=True)

    # Key bindings for paddle control (W/S and arrows)
    bindings = [
        KeyBinding(key.W, "W", action_index=0, value=config.paddle_speed),
        KeyBinding(key.S, "S", action_index=0, value=-config.paddle_speed),
        KeyBinding(key.UP, "^", action_index=0, value=config.paddle_speed),
        KeyBinding(key.DOWN, "v", action_index=0, value=-config.paddle_speed),
    ]

    # HumanPlayer handles window resizing and keyboard overlay
    player = HumanPlayer(env, bindings, action_size=1)

    print("=" * 50)
    print("Pong - Human Play Mode")
    print("=" * 50)
    print(f"Balls: {config.balls_per_world}")
    print()
    print("Controls:")
    print("  W / UP    - Move paddle up")
    print("  S / DOWN  - Move paddle down")
    print()
    print("You control the RED paddle on the left.")
    print("AI controls the GREEN paddle on the right.")
    print()
    print("Close window to exit.")
    print("=" * 50)

    player.run()
    env.close()


def main():
    args = parse_args()

    wp.init()

    # Demo mode (multi-world AI) or human play mode (default)
    if args.demo:
        pass  # Continue to demo mode below
    else:
        run_human(args)
        return

    config = PongConfig(
        num_worlds=args.num_worlds,
        balls_per_world=args.balls,
        screen_width=args.width,
        screen_height=args.height,
        grid_cols=args.cols,
        grid_rows=args.rows,
        ball_speed_min=args.ball_speed_min,
        ball_speed_max=args.ball_speed_max,
        paddle_speed=args.paddle_speed,
    )

    env = PongEnvironment(config, render=True)
    obs = env.reset()

    num_worlds = config.num_worlds

    print("=" * 50)
    print("Pong - 1 Player vs AI")
    print("=" * 50)
    print(f"Worlds: {config.num_worlds}")
    print(f"Balls per world: {config.balls_per_world}")
    print(f"Grid: {config.grid_cols}x{config.grid_rows}")
    print()
    print("Player 1 (RED/left paddle) vs AI (GREEN/right paddle)")
    print("Balls disappear when they exit past paddles.")
    print("Game resets when all balls are gone.")
    print()
    print("Close window to exit.")
    print("=" * 50)

    frame = 0
    start_time = time.perf_counter()

    while env.is_running():
        if args.no_ai:
            # No player 1 paddle movement
            actions = np.zeros(num_worlds, dtype=np.float32)
        else:
            # Simple AI for player 1: oscillating paddle movement
            actions = np.sin(frame * 0.03 + np.arange(num_worlds) * 0.5) * config.paddle_speed * 0.8
            actions = actions.astype(np.float32)

        actions_gpu = wp.array(actions, device="cuda")

        result = env.step(actions_gpu)
        env.render()

        # Auto-reset is handled internally by _auto_reset_step()
        # No need to manually call env.reset(done) anymore

        frame += 1
        time.sleep(1/60)  # Cap at 60 FPS

    elapsed = time.perf_counter() - start_time
    print(f"\nRan {frame} frames in {elapsed:.1f}s ({frame/elapsed:.1f} FPS)")

    env.close()


if __name__ == "__main__":
    main()
