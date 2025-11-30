"""
Pong - Multi-ball Pong Game

A GPU-accelerated Pong game with parallel worlds for RL training.

Usage:
    from apps.pong import PongEnvironment, PongConfig

    env = PongEnvironment(PongConfig(num_worlds=64))
    obs = env.reset()

    while True:
        actions = policy(obs)  # Your RL policy
        obs, reward, done = env.step(actions)

        # Auto-reset done environments
        if done.numpy().any():
            env.reset(done)
"""

from .components import (
    BALL_VEL_X,
    BALL_VEL_Y,
    BALL_RADIUS,
    BALL_ACTIVE,
    PADDLE_Y,
    PADDLE_VEL,
    PADDLE_HALF_HEIGHT,
    PADDLE_SIDE,
    WORLD_ID,
    INSTANCE_ID,
    ARENA_HALF_W,
    ARENA_HALF_H,
    PADDLE_X,
    PADDLE_WIDTH,
    SCORE_LEFT,
    SCORE_RIGHT,
    ACTIVE_BALLS,
)
from .archetypes import BALL_ARCHETYPE, PADDLE_ARCHETYPE
from .environment import PongEnvironment, PongConfig

__all__ = [
    # Environment
    "PongEnvironment",
    "PongConfig",
    # Archetypes
    "BALL_ARCHETYPE",
    "PADDLE_ARCHETYPE",
    # Components
    "BALL_VEL_X",
    "BALL_VEL_Y",
    "BALL_RADIUS",
    "BALL_ACTIVE",
    "PADDLE_Y",
    "PADDLE_VEL",
    "PADDLE_HALF_HEIGHT",
    "PADDLE_SIDE",
    "WORLD_ID",
    "INSTANCE_ID",
    "ARENA_HALF_W",
    "ARENA_HALF_H",
    "PADDLE_X",
    "PADDLE_WIDTH",
    "SCORE_LEFT",
    "SCORE_RIGHT",
    "ACTIVE_BALLS",
]
