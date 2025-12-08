"""
Pong - Multi-ball Pong Game

A GPU-accelerated Pong game with parallel worlds for RL training.

Usage:
    from apps.pong import PongEnvironment, PongConfig, PongWorld

    # RL training loop
    env = PongEnvironment(PongConfig(num_worlds=64))
    obs = env.reset()

    while True:
        actions = policy(obs)  # Your RL policy
        result = env.step(actions)

        # Auto-reset handles done worlds internally
        obs = result.observation
        reward = result.reward
        done = result.done

        # For done worlds, get terminal observation (S' before reset)
        if result.has_terminal:
            terminal_obs = result.terminal_observation
"""

from .simulation import (
    PongWorld,
    PongConfig,
    BALL_ARCHETYPE,
    PADDLE_ARCHETYPE,
    ARENA_ARCHETYPE,
)
from .environment import PongEnvironment

__all__ = [
    # World
    "PongWorld",
    # Environment
    "PongEnvironment",
    "PongConfig",
    # Archetypes
    "BALL_ARCHETYPE",
    "PADDLE_ARCHETYPE",
    "ARENA_ARCHETYPE",
]
