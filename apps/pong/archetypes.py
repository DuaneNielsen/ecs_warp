"""
Pong - Archetype Definitions

Entity types for the Pong game.
"""

from core import Archetype

from .components import (
    # Ball
    BALL_X,
    BALL_Y,
    BALL_VEL_X,
    BALL_VEL_Y,
    BALL_RADIUS,
    BALL_ACTIVE,
    # Paddle
    PADDLE_Y,
    PADDLE_VEL,
    PADDLE_HALF_HEIGHT,
    PADDLE_SIDE,
    # Shared
    WORLD_ID,
    INSTANCE_ID,
)

# Ball entity - bounces around, scores when passing paddles
BALL_ARCHETYPE = Archetype(
    "ball",
    [
        BALL_X,
        BALL_Y,
        BALL_VEL_X,
        BALL_VEL_Y,
        BALL_RADIUS,
        BALL_ACTIVE,
        WORLD_ID,
        INSTANCE_ID,
    ],
)

# Paddle entity - controlled by player/agent, blocks balls
PADDLE_ARCHETYPE = Archetype(
    "paddle",
    [
        PADDLE_Y,
        PADDLE_VEL,
        PADDLE_HALF_HEIGHT,
        PADDLE_SIDE,
        WORLD_ID,
        INSTANCE_ID,
    ],
)
