"""
Pong - Component Definitions

Components for a multi-ball Pong game with parallel worlds.

Layout:
- Balls bounce off top/bottom walls and paddles
- Left/right edges are goals
- Two paddles per world (left and right)
- Multiple balls per world

Coordinate system:
- Origin at center of play area
- X: left (-) to right (+)
- Y: down (-) to up (+)
"""

from core import ComponentType

# =============================================================================
# Ball Components
# =============================================================================

BALL_X = ComponentType("ball_x", float, 0.0)  # Ball X position (for observations)
BALL_Y = ComponentType("ball_y", float, 0.0)  # Ball Y position (for observations)
BALL_VEL_X = ComponentType("ball_vel_x", float, 100.0)
BALL_VEL_Y = ComponentType("ball_vel_y", float, 0.0)
BALL_RADIUS = ComponentType("ball_radius", float, 5.0)
BALL_ACTIVE = ComponentType("ball_active", int, 1)  # 1 = active, 0 = inactive

# =============================================================================
# Paddle Components
# =============================================================================

PADDLE_Y = ComponentType("paddle_y", float, 0.0)
PADDLE_VEL = ComponentType("paddle_vel", float, 0.0)
PADDLE_HALF_HEIGHT = ComponentType("paddle_half_height", float, 30.0)
PADDLE_SIDE = ComponentType("paddle_side", int, 0)  # 0 = left, 1 = right

# =============================================================================
# Shared Components
# =============================================================================

WORLD_ID = ComponentType("world_id", int, 0)
INSTANCE_ID = ComponentType("instance_id", int, -1)

# =============================================================================
# World-Level Components (per-world resources)
# =============================================================================

# Play area bounds
ARENA_HALF_W = ComponentType("arena_half_w", float, 200.0)
ARENA_HALF_H = ComponentType("arena_half_h", float, 150.0)

# Paddle X positions (distance from center)
PADDLE_X = ComponentType("paddle_x", float, 180.0)
PADDLE_WIDTH = ComponentType("paddle_width", float, 10.0)

# Scoring
SCORE_LEFT = ComponentType("score_left", int, 0)
SCORE_RIGHT = ComponentType("score_right", int, 0)

# Goal flags (set when ball passes paddle, cleared on reset)
GOAL_SCORED_LEFT = ComponentType("goal_scored_left", int, 0)  # Right player scored
GOAL_SCORED_RIGHT = ComponentType("goal_scored_right", int, 0)  # Left player scored

# Active ball count per world (for done detection)
ACTIVE_BALLS = ComponentType("active_balls", int, 0)
