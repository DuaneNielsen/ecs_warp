"""
Bouncing Balls - Archetype Definitions

Application-specific entity archetypes.
"""

from ecs.core import Archetype

from .components import (
    POSITION_X, POSITION_Y, VELOCITY_X, VELOCITY_Y, RADIUS,
    LOCAL_OFFSET_X, LOCAL_OFFSET_Y, EXTENT_W, EXTENT_H,
    WORLD_ID, COLOR_R, COLOR_G, COLOR_B, ASSET_ID, INSTANCE_ID,
)

# Ball: dynamic entity with position, velocity, and radius
BALL_ARCHETYPE = Archetype("ball", [
    POSITION_X, POSITION_Y,
    VELOCITY_X, VELOCITY_Y,
    RADIUS,
    WORLD_ID,
    ASSET_ID,
    INSTANCE_ID,
    COLOR_R, COLOR_G, COLOR_B,
])

# Wall: static entity with local offset and extents
WALL_ARCHETYPE = Archetype("wall", [
    LOCAL_OFFSET_X, LOCAL_OFFSET_Y,
    EXTENT_W, EXTENT_H,
    WORLD_ID,
    ASSET_ID,
    INSTANCE_ID,
    COLOR_R, COLOR_G, COLOR_B,
])
