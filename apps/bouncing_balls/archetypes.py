"""
Bouncing Balls - Archetype Definitions

Application-specific entity archetypes.

Note: Entity positions live in the shared transforms array (indexed by instance_id).
No separate position components - physics reads/writes transforms directly.
"""

from core import Archetype

from .components import (
    VELOCITY_X, VELOCITY_Y, RADIUS,
    LOCAL_OFFSET_X, LOCAL_OFFSET_Y, EXTENT_W, EXTENT_H,
    WORLD_ID, COLOR_R, COLOR_G, COLOR_B, INSTANCE_ID,
)

# Ball: dynamic entity - position in transforms[instance_id]
BALL_ARCHETYPE = Archetype("ball", [
    INSTANCE_ID,  # Index into transforms array (position + rotation)
    VELOCITY_X, VELOCITY_Y,
    RADIUS,
    WORLD_ID,
    COLOR_R, COLOR_G, COLOR_B,
])

# Wall: static entity - local offsets rotated to transforms[instance_id]
WALL_ARCHETYPE = Archetype("wall", [
    INSTANCE_ID,  # Index into transforms array (position + rotation)
    LOCAL_OFFSET_X, LOCAL_OFFSET_Y,
    EXTENT_W, EXTENT_H,
    WORLD_ID,
    COLOR_R, COLOR_G, COLOR_B,
])
