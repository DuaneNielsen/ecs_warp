"""
Bouncing Balls - Component Definitions

Application-specific components for the bouncing balls simulation.

Note: Entity positions are stored in the shared transforms array (indexed by instance_id).
Physics kernels read/write transforms directly - no separate position components needed.
"""

from core import ComponentType

# =============================================================================
# Ball Components (physics data, position lives in transforms)
# =============================================================================

VELOCITY_X = ComponentType("velocity_x", float, 0.0)
VELOCITY_Y = ComponentType("velocity_y", float, 0.0)
RADIUS = ComponentType("radius", float, 5.0)

# =============================================================================
# Wall Components (local offsets for computing world position)
# =============================================================================

LOCAL_OFFSET_X = ComponentType("local_offset_x", float, 0.0)
LOCAL_OFFSET_Y = ComponentType("local_offset_y", float, 0.0)
EXTENT_W = ComponentType("extent_w", float, 1.0)
EXTENT_H = ComponentType("extent_h", float, 1.0)

# =============================================================================
# Shared Components (used by multiple archetypes)
# =============================================================================

WORLD_ID = ComponentType("world_id", int, 0)
INSTANCE_ID = ComponentType("instance_id", int, -1)  # Index into transforms array
COLOR_R = ComponentType("color_r", float, 1.0)
COLOR_G = ComponentType("color_g", float, 1.0)
COLOR_B = ComponentType("color_b", float, 1.0)

# =============================================================================
# World-Level Components (per-world, not per-entity)
# =============================================================================

WORLD_HALF_W = ComponentType("world_half_w", float, 100.0)
WORLD_HALF_H = ComponentType("world_half_h", float, 100.0)
WORLD_ANGLE = ComponentType("world_angle", float, 0.0)
WORLD_ROT_SPEED = ComponentType("world_rot_speed", float, 0.5)
WORLD_COS = ComponentType("world_cos", float, 1.0)
WORLD_SIN = ComponentType("world_sin", float, 0.0)
