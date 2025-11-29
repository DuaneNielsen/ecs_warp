"""
Bouncing Balls - Component Definitions

Application-specific components for the bouncing balls simulation.
"""

from ecs.core import ComponentType

# =============================================================================
# Ball Components
# =============================================================================

POSITION_X = ComponentType("position_x", float, 0.0)
POSITION_Y = ComponentType("position_y", float, 0.0)
VELOCITY_X = ComponentType("velocity_x", float, 0.0)
VELOCITY_Y = ComponentType("velocity_y", float, 0.0)
RADIUS = ComponentType("radius", float, 5.0)

# =============================================================================
# Wall Components
# =============================================================================

LOCAL_OFFSET_X = ComponentType("local_offset_x", float, 0.0)
LOCAL_OFFSET_Y = ComponentType("local_offset_y", float, 0.0)
EXTENT_W = ComponentType("extent_w", float, 1.0)
EXTENT_H = ComponentType("extent_h", float, 1.0)

# =============================================================================
# Shared Components (used by multiple archetypes)
# =============================================================================

WORLD_ID = ComponentType("world_id", int, 0)
COLOR_R = ComponentType("color_r", float, 1.0)
COLOR_G = ComponentType("color_g", float, 1.0)
COLOR_B = ComponentType("color_b", float, 1.0)
ASSET_ID = ComponentType("asset_id", int, 0)
INSTANCE_ID = ComponentType("instance_id", int, -1)

# =============================================================================
# World-Level Components (per-world, not per-entity)
# =============================================================================

WORLD_HALF_W = ComponentType("world_half_w", float, 100.0)
WORLD_HALF_H = ComponentType("world_half_h", float, 100.0)
WORLD_ANGLE = ComponentType("world_angle", float, 0.0)
WORLD_ROT_SPEED = ComponentType("world_rot_speed", float, 0.5)
WORLD_COS = ComponentType("world_cos", float, 1.0)
WORLD_SIN = ComponentType("world_sin", float, 0.0)
