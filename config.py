"""
Global configuration constants for the ECS Warp engine.
"""

# Window dimensions
WIDTH = 800
HEIGHT = 600

# Rendering constants
INSTANCE_SIZE = 48  # bytes per instance: vec2 pos (8) + vec2 scale (8) + vec4 color (16) + float world_id (4) + padding (12) - std430 alignment
MAX_INSTANCES = 10000  # Maximum entities that can be rendered
FRAMES_IN_FLIGHT = 2  # Double buffering for CPU-GPU synchronization
NUM_WORLDS = 4  # Number of worlds to render in 2x2 grid
