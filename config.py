"""
Global configuration constants for the ECS Warp engine.
"""

# Window dimensions
WIDTH = 800
HEIGHT = 600

# Rendering constants
INSTANCE_SIZE = 32  # bytes per instance: vec2 pos (8) + vec2 scale (8) + vec4 color (16)
MAX_INSTANCES = 10000  # Maximum entities that can be rendered
FRAMES_IN_FLIGHT = 2  # Double buffering for CPU-GPU synchronization
