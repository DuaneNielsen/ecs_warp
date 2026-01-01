"""
Generic Renderer

Asset-based rendering system. Draws asset instances at transforms.
No application-specific knowledge.
"""

from .continuous import OpenGLRenderer, TileConfig

__all__ = ["OpenGLRenderer", "TileConfig"]
