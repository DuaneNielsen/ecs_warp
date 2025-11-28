"""
Warp-based ECS with GPU-accelerated systems.

Uses Structure of Arrays (SoA) pattern with fixed-size Warp arrays.
Systems are Warp kernels that process all entities in parallel.
"""

from .world import WarpWorld
from .components import ComponentArrays
from .renderer import WarpRenderer

__all__ = ['WarpWorld', 'ComponentArrays', 'WarpRenderer']
