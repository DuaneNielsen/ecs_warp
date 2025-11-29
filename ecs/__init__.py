"""
Archetype-based ECS system for GPU physics simulation with Warp.

Architecture:
- Components: Data containers (GPU arrays)
- Archetypes: Unique combinations of component types
- Entities: Indices into archetype storage (balls, walls)
- Systems: Warp kernels that process entities with specific components
- Worlds: Logical groupings processed simultaneously by systems
"""

from .components import *
from .archetype import Archetype, ArchetypeStorage
from .systems import System, SystemScheduler
from .world import WorldManager
from .renderer import TiledRenderer
