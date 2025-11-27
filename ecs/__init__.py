"""
ECS (Entity Component System) package.

Provides archetype-based entity management with excellent cache locality.
"""

from .entity import Entity
from .archetype import Archetype
from .world import World
from .system import System

__all__ = ['Entity', 'Archetype', 'World', 'System']
