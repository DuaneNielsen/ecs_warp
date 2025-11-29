"""
ECS Framework for GPU-accelerated simulations.

Core framework:
    from ecs.core import World, System, Archetype, ComponentType

Example applications:
    from ecs.apps.bouncing_balls import BouncingBallsSimulation
"""

# Re-export core framework
from .core import (
    ComponentType,
    ComponentStorage,
    Archetype,
    ArchetypeStorage,
    ArchetypeRegistry,
    System,
    SystemGroup,
    World,
)

__all__ = [
    "ComponentType",
    "ComponentStorage",
    "Archetype",
    "ArchetypeStorage",
    "ArchetypeRegistry",
    "System",
    "SystemGroup",
    "World",
]
