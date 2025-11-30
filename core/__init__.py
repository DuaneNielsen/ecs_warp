"""
ECS Core Framework

Generic, reusable components for building GPU-accelerated ECS simulations.
This module contains NO application-specific code.

Usage:
    from core import ComponentType, Archetype, System, World, AssetLibrary
    from core import Environment, ObservationSpec, Observation

Key Patterns:
    - World.step(dt): Execute one physics frame
    - World.reset(world_mask): Reset entities with per-world mask support
    - ArchetypeStorage.register_reset(): Register GPU reset kernels
    - World.add_visual_hook(): Register visual update callbacks
    - Environment.reset() -> Observation: RL reset with zero-copy DLPack export
    - Environment.step(actions) -> (Observation, reward, done): RL step
"""

from .component import ComponentType, ComponentStorage
from .archetype import Archetype, ArchetypeStorage, ArchetypeRegistry
from .system import System, SystemGroup
from .world import World, VisualUpdateHook
from .asset import (
    AssetType,
    Asset,
    SphereAsset,
    BoxAsset,
    PlaneAsset,
    SpriteAsset,
    MeshAsset,
    AssetLibrary,
)
from .environment import Environment, ObservationSpec, Observation

__all__ = [
    # Components
    "ComponentType",
    "ComponentStorage",
    # Archetypes
    "Archetype",
    "ArchetypeStorage",
    "ArchetypeRegistry",
    # Systems
    "System",
    "SystemGroup",
    # World
    "World",
    "VisualUpdateHook",
    # Environment (RL interface)
    "Environment",
    "ObservationSpec",
    "Observation",
    # Assets
    "AssetType",
    "Asset",
    "SphereAsset",
    "BoxAsset",
    "PlaneAsset",
    "SpriteAsset",
    "MeshAsset",
    "AssetLibrary",
]
