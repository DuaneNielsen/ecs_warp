"""
ECS Core Framework

Generic, reusable components for building GPU-accelerated ECS simulations.
This module contains NO application-specific code.

Usage:
    from ecs.core import ComponentType, Archetype, System, World, AssetLibrary
"""

from .component import ComponentType, ComponentStorage
from .archetype import Archetype, ArchetypeStorage, ArchetypeRegistry
from .system import System, SystemGroup
from .world import World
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

__all__ = [
    "ComponentType",
    "ComponentStorage",
    "Archetype",
    "ArchetypeStorage",
    "ArchetypeRegistry",
    "System",
    "SystemGroup",
    "World",
    "AssetType",
    "Asset",
    "SphereAsset",
    "BoxAsset",
    "PlaneAsset",
    "SpriteAsset",
    "MeshAsset",
    "AssetLibrary",
]
