"""
Asset System

Assets are reusable visual resources (primitives, meshes, sprites).
Entities reference assets by ID and provide instance-specific data (transform, color).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Tuple, Optional, Any
import numpy as np


class AssetType(Enum):
    """Types of renderable assets."""
    SPHERE = auto()
    BOX = auto()
    PLANE = auto()
    MESH = auto()
    SPRITE = auto()


@dataclass
class Asset(ABC):
    """Base class for all assets."""
    id: int
    name: str
    asset_type: AssetType


@dataclass
class SphereAsset(Asset):
    """Sphere primitive asset."""
    radius: float = 1.0
    asset_type: AssetType = field(default=AssetType.SPHERE, init=False)


@dataclass
class BoxAsset(Asset):
    """Box primitive asset."""
    extents: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # half-extents (x, y, z)
    asset_type: AssetType = field(default=AssetType.BOX, init=False)


@dataclass
class PlaneAsset(Asset):
    """Plane/quad primitive asset."""
    width: float = 1.0
    height: float = 1.0
    asset_type: AssetType = field(default=AssetType.PLANE, init=False)


@dataclass
class SpriteAsset(Asset):
    """2D sprite asset (textured quad with UV coordinates)."""
    texture_path: str = ""
    uv_min: Tuple[float, float] = (0.0, 0.0)  # Bottom-left UV
    uv_max: Tuple[float, float] = (1.0, 1.0)  # Top-right UV
    width: float = 1.0
    height: float = 1.0
    asset_type: AssetType = field(default=AssetType.SPRITE, init=False)


@dataclass
class MeshAsset(Asset):
    """3D mesh asset."""
    vertices: Optional[np.ndarray] = None
    indices: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    uvs: Optional[np.ndarray] = None
    texture_path: Optional[str] = None
    asset_type: AssetType = field(default=AssetType.MESH, init=False)


class AssetLibrary:
    """
    Manages asset creation and lookup.

    Assets are created once and referenced by ID from entities.

    Example:
        library = AssetLibrary()

        # Create assets
        ball_asset = library.create_sphere("ball_small", radius=0.05)
        wall_asset = library.create_box("wall", extents=(1.0, 0.1, 0.1))
        hero_sprite = library.create_sprite("hero", "hero.png", uv_min=(0,0), uv_max=(32,32))

        # Entities reference assets by ID
        ball_entity.asset_id = ball_asset.id
    """

    def __init__(self):
        self._assets: Dict[int, Asset] = {}
        self._by_name: Dict[str, Asset] = {}
        self._next_id: int = 0

    def _register(self, asset: Asset) -> Asset:
        """Register an asset and return it."""
        self._assets[asset.id] = asset
        self._by_name[asset.name] = asset
        return asset

    def _allocate_id(self) -> int:
        """Allocate a new asset ID."""
        id = self._next_id
        self._next_id += 1
        return id

    def create_sphere(self, name: str, radius: float = 1.0) -> SphereAsset:
        """Create a sphere primitive asset."""
        asset = SphereAsset(id=self._allocate_id(), name=name, radius=radius)
        return self._register(asset)

    def create_box(self, name: str, extents: Tuple[float, float, float] = (1.0, 1.0, 1.0)) -> BoxAsset:
        """Create a box primitive asset."""
        asset = BoxAsset(id=self._allocate_id(), name=name, extents=extents)
        return self._register(asset)

    def create_plane(self, name: str, width: float = 1.0, height: float = 1.0) -> PlaneAsset:
        """Create a plane/quad primitive asset."""
        asset = PlaneAsset(id=self._allocate_id(), name=name, width=width, height=height)
        return self._register(asset)

    def create_sprite(
        self,
        name: str,
        texture_path: str,
        uv_min: Tuple[float, float] = (0.0, 0.0),
        uv_max: Tuple[float, float] = (1.0, 1.0),
        width: float = 1.0,
        height: float = 1.0,
    ) -> SpriteAsset:
        """Create a sprite asset (textured quad)."""
        asset = SpriteAsset(
            id=self._allocate_id(),
            name=name,
            texture_path=texture_path,
            uv_min=uv_min,
            uv_max=uv_max,
            width=width,
            height=height,
        )
        return self._register(asset)

    def create_mesh(
        self,
        name: str,
        vertices: np.ndarray,
        indices: np.ndarray,
        normals: Optional[np.ndarray] = None,
        uvs: Optional[np.ndarray] = None,
        texture_path: Optional[str] = None,
    ) -> MeshAsset:
        """Create a mesh asset from vertex data."""
        asset = MeshAsset(
            id=self._allocate_id(),
            name=name,
            vertices=vertices,
            indices=indices,
            normals=normals,
            uvs=uvs,
            texture_path=texture_path,
        )
        return self._register(asset)

    def get(self, id: int) -> Asset:
        """Get asset by ID."""
        if id not in self._assets:
            raise KeyError(f"Asset with ID {id} not found")
        return self._assets[id]

    def get_by_name(self, name: str) -> Asset:
        """Get asset by name."""
        if name not in self._by_name:
            raise KeyError(f"Asset '{name}' not found")
        return self._by_name[name]

    def all(self) -> List[Asset]:
        """Get all registered assets."""
        return list(self._assets.values())

    def __contains__(self, name_or_id) -> bool:
        if isinstance(name_or_id, int):
            return name_or_id in self._assets
        return name_or_id in self._by_name

    def __getitem__(self, name_or_id) -> Asset:
        if isinstance(name_or_id, int):
            return self.get(name_or_id)
        return self.get_by_name(name_or_id)

    def __len__(self) -> int:
        return len(self._assets)
