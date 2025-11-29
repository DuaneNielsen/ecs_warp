"""
Component definitions for the ECS system.

Components are data containers stored as GPU arrays (SoA layout).
Each component type defines its dtype and can be attached to entities.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Type, Optional
import numpy as np
import warp as wp


@dataclass
class ComponentType:
    """Base class for component type definitions."""
    name: str
    dtype: Any
    default: Any = 0.0

    def create_array(self, size: int, device: str = "cuda") -> wp.array:
        """Create a GPU array for this component."""
        np_array = np.full(size, self.default, dtype=self._numpy_dtype())
        return wp.array(np_array, dtype=self.dtype, device=device)

    def _numpy_dtype(self):
        """Map warp dtype to numpy dtype."""
        if self.dtype == float:
            return np.float32
        elif self.dtype == int:
            return np.int32
        elif self.dtype == wp.vec3:
            return np.float32
        elif self.dtype == wp.transform:
            return np.float32
        return np.float32


# =============================================================================
# Entity Components (per-entity data)
# =============================================================================

# Spatial components
POSITION_X = ComponentType("position_x", float, 0.0)
POSITION_Y = ComponentType("position_y", float, 0.0)
VELOCITY_X = ComponentType("velocity_x", float, 0.0)
VELOCITY_Y = ComponentType("velocity_y", float, 0.0)

# Physics components
RADIUS = ComponentType("radius", float, 5.0)
WORLD_ID = ComponentType("world_id", int, 0)

# Wall-specific components
LOCAL_OFFSET_X = ComponentType("local_offset_x", float, 0.0)
LOCAL_OFFSET_Y = ComponentType("local_offset_y", float, 0.0)
EXTENT_W = ComponentType("extent_w", float, 1.0)
EXTENT_H = ComponentType("extent_h", float, 1.0)

# Rendering components
COLOR_R = ComponentType("color_r", float, 1.0)
COLOR_G = ComponentType("color_g", float, 1.0)
COLOR_B = ComponentType("color_b", float, 1.0)
INSTANCE_ID = ComponentType("instance_id", int, -1)


# =============================================================================
# World Components (per-world data, not per-entity)
# =============================================================================

WORLD_HALF_W = ComponentType("world_half_w", float, 100.0)
WORLD_HALF_H = ComponentType("world_half_h", float, 100.0)
WORLD_ANGLE = ComponentType("world_angle", float, 0.0)
WORLD_ROT_SPEED = ComponentType("world_rot_speed", float, 0.5)
WORLD_COS = ComponentType("world_cos", float, 1.0)
WORLD_SIN = ComponentType("world_sin", float, 0.0)


# =============================================================================
# Component Storage
# =============================================================================

class ComponentStorage:
    """
    Stores component data for a set of entities.
    Uses Structure of Arrays (SoA) layout for GPU efficiency.
    """

    def __init__(self, capacity: int, device: str = "cuda"):
        self.capacity = capacity
        self.device = device
        self.count = 0
        self._arrays: Dict[str, wp.array] = {}
        self._component_types: Dict[str, ComponentType] = {}

    def add_component(self, component_type: ComponentType) -> None:
        """Register a component type and allocate storage."""
        if component_type.name in self._arrays:
            return
        self._component_types[component_type.name] = component_type
        self._arrays[component_type.name] = component_type.create_array(
            self.capacity, self.device
        )

    def get(self, name: str) -> wp.array:
        """Get the GPU array for a component."""
        return self._arrays[name]

    def has(self, name: str) -> bool:
        """Check if a component exists."""
        return name in self._arrays

    def set_data(self, name: str, data: np.ndarray) -> None:
        """Set component data from numpy array."""
        if name not in self._arrays:
            raise KeyError(f"Component '{name}' not registered")
        self._arrays[name] = wp.array(data, dtype=self._component_types[name].dtype, device=self.device)
        self.count = max(self.count, len(data))

    def component_names(self) -> list:
        """Get list of registered component names."""
        return list(self._arrays.keys())


class WorldComponentStorage:
    """
    Stores per-world component data (not per-entity).
    Each world has the same components but potentially different values.
    """

    def __init__(self, num_worlds: int, device: str = "cuda"):
        self.num_worlds = num_worlds
        self.device = device
        self._arrays: Dict[str, wp.array] = {}
        self._component_types: Dict[str, ComponentType] = {}

    def add_component(self, component_type: ComponentType) -> None:
        """Register a world-level component."""
        if component_type.name in self._arrays:
            return
        self._component_types[component_type.name] = component_type
        self._arrays[component_type.name] = component_type.create_array(
            self.num_worlds, self.device
        )

    def get(self, name: str) -> wp.array:
        """Get the GPU array for a world component."""
        return self._arrays[name]

    def set_data(self, name: str, data: np.ndarray) -> None:
        """Set world component data from numpy array."""
        if name not in self._arrays:
            raise KeyError(f"World component '{name}' not registered")
        self._arrays[name] = wp.array(data, dtype=self._component_types[name].dtype, device=self.device)
