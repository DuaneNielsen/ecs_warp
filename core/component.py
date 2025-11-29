"""
Generic Component System

Components are pure data containers. This module provides the types
and storage mechanisms - no application-specific components are defined here.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np
import warp as wp


@dataclass(frozen=True)
class ComponentType:
    """
    Defines a component type with a name, dtype, and default value.

    Immutable so it can be used as a dictionary key.

    Example:
        HEALTH = ComponentType("health", float, 100.0)
        POSITION_X = ComponentType("position_x", float, 0.0)
    """
    name: str
    dtype: Any
    default: Any = 0.0

    def create_array(self, size: int, device: str = "cuda") -> wp.array:
        """Create a GPU array for this component."""
        np_dtype = self._numpy_dtype()
        np_array = np.full(size, self.default, dtype=np_dtype)
        return wp.array(np_array, dtype=self.dtype, device=device)

    def _numpy_dtype(self) -> np.dtype:
        """Map warp dtype to numpy dtype."""
        dtype_map = {
            float: np.float32,
            int: np.int32,
            wp.float32: np.float32,
            wp.int32: np.int32,
        }
        return dtype_map.get(self.dtype, np.float32)


class ComponentStorage:
    """
    Stores component data using Structure of Arrays (SoA) layout.

    This is the core data container for entities. Each component
    is stored as a separate GPU array for efficient parallel access.

    Example:
        storage = ComponentStorage(capacity=1000, device="cuda")
        storage.add(POSITION_X)
        storage.add(VELOCITY_X)
        storage.set_data("position_x", positions_array)
    """

    def __init__(self, capacity: int = 0, device: str = "cuda"):
        self.capacity = capacity
        self.device = device
        self.count = 0
        self._arrays: Dict[str, wp.array] = {}
        self._types: Dict[str, ComponentType] = {}

    def add(self, component_type: ComponentType) -> "ComponentStorage":
        """
        Register a component type and allocate storage.
        Returns self for chaining.
        """
        if component_type.name in self._arrays:
            return self

        self._types[component_type.name] = component_type
        if self.capacity > 0:
            self._arrays[component_type.name] = component_type.create_array(
                self.capacity, self.device
            )
        return self

    def get(self, name: str) -> wp.array:
        """Get the GPU array for a component."""
        if name not in self._arrays:
            raise KeyError(f"Component '{name}' not found. Available: {list(self._arrays.keys())}")
        return self._arrays[name]

    def has(self, name: str) -> bool:
        """Check if a component exists."""
        return name in self._arrays

    def set_data(self, name: str, data: np.ndarray) -> None:
        """Set component data from numpy array."""
        if name not in self._types:
            raise KeyError(f"Component '{name}' not registered")

        self._arrays[name] = wp.array(
            data,
            dtype=self._types[name].dtype,
            device=self.device
        )
        self.count = max(self.count, len(data))

    def set_count(self, count: int) -> None:
        """Explicitly set entity count."""
        self.count = count

    @property
    def component_names(self) -> List[str]:
        """List of registered component names."""
        return list(self._arrays.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._arrays

    def __getitem__(self, name: str) -> wp.array:
        return self.get(name)
