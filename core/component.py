"""
Component Types for SoA ECS

Components are pure data stored as flat GPU arrays (Structure of Arrays).
ComponentType provides metadata for array creation and initialization.

Usage:
    # Define component types
    POSITION_X = ComponentType("position_x", float, 0.0)
    VELOCITY_X = ComponentType("velocity_x", float, 0.0)
    WORLD_ID = ComponentType("world_id", int, 0)

    # Create arrays directly
    pos_x = POSITION_X.create_array(1000)
    vel_x = VELOCITY_X.create_array(1000)
"""

from dataclasses import dataclass
from typing import Any
import numpy as np
import warp as wp


@dataclass(frozen=True)
class ComponentType:
    """
    Metadata for a component stored as a GPU array.

    Immutable so it can be used as a dictionary key.

    Attributes:
        name: Component name (used as array key)
        dtype: Warp dtype (float, int, wp.vec3, etc.)
        default: Default value for initialization
    """
    name: str
    dtype: Any
    default: Any = 0.0

    def create_array(self, size: int, device: str = "cuda") -> wp.array:
        """Create a GPU array initialized with default values."""
        np_dtype = self._numpy_dtype()
        np_array = np.full(size, self.default, dtype=np_dtype)
        return wp.array(np_array, dtype=self.dtype, device=device)

    def create_zeros(self, size: int, device: str = "cuda") -> wp.array:
        """Create a zero-initialized GPU array."""
        return wp.zeros(size, dtype=self.dtype, device=device)

    def _numpy_dtype(self) -> np.dtype:
        """Map warp dtype to numpy dtype for initialization."""
        dtype_map = {
            float: np.float32,
            int: np.int32,
            wp.float32: np.float32,
            wp.int32: np.int32,
            wp.vec2: np.float32,
            wp.vec3: np.float32,
            wp.vec4: np.float32,
        }
        return dtype_map.get(self.dtype, np.float32)
