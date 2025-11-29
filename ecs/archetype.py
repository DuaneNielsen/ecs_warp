"""
Archetype-based entity storage.

An archetype represents a unique combination of component types.
All entities with the same component signature are stored together
for efficient GPU processing.
"""

from typing import Dict, List, Set, Tuple, Optional, FrozenSet
from dataclasses import dataclass, field
import numpy as np
import warp as wp

from .components import ComponentType, ComponentStorage


@dataclass
class Archetype:
    """
    An archetype defines a unique set of components.
    Entities with the same archetype are stored contiguously.
    """
    name: str
    components: Tuple[ComponentType, ...]

    def __post_init__(self):
        self._component_set: FrozenSet[str] = frozenset(c.name for c in self.components)

    @property
    def signature(self) -> FrozenSet[str]:
        """Unique identifier for this archetype based on component names."""
        return self._component_set

    def has_component(self, name: str) -> bool:
        """Check if this archetype includes a component."""
        return name in self._component_set

    def has_all(self, *component_names: str) -> bool:
        """Check if archetype has all specified components."""
        return all(name in self._component_set for name in component_names)


class ArchetypeStorage:
    """
    Manages storage for a single archetype.
    Provides SoA (Structure of Arrays) storage for GPU efficiency.
    """

    def __init__(self, archetype: Archetype, capacity: int, device: str = "cuda"):
        self.archetype = archetype
        self.capacity = capacity
        self.device = device
        self.count = 0

        # Create storage for each component
        self._storage = ComponentStorage(capacity, device)
        for component in archetype.components:
            self._storage.add_component(component)

    def get(self, component_name: str) -> wp.array:
        """Get GPU array for a component."""
        return self._storage.get(component_name)

    def has(self, component_name: str) -> bool:
        """Check if component exists in this archetype."""
        return self._storage.has(component_name)

    def set_data(self, component_name: str, data: np.ndarray) -> None:
        """Set component data from numpy array."""
        self._storage.set_data(component_name, data)
        self.count = max(self.count, len(data))

    def set_count(self, count: int) -> None:
        """Set the entity count."""
        self.count = count


# =============================================================================
# Predefined Archetypes
# =============================================================================

from .components import (
    POSITION_X, POSITION_Y, VELOCITY_X, VELOCITY_Y,
    RADIUS, WORLD_ID,
    LOCAL_OFFSET_X, LOCAL_OFFSET_Y, EXTENT_W, EXTENT_H,
    COLOR_R, COLOR_G, COLOR_B, INSTANCE_ID
)

# Ball archetype: dynamic entities with position, velocity, radius
BALL_ARCHETYPE = Archetype(
    name="ball",
    components=(
        POSITION_X, POSITION_Y,
        VELOCITY_X, VELOCITY_Y,
        RADIUS,
        WORLD_ID,
        COLOR_R, COLOR_G, COLOR_B,
        INSTANCE_ID,
    )
)

# Wall archetype: static entities with local offset and extents
WALL_ARCHETYPE = Archetype(
    name="wall",
    components=(
        LOCAL_OFFSET_X, LOCAL_OFFSET_Y,
        EXTENT_W, EXTENT_H,
        WORLD_ID,
        COLOR_R, COLOR_G, COLOR_B,
        INSTANCE_ID,
    )
)


class ArchetypeRegistry:
    """
    Registry of all archetypes and their storage.
    Provides efficient access to entities by archetype.
    """

    def __init__(self, device: str = "cuda"):
        self.device = device
        self._archetypes: Dict[str, Archetype] = {}
        self._storage: Dict[str, ArchetypeStorage] = {}

    def register(self, archetype: Archetype, capacity: int) -> ArchetypeStorage:
        """Register an archetype and allocate storage."""
        if archetype.name in self._archetypes:
            return self._storage[archetype.name]

        self._archetypes[archetype.name] = archetype
        storage = ArchetypeStorage(archetype, capacity, self.device)
        self._storage[archetype.name] = storage
        return storage

    def get_storage(self, archetype_name: str) -> ArchetypeStorage:
        """Get storage for an archetype."""
        return self._storage[archetype_name]

    def get_archetype(self, archetype_name: str) -> Archetype:
        """Get archetype by name."""
        return self._archetypes[archetype_name]

    def query(self, *required_components: str) -> List[ArchetypeStorage]:
        """
        Query for all archetypes that have the specified components.
        Returns list of storage objects that match.
        """
        results = []
        for name, archetype in self._archetypes.items():
            if archetype.has_all(*required_components):
                results.append(self._storage[name])
        return results

    def all_storage(self) -> Dict[str, ArchetypeStorage]:
        """Get all registered storage."""
        return self._storage
