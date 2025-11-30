"""
Generic Archetype System

An archetype defines a unique combination of component types.
Entities with the same archetype share the same component signature
and are stored together for efficient GPU processing.

Reset Pattern:
    ArchetypeStorage supports GPU-side reset for RL-style episode resets.
    Register a reset kernel with world_id_component to enable automatic
    mask expansion from per-world to per-entity using actual world assignments.

    Example:
        balls = ArchetypeStorage(BALL_ARCHETYPE, capacity=1000)
        balls.register_reset(
            reset_balls_kernel,
            lambda: [seed, radii, velocities, ...],
            world_id_component="world_id"  # Use actual world assignments
        )

        # Later, reset only finished episodes:
        balls.reset(world_mask)  # Expands mask via world_id component
"""

from typing import Dict, List, Tuple, FrozenSet, Iterable, Callable, Any, Optional
from dataclasses import dataclass
import numpy as np
import warp as wp

from .component import ComponentType, ComponentStorage


class Archetype:
    """
    Defines a unique set of components that entities can have.

    Example:
        BALL = Archetype("ball", [POSITION_X, POSITION_Y, VELOCITY_X, VELOCITY_Y, RADIUS])
        HERO = Archetype("hero", [POSITION_X, POSITION_Y, HEALTH, ATTACK, DEFENSE])
    """

    def __init__(self, name: str, components: Iterable[ComponentType]):
        self.name = name
        self.components = tuple(components)
        self._signature: FrozenSet[str] = frozenset(c.name for c in self.components)

    @property
    def signature(self) -> FrozenSet[str]:
        """Unique identifier based on component names."""
        return self._signature

    def has(self, component_name: str) -> bool:
        """Check if this archetype includes a component."""
        return component_name in self._signature

    def has_all(self, *component_names: str) -> bool:
        """Check if archetype has all specified components."""
        return all(name in self._signature for name in component_names)

    def __repr__(self) -> str:
        return f"Archetype({self.name}, {list(self._signature)})"


class ArchetypeStorage:
    """
    Storage for a single archetype's entities.

    Wraps ComponentStorage and provides archetype-aware access.
    Supports GPU-side reset/initialization via registered kernels.

    Example:
        storage = ArchetypeStorage(BALL_ARCHETYPE, capacity=1000)
        storage.set_data("position_x", positions)
        pos_x = storage.get("position_x")

        # GPU reset support with automatic mask expansion
        storage.register_reset(
            reset_kernel,
            lambda: [seed, transforms, ...],
            entities_per_world=32  # For mask expansion
        )
        storage.initialize()        # Reset all entities
        storage.reset(world_mask)   # Reset subset (mask auto-expanded)
    """

    def __init__(self, archetype: Archetype, capacity: int, device: str = "cuda"):
        self.archetype = archetype
        self.capacity = capacity
        self.device = device

        # Create storage with all archetype components
        self._storage = ComponentStorage(capacity, device)
        for component in archetype.components:
            self._storage.add(component)

        # Reset kernel support
        self._reset_kernel = None
        self._reset_inputs_fn: Optional[Callable[[], List[Any]]] = None
        self._world_id_component: Optional[str] = None

        # Cached mask expansion kernel
        self._expand_mask_kernel = None

    @property
    def count(self) -> int:
        return self._storage.count

    @count.setter
    def count(self, value: int):
        self._storage.count = value

    def get(self, component_name: str) -> wp.array:
        """Get GPU array for a component."""
        return self._storage.get(component_name)

    def has(self, component_name: str) -> bool:
        """Check if component exists."""
        return self._storage.has(component_name)

    def set_data(self, component_name: str, data: np.ndarray) -> None:
        """Set component data from numpy array."""
        self._storage.set_data(component_name, data)

    def set_count(self, count: int) -> None:
        """Set entity count."""
        self._storage.set_count(count)

    def __getitem__(self, name: str) -> wp.array:
        return self.get(name)

    def __contains__(self, name: str) -> bool:
        return self.has(name)

    def get_arrays(self) -> Dict[str, wp.array]:
        """Get all component arrays as a dict. Useful for kernel inputs."""
        return {name: self._storage.get(name) for name in self.archetype._signature}

    def register_reset(
        self,
        kernel,
        inputs_fn: Callable[[], List[Any]],
        world_id_component: Optional[str] = None,
    ) -> None:
        """
        Register a GPU kernel for resetting/initializing entities.

        Args:
            kernel: Warp kernel with signature (entity_mask, *inputs)
            inputs_fn: Callable returning list of kernel inputs (excluding mask)
                       Called at reset time to get current values.
            world_id_component: Name of the component containing world IDs (e.g., "world_id").
                               If set, enables automatic mask expansion from per-world
                               mask to per-entity mask using the actual world assignments.
                               This supports variable entities per world.

        The kernel's first argument must be mask: wp.array(dtype=wp.bool).
        When mask[i] is True, entity i should be reset.

        Example:
            # Without mask expansion (kernel receives entity mask directly)
            storage.register_reset(kernel, lambda: [...])

            # With mask expansion via world_id component
            storage.register_reset(kernel, lambda: [...], world_id_component="world_id")
        """
        self._reset_kernel = kernel
        self._reset_inputs_fn = inputs_fn
        self._world_id_component = world_id_component

    def reset(self, mask: wp.array = None) -> None:
        """
        Reset entities on GPU.

        Args:
            mask: Boolean array. Interpretation depends on world_id_component:
                  - If world_id_component is set: per-world mask (auto-expanded)
                  - Otherwise: per-entity mask (direct)
                  - If None: resets all entities
        """
        if self._reset_kernel is None:
            raise RuntimeError(f"No reset kernel registered for archetype '{self.archetype.name}'")

        # Determine the entity mask
        if mask is None:
            entity_mask = wp.ones(self.count, dtype=wp.bool, device=self.device)
        elif self._world_id_component is not None:
            # Expand per-world mask to per-entity mask using the world_id component
            world_ids = self._storage.get(self._world_id_component)
            entity_mask = self._expand_mask(mask, world_ids)
        else:
            entity_mask = mask

        inputs = self._reset_inputs_fn()
        wp.launch(
            self._reset_kernel,
            dim=self.count,
            inputs=[entity_mask] + inputs,
            device=self.device,
        )

    def _expand_mask(self, world_mask: wp.array, world_ids: wp.array) -> wp.array:
        """Expand a per-world mask to a per-entity mask using world_id component."""
        entity_mask = wp.empty(self.count, dtype=wp.bool, device=self.device)

        # Create and cache the kernel
        if self._expand_mask_kernel is None:
            @wp.kernel
            def expand_mask(
                world_mask: wp.array(dtype=wp.bool),
                world_ids: wp.array(dtype=int),
                entity_mask: wp.array(dtype=wp.bool),
            ):
                tid = wp.tid()
                wid = world_ids[tid]
                entity_mask[tid] = world_mask[wid]

            self._expand_mask_kernel = expand_mask

        wp.launch(
            self._expand_mask_kernel,
            dim=self.count,
            inputs=[world_mask, world_ids, entity_mask],
            device=self.device,
        )
        return entity_mask

    def initialize(self) -> None:
        """Initialize all entities (reset with all-true mask)."""
        self.reset(mask=None)


class ArchetypeRegistry:
    """
    Registry of archetypes and their storage.

    Manages multiple archetypes and provides querying capabilities.

    Example:
        registry = ArchetypeRegistry()
        balls = registry.register(BALL_ARCHETYPE, capacity=1000)
        walls = registry.register(WALL_ARCHETYPE, capacity=100)

        # Query all archetypes with position components
        movers = registry.query("position_x", "position_y")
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

    def get(self, archetype_name: str) -> ArchetypeStorage:
        """Get storage by archetype name."""
        if archetype_name not in self._storage:
            raise KeyError(f"Archetype '{archetype_name}' not registered")
        return self._storage[archetype_name]

    def get_archetype(self, archetype_name: str) -> Archetype:
        """Get archetype definition by name."""
        return self._archetypes[archetype_name]

    def query(self, *required_components: str) -> List[ArchetypeStorage]:
        """
        Find all archetypes that have ALL specified components.
        Useful for systems that operate on multiple entity types.
        """
        results = []
        for name, archetype in self._archetypes.items():
            if archetype.has_all(*required_components):
                results.append(self._storage[name])
        return results

    def all(self) -> Dict[str, ArchetypeStorage]:
        """Get all registered storage."""
        return dict(self._storage)

    def __contains__(self, archetype_name: str) -> bool:
        return archetype_name in self._archetypes

    def __getitem__(self, archetype_name: str) -> ArchetypeStorage:
        return self.get(archetype_name)
