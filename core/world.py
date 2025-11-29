"""
Generic World Container

A World is the top-level container for an ECS simulation.
It holds archetypes, shared resources, and coordinates systems.
"""

from typing import Dict, List, Any, Optional
import numpy as np
import warp as wp

from .component import ComponentType, ComponentStorage
from .archetype import Archetype, ArchetypeStorage, ArchetypeRegistry
from .system import System, SystemGroup


class World:
    """
    Top-level container for an ECS simulation.

    Holds:
    - Entity archetypes and their storage
    - Shared resources (e.g., world-level data, buffers)
    - System group for execution

    Example:
        world = World(device="cuda")

        # Register archetypes
        world.register_archetype(BALL, capacity=1000)
        world.register_archetype(WALL, capacity=100)

        # Add shared resources
        world.add_resource("gravity", wp.array([0, -9.8], dtype=float))

        # Add systems
        world.add_system(PhysicsSystem())
        world.add_system(CollisionSystem())

        # Game loop
        while running:
            world.step(dt)
    """

    def __init__(self, device: str = "cuda"):
        self.device = device

        # Entity storage
        self._archetypes = ArchetypeRegistry(device)

        # Shared resources (world-level data, not per-entity)
        self._resources: Dict[str, Any] = {}
        self._resource_storage: Dict[str, ComponentStorage] = {}

        # Systems
        self._systems = SystemGroup()

        # Transform buffer for rendering (optional)
        self._transforms: Optional[wp.array] = None

    # =========================================================================
    # Archetype Management
    # =========================================================================

    def register_archetype(self, archetype: Archetype, capacity: int) -> ArchetypeStorage:
        """Register an entity archetype with given capacity."""
        return self._archetypes.register(archetype, capacity)

    def get_archetype(self, name: str) -> ArchetypeStorage:
        """Get storage for an archetype by name."""
        return self._archetypes.get(name)

    def query(self, *required_components: str) -> List[ArchetypeStorage]:
        """Find all archetypes with specified components."""
        return self._archetypes.query(*required_components)

    @property
    def archetypes(self) -> ArchetypeRegistry:
        """Direct access to archetype registry."""
        return self._archetypes

    # =========================================================================
    # Resource Management (World-level shared data)
    # =========================================================================

    def add_resource(self, name: str, value: Any) -> None:
        """Add a shared resource (world-level data)."""
        self._resources[name] = value

    def get_resource(self, name: str) -> Any:
        """Get a shared resource."""
        if name not in self._resources:
            raise KeyError(f"Resource '{name}' not found")
        return self._resources[name]

    def has_resource(self, name: str) -> bool:
        """Check if a resource exists."""
        return name in self._resources

    def add_resource_storage(
        self,
        name: str,
        count: int,
        components: List[ComponentType]
    ) -> ComponentStorage:
        """
        Add a resource storage (like per-world components).

        Example:
            # Per-world rotation data
            world.add_resource_storage("world_data", num_worlds, [
                WORLD_ANGLE, WORLD_COS, WORLD_SIN
            ])
        """
        storage = ComponentStorage(count, self.device)
        for comp in components:
            storage.add(comp)
        storage.set_count(count)
        self._resource_storage[name] = storage
        return storage

    def get_resource_storage(self, name: str) -> ComponentStorage:
        """Get a resource storage."""
        if name not in self._resource_storage:
            raise KeyError(f"Resource storage '{name}' not found")
        return self._resource_storage[name]

    # =========================================================================
    # System Management
    # =========================================================================

    def add_system(self, system: System) -> "World":
        """Add a system. Returns self for chaining."""
        self._systems.add(system)
        system.initialize(self)
        return self

    def get_system(self, name: str) -> System:
        """Get a system by name."""
        return self._systems.get(name)

    @property
    def systems(self) -> SystemGroup:
        """Direct access to system group."""
        return self._systems

    # =========================================================================
    # Simulation Loop
    # =========================================================================

    def step(self, dt: float) -> None:
        """Execute one simulation step (all systems)."""
        self._systems.run_all(self, dt)

    # =========================================================================
    # Transform Buffer (for rendering)
    # =========================================================================

    def allocate_transforms(self, count: int) -> wp.array:
        """Allocate a transform buffer for rendering."""
        self._transforms = wp.zeros(count, dtype=wp.transform, device=self.device)
        return self._transforms

    @property
    def transforms(self) -> Optional[wp.array]:
        """Get the transform buffer."""
        return self._transforms

    # =========================================================================
    # Cleanup
    # =========================================================================

    def cleanup(self) -> None:
        """Cleanup all resources."""
        self._systems.cleanup_all()
