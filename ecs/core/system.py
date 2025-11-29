"""
Generic System Framework

Systems contain the logic that operates on entities.
This module provides the base class and scheduling infrastructure.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Set, TYPE_CHECKING
import warp as wp

if TYPE_CHECKING:
    from .world import World


class System(ABC):
    """
    Base class for all ECS systems.

    A system processes entities that have specific components.
    Subclasses must implement:
    - components: set of required component names
    - run(): the system logic

    Example:
        class MovementSystem(System):
            name = "movement"
            components = {"position_x", "position_y", "velocity_x", "velocity_y"}

            def run(self, world: World, dt: float) -> None:
                for storage in world.query(*self.components):
                    wp.launch(self.kernel, dim=storage.count, inputs=[...])
    """

    name: str = "unnamed"
    components: Set[str] = set()  # Required components

    def __init__(self, device: str = "cuda"):
        self.device = device

    @abstractmethod
    def run(self, world: "World", dt: float) -> None:
        """
        Execute the system.

        Args:
            world: The World instance containing all entities/components
            dt: Delta time since last update
        """
        pass

    def initialize(self, world: "World") -> None:
        """
        Called once when system is added to world.
        Override to allocate resources, create buffers, etc.
        """
        pass

    def cleanup(self) -> None:
        """
        Called when system is removed or world is destroyed.
        Override to free resources.
        """
        pass


class SystemGroup:
    """
    Manages a collection of systems and their execution order.

    Example:
        group = SystemGroup()
        group.add(PhysicsSystem())
        group.add(CollisionSystem())
        group.add(RenderTransformSystem())

        # In game loop:
        group.run_all(world, dt)
    """

    def __init__(self):
        self._systems: List[System] = []
        self._by_name: Dict[str, System] = {}

    def add(self, system: System) -> "SystemGroup":
        """Add a system. Returns self for chaining."""
        if system.name in self._by_name:
            raise ValueError(f"System '{system.name}' already registered")

        self._systems.append(system)
        self._by_name[system.name] = system
        return self

    def get(self, name: str) -> System:
        """Get a system by name."""
        if name not in self._by_name:
            raise KeyError(f"System '{name}' not found")
        return self._by_name[name]

    def remove(self, name: str) -> Optional[System]:
        """Remove a system by name."""
        if name not in self._by_name:
            return None

        system = self._by_name.pop(name)
        self._systems.remove(system)
        system.cleanup()
        return system

    def initialize_all(self, world: "World") -> None:
        """Initialize all systems with the world context."""
        for system in self._systems:
            system.initialize(world)

    def run_all(self, world: "World", dt: float) -> None:
        """Run all systems in order."""
        for system in self._systems:
            system.run(world, dt)

    def cleanup_all(self) -> None:
        """Cleanup all systems."""
        for system in self._systems:
            system.cleanup()

    def __len__(self) -> int:
        return len(self._systems)

    def __iter__(self):
        return iter(self._systems)

    def __contains__(self, name: str) -> bool:
        return name in self._by_name
