"""
Canonical Entity Component System (ECS) Implementation in Python

This module provides a clean, efficient implementation of the ECS pattern.
Entities are unique IDs, Components are pure data, and Systems operate on entities with specific components.
"""

from typing import Type, TypeVar, Dict, Set, List, Tuple, Any, Optional
from collections import defaultdict


# Type variable for components
C = TypeVar('C')


class Entity:
    """Represents a unique entity in the ECS world."""

    _next_id = 0

    def __init__(self):
        self.id = Entity._next_id
        Entity._next_id += 1

    def __eq__(self, other):
        return isinstance(other, Entity) and self.id == other.id

    def __hash__(self):
        return hash(self.id)

    def __repr__(self):
        return f"Entity({self.id})"


class World:
    """
    The World manages all entities, components, and systems.
    It provides the core functionality for the ECS pattern.
    """

    def __init__(self):
        # Map component types to entities that have them: {ComponentType: {entity: component_instance}}
        self._components: Dict[Type, Dict[Entity, Any]] = defaultdict(dict)

        # Track all entities
        self._entities: Set[Entity] = set()

        # Registered systems
        self._systems: List['System'] = []

    def create_entity(self) -> Entity:
        """Create a new entity and register it in the world."""
        entity = Entity()
        self._entities.add(entity)
        return entity

    def destroy_entity(self, entity: Entity) -> None:
        """Remove an entity and all its components from the world."""
        if entity not in self._entities:
            return

        # Remove all components
        for component_type in list(self._components.keys()):
            if entity in self._components[component_type]:
                del self._components[component_type][entity]

        self._entities.remove(entity)

    def add_component(self, entity: Entity, component: Any) -> None:
        """Add a component to an entity."""
        if entity not in self._entities:
            raise ValueError(f"Entity {entity} does not exist in this world")

        component_type = type(component)
        self._components[component_type][entity] = component

    def remove_component(self, entity: Entity, component_type: Type[C]) -> None:
        """Remove a component from an entity."""
        if entity in self._components.get(component_type, {}):
            del self._components[component_type][entity]

    def get_component(self, entity: Entity, component_type: Type[C]) -> Optional[C]:
        """Get a component from an entity, or None if it doesn't have it."""
        return self._components.get(component_type, {}).get(entity)

    def has_component(self, entity: Entity, component_type: Type[C]) -> bool:
        """Check if an entity has a specific component."""
        return entity in self._components.get(component_type, {})

    def get_components(self, component_type: Type[C]) -> Dict[Entity, C]:
        """Get all entities and their components of a specific type."""
        return self._components.get(component_type, {})

    def query(self, *component_types: Type) -> List[Tuple[Entity, ...]]:
        """
        Query for all entities that have ALL specified component types.
        Returns a list of tuples: (entity, component1, component2, ...)
        """
        if not component_types:
            return []

        # Get entities that have the first component type
        entities_with_first = set(self._components.get(component_types[0], {}).keys())

        # Filter to only entities that have all component types
        matching_entities = entities_with_first
        for component_type in component_types[1:]:
            entities_with_type = set(self._components.get(component_type, {}).keys())
            matching_entities &= entities_with_type

        # Build result tuples
        results = []
        for entity in matching_entities:
            components = tuple(self._components[ct][entity] for ct in component_types)
            results.append((entity,) + components)

        return results

    def add_system(self, system: 'System') -> None:
        """Register a system with the world."""
        system.world = self
        self._systems.append(system)

    def update(self, delta_time: float) -> None:
        """Update all systems."""
        for system in self._systems:
            system.update(delta_time)


class System:
    """
    Base class for systems that operate on entities with specific components.
    Systems contain the logic/behavior of the ECS.
    """

    def __init__(self):
        self.world: Optional[World] = None

    def update(self, delta_time: float) -> None:
        """Override this method to implement system logic."""
        raise NotImplementedError("Systems must implement the update method")


# Example Components (pure data classes)
class Position:
    """Component representing 2D position."""
    def __init__(self, x: float = 0.0, y: float = 0.0):
        self.x = x
        self.y = y

    def __repr__(self):
        return f"Position({self.x}, {self.y})"


class Velocity:
    """Component representing 2D velocity."""
    def __init__(self, dx: float = 0.0, dy: float = 0.0):
        self.dx = dx
        self.dy = dy

    def __repr__(self):
        return f"Velocity({self.dx}, {self.dy})"


class Health:
    """Component representing health points."""
    def __init__(self, current: int = 100, maximum: int = 100):
        self.current = current
        self.maximum = maximum

    def __repr__(self):
        return f"Health({self.current}/{self.maximum})"


class Name:
    """Component representing a name."""
    def __init__(self, value: str):
        self.value = value

    def __repr__(self):
        return f"Name('{self.value}')"


# Example Systems
class MovementSystem(System):
    """System that updates positions based on velocities."""

    def update(self, delta_time: float) -> None:
        # Query for all entities with both Position and Velocity
        for entity, position, velocity in self.world.query(Position, Velocity):
            position.x += velocity.dx * delta_time
            position.y += velocity.dy * delta_time


class HealthDecaySystem(System):
    """Example system that decreases health over time."""

    def __init__(self, decay_rate: float = 1.0):
        super().__init__()
        self.decay_rate = decay_rate

    def update(self, delta_time: float) -> None:
        for entity, health in self.world.query(Health):
            health.current = max(0, health.current - self.decay_rate * delta_time)

            # Destroy entities with no health
            if health.current <= 0:
                name = self.world.get_component(entity, Name)
                name_str = name.value if name else str(entity)
                print(f"{name_str} has died!")
                self.world.destroy_entity(entity)


# Example usage
if __name__ == "__main__":
    # Create the world
    world = World()

    # Create entities
    player = world.create_entity()
    world.add_component(player, Name("Player"))
    world.add_component(player, Position(0, 0))
    world.add_component(player, Velocity(10, 5))
    world.add_component(player, Health(100, 100))

    enemy = world.create_entity()
    world.add_component(enemy, Name("Enemy"))
    world.add_component(enemy, Position(50, 50))
    world.add_component(enemy, Velocity(-5, -2))
    world.add_component(enemy, Health(50, 50))

    static_object = world.create_entity()
    world.add_component(static_object, Name("Rock"))
    world.add_component(static_object, Position(25, 25))
    # No velocity - won't be affected by MovementSystem

    # Add systems
    world.add_system(MovementSystem())
    world.add_system(HealthDecaySystem(decay_rate=5.0))

    # Simulate game loop
    print("=== ECS Simulation ===\n")

    for frame in range(15):
        print(f"Frame {frame}:")

        # Show positions of moving entities
        for entity, position, velocity in world.query(Position, Velocity):
            name = world.get_component(entity, Name)
            name_str = name.value if name else str(entity)
            print(f"  {name_str}: {position}, {velocity}")

        # Show health
        for entity, health in world.query(Health):
            name = world.get_component(entity, Name)
            name_str = name.value if name else str(entity)
            print(f"  {name_str}: {health}")

        print()

        # Update world (simulate 1 second per frame)
        world.update(delta_time=1.0)

    print("=== Simulation Complete ===")
