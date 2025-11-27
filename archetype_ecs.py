"""
Archetype-based Entity Component System (ECS) Implementation in Python

In this implementation:
- Entities with the same component types (archetype) are stored together
- Components are stored in contiguous arrays (Structure of Arrays pattern)
- Moving between archetypes happens when components are added/removed
- Better cache locality and iteration performance

This mimics systems like Unity DOTS, Bevy, and flecs.
"""

from typing import Type, TypeVar, Dict, Set, List, Tuple, Any, Optional, FrozenSet
from dataclasses import dataclass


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


class Archetype:
    """
    An archetype represents a unique combination of component types.
    All entities with the same archetype are stored together for cache efficiency.
    """

    def __init__(self, component_types: Tuple[Type, ...]):
        # Store component types in sorted order for consistency
        self.component_types = tuple(sorted(component_types, key=lambda t: t.__name__))

        # Create a signature (frozen set) for fast comparison
        self.signature: FrozenSet[Type] = frozenset(self.component_types)

        # Storage: each component type maps to a list of component instances
        # Index in the list corresponds to the entity's position in this archetype
        self.component_arrays: Dict[Type, List[Any]] = {
            comp_type: [] for comp_type in self.component_types
        }

        # Map entity to its index in this archetype's arrays
        self.entity_to_index: Dict[Entity, int] = {}

        # Store entities in order (index corresponds to position in component arrays)
        self.entities: List[Entity] = []

    def add_entity(self, entity: Entity, components: Dict[Type, Any]) -> None:
        """Add an entity with its components to this archetype."""
        if entity in self.entity_to_index:
            raise ValueError(f"Entity {entity} already exists in this archetype")

        # Add entity to the end of the arrays
        index = len(self.entities)
        self.entities.append(entity)
        self.entity_to_index[entity] = index

        # Add each component to its respective array
        for comp_type in self.component_types:
            if comp_type not in components:
                raise ValueError(f"Missing component {comp_type} for entity {entity}")
            self.component_arrays[comp_type].append(components[comp_type])

    def remove_entity(self, entity: Entity) -> Dict[Type, Any]:
        """
        Remove an entity from this archetype.
        Uses swap-and-pop for O(1) removal.
        Returns the entity's components.
        """
        if entity not in self.entity_to_index:
            raise ValueError(f"Entity {entity} not found in this archetype")

        index = self.entity_to_index[entity]
        last_index = len(self.entities) - 1

        # Store components before removal
        components = {}
        for comp_type in self.component_types:
            components[comp_type] = self.component_arrays[comp_type][index]

        # If not the last element, swap with last element
        if index != last_index:
            last_entity = self.entities[last_index]

            # Update the last entity's index
            self.entity_to_index[last_entity] = index
            self.entities[index] = last_entity

            # Swap components
            for comp_type in self.component_types:
                self.component_arrays[comp_type][index] = self.component_arrays[comp_type][last_index]

        # Remove last element
        self.entities.pop()
        del self.entity_to_index[entity]

        for comp_type in self.component_types:
            self.component_arrays[comp_type].pop()

        return components

    def get_component(self, entity: Entity, component_type: Type[C]) -> Optional[C]:
        """Get a specific component for an entity."""
        if entity not in self.entity_to_index or component_type not in self.component_arrays:
            return None

        index = self.entity_to_index[entity]
        return self.component_arrays[component_type][index]

    def has_entity(self, entity: Entity) -> bool:
        """Check if this archetype contains the entity."""
        return entity in self.entity_to_index

    def matches_query(self, component_types: Tuple[Type, ...]) -> bool:
        """Check if this archetype has all the required component types."""
        return all(comp_type in self.signature for comp_type in component_types)

    def __len__(self):
        return len(self.entities)

    def __repr__(self):
        comp_names = ', '.join(t.__name__ for t in self.component_types)
        return f"Archetype({comp_names}) [{len(self.entities)} entities]"


class ArchetypeWorld:
    """
    Archetype-based World that manages entities using archetypes.

    When components are added/removed, entities move between archetypes.
    This provides excellent cache locality for iteration.
    """

    def __init__(self):
        # Map from archetype signature to archetype instance
        self._archetypes: Dict[FrozenSet[Type], Archetype] = {}

        # Map entity to its current archetype
        self._entity_to_archetype: Dict[Entity, Archetype] = {}

        # Empty archetype for entities with no components
        self._empty_archetype = self._get_or_create_archetype(())

        # All entities
        self._entities: Set[Entity] = set()

        # Registered systems
        self._systems: List['System'] = []

    def _get_or_create_archetype(self, component_types: Tuple[Type, ...]) -> Archetype:
        """Get existing archetype or create new one."""
        signature = frozenset(component_types)

        if signature not in self._archetypes:
            self._archetypes[signature] = Archetype(component_types)

        return self._archetypes[signature]

    def create_entity(self) -> Entity:
        """Create a new entity with no components."""
        entity = Entity()
        self._entities.add(entity)

        # Add to empty archetype
        self._empty_archetype.add_entity(entity, {})
        self._entity_to_archetype[entity] = self._empty_archetype

        return entity

    def destroy_entity(self, entity: Entity) -> None:
        """Remove an entity from the world."""
        if entity not in self._entities:
            return

        # Remove from current archetype
        archetype = self._entity_to_archetype[entity]
        archetype.remove_entity(entity)

        # Remove from world
        del self._entity_to_archetype[entity]
        self._entities.remove(entity)

    def add_component(self, entity: Entity, component: Any) -> None:
        """
        Add a component to an entity.
        This moves the entity to a new archetype.
        """
        if entity not in self._entities:
            raise ValueError(f"Entity {entity} does not exist in this world")

        component_type = type(component)
        current_archetype = self._entity_to_archetype[entity]

        # Check if entity already has this component
        if component_type in current_archetype.signature:
            # Just update the component in place
            index = current_archetype.entity_to_index[entity]
            current_archetype.component_arrays[component_type][index] = component
            return

        # Create new archetype signature
        new_types = tuple(sorted(
            list(current_archetype.component_types) + [component_type],
            key=lambda t: t.__name__
        ))
        new_archetype = self._get_or_create_archetype(new_types)

        # Remove from old archetype
        old_components = current_archetype.remove_entity(entity)

        # Add new component
        old_components[component_type] = component

        # Add to new archetype
        new_archetype.add_entity(entity, old_components)
        self._entity_to_archetype[entity] = new_archetype

    def remove_component(self, entity: Entity, component_type: Type[C]) -> None:
        """
        Remove a component from an entity.
        This moves the entity to a new archetype.
        """
        if entity not in self._entities:
            return

        current_archetype = self._entity_to_archetype[entity]

        if component_type not in current_archetype.signature:
            return  # Entity doesn't have this component

        # Create new archetype signature
        new_types = tuple(
            ct for ct in current_archetype.component_types if ct != component_type
        )
        new_archetype = self._get_or_create_archetype(new_types)

        # Remove from old archetype
        old_components = current_archetype.remove_entity(entity)

        # Remove the component
        del old_components[component_type]

        # Add to new archetype
        new_archetype.add_entity(entity, old_components)
        self._entity_to_archetype[entity] = new_archetype

    def get_component(self, entity: Entity, component_type: Type[C]) -> Optional[C]:
        """Get a component from an entity."""
        if entity not in self._entity_to_archetype:
            return None

        archetype = self._entity_to_archetype[entity]
        return archetype.get_component(entity, component_type)

    def has_component(self, entity: Entity, component_type: Type[C]) -> bool:
        """Check if an entity has a specific component."""
        if entity not in self._entity_to_archetype:
            return False

        archetype = self._entity_to_archetype[entity]
        return component_type in archetype.signature

    def query(self, *component_types: Type) -> List[Tuple[Entity, ...]]:
        """
        Query for all entities that have ALL specified component types.

        This iterates over archetypes, which provides excellent cache locality.
        Entities with the same archetype are stored contiguously.
        """
        if not component_types:
            return []

        results = []

        # Iterate over all archetypes
        for archetype in self._archetypes.values():
            # Skip archetypes that don't have all required components
            if not archetype.matches_query(component_types):
                continue

            # Iterate over entities in this archetype
            for i, entity in enumerate(archetype.entities):
                # Get components for this entity (all at the same index)
                components = tuple(
                    archetype.component_arrays[ct][i]
                    for ct in component_types
                )
                results.append((entity,) + components)

        return results

    def query_archetype(self, *component_types: Type):
        """
        Iterator that yields (archetype, entities, component_arrays).

        This is the most cache-efficient way to iterate, processing
        all entities in an archetype before moving to the next.
        """
        for archetype in self._archetypes.values():
            if not archetype.matches_query(component_types):
                continue

            if len(archetype.entities) == 0:
                continue

            # Yield the archetype and relevant component arrays
            component_arrays = [
                archetype.component_arrays[ct]
                for ct in component_types
            ]

            yield archetype, archetype.entities, component_arrays

    def add_system(self, system: 'System') -> None:
        """Register a system with the world."""
        system.world = self
        self._systems.append(system)

    def update(self, delta_time: float) -> None:
        """Update all systems."""
        for system in self._systems:
            system.update(delta_time)

    def print_archetypes(self) -> None:
        """Debug: Print all archetypes and their entity counts."""
        print("\n=== Archetypes ===")
        for archetype in self._archetypes.values():
            if len(archetype) > 0:
                print(f"  {archetype}")
        print()


class System:
    """Base class for systems that operate on entities with specific components."""

    def __init__(self):
        self.world: Optional[ArchetypeWorld] = None

    def update(self, delta_time: float) -> None:
        """Override this method to implement system logic."""
        raise NotImplementedError("Systems must implement the update method")


# Example Components (same as before)
@dataclass
class Position:
    """Component representing 2D position."""
    x: float = 0.0
    y: float = 0.0

    def __repr__(self):
        return f"Position({self.x:.1f}, {self.y:.1f})"


@dataclass
class Velocity:
    """Component representing 2D velocity."""
    dx: float = 0.0
    dy: float = 0.0

    def __repr__(self):
        return f"Velocity({self.dx}, {self.dy})"


@dataclass
class Health:
    """Component representing health points."""
    current: float = 100.0
    maximum: float = 100.0

    def __repr__(self):
        return f"Health({self.current:.0f}/{self.maximum:.0f})"


@dataclass
class Name:
    """Component representing a name."""
    value: str = ""

    def __repr__(self):
        return f"Name('{self.value}')"


# Example Systems optimized for archetype iteration
class MovementSystem(System):
    """System that updates positions based on velocities using archetype iteration."""

    def update(self, delta_time: float) -> None:
        # Use archetype query for better cache locality
        for archetype, entities, (positions, velocities) in self.world.query_archetype(Position, Velocity):
            # Process all entities in this archetype together
            for i in range(len(entities)):
                positions[i].x += velocities[i].dx * delta_time
                positions[i].y += velocities[i].dy * delta_time


class HealthDecaySystem(System):
    """System that decreases health over time."""

    def __init__(self, decay_rate: float = 1.0):
        super().__init__()
        self.decay_rate = decay_rate
        self.entities_to_destroy = []

    def update(self, delta_time: float) -> None:
        self.entities_to_destroy.clear()

        # Use archetype iteration for cache efficiency
        for archetype, entities, (health_components,) in self.world.query_archetype(Health):
            for i, entity in enumerate(entities):
                health = health_components[i]
                health.current = max(0, health.current - self.decay_rate * delta_time)

                if health.current <= 0:
                    self.entities_to_destroy.append(entity)

        # Destroy dead entities (done separately to avoid modifying while iterating)
        for entity in self.entities_to_destroy:
            name = self.world.get_component(entity, Name)
            name_str = name.value if name else str(entity)
            print(f"{name_str} has died!")
            self.world.destroy_entity(entity)


# Example usage
if __name__ == "__main__":
    # Create the archetype-based world
    world = ArchetypeWorld()

    print("=== Creating Entities ===\n")

    # Create player entity
    player = world.create_entity()
    world.add_component(player, Name("Player"))
    world.add_component(player, Position(0, 0))
    world.add_component(player, Velocity(10, 5))
    world.add_component(player, Health(100, 100))

    # Create enemy entity
    enemy = world.create_entity()
    world.add_component(enemy, Name("Enemy"))
    world.add_component(enemy, Position(50, 50))
    world.add_component(enemy, Velocity(-5, -2))
    world.add_component(enemy, Health(50, 50))

    # Create static object (no velocity)
    rock = world.create_entity()
    world.add_component(rock, Name("Rock"))
    world.add_component(rock, Position(25, 25))

    # Create powerup (no health)
    powerup = world.create_entity()
    world.add_component(powerup, Name("Powerup"))
    world.add_component(powerup, Position(30, 30))
    world.add_component(powerup, Velocity(0, 1))

    world.print_archetypes()

    # Add systems
    world.add_system(MovementSystem())
    world.add_system(HealthDecaySystem(decay_rate=5.0))

    # Simulate game loop
    print("=== Archetype-based ECS Simulation ===\n")

    for frame in range(12):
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

        # Update world
        world.update(delta_time=1.0)

    print("=== Simulation Complete ===")
    world.print_archetypes()
