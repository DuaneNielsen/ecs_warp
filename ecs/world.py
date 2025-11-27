"""
World class that manages all entities and systems.
"""

from typing import Type, TypeVar, Dict, Set, List, Tuple, Any, Optional, FrozenSet

from .entity import Entity
from .archetype import Archetype
from .system import System


C = TypeVar('C')


class World:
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
        self._systems: List[System] = []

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

    def add_system(self, system: System) -> None:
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
