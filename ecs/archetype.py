"""
Archetype class for grouping entities with the same component types.
"""

from typing import Type, TypeVar, Dict, List, Tuple, Any, Optional, FrozenSet

from .entity import Entity


C = TypeVar('C')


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
