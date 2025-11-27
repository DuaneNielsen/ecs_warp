"""
Entity class for the ECS system.
"""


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
