"""
Base System class for ECS.
"""

from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .world import World


class System:
    """Base class for systems that operate on entities with specific components."""

    def __init__(self):
        self.world: Optional['World'] = None

    def update(self, delta_time: float) -> None:
        """Override this method to implement system logic."""
        raise NotImplementedError("Systems must implement the update method")
