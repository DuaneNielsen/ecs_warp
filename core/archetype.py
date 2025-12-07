"""
Archetype - SoA Container for Entity Components

An Archetype is a named collection of component arrays (Structure of Arrays).
All arrays share the same length (entity count).

Design:
    - Direct wp.array storage (no wrapper classes)
    - Dict-like access to component arrays
    - Reset support with world_id mask expansion

Usage:
    # Define archetype with component types
    BALL = Archetype("ball", [
        ComponentType("pos_x", float),
        ComponentType("pos_y", float),
        ComponentType("vel_x", float),
        ComponentType("vel_y", float),
        ComponentType("radius", float),
        ComponentType("world_id", int),
    ])

    # Create storage
    balls = ArchetypeStorage(BALL, count=1000)

    # Access arrays directly
    balls["pos_x"]  # wp.array
    balls.pos_x     # Also works via attribute access

    # Register reset kernel
    balls.register_reset(reset_kernel, lambda: [...], world_id_component="world_id")
    balls.reset(world_mask)
"""

from dataclasses import dataclass
from typing import Dict, List, Tuple, FrozenSet, Iterable, Callable, Any, Optional
import warp as wp

from .component import ComponentType


class Archetype:
    """
    Definition of an entity type as a set of components.

    This is just metadata - actual storage is in ArchetypeStorage.
    """

    def __init__(self, name: str, components: Iterable[ComponentType]):
        self.name = name
        self.components: Tuple[ComponentType, ...] = tuple(components)
        self._by_name: Dict[str, ComponentType] = {c.name: c for c in self.components}
        self._signature: FrozenSet[str] = frozenset(self._by_name.keys())

    @property
    def signature(self) -> FrozenSet[str]:
        """Set of component names (for querying)."""
        return self._signature

    def has(self, *component_names: str) -> bool:
        """Check if archetype has all specified components."""
        return all(name in self._signature for name in component_names)

    def __getitem__(self, name: str) -> ComponentType:
        """Get component type by name."""
        return self._by_name[name]

    def __contains__(self, name: str) -> bool:
        return name in self._by_name

    def __repr__(self) -> str:
        return f"Archetype({self.name}, {list(self._signature)})"


class ArchetypeStorage:
    """
    SoA storage for entities of a single archetype.

    Provides:
        - Direct array access via [] or attribute
        - Reset with automatic world->entity mask expansion
        - Count tracking

    Example:
        balls = ArchetypeStorage(BALL_ARCHETYPE, count=1000)

        # Access component arrays
        pos_x = balls["pos_x"]
        pos_x = balls.pos_x  # Same thing

        # Reset with mask expansion
        balls.register_reset(kernel, lambda: [...], world_id_component="world_id")
        balls.reset(done_mask)  # Expands per-world mask to per-entity
    """

    def __init__(
        self,
        archetype: Archetype,
        count: int,
        device: str = "cuda",
    ):
        self.archetype = archetype
        self.count = count
        self.device = device

        # Create component arrays
        self._arrays: Dict[str, wp.array] = {}
        for comp in archetype.components:
            self._arrays[comp.name] = comp.create_zeros(count, device)

        # Reset support
        self._reset_kernel: Optional[Any] = None
        self._reset_inputs_fn: Optional[Callable[[], List[Any]]] = None
        self._world_id_component: Optional[str] = None
        self._expand_mask_kernel: Optional[Any] = None

    # =========================================================================
    # Array Access
    # =========================================================================

    def __getitem__(self, name: str) -> wp.array:
        """Get component array by name."""
        if name not in self._arrays:
            raise KeyError(f"Component '{name}' not in archetype '{self.archetype.name}'")
        return self._arrays[name]

    def __setitem__(self, name: str, array: wp.array) -> None:
        """Set component array (must be pre-existing component)."""
        if name not in self._arrays:
            raise KeyError(f"Component '{name}' not in archetype '{self.archetype.name}'")
        self._arrays[name] = array

    def __getattr__(self, name: str) -> wp.array:
        """Attribute-style access to component arrays."""
        if name.startswith("_") or name in ("archetype", "count", "device"):
            raise AttributeError(name)
        if "_arrays" in self.__dict__ and name in self._arrays:
            return self._arrays[name]
        raise AttributeError(f"No component '{name}' in archetype '{self.archetype.name}'")

    def __contains__(self, name: str) -> bool:
        return name in self._arrays

    def get(self, name: str) -> wp.array:
        """Get component array (explicit method)."""
        return self[name]

    def arrays(self) -> Dict[str, wp.array]:
        """Get all component arrays as dict."""
        return dict(self._arrays)

    def inputs(self, *names: str) -> List[wp.array]:
        """
        Get arrays in order for kernel inputs.

        Usage:
            wp.launch(kernel, dim=balls.count, inputs=[
                *balls.inputs("pos_x", "pos_y", "vel_x", "vel_y"),
                gravity, dt,
            ])
        """
        return [self._arrays[name] for name in names]

    @property
    def component_names(self) -> List[str]:
        """List of component names."""
        return list(self._arrays.keys())

    # =========================================================================
    # Reset Support
    # =========================================================================

    def register_reset(
        self,
        kernel: Any,
        inputs_fn: Callable[[], List[Any]],
        world_id_component: Optional[str] = None,
    ) -> None:
        """
        Register a GPU kernel for resetting entities.

        Args:
            kernel: Warp kernel with signature (mask: wp.array(dtype=wp.bool), ...)
            inputs_fn: Callable returning kernel inputs (excluding mask)
            world_id_component: If set, enables per-world to per-entity mask expansion

        The kernel's first argument must be a boolean mask.
        When mask[i] is True, entity i should be reset.
        """
        self._reset_kernel = kernel
        self._reset_inputs_fn = inputs_fn
        self._world_id_component = world_id_component

    def reset(self, world_mask: Optional[wp.array] = None) -> None:
        """
        Reset entities using registered kernel.

        Args:
            world_mask: Per-world boolean mask. If world_id_component is set,
                        this is expanded to per-entity mask. If None, resets all.
        """
        if self._reset_kernel is None:
            raise RuntimeError(f"No reset kernel registered for '{self.archetype.name}'")

        # Determine entity mask
        if world_mask is None:
            entity_mask = wp.ones(self.count, dtype=wp.bool, device=self.device)
        elif self._world_id_component is not None:
            world_ids = self._arrays[self._world_id_component]
            entity_mask = self._expand_world_mask(world_mask, world_ids)
        else:
            entity_mask = world_mask

        # Launch reset kernel
        inputs = self._reset_inputs_fn()
        wp.launch(
            self._reset_kernel,
            dim=self.count,
            inputs=[entity_mask] + inputs,
            device=self.device,
        )

    def _expand_world_mask(
        self,
        world_mask: wp.array,
        world_ids: wp.array,
    ) -> wp.array:
        """Expand per-world mask to per-entity mask via world_id lookup."""
        entity_mask = wp.empty(self.count, dtype=wp.bool, device=self.device)

        if self._expand_mask_kernel is None:
            @wp.kernel
            def expand_mask(
                world_mask: wp.array(dtype=wp.bool),
                world_ids: wp.array(dtype=int),
                entity_mask: wp.array(dtype=wp.bool),
            ):
                tid = wp.tid()
                entity_mask[tid] = world_mask[world_ids[tid]]

            self._expand_mask_kernel = expand_mask

        wp.launch(
            self._expand_mask_kernel,
            dim=self.count,
            inputs=[world_mask, world_ids, entity_mask],
            device=self.device,
        )
        return entity_mask

    def initialize(self) -> None:
        """Reset all entities (convenience wrapper)."""
        self.reset(world_mask=None)
