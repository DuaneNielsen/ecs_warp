"""
World - Container for ECS Simulation State

A World holds archetypes (entity storage) and shared resources.
Subclasses implement step() with megakernels.

Design:
    - Archetypes: Named collections of entity component arrays
    - Resources: Shared data (world-level, not per-entity)
    - Reset: Coordinated reset of archetypes and resources
    - No System management: Megakernels are defined in subclasses

Vectorized Environments:
    World supports multiple parallel environments ("worlds") sharing a single
    mega-state. Each entity has a world_id component indicating which world
    it belongs to. This enables:

    - Efficient batched simulation on GPU
    - Independent reset of worlds via mask expansion
    - Auto-reset integration with Environment class

    When a world terminates (done=True), only that world's entities are reset
    while others continue. The Environment class handles capturing terminal
    observations before reset to preserve S A S' triples for RL training.

Usage:
    class BouncingBalls(World):
        def __init__(self, config):
            super().__init__(num_worlds=config.num_worlds)

            # Register archetypes
            self.balls = self.register_archetype(BALL_ARCHETYPE, count=total_balls)
            self.walls = self.register_archetype(WALL_ARCHETYPE, count=total_walls)

            # Add shared resources
            self.add_resource("gravity", config.gravity)

            # Register reset kernels (world_id enables per-world reset)
            self.balls.register_reset(
                reset_balls_kernel,
                lambda: [...],
                world_id_component="world_id"
            )

        def step(self, dt: float) -> None:
            # Launch megakernels
            wp.launch(physics_megakernel, dim=self.balls.count, inputs=[...])
            wp.launch(collision_megakernel, dim=self.balls.count, inputs=[...])
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Callable
import warp as wp

from .archetype import Archetype, ArchetypeStorage


# Type alias for visual hooks
VisualUpdateHook = Callable[[wp.array], None]


class World(ABC):
    """
    Abstract base class for ECS simulations.

    Manages:
        - Archetypes (entity storage)
        - Resources (shared data)
        - Reset coordination

    Subclasses must implement:
        - step(dt): Advance simulation by dt seconds
    """

    def __init__(self, num_worlds: int = 1, device: str = "cuda"):
        """
        Initialize world.

        Args:
            num_worlds: Number of parallel environments (for vectorized RL)
            device: GPU device ("cuda" or "cpu")
        """
        self.num_worlds = num_worlds
        self.device = device

        # Archetype storage
        self._archetypes: Dict[str, ArchetypeStorage] = {}

        # Shared resources
        self._resources: Dict[str, Any] = {}

        # Reset hooks for resources
        self._resource_reset_info: Dict[str, tuple] = {}

        # Visual update hooks (called after reset)
        self._visual_hooks: List[VisualUpdateHook] = []

        # Transform buffer for rendering
        self._transforms: Optional[wp.array] = None

        # Mask expansion kernel (cached)
        self._expand_mask_kernel: Optional[Any] = None

    # =========================================================================
    # Archetype Management
    # =========================================================================

    def register_archetype(
        self,
        archetype: Archetype,
        count: int,
    ) -> ArchetypeStorage:
        """
        Register an archetype and allocate storage.

        Args:
            archetype: Archetype definition
            count: Number of entities

        Returns:
            ArchetypeStorage for direct array access
        """
        if archetype.name in self._archetypes:
            return self._archetypes[archetype.name]

        storage = ArchetypeStorage(archetype, count, self.device)
        self._archetypes[archetype.name] = storage
        return storage

    def get_archetype(self, name: str) -> ArchetypeStorage:
        """Get archetype storage by name."""
        if name not in self._archetypes:
            raise KeyError(f"Archetype '{name}' not registered")
        return self._archetypes[name]

    def query(self, *component_names: str) -> List[ArchetypeStorage]:
        """Find all archetypes with specified components."""
        results = []
        for storage in self._archetypes.values():
            if storage.archetype.has(*component_names):
                results.append(storage)
        return results

    @property
    def archetypes(self) -> Dict[str, ArchetypeStorage]:
        """All registered archetypes."""
        return self._archetypes

    # =========================================================================
    # Resource Management
    # =========================================================================

    def add_resource(self, name: str, value: Any) -> None:
        """Add a shared resource."""
        self._resources[name] = value

    def get_resource(self, name: str) -> Any:
        """Get a shared resource."""
        if name not in self._resources:
            raise KeyError(f"Resource '{name}' not found")
        return self._resources[name]

    def has_resource(self, name: str) -> bool:
        """Check if resource exists."""
        return name in self._resources

    def register_resource_reset(
        self,
        name: str,
        kernel: Any,
        inputs_fn: Callable[[], List[Any]],
    ) -> None:
        """
        Register reset kernel for a resource.

        Resource resets run BEFORE archetype resets.
        """
        self._resource_reset_info[name] = (kernel, inputs_fn)

    # =========================================================================
    # Simulation
    # =========================================================================

    @abstractmethod
    def step(self, dt: float) -> None:
        """
        Advance simulation by dt seconds.

        Subclasses implement this with megakernel launches.

        Example:
            def step(self, dt: float) -> None:
                self.launch(physics_kernel, self.balls.count, [
                    *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y"),
                    self.config.gravity, dt,
                ])
        """
        pass

    def launch(
        self,
        kernel,
        dim: int,
        inputs: List[Any],
    ) -> None:
        """
        Launch a kernel (convenience wrapper).

        Saves typing device=self.device on every launch.

        Args:
            kernel: Warp kernel to launch
            dim: Number of threads
            inputs: Kernel inputs (use storage.inputs() for arrays)

        Example:
            self.launch(physics_kernel, self.balls.count, [
                *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y"),
                gravity, dt,
            ])
        """
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device)

    def initialize(self) -> None:
        """
        Initialize all entities.

        Called once after setup to run all reset kernels.
        """
        self.reset(world_mask=None)

    # =========================================================================
    # Reset
    # =========================================================================

    def add_visual_hook(self, hook: VisualUpdateHook) -> None:
        """Register a visual update hook (called after reset)."""
        self._visual_hooks.append(hook)

    def reset(self, world_mask: Optional[wp.array] = None) -> None:
        """
        Reset entities in specified worlds.

        In vectorized environments, this is called by Environment._auto_reset_step()
        with the done mask to reset only the worlds that terminated. This enables
        continuous operation where worlds reset independently.

        Reset sequence:
            1. Resource resets (world-level data)
            2. Archetype resets (entities)
            3. Visual hooks (renderer updates)

        Args:
            world_mask: Boolean mask of shape (num_worlds,).
                        True = reset that world. None = reset all.

        Auto-Reset Integration:
            The Environment class handles auto-reset by:
            1. Capturing terminal observations (S') before calling reset
            2. Calling reset(done_mask) to reset only done worlds
            3. Gathering new observations (initial state for reset worlds)

            This preserves S A S' triples for RL training.
        """
        if world_mask is None:
            world_mask = wp.ones(self.num_worlds, dtype=wp.bool, device=self.device)

        # 1. Reset resources
        for name, (kernel, inputs_fn) in self._resource_reset_info.items():
            inputs = inputs_fn()
            wp.launch(
                kernel,
                dim=self.num_worlds,
                inputs=[world_mask] + inputs,
                device=self.device,
            )

        # 2. Reset archetypes
        for storage in self._archetypes.values():
            if storage._reset_kernel is not None:
                storage.reset(world_mask)

        # 3. Call visual hooks
        for hook in self._visual_hooks:
            hook(world_mask)

    def expand_world_mask(
        self,
        world_mask: wp.array,
        world_ids: wp.array,
    ) -> wp.array:
        """
        Expand per-world mask to per-entity mask.

        Useful for custom operations that need entity-level masking.

        Args:
            world_mask: Boolean mask of shape (num_worlds,)
            world_ids: Entity world assignments of shape (entity_count,)

        Returns:
            Boolean mask of shape (entity_count,)
        """
        entity_count = world_ids.shape[0]
        entity_mask = wp.empty(entity_count, dtype=wp.bool, device=self.device)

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
            dim=entity_count,
            inputs=[world_mask, world_ids, entity_mask],
            device=self.device,
        )
        return entity_mask

    # =========================================================================
    # Rendering Support
    # =========================================================================

    def allocate_transforms(self, count: int) -> wp.array:
        """Allocate transform buffer for rendering."""
        self._transforms = wp.zeros(count, dtype=wp.transform, device=self.device)
        return self._transforms

    @property
    def transforms(self) -> Optional[wp.array]:
        """Get transform buffer."""
        return self._transforms

    # =========================================================================
    # Cleanup
    # =========================================================================

    def cleanup(self) -> None:
        """Cleanup resources."""
        pass
