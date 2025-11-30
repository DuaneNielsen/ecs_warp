"""
Generic World Container

A World is the top-level container for an ECS simulation.
It holds archetypes, shared resources, and coordinates systems.

Key Patterns:
    - step(dt): Execute one physics frame (all systems)
    - reset(world_mask): Reset entities based on per-world mask
    - initialize(): One-time setup after all entities are created

Reset Pattern:
    Entities can register reset kernels via ArchetypeStorage.register_reset().
    When World.reset(mask) is called:
    1. Resource storages with reset kernels are reset first (world-level data)
    2. Entity archetypes are reset (with mask expansion from world->entity)
    3. Optional visual update hooks are called (for renderer integration)
"""

from typing import Dict, List, Any, Optional, Callable
import numpy as np
import warp as wp

from .component import ComponentType, ComponentStorage
from .archetype import Archetype, ArchetypeStorage, ArchetypeRegistry
from .system import System, SystemGroup


# Type alias for visual update hooks
VisualUpdateHook = Callable[[wp.array], None]  # Takes world_mask


class World:
    """
    Top-level container for an ECS simulation.

    Holds:
    - Entity archetypes and their storage
    - Shared resources (e.g., world-level data, buffers)
    - System group for execution
    - Reset infrastructure for RL-style episode resets

    Example:
        world = World(device="cuda", num_worlds=64)

        # Register archetypes
        world.register_archetype(BALL, capacity=1000)
        world.register_archetype(WALL, capacity=100)

        # Add shared resources
        world.add_resource("gravity", wp.array([0, -9.8], dtype=float))

        # Register reset kernels for domain randomization
        balls = world.get_archetype("ball")
        balls.register_reset(reset_balls_kernel, lambda: [seed, ...], balls_per_world=32)

        # Add systems
        world.add_system(PhysicsSystem())
        world.add_system(CollisionSystem())

        # Game loop with staggered resets
        while running:
            world.step(dt)
            if episode_done:
                world.reset(done_mask)  # Reset only finished environments
    """

    def __init__(self, device: str = "cuda", num_worlds: int = 1):
        """
        Initialize the world.

        Args:
            device: GPU device ("cuda" or "cpu")
            num_worlds: Number of parallel environments (for RL). Used for mask expansion.
        """
        self.device = device
        self.num_worlds = num_worlds

        # Entity storage
        self._archetypes = ArchetypeRegistry(device)

        # Shared resources (world-level data, not per-entity)
        self._resources: Dict[str, Any] = {}
        self._resource_storage: Dict[str, ComponentStorage] = {}

        # Resource storage reset info: {name: (kernel, inputs_fn)}
        self._resource_reset_info: Dict[str, tuple] = {}

        # Systems
        self._systems = SystemGroup()

        # Transform buffer for rendering (optional)
        self._transforms: Optional[wp.array] = None

        # Visual update hooks (called after reset for renderer integration)
        self._visual_hooks: List[VisualUpdateHook] = []

        # Mask expansion kernel (cached after first use)
        self._expand_mask_kernel = None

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

    def register_resource_reset(
        self,
        name: str,
        kernel,
        inputs_fn: Callable[[], List[Any]],
    ) -> None:
        """
        Register a reset kernel for a resource storage.

        The kernel receives (mask, *inputs) where mask is the per-world mask.
        Resource resets run BEFORE archetype resets (world data before entities).

        Args:
            name: Name of the resource storage
            kernel: Warp kernel with signature (mask, *inputs)
            inputs_fn: Callable returning list of kernel inputs (excluding mask)

        Example:
            world.register_resource_reset(
                "world_data",
                reset_world_data_kernel,
                lambda: [seed, tile_width, ..., world_data["world_half_w"], ...]
            )
        """
        if name not in self._resource_storage:
            raise KeyError(f"Resource storage '{name}' not registered")
        self._resource_reset_info[name] = (kernel, inputs_fn)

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
    # Reset (RL Episode Reset)
    # =========================================================================

    def add_visual_hook(self, hook: VisualUpdateHook) -> None:
        """
        Register a visual update hook, called after reset.

        Visual hooks update renderer geometry (meshes, VBOs) after physics state
        changes. They receive the world_mask so they can update only affected visuals.

        Example:
            def update_wall_meshes(world_mask):
                for wall in walls:
                    if mask[wall.world_id]:
                        renderer.update_shape_vertices(...)

            world.add_visual_hook(update_wall_meshes)
        """
        self._visual_hooks.append(hook)

    def reset(self, world_mask: wp.array = None) -> None:
        """
        Reset entities in specified worlds (or all if mask is None).

        Reset sequence:
        1. Resource storages are reset first (world-level data like box sizes)
        2. Archetypes are reset with expanded entity masks
        3. Visual hooks are called for renderer updates

        Args:
            world_mask: Boolean array of shape (num_worlds,).
                        True = reset that world. None = reset all.

        Example:
            # Reset all worlds
            world.reset()

            # Reset only finished episodes
            done = wp.array([True, False, True, False, ...], dtype=wp.bool)
            world.reset(done)
        """
        # Default: reset all worlds
        if world_mask is None:
            world_mask = wp.ones(self.num_worlds, dtype=wp.bool, device=self.device)

        # Step 1: Reset resource storages (world-level data)
        for name, (kernel, inputs_fn) in self._resource_reset_info.items():
            storage = self._resource_storage[name]
            inputs = inputs_fn()
            wp.launch(
                kernel,
                dim=storage.count,
                inputs=[world_mask] + inputs,
                device=self.device,
            )

        # Step 2: Reset archetypes (entities)
        for name, storage in self._archetypes.all().items():
            if storage._reset_kernel is not None:
                storage.reset(world_mask)

        # Step 3: Call visual update hooks
        for hook in self._visual_hooks:
            hook(world_mask)

    def expand_world_mask(
        self,
        world_mask: wp.array,
        entity_count: int,
        entities_per_world: int,
    ) -> wp.array:
        """
        Expand a per-world mask to a per-entity mask.

        Useful for archetypes that need to convert world_mask to entity_mask.

        Args:
            world_mask: Boolean array of shape (num_worlds,)
            entity_count: Total number of entities
            entities_per_world: Entities per world (must be constant)

        Returns:
            Boolean array of shape (entity_count,)
        """
        entity_mask = wp.empty(entity_count, dtype=wp.bool, device=self.device)

        # Use cached kernel
        if self._expand_mask_kernel is None:
            @wp.kernel
            def expand_mask(
                world_mask: wp.array(dtype=wp.bool),
                entities_per_world: int,
                entity_mask: wp.array(dtype=wp.bool),
            ):
                tid = wp.tid()
                wid = tid // entities_per_world
                entity_mask[tid] = world_mask[wid]

            self._expand_mask_kernel = expand_mask

        wp.launch(
            self._expand_mask_kernel,
            dim=entity_count,
            inputs=[world_mask, entities_per_world, entity_mask],
            device=self.device,
        )
        return entity_mask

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
