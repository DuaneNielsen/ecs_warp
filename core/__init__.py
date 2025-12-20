"""
ECS Core Framework - SoA Megakernel Architecture

GPU-accelerated ECS using Structure of Arrays (SoA) and fused megakernels.

Key Concepts:
    - ComponentType: Metadata for GPU arrays
    - Archetype: Named set of component types
    - ArchetypeStorage: SoA container for entity data
    - World: Abstract base for simulations (subclass implements step())
    - Environment: RL wrapper with reset/step/render

System Pattern:
    Systems are @wp.func functions inlined into megakernels.
    See core/system.py for the pattern documentation.

Usage:
    from core import ComponentType, Archetype, ArchetypeStorage, World
    from core import Environment, ObservationSpec, Observation
    from core import AssetLibrary

    # Define components
    POS_X = ComponentType("pos_x", float)
    VEL_X = ComponentType("vel_x", float)

    # Define archetype
    BALL = Archetype("ball", [POS_X, VEL_X, ...])

    # Create world subclass
    class MySimulation(World):
        def __init__(self, config):
            super().__init__(num_worlds=config.num_worlds)
            self.balls = self.register_archetype(BALL, count=1000)

        def step(self, dt):
            wp.launch(physics_megakernel, ...)
"""

from .component import ComponentType
from .archetype import Archetype, ArchetypeStorage
from .system import (
    system,
    megakernel,
    get_system_info,
    get_megakernel_info,
    is_system,
    is_megakernel,
)
from .world import World, VisualUpdateHook, BoundKernel
from .asset import (
    AssetType,
    Asset,
    SphereAsset,
    BoxAsset,
    PlaneAsset,
    SpriteAsset,
    MeshAsset,
    AssetLibrary,
)
from .environment import Environment, ObservationSpec, Observation, StepResult
from .coords import (
    CoordinateSpace,
    CoordinateMapper,
    physics_to_render_2d,
    physics_to_transform,
    scale_physics_to_render,
)
from .mdp_core import (
    create_mdp,
    create_mdp_from_module,
    extend_struct,
    copy_state_fields,
    add_clone_method,
    get_spec,
)
from .mdp_wrappers import (
    time_limit,
)

__all__ = [
    # Components
    "ComponentType",
    # Archetypes
    "Archetype",
    "ArchetypeStorage",
    # Systems
    "system",
    "megakernel",
    "get_system_info",
    "get_megakernel_info",
    "is_system",
    "is_megakernel",
    # World
    "World",
    "VisualUpdateHook",
    "BoundKernel",
    # Environment (RL interface)
    "Environment",
    "ObservationSpec",
    "Observation",
    "StepResult",
    # Assets
    "AssetType",
    "Asset",
    "SphereAsset",
    "BoxAsset",
    "PlaneAsset",
    "SpriteAsset",
    "MeshAsset",
    "AssetLibrary",
    # Coordinate Systems
    "CoordinateSpace",
    "CoordinateMapper",
    "physics_to_render_2d",
    "physics_to_transform",
    "scale_physics_to_render",
    # MDP Core
    "create_mdp",
    "create_mdp_from_module",
    "extend_struct",
    "copy_state_fields",
    "add_clone_method",
    "get_spec",
    # MDP Wrappers
    "time_limit",
]
