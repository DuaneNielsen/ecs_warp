"""
ECS Core v2 - Functions-first design

Design principles:
1. Worlds are the parallelism unit (the "mega" dimension)
2. Systems are pure functions (values in, values out)
3. Phases group fusable systems (self-entity only)
4. Interactions handle cross-entity ops (sync boundaries)
5. Only use classes where state must be held

Hierarchy:
    World (class - holds state)
        └── ArchetypeStorage (class - holds arrays)

    @system (decorator - creates wp.func)
    phase() (function - groups systems)
    interaction() (function - multi-pass pipeline)
    schedule (list of callables)
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Callable, Tuple, Union
import warp as wp


# =============================================================================
# Data Structures
# =============================================================================

@dataclass(frozen=True)
class ComponentType:
    """Component metadata."""
    name: str
    dtype: type


@dataclass(frozen=True)
class Archetype:
    """Entity type definition."""
    name: str
    components: Tuple[ComponentType, ...]

    def __init__(self, name: str, components: List[ComponentType]):
        object.__setattr__(self, 'name', name)
        object.__setattr__(self, 'components', tuple(components))

    @property
    def signature(self) -> Dict[str, type]:
        return {c.name: c.dtype for c in self.components}

    def has(self, *component_names: str) -> bool:
        sig = self.signature
        return all(name in sig for name in component_names)


# =============================================================================
# Storage (Class - holds GPU state)
# =============================================================================

class ArchetypeStorage:
    """
    SoA storage for entities of an archetype.

    This is a class because it holds GPU array state.
    """

    def __init__(self, archetype: Archetype, count: int, device: str):
        self.archetype = archetype
        self.count = count
        self.device = device

        # Allocate arrays
        self._arrays: Dict[str, wp.array] = {}
        for comp in archetype.components:
            warp_dtype = self._to_warp_dtype(comp.dtype)
            self._arrays[comp.name] = wp.zeros(count, dtype=warp_dtype, device=device)

    def _to_warp_dtype(self, dtype):
        """Convert Python type to Warp dtype."""
        if dtype == float:
            return wp.float32
        elif dtype == int:
            return wp.int32
        elif hasattr(wp, dtype.__name__ if hasattr(dtype, '__name__') else ''):
            return dtype
        return dtype

    def __getitem__(self, name: str) -> wp.array:
        """Get component array by name."""
        return self._arrays[name]

    def __setitem__(self, name: str, value: wp.array):
        """Set component array."""
        self._arrays[name] = value

    def arrays(self, *names: str) -> List[wp.array]:
        """Get multiple arrays in order."""
        return [self._arrays[name] for name in names]


# =============================================================================
# World (Class - holds all simulation state)
# =============================================================================

class World:
    """
    Container for simulation state.

    This is a class because it holds:
    - Archetype storages (GPU arrays)
    - Scratch buffers for interactions
    - Configuration
    """

    def __init__(self, num_worlds: int, device: str = "cuda"):
        self.num_worlds = num_worlds
        self.device = device
        self._archetypes: Dict[str, ArchetypeStorage] = {}
        self._scratch: Dict[str, wp.array] = {}
        self._transforms: Optional[wp.array] = None

    def register(self, archetype: Archetype, count: int) -> ArchetypeStorage:
        """Register an archetype and allocate storage."""
        storage = ArchetypeStorage(archetype, count, self.device)
        self._archetypes[archetype.name] = storage
        return storage

    def storage(self, name: str) -> ArchetypeStorage:
        """Get storage by archetype name."""
        return self._archetypes[name]

    def scratch(self, name: str, count: int, dtype) -> wp.array:
        """Get or create a scratch buffer."""
        key = f"{name}_{count}_{dtype}"
        if key not in self._scratch:
            self._scratch[key] = wp.zeros(count, dtype=dtype, device=self.device)
        return self._scratch[key]

    def allocate_transforms(self, count: int) -> wp.array:
        """Allocate transform buffer for rendering."""
        self._transforms = wp.zeros(count, dtype=wp.transform, device=self.device)
        return self._transforms

    @property
    def transforms(self) -> Optional[wp.array]:
        return self._transforms

    def launch(self, kernel, dim: int, inputs: List[Any]):
        """Launch a kernel."""
        wp.launch(kernel, dim=dim, inputs=inputs, device=self.device)

    def step(self, schedule: List[Callable], dt: float):
        """Execute a schedule of phases."""
        for phase_fn in schedule:
            phase_fn(self, dt)


# =============================================================================
# System Decorator (Function - no state)
# =============================================================================

def system(archetype: Archetype, returns: Union[str, List[str]]):
    """
    Decorator for pure entity transformation functions.

    Systems:
    - Receive component VALUES (not arrays)
    - Return new values for specified components
    - Cannot access other entities (self-only)
    - Are compiled as @wp.func for use in kernels

    Usage:
        @system(BALL, returns=["pos_x", "pos_y"])
        def integrate(pos_x, pos_y, vel_x, vel_y, dt):
            return pos_x + vel_x * dt, pos_y + vel_y * dt
    """
    # Normalize returns
    returns_list = [returns] if isinstance(returns, str) else list(returns)

    def decorator(fn):
        # Validate returns against archetype
        for comp in returns_list:
            if comp not in archetype.signature:
                raise TypeError(
                    f"System '{fn.__name__}': return component '{comp}' "
                    f"not in archetype '{archetype.name}'"
                )

        # Compile as wp.func
        warp_fn = wp.func(fn)

        # Attach metadata
        warp_fn._ecs_system = True
        warp_fn._ecs_archetype = archetype
        warp_fn._ecs_returns = tuple(returns_list)

        return warp_fn

    return decorator


# =============================================================================
# Phase Helper (Function - creates kernel launcher)
# =============================================================================

def create_phase(
    name: str,
    kernel,
    archetype: Archetype,
    get_inputs: Callable[['World', float], Tuple[int, List[Any]]]
) -> Callable[['World', float], None]:
    """
    Create a phase function that launches a kernel.

    Args:
        name: Phase name for debugging
        kernel: The @wp.kernel to launch
        archetype: Primary archetype (determines dim)
        get_inputs: Function (world, dt) -> (dim, inputs_list)

    Returns:
        Callable that executes this phase
    """
    def execute(world: World, dt: float):
        dim, inputs = get_inputs(world, dt)
        world.launch(kernel, dim, inputs)

    execute.__name__ = name
    return execute


# =============================================================================
# Interaction Helpers (Functions for collision pipeline)
# =============================================================================

def create_contact_buffers(world: World, max_contacts: int) -> Dict[str, wp.array]:
    """Create scratch buffers for collision detection."""
    return {
        'entity_a': world.scratch('contact_a', max_contacts, wp.int32),
        'entity_b': world.scratch('contact_b', max_contacts, wp.int32),
        'normal_x': world.scratch('contact_nx', max_contacts, wp.float32),
        'normal_y': world.scratch('contact_ny', max_contacts, wp.float32),
        'penetration': world.scratch('contact_pen', max_contacts, wp.float32),
        'count': world.scratch('contact_count', 1, wp.int32),
    }


def reset_contact_count(world: World):
    """Reset contact counter to zero."""
    count_buf = world.scratch('contact_count', 1, wp.int32)
    count_buf.zero_()


# =============================================================================
# Coordinate Transform Helpers
# =============================================================================

@wp.func
def physics_to_render(
    px: float, py: float,
    phys_min_x: float, phys_max_x: float,
    phys_min_y: float, phys_max_y: float,
    render_min_x: float, render_max_x: float,
    render_min_y: float, render_max_y: float,
) -> wp.vec2:
    """Transform from physics coords to render coords."""
    # Normalize to [0, 1]
    nx = (px - phys_min_x) / (phys_max_x - phys_min_x)
    ny = (py - phys_min_y) / (phys_max_y - phys_min_y)
    # Scale to render
    rx = nx * (render_max_x - render_min_x) + render_min_x
    ry = ny * (render_max_y - render_min_y) + render_min_y
    return wp.vec2(rx, ry)


@wp.func
def make_transform(x: float, y: float, z: float) -> wp.transform:
    """Create transform from position."""
    return wp.transform(
        wp.vec3(x, y, z),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )
