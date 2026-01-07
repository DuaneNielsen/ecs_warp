"""Environment observation and action specifications.

Gymnasium-compatible specs inferred at runtime from Warp allocators.
"""

from dataclasses import dataclass, field
from typing import Callable, Any
import math


@dataclass(frozen=True)
class ObservationSpec:
    """Observation space specification (Gymnasium Box-compatible).

    Attributes:
        shape: Observation dimensions (excluding batch dim)
        dtype: Data type string ("float32", "int32", etc.)
        low: Lower bound (scalar, applies to all elements)
        high: Upper bound (scalar, applies to all elements)
    """
    shape: tuple[int, ...]
    dtype: str = "float32"
    low: float = 0.0
    high: float = 1.0

    @property
    def size(self) -> int:
        """Total number of elements (flattened)."""
        return math.prod(self.shape)


@dataclass(frozen=True)
class ActionSpec:
    """Action space specification (Gymnasium MultiDiscrete-compatible).

    Supports single discrete actions or multi-head composite actions.

    Attributes:
        nvec: Tuple of action counts per head.
              Single discrete: (4,) means 4 actions
              Multi-head: (4, 8, 8) means 3 heads with 4, 8, 8 actions

    Examples:
        ActionSpec(nvec=(4,))        # NESW directions
        ActionSpec(nvec=(64,))       # 8x8 grid positions (flattened)
        ActionSpec(nvec=(8, 8))      # Grid x, y as separate heads
        ActionSpec(nvec=(4, 8, 8))   # Direction + target grid
    """
    nvec: tuple[int, ...]

    @property
    def n(self) -> int:
        """Total action count (product of all heads)."""
        return math.prod(self.nvec)

    @property
    def num_heads(self) -> int:
        """Number of action heads."""
        return len(self.nvec)

    @property
    def is_multi(self) -> bool:
        """True if multiple action heads."""
        return len(self.nvec) > 1


# --- Introspection helpers ---

def _parse_warp_dtype(dtype) -> str:
    """Convert warp dtype to clean string."""
    dtype_str = str(dtype)
    # Handle various formats: "warp.float32", "<class 'warp._src.types.float32'>", etc.
    for known in ["float32", "float16", "float64", "int32", "int64", "int8", "int16", "uint8"]:
        if known in dtype_str:
            return known
    return dtype_str  # Fallback to raw string


def _spec_from_array(arr, low: float = 0.0, high: float = 1.0) -> ObservationSpec:
    """Create ObservationSpec from a wp.array."""
    # Shape: drop batch dimension (first dim is num_worlds)
    full_shape = arr.shape
    shape = tuple(full_shape[1:]) if len(full_shape) > 1 else (full_shape[0],)
    dtype = _parse_warp_dtype(arr.dtype)
    return ObservationSpec(shape=shape, dtype=dtype, low=low, high=high)


def _is_warp_array(obj) -> bool:
    """Check if object is a warp array."""
    return hasattr(obj, 'shape') and hasattr(obj, 'dtype') and hasattr(obj, 'numpy')


def infer_obs_spec(
    obs_allocator,
    config,
    low: float = 0.0,
    high: float = 1.0,
) -> ObservationSpec | dict[str, ObservationSpec]:
    """Infer ObservationSpec by calling allocator and inspecting the result.

    Supports two patterns:
    1. Simple obs: allocator returns wp.array directly
       -> Returns ObservationSpec

    2. Composite obs: allocator returns wp.struct with array fields (depth 1)
       -> Returns dict mapping field names to ObservationSpec

    Args:
        obs_allocator: Callable(config) -> wp.array or wp.struct
        config: MDP config
        low/high: Bounds (default 0-1 for normalized obs)

    Returns:
        ObservationSpec for simple obs, or dict[str, ObservationSpec] for composite
    """
    obs = obs_allocator(config)

    # Case 1: Direct wp.array
    if _is_warp_array(obs):
        return _spec_from_array(obs, low, high)

    # Case 2: wp.struct - discover array fields (depth 1 only)
    # Get field names from the struct's class annotations
    struct_class = getattr(obs, '_cls', None) or obs.__class__
    if hasattr(struct_class, '__annotations__'):
        specs = {}
        for field_name in struct_class.__annotations__:
            field_val = getattr(obs, field_name, None)
            if _is_warp_array(field_val):
                specs[field_name] = _spec_from_array(field_val, low, high)
        if specs:
            return specs

    raise ValueError(
        f"Cannot infer obs spec: expected wp.array or wp.struct with array fields, "
        f"got {type(obs).__name__}"
    )


def action_spec(n: int) -> ActionSpec:
    """Create single-head ActionSpec."""
    return ActionSpec(nvec=(n,))


def multi_action_spec(*dims: int) -> ActionSpec:
    """Create multi-head ActionSpec.

    Example: multi_action_spec(4, 8, 8) for direction + grid target
    """
    return ActionSpec(nvec=dims)


# --- Observation Type Bundle ---

# Type alias for observation spec (simple or composite)
ObsSpec = ObservationSpec | dict[str, ObservationSpec]


@dataclass
class ObsType:
    """Bundle observation type with its functions and renderers.

    Couples the observation allocator, obs_f, and renderers together
    so they travel as a unit when swapping observation representations.

    Supports two patterns:
    1. Simple obs: allocate returns wp.array directly
    2. Composite obs: allocate returns wp.struct with array fields

    Define in module's OBS_TYPES dict without spec (spec=None), then call
    bind(config) to create a fully-specified instance for use.

    Attributes:
        name: Short identifier ("flat", "image", "coords")
        allocate: (config) -> wp.array or wp.struct
        obs_f: (state, obs, config) -> fills obs from state
        spec: ObservationSpec or dict[str, ObservationSpec] (None until bind())
        renderers: Dict of format -> render function
    """
    name: str
    allocate: Callable
    obs_f: Callable
    spec: ObsSpec = None
    renderers: dict[str, Callable] = field(default_factory=dict)

    def bind(self, config, low: float = 0.0, high: float = 1.0) -> 'ObsType':
        """Create a new ObsType with spec inferred from config.

        If spec is already set, returns self (no inference needed).

        Args:
            config: MDP config for inferring observation spec
            low/high: Bounds for ObservationSpec

        Returns:
            New ObsType with spec populated, or self if spec already set
        """
        if self.spec is not None:
            return self

        return ObsType(
            name=self.name,
            allocate=self.allocate,
            obs_f=self.obs_f,
            spec=infer_obs_spec(self.allocate, config, low=low, high=high),
            renderers=self.renderers,
        )

    @property
    def is_composite(self) -> bool:
        """True if spec is composite (dict of specs)."""
        return isinstance(self.spec, dict)

    def render(self, format: str, obs, config, *args):
        """Render observation in specified format."""
        if format not in self.renderers:
            available = list(self.renderers.keys()) or ["none"]
            raise ValueError(f"No '{format}' renderer for {self.name}. Available: {available}")
        return self.renderers[format](obs, config, *args)

    def has_renderer(self, format: str) -> bool:
        """Check if format is supported."""
        return format in self.renderers
