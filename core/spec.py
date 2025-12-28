"""Environment observation and action specifications.

Gymnasium-compatible specs inferred at runtime from Warp allocators.
"""

from dataclasses import dataclass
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

def infer_obs_spec(
    obs_allocator,
    config,
    low: float = 0.0,
    high: float = 1.0,
) -> ObservationSpec:
    """Infer ObservationSpec by calling allocator and inspecting the Warp array.

    Args:
        obs_allocator: Callable(config) -> obs_struct with .data attribute
        config: MDP config
        low/high: Bounds (default 0-1 for normalized obs)

    Returns:
        ObservationSpec with shape/dtype extracted from allocated array
    """
    obs = obs_allocator(config)

    # Get the data array (FlatObs.data, ImageObs.data, etc.)
    if hasattr(obs, 'data'):
        arr = obs.data
    else:
        raise ValueError("Obs struct must have .data attribute")

    # Shape: drop batch dimension (first dim is num_worlds)
    full_shape = arr.shape
    shape = tuple(full_shape[1:]) if len(full_shape) > 1 else (full_shape[0],)

    # Convert warp dtype to clean string
    dtype_str = str(arr.dtype)
    # Handle various formats: "warp.float32", "<class 'warp._src.types.float32'>", etc.
    if "float32" in dtype_str:
        dtype = "float32"
    elif "float16" in dtype_str:
        dtype = "float16"
    elif "float64" in dtype_str:
        dtype = "float64"
    elif "int32" in dtype_str:
        dtype = "int32"
    elif "int64" in dtype_str:
        dtype = "int64"
    elif "int8" in dtype_str:
        dtype = "int8"
    elif "int16" in dtype_str:
        dtype = "int16"
    elif "uint8" in dtype_str:
        dtype = "uint8"
    else:
        dtype = dtype_str  # Fallback to raw string

    return ObservationSpec(shape=shape, dtype=dtype, low=low, high=high)


def action_spec(n: int) -> ActionSpec:
    """Create single-head ActionSpec."""
    return ActionSpec(nvec=(n,))


def multi_action_spec(*dims: int) -> ActionSpec:
    """Create multi-head ActionSpec.

    Example: multi_action_spec(4, 8, 8) for direction + grid target
    """
    return ActionSpec(nvec=dims)
