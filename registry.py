"""MDP Registry - Standard experiment configurations.

Register and retrieve complete MDP setups by name. Returns raw Warp MDPs
that can be wrapped as needed by training code.

Usage:
    from registry import make, list_mdps

    # Get MDP spec
    mdp = make("gridworld-maze-v0", num_envs=64)

    # Access components
    state = mdp.init(mdp.config)
    mdp.step(state, action, mdp.config, obs_buf, reward_buf, done_buf, info_buf)

    # List available MDPs
    print(list_mdps())
"""

from typing import Callable, Any, Optional
from dataclasses import dataclass, field

from core.spec import ObsType, ActionSpec, obs_type, action_spec


# =============================================================================
# MDP Spec - what the registry returns
# =============================================================================

@dataclass
class MDPSpec:
    """Complete MDP specification returned by registry.

    Contains everything needed to run or wrap an MDP.

    Rendering:
        - state_renderers: Dict of format -> fn(state, config, *args)
          For rendering ground-truth state (env-level)
        - obs_type.renderers: Dict of format -> fn(obs, config, *args)
          For rendering observations (obs-type-level)
    """
    # MDP functions (from create_mdp_from_module)
    init: Callable
    step: Callable

    # Configuration
    config: Any
    module: Any  # Original module (for State, Info, Config struct access)

    # Environment specs
    num_envs: int
    obs_type: ObsType
    action_spec: ActionSpec
    max_steps: Optional[int] = None

    # State renderers (env-level): format -> fn(state, config, *args)
    state_renderers: dict[str, Callable] = field(default_factory=dict)

    def render_state(self, format: str, state, *args):
        """Render ground-truth state in specified format."""
        if format not in self.state_renderers:
            available = list(self.state_renderers.keys()) or ["none"]
            raise ValueError(f"No '{format}' state renderer. Available: {available}")
        return self.state_renderers[format](state, self.config, *args)

    def render_obs(self, format: str, obs, *args):
        """Render observation in specified format (delegates to obs_type)."""
        return self.obs_type.render(format, obs, self.config, *args)


# =============================================================================
# Registry
# =============================================================================

REGISTRY: dict[str, Callable] = {}


def register(name: str, factory: Callable):
    """Register an MDP factory function.

    Args:
        name: Unique MDP name (e.g., "gridworld-maze-v0")
        factory: Callable(num_envs, **kwargs) -> MDPSpec
    """
    if name in REGISTRY:
        raise ValueError(f"MDP '{name}' already registered")
    REGISTRY[name] = factory


def make(name: str, num_envs: int = 64, **kwargs) -> MDPSpec:
    """Create an MDP by name.

    Args:
        name: Registered MDP name
        num_envs: Number of parallel environments
        **kwargs: Additional arguments passed to factory

    Returns:
        MDPSpec with init/step functions and metadata

    Raises:
        KeyError: If MDP not found
    """
    if name not in REGISTRY:
        available = ", ".join(list_mdps())
        raise KeyError(f"MDP '{name}' not found. Available: {available}")
    return REGISTRY[name](num_envs=num_envs, **kwargs)


def list_mdps() -> list[str]:
    """List all registered MDP names."""
    return list(REGISTRY.keys())


# =============================================================================
# Gridworld MDPs
# =============================================================================

def _make_gridworld(
    num_envs: int,
    level: str,
    max_steps: Optional[int] = None,
) -> MDPSpec:
    """Factory for gridworld MDPs.

    Args:
        num_envs: Number of parallel environments
        level: Level name from gridworld_levels registry
        max_steps: Optional time limit hint for wrappers

    Returns:
        MDPSpec with raw MDP functions
    """
    from envs import gridworld, gridworld_levels
    from core.mdp_core import create_mdp_from_module

    # Get level dimensions
    w, h = gridworld_levels.get_level_dimensions(level)

    # Allocate config
    config = gridworld.Config.allocate(
        num_worlds=num_envs,
        grid_width=w,
        grid_height=h,
    )

    # Apply level to all worlds
    for i in range(num_envs):
        gridworld_levels.apply_level(config, i, level)

    # Create obs type bundle (flat one-hot encoding)
    ot = obs_type(
        name="flat",
        struct=gridworld.FlatObs,
        obs_f=gridworld.obs_flat_f,
        config=config,
        renderers={},  # TODO: add obs renderers
    )

    # Create MDP functions with obs from obs_type
    init_fn, step_fn = create_mdp_from_module(
        gridworld,
        obs_f=ot.obs_f,
        obs_allocator=ot.allocate,
    )

    return MDPSpec(
        init=init_fn,
        step=step_fn,
        config=config,
        module=gridworld,
        num_envs=num_envs,
        obs_type=ot,
        action_spec=action_spec(4),  # NESW
        max_steps=max_steps,
        state_renderers={
            "ascii": gridworld.render,
            "ascii_tiled": gridworld.render_tiled,
        },
    )


# Register gridworld levels as MDPs
register("gridworld-maze-v0", lambda **kw: _make_gridworld(level="maze_simple", max_steps=100, **kw))
register("gridworld-maze-lava-v0", lambda **kw: _make_gridworld(level="maze_lava", max_steps=100, **kw))
register("gridworld-corridor-v0", lambda **kw: _make_gridworld(level="corridor", max_steps=50, **kw))
register("gridworld-empty-v0", lambda **kw: _make_gridworld(level="empty_8x8", max_steps=100, **kw))
register("gridworld-delayed-v0", lambda **kw: _make_gridworld(level="delayed_goal", max_steps=20, **kw))

# Large benchmark levels
register("gridworld-32x32-v0", lambda **kw: _make_gridworld(level="empty_32x32", max_steps=500, **kw))
register("gridworld-64x64-v0", lambda **kw: _make_gridworld(level="empty_64x64", max_steps=1000, **kw))
register("gridworld-128x128-v0", lambda **kw: _make_gridworld(level="empty_128x128", max_steps=2000, **kw))
register("gridworld-256x256-v0", lambda **kw: _make_gridworld(level="empty_256x256", max_steps=4000, **kw))
register("gridworld-512x512-v0", lambda **kw: _make_gridworld(level="empty_512x512", max_steps=8000, **kw))


# =============================================================================
# Pong MDPs (placeholder - implement when ready)
# =============================================================================

# def _make_pong(num_envs: int, **kwargs) -> MDPSpec:
#     from apps.pong import environment as pong_env
#     from core.mdp_core import create_mdp_from_module
#     ...
#
# register("pong-v0", _make_pong)
