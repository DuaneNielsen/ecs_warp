"""MDP Registry - Standard experiment configurations.

Register and retrieve complete MDP setups by name. Returns raw Warp MDPs
that can be wrapped as needed by training code.

Usage:
    from registry import make, list_mdps, list_obs_types

    # Get MDP spec with default obs type
    mdp = make("gridworld-maze-v0", num_envs=64)

    # Get MDP spec with specific obs type
    mdp = make("gridworld-maze-v0", num_envs=64, obs_type="image")

    # Query available obs types
    print(list_obs_types("gridworld-maze-v0"))  # ["flat", "image", "coords"]

    # Access components
    state, config, obs, *_ = mdp.init(mdp.config)
    mdp.step(state, action, config, obs, ...)

    # List available MDPs
    print(list_mdps())
"""

from typing import Callable, Any, Optional
from dataclasses import dataclass, field

from core.spec import ObsType, ActionSpec, action_spec


# =============================================================================
# MDP Spec - what the registry returns
# =============================================================================

@dataclass
class MDPSpec:
    """Complete MDP specification returned by registry.

    Contains everything needed to run or wrap an MDP.

    Rendering:
        - renderer_factories: Dict of format -> fn(config, **kwargs) -> Renderer
          Factory functions that create stateful renderer objects
        - Renderers implement render(state, config) method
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

    # Available obs types (for querying)
    available_obs_types: list[str] = field(default_factory=list)

    # Renderer classes: format -> Renderer class (must accept config as first arg)
    renderer_classes: dict[str, type] = field(default_factory=dict)

    def create_renderer(self, format: str, **kwargs):
        """Create a renderer for the specified format.

        Args:
            format: Renderer format (e.g., 'ascii', 'gpu')
            **kwargs: Additional arguments passed to renderer constructor

        Returns:
            Renderer object with render(state, config) method
        """
        if format not in self.renderer_classes:
            available = list(self.renderer_classes.keys()) or ["none"]
            raise ValueError(f"No '{format}' renderer. Available: {available}")
        return self.renderer_classes[format](self.config, **kwargs)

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


def make(name: str, num_envs: int = 64, obs_type: str = None, **kwargs) -> MDPSpec:
    """Create an MDP by name.

    Args:
        name: Registered MDP name
        num_envs: Number of parallel environments
        obs_type: Observation type name (default: module's DEFAULT_OBS_TYPE)
        **kwargs: Additional arguments passed to factory

    Returns:
        MDPSpec with init/step functions and metadata

    Raises:
        KeyError: If MDP not found
        ValueError: If obs_type not available
    """
    if name not in REGISTRY:
        available = ", ".join(list_mdps())
        raise KeyError(f"MDP '{name}' not found. Available: {available}")
    return REGISTRY[name](num_envs=num_envs, obs_type=obs_type, **kwargs)


def list_mdps() -> list[str]:
    """List all registered MDP names."""
    return list(REGISTRY.keys())


def list_obs_types(name: str) -> list[str]:
    """List available observation types for an MDP.

    Args:
        name: Registered MDP name

    Returns:
        List of obs type names (e.g., ["flat", "image", "coords"])
    """
    if name not in REGISTRY:
        available = ", ".join(list_mdps())
        raise KeyError(f"MDP '{name}' not found. Available: {available}")

    # Get the module from registry metadata
    meta = REGISTRY_META.get(name)
    if meta and 'obs_types' in meta:
        return meta['obs_types']
    return []


def get_obs_specs(name: str, num_envs: int = 1) -> dict[str, 'ObservationSpec']:
    """Get observation specs for all obs types of an MDP.

    Args:
        name: Registered MDP name
        num_envs: Number of envs (needed for spec inference)

    Returns:
        Dict of obs_type_name -> ObservationSpec
    """
    if name not in REGISTRY:
        available = ", ".join(list_mdps())
        raise KeyError(f"MDP '{name}' not found. Available: {available}")

    meta = REGISTRY_META.get(name)
    if not meta:
        return {}

    # Get module and config factory
    module = meta.get('module_getter')()
    config = meta.get('config_factory')(num_envs)

    # Build specs for each obs type
    specs = {}
    for obs_name in meta.get('obs_types', []):
        ot = module.OBS_TYPES[obs_name].bind(config)
        specs[obs_name] = ot.spec

    return specs


# Metadata storage for query functions
REGISTRY_META: dict[str, dict] = {}


# =============================================================================
# Gridworld MDPs
# =============================================================================

def _make_gridworld_config(num_envs: int, level: str):
    """Create gridworld config for a level."""
    from envs import gridworld, gridworld_levels

    w, h = gridworld_levels.get_level_dimensions(level)
    config = gridworld.Config.allocate(
        num_worlds=num_envs,
        grid_width=w,
        grid_height=h,
    )
    for i in range(num_envs):
        gridworld_levels.apply_level(config, i, level)
    return config


def _make_gridworld(
    num_envs: int,
    level: str,
    obs_type: str = None,
    max_steps: Optional[int] = None,
    reward_f=None,
) -> MDPSpec:
    """Factory for gridworld MDPs.

    Args:
        num_envs: Number of parallel environments
        level: Level name from gridworld_levels registry
        obs_type: Observation type name (default: module's DEFAULT_OBS_TYPE)
        max_steps: Optional time limit (enforced via time_limit wrapper)
        reward_f: Optional reward function override (default: module.reward_f)

    Returns:
        MDPSpec with NESW action interface (4 actions: up/down/left/right)
    """
    from envs import gridworld, gridworld_levels, gridworld_render, gridworld_gpu_render
    from core.mdp_core import create_mdp_from_module, wrap_action_space
    from core.mdp_wrappers import time_limit

    # Allocate and configure
    config = _make_gridworld_config(num_envs, level)

    # Apply time_limit wrapper if specified
    mdp_module = gridworld
    if max_steps is not None:
        mdp_module = time_limit(gridworld, max_steps=max_steps)

    # Get available obs types from module
    available_obs_types = list(gridworld.OBS_TYPES.keys())

    # Select obs type (default to module's default)
    obs_type_name = obs_type if obs_type is not None else gridworld.DEFAULT_OBS_TYPE
    if obs_type_name not in gridworld.OBS_TYPES:
        raise ValueError(
            f"Unknown obs_type '{obs_type_name}'. "
            f"Available: {available_obs_types}"
        )

    # Bind config to get fully-specified obs type
    ot = gridworld.OBS_TYPES[obs_type_name].bind(config)

    # Create inner MDP with positional actions
    # Use noop for inner legal_actions since wrapper will compute its own
    inner_init, inner_step = create_mdp_from_module(
        mdp_module,
        obs_f=ot.obs_f,
        obs_allocator=ot.allocate,
        reward_f=reward_f,
        legal_actions_f=gridworld.legal_actions_noop_f,
    )

    # Wrap with NESW action interface (4 actions -> positional)
    init_fn, step_fn = wrap_action_space(
        (inner_init, inner_step),
        decode_action_f=gridworld.decode_action_nesw_f,
        legal_actions_f=gridworld.legal_actions_nesw_f,
        action_mask_allocator=gridworld.NeswActionMask.allocate,
    )

    return MDPSpec(
        init=init_fn,
        step=step_fn,
        config=config,
        module=mdp_module,
        num_envs=num_envs,
        obs_type=ot,
        action_spec=action_spec(4),  # NESW: 0=up, 1=down, 2=left, 3=right
        max_steps=max_steps,
        available_obs_types=available_obs_types,
        renderer_classes={
            "ascii": gridworld_render.ASCIIRenderer,
            "gpu": gridworld_gpu_render.GridRenderer,
        },
    )


def _register_gridworld(name: str, level: str, max_steps: int, reward_f=None):
    """Register a gridworld MDP with metadata."""
    from envs import gridworld

    register(name, lambda **kw: _make_gridworld(level=level, max_steps=max_steps, reward_f=reward_f, **kw))

    # Store metadata for query functions
    REGISTRY_META[name] = {
        'obs_types': list(gridworld.OBS_TYPES.keys()),
        'default_obs_type': gridworld.DEFAULT_OBS_TYPE,
        'module_getter': lambda: __import__('envs.gridworld', fromlist=['gridworld']),
        'config_factory': lambda n: _make_gridworld_config(n, level),
    }


# =============================================================================
# Gridworld Reward Functions
# =============================================================================

def _make_reward_goal_only():
    """Reward function: +1 for goal, 0 otherwise (no lava penalty)."""
    import warp as wp
    from envs.gridworld import State, Config

    @wp.kernel
    def _kernel(state: State, reward: wp.array(dtype=wp.float32), config: Config):
        i = wp.tid()
        if state.on_goal[i] != 0:
            reward[i] = 1.0
        else:
            reward[i] = 0.0

    def reward_goal_only_f(state, reward, config):
        wp.launch(_kernel, dim=config.num_worlds, inputs=[state, reward, config])

    return reward_goal_only_f


def _make_reward_lava_penalty():
    """Reward function: +1 for goal, -1 for lava, 0 otherwise."""
    import warp as wp
    from envs.gridworld import State, Config, get_terrain, TERRAIN_LAVA

    @wp.kernel
    def _kernel(state: State, reward: wp.array(dtype=wp.float32), config: Config):
        i = wp.tid()
        px = state.pos.x[i, 0]
        py = state.pos.y[i, 0]
        terrain_val = get_terrain(state.terrain, config.grid_width, i, px, py)

        if terrain_val == TERRAIN_LAVA:
            reward[i] = -1.0
        elif state.on_goal[i] != 0:
            reward[i] = 1.0
        else:
            reward[i] = 0.0

    def reward_lava_penalty_f(state, reward, config):
        wp.launch(_kernel, dim=config.num_worlds, inputs=[state, reward, config])

    return reward_lava_penalty_f


# Instantiate reward functions
_reward_goal_only = _make_reward_goal_only()
_reward_lava_penalty = _make_reward_lava_penalty()


# Register gridworld levels as MDPs
_register_gridworld("gridworld-maze-v0", level="maze_simple", max_steps=100)
_register_gridworld("gridworld-maze-lava-v0", level="maze_lava", max_steps=100)
_register_gridworld("gridworld-corridor-v0", level="corridor", max_steps=50)
_register_gridworld("gridworld-empty-v0", level="empty_8x8", max_steps=100)
_register_gridworld("gridworld-delayed-v0", level="delayed_goal", max_steps=20)
_register_gridworld("gridworld-tmaze-v0", level="t_maze", max_steps=20)
_register_gridworld("gridworld-tmaze-lava-v0", level="t_maze_lava", max_steps=500, reward_f=_reward_lava_penalty)
_register_gridworld("gridworld-tmaze-lava-goalonly-v0", level="t_maze_lava", max_steps=500, reward_f=_reward_goal_only)
_register_gridworld("gridworld-tiny-v0", level="tiny_3x3", max_steps=10)

# Large benchmark levels
_register_gridworld("gridworld-32x32-v0", level="empty_32x32", max_steps=500)
_register_gridworld("gridworld-64x64-v0", level="empty_64x64", max_steps=1000)
_register_gridworld("gridworld-128x128-v0", level="empty_128x128", max_steps=2000)
_register_gridworld("gridworld-256x256-v0", level="empty_256x256", max_steps=4000)
_register_gridworld("gridworld-512x512-v0", level="empty_512x512", max_steps=8000)


# =============================================================================
# Pong MDPs (placeholder - implement when ready)
# =============================================================================

# def _make_pong(num_envs: int, **kwargs) -> MDPSpec:
#     from apps.pong import environment as pong_env
#     from core.mdp_core import create_mdp_from_module
#     ...
#
# register("pong-v0", _make_pong)
