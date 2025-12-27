"""
Vectorized MDP design pattern for RL using NVIDIA Warp.

2D Gridworld with terrain, goals, and agents.

Architecture:
- Config: Immutable configuration (num_worlds, grid dimensions, max_episode_length)
- State: Mutable per-world state

Data Representations:
- Positions: 3D array (num_worlds, max_count, 2) - for agent, spawn, goals
- Layer: Dense grid per world - for terrain (walls, lava, etc)

Actions: 0=up, 1=down, 2=left, 3=right

Terminal signals:
- 0 = NOT_TERMINATED (episode continues)
- 1 = TERMINATED (goal reached)
- 2 = TRUNCATED (max episode length exceeded)
- 3 = DEAD (hit lava or monster)
"""

import warp as wp
from enum import IntEnum

from core.mdp_core import create_mdp_from_module


class TerminalSignal(IntEnum):
    NOT_TERMINATED = 0
    TERMINATED = 1
    TRUNCATED = 2
    DEAD = 3


# Action constants
ACTION_UP = 0
ACTION_DOWN = 1
ACTION_LEFT = 2
ACTION_RIGHT = 3
NUM_ACTIONS = 4
OBS_DIM = 2

# Coordinate axes
X = 0
Y = 1

# Terrain values
TERRAIN_EMPTY = 0
TERRAIN_WALL = 1
TERRAIN_LAVA = 2

# Maximum goals per world (compile-time constant for tile operations)
MAX_GOALS = 32


# =============================================================================
# Component Structs (define first so Config and State can use them)
# =============================================================================

@wp.struct
class Layer:
    """Dense grid layer per world (e.g., terrain)."""
    data: wp.array2d(dtype=wp.int32)  # (num_worlds, grid_width * grid_height)

    @staticmethod
    def allocate(num_worlds: int, grid_width: int, grid_height: int) -> 'Layer':
        layer = Layer()
        layer.data = wp.zeros((num_worlds, grid_width * grid_height), dtype=wp.int32)
        return layer


@wp.struct
class Positions:
    """List of positions per world - 3D array (num_worlds, max_count, 2).

    Storage:
        data: (num_worlds, max_count, 2) - unified storage
        x: strided view of data[:, :, 0] - zero-copy
        y: strided view of data[:, :, 1] - zero-copy
        count: per-world position count

    The x/y views enable efficient tile operations without copying data.
    Writes to x/y are visible in data and vice versa.
    """
    data: wp.array3d(dtype=wp.int32)  # (num_worlds, max_count, 2) - storage
    x: wp.array2d(dtype=wp.int32)     # strided view of data[:, :, 0]
    y: wp.array2d(dtype=wp.int32)     # strided view of data[:, :, 1]
    count: wp.array(dtype=wp.int32)

    @staticmethod
    def allocate(num_worlds: int, max_count: int = 1) -> 'Positions':
        pos = Positions()
        pos.data = wp.zeros((num_worlds, max_count, 2), dtype=wp.int32)
        pos.x = pos.data[:, :, 0]  # strided view - zero copy
        pos.y = pos.data[:, :, 1]  # strided view - zero copy
        pos.count = wp.zeros(num_worlds, dtype=wp.int32)
        return pos


@wp.struct
class EpisodeState:
    """Episode tracking component."""
    length: wp.array(dtype=wp.int32)

    @staticmethod
    def allocate(num_worlds: int) -> 'EpisodeState':
        ep = EpisodeState()
        ep.length = wp.zeros(num_worlds, dtype=wp.int32)
        return ep


# =============================================================================
# Config: Immutable level data + dimensions
# =============================================================================

@wp.struct
class Config:
    """Immutable configuration - level layout and dimensions."""
    num_worlds: int
    grid_width: int
    grid_height: int
    max_goals: int

    # Level layout (template data for reset)
    terrain: Layer
    spawn: Positions
    goals: Positions

    @staticmethod
    def allocate(
        num_worlds: int,
        grid_width: int,
        grid_height: int,
        max_goals: int = 1,
    ) -> 'Config':
        """Allocate config arrays (use set_* helpers to populate level data)."""
        config = Config()
        config.num_worlds = num_worlds
        config.grid_width = grid_width
        config.grid_height = grid_height
        config.max_goals = max_goals
        config.terrain = Layer.allocate(num_worlds, grid_width, grid_height)
        config.spawn = Positions.allocate(num_worlds)
        config.goals = Positions.allocate(num_worlds, max_goals)
        return config


# =============================================================================
# State: Mutable runtime data
# =============================================================================

@wp.struct
class State:
    """Mutable runtime state - live copies that can change during episodes."""
    pos: Positions
    episode: EpisodeState
    terrain: Layer
    spawn: Positions
    goals: Positions
    on_goal: wp.array(dtype=wp.int32)  # computed each step

    @staticmethod
    def allocate(config: Config) -> 'State':
        """Allocate state arrays (call reset() to initialize values)."""
        state = State()
        state.pos = Positions.allocate(config.num_worlds)
        state.episode = EpisodeState.allocate(config.num_worlds)
        state.terrain = Layer.allocate(config.num_worlds, config.grid_width, config.grid_height)
        state.spawn = Positions.allocate(config.num_worlds)
        state.goals = Positions.allocate(config.num_worlds, config.max_goals)
        state.on_goal = wp.zeros(config.num_worlds, dtype=wp.int32)
        return state


# =============================================================================
# Output Buffers
# =============================================================================

@wp.struct
class Obs:
    """Observation output (struct-of-arrays)."""
    x: wp.array(dtype=wp.float32)
    y: wp.array(dtype=wp.float32)

    @staticmethod
    def allocate(config: Config) -> 'Obs':
        obs = Obs()
        obs.x = wp.zeros(config.num_worlds, dtype=wp.float32)
        obs.y = wp.zeros(config.num_worlds, dtype=wp.float32)
        return obs


@wp.struct
class FlatObs:
    """Observation output (one-hot encoding of position for JAX integration)."""
    data: wp.array2d(dtype=wp.float32)

    @staticmethod
    def allocate(config: Config) -> 'FlatObs':
        obs = FlatObs()
        obs_dim = config.grid_width * config.grid_height
        obs.data = wp.zeros((config.num_worlds, obs_dim), dtype=wp.float32)
        return obs


@wp.struct
class Info:
    """Episode info captured at termination."""
    final_episode_length: wp.array(dtype=wp.int32)
    terminal_x: wp.array(dtype=wp.int32)
    terminal_y: wp.array(dtype=wp.int32)

    @staticmethod
    def allocate(config: Config) -> 'Info':
        n = config.num_worlds
        info = Info()
        info.final_episode_length = wp.zeros(n, dtype=wp.int32)
        info.terminal_x = wp.zeros(n, dtype=wp.int32)
        info.terminal_y = wp.zeros(n, dtype=wp.int32)
        return info


@wp.struct
class ActionMask:
    """Legal action mask for positional actions: 1 = legal, 0 = illegal."""
    mask: wp.array2d(dtype=wp.int32)  # (num_worlds, grid_width * grid_height)

    @staticmethod
    def allocate(config: Config) -> 'ActionMask':
        am = ActionMask()
        grid_size = config.grid_width * config.grid_height
        am.mask = wp.zeros((config.num_worlds, grid_size), dtype=wp.int32)
        return am


@wp.struct
class NeswActionMask:
    """Legal action mask for NESW actions: 1 = legal, 0 = illegal."""
    mask: wp.array2d(dtype=wp.int32)  # (num_worlds, 4)

    @staticmethod
    def allocate(config: Config) -> 'NeswActionMask':
        am = NeswActionMask()
        am.mask = wp.ones((config.num_worlds, NUM_ACTIONS), dtype=wp.int32)
        return am


# Image observation channels
IMG_CHANNEL_WALLS = 0
IMG_CHANNEL_AGENT = 1
IMG_CHANNEL_GOALS = 2
IMG_CHANNEL_LAVA = 3
NUM_IMG_CHANNELS = 4


@wp.struct
class ImageObs:
    """Multi-channel image observation.

    Shape: (num_worlds, num_channels, grid_height, grid_width)
    Channels: 0=walls, 1=agent, 2=goals, 3=lava
    Values: 0 or 1 (binary)
    """
    data: wp.array(dtype=wp.int32)  # Flattened: (num_worlds * num_channels * H * W)
    num_worlds: int
    num_channels: int
    height: int
    width: int

    @staticmethod
    def allocate(config: Config) -> 'ImageObs':
        obs = ImageObs()
        obs.num_worlds = config.num_worlds
        obs.num_channels = NUM_IMG_CHANNELS
        obs.height = config.grid_height
        obs.width = config.grid_width
        size = config.num_worlds * NUM_IMG_CHANNELS * config.grid_height * config.grid_width
        obs.data = wp.zeros(size, dtype=wp.int32)
        return obs


# =============================================================================
# ECS Systems (kernels)
# =============================================================================

@wp.func
def get_terrain(terrain: Layer, width: int, world_idx: int, x: int, y: int) -> int:
    """Get terrain value at position."""
    idx = y * width + x
    return terrain.data[world_idx, idx]


@wp.func
def is_blocked(terrain: Layer, width: int, height: int,
               world_idx: int, x: int, y: int) -> bool:
    """Check if position is blocked (wall or out of bounds)."""
    out_of_bounds = (x < 0) or (x >= width) or (y < 0) or (y >= height)
    idx = wp.clamp(y, 0, height - 1) * width + wp.clamp(x, 0, width - 1)
    is_wall = terrain.data[world_idx, idx] == TERRAIN_WALL
    return out_of_bounds or is_wall


# =============================================================================
# Tiled Goal Checking - Broadcast-Map-Reduce Pattern
#
# Pattern: One block per world, MAX_GOALS threads per block
#   Load:      tile_load(goals_x[world]), tile_load(goals_y[world])
#   Broadcast: px, py -> tile_ones * px
#   Map:       (dx | dy) == 0 for each goal
#   Reduce:    tile_max -> any match?
#
# Scales better than loops for large entity counts (>64).
# =============================================================================

@wp.func
def is_zero(x: wp.int32) -> wp.int32:
    """Map function: 1 if zero, 0 otherwise."""
    return wp.where(x == 0, 1, 0)


@wp.kernel
def check_goals_tiled(
    pos_x: wp.array2d(dtype=wp.int32),
    pos_y: wp.array2d(dtype=wp.int32),
    goals_x: wp.array2d(dtype=wp.int32),
    goals_y: wp.array2d(dtype=wp.int32),
    on_goal: wp.array(dtype=wp.int32),
):
    """
    Tiled goal checking - one block per world, MAX_GOALS threads per block.

    Pattern:
        Load:      goals_x[world], goals_y[world] as tiles
        Broadcast: pos_x[world], pos_y[world] to all threads
        Map:       (dx | dy) == 0 for each goal
        Reduce:    tile_max to check if any goal matches
    """
    world = wp.tid()

    # Broadcast: all threads read same position
    px = pos_x[world, 0]
    py = pos_y[world, 0]

    # Load goals as tiles - each thread handles one goal
    gx = wp.tile_load(goals_x[world], shape=MAX_GOALS)
    gy = wp.tile_load(goals_y[world], shape=MAX_GOALS)

    # Broadcast position to tile shape
    px_tile = wp.tile_ones(shape=MAX_GOALS, dtype=wp.int32) * px
    py_tile = wp.tile_ones(shape=MAX_GOALS, dtype=wp.int32) * py

    # Map: compute difference and check for match
    dx = gx - px_tile
    dy = gy - py_tile
    diff_or = dx | dy  # zero only if both dx and dy are zero

    # Map: convert to match flag (1 if match, 0 otherwise)
    matches = wp.tile_map(is_zero, diff_or)

    # Reduce: any match in the block?
    any_match = wp.tile_max(matches)

    # Store result
    wp.tile_store(on_goal, any_match, offset=world)


@wp.kernel
def movement_system(
    action: wp.array(dtype=wp.int32),
    state: State,
    config: Config,
    delta: wp.array2d(dtype=wp.int32),
):
    """System: Move entities based on NESW action, respecting terrain."""
    i = wp.tid()
    a = action[i]
    new_x = state.pos.x[i, 0] + delta[a, X]
    new_y = state.pos.y[i, 0] + delta[a, Y]

    if not is_blocked(state.terrain, config.grid_width, config.grid_height, i, new_x, new_y):
        state.pos.x[i, 0] = new_x
        state.pos.y[i, 0] = new_y


@wp.kernel
def movement_system_positional(
    action: wp.array(dtype=wp.int32),
    state: State,
    config: Config,
):
    """System: Move to target position encoded as action = y * width + x."""
    i = wp.tid()
    a = action[i]

    # Decode positional action to (x, y)
    new_x = a % config.grid_width
    new_y = a // config.grid_width

    if not is_blocked(state.terrain, config.grid_width, config.grid_height, i, new_x, new_y):
        state.pos.x[i, 0] = new_x
        state.pos.y[i, 0] = new_y


@wp.kernel
def episode_step_system(state: State):
    """System: Increment episode length."""
    i = wp.tid()
    state.episode.length[i] = state.episode.length[i] + 1


@wp.kernel
def obs_system(state: State, config: Config, obs: Obs):
    """System: Generate normalized position observations."""
    i = wp.tid()
    obs.x[i] = wp.float32(state.pos.x[i, 0]) / wp.float32(config.grid_width - 1)
    obs.y[i] = wp.float32(state.pos.y[i, 0]) / wp.float32(config.grid_height - 1)


@wp.kernel
def obs_flat_system(state: State, config: Config, obs_data: wp.array2d(dtype=wp.float32)):
    """System: Generate one-hot position encoding."""
    i = wp.tid()
    grid_size = config.grid_width * config.grid_height
    # Clear previous one-hot
    for j in range(grid_size):
        obs_data[i, j] = 0.0
    # Set one-hot at current position
    x = state.pos.x[i, 0]
    y = state.pos.y[i, 0]
    idx = y * config.grid_width + x
    obs_data[i, idx] = 1.0


@wp.kernel
def image_obs_system(
    state: State,
    config: Config,
    obs_data: wp.array(dtype=wp.int32),
):
    """System: Generate multi-channel image observation.

    2D kernel: (num_worlds, grid_cells)
    Channels: 0=walls, 1=agent, 2=goals, 3=lava
    """
    world, cell = wp.tid()

    W = config.grid_width
    H = config.grid_height
    C = 4  # num channels

    # Cell coords
    x = cell % W
    y = cell // W

    # Base index for this world in flattened (N, C, H, W) layout
    world_stride = C * H * W
    channel_stride = H * W

    # Get terrain at this cell
    terrain_val = state.terrain.data[world, cell]

    # Channel 0: Walls
    walls_idx = world * world_stride + IMG_CHANNEL_WALLS * channel_stride + cell
    obs_data[walls_idx] = wp.where(terrain_val == TERRAIN_WALL, 1, 0)

    # Channel 1: Agent (1 if agent is at this cell)
    agent_x = state.pos.x[world, 0]
    agent_y = state.pos.y[world, 0]
    agent_idx = world * world_stride + IMG_CHANNEL_AGENT * channel_stride + cell
    obs_data[agent_idx] = wp.where((x == agent_x) and (y == agent_y), 1, 0)

    # Channel 2: Goals (1 if any goal is at this cell)
    goals_idx = world * world_stride + IMG_CHANNEL_GOALS * channel_stride + cell
    is_goal = int(0)  # Dynamic variable for loop mutation
    goal_count = state.goals.count[world]
    for g in range(MAX_GOALS):
        if g < goal_count:
            gx = state.goals.x[world, g]
            gy = state.goals.y[world, g]
            if x == gx and y == gy:
                is_goal = 1
    obs_data[goals_idx] = is_goal

    # Channel 3: Lava
    lava_idx = world * world_stride + IMG_CHANNEL_LAVA * channel_stride + cell
    obs_data[lava_idx] = wp.where(terrain_val == TERRAIN_LAVA, 1, 0)


@wp.kernel
def reward_system(state: State, config: Config, reward: wp.array(dtype=wp.float32)):
    """System: Compute reward based on goals and terrain.

    Requires: state.on_goal precomputed via check_goals_tiled.
    """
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


@wp.kernel
def terminated_system(state: State, config: Config, terminated: wp.array(dtype=wp.int32)):
    """System: Check termination conditions (goal or death).

    Requires: state.on_goal precomputed via check_goals_tiled.
    """
    i = wp.tid()
    px = state.pos.x[i, 0]
    py = state.pos.y[i, 0]

    terrain_val = get_terrain(state.terrain, config.grid_width, i, px, py)
    if terrain_val == TERRAIN_LAVA:
        terminated[i] = 3  # DEAD
    elif state.on_goal[i] != 0:
        terminated[i] = 1  # TERMINATED (goal reached)
    else:
        terminated[i] = 0  # NOT_TERMINATED


@wp.kernel
def reset_scalars_system(
    reset_flags: wp.array(dtype=wp.int32),
    state: State,
    config: Config,
):
    """System: Reset scalar values for flagged worlds."""
    i = wp.tid()
    if reset_flags[i] != 0:
        # Reset position to spawn
        state.pos.x[i, 0] = config.spawn.x[i, 0]
        state.pos.y[i, 0] = config.spawn.y[i, 0]
        state.episode.length[i] = 0

        # Copy spawn from config
        state.spawn.x[i, 0] = config.spawn.x[i, 0]
        state.spawn.y[i, 0] = config.spawn.y[i, 0]

        # Copy goal count
        state.goals.count[i] = config.goals.count[i]


# =============================================================================
# 2D Reset Kernels (one thread per element, no size limits)
# =============================================================================

@wp.kernel
def reset_terrain_2d(
    reset_flags: wp.array(dtype=wp.int32),
    src: wp.array2d(dtype=wp.int32),
    dst: wp.array2d(dtype=wp.int32),
):
    """2D terrain copy - one thread per cell."""
    world, cell = wp.tid()
    if reset_flags[world] != 0:
        dst[world, cell] = src[world, cell]


@wp.kernel
def reset_goals_2d(
    reset_flags: wp.array(dtype=wp.int32),
    src_x: wp.array2d(dtype=wp.int32),
    src_y: wp.array2d(dtype=wp.int32),
    dst_x: wp.array2d(dtype=wp.int32),
    dst_y: wp.array2d(dtype=wp.int32),
):
    """2D goals copy - one thread per goal."""
    world, goal = wp.tid()
    if reset_flags[world] != 0:
        dst_x[world, goal] = src_x[world, goal]
        dst_y[world, goal] = src_y[world, goal]


@wp.kernel
def info_clear_system(info: Info):
    """System: Clear info buffers."""
    i = wp.tid()
    info.final_episode_length[i] = 0
    info.terminal_x[i] = -1
    info.terminal_y[i] = -1


@wp.kernel
def info_capture_system(terminated: wp.array(dtype=wp.int32), state: State, info: Info):
    """System: Capture info for terminated episodes."""
    i = wp.tid()
    if terminated[i] != 0:
        info.final_episode_length[i] = state.episode.length[i]
        info.terminal_x[i] = state.pos.x[i, 0]
        info.terminal_y[i] = state.pos.y[i, 0]


@wp.kernel
def action_mask_system(
    state: State,
    config: Config,
    action_mask: ActionMask,
):
    """Compute positional legal action mask - 2D kernel (worlds, cells)."""
    world, cell = wp.tid()

    # Decode cell to (x, y)
    x = cell % config.grid_width
    y = cell // config.grid_width

    blocked = is_blocked(state.terrain, config.grid_width, config.grid_height, world, x, y)
    action_mask.mask[world, cell] = wp.where(blocked, 0, 1)


@wp.kernel
def action_mask_system_nesw(
    state: State,
    config: Config,
    action_mask: NeswActionMask,
    delta: wp.array2d(dtype=wp.int32),
):
    """Compute NESW legal action mask using candidate generation."""
    i = wp.tid()
    px = state.pos.x[i, 0]
    py = state.pos.y[i, 0]

    # Generate 4 candidates (current pos + delta), validate each
    for a in range(4):
        new_x = px + delta[a, X]
        new_y = py + delta[a, Y]
        blocked = is_blocked(state.terrain, config.grid_width, config.grid_height, i, new_x, new_y)
        action_mask.mask[i, a] = wp.where(blocked, 0, 1)


@wp.kernel
def decode_action_nesw_kernel(
    action: wp.array(dtype=wp.int32),
    state: State,
    config: Config,
    delta: wp.array2d(dtype=wp.int32),
    out_action: wp.array(dtype=wp.int32),
):
    """Decode NESW action (0-3) to positional action (y * width + x)."""
    i = wp.tid()
    a = action[i]

    # Current position + delta = target position
    new_x = state.pos.x[i, 0] + delta[a, X]
    new_y = state.pos.y[i, 0] + delta[a, Y]

    # Encode as positional action
    out_action[i] = new_y * config.grid_width + new_x


@wp.kernel
def action_mask_clear_kernel(action_mask: ActionMask):
    """Clear positional action mask to all zeros."""
    world, cell = wp.tid()
    action_mask.mask[world, cell] = 0


@wp.kernel
def action_mask_sparse_nesw_kernel(
    state: State,
    config: Config,
    action_mask: ActionMask,
    delta: wp.array2d(dtype=wp.int32),
):
    """Set only NESW neighbors as legal in positional action mask.

    Uses candidate generation: only 4 positions are marked legal.
    Must be called after action_mask_clear_kernel.
    """
    i = wp.tid()
    px = state.pos.x[i, 0]
    py = state.pos.y[i, 0]
    W = config.grid_width

    # Generate 4 candidates, write to positional mask
    for a in range(4):
        new_x = px + delta[a, X]
        new_y = py + delta[a, Y]
        blocked = is_blocked(state.terrain, config.grid_width, config.grid_height, i, new_x, new_y)
        if not blocked:
            action_idx = new_y * W + new_x
            action_mask.mask[i, action_idx] = 1


@wp.kernel
def action_mask_sparse_nesw_turbo_kernel(
    state: State,
    config: Config,
    action_mask: ActionMask,
    delta: wp.array2d(dtype=wp.int32),
    prev_x: wp.array(dtype=wp.int32),
    prev_y: wp.array(dtype=wp.int32),
    initialized: wp.array(dtype=wp.int32),
):
    """Clear old candidates and set new ones - O(1) per world.

    Tracks previous position to only clear the 4 cells that were set,
    instead of clearing the entire mask.
    """
    i = wp.tid()
    W = config.grid_width
    H = config.grid_height

    # Current position
    cx = state.pos.x[i, 0]
    cy = state.pos.y[i, 0]

    # Clear previous candidates (only if initialized)
    if initialized[i] != 0:
        old_x = prev_x[i]
        old_y = prev_y[i]
        for a in range(4):
            clear_x = old_x + delta[a, X]
            clear_y = old_y + delta[a, Y]
            # Bounds check before clearing
            if clear_x >= 0 and clear_x < W and clear_y >= 0 and clear_y < H:
                action_idx = clear_y * W + clear_x
                action_mask.mask[i, action_idx] = 0

    # Set new candidates
    for a in range(4):
        new_x = cx + delta[a, X]
        new_y = cy + delta[a, Y]
        blocked = is_blocked(state.terrain, W, H, i, new_x, new_y)
        if not blocked:
            action_idx = new_y * W + new_x
            action_mask.mask[i, action_idx] = 1

    # Store current position for next call
    prev_x[i] = cx
    prev_y[i] = cy
    initialized[i] = 1


# Action direction offsets: up, down, left, right - shape (4, 2)
ACTION_DELTA = wp.array([[0, 1], [0, -1], [-1, 0], [1, 0]], dtype=wp.int32)


# =============================================================================
# MDP Functions (convention-based naming for create_mdp_from_module)
# =============================================================================

def transition(state, action, config):
    """Transition: move to positional action (y * width + x), increment episode, check goals."""
    n = config.num_worlds
    wp.launch(movement_system_positional, dim=n, inputs=[action, state, config])
    wp.launch(episode_step_system, dim=n, inputs=[state])

    # Tiled goal check - broadcast-map-reduce pattern
    wp.launch_tiled(
        check_goals_tiled,
        dim=n,
        inputs=[state.pos.x, state.pos.y, state.goals.x, state.goals.y, state.on_goal],
        block_dim=MAX_GOALS,
    )


def reward(state, reward_buf, config):
    """Reward: +1 for goal, -1 for lava, 0 otherwise."""
    wp.launch(reward_system, dim=config.num_worlds, inputs=[state, config, reward_buf])


def termination(state, done_buf, config):
    """Termination: done if on goal or lava."""
    wp.launch(terminated_system, dim=config.num_worlds, inputs=[state, config, done_buf])


def reset(reset_flags, state, config):
    """Reset: copy from config to state for flagged worlds."""
    n = config.num_worlds
    grid_size = config.grid_width * config.grid_height

    # Scalar resets (pos, episode, spawn, goal count)
    wp.launch(reset_scalars_system, dim=n, inputs=[reset_flags, state, config])

    # Terrain copy - 2D kernel (one thread per cell)
    wp.launch(reset_terrain_2d, dim=(n, grid_size),
              inputs=[reset_flags, config.terrain.data, state.terrain.data])

    # Goals copy - 2D kernel (one thread per goal)
    wp.launch(reset_goals_2d, dim=(n, config.max_goals),
              inputs=[reset_flags, config.goals.x, config.goals.y,
                      state.goals.x, state.goals.y])


def obs(state, obs_buf, config):
    """Observation: normalized (x, y) position."""
    wp.launch(obs_system, dim=config.num_worlds, inputs=[state, config, obs_buf])


def obs_flat(state, obs_buf: FlatObs, config):
    """Observation: normalized (x, y) as flat 2D array for JAX."""
    wp.launch(obs_flat_system, dim=config.num_worlds, inputs=[state, config, obs_buf.data])


def image_obs(state, obs_buf: ImageObs, config):
    """Observation: multi-channel image (walls, agent, goals, lava)."""
    n = config.num_worlds
    grid_size = config.grid_width * config.grid_height
    wp.launch(image_obs_system, dim=(n, grid_size), inputs=[state, config, obs_buf.data])


def legal_actions(state, action_mask, config):
    """Legal actions: positional mask (grid_size). 1 = legal, 0 = blocked."""
    n = config.num_worlds
    grid_size = config.grid_width * config.grid_height
    wp.launch(action_mask_system, dim=(n, grid_size),
              inputs=[state, config, action_mask])


# =============================================================================
# NESW Action Space Wrapper Functions
# =============================================================================

# Scratch buffer for decode_action_nesw (allocated lazily)
_nesw_scratch = {}


def decode_action_nesw(action, state, config):
    """Decode NESW action (0-3) to positional action (y * width + x)."""
    n = config.num_worlds

    # Lazy allocate scratch buffer for output
    if n not in _nesw_scratch:
        _nesw_scratch[n] = wp.zeros(n, dtype=wp.int32)
    out_action = _nesw_scratch[n]

    wp.launch(decode_action_nesw_kernel, dim=n,
              inputs=[action, state, config, ACTION_DELTA, out_action])
    return out_action


def legal_actions_nesw(state, action_mask, config):
    """Legal NESW actions using candidate generation. 1 = legal, 0 = blocked."""
    wp.launch(action_mask_system_nesw, dim=config.num_worlds,
              inputs=[state, config, action_mask, ACTION_DELTA])


def legal_actions_sparse_nesw(state, action_mask, config):
    """Legal actions in positional mask, but only NESW neighbors marked.

    Action space is grid_size (positional encoding), but only 4 positions
    are ever legal - the NESW neighbors of the current position.

    Useful for spatial policy networks that output logits over the entire
    grid but should only consider adjacent moves.
    """
    n = config.num_worlds
    grid_size = config.grid_width * config.grid_height

    # Clear mask to all zeros
    wp.launch(action_mask_clear_kernel, dim=(n, grid_size),
              inputs=[action_mask])

    # Set only NESW neighbors as legal
    wp.launch(action_mask_sparse_nesw_kernel, dim=n,
              inputs=[state, config, action_mask, ACTION_DELTA])


# Scratch buffers for turbo version (tracks previous positions)
_turbo_scratch = {}


def legal_actions_sparse_nesw_turbo(state, action_mask, config):
    """Optimized sparse NESW - only clears previous 4 candidates.

    Same as legal_actions_sparse_nesw but O(num_worlds) instead of
    O(num_worlds * grid_size) by tracking previous positions.

    First call clears the entire mask; subsequent calls only clear
    the 4 cells from the previous position.
    """
    n = config.num_worlds
    grid_size = config.grid_width * config.grid_height

    # Lazy allocate scratch buffer for previous positions
    key = (n, config.grid_width)
    if key not in _turbo_scratch:
        # First call - clear entire mask and init prev_pos
        wp.launch(action_mask_clear_kernel, dim=(n, grid_size),
                  inputs=[action_mask])
        _turbo_scratch[key] = {
            'prev_x': wp.zeros(n, dtype=wp.int32),
            'prev_y': wp.zeros(n, dtype=wp.int32),
            'initialized': wp.zeros(n, dtype=wp.int32),
        }

    scratch = _turbo_scratch[key]

    # Clear old candidates and set new ones in single kernel
    wp.launch(action_mask_sparse_nesw_turbo_kernel, dim=n,
              inputs=[state, config, action_mask, ACTION_DELTA,
                      scratch['prev_x'], scratch['prev_y'], scratch['initialized']])


def info_capture(done_buf, state, info, config):
    """Capture terminal info before reset."""
    wp.launch(info_capture_system, dim=config.num_worlds,
              inputs=[done_buf, state, info])


# =============================================================================
# Config Initialization Helpers (set level data on Config)
# =============================================================================

@wp.kernel
def set_terrain_kernel(config: Config, world_idx: int, width: int,
                       tile_x: wp.array(dtype=wp.int32), tile_y: wp.array(dtype=wp.int32),
                       terrain_value: int):
    """Set terrain value at positions for a specific world."""
    i = wp.tid()
    idx = tile_y[i] * width + tile_x[i]
    config.terrain.data[world_idx, idx] = terrain_value


@wp.kernel
def add_goal_kernel(config: Config, world_idx: int, gx: int, gy: int):
    """Add a goal position for a specific world."""
    i = wp.tid()
    if i == 0:
        goal_idx = config.goals.count[world_idx]
        config.goals.x[world_idx, goal_idx] = gx
        config.goals.y[world_idx, goal_idx] = gy
        config.goals.count[world_idx] = goal_idx + 1


@wp.kernel
def set_spawn_kernel(config: Config, world_idx: int, sx: int, sy: int):
    """Set spawn position for a specific world."""
    i = wp.tid()
    if i == 0:
        config.spawn.x[world_idx, 0] = sx
        config.spawn.y[world_idx, 0] = sy


def set_terrain(config: Config, world_idx: int,
                positions: list[tuple[int, int]], terrain_value: int):
    """Set terrain at positions for a specific world."""
    if positions:
        tile_x = wp.array([p[0] for p in positions], dtype=wp.int32)
        tile_y = wp.array([p[1] for p in positions], dtype=wp.int32)
        wp.launch(set_terrain_kernel, dim=len(positions),
                  inputs=[config, world_idx, config.grid_width, tile_x, tile_y, terrain_value])


def set_walls(config: Config, world_idx: int, wall_positions: list[tuple[int, int]]):
    """Set walls for a specific world."""
    set_terrain(config, world_idx, wall_positions, TERRAIN_WALL)
 

def set_lava(config: Config, world_idx: int, lava_positions: list[tuple[int, int]]):
    """Set lava for a specific world."""
    set_terrain(config, world_idx, lava_positions, TERRAIN_LAVA)


def add_goal(config: Config, world_idx: int, x: int, y: int):
    """Add a goal for a specific world."""
    wp.launch(add_goal_kernel, dim=1, inputs=[config, world_idx, x, y])


def set_spawn(config: Config, world_idx: int, x: int, y: int):
    """Set spawn for a specific world."""
    wp.launch(set_spawn_kernel, dim=1, inputs=[config, world_idx, x, y])


def configure_world_from_array(
    config: Config,
    world_idx: int,
    terrain_array: list[list[int]],
    goals: list[tuple[int, int]],
    spawn: tuple[int, int],
):
    """Configure a world from a 2D terrain array.

    Array is indexed [y][x] with y=0 at top (will be flipped for grid coords).
    """
    height = len(terrain_array)
    width = len(terrain_array[0])

    # Collect positions by terrain type (flip y so array top = high y)
    walls = []
    lava = []
    for array_y, row in enumerate(terrain_array):
        grid_y = height - 1 - array_y  # flip: array top -> high grid y
        for x, val in enumerate(row):
            if val == TERRAIN_WALL:
                walls.append((x, grid_y))
            elif val == TERRAIN_LAVA:
                lava.append((x, grid_y))

    # Set terrain
    if walls:
        set_walls(config, world_idx, walls)
    if lava:
        set_lava(config, world_idx, lava)

    # Set goals and spawn
    for gx, gy in goals:
        add_goal(config, world_idx, gx, gy)
    set_spawn(config, world_idx, spawn[0], spawn[1])


# =============================================================================
# Visualization
# =============================================================================

def render(state: State, config: Config, world_idx: int = 0) -> str:
    """Render ASCII visualization of the grid for a specific world.

    Characters:
        @ = agent
        G = goal
        # = wall
        ~ = lava
        . = empty

    Args:
        state: Current game state
        config: Grid configuration
        world_idx: Which world to render (default 0)

    Returns:
        Multi-line string representation of the grid
    """
    terrain_np = state.terrain.data.numpy()
    goals_x_np = state.goals.x.numpy()[world_idx]
    goals_y_np = state.goals.y.numpy()[world_idx]
    goals_count = state.goals.count.numpy()[world_idx]
    pos_x = state.pos.x.numpy()[world_idx, 0]
    pos_y = state.pos.y.numpy()[world_idx, 0]

    # Build goal set for fast lookup
    goal_set = {(goals_x_np[i], goals_y_np[i]) for i in range(goals_count)}

    lines = []
    lines.append("+" + "-" * config.grid_width + "+")
    for y in range(config.grid_height - 1, -1, -1):
        row = "|"
        for x in range(config.grid_width):
            terrain_val = terrain_np[world_idx, y * config.grid_width + x]
            if x == pos_x and y == pos_y:
                row += "@"  # Agent
            elif (x, y) in goal_set:
                row += "G"  # Goal
            elif terrain_val == TERRAIN_WALL:
                row += "#"  # Wall
            elif terrain_val == TERRAIN_LAVA:
                row += "~"  # Lava
            else:
                row += "."
        row += "|"
        lines.append(row)
    lines.append("+" + "-" * config.grid_width + "+")
    return "\n".join(lines)


def render_tiled(state: State, config: Config, rows: int = 2, cols: int = 4) -> str:
    """Render multiple worlds in a tiled grid layout.

    Args:
        state: Current game state
        config: Grid configuration
        rows: Number of rows in the tile grid
        cols: Number of columns in the tile grid

    Returns:
        Multi-line string with worlds arranged in a grid.
        Renders worlds 0 to (rows * cols - 1).
    """
    # Render each world
    grids = []
    for i in range(rows * cols):
        if i < config.num_worlds:
            grids.append(render(state, config, world_idx=i).split('\n'))
        else:
            # Empty placeholder if fewer worlds than tiles
            h = config.grid_height + 2  # +2 for top/bottom borders
            w = config.grid_width + 2   # +2 for side borders
            grids.append([' ' * w] * h)

    # Combine into tiled output
    lines = []
    for row in range(rows):
        row_grids = grids[row * cols : (row + 1) * cols]
        # Zip lines from each grid in this row
        for line_idx in range(len(row_grids[0])):
            line = '  '.join(g[line_idx] for g in row_grids)
            lines.append(line)
        if row < rows - 1:
            lines.append('')  # Blank line between rows

    return '\n'.join(lines)


def print_grid(state: State, config: Config, world_idx: int = 0):
    """Print ASCII visualization of the grid. See render() for details."""
    print(render(state, config, world_idx))


