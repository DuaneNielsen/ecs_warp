"""
Vectorized MDP design pattern for RL using NVIDIA Warp.

2D Gridworld with terrain, goals, and agents.

Architecture:
- Config: Immutable configuration (num_worlds, grid dimensions, max_episode_length)
- State: Mutable per-world state

Data Representations:
- Position: Single (x, y) per world - for agent, spawn
- Positions: Sparse list of (x, y) per world - for goals, monsters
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

# Terrain values
TERRAIN_EMPTY = 0
TERRAIN_WALL = 1
TERRAIN_LAVA = 2


# =============================================================================
# Component Structs (define first so Config and State can use them)
# =============================================================================

@wp.struct
class Position:
    """Single position per world."""
    x: wp.array(dtype=wp.int32)
    y: wp.array(dtype=wp.int32)

    @staticmethod
    def create(num_worlds: int) -> 'Position':
        pos = Position()
        pos.x = wp.zeros(num_worlds, dtype=wp.int32)
        pos.y = wp.zeros(num_worlds, dtype=wp.int32)
        return pos


@wp.struct
class Layer:
    """Dense grid layer per world (e.g., terrain)."""
    data: wp.array2d(dtype=wp.int32)  # (num_worlds, grid_width * grid_height)

    @staticmethod
    def create(num_worlds: int, grid_width: int, grid_height: int) -> 'Layer':
        layer = Layer()
        layer.data = wp.zeros((num_worlds, grid_width * grid_height), dtype=wp.int32)
        return layer


@wp.struct
class Positions:
    """Sparse list of positions per world (e.g., goals)."""
    x: wp.array2d(dtype=wp.int32)  # (num_worlds, max_count)
    y: wp.array2d(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)

    @staticmethod
    def create(num_worlds: int, max_count: int) -> 'Positions':
        pos = Positions()
        pos.x = wp.zeros((num_worlds, max_count), dtype=wp.int32)
        pos.y = wp.zeros((num_worlds, max_count), dtype=wp.int32)
        pos.count = wp.zeros(num_worlds, dtype=wp.int32)
        return pos


@wp.struct
class EpisodeState:
    """Episode tracking component."""
    length: wp.array(dtype=wp.int32)

    @staticmethod
    def create(num_worlds: int) -> 'EpisodeState':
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
    spawn: Position
    goals: Positions

    @staticmethod
    def create(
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
        config.terrain = Layer.create(num_worlds, grid_width, grid_height)
        config.spawn = Position.create(num_worlds)
        config.goals = Positions.create(num_worlds, max_goals)
        return config


# =============================================================================
# State: Mutable runtime data
# =============================================================================

@wp.struct
class State:
    """Mutable runtime state - live copies that can change during episodes."""
    pos: Position
    episode: EpisodeState
    terrain: Layer
    spawn: Position
    goals: Positions

    @staticmethod
    def create(config: Config) -> 'State':
        """Allocate state arrays (call reset() to initialize values)."""
        state = State()
        state.pos = Position.create(config.num_worlds)
        state.episode = EpisodeState.create(config.num_worlds)
        state.terrain = Layer.create(config.num_worlds, config.grid_width, config.grid_height)
        state.spawn = Position.create(config.num_worlds)
        state.goals = Positions.create(config.num_worlds, config.max_goals)
        return state


# =============================================================================
# Output Buffers
# =============================================================================

@wp.struct
class Obs:
    """Observation output."""
    x: wp.array(dtype=wp.float32)
    y: wp.array(dtype=wp.float32)

    @staticmethod
    def create(config: Config) -> 'Obs':
        obs = Obs()
        obs.x = wp.zeros(config.num_worlds, dtype=wp.float32)
        obs.y = wp.zeros(config.num_worlds, dtype=wp.float32)
        return obs


@wp.struct
class Info:
    """Episode info captured at termination."""
    final_episode_length: wp.array(dtype=wp.int32)
    terminal_x: wp.array(dtype=wp.int32)
    terminal_y: wp.array(dtype=wp.int32)

    @staticmethod
    def create(config: Config) -> 'Info':
        n = config.num_worlds
        info = Info()
        info.final_episode_length = wp.zeros(n, dtype=wp.int32)
        info.terminal_x = wp.zeros(n, dtype=wp.int32)
        info.terminal_y = wp.zeros(n, dtype=wp.int32)
        return info


@wp.struct
class ActionMask:
    """Legal action mask: 1 = legal, 0 = illegal."""
    mask: wp.array2d(dtype=wp.int32)  # (num_worlds, num_actions)

    @staticmethod
    def create(config: Config) -> 'ActionMask':
        am = ActionMask()
        am.mask = wp.ones((config.num_worlds, NUM_ACTIONS), dtype=wp.int32)
        return am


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


@wp.func
def is_on_goal(goals: Positions, world_idx: int, x: int, y: int) -> bool:
    """Check if position matches any goal in the world."""
    for g in range(goals.count[world_idx]):
        if goals.x[world_idx, g] == x and goals.y[world_idx, g] == y:
            return True
    return False


@wp.kernel
def movement_system(
    action: wp.array(dtype=wp.int32),
    state: State,
    config: Config,
):
    """System: Move entities based on action, respecting terrain."""
    i = wp.tid()
    x = state.pos.x[i]
    y = state.pos.y[i]

    new_x = x
    new_y = y

    if action[i] == ACTION_UP:
        new_y = y + 1
    elif action[i] == ACTION_DOWN:
        new_y = y - 1
    elif action[i] == ACTION_LEFT:
        new_x = x - 1
    elif action[i] == ACTION_RIGHT:
        new_x = x + 1

    if not is_blocked(state.terrain, config.grid_width, config.grid_height, i, new_x, new_y):
        state.pos.x[i] = new_x
        state.pos.y[i] = new_y


@wp.kernel
def episode_step_system(state: State):
    """System: Increment episode length."""
    i = wp.tid()
    state.episode.length[i] = state.episode.length[i] + 1


@wp.kernel
def obs_system(state: State, config: Config, obs: Obs):
    """System: Generate normalized position observations."""
    i = wp.tid()
    obs.x[i] = wp.float32(state.pos.x[i]) / wp.float32(config.grid_width - 1)
    obs.y[i] = wp.float32(state.pos.y[i]) / wp.float32(config.grid_height - 1)


@wp.kernel
def reward_system(state: State, config: Config, reward: wp.array(dtype=wp.float32)):
    """System: Compute reward based on goals and terrain."""
    i = wp.tid()
    x = state.pos.x[i]
    y = state.pos.y[i]

    # Check if on lava (negative reward)
    terrain_val = get_terrain(state.terrain, config.grid_width, i, x, y)
    if terrain_val == TERRAIN_LAVA:
        reward[i] = -1.0
    # Check if on any goal
    elif is_on_goal(state.goals, i, x, y):
        reward[i] = 1.0
    else:
        reward[i] = 0.0


@wp.kernel
def terminated_system(state: State, config: Config, terminated: wp.array(dtype=wp.int32)):
    """System: Check termination conditions (goal or death)."""
    i = wp.tid()
    x = state.pos.x[i]
    y = state.pos.y[i]

    # Check lava (death)
    terrain_val = get_terrain(state.terrain, config.grid_width, i, x, y)
    if terrain_val == TERRAIN_LAVA:
        terminated[i] = 3  # DEAD
    # Check goal
    elif is_on_goal(state.goals, i, x, y):
        terminated[i] = 1  # TERMINATED (goal reached)
    else:
        terminated[i] = 0  # NOT_TERMINATED


@wp.kernel
def reset_system(
    reset_flags: wp.array(dtype=wp.int32),
    state: State,
    config: Config,
):
    """System: Reset flagged worlds by copying from config to state."""
    i = wp.tid()
    if reset_flags[i] != 0:
        # Reset position to spawn
        state.pos.x[i] = config.spawn.x[i]
        state.pos.y[i] = config.spawn.y[i]
        state.episode.length[i] = 0

        # Copy spawn from config
        state.spawn.x[i] = config.spawn.x[i]
        state.spawn.y[i] = config.spawn.y[i]

        # Copy terrain from config
        grid_size = config.grid_width * config.grid_height
        for t in range(grid_size):
            state.terrain.data[i, t] = config.terrain.data[i, t]

        # Copy goals from config
        state.goals.count[i] = config.goals.count[i]
        for g in range(config.max_goals):
            state.goals.x[i, g] = config.goals.x[i, g]
            state.goals.y[i, g] = config.goals.y[i, g]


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
        info.terminal_x[i] = state.pos.x[i]
        info.terminal_y[i] = state.pos.y[i]


@wp.kernel
def action_mask_system(
    state: State,
    config: Config,
    action_mask: ActionMask,
    dx: wp.array(dtype=wp.int32),
    dy: wp.array(dtype=wp.int32),
):
    """Compute legal action mask from position and terrain lookup."""
    i = wp.tid()
    x = state.pos.x[i]
    y = state.pos.y[i]

    for a in range(4):
        nx = x + dx[a]
        ny = y + dy[a]

        in_bounds = (nx >= 0) and (nx < config.grid_width) and (ny >= 0) and (ny < config.grid_height)
        idx = wp.clamp(ny, 0, config.grid_height - 1) * config.grid_width + wp.clamp(nx, 0, config.grid_width - 1)
        passable = state.terrain.data[i, idx] != TERRAIN_WALL

        action_mask.mask[i, a] = wp.where(in_bounds and passable, 1, 0)


# Action direction offsets: up, down, left, right
ACTION_DX = wp.array([0, 0, -1, 1], dtype=wp.int32)
ACTION_DY = wp.array([1, -1, 0, 0], dtype=wp.int32)


# =============================================================================
# Framework: Step Factory
# =============================================================================

def create_step(transition_f, reward_f, termination_f, reset_f, obs_f):
    """Create a step function by composing MDP components.

    Args:
        transition_f(state, action, config): Modify state based on action
        reward_f(state, reward_buf, config): Compute rewards from state
        termination_f(state, done_buf, config): Compute done flags from state
        reset_f(done_buf, state, config): Reset terminated worlds from config
        obs_f(state, obs_buf, config): Compute observations from state

    Returns:
        step(state, action, config, obs_buf, reward_buf, done_buf, info=None) -> state
    """
    def step(state, action, config, obs_buf, reward_buf, done_buf, info=None):
        # 1. Transition (modifies state)
        transition_f(state, action, config)

        # 2. Compute reward and termination (read state)
        reward_f(state, reward_buf, config)
        termination_f(state, done_buf, config)

        # 3. Capture terminal info before reset (optional)
        if info is not None:
            wp.launch(info_capture_system, dim=config.num_worlds,
                      inputs=[done_buf, state, info])

        # 4. Reset terminated worlds
        reset_f(done_buf, state, config)

        # 5. Compute observations (from post-reset state)
        obs_f(state, obs_buf, config)

        return state

    return step


# =============================================================================
# Gridworld: MDP Function Implementations
# =============================================================================

def gridworld_transition(state, action, config):
    """Transition: move agent and increment episode length."""
    n = config.num_worlds
    wp.launch(movement_system, dim=n, inputs=[action, state, config])
    wp.launch(episode_step_system, dim=n, inputs=[state])


def gridworld_reward(state, reward_buf, config):
    """Reward: +1 for goal, -1 for lava, 0 otherwise."""
    wp.launch(reward_system, dim=config.num_worlds, inputs=[state, config, reward_buf])


def gridworld_termination(state, done_buf, config):
    """Termination: done if on goal or lava."""
    wp.launch(terminated_system, dim=config.num_worlds, inputs=[state, config, done_buf])


def gridworld_reset(done_buf, state, config):
    """Reset: copy from config to state for terminated worlds."""
    wp.launch(reset_system, dim=config.num_worlds, inputs=[done_buf, state, config])


def gridworld_obs(state, obs_buf, config):
    """Observation: normalized (x, y) position."""
    wp.launch(obs_system, dim=config.num_worlds, inputs=[state, config, obs_buf])


def gridworld_action_mask(state, action_mask_buf, config):
    """Action mask: 1 = legal, 0 = blocked by wall or bounds."""
    wp.launch(action_mask_system, dim=config.num_worlds,
              inputs=[state, config, action_mask_buf, ACTION_DX, ACTION_DY])


# Create the gridworld step function using the framework
step = create_step(
    transition_f=gridworld_transition,
    reward_f=gridworld_reward,
    termination_f=gridworld_termination,
    reset_f=gridworld_reset,
    obs_f=gridworld_obs,
)


# =============================================================================
# Convenience Functions
# =============================================================================

def reset(state: State, reset_flags: wp.array, config: Config) -> State:
    """Reset flagged worlds by copying from config to state."""
    wp.launch(reset_system, dim=config.num_worlds, inputs=[reset_flags, state, config])
    return state


def obs(state: State, obs_buf: Obs, config: Config) -> Obs:
    """Generate observations."""
    wp.launch(obs_system, dim=config.num_worlds, inputs=[state, config, obs_buf])
    return obs_buf


def action_mask(state: State, action_mask_buf: ActionMask, config: Config) -> ActionMask:
    """Generate legal action mask."""
    wp.launch(action_mask_system, dim=config.num_worlds,
              inputs=[state, config, action_mask_buf, ACTION_DX, ACTION_DY])
    return action_mask_buf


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
def add_goal_kernel(config: Config, world_idx: int, x: int, y: int):
    """Add a goal position for a specific world."""
    i = wp.tid()
    if i == 0:
        goal_idx = config.goals.count[world_idx]
        config.goals.x[world_idx, goal_idx] = x
        config.goals.y[world_idx, goal_idx] = y
        config.goals.count[world_idx] = goal_idx + 1


@wp.kernel
def set_spawn_kernel(config: Config, world_idx: int, x: int, y: int):
    """Set spawn position for a specific world."""
    i = wp.tid()
    if i == 0:
        config.spawn.x[world_idx] = x
        config.spawn.y[world_idx] = y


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

def print_grid(state: State, config: Config, world_idx: int = 0):
    """Print ASCII visualization of the grid for a specific world."""
    terrain_np = state.terrain.data.numpy()
    goals_x = state.goals.x.numpy()[world_idx]
    goals_y = state.goals.y.numpy()[world_idx]
    goals_count = state.goals.count.numpy()[world_idx]
    pos_x = state.pos.x.numpy()[world_idx]
    pos_y = state.pos.y.numpy()[world_idx]

    # Build goal set for fast lookup
    goal_set = {(goals_x[i], goals_y[i]) for i in range(goals_count)}

    print(f"  +" + "-" * config.grid_width + "+")
    for y in range(config.grid_height - 1, -1, -1):
        row = "  |"
        for x in range(config.grid_width):
            terrain_val = terrain_np[world_idx, y * config.grid_width + x]
            if x == pos_x and y == pos_y:
                row += "A"  # Agent
            elif (x, y) in goal_set:
                row += "G"  # Goal
            elif terrain_val == TERRAIN_WALL:
                row += "#"  # Wall
            elif terrain_val == TERRAIN_LAVA:
                row += "~"  # Lava
            else:
                row += "."
        row += "|"
        print(row)
    print(f"  +" + "-" * config.grid_width + "+")


# =============================================================================
# Demo
# =============================================================================

if __name__ == "__main__":
    wp.init()

    # Create config with dimensions
    config = Config.create(
        num_worlds=4,
        grid_width=8,
        grid_height=8,
        max_goals=3,
    )

    # Configure level layouts in config
    # Legend: 0=empty, 1=wall, 2=lava
    W = TERRAIN_WALL
    L = TERRAIN_LAVA
    _ = TERRAIN_EMPTY

    # World 0: Maze with single goal
    # fmt: off
    maze = [
        [_, _, _, _, _, _, _, _],
        [_, _, W, W, W, W, _, _],
        [_, _, W, _, _, W, _, _],
        [_, _, W, _, _, W, _, _],  # goal at (7,4), spawn at (1,4)
        [_, _, W, _, _, W, _, _],
        [_, _, W, W, W, W, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
    ]
    # fmt: on
    configure_world_from_array(config, 0, maze, goals=[(7, 4)], spawn=(1, 4))

    # World 1: Maze with lava trap
    # fmt: off
    maze_lava = [
        [_, _, _, _, _, _, _, _],
        [_, _, W, W, W, W, _, _],
        [_, _, W, _, _, W, _, _],
        [_, _, W, _, _, W, _, _],
        [_, _, W, _, _, W, _, _],
        [_, _, W, W, W, W, _, _],
        [_, _, _, L, L, L, _, _],
        [_, _, _, _, _, _, _, _],
    ]
    # fmt: on
    configure_world_from_array(config, 1, maze_lava, goals=[(7, 4)], spawn=(1, 4))

    # World 2: Simple walls with multiple goals
    # fmt: off
    simple = [
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, W, W, W, W, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
    ]
    # fmt: on
    configure_world_from_array(config, 2, simple, goals=[(7, 4), (7, 6), (7, 2)], spawn=(1, 4))

    # World 3: Open with lava
    # fmt: off
    open_lava = [
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, _, _, _, _, _],
        [_, _, _, L, L, L, _, _],
        [_, _, _, _, _, _, _, _],
    ]
    # fmt: on
    configure_world_from_array(config, 3, open_lava, goals=[(7, 4)], spawn=(1, 4))

    # Allocate state and reset from config
    state = State.create(config)
    reset_flags = wp.ones(config.num_worlds, dtype=wp.int32)
    reset(state, reset_flags, config)
    wp.synchronize()

    print("Vectorized MDP: Auto-Reset Step Pattern")
    print(f"  Config: {config.num_worlds} worlds, {config.grid_width}x{config.grid_height} grid, max_goals={config.max_goals}")
    print()
    print("  step(state, action, config, obs, reward, done, info)")
    print("    -> moves, computes reward, auto-resets, returns new obs")
    print("    -> done=1 means episode just ended (obs is from new episode)")
    print("=" * 60)

    # Allocate output buffers
    obs_buf = Obs.create(config)
    info_buf = Info.create(config)
    action_mask_buf = ActionMask.create(config)
    reward_buf = wp.zeros(config.num_worlds, dtype=wp.float32)
    done_buf = wp.zeros(config.num_worlds, dtype=wp.int32)

    # Get initial observations and action mask
    obs(state, obs_buf, config)
    action_mask(state, action_mask_buf, config)
    wp.synchronize()

    print("\nInitial world layouts:")
    for i in range(config.num_worlds):
        print(f"\nWorld {i}:")
        print_grid(state, config, i)

    # Show action masks for initial positions
    ACTION_NAMES = ["up", "down", "left", "right"]
    print("\nInitial action masks (spawn at (1,4)):")
    mask_np = action_mask_buf.mask.numpy()
    for w in range(config.num_worlds):
        legal = [ACTION_NAMES[a] for a in range(NUM_ACTIONS) if mask_np[w, a] == 1]
        print(f"  World {w}: {legal}")

    # Navigate - step includes auto-reset
    actions = [
        ACTION_DOWN, ACTION_DOWN, ACTION_DOWN,
        ACTION_RIGHT, ACTION_RIGHT, ACTION_RIGHT, ACTION_RIGHT, ACTION_RIGHT,
        ACTION_UP, ACTION_UP, ACTION_UP,
        ACTION_RIGHT,
    ]

    print("\n" + "=" * 60)
    print("Navigating (step with auto-reset):")

    for i, a in enumerate(actions):
        action = wp.full(config.num_worlds, a, dtype=wp.int32)
        step(state, action, config, obs_buf, reward_buf, done_buf, info_buf)

        # Check if any world terminated
        dones = done_buf.numpy()
        rewards = reward_buf.numpy()
        if dones.any():
            for w in range(config.num_worlds):
                if dones[w]:
                    term_str = ["", "GOAL", "", "DEAD"][dones[w]]
                    print(f"  Step {i+1}: World {w} -> {term_str} (reward={rewards[w]:.1f}, auto-reset)")

    print("\nFinal positions (after auto-resets):")
    pos_x = state.pos.x.numpy()
    pos_y = state.pos.y.numpy()

    for i in range(config.num_worlds):
        print(f"  World {i}: pos=({pos_x[i]}, {pos_y[i]})")

    print("\nWorld 0 (maze with goal):")
    print_grid(state, config, 0)

    print("\nWorld 1 (maze with lava):")
    print_grid(state, config, 1)

    print("\nWorld 2 (multi-goal):")
    print_grid(state, config, 2)

    print("\nWorld 3 (open with lava):")
    print_grid(state, config, 3)
