"""Gridworld level registry.

Simple dictionary-based registry for reusable level configurations.

Usage:
    from envs import gridworld, gridworld_levels

    # List available levels
    print(gridworld_levels.list_levels())

    # Get dimensions for allocation
    w, h = gridworld_levels.get_level_dimensions("maze_simple")
    config = gridworld.Config.allocate(num_worlds=4, grid_width=w, grid_height=h)

    # Apply levels to worlds
    gridworld_levels.apply_level(config, 0, "maze_simple")
    gridworld_levels.apply_level(config, 1, "maze_lava")
"""

from envs import gridworld

# Terrain constants for readability
_ = gridworld.TERRAIN_EMPTY
W = gridworld.TERRAIN_WALL
L = gridworld.TERRAIN_LAVA

# =============================================================================
# Level Registry
# =============================================================================

LEVELS: dict[str, dict] = {}


def register_level(name: str, terrain: list[list[int]], goals: list[tuple[int, int]], spawn: tuple[int, int]):
    """Register a level configuration.

    Args:
        name: Unique level name
        terrain: 2D array [y][x] with 0=empty, 1=wall, 2=lava (y=0 is top row)
        goals: List of (x, y) goal positions
        spawn: (x, y) spawn position
    """
    LEVELS[name] = {
        "terrain": terrain,
        "goals": goals,
        "spawn": spawn,
    }


def get_level(name: str) -> dict:
    """Get level configuration by name.

    Returns:
        Dict with 'terrain', 'goals', 'spawn' keys

    Raises:
        KeyError: If level not found
    """
    if name not in LEVELS:
        raise KeyError(f"Level '{name}' not found. Available: {list_levels()}")
    return LEVELS[name]


def list_levels() -> list[str]:
    """List all registered level names."""
    return list(LEVELS.keys())


def get_level_dimensions(name: str) -> tuple[int, int]:
    """Get (width, height) for a level.

    Returns:
        (grid_width, grid_height) tuple
    """
    level = get_level(name)
    terrain = level["terrain"]
    height = len(terrain)
    width = len(terrain[0]) if terrain else 0
    return width, height


def apply_level(config: gridworld.Config, world_idx: int, level_name: str):
    """Apply a registered level to a world.

    Args:
        config: Gridworld Config struct
        world_idx: Which world to configure
        level_name: Registered level name
    """
    level = get_level(level_name)
    gridworld.configure_world_from_array(
        config,
        world_idx,
        level["terrain"],
        level["goals"],
        level["spawn"],
    )


# =============================================================================
# Built-in Levels (8x8)
# =============================================================================

# fmt: off

# Basic maze with single goal
register_level("maze_simple", [
    [_, _, _, _, _, _, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
], goals=[(7, 4)], spawn=(1, 4))

# Maze with lava trap
register_level("maze_lava", [
    [_, _, _, _, _, _, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, _, _, W, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, _, L, L, L, _, _],
    [_, _, _, _, _, _, _, _],
], goals=[(7, 4)], spawn=(1, 4))

# Horizontal wall barrier
register_level("simple_walls", [
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, W, W, W, W, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
], goals=[(7, 4), (7, 6), (7, 2)], spawn=(1, 4))

# Open area with lava hazard
register_level("open_lava", [
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, L, L, L, _, _],
    [_, _, _, _, _, _, _, _],
], goals=[(7, 4)], spawn=(1, 4))

# Empty baseline
register_level("empty_8x8", [
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
], goals=[(7, 7)], spawn=(0, 0))

# Tiny 3x3 for testing (2 steps to goal)
register_level("tiny_3x3", [
    [_, _, _],
    [_, _, _],
    [_, _, _],
], goals=[(2, 2)], spawn=(0, 0))

# Long narrow corridor
register_level("corridor", [
    [W, W, W, W, W, W, W, W],
    [W, W, W, W, W, W, W, W],
    [W, W, W, W, W, W, W, W],
    [_, _, _, _, _, _, _, _],
    [_, _, _, _, _, _, _, _],
    [W, W, W, W, W, W, W, W],
    [W, W, W, W, W, W, W, W],
    [W, W, W, W, W, W, W, W],
], goals=[(7, 4)], spawn=(0, 4))

# Delayed goal - agent in center, goal 5 right, wall 5 left
# 11x3 grid: top/bottom walls, single-row corridor
register_level("delayed_goal", [
    [W, W, W, W, W, W, W, W, W, W, W],
    [_, _, _, _, _, _, _, _, _, _, _],
    [W, W, W, W, W, W, W, W, W, W, W],
], goals=[(10, 1)], spawn=(5, 1))

# T-maze: lava left, goal right
# Agent spawns partway up stem, must choose left (death) or right (goal)
register_level("t_maze", [
    [L, _, _, _, _, _, _],  # top bar: lava left, goal at right
    [W, W, _, _, _, W, W],  # stem with walls
    [W, W, _, _, _, W, W],
    [W, W, _, _, _, W, W],
    [W, W, _, _, _, W, W],
], goals=[(6, 0)], spawn=(3, 2))

# 10x10 T-maze with lava hazards
# Wide stem, left branch has scattered lava leading to lava pit, right branch has goal
register_level("t_maze_lava", [
    [L, L, _, L, _, _, _, _, _, _],  # top bar: lava pit at far left, goal at far right
    [L, L, _, _, L, _, _, _, _, _],  # scattered lava in left path
    [W, W, W, _, _, _, _, _, W, W],  # T intersection
    [W, W, W, _, L, _, _, _, W, W],  # lava in stem
    [W, W, W, _, _, _, L, _, W, W],
    [W, W, W, L, _, _, _, _, W, W],
    [W, W, W, _, _, L, _, _, W, W],
    [W, W, W, _, _, _, _, L, W, W],
    [W, W, W, _, L, _, _, _, W, W],
    [W, W, W, _, _, _, _, _, W, W],  # bottom: spawn here
], goals=[(9, 0)], spawn=(5, 9))

# fmt: on


# =============================================================================
# Procedural Large Levels (for benchmarking)
# =============================================================================

def make_empty_level(width: int, height: int) -> dict:
    """Generate an empty level of arbitrary size.

    Spawn at (1, 1), goal at (width-2, height-2).
    """
    terrain = [[_ for _ in range(width)] for _ in range(height)]
    return {
        "terrain": terrain,
        "goals": [(width - 2, height - 2)],
        "spawn": (1, 1),
    }


def register_procedural_level(name: str, width: int, height: int):
    """Register a procedurally generated empty level."""
    level = make_empty_level(width, height)
    LEVELS[name] = level


# Register benchmark levels (empty grids of various sizes)
register_procedural_level("empty_32x32", 32, 32)
register_procedural_level("empty_64x64", 64, 64)
register_procedural_level("empty_128x128", 128, 128)
register_procedural_level("empty_256x256", 256, 256)
register_procedural_level("empty_512x512", 512, 512)
