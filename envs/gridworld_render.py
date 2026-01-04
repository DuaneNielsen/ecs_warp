"""ASCII rendering functions for gridworld environment."""

from typing import Optional
from envs.gridworld import State, Config, TERRAIN_WALL, TERRAIN_LAVA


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


class ASCIIRenderer:
    """Stateful ASCII renderer for gridworld.

    Conforms to the renderer interface: render(state) -> str

    Args:
        config: Gridworld config
        grid_cols: Columns for tiled layout (default: auto from num_worlds)
        **kwargs: Ignored (for compatibility with GPU renderer kwargs like tile_size, title)
    """

    def __init__(
        self,
        config: Config,
        grid_cols: Optional[int] = None,
        **kwargs,  # Accept and ignore GPU renderer kwargs (tile_size, title, etc.)
    ):
        self.config = config
        # Auto-calculate layout from num_worlds (same as GPU renderer)
        import math
        if grid_cols is None:
            grid_cols = int(math.ceil(math.sqrt(config.num_worlds)))
        self.cols = grid_cols
        self.rows = int(math.ceil(config.num_worlds / grid_cols))

    def render(self, state: State) -> str:
        """Render state to ASCII string (tiled layout).

        Args:
            state: Current gridworld state

        Returns:
            ASCII string representation
        """
        return render_tiled(state, self.config, self.rows, self.cols)

    def is_running(self) -> bool:
        """ASCII renderer is always 'running' (no window to close)."""
        return True

    def close(self):
        """No-op for ASCII renderer."""
        pass
