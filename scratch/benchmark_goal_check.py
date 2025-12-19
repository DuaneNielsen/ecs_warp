"""Benchmark: Loop vs Tiled goal checking."""

import warp as wp
import time

wp.init()

NUM_WORLDS = 4096
MAX_GOALS = 256  # larger still
ITERATIONS = 1000

X = 0
Y = 1


# =============================================================================
# Data structures
# =============================================================================

@wp.struct
class Positions:
    data: wp.array3d(dtype=wp.int32)
    x: wp.array2d(dtype=wp.int32)
    y: wp.array2d(dtype=wp.int32)
    count: wp.array(dtype=wp.int32)

    @staticmethod
    def create(num_worlds: int, max_count: int = 1) -> 'Positions':
        pos = Positions()
        pos.data = wp.zeros((num_worlds, max_count, 2), dtype=wp.int32)
        pos.x = pos.data[:, :, 0]
        pos.y = pos.data[:, :, 1]
        pos.count = wp.zeros(num_worlds, dtype=wp.int32)
        return pos


# =============================================================================
# Loop version
# =============================================================================

@wp.func
def is_on_goal_loop(goals: Positions, world_idx: int, px: int, py: int) -> int:
    for g in range(goals.count[world_idx]):
        dx = goals.x[world_idx, g] - px
        dy = goals.y[world_idx, g] - py
        if (dx | dy) == 0:
            return 1
    return 0


@wp.kernel
def check_goals_loop(pos: Positions, goals: Positions, on_goal: wp.array(dtype=wp.int32)):
    i = wp.tid()
    on_goal[i] = is_on_goal_loop(goals, i, pos.x[i, 0], pos.y[i, 0])


# =============================================================================
# Tiled version
# =============================================================================

@wp.func
def is_zero(x: wp.int32) -> wp.int32:
    return wp.where(x == 0, 1, 0)


@wp.kernel
def check_goals_tiled(
    pos_x: wp.array2d(dtype=wp.int32),
    pos_y: wp.array2d(dtype=wp.int32),
    goals_x: wp.array2d(dtype=wp.int32),
    goals_y: wp.array2d(dtype=wp.int32),
    on_goal: wp.array(dtype=wp.int32),
):
    world = wp.tid()

    px = pos_x[world, 0]
    py = pos_y[world, 0]

    gx = wp.tile_load(goals_x[world], shape=MAX_GOALS)
    gy = wp.tile_load(goals_y[world], shape=MAX_GOALS)

    px_tile = wp.tile_ones(shape=MAX_GOALS, dtype=wp.int32) * px
    py_tile = wp.tile_ones(shape=MAX_GOALS, dtype=wp.int32) * py

    dx = gx - px_tile
    dy = gy - py_tile
    diff_or = dx | dy

    matches = wp.tile_map(is_zero, diff_or)
    any_match = wp.tile_max(matches)

    wp.tile_store(on_goal, any_match, offset=world)


# =============================================================================
# Benchmark
# =============================================================================

def main():
    print(f"Goal Checking Benchmark")
    print(f"NUM_WORLDS={NUM_WORLDS}, MAX_GOALS={MAX_GOALS}")
    print("=" * 60)

    # Setup data
    pos = Positions.create(NUM_WORLDS, 1)
    goals = Positions.create(NUM_WORLDS, MAX_GOALS)
    on_goal_loop = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    on_goal_tiled = wp.zeros(NUM_WORLDS, dtype=wp.int32)

    # Initialize: agent at (5, 5), goals scattered, every 10th world has match
    @wp.kernel
    def setup(pos: Positions, goals: Positions):
        i = wp.tid()
        pos.x[i, 0] = 5
        pos.y[i, 0] = 5
        goals.count[i] = MAX_GOALS

        for g in range(MAX_GOALS):
            goals.x[i, g] = g + 100  # no match by default
            goals.y[i, g] = g + 100

        if i % 10 == 0:
            goals.x[i, MAX_GOALS // 2] = 5
            goals.y[i, MAX_GOALS // 2] = 5

    wp.launch(setup, dim=NUM_WORLDS, inputs=[pos, goals])
    wp.synchronize()

    # Correctness check
    wp.launch(check_goals_loop, dim=NUM_WORLDS, inputs=[pos, goals, on_goal_loop])
    wp.launch_tiled(check_goals_tiled, dim=NUM_WORLDS,
                    inputs=[pos.x, pos.y, goals.x, goals.y, on_goal_tiled],
                    block_dim=MAX_GOALS)
    wp.synchronize()

    loop_np = on_goal_loop.numpy()
    tiled_np = on_goal_tiled.numpy()

    print(f"\nCorrectness check:")
    print(f"  Loop:  {loop_np.sum()} worlds on goal")
    print(f"  Tiled: {tiled_np.sum()} worlds on goal")

    if (loop_np == tiled_np).all():
        print("  PASS: Results match")
    else:
        print("  FAIL: Results differ")
        return

    # Warmup
    for _ in range(50):
        wp.launch(check_goals_loop, dim=NUM_WORLDS, inputs=[pos, goals, on_goal_loop])
        wp.launch_tiled(check_goals_tiled, dim=NUM_WORLDS,
                        inputs=[pos.x, pos.y, goals.x, goals.y, on_goal_tiled],
                        block_dim=MAX_GOALS)
    wp.synchronize()

    # Benchmark loop
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        wp.launch(check_goals_loop, dim=NUM_WORLDS, inputs=[pos, goals, on_goal_loop])
    wp.synchronize()
    loop_time = (time.perf_counter() - start) / ITERATIONS * 1e6

    # Benchmark tiled
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        wp.launch_tiled(check_goals_tiled, dim=NUM_WORLDS,
                        inputs=[pos.x, pos.y, goals.x, goals.y, on_goal_tiled],
                        block_dim=MAX_GOALS)
    wp.synchronize()
    tiled_time = (time.perf_counter() - start) / ITERATIONS * 1e6

    print(f"\nPerformance ({ITERATIONS} iterations):")
    print(f"  Loop:  {loop_time:.2f} µs")
    print(f"  Tiled: {tiled_time:.2f} µs")

    speedup = loop_time / tiled_time
    print(f"\n  Tiled is {speedup:.2f}x {'faster' if speedup > 1 else 'slower'}")


if __name__ == "__main__":
    main()
