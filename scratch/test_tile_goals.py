"""
Tile-based goal checking with proper data layout.

Reshape data so goals_x and goals_y are separate 2D arrays:
- goals_x: (num_worlds, max_goals)
- goals_y: (num_worlds, max_goals)

This allows tile_load(goals_x[world], shape=MAX_GOALS) to work cleanly.
"""

import warp as wp
import numpy as np
import time

wp.init()

NUM_WORLDS = 4096
MAX_GOALS = 32
ITERATIONS = 1000


# =============================================================================
# Approach 1: Loop-based (current pattern)
# =============================================================================

@wp.kernel
def check_goals_loop(pos_x: wp.array(dtype=wp.int32),
                     pos_y: wp.array(dtype=wp.int32),
                     goals_x: wp.array2d(dtype=wp.int32),
                     goals_y: wp.array2d(dtype=wp.int32),
                     goal_count: wp.array(dtype=wp.int32),
                     on_goal: wp.array(dtype=wp.int32)):
    world = wp.tid()
    px = pos_x[world]
    py = pos_y[world]

    result = wp.int32(0)  # dynamic variable
    for g in range(goal_count[world]):
        dx = goals_x[world, g] - px
        dy = goals_y[world, g] - py
        if (dx | dy) == 0:
            result = 1
    on_goal[world] = result


# =============================================================================
# Approach 2: Tile-based
# =============================================================================

@wp.func
def is_zero(x: wp.int32) -> wp.int32:
    return wp.where(x == 0, 1, 0)


@wp.kernel
def check_goals_tiled(pos_x: wp.array(dtype=wp.int32),
                      pos_y: wp.array(dtype=wp.int32),
                      goals_x: wp.array2d(dtype=wp.int32),
                      goals_y: wp.array2d(dtype=wp.int32),
                      on_goal: wp.array(dtype=wp.int32)):
    world = wp.tid()

    # Broadcast: all threads in block read same pos
    px = pos_x[world]
    py = pos_y[world]

    # Load goals as tiles - each thread gets one goal
    gx = wp.tile_load(goals_x[world], shape=MAX_GOALS)
    gy = wp.tile_load(goals_y[world], shape=MAX_GOALS)

    # Create pos tiles with matching shape (broadcast via tile arithmetic)
    px_tile = wp.tile_ones(shape=MAX_GOALS, dtype=wp.int32) * px
    py_tile = wp.tile_ones(shape=MAX_GOALS, dtype=wp.int32) * py

    # Compute diffs using tile arithmetic
    dx = gx - px_tile
    dy = gy - py_tile

    # OR the diffs - if both are 0, result is 0
    diff_or = dx | dy  # This might not work as tile op

    # Check for zeros
    matches = wp.tile_map(is_zero, diff_or)

    # Reduce: any match in the block?
    any_match = wp.tile_max(matches)

    # Store result
    wp.tile_store(on_goal, any_match, offset=world)


# =============================================================================
# Approach 3: 2D atomic (for comparison)
# =============================================================================

@wp.kernel
def check_goals_2d(pos_x: wp.array(dtype=wp.int32),
                   pos_y: wp.array(dtype=wp.int32),
                   goals_x: wp.array2d(dtype=wp.int32),
                   goals_y: wp.array2d(dtype=wp.int32),
                   goal_count: wp.array(dtype=wp.int32),
                   on_goal: wp.array(dtype=wp.int32)):
    world, g = wp.tid()

    if g < goal_count[world]:
        dx = goals_x[world, g] - pos_x[world]
        dy = goals_y[world, g] - pos_y[world]
        if (dx | dy) == 0:
            wp.atomic_max(on_goal, world, 1)


@wp.kernel
def clear_array(arr: wp.array(dtype=wp.int32)):
    arr[wp.tid()] = 0


# =============================================================================
# Test
# =============================================================================

def main():
    print(f"Tile-based goal checking")
    print(f"NUM_WORLDS={NUM_WORLDS}, MAX_GOALS={MAX_GOALS}")
    print("=" * 60)

    # Create data with separate x/y arrays
    pos_x = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    pos_y = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    goals_x = wp.zeros((NUM_WORLDS, MAX_GOALS), dtype=wp.int32)
    goals_y = wp.zeros((NUM_WORLDS, MAX_GOALS), dtype=wp.int32)
    goal_count = wp.zeros(NUM_WORLDS, dtype=wp.int32)

    # Setup: agent at (5,5), goals scattered, some matching
    @wp.kernel
    def setup(pos_x: wp.array(dtype=wp.int32),
              pos_y: wp.array(dtype=wp.int32),
              goals_x: wp.array2d(dtype=wp.int32),
              goals_y: wp.array2d(dtype=wp.int32),
              goal_count: wp.array(dtype=wp.int32)):
        world = wp.tid()
        pos_x[world] = 5
        pos_y[world] = 5
        goal_count[world] = MAX_GOALS

        for g in range(MAX_GOALS):
            goals_x[world, g] = g
            goals_y[world, g] = g

        # Every 10th world has a matching goal
        if world % 10 == 0:
            goals_x[world, MAX_GOALS // 2] = 5
            goals_y[world, MAX_GOALS // 2] = 5

    wp.launch(setup, dim=NUM_WORLDS, inputs=[pos_x, pos_y, goals_x, goals_y, goal_count])
    wp.synchronize()

    # Output buffers
    on_goal_loop = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    on_goal_tiled = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    on_goal_2d = wp.zeros(NUM_WORLDS, dtype=wp.int32)

    # Test correctness
    print("\nTesting correctness...")

    # Loop
    wp.launch(check_goals_loop, dim=NUM_WORLDS,
              inputs=[pos_x, pos_y, goals_x, goals_y, goal_count, on_goal_loop])

    # Tiled
    try:
        wp.launch_tiled(check_goals_tiled, dim=NUM_WORLDS,
                        inputs=[pos_x, pos_y, goals_x, goals_y, on_goal_tiled],
                        block_dim=MAX_GOALS)
        tiled_works = True
    except Exception as e:
        print(f"Tiled failed: {e}")
        import traceback
        traceback.print_exc()
        tiled_works = False

    # 2D atomic
    wp.launch(clear_array, dim=NUM_WORLDS, inputs=[on_goal_2d])
    wp.launch(check_goals_2d, dim=(NUM_WORLDS, MAX_GOALS),
              inputs=[pos_x, pos_y, goals_x, goals_y, goal_count, on_goal_2d])

    wp.synchronize()

    loop_np = on_goal_loop.numpy()
    print(f"Loop: {loop_np.sum()} worlds on goal")

    atomic_np = on_goal_2d.numpy()
    print(f"2D atomic: {atomic_np.sum()} worlds on goal")

    if tiled_works:
        tiled_np = on_goal_tiled.numpy()
        print(f"Tiled: {tiled_np.sum()} worlds on goal")

        if (loop_np == tiled_np).all():
            print("PASS: Tiled matches loop")
        else:
            print("FAIL: Mismatch")
            mismatches = np.where(loop_np != tiled_np)[0]
            print(f"  First mismatch at world {mismatches[0]}: loop={loop_np[mismatches[0]]}, tiled={tiled_np[mismatches[0]]}")

    # Benchmark
    if tiled_works:
        print("\n" + "=" * 60)
        print("Benchmarking...")

        # Warmup
        for _ in range(50):
            wp.launch(check_goals_loop, dim=NUM_WORLDS,
                      inputs=[pos_x, pos_y, goals_x, goals_y, goal_count, on_goal_loop])
            wp.launch_tiled(check_goals_tiled, dim=NUM_WORLDS,
                            inputs=[pos_x, pos_y, goals_x, goals_y, on_goal_tiled],
                            block_dim=MAX_GOALS)
            wp.launch(clear_array, dim=NUM_WORLDS, inputs=[on_goal_2d])
            wp.launch(check_goals_2d, dim=(NUM_WORLDS, MAX_GOALS),
                      inputs=[pos_x, pos_y, goals_x, goals_y, goal_count, on_goal_2d])
        wp.synchronize()

        # Loop
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            wp.launch(check_goals_loop, dim=NUM_WORLDS,
                      inputs=[pos_x, pos_y, goals_x, goals_y, goal_count, on_goal_loop])
        wp.synchronize()
        loop_time = (time.perf_counter() - start) / ITERATIONS * 1e6

        # Tiled
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            wp.launch_tiled(check_goals_tiled, dim=NUM_WORLDS,
                            inputs=[pos_x, pos_y, goals_x, goals_y, on_goal_tiled],
                            block_dim=MAX_GOALS)
        wp.synchronize()
        tiled_time = (time.perf_counter() - start) / ITERATIONS * 1e6

        # 2D atomic
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            wp.launch(clear_array, dim=NUM_WORLDS, inputs=[on_goal_2d])
            wp.launch(check_goals_2d, dim=(NUM_WORLDS, MAX_GOALS),
                      inputs=[pos_x, pos_y, goals_x, goals_y, goal_count, on_goal_2d])
        wp.synchronize()
        atomic_time = (time.perf_counter() - start) / ITERATIONS * 1e6

        print(f"\nResults ({NUM_WORLDS} worlds, {MAX_GOALS} goals each):")
        print(f"  Loop:      {loop_time:.2f} µs")
        print(f"  Tiled:     {tiled_time:.2f} µs")
        print(f"  2D atomic: {atomic_time:.2f} µs")

        fastest = min(loop_time, tiled_time, atomic_time)
        print(f"\nRelative:")
        print(f"  Loop:      {loop_time/fastest:.2f}x")
        print(f"  Tiled:     {tiled_time/fastest:.2f}x")
        print(f"  2D atomic: {atomic_time/fastest:.2f}x")


if __name__ == "__main__":
    main()
