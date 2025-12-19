"""Debug the goal-checking kernel with strided views."""

import warp as wp
import numpy as np

wp.init()

NUM_WORLDS = 20
MAX_GOALS = 32

@wp.func
def is_zero(x: wp.int32) -> wp.int32:
    return wp.where(x == 0, 1, 0)


@wp.kernel
def check_goals_strided(pos_x: wp.array(dtype=wp.int32),
                        pos_y: wp.array(dtype=wp.int32),
                        goals_x: wp.array2d(dtype=wp.int32),
                        goals_y: wp.array2d(dtype=wp.int32),
                        on_goal: wp.array(dtype=wp.int32)):
    world = wp.tid()

    px = pos_x[world]
    py = pos_y[world]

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


@wp.kernel
def setup_test(pos_x: wp.array(dtype=wp.int32),
               pos_y: wp.array(dtype=wp.int32),
               goals_data: wp.array3d(dtype=wp.int32)):
    world = wp.tid()

    # Agent at (5, 5)
    pos_x[world] = 5
    pos_y[world] = 5

    # Goals scattered - none match by default
    # Use g+100 to ensure no goals at (5,5) by default
    for g in range(MAX_GOALS):
        goals_data[world, g, 0] = g + 100  # x = 100,101,102,...
        goals_data[world, g, 1] = g + 100  # y = 100,101,102,...

    # Every 10th world has matching goal at index MAX_GOALS//2
    if world % 10 == 0:
        goals_data[world, MAX_GOALS // 2, 0] = 5  # x = 5
        goals_data[world, MAX_GOALS // 2, 1] = 5  # y = 5


def main():
    pos_x = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    pos_y = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    goals_data = wp.zeros((NUM_WORLDS, MAX_GOALS, 2), dtype=wp.int32)

    goals_x = goals_data[:, :, 0]
    goals_y = goals_data[:, :, 1]

    wp.launch(setup_test, dim=NUM_WORLDS, inputs=[pos_x, pos_y, goals_data])
    wp.synchronize()

    print("Setup complete:")
    print(f"  pos_x: {pos_x.numpy()[:10]}")
    print(f"  pos_y: {pos_y.numpy()[:10]}")

    # Check goals for a few worlds
    g_np = goals_data.numpy()
    for w in [0, 1, 5, 10]:
        print(f"\n  World {w} goals:")
        print(f"    x = {g_np[w, :, 0]}")
        print(f"    y = {g_np[w, :, 1]}")
        # Find matching
        for g in range(MAX_GOALS):
            if g_np[w, g, 0] == 5 and g_np[w, g, 1] == 5:
                print(f"    MATCH at goal index {g}")

    # Check strided views
    print(f"\n  goals_x via strided view:")
    gx_np = goals_x.numpy()
    for w in [0, 1]:
        print(f"    world {w}: {gx_np[w]}")

    # Run goal check
    on_goal = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    wp.launch_tiled(check_goals_strided, dim=NUM_WORLDS,
                    inputs=[pos_x, pos_y, goals_x, goals_y, on_goal],
                    block_dim=MAX_GOALS)
    wp.synchronize()

    result = on_goal.numpy()
    print(f"\nGoal check result:")
    print(f"  {result}")

    expected = np.zeros(NUM_WORLDS, dtype=np.int32)
    expected[::10] = 1

    print(f"\nExpected:")
    print(f"  {expected}")

    if np.array_equal(result, expected):
        print("\nSUCCESS!")
    else:
        print("\nFAILED!")
        mismatches = np.where(result != expected)[0]
        print(f"  Mismatches at worlds: {mismatches}")


if __name__ == "__main__":
    main()
