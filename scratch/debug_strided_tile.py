"""Debug strided tile_load behavior with 3D arrays."""

import warp as wp
import numpy as np

wp.init()

NUM_WORLDS = 4
MAX_GOALS = 8

@wp.kernel
def fill_goals(goals: wp.array3d(dtype=wp.int32)):
    world = wp.tid()
    for g in range(MAX_GOALS):
        goals[world, g, 0] = world * 100 + g  # x = world*100 + goal_index
        goals[world, g, 1] = world * 100 + g + 1000  # y = world*100 + goal_index + 1000

@wp.kernel
def read_strided_view(goals_x: wp.array2d(dtype=wp.int32),
                      out: wp.array2d(dtype=wp.int32)):
    """Regular read without tile_load."""
    world, g = wp.tid()
    out[world, g] = goals_x[world, g]


@wp.kernel
def tile_read_strided(goals_x: wp.array2d(dtype=wp.int32),
                      out: wp.array2d(dtype=wp.int32)):
    """Tile_load read."""
    world = wp.tid()
    t = wp.tile_load(goals_x[world], shape=MAX_GOALS)
    wp.tile_store(out[world], t)


def main():
    goals = wp.zeros((NUM_WORLDS, MAX_GOALS, 2), dtype=wp.int32)
    wp.launch(fill_goals, dim=NUM_WORLDS, inputs=[goals])
    wp.synchronize()

    print("Original 3D goals array:")
    g_np = goals.numpy()
    for w in range(NUM_WORLDS):
        print(f"  world {w}: x={g_np[w, :, 0]}, y={g_np[w, :, 1]}")

    goals_x = goals[:, :, 0]  # strided view
    goals_y = goals[:, :, 1]

    print(f"\nStrided view info:")
    print(f"  goals shape: {goals.shape}, strides: {goals.strides}")
    print(f"  goals_x shape: {goals_x.shape}, strides: {goals_x.strides}")
    print(f"  goals_y shape: {goals_y.shape}, strides: {goals_y.strides}")
    print(f"  goals ptr: {goals.ptr}")
    print(f"  goals_x ptr: {goals_x.ptr}")
    print(f"  goals_y ptr: {goals_y.ptr}")

    print("\nDirect .numpy() on strided views:")
    print(f"  goals_x:\n{goals_x.numpy()}")
    print(f"  goals_y:\n{goals_y.numpy()}")

    # Test regular read
    out_regular = wp.zeros((NUM_WORLDS, MAX_GOALS), dtype=wp.int32)
    wp.launch(read_strided_view, dim=(NUM_WORLDS, MAX_GOALS), inputs=[goals_x, out_regular])
    wp.synchronize()

    print("\nRegular kernel read of goals_x:")
    print(f"{out_regular.numpy()}")

    # Test tile read
    out_tile = wp.zeros((NUM_WORLDS, MAX_GOALS), dtype=wp.int32)
    wp.launch_tiled(tile_read_strided, dim=NUM_WORLDS, inputs=[goals_x, out_tile], block_dim=MAX_GOALS)
    wp.synchronize()

    print("\nTile kernel read of goals_x:")
    print(f"{out_tile.numpy()}")

    # Compare
    if np.array_equal(out_regular.numpy(), out_tile.numpy()):
        print("\nSUCCESS: Regular and tile reads match!")
    else:
        print("\nFAILED: Regular and tile reads differ!")
        diff = out_regular.numpy() != out_tile.numpy()
        print(f"  Differences at: {np.where(diff)}")


if __name__ == "__main__":
    main()
