"""Test: Can tile_load work with strided array views?"""

import warp as wp
import numpy as np

wp.init()

TILE_SIZE = 8

@wp.kernel
def fill_3d(data: wp.array3d(dtype=wp.int32)):
    i, j = wp.tid()
    data[i, j, 0] = 1  # x
    data[i, j, 1] = 2  # y


@wp.kernel
def test_tile_sum(data: wp.array2d(dtype=wp.int32), out: wp.array(dtype=wp.int32)):
    i = wp.tid()
    t = wp.tile_load(data[i], shape=TILE_SIZE)
    s = wp.tile_sum(t)
    wp.tile_store(out, s, offset=i)


def main():
    # Create 3D array
    data_3d = wp.zeros((4, 8, 2), dtype=wp.int32)

    # Fill: x=1, y=2
    wp.launch(fill_3d, dim=(4, 8), inputs=[data_3d])
    wp.synchronize()

    print(f"data_3d:\n{data_3d.numpy()}")

    # Create strided views
    x_view = data_3d[:, :, 0]
    y_view = data_3d[:, :, 1]

    print(f"\nx_view shape: {x_view.shape}, strides: {x_view.strides}")
    print(f"y_view shape: {y_view.shape}, strides: {y_view.strides}")
    print(f"x_view:\n{x_view.numpy()}")

    # Test tile_load with strided view
    out = wp.zeros(4, dtype=wp.int32)

    try:
        wp.launch_tiled(test_tile_sum, dim=4, inputs=[x_view, out], block_dim=TILE_SIZE)
        wp.synchronize()
        print(f"\nResult: {out.numpy()}")
        print(f"Expected: [8, 8, 8, 8] (sum of 8 ones per row)")

        if (out.numpy() == 8).all():
            print("SUCCESS: Strided tile_load works!")
        else:
            print("FAILED: Wrong values")
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
