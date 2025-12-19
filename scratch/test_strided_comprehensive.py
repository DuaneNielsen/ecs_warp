"""
Comprehensive validation of strided views for ECS pattern.

Tests:
1. Pointer identity and offset correctness
2. Cross-view visibility (write x, read via original)
3. Bidirectional mutation (write both x and y)
4. Large scale (4096+ worlds)
5. Concurrent writes to different components (no race)
6. tile_load with strided views at scale
7. Write-then-read consistency via tile operations
"""

import warp as wp
import numpy as np

wp.init()

NUM_WORLDS = 4096
MAX_ENTITIES = 32


# =============================================================================
# Test 1: Pointer arithmetic at scale
# =============================================================================

def test_pointer_arithmetic():
    print("=" * 60)
    print("Test 1: Pointer arithmetic at scale")

    data = wp.zeros((NUM_WORLDS, MAX_ENTITIES, 2), dtype=wp.int32)
    x_view = data[:, :, 0]
    y_view = data[:, :, 1]

    # Check pointer relationships
    assert x_view.ptr == data.ptr, "x_view should start at same address"
    assert y_view.ptr == data.ptr + 4, f"y_view should be +4 bytes, got {y_view.ptr - data.ptr}"

    # Check strides
    expected_stride_0 = MAX_ENTITIES * 2 * 4  # worlds stride: entities * 2 * sizeof(int32)
    expected_stride_1 = 2 * 4  # entities stride: 2 * sizeof(int32)

    assert x_view.strides[0] == expected_stride_0, f"x stride[0]: expected {expected_stride_0}, got {x_view.strides[0]}"
    assert x_view.strides[1] == expected_stride_1, f"x stride[1]: expected {expected_stride_1}, got {x_view.strides[1]}"
    assert y_view.strides == x_view.strides, "x and y should have same strides"

    print(f"  data ptr:   {data.ptr}")
    print(f"  x_view ptr: {x_view.ptr} (offset: {x_view.ptr - data.ptr})")
    print(f"  y_view ptr: {y_view.ptr} (offset: {y_view.ptr - data.ptr})")
    print(f"  strides: {x_view.strides}")
    print("  PASS")


# =============================================================================
# Test 2: Cross-view visibility
# =============================================================================

@wp.kernel
def fill_x(x: wp.array2d(dtype=wp.int32), val: int):
    i, j = wp.tid()
    x[i, j] = val

@wp.kernel
def fill_y(y: wp.array2d(dtype=wp.int32), val: int):
    i, j = wp.tid()
    y[i, j] = val


def test_cross_view_visibility():
    print("=" * 60)
    print("Test 2: Cross-view visibility")

    data = wp.zeros((NUM_WORLDS, MAX_ENTITIES, 2), dtype=wp.int32)
    x_view = data[:, :, 0]
    y_view = data[:, :, 1]

    # Write via x_view
    wp.launch(fill_x, dim=(NUM_WORLDS, MAX_ENTITIES), inputs=[x_view, 42])
    wp.synchronize()

    # Read via original array
    data_np = data.numpy()
    assert (data_np[:, :, 0] == 42).all(), "x component should be 42"
    assert (data_np[:, :, 1] == 0).all(), "y component should still be 0"

    # Write via y_view
    wp.launch(fill_y, dim=(NUM_WORLDS, MAX_ENTITIES), inputs=[y_view, 99])
    wp.synchronize()

    # Read via original
    data_np = data.numpy()
    assert (data_np[:, :, 0] == 42).all(), "x component should still be 42"
    assert (data_np[:, :, 1] == 99).all(), "y component should be 99"

    # Verify via views
    assert (x_view.numpy() == 42).all(), "x_view should read 42"
    assert (y_view.numpy() == 99).all(), "y_view should read 99"

    print("  Write x=42 via x_view, y=99 via y_view")
    print(f"  data[0,0,:] = {data_np[0, 0, :]}")
    print("  PASS")


# =============================================================================
# Test 3: Concurrent writes to different components
# =============================================================================

@wp.kernel
def write_both_components(x: wp.array2d(dtype=wp.int32),
                          y: wp.array2d(dtype=wp.int32)):
    """Each thread writes to both x and y - tests no race between components."""
    i, j = wp.tid()
    x[i, j] = i * 1000 + j
    y[i, j] = i * 1000 + j + 500000


def test_concurrent_writes():
    print("=" * 60)
    print("Test 3: Concurrent writes to different components")

    data = wp.zeros((NUM_WORLDS, MAX_ENTITIES, 2), dtype=wp.int32)
    x_view = data[:, :, 0]
    y_view = data[:, :, 1]

    wp.launch(write_both_components, dim=(NUM_WORLDS, MAX_ENTITIES),
              inputs=[x_view, y_view])
    wp.synchronize()

    data_np = data.numpy()

    # Verify pattern
    errors = 0
    for i in range(min(10, NUM_WORLDS)):  # spot check
        for j in range(min(10, MAX_ENTITIES)):
            expected_x = i * 1000 + j
            expected_y = i * 1000 + j + 500000
            if data_np[i, j, 0] != expected_x:
                errors += 1
            if data_np[i, j, 1] != expected_y:
                errors += 1

    # Full check
    for i in range(NUM_WORLDS):
        for j in range(MAX_ENTITIES):
            expected_x = i * 1000 + j
            expected_y = i * 1000 + j + 500000
            assert data_np[i, j, 0] == expected_x, f"x[{i},{j}] wrong"
            assert data_np[i, j, 1] == expected_y, f"y[{i},{j}] wrong"

    print(f"  Wrote unique values to {NUM_WORLDS * MAX_ENTITIES} x and y elements")
    print(f"  Sample data[5,10,:] = {data_np[5, 10, :]} (expected [5010, 505010])")
    print("  PASS")


# =============================================================================
# Test 4: tile_load with strided views at scale
# =============================================================================

TILE_SIZE = 32

@wp.kernel
def tile_sum_strided(data: wp.array2d(dtype=wp.int32),
                     output: wp.array(dtype=wp.int32)):
    world = wp.tid()
    t = wp.tile_load(data[world], shape=TILE_SIZE)
    s = wp.tile_sum(t)
    wp.tile_store(output, s, offset=world)


def test_tile_load_strided():
    print("=" * 60)
    print("Test 4: tile_load with strided views at scale")

    data = wp.zeros((NUM_WORLDS, TILE_SIZE, 2), dtype=wp.int32)
    x_view = data[:, :, 0]
    y_view = data[:, :, 1]

    # Fill with known values
    @wp.kernel
    def fill_pattern(x: wp.array2d(dtype=wp.int32), y: wp.array2d(dtype=wp.int32)):
        i, j = wp.tid()
        x[i, j] = 1  # x always 1
        y[i, j] = 2  # y always 2

    wp.launch(fill_pattern, dim=(NUM_WORLDS, TILE_SIZE), inputs=[x_view, y_view])
    wp.synchronize()

    # tile_load on x_view - should sum to TILE_SIZE (32 ones)
    out_x = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    wp.launch_tiled(tile_sum_strided, dim=NUM_WORLDS, inputs=[x_view, out_x], block_dim=TILE_SIZE)
    wp.synchronize()

    # tile_load on y_view - should sum to 2*TILE_SIZE (32 twos = 64)
    out_y = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    wp.launch_tiled(tile_sum_strided, dim=NUM_WORLDS, inputs=[y_view, out_y], block_dim=TILE_SIZE)
    wp.synchronize()

    out_x_np = out_x.numpy()
    out_y_np = out_y.numpy()

    assert (out_x_np == TILE_SIZE).all(), f"x sums wrong: {out_x_np[:5]}"
    assert (out_y_np == 2 * TILE_SIZE).all(), f"y sums wrong: {out_y_np[:5]}"

    print(f"  x_view tile_sum results: {out_x_np[:5]}... (expected {TILE_SIZE})")
    print(f"  y_view tile_sum results: {out_y_np[:5]}... (expected {2*TILE_SIZE})")
    print("  PASS")


# =============================================================================
# Test 5: tile_store via strided view
# =============================================================================

@wp.kernel
def tile_fill_via_store(data: wp.array2d(dtype=wp.int32), val: int):
    world = wp.tid()
    t = wp.tile_ones(shape=TILE_SIZE, dtype=wp.int32) * val
    wp.tile_store(data[world], t)


def test_tile_store_strided():
    print("=" * 60)
    print("Test 5: tile_store via strided view")

    data = wp.zeros((NUM_WORLDS, TILE_SIZE, 2), dtype=wp.int32)
    x_view = data[:, :, 0]
    y_view = data[:, :, 1]

    # tile_store to x_view
    wp.launch_tiled(tile_fill_via_store, dim=NUM_WORLDS, inputs=[x_view, 77], block_dim=TILE_SIZE)
    wp.synchronize()

    data_np = data.numpy()
    assert (data_np[:, :, 0] == 77).all(), "x should be 77"
    assert (data_np[:, :, 1] == 0).all(), "y should still be 0"

    # tile_store to y_view
    wp.launch_tiled(tile_fill_via_store, dim=NUM_WORLDS, inputs=[y_view, 88], block_dim=TILE_SIZE)
    wp.synchronize()

    data_np = data.numpy()
    assert (data_np[:, :, 0] == 77).all(), "x should still be 77"
    assert (data_np[:, :, 1] == 88).all(), "y should be 88"

    print(f"  tile_store x=77, y=88 via strided views")
    print(f"  data[0,:5,:] = {data_np[0, :5, :]}")
    print("  PASS")


# =============================================================================
# Test 6: Real goal-checking pattern with strided views
# =============================================================================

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


def test_goal_checking_strided():
    print("=" * 60)
    print("Test 6: Goal-checking pattern with strided views")

    # Setup: separate 1D arrays for pos (simpler), 3D storage for goals with views
    pos_x = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    pos_y = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    goals_data = wp.zeros((NUM_WORLDS, MAX_GOALS, 2), dtype=wp.int32)

    goals_x = goals_data[:, :, 0]  # 2D strided view
    goals_y = goals_data[:, :, 1]  # 2D strided view

    # Setup kernel
    @wp.kernel
    def setup_goal_test(pos_x: wp.array(dtype=wp.int32),
                        pos_y: wp.array(dtype=wp.int32),
                        goals_data: wp.array3d(dtype=wp.int32)):
        world = wp.tid()

        # Agent at (5, 5)
        pos_x[world] = 5
        pos_y[world] = 5

        # Goals scattered - use g+100 to avoid coincidental matches
        for g in range(MAX_GOALS):
            goals_data[world, g, 0] = g + 100
            goals_data[world, g, 1] = g + 100

        # Every 10th world has matching goal
        if world % 10 == 0:
            goals_data[world, MAX_GOALS // 2, 0] = 5
            goals_data[world, MAX_GOALS // 2, 1] = 5

    wp.launch(setup_goal_test, dim=NUM_WORLDS, inputs=[pos_x, pos_y, goals_data])
    wp.synchronize()

    # Run goal check with strided views
    on_goal = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    wp.launch_tiled(check_goals_strided, dim=NUM_WORLDS,
                    inputs=[pos_x, pos_y, goals_x, goals_y, on_goal],
                    block_dim=MAX_GOALS)
    wp.synchronize()

    result = on_goal.numpy()
    expected_matches = NUM_WORLDS // 10
    actual_matches = result.sum()

    # Verify specific worlds
    for w in range(NUM_WORLDS):
        expected = 1 if w % 10 == 0 else 0
        assert result[w] == expected, f"world {w}: expected {expected}, got {result[w]}"

    print(f"  {actual_matches} worlds on goal (expected {expected_matches})")
    print(f"  Sample: worlds 0,1,10,11 = {result[0], result[1], result[10], result[11]}")
    print("  PASS")


# =============================================================================
# Test 7: Memory consistency under repeated read/write cycles
# =============================================================================

def test_memory_consistency():
    print("=" * 60)
    print("Test 7: Memory consistency under repeated read/write cycles")

    data = wp.zeros((NUM_WORLDS, MAX_ENTITIES, 2), dtype=wp.int32)
    x_view = data[:, :, 0]
    y_view = data[:, :, 1]

    for cycle in range(10):
        # Write x
        wp.launch(fill_x, dim=(NUM_WORLDS, MAX_ENTITIES), inputs=[x_view, cycle])
        wp.synchronize()

        # Verify via original
        assert (data.numpy()[:, :, 0] == cycle).all(), f"cycle {cycle}: x mismatch"

        # Write y
        wp.launch(fill_y, dim=(NUM_WORLDS, MAX_ENTITIES), inputs=[y_view, cycle + 100])
        wp.synchronize()

        # Verify via original
        assert (data.numpy()[:, :, 1] == cycle + 100).all(), f"cycle {cycle}: y mismatch"

        # Verify x unchanged
        assert (data.numpy()[:, :, 0] == cycle).all(), f"cycle {cycle}: x corrupted by y write"

    print(f"  10 cycles of read/write with verification")
    print(f"  Final: x={data.numpy()[0,0,0]}, y={data.numpy()[0,0,1]}")
    print("  PASS")


# =============================================================================
# Main
# =============================================================================

def main():
    print("\n" + "=" * 60)
    print("COMPREHENSIVE STRIDED VIEW VALIDATION")
    print(f"NUM_WORLDS={NUM_WORLDS}, MAX_ENTITIES={MAX_ENTITIES}")
    print("=" * 60 + "\n")

    test_pointer_arithmetic()
    test_cross_view_visibility()
    test_concurrent_writes()
    test_tile_load_strided()
    test_tile_store_strided()
    test_goal_checking_strided()
    test_memory_consistency()

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("=" * 60)
    print("\nStrided views are confirmed to be:")
    print("  1. Zero-copy (pointer + stride offset)")
    print("  2. Cross-visible (writes via view visible in original)")
    print("  3. Safe for concurrent writes to different components")
    print("  4. Compatible with tile_load and tile_store")
    print("  5. Consistent under repeated read/write cycles")
    print("\nYou can safely use this pattern for ECS x/y component access.")


if __name__ == "__main__":
    main()
