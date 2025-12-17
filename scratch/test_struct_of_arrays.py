"""
Test: Can wp.struct with wp.array fields give us SoA with namespace access?
"""

import warp as wp

wp.init()

@wp.struct
class State:
    position: wp.array(dtype=wp.int32)
    episode_length: wp.array(dtype=wp.int32)


@wp.kernel
def reset_kernel(terminated: wp.array(dtype=wp.int32), state: State):
    i = wp.tid()
    if terminated[i] != 0:
        state.position[i] = 2
        state.episode_length[i] = 0


@wp.kernel
def step_kernel(action: wp.array(dtype=wp.int32), state: State):
    i = wp.tid()
    if action[i] == 0:
        state.position[i] = state.position[i] - 1
    else:
        state.position[i] = state.position[i] + 1
    state.episode_length[i] = state.episode_length[i] + 1


@wp.kernel
def step_kernel_raw(action: wp.array(dtype=wp.int32),
                    position: wp.array(dtype=wp.int32),
                    episode_length: wp.array(dtype=wp.int32)):
    """Raw SoA for comparison."""
    i = wp.tid()
    if action[i] == 0:
        position[i] = position[i] - 1
    else:
        position[i] = position[i] + 1
    episode_length[i] = episode_length[i] + 1


def benchmark():
    import time

    num_worlds = 10_000_000
    iterations = 500
    warmup = 50

    # Struct of arrays
    state = State()
    state.position = wp.zeros(num_worlds, dtype=wp.int32)
    state.episode_length = wp.zeros(num_worlds, dtype=wp.int32)

    # Raw arrays
    position = wp.zeros(num_worlds, dtype=wp.int32)
    episode_length = wp.zeros(num_worlds, dtype=wp.int32)

    action = wp.ones(num_worlds, dtype=wp.int32)

    # Warmup
    for _ in range(warmup):
        wp.launch(step_kernel, dim=num_worlds, inputs=[action, state])
        wp.launch(step_kernel_raw, dim=num_worlds, inputs=[action, position, episode_length])
    wp.synchronize()

    # Benchmark struct
    start = time.perf_counter()
    for _ in range(iterations):
        wp.launch(step_kernel, dim=num_worlds, inputs=[action, state])
    wp.synchronize()
    struct_time = (time.perf_counter() - start) / iterations * 1_000_000

    # Benchmark raw
    start = time.perf_counter()
    for _ in range(iterations):
        wp.launch(step_kernel_raw, dim=num_worlds, inputs=[action, position, episode_length])
    wp.synchronize()
    raw_time = (time.perf_counter() - start) / iterations * 1_000_000

    print(f"\nBenchmark ({num_worlds:,} worlds, {iterations} iterations):")
    print(f"  Struct of arrays: {struct_time:.2f} µs")
    print(f"  Raw SoA arrays:   {raw_time:.2f} µs")
    print(f"  Overhead: {((struct_time / raw_time) - 1) * 100:+.1f}%")


def main():
    num_worlds = 8

    # Create the struct instance
    state = State()
    state.position = wp.zeros(num_worlds, dtype=wp.int32)
    state.episode_length = wp.zeros(num_worlds, dtype=wp.int32)

    terminated = wp.ones(num_worlds, dtype=wp.int32)
    action = wp.ones(num_worlds, dtype=wp.int32)  # all move right

    print("Before reset:")
    print(f"  position: {state.position.numpy()}")
    print(f"  episode_length: {state.episode_length.numpy()}")

    # Reset all
    wp.launch(reset_kernel, dim=num_worlds, inputs=[terminated, state])
    wp.synchronize()

    print("\nAfter reset:")
    print(f"  position: {state.position.numpy()}")
    print(f"  episode_length: {state.episode_length.numpy()}")

    # Take a step
    wp.launch(step_kernel, dim=num_worlds, inputs=[action, state])
    wp.synchronize()

    print("\nAfter step (action=1, move right):")
    print(f"  position: {state.position.numpy()}")
    print(f"  episode_length: {state.episode_length.numpy()}")

    print("\n✓ It works! Struct of arrays = SoA with namespace access")

    benchmark()


if __name__ == "__main__":
    main()
