"""
Benchmark: Memory bandwidth analysis for ECS kernels.

Measures actual memory throughput to verify the theory that
fused kernels win at scale due to reduced memory traffic.
"""

import warp as wp
import time

wp.init()

NUM_WORLDS = 10_000_000
ITERATIONS = 50


# =============================================================================
# Memory traffic calculation
# =============================================================================

def calculate_memory_traffic():
    """Calculate theoretical memory traffic for each approach."""

    bytes_per_float = 4
    bytes_per_int = 4
    n = NUM_WORLDS

    # Arrays and their sizes
    arrays = {
        'pos_x': n * bytes_per_float,
        'pos_y': n * bytes_per_float,
        'vel_x': n * bytes_per_float,
        'vel_y': n * bytes_per_float,
        'speed': n * bytes_per_float,
        'health': n * bytes_per_float,
        'energy': n * bytes_per_float,
        'score': n * bytes_per_float,
        'terminated': n * bytes_per_int,
    }

    # Separate kernels - count reads and writes per kernel
    separate_traffic = 0

    # Kernel 1: physics_integrate - reads pos, vel; writes pos
    separate_traffic += 4 * arrays['pos_x']  # read pos_x, pos_y, vel_x, vel_y
    separate_traffic += 2 * arrays['pos_x']  # write pos_x, pos_y

    # Kernel 2: physics_gravity - reads vel_y; writes vel_y
    separate_traffic += 1 * arrays['vel_y']  # read
    separate_traffic += 1 * arrays['vel_y']  # write

    # Kernel 3: physics_drag - reads vel_x, vel_y; writes vel_x, vel_y
    separate_traffic += 2 * arrays['vel_x']  # read
    separate_traffic += 2 * arrays['vel_x']  # write

    # Kernel 4: collision_bounds - reads/writes pos and vel
    separate_traffic += 4 * arrays['pos_x']  # read
    separate_traffic += 4 * arrays['pos_x']  # write

    # Kernel 5: compute_speed - reads vel; writes speed
    separate_traffic += 2 * arrays['vel_x']  # read vel_x, vel_y
    separate_traffic += 1 * arrays['speed']  # write

    # Kernel 6: clamp_speed - reads vel, speed; writes vel
    separate_traffic += 3 * arrays['vel_x']  # read vel_x, vel_y, speed
    separate_traffic += 2 * arrays['vel_x']  # write vel_x, vel_y

    # Kernel 7: update_health - reads/writes health
    separate_traffic += 1 * arrays['health']  # read
    separate_traffic += 1 * arrays['health']  # write

    # Kernel 8: update_energy - reads energy, speed; writes energy
    separate_traffic += 2 * arrays['energy']  # read energy, speed
    separate_traffic += 1 * arrays['energy']  # write

    # Kernel 9: compute_score - reads pos, score; writes score
    separate_traffic += 3 * arrays['pos_x']  # read pos_x, pos_y, score
    separate_traffic += 1 * arrays['score']  # write

    # Kernel 10: check_terminated - reads health, energy; writes terminated
    separate_traffic += 2 * arrays['health']  # read
    separate_traffic += 1 * arrays['terminated']  # write

    # Fused kernel - reads all once, writes all once
    total_array_size = sum(arrays.values())
    fused_traffic = 2 * total_array_size  # one read + one write

    return separate_traffic, fused_traffic


# =============================================================================
# Simple bandwidth test kernels
# =============================================================================

@wp.kernel
def read_only_kernel(
    a: wp.array(dtype=wp.float32),
    b: wp.array(dtype=wp.float32),
    c: wp.array(dtype=wp.float32),
    d: wp.array(dtype=wp.float32),
    out: wp.array(dtype=wp.float32),
):
    """Read 4 arrays, write 1 - measures read bandwidth."""
    i = wp.tid()
    out[i] = a[i] + b[i] + c[i] + d[i]


@wp.kernel
def write_only_kernel(
    out1: wp.array(dtype=wp.float32),
    out2: wp.array(dtype=wp.float32),
    out3: wp.array(dtype=wp.float32),
    out4: wp.array(dtype=wp.float32),
):
    """Write 4 arrays - measures write bandwidth."""
    i = wp.tid()
    val = wp.float32(i)
    out1[i] = val
    out2[i] = val
    out3[i] = val
    out4[i] = val


@wp.kernel
def copy_kernel(
    src: wp.array(dtype=wp.float32),
    dst: wp.array(dtype=wp.float32),
):
    """Simple copy - baseline bandwidth measurement."""
    i = wp.tid()
    dst[i] = src[i]


def measure_bandwidth():
    """Measure actual memory bandwidth of the GPU."""
    n = NUM_WORLDS
    bytes_per_float = 4

    src = wp.zeros(n, dtype=wp.float32)
    dst = wp.zeros(n, dtype=wp.float32)

    # Warmup
    for _ in range(10):
        wp.launch(copy_kernel, dim=n, inputs=[src, dst])
    wp.synchronize()

    # Measure
    iterations = 100
    start = time.perf_counter()
    for _ in range(iterations):
        wp.launch(copy_kernel, dim=n, inputs=[src, dst])
    wp.synchronize()
    elapsed = time.perf_counter() - start

    # Calculate bandwidth (read + write)
    bytes_transferred = 2 * n * bytes_per_float * iterations
    bandwidth_gbps = bytes_transferred / elapsed / 1e9

    return bandwidth_gbps


# =============================================================================
# Import the actual benchmark kernels
# =============================================================================

from benchmark_graphs import (
    State, run_separate_systems, run_fused_system,
    NUM_WORLDS as BG_NUM_WORLDS
)


def main():
    print("Memory Bandwidth Analysis")
    print("=" * 70)

    # Calculate theoretical traffic
    separate_traffic, fused_traffic = calculate_memory_traffic()

    print(f"\nTheoretical memory traffic ({NUM_WORLDS:,} worlds):")
    print(f"  Separate kernels: {separate_traffic / 1e9:.2f} GB per step")
    print(f"  Fused kernel:     {fused_traffic / 1e9:.2f} GB per step")
    print(f"  Ratio:            {separate_traffic / fused_traffic:.1f}x more traffic")

    # Measure actual GPU bandwidth
    print(f"\nMeasuring GPU memory bandwidth...")
    bandwidth = measure_bandwidth()
    print(f"  Measured bandwidth: {bandwidth:.0f} GB/s")

    # Predict times based on bandwidth
    separate_time_predicted = separate_traffic / (bandwidth * 1e9) * 1000
    fused_time_predicted = fused_traffic / (bandwidth * 1e9) * 1000

    print(f"\nPredicted times (if memory-bound):")
    print(f"  Separate kernels: {separate_time_predicted:.3f} ms")
    print(f"  Fused kernel:     {fused_time_predicted:.3f} ms")

    # Actual benchmark
    print(f"\nRunning actual benchmark...")
    state = State(NUM_WORLDS)

    # Warmup
    for _ in range(10):
        run_separate_systems(state)
        run_fused_system(state)
    wp.synchronize()

    # Measure separate
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        run_separate_systems(state)
    wp.synchronize()
    separate_actual = (time.perf_counter() - start) / ITERATIONS * 1000

    # Measure fused
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        run_fused_system(state)
    wp.synchronize()
    fused_actual = (time.perf_counter() - start) / ITERATIONS * 1000

    print(f"\nActual measured times:")
    print(f"  Separate kernels: {separate_actual:.3f} ms")
    print(f"  Fused kernel:     {fused_actual:.3f} ms")
    print(f"  Speedup:          {separate_actual / fused_actual:.2f}x")

    print(f"\nPredicted vs Actual:")
    print(f"  Separate: predicted {separate_time_predicted:.3f} ms, actual {separate_actual:.3f} ms ({separate_actual/separate_time_predicted:.1f}x)")
    print(f"  Fused:    predicted {fused_time_predicted:.3f} ms, actual {fused_actual:.3f} ms ({fused_actual/fused_time_predicted:.1f}x)")

    # Calculate actual bandwidth utilization
    separate_bw_used = separate_traffic / (separate_actual / 1000) / 1e9
    fused_bw_used = fused_traffic / (fused_actual / 1000) / 1e9

    print(f"\nEffective bandwidth utilization:")
    print(f"  Separate: {separate_bw_used:.0f} GB/s ({separate_bw_used/bandwidth*100:.0f}% of peak)")
    print(f"  Fused:    {fused_bw_used:.0f} GB/s ({fused_bw_used/bandwidth*100:.0f}% of peak)")


if __name__ == "__main__":
    main()
