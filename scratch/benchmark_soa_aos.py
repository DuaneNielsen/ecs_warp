"""
Benchmark: SoA vs AoS memory access patterns in Warp.

Tests:
1. AoS via wp.struct - struct with many fields, kernel accesses few
2. SoA with all arrays passed - pass all arrays, kernel uses few
3. SoA with only needed arrays - pass only what kernel uses

Questions to answer:
- Does passing unused arrays cost anything?
- Does AoS hurt when only accessing some fields?
- Does the compiler optimize away unused accesses?
"""

import warp as wp
import time

wp.init()

NUM_WORLDS = 10_000_000  # 10M to amortize launch overhead
NUM_ITERATIONS = 500
WARMUP = 50


# =============================================================================
# AoS Pattern: wp.struct with many fields
# =============================================================================

@wp.struct
class AoSState:
    field_a: wp.float32
    field_b: wp.float32
    field_c: wp.float32
    field_d: wp.float32
    field_e: wp.float32
    field_f: wp.float32
    field_g: wp.float32
    field_h: wp.float32
    field_i: wp.int32
    field_j: wp.int32
    field_k: wp.int32
    field_l: wp.int32


@wp.kernel
def aos_kernel_use_one(states: wp.array(dtype=AoSState), output: wp.array(dtype=wp.float32)):
    """AoS: access only field_a"""
    i = wp.tid()
    output[i] = states[i].field_a * 2.0


@wp.kernel
def aos_kernel_use_two(states: wp.array(dtype=AoSState), output: wp.array(dtype=wp.float32)):
    """AoS: access field_a and field_h (far apart in struct)"""
    i = wp.tid()
    output[i] = states[i].field_a + states[i].field_h


# =============================================================================
# SoA Pattern: Separate arrays
# =============================================================================

@wp.kernel
def soa_kernel_all_passed_use_one(
    field_a: wp.array(dtype=wp.float32),
    field_b: wp.array(dtype=wp.float32),
    field_c: wp.array(dtype=wp.float32),
    field_d: wp.array(dtype=wp.float32),
    field_e: wp.array(dtype=wp.float32),
    field_f: wp.array(dtype=wp.float32),
    field_g: wp.array(dtype=wp.float32),
    field_h: wp.array(dtype=wp.float32),
    field_i: wp.array(dtype=wp.int32),
    field_j: wp.array(dtype=wp.int32),
    field_k: wp.array(dtype=wp.int32),
    field_l: wp.array(dtype=wp.int32),
    output: wp.array(dtype=wp.float32),
):
    """SoA: all arrays passed, only use field_a"""
    i = wp.tid()
    output[i] = field_a[i] * 2.0


@wp.kernel
def soa_kernel_all_passed_use_two(
    field_a: wp.array(dtype=wp.float32),
    field_b: wp.array(dtype=wp.float32),
    field_c: wp.array(dtype=wp.float32),
    field_d: wp.array(dtype=wp.float32),
    field_e: wp.array(dtype=wp.float32),
    field_f: wp.array(dtype=wp.float32),
    field_g: wp.array(dtype=wp.float32),
    field_h: wp.array(dtype=wp.float32),
    field_i: wp.array(dtype=wp.int32),
    field_j: wp.array(dtype=wp.int32),
    field_k: wp.array(dtype=wp.int32),
    field_l: wp.array(dtype=wp.int32),
    output: wp.array(dtype=wp.float32),
):
    """SoA: all arrays passed, use field_a and field_h"""
    i = wp.tid()
    output[i] = field_a[i] + field_h[i]


@wp.kernel
def soa_kernel_minimal_one(
    field_a: wp.array(dtype=wp.float32),
    output: wp.array(dtype=wp.float32),
):
    """SoA: only pass what we need (one field)"""
    i = wp.tid()
    output[i] = field_a[i] * 2.0


@wp.kernel
def soa_kernel_minimal_two(
    field_a: wp.array(dtype=wp.float32),
    field_h: wp.array(dtype=wp.float32),
    output: wp.array(dtype=wp.float32),
):
    """SoA: only pass what we need (two fields)"""
    i = wp.tid()
    output[i] = field_a[i] + field_h[i]


# =============================================================================
# Benchmark runner
# =============================================================================

def benchmark(name: str, fn, warmup: int = WARMUP, iterations: int = NUM_ITERATIONS):
    """Run benchmark and return average time in microseconds."""
    # Warmup
    for _ in range(warmup):
        fn()
    wp.synchronize()

    # Timed runs
    start = time.perf_counter()
    for _ in range(iterations):
        fn()
    wp.synchronize()
    elapsed = time.perf_counter() - start

    avg_us = (elapsed / iterations) * 1_000_000
    return avg_us


def main():
    print(f"Benchmark: SoA vs AoS in Warp")
    print(f"NUM_WORLDS = {NUM_WORLDS:,}")
    print(f"NUM_ITERATIONS = {NUM_ITERATIONS}")
    print("=" * 70)

    # Allocate AoS
    aos_states = wp.zeros(NUM_WORLDS, dtype=AoSState)

    # Allocate SoA
    field_a = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_b = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_c = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_d = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_e = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_f = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_g = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_h = wp.zeros(NUM_WORLDS, dtype=wp.float32)
    field_i = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    field_j = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    field_k = wp.zeros(NUM_WORLDS, dtype=wp.int32)
    field_l = wp.zeros(NUM_WORLDS, dtype=wp.int32)

    output = wp.zeros(NUM_WORLDS, dtype=wp.float32)

    # Initialize with some values
    field_a.fill_(1.0)
    field_h.fill_(2.0)

    print("\nCompiling kernels...")

    # Define test functions
    def run_aos_one():
        wp.launch(aos_kernel_use_one, dim=NUM_WORLDS, inputs=[aos_states, output])

    def run_aos_two():
        wp.launch(aos_kernel_use_two, dim=NUM_WORLDS, inputs=[aos_states, output])

    def run_soa_all_one():
        wp.launch(soa_kernel_all_passed_use_one, dim=NUM_WORLDS, inputs=[
            field_a, field_b, field_c, field_d, field_e, field_f,
            field_g, field_h, field_i, field_j, field_k, field_l, output
        ])

    def run_soa_all_two():
        wp.launch(soa_kernel_all_passed_use_two, dim=NUM_WORLDS, inputs=[
            field_a, field_b, field_c, field_d, field_e, field_f,
            field_g, field_h, field_i, field_j, field_k, field_l, output
        ])

    def run_soa_min_one():
        wp.launch(soa_kernel_minimal_one, dim=NUM_WORLDS, inputs=[field_a, output])

    def run_soa_min_two():
        wp.launch(soa_kernel_minimal_two, dim=NUM_WORLDS, inputs=[field_a, field_h, output])

    # Run benchmarks
    print("\n--- Using ONE field ---")

    t_aos_one = benchmark("AoS (use 1 of 12)", run_aos_one)
    print(f"AoS struct (use 1 of 12 fields):     {t_aos_one:8.2f} µs")

    t_soa_all_one = benchmark("SoA all passed (use 1)", run_soa_all_one)
    print(f"SoA all 12 passed (use 1):           {t_soa_all_one:8.2f} µs")

    t_soa_min_one = benchmark("SoA minimal (1)", run_soa_min_one)
    print(f"SoA minimal (pass 1, use 1):         {t_soa_min_one:8.2f} µs")

    print(f"\n  -> Passing unused arrays overhead: {((t_soa_all_one / t_soa_min_one) - 1) * 100:+.1f}%")
    print(f"  -> AoS vs SoA minimal overhead:    {((t_aos_one / t_soa_min_one) - 1) * 100:+.1f}%")

    print("\n--- Using TWO fields (non-adjacent) ---")

    t_aos_two = benchmark("AoS (use 2 of 12)", run_aos_two)
    print(f"AoS struct (use 2 of 12 fields):     {t_aos_two:8.2f} µs")

    t_soa_all_two = benchmark("SoA all passed (use 2)", run_soa_all_two)
    print(f"SoA all 12 passed (use 2):           {t_soa_all_two:8.2f} µs")

    t_soa_min_two = benchmark("SoA minimal (2)", run_soa_min_two)
    print(f"SoA minimal (pass 2, use 2):         {t_soa_min_two:8.2f} µs")

    print(f"\n  -> Passing unused arrays overhead: {((t_soa_all_two / t_soa_min_two) - 1) * 100:+.1f}%")
    print(f"  -> AoS vs SoA minimal overhead:    {((t_aos_two / t_soa_min_two) - 1) * 100:+.1f}%")

    print("\n" + "=" * 70)
    print("SUMMARY:")
    print("  - If 'passing unused arrays overhead' is ~0%, we can use *arrays(state)")
    print("  - If 'AoS overhead' is significant, wp.struct is not viable for perf")


if __name__ == "__main__":
    main()
