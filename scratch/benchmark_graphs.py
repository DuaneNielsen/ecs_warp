"""
Benchmark: CUDA Graphs vs sequential kernel launches in Warp.

Tests whether wp.ScopedCapture + wp.capture_launch reduces overhead
when launching many small kernels (ECS-style systems).

Realistic workloads simulating a simple physics/game simulation.
"""

import warp as wp
import time

wp.init()

NUM_WORLDS = 10_000_000  # 10M worlds
NUM_SYSTEMS = 10  # Realistic number of ECS systems
ITERATIONS = 50
WARMUP = 10


# =============================================================================
# Realistic ECS-style systems (separate kernels)
# =============================================================================

@wp.kernel
def physics_integrate(
    pos_x: wp.array(dtype=wp.float32),
    pos_y: wp.array(dtype=wp.float32),
    vel_x: wp.array(dtype=wp.float32),
    vel_y: wp.array(dtype=wp.float32),
    dt: float,
):
    """System 1: Integrate position from velocity."""
    i = wp.tid()
    pos_x[i] = pos_x[i] + vel_x[i] * dt
    pos_y[i] = pos_y[i] + vel_y[i] * dt


@wp.kernel
def physics_gravity(
    vel_y: wp.array(dtype=wp.float32),
    gravity: float,
    dt: float,
):
    """System 2: Apply gravity to velocity."""
    i = wp.tid()
    vel_y[i] = vel_y[i] + gravity * dt


@wp.kernel
def physics_drag(
    vel_x: wp.array(dtype=wp.float32),
    vel_y: wp.array(dtype=wp.float32),
    drag: float,
):
    """System 3: Apply drag to velocity."""
    i = wp.tid()
    vel_x[i] = vel_x[i] * drag
    vel_y[i] = vel_y[i] * drag


@wp.kernel
def collision_bounds(
    pos_x: wp.array(dtype=wp.float32),
    pos_y: wp.array(dtype=wp.float32),
    vel_x: wp.array(dtype=wp.float32),
    vel_y: wp.array(dtype=wp.float32),
    min_bound: float,
    max_bound: float,
):
    """System 4: Bounce off boundaries."""
    i = wp.tid()
    if pos_x[i] < min_bound:
        pos_x[i] = min_bound
        vel_x[i] = -vel_x[i] * 0.8
    if pos_x[i] > max_bound:
        pos_x[i] = max_bound
        vel_x[i] = -vel_x[i] * 0.8
    if pos_y[i] < min_bound:
        pos_y[i] = min_bound
        vel_y[i] = -vel_y[i] * 0.8
    if pos_y[i] > max_bound:
        pos_y[i] = max_bound
        vel_y[i] = -vel_y[i] * 0.8


@wp.kernel
def compute_speed(
    vel_x: wp.array(dtype=wp.float32),
    vel_y: wp.array(dtype=wp.float32),
    speed: wp.array(dtype=wp.float32),
):
    """System 5: Compute speed magnitude."""
    i = wp.tid()
    speed[i] = wp.sqrt(vel_x[i] * vel_x[i] + vel_y[i] * vel_y[i])


@wp.kernel
def clamp_speed(
    vel_x: wp.array(dtype=wp.float32),
    vel_y: wp.array(dtype=wp.float32),
    speed: wp.array(dtype=wp.float32),
    max_speed: float,
):
    """System 6: Clamp velocity to max speed."""
    i = wp.tid()
    s = speed[i]
    if s > max_speed:
        scale = max_speed / s
        vel_x[i] = vel_x[i] * scale
        vel_y[i] = vel_y[i] * scale


@wp.kernel
def update_health(
    health: wp.array(dtype=wp.float32),
    regen_rate: float,
    max_health: float,
):
    """System 7: Regenerate health."""
    i = wp.tid()
    health[i] = wp.min(health[i] + regen_rate, max_health)


@wp.kernel
def update_energy(
    energy: wp.array(dtype=wp.float32),
    speed: wp.array(dtype=wp.float32),
    drain_rate: float,
):
    """System 8: Drain energy based on speed."""
    i = wp.tid()
    energy[i] = wp.max(energy[i] - speed[i] * drain_rate, 0.0)


@wp.kernel
def compute_score(
    pos_x: wp.array(dtype=wp.float32),
    pos_y: wp.array(dtype=wp.float32),
    score: wp.array(dtype=wp.float32),
    target_x: float,
    target_y: float,
):
    """System 9: Score based on distance to target."""
    i = wp.tid()
    dx = pos_x[i] - target_x
    dy = pos_y[i] - target_y
    dist = wp.sqrt(dx * dx + dy * dy)
    score[i] = score[i] + 1.0 / (1.0 + dist)


@wp.kernel
def check_terminated(
    health: wp.array(dtype=wp.float32),
    energy: wp.array(dtype=wp.float32),
    terminated: wp.array(dtype=wp.int32),
):
    """System 10: Check termination conditions."""
    i = wp.tid()
    if health[i] <= 0.0 or energy[i] <= 0.0:
        terminated[i] = 1
    else:
        terminated[i] = 0


# =============================================================================
# Fused kernel (all systems in one)
# =============================================================================

@wp.kernel
def all_systems_fused(
    pos_x: wp.array(dtype=wp.float32),
    pos_y: wp.array(dtype=wp.float32),
    vel_x: wp.array(dtype=wp.float32),
    vel_y: wp.array(dtype=wp.float32),
    speed: wp.array(dtype=wp.float32),
    health: wp.array(dtype=wp.float32),
    energy: wp.array(dtype=wp.float32),
    score: wp.array(dtype=wp.float32),
    terminated: wp.array(dtype=wp.int32),
    dt: float,
    gravity: float,
    drag: float,
    min_bound: float,
    max_bound: float,
    max_speed: float,
    regen_rate: float,
    max_health: float,
    drain_rate: float,
    target_x: float,
    target_y: float,
):
    """All 10 systems fused into one kernel."""
    i = wp.tid()

    # 1. Integrate position
    pos_x[i] = pos_x[i] + vel_x[i] * dt
    pos_y[i] = pos_y[i] + vel_y[i] * dt

    # 2. Apply gravity
    vel_y[i] = vel_y[i] + gravity * dt

    # 3. Apply drag
    vel_x[i] = vel_x[i] * drag
    vel_y[i] = vel_y[i] * drag

    # 4. Bounce off boundaries
    if pos_x[i] < min_bound:
        pos_x[i] = min_bound
        vel_x[i] = -vel_x[i] * 0.8
    if pos_x[i] > max_bound:
        pos_x[i] = max_bound
        vel_x[i] = -vel_x[i] * 0.8
    if pos_y[i] < min_bound:
        pos_y[i] = min_bound
        vel_y[i] = -vel_y[i] * 0.8
    if pos_y[i] > max_bound:
        pos_y[i] = max_bound
        vel_y[i] = -vel_y[i] * 0.8

    # 5. Compute speed
    s = wp.sqrt(vel_x[i] * vel_x[i] + vel_y[i] * vel_y[i])
    speed[i] = s

    # 6. Clamp speed
    if s > max_speed:
        scale = max_speed / s
        vel_x[i] = vel_x[i] * scale
        vel_y[i] = vel_y[i] * scale

    # 7. Regenerate health
    health[i] = wp.min(health[i] + regen_rate, max_health)

    # 8. Drain energy
    energy[i] = wp.max(energy[i] - s * drain_rate, 0.0)

    # 9. Compute score
    dx = pos_x[i] - target_x
    dy = pos_y[i] - target_y
    dist = wp.sqrt(dx * dx + dy * dy)
    score[i] = score[i] + 1.0 / (1.0 + dist)

    # 10. Check terminated
    if health[i] <= 0.0 or energy[i] <= 0.0:
        terminated[i] = 1
    else:
        terminated[i] = 0


# =============================================================================
# State container
# =============================================================================

class State:
    def __init__(self, n):
        self.pos_x = wp.zeros(n, dtype=wp.float32)
        self.pos_y = wp.zeros(n, dtype=wp.float32)
        self.vel_x = wp.zeros(n, dtype=wp.float32)
        self.vel_y = wp.zeros(n, dtype=wp.float32)
        self.speed = wp.zeros(n, dtype=wp.float32)
        self.health = wp.full(n, 100.0, dtype=wp.float32)
        self.energy = wp.full(n, 100.0, dtype=wp.float32)
        self.score = wp.zeros(n, dtype=wp.float32)
        self.terminated = wp.zeros(n, dtype=wp.int32)
        self.n = n


# Constants
DT = 1.0 / 60.0
GRAVITY = -9.8
DRAG = 0.99
MIN_BOUND = 0.0
MAX_BOUND = 100.0
MAX_SPEED = 50.0
REGEN_RATE = 0.1
MAX_HEALTH = 100.0
DRAIN_RATE = 0.01
TARGET_X = 50.0
TARGET_Y = 50.0


def run_separate_systems(s):
    """Run all 10 systems as separate kernel launches."""
    n = s.n
    wp.launch(physics_integrate, dim=n, inputs=[s.pos_x, s.pos_y, s.vel_x, s.vel_y, DT])
    wp.launch(physics_gravity, dim=n, inputs=[s.vel_y, GRAVITY, DT])
    wp.launch(physics_drag, dim=n, inputs=[s.vel_x, s.vel_y, DRAG])
    wp.launch(collision_bounds, dim=n, inputs=[s.pos_x, s.pos_y, s.vel_x, s.vel_y, MIN_BOUND, MAX_BOUND])
    wp.launch(compute_speed, dim=n, inputs=[s.vel_x, s.vel_y, s.speed])
    wp.launch(clamp_speed, dim=n, inputs=[s.vel_x, s.vel_y, s.speed, MAX_SPEED])
    wp.launch(update_health, dim=n, inputs=[s.health, REGEN_RATE, MAX_HEALTH])
    wp.launch(update_energy, dim=n, inputs=[s.energy, s.speed, DRAIN_RATE])
    wp.launch(compute_score, dim=n, inputs=[s.pos_x, s.pos_y, s.score, TARGET_X, TARGET_Y])
    wp.launch(check_terminated, dim=n, inputs=[s.health, s.energy, s.terminated])


def run_fused_system(s):
    """Run all systems as one fused kernel."""
    wp.launch(all_systems_fused, dim=s.n, inputs=[
        s.pos_x, s.pos_y, s.vel_x, s.vel_y, s.speed,
        s.health, s.energy, s.score, s.terminated,
        DT, GRAVITY, DRAG, MIN_BOUND, MAX_BOUND, MAX_SPEED,
        REGEN_RATE, MAX_HEALTH, DRAIN_RATE, TARGET_X, TARGET_Y,
    ])


def main():
    print(f"Benchmark: CUDA Graphs vs Sequential Launches")
    print(f"NUM_WORLDS = {NUM_WORLDS:,}")
    print(f"NUM_SYSTEMS = {NUM_SYSTEMS}")
    print(f"ITERATIONS = {ITERATIONS}")
    print("=" * 70)

    state = State(NUM_WORLDS)

    # Warmup separate systems
    print("\nWarming up...")
    for _ in range(WARMUP):
        run_separate_systems(state)
    wp.synchronize()

    # Capture graph
    print("Capturing graph...")
    with wp.ScopedCapture() as capture:
        run_separate_systems(state)

    # Warmup graph
    for _ in range(WARMUP):
        wp.capture_launch(capture.graph)
    wp.synchronize()

    # Warmup fused kernel
    for _ in range(WARMUP):
        run_fused_system(state)
    wp.synchronize()

    # Benchmark sequential launches
    print("\nBenchmarking 10 separate system launches...")
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        run_separate_systems(state)
    wp.synchronize()
    seq_time = (time.perf_counter() - start) / ITERATIONS * 1000

    # Benchmark graph replay
    print("Benchmarking graph replay...")
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    graph_time = (time.perf_counter() - start) / ITERATIONS * 1000

    # Benchmark fused kernel
    print("Benchmarking fused kernel...")
    start = time.perf_counter()
    for _ in range(ITERATIONS):
        run_fused_system(state)
    wp.synchronize()
    fused_time = (time.perf_counter() - start) / ITERATIONS * 1000

    print("\n" + "=" * 70)
    print(f"RESULTS (per step, {NUM_SYSTEMS} systems, {NUM_WORLDS:,} worlds):")
    print(f"  Separate systems (10 launches): {seq_time:8.3f} ms")
    print(f"  Graph replay:                   {graph_time:8.3f} ms")
    print(f"  Fused kernel (1 launch):        {fused_time:8.3f} ms")
    print()
    print(f"  Graph speedup vs separate: {seq_time / graph_time:.2f}x")
    print(f"  Fused speedup vs separate: {seq_time / fused_time:.2f}x")
    print(f"  Fused speedup vs graph:    {graph_time / fused_time:.2f}x")
    print()

    # Practical analysis
    fps_separate = 1000 / seq_time
    fps_graph = 1000 / graph_time
    fps_fused = 1000 / fused_time
    print(f"  Max FPS (separate): {fps_separate:,.0f}")
    print(f"  Max FPS (graph):    {fps_graph:,.0f}")
    print(f"  Max FPS (fused):    {fps_fused:,.0f}")


if __name__ == "__main__":
    main()
