#!/usr/bin/env python
"""Benchmark GPU (Warp) vs CPU (NumPy) physics at different scales."""

import numpy as np
import warp as wp
import time

wp.init()

# =============================================================================
# Warp Kernels
# =============================================================================

@wp.kernel
def integrate(px: wp.array(dtype=float), py: wp.array(dtype=float),
              vx: wp.array(dtype=float), vy: wp.array(dtype=float), dt: float):
    tid = wp.tid()
    px[tid] = px[tid] + vx[tid] * dt
    py[tid] = py[tid] + vy[tid] * dt


@wp.kernel
def collide(px: wp.array(dtype=float), py: wp.array(dtype=float),
            vx: wp.array(dtype=float), vy: wp.array(dtype=float),
            r: wp.array(dtype=float), min_x: float, max_x: float, min_y: float, max_y: float):
    tid = wp.tid()
    x = px[tid]
    y = py[tid]
    velx = vx[tid]
    vely = vy[tid]
    rad = r[tid]

    if x - rad < min_x:
        x = min_x + rad
        velx = -velx
    elif x + rad > max_x:
        x = max_x - rad
        velx = -velx

    if y - rad < min_y:
        y = min_y + rad
        vely = -vely
    elif y + rad > max_y:
        y = max_y - rad
        vely = -vely

    px[tid] = x
    py[tid] = y
    vx[tid] = velx
    vy[tid] = vely


@wp.kernel
def physics_fused(px: wp.array(dtype=float), py: wp.array(dtype=float),
                  vx: wp.array(dtype=float), vy: wp.array(dtype=float),
                  r: wp.array(dtype=float), dt: float,
                  min_x: float, max_x: float, min_y: float, max_y: float):
    """Single kernel: integrate + collide fused."""
    tid = wp.tid()
    # Integrate
    x = px[tid] + vx[tid] * dt
    y = py[tid] + vy[tid] * dt
    velx = vx[tid]
    vely = vy[tid]
    rad = r[tid]
    # Collide
    if x - rad < min_x:
        x = min_x + rad
        velx = -velx
    elif x + rad > max_x:
        x = max_x - rad
        velx = -velx
    if y - rad < min_y:
        y = min_y + rad
        vely = -vely
    elif y + rad > max_y:
        y = max_y - rad
        vely = -vely
    px[tid] = x
    py[tid] = y
    vx[tid] = velx
    vy[tid] = vely


# =============================================================================
# Benchmark
# =============================================================================

print("Balls       | GPU 2-kernel | GPU 1-kernel | CPU (NumPy)  | GPU1 vs CPU")
print("-" * 75)

for TOTAL_BALLS in [320, 1000, 10000, 100000, 1000000]:
    BENCHMARK_FRAMES = 1000 if TOTAL_BALLS < 100000 else 100
    dt = 1.0 / 60.0

    # ===== GPU (Warp) =====
    gpu_px = wp.array(np.random.uniform(50, 430, TOTAL_BALLS).astype(np.float32), device='cuda')
    gpu_py = wp.array(np.random.uniform(50, 220, TOTAL_BALLS).astype(np.float32), device='cuda')
    gpu_vx = wp.array(np.random.uniform(-200, 200, TOTAL_BALLS).astype(np.float32), device='cuda')
    gpu_vy = wp.array(np.random.uniform(-200, 200, TOTAL_BALLS).astype(np.float32), device='cuda')
    gpu_r = wp.array(np.random.uniform(8, 20, TOTAL_BALLS).astype(np.float32), device='cuda')

    # Warmup (2-kernel)
    for _ in range(10):
        wp.launch(integrate, dim=TOTAL_BALLS, inputs=[gpu_px, gpu_py, gpu_vx, gpu_vy, dt], device='cuda')
        wp.launch(collide, dim=TOTAL_BALLS, inputs=[gpu_px, gpu_py, gpu_vx, gpu_vy, gpu_r, 5.0, 475.0, 5.0, 265.0], device='cuda')
    wp.synchronize()

    # Benchmark 2-kernel
    start = time.perf_counter()
    for _ in range(BENCHMARK_FRAMES):
        wp.launch(integrate, dim=TOTAL_BALLS, inputs=[gpu_px, gpu_py, gpu_vx, gpu_vy, dt], device='cuda')
        wp.launch(collide, dim=TOTAL_BALLS, inputs=[gpu_px, gpu_py, gpu_vx, gpu_vy, gpu_r, 5.0, 475.0, 5.0, 265.0], device='cuda')
    wp.synchronize()
    gpu_2k_fps = BENCHMARK_FRAMES / (time.perf_counter() - start)

    # Warmup (1-kernel fused)
    for _ in range(10):
        wp.launch(physics_fused, dim=TOTAL_BALLS, inputs=[gpu_px, gpu_py, gpu_vx, gpu_vy, gpu_r, dt, 5.0, 475.0, 5.0, 265.0], device='cuda')
    wp.synchronize()

    # Benchmark 1-kernel
    start = time.perf_counter()
    for _ in range(BENCHMARK_FRAMES):
        wp.launch(physics_fused, dim=TOTAL_BALLS, inputs=[gpu_px, gpu_py, gpu_vx, gpu_vy, gpu_r, dt, 5.0, 475.0, 5.0, 265.0], device='cuda')
    wp.synchronize()
    gpu_1k_fps = BENCHMARK_FRAMES / (time.perf_counter() - start)

    # ===== CPU (NumPy) =====
    cpu_px = np.random.uniform(50, 430, TOTAL_BALLS).astype(np.float32)
    cpu_py = np.random.uniform(50, 220, TOTAL_BALLS).astype(np.float32)
    cpu_vx = np.random.uniform(-200, 200, TOTAL_BALLS).astype(np.float32)
    cpu_vy = np.random.uniform(-200, 200, TOTAL_BALLS).astype(np.float32)
    cpu_r = np.random.uniform(8, 20, TOTAL_BALLS).astype(np.float32)

    # Warmup
    for _ in range(10):
        cpu_px += cpu_vx * dt
        cpu_py += cpu_vy * dt

    start = time.perf_counter()
    for _ in range(BENCHMARK_FRAMES):
        cpu_px += cpu_vx * dt
        cpu_py += cpu_vy * dt
        left = cpu_px - cpu_r < 5.0
        right = cpu_px + cpu_r > 475.0
        bottom = cpu_py - cpu_r < 5.0
        top = cpu_py + cpu_r > 265.0
        cpu_px = np.where(left, 5.0 + cpu_r, cpu_px)
        cpu_px = np.where(right, 475.0 - cpu_r, cpu_px)
        cpu_vx = np.where(left | right, -cpu_vx, cpu_vx)
        cpu_py = np.where(bottom, 5.0 + cpu_r, cpu_py)
        cpu_py = np.where(top, 265.0 - cpu_r, cpu_py)
        cpu_vy = np.where(bottom | top, -cpu_vy, cpu_vy)
    cpu_time = time.perf_counter() - start
    cpu_fps = BENCHMARK_FRAMES / cpu_time

    speedup = gpu_1k_fps / cpu_fps
    winner = "GPU" if speedup > 1 else "CPU"
    print(f"{TOTAL_BALLS:>7} | {gpu_2k_fps:>10.0f} FPS | {gpu_1k_fps:>10.0f} FPS | {cpu_fps:>10.0f} FPS | {speedup:>5.1f}x ({winner})")
