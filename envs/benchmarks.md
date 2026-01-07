# Gridworld Benchmarks

Performance benchmarks for the gridworld environment at various scales.

Hardware: NVIDIA GeForce RTX 4090, CUDA 12.8

## Raw Warp Benchmark

Direct Warp kernel execution without JAX wrapper overhead.

```bash
uv run python envs/benchmark_gridworld.py
```

```
Config           Grid    Steps/s   World-steps/s
--------------------------------------------------
8x8                64      3,968       8,125,440
32x32           1,024      4,002       8,197,071
64x64           4,096      4,402       9,015,587
128x128        16,384      2,243       4,594,062
256x256        65,536        579       1,185,081
512x512       262,144        144         294,092
```

Peak throughput: **9M world-steps/sec** at 64x64 grid with 2048 parallel environments.

## JAX Wrapper Benchmark

Using `jax.lax.scan` with Warp FFI integration.

```bash
uv run python envs/benchmark_gridworld_jax.py
```

```
Config           Grid    Steps/s   World-steps/s
--------------------------------------------------
8x8                64        702       1,436,975
32x32           1,024        729       1,493,516
64x64           4,096        694       1,420,959
128x128        16,384        448         918,249
256x256        65,536        122         249,603
```

Peak throughput: **1.5M world-steps/sec** at 32x32 grid with 2048 parallel environments.

## Notes

- Default configuration: 2048 parallel worlds, 1000 steps, 100 warmup steps
- JAX wrapper adds ~6x overhead due to FFI boundary crossing and pytree management
- Large grids (512x512) may exceed GPU memory with JAX wrapper
- Use `--profile` flag for per-kernel timing breakdown
