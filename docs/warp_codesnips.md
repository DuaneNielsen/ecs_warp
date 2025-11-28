# NVIDIA Warp Code Snippets

Reference guide for NVIDIA Warp Python framework - GPU-accelerated simulation and graphics.

## Installation

```bash
pip install warp-lang
# With examples:
pip install warp-lang[examples]
```

Requirements: Python 3.9+, CUDA driver 525+ for CUDA 12.x

---

## Basic Kernel Structure

### Simple Kernel

```python
import warp as wp

@wp.kernel
def add_kernel(a: wp.array(dtype=float),
               b: wp.array(dtype=float),
               c: wp.array(dtype=float)):
    tid = wp.tid()
    c[tid] = a[tid] + b[tid]

# Launch
wp.launch(add_kernel, dim=1024, inputs=[a, b], outputs=[c], device="cuda")
```

### Multi-dimensional Launch

```python
@wp.kernel
def grid_kernel(data: wp.array(dtype=float, ndim=3)):
    i, j, k = wp.tid()
    data[i, j, k] = float(i + j + k)

wp.launch(grid_kernel, dim=(128, 128, 3), inputs=[data])
```

---

## Array Operations

### Creation

```python
# Zero-initialized
a = wp.zeros(shape=1024, dtype=float, device="cuda")

# Multi-dimensional
b = wp.zeros(shape=(1024, 16), dtype=float, device="cuda")

# Empty (uninitialized)
c = wp.empty(1024, dtype=wp.vec3)

# From NumPy (zero-copy on CPU)
import numpy as np
arr_np = np.random.rand(1024).astype(np.float32)
arr_wp = wp.array(arr_np, dtype=float, copy=False, device="cpu")

# With gradients enabled
grad_arr = wp.zeros(1024, dtype=float, requires_grad=True)
```

### Device Transfer

```python
# CPU to GPU
device_array = host_array.to("cuda")

# Copy between arrays
wp.copy(dest_array, src_array)

# Back to NumPy
np_array = wp_array.numpy()
```

### Transformations

```python
flattened = arr.flatten()
reshaped = arr.reshape((new_shape))
view = arr.view(new_dtype)
transposed = arr.transpose()
```

---

## Data Types

### Vectors and Matrices

```python
@wp.kernel
def vector_ops(positions: wp.array(dtype=wp.vec3),
               velocities: wp.array(dtype=wp.vec3)):
    tid = wp.tid()

    # Vector creation
    v = wp.vec3(1.0, 2.0, 3.0)

    # Operations
    dot_product = wp.dot(positions[tid], velocities[tid])
    cross_product = wp.cross(positions[tid], velocities[tid])
    length = wp.length(positions[tid])
    normalized = wp.normalize(velocities[tid])

    # Component access
    x = positions[tid][0]
    y = positions[tid][1]
    z = positions[tid][2]
```

### Custom Structs

```python
@wp.struct
class Particle:
    position: wp.vec3
    velocity: wp.vec3
    mass: float
    active: int

@wp.kernel
def update_particles(particles: wp.array(dtype=Particle), dt: float):
    tid = wp.tid()
    p = particles[tid]
    if p.active:
        p.position = p.position + p.velocity * dt
    particles[tid] = p
```

---

## User Functions

```python
@wp.func
def square(x: float):
    return x * x

@wp.func
def compute_force(pos: wp.vec3, target: wp.vec3, strength: float):
    delta = target - pos
    dist = wp.length(delta)
    if dist > 0.0:
        return wp.normalize(delta) * strength / (dist * dist)
    return wp.vec3(0.0, 0.0, 0.0)

@wp.kernel
def apply_forces(positions: wp.array(dtype=wp.vec3),
                 forces: wp.array(dtype=wp.vec3),
                 target: wp.vec3):
    tid = wp.tid()
    forces[tid] = compute_force(positions[tid], target, 10.0)
```

---

## Particle Integration (Physics)

```python
@wp.kernel
def integrate(x: wp.array(dtype=wp.vec3),
              v: wp.array(dtype=wp.vec3),
              f: wp.array(dtype=wp.vec3),
              inv_mass: wp.array(dtype=float),
              gravity: wp.vec3,
              dt: float):
    tid = wp.tid()

    x0 = x[tid]
    v0 = v[tid]
    f_ext = f[tid]
    w = inv_mass[tid]

    # Semi-implicit Euler
    v1 = v0 + (f_ext * w + gravity) * dt
    x1 = x0 + v1 * dt

    x[tid] = x1
    v[tid] = v1
```

---

## Boundary Handling

```python
@wp.kernel
def apply_bounds(positions: wp.array(dtype=wp.vec3),
                 velocities: wp.array(dtype=wp.vec3),
                 damping: float,
                 bounds_min: wp.vec3,
                 bounds_max: wp.vec3):
    tid = wp.tid()
    x = positions[tid]
    v = velocities[tid]

    # X bounds
    if x[0] < bounds_min[0]:
        x = wp.vec3(bounds_min[0], x[1], x[2])
        v = wp.vec3(-v[0] * damping, v[1], v[2])
    if x[0] > bounds_max[0]:
        x = wp.vec3(bounds_max[0], x[1], x[2])
        v = wp.vec3(-v[0] * damping, v[1], v[2])

    # Y bounds
    if x[1] < bounds_min[1]:
        x = wp.vec3(x[0], bounds_min[1], x[2])
        v = wp.vec3(v[0], -v[1] * damping, v[2])
    if x[1] > bounds_max[1]:
        x = wp.vec3(x[0], bounds_max[1], x[2])
        v = wp.vec3(v[0], -v[1] * damping, v[2])

    # Z bounds
    if x[2] < bounds_min[2]:
        x = wp.vec3(x[0], x[1], bounds_min[2])
        v = wp.vec3(v[0], v[1], -v[2] * damping)
    if x[2] > bounds_max[2]:
        x = wp.vec3(x[0], x[1], bounds_max[2])
        v = wp.vec3(v[0], v[1], -v[2] * damping)

    positions[tid] = x
    velocities[tid] = v
```

---

## Hash Grid (Spatial Queries)

```python
# Create hash grid
grid = wp.HashGrid(dim_x=64, dim_y=64, dim_z=64)

# Build from positions
grid.build(positions, radius=2.0)

@wp.kernel
def neighbor_sum(grid: wp.uint64,
                 points: wp.array(dtype=wp.vec3),
                 output: wp.array(dtype=wp.vec3),
                 radius: float):
    tid = wp.tid()
    p = points[tid]

    # Query neighbors
    query = wp.hash_grid_query(grid, p, radius)
    index = int(0)
    sum = wp.vec3(0.0, 0.0, 0.0)

    while wp.hash_grid_query_next(query, index):
        neighbor = points[index]
        dist = wp.length(p - neighbor)
        if dist <= radius and dist > 0.0:
            sum = sum + neighbor

    output[tid] = sum

# Launch with grid ID
wp.launch(neighbor_sum, dim=n, inputs=[grid.id, positions, output, 2.0])
```

---

## Mesh Operations

### Creating a Mesh

```python
# From arrays
mesh = wp.Mesh(
    points=wp.array(vertices, dtype=wp.vec3),
    indices=wp.array(indices, dtype=int)
)
```

### Mesh Collision Query

```python
@wp.kernel
def mesh_collision(positions: wp.array(dtype=wp.vec3),
                   velocities: wp.array(dtype=wp.vec3),
                   mesh: wp.uint64,
                   margin: float,
                   dt: float):
    tid = wp.tid()
    x = positions[tid]
    v = velocities[tid]

    # Predict position
    xpred = x + v * dt

    # Query closest point on mesh
    max_dist = 1.5
    query = wp.mesh_query_point_sign_normal(mesh, xpred, max_dist)

    if query.result:
        # Get closest point
        p = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        delta = xpred - p
        dist = wp.length(delta) * query.sign
        err = dist - margin

        if err < 0.0:
            # Push out of collision
            n = wp.normalize(delta) * query.sign
            xpred = xpred - n * err

    # Update velocity and position
    v = (xpred - x) / dt
    positions[tid] = xpred
    velocities[tid] = v

# Launch with mesh ID
wp.launch(mesh_collision, dim=n, inputs=[pos, vel, mesh.id, 0.1, dt])
```

### Raycasting

```python
@wp.kernel
def raycast(mesh: wp.uint64,
            cam_pos: wp.vec3,
            width: int,
            height: int,
            pixels: wp.array(dtype=wp.vec3)):
    tid = wp.tid()

    x = tid % width
    y = tid // width

    # Compute normalized screen coordinates
    sx = 2.0 * float(x) / float(height) - 1.0
    sy = 2.0 * float(y) / float(height) - 1.0

    # Ray origin and direction
    ro = cam_pos
    rd = wp.normalize(wp.vec3(sx, sy, -1.0))

    color = wp.vec3(0.0, 0.0, 0.0)

    query = wp.mesh_query_ray(mesh, ro, rd, 1.0e6)
    if query.result:
        # Shade by normal
        color = query.normal * 0.5 + wp.vec3(0.5, 0.5, 0.5)

    pixels[tid] = color
```

---

## SPH Fluid Simulation

```python
@wp.func
def sph_density_kernel(r: wp.vec3, h: float):
    """Poly6 kernel for density estimation"""
    dist_sq = wp.dot(r, r)
    h_sq = h * h
    if dist_sq < h_sq:
        diff = h_sq - dist_sq
        return diff * diff * diff
    return 0.0

@wp.kernel
def compute_density(grid: wp.uint64,
                    positions: wp.array(dtype=wp.vec3),
                    densities: wp.array(dtype=float),
                    mass: float,
                    h: float):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x = positions[i]

    rho = 0.0
    neighbors = wp.hash_grid_query(grid, x, h)

    for index in neighbors:
        r = x - positions[index]
        rho = rho + sph_density_kernel(r, h)

    # Normalize
    norm = 315.0 * mass / (64.0 * 3.14159 * h * h * h * h * h * h * h * h * h)
    densities[i] = norm * rho

@wp.kernel
def compute_pressure_force(grid: wp.uint64,
                           positions: wp.array(dtype=wp.vec3),
                           velocities: wp.array(dtype=wp.vec3),
                           densities: wp.array(dtype=float),
                           accelerations: wp.array(dtype=wp.vec3),
                           stiffness: float,
                           rest_density: float,
                           h: float):
    tid = wp.tid()
    i = wp.hash_grid_point_id(grid, tid)
    x = positions[i]
    rho = densities[i]
    pressure = stiffness * (rho - rest_density)

    force = wp.vec3(0.0, 0.0, 0.0)
    neighbors = wp.hash_grid_query(grid, x, h)

    for index in neighbors:
        if index != i:
            r = positions[index] - x
            dist = wp.length(r)
            if dist < h and dist > 0.0:
                neighbor_rho = densities[index]
                neighbor_pressure = stiffness * (neighbor_rho - rest_density)

                # Spiky gradient
                grad = -r / dist * (h - dist) * (h - dist)
                force = force + grad * (pressure + neighbor_pressure) / (2.0 * neighbor_rho)

    accelerations[i] = force / rho
```

---

## Differentiable Simulation

### Tape Recording

```python
# Create arrays with gradients
x = wp.zeros(1024, dtype=wp.vec3, requires_grad=True)
loss = wp.zeros(1, dtype=float, requires_grad=True)

# Record forward pass
tape = wp.Tape()
with tape:
    wp.launch(forward_kernel, dim=1024, inputs=[x, ...])
    wp.launch(loss_kernel, dim=1, inputs=[..., loss])

# Backward pass
tape.backward(loss)

# Access gradients
print(x.grad)
```

### PyTorch Integration

```python
import torch
import warp as wp

@wp.kernel
def compute(inputs: wp.array(dtype=wp.vec2),
            outputs: wp.array(dtype=float)):
    i = wp.tid()
    x = inputs[i]
    outputs[i] = (1.0 - x[0]) ** 2.0 + 100.0 * (x[1] - x[0] ** 2.0) ** 2.0

class WarpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xy, n):
        ctx.xy = wp.from_torch(xy, dtype=wp.vec2, requires_grad=True)
        ctx.n = n
        ctx.z = wp.zeros(n, requires_grad=True)

        wp.launch(compute, dim=n, inputs=[ctx.xy], outputs=[ctx.z])
        return wp.to_torch(ctx.z)

    @staticmethod
    def backward(ctx, adj_z):
        ctx.z.grad = wp.from_torch(adj_z)

        wp.launch(compute, dim=ctx.n,
                  inputs=[ctx.xy], outputs=[ctx.z],
                  adj_inputs=[ctx.xy.grad], adj_outputs=[ctx.z.grad],
                  adjoint=True)

        return wp.to_torch(ctx.xy.grad), None

# Usage
xy = torch.randn(1000, 2, requires_grad=True, device="cuda")
z = WarpFunction.apply(xy, 1000)
z.sum().backward()
```

### Custom Gradient Functions

```python
@wp.func
def safe_sqrt(x: float):
    return wp.sqrt(x)

@wp.func_grad(safe_sqrt)
def adj_safe_sqrt(x: float, adj_ret: float):
    if x > 0.0:
        wp.adjoint[x] += 1.0 / (2.0 * wp.sqrt(x)) * adj_ret
```

---

## Stream and Device Management

### Scoped Device

```python
with wp.ScopedDevice("cuda:0"):
    a = wp.zeros(1024, dtype=float)  # On cuda:0
    wp.launch(kernel, dim=1024, inputs=[a])
```

### Streams

```python
stream = wp.Stream(device="cuda:0")

# Launch on specific stream
wp.launch(kernel, dim=1024, inputs=[a], stream=stream)

# Synchronize
wp.synchronize_stream(stream)

# Context manager
with wp.ScopedStream(stream):
    wp.launch(kernel1, dim=1024, inputs=[a])
    wp.launch(kernel2, dim=1024, inputs=[b])
```

### Events for Synchronization

```python
event = wp.Event(device="cuda:0", enable_timing=True)
stream.record_event(event)
other_stream.wait_event(event)
```

---

## CUDA Graph Capture

```python
# Check if device supports graphs
if wp.get_device().is_cuda:
    wp.capture_begin()

    for _ in range(substeps):
        wp.launch(kernel1, dim=n, inputs=[...])
        wp.launch(kernel2, dim=n, inputs=[...])

    graph = wp.capture_end()

    # Replay captured graph (faster than individual launches)
    for frame in range(num_frames):
        wp.capture_launch(graph)
```

---

## Random Number Generation

```python
@wp.kernel
def random_init(positions: wp.array(dtype=wp.vec3),
                seed: int):
    tid = wp.tid()

    # Initialize RNG state
    state = wp.rand_init(seed, tid)

    # Generate random values
    x = wp.randf(state)           # Uniform [0, 1]
    y = wp.randf(state, -1.0, 1.0) # Uniform [-1, 1]
    z = wp.randn(state)           # Normal distribution

    positions[tid] = wp.vec3(x, y, z)
```

---

## Timing and Profiling

```python
# Scoped timer
with wp.ScopedTimer("simulation step"):
    wp.launch(kernel, dim=n, inputs=[...])

# Timer with dictionary output
timers = {}
with wp.ScopedTimer("physics", dict=timers):
    wp.launch(forces, dim=n, inputs=[...])
    wp.launch(integrate, dim=n, inputs=[...])

print(timers)  # {'physics': 0.00123}
```

---

## Complete Simulation Loop Example

```python
import warp as wp
import numpy as np

wp.init()

@wp.kernel
def integrate(x: wp.array(dtype=wp.vec3),
              v: wp.array(dtype=wp.vec3),
              gravity: wp.vec3,
              dt: float):
    tid = wp.tid()
    v[tid] = v[tid] + gravity * dt
    x[tid] = x[tid] + v[tid] * dt

class Simulation:
    def __init__(self, n=10000, device="cuda"):
        self.n = n
        self.device = device
        self.dt = 1.0 / 60.0

        # Initialize arrays
        rng = np.random.default_rng(42)
        init_pos = rng.random((n, 3)).astype(np.float32) * 10.0

        self.positions = wp.array(init_pos, dtype=wp.vec3, device=device)
        self.velocities = wp.zeros(n, dtype=wp.vec3, device=device)
        self.gravity = wp.vec3(0.0, -9.8, 0.0)

    def step(self):
        wp.launch(integrate, dim=self.n,
                  inputs=[self.positions, self.velocities, self.gravity, self.dt],
                  device=self.device)

    def get_positions(self):
        return self.positions.numpy()

if __name__ == "__main__":
    sim = Simulation()
    for _ in range(100):
        sim.step()
    print(sim.get_positions()[:5])
```

---

## References

- [NVIDIA Warp GitHub](https://github.com/NVIDIA/warp)
- [Warp Documentation](https://nvidia.github.io/warp/)
- [NVIDIA Developer Page](https://developer.nvidia.com/warp-python)
