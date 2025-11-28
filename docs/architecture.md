# ECS Warp Architecture

GPU-accelerated Entity Component System using NVIDIA Warp for physics and Vulkan for rendering.

## Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         Application Layer                            │
│                    (bouncing_ball_warp.py)                          │
└─────────────────────┬───────────────────────────────────────────────┘
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
┌───────────────────┐       ┌───────────────────┐
│    Warp ECS       │       │  Vulkan Renderer  │
│   (warp_ecs/)     │       │   (renderer/)     │
│                   │       │                   │
│  ┌─────────────┐  │       │  ┌─────────────┐  │
│  │ WarpWorld   │  │       │  │VulkanRenderer│ │
│  └─────────────┘  │       │  └─────────────┘  │
│  ┌─────────────┐  │       │                   │
│  │ComponentArr │  │       │  SSBO Instancing  │
│  └─────────────┘  │       │  Double Buffered  │
│  ┌─────────────┐  │       │                   │
│  │  Kernels    │  │       └───────────────────┘
│  └─────────────┘  │               │
└───────────────────┘               │
        │                           │
        ▼                           ▼
┌───────────────────────────────────────────────────────────────────┐
│                            GPU (CUDA + Vulkan)                     │
└───────────────────────────────────────────────────────────────────┘
```

## Components

### Warp ECS (`warp_ecs/`)

GPU-accelerated ECS using NVIDIA Warp with Structure of Arrays (SoA) pattern.

#### ComponentArrays (`components.py`)

Fixed-size parallel arrays for each component property:

```python
# Ball arrays (SoA)
ball_pos_x: wp.array(dtype=float)    # X positions
ball_pos_y: wp.array(dtype=float)    # Y positions
ball_vel_x: wp.array(dtype=float)    # X velocities
ball_vel_y: wp.array(dtype=float)    # Y velocities
ball_radius: wp.array(dtype=float)   # Collision radii
ball_color_r/g/b/a: wp.array(...)    # RGBA colors
ball_scale: wp.array(dtype=float)    # Render scale
ball_world_id: wp.array(dtype=int)   # World assignment (0-15)

# Wall arrays (SoA)
wall_pos_x/y: wp.array(...)          # Center position
wall_width/height: wp.array(...)     # Dimensions
wall_rotation: wp.array(...)         # Rotation (radians)
wall_color_r/g/b/a: wp.array(...)    # RGBA colors
wall_scale_x/y: wp.array(...)        # Render scale
wall_world_id: wp.array(dtype=int)   # World assignment
```

**Design Decisions:**
- Fixed-size arrays allocated at startup (no dynamic growth)
- Separate arrays per property for optimal GPU memory access patterns
- Entity index is implicit (array position = entity ID)

#### WarpWorld (`world.py`)

Manages entities and runs physics systems as Warp kernels.

**Entity Management:**
```python
world = WarpWorld(max_balls=1000, max_walls=100, device="cuda")
world.add_ball(pos_x, pos_y, vel_x, vel_y, radius, r, g, b, a, scale, world_id)
world.add_wall(pos_x, pos_y, width, height, rotation, r, g, b, a, scale_x, scale_y, world_id)
```

**Physics Kernels:**

1. `integrate_balls` - Position integration
   ```
   pos += vel * dt
   ```

2. `collide_balls_walls` - Ball-wall collision detection and response
   - Finds closest point on wall AABB to ball center
   - Computes penetration depth and collision normal
   - Pushes ball out of wall
   - Reflects velocity component along normal

#### Data Flow

```
Frame N:
  1. world.update(dt)
     ├── Launch integrate_balls kernel (parallel over all balls)
     └── Launch collide_balls_walls kernel (parallel over all balls)

  2. world.get_all_render_data()
     ├── Sync GPU arrays to CPU (wp.array.numpy())
     └── Convert to instance tuples (ndc_x, ndc_y, scale, color, world_id, shape)

  3. renderer.update_instance_data(instances)
     └── Upload to Vulkan SSBO

  4. renderer.draw_frame()
     └── Single instanced draw call
```

### Vulkan Renderer (`renderer/`)

SSBO-based instanced rendering with double buffering.

**Instance Data Format (per entity):**
```
struct Instance {
    vec2 position;     // NDC coordinates (-1 to 1)
    vec2 scale;        // Scale factors
    vec4 color;        // RGBA
    float world_id;    // Grid cell (0-15)
    float shape_type;  // 0=triangle, 1=quad, 2=circle
}
```

**Rendering Pipeline:**
1. Vertex shader reads instance data from SSBO
2. Applies world_id transform (4x4 grid viewport)
3. Generates shape vertices based on shape_type
4. Fragment shader handles circle anti-aliasing and viewport clipping

### Multi-World System

16 independent simulation worlds rendered in a 4x4 grid:

```
┌─────┬─────┬─────┬─────┐
│  0  │  1  │  2  │  3  │
├─────┼─────┼─────┼─────┤
│  4  │  5  │  6  │  7  │
├─────┼─────┼─────┼─────┤
│  8  │  9  │ 10  │ 11  │
├─────┼─────┼─────┼─────┤
│ 12  │ 13  │ 14  │ 15  │
└─────┴─────┴─────┴─────┘
```

- Each world has its own boundary walls
- Balls only collide with walls in their world (`world_id` check in kernel)
- Shader transforms entities to correct viewport cell

## File Structure

```
ecs_warp/
├── warp_ecs/                 # GPU-accelerated ECS
│   ├── __init__.py
│   ├── components.py         # SoA component arrays
│   └── world.py              # WarpWorld + physics kernels
│
├── ecs/                      # Original Python ECS (legacy)
│   ├── world.py              # Archetype-based world
│   ├── archetype.py          # Component storage
│   ├── entity.py             # Entity class
│   └── system.py             # Base system class
│
├── renderer/
│   └── vulkan.py             # VulkanRenderer with SSBO instancing
│
├── shaders/
│   ├── triangle_ssbo.vert    # Vertex shader (shapes + grid transform)
│   └── triangle_ssbo.frag    # Fragment shader (circles + clipping)
│
├── bouncing_ball_warp.py     # Warp-accelerated demo
├── bouncing_ball.py          # Original Python physics demo
├── components.py             # Python component definitions
├── systems.py                # Python ECS systems
├── config.py                 # Global constants
└── timer.py                  # Profiling utilities
```

## Performance Characteristics

### GPU Physics (Warp)

| Metric | Value |
|--------|-------|
| Balls | 512 |
| Walls | 64 |
| Collision checks/frame | 32,768 |
| Frame rate | 60 FPS |
| First frame (JIT compile) | ~700ms |
| Subsequent frames | <16ms |

### Memory Layout

**Warp Arrays (CUDA):**
- Ball data: `512 × 11 floats × 4 bytes = 22 KB`
- Wall data: `64 × 12 floats × 4 bytes = 3 KB`

**Vulkan SSBO:**
- Instance buffer: `10,000 × 48 bytes = 480 KB` (per frame)
- Double buffered: `960 KB` total

### Parallelism

- Integration kernel: 512 threads (1 per ball)
- Collision kernel: 512 threads, each checks 64 walls
- All balls processed simultaneously on GPU

## Comparison: Python ECS vs Warp ECS

| Aspect | Python ECS | Warp ECS |
|--------|-----------|----------|
| Storage | Archetype-based | Fixed SoA arrays |
| Physics | Sequential Python | Parallel GPU kernels |
| Entity queries | O(archetypes × entities) | Direct array index |
| Add/remove entities | Dynamic (archetype moves) | Fixed capacity |
| Memory | Python objects | Contiguous GPU arrays |
| Best for | Flexibility, prototyping | Performance, large counts |

## Extending the System

### Adding a New Component

1. Add arrays to `ComponentArrays.__init__()`:
   ```python
   self.ball_mass = wp.zeros(max_balls, dtype=float, device=device)
   ```

2. Update `add_ball()` to accept and store the new property

3. Update kernels to use the new array

### Adding a New Kernel

1. Define kernel in `world.py`:
   ```python
   @wp.kernel
   def apply_gravity(vel_y: wp.array(dtype=float), gravity: float, dt: float, n: int):
       tid = wp.tid()
       if tid >= n:
           return
       vel_y[tid] = vel_y[tid] + gravity * dt
   ```

2. Launch in `WarpWorld.update()`:
   ```python
   wp.launch(apply_gravity, dim=num_balls,
             inputs=[c.ball_vel_y, -9.8, dt, num_balls])
   ```

### Adding Ball-Ball Collisions

For O(n²) approach:
```python
@wp.kernel
def collide_balls_balls(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    num_balls: int
):
    tid = wp.tid()
    if tid >= num_balls:
        return

    for other in range(num_balls):
        if other == tid:
            continue
        if world_id[other] != world_id[tid]:
            continue
        # Check collision and resolve...
```

For better scaling, use `wp.HashGrid` for spatial partitioning (see `docs/warp_codesnips.md`).
