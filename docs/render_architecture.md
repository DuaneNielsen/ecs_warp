# Render Architecture

## Overview

This document describes the high-performance rendering architecture combining NVIDIA Warp (GPU physics) with Vulkan (GPU rendering).

## Current Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           FRAME PIPELINE                                 │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   WARP (CUDA)                    CPU                      VULKAN         │
│  ┌───────────────┐         ┌───────────────┐         ┌───────────────┐  │
│  │ Physics       │         │               │         │               │  │
│  │ ┌───────────┐ │  sync   │  Build        │ upload  │  SSBO         │  │
│  │ │ball_pos_x │─┼────────►│  instance     │────────►│  Instance     │  │
│  │ │ball_pos_y │ │ .numpy()│  tuples       │ memcpy  │  Buffer       │  │
│  │ │ball_vel_x │ │         │               │         │               │  │
│  │ │ball_vel_y │ │         │  (Python      │         │  vkCmdDraw()  │  │
│  │ │...        │ │         │   loop)       │         │               │  │
│  │ └───────────┘ │         │               │         │               │  │
│  └───────────────┘         └───────────────┘         └───────────────┘  │
│         │                                                    │           │
│         └──────────────── GPU ──────────────────────────────┘           │
│                                                                          │
│   ⚠️  GPU→CPU→GPU roundtrip (current limitation)                        │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Data Flow Per Frame

1. **Warp Physics (GPU/CUDA)**
   - `integrate_balls` kernel: position += velocity * dt
   - `collide_balls_walls` kernel: ball-wall collision detection/response

2. **Sync to CPU** ⚠️ Bottleneck
   - `wp.array.numpy()` copies Warp arrays from GPU to CPU
   - Python loop builds instance tuples

3. **Upload to Vulkan (GPU)**
   - `update_instance_data()` maps SSBO memory
   - `memcpy` writes packed instance data
   - Unmap/flush

4. **Render (GPU/Vulkan)**
   - Single instanced draw call
   - Vertex shader transforms to viewport grid
   - Fragment shader clips and renders

## Performance

**Current (512 balls, 64 walls, RTX 4090):**

| Stage | Time | Notes |
|-------|------|-------|
| Warp physics | <1ms | GPU parallel |
| GPU→CPU sync | ~1-2ms | `.numpy()` copy |
| Python loop | ~1ms | Build tuples |
| CPU→GPU upload | ~0.5ms | SSBO write |
| Vulkan draw | <0.5ms | Single draw call |
| **Total** | **~60 FPS** | Vsync limited |

**Bottleneck**: The GPU→CPU→GPU roundtrip. Physics runs on CUDA, data copies to CPU, then re-uploads to Vulkan.

## Future Optimization: CUDA-Vulkan Interop

Eliminate the CPU roundtrip by sharing memory between CUDA and Vulkan:

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      OPTIMIZED PIPELINE (Future)                         │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   WARP (CUDA)                                         VULKAN             │
│  ┌───────────────────────────────────────────────────────────────────┐  │
│  │                      SHARED GPU MEMORY                             │  │
│  │  ┌───────────────┐                           ┌───────────────┐    │  │
│  │  │ Warp kernel   │  ──────────────────────►  │ Vertex shader │    │  │
│  │  │ writes to     │      (zero-copy)          │ reads from    │    │  │
│  │  │ shared buffer │                           │ same buffer   │    │  │
│  │  └───────────────┘                           └───────────────┘    │  │
│  └───────────────────────────────────────────────────────────────────┘  │
│                                                                          │
│   ✓ No CPU involvement                                                  │
│   ✓ No memory copies                                                    │
│   ✓ Semaphore sync only                                                 │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
```

**Implementation options:**
1. **Vulkan external memory** + CUDA import
2. **CUDA external memory** + Vulkan import
3. **Warp's built-in Vulkan interop** (if available)

## Vulkan Renderer Details

### Instance Buffer Layout

```
struct InstanceData {  // 48 bytes, std430 aligned
    vec2 position;     // 8 bytes  - NDC coordinates
    vec2 scale;        // 8 bytes  - Scale factors
    vec4 color;        // 16 bytes - RGBA
    float world_id;    // 4 bytes  - Grid cell (0-15)
    float shape_type;  // 4 bytes  - 0=tri, 1=quad, 2=circle
    float _pad[2];     // 8 bytes  - Alignment padding
};
```

### Multi-World Viewport Grid (4x4)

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

world_id → viewport position:
  col = world_id % 4
  row = world_id / 4
```

### Vertex Shader Transform

```glsl
// Map entity position to correct grid cell
uint wid = uint(inst.world_id);
uint col = wid & 3u;      // wid % 4
uint row = wid >> 2u;     // wid / 4

// Scale to 1/4 size and offset to cell
pos = pos * 0.25;
pos.x += (float(col) - 1.5) * 0.5;
pos.y += (float(row) - 1.5) * 0.5;
```

### Fragment Shader Clipping

```glsl
// Discard fragments outside assigned viewport cell
float cellW = 480.0, cellH = 270.0;  // 1920/4, 1080/4
uint col = fragWorldId & 3u;
uint row = fragWorldId >> 2u;

float minX = col * cellW, maxX = minX + cellW;
float minY = row * cellH, maxY = minY + cellH;

if (gl_FragCoord.x < minX || gl_FragCoord.x >= maxX ||
    gl_FragCoord.y < minY || gl_FragCoord.y >= maxY) {
    discard;
}
```

### Shape Types

| Type | Value | Vertices | Description |
|------|-------|----------|-------------|
| Triangle | 0 | 3 | Basic triangle |
| Quad | 1 | 6 | Two triangles (walls) |
| Circle | 2 | 6 | Quad with SDF in fragment shader |

Circle rendering uses signed distance field in fragment shader for smooth anti-aliased edges.

## Double Buffering

Two instance buffers alternate to prevent CPU-GPU sync stalls:

```
Frame 0: CPU writes buffer[0], GPU reads buffer[1]
Frame 1: CPU writes buffer[1], GPU reads buffer[0]
Frame 2: CPU writes buffer[0], GPU reads buffer[1]
...
```

Each buffer has a fence for synchronization:
- Wait for fence before writing (ensure GPU finished reading)
- Signal fence after GPU submit

### Buffer Configuration

```python
MAX_INSTANCES = 10000
INSTANCE_SIZE = 48  # bytes
FRAMES_IN_FLIGHT = 2

# Per buffer: 480 KB
# Total: 960 KB
```

## Code Locations

| Component | File | Key Functions |
|-----------|------|---------------|
| Vulkan renderer | `renderer/vulkan.py` | `update_instance_data()`, `draw_frame()` |
| Warp physics | `warp_ecs/world.py` | `update()`, `get_all_render_data()` |
| Vertex shader | `shaders/triangle_ssbo.vert` | Grid transform, shape generation |
| Fragment shader | `shaders/triangle_ssbo.frag` | Clipping, circle SDF |

## Rendering Pipeline Summary

```
1. VulkanRenderer.initialize()
   ├── Create SSBO instance buffers (2x for double buffering)
   ├── Create descriptor sets binding buffers
   └── Create pipeline with storage buffer layout

2. Per-frame:
   ├── WarpWorld.update(dt)           # GPU physics
   ├── WarpWorld.get_all_render_data() # GPU→CPU sync ⚠️
   ├── VulkanRenderer.update_instance_data(instances)  # CPU→GPU
   └── VulkanRenderer.draw_frame()    # Single instanced draw
```
