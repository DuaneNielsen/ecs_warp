# Render Architecture

## Overview

This document describes the high-performance Vulkan rendering architecture for the ECS system, designed to render thousands of entities efficiently.

## Implementation Status

**Completed:**
- Instanced rendering via storage buffers (SSBO)
- Double-buffered instance data (2 frames in flight)
- 10,000 entities at ~25 FPS with single draw call
- Profiling shows Python ECS iteration is bottleneck (~33ms/frame)

**Performance Breakdown (10,000 entities):**
| Stage | Time | % |
|-------|------|---|
| ECS iteration | ~33ms | 83% |
| GPU upload | ~7ms | 17% |
| GPU draw | ~0.4ms | <1% |

## Asset Approach: Hybrid Model

We use a **hybrid approach** combining shared assets with per-entity overrides:

```
┌─────────────────────────────────────────────────────────┐
│                    Asset System                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │
│  │ circle_mesh │  │ triangle_   │  │ quad_mesh   │     │
│  │ (vertices)  │  │ mesh        │  │ (vertices)  │     │
│  └─────────────┘  └─────────────┘  └─────────────┘     │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    ECS World                            │
│                                                         │
│  Entity 1:              Entity 2:              ...      │
│  ├─ Position(x, y)      ├─ Position(x, y)              │
│  ├─ Shape("circle")     ├─ Shape("triangle")           │
│  ├─ Color(r,g,b,a)      ├─ Color(r,g,b,a)              │
│  └─ Scale(1.0)          └─ Scale(0.5)                  │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

**Shared (Asset System):**
- Mesh vertex data (circle, triangle, quad)
- Shaders and pipelines
- Textures (future)

**Per-Entity (ECS Components):**
- Position
- Color/Tint
- Scale
- Rotation (future)

## High-Performance Pipeline Design

### Goals
- Render 10,000+ entities at 60 FPS
- Minimal CPU overhead per frame
- Efficient GPU utilization

### Key Techniques

#### 1. Instanced Rendering with Storage Buffers

Instead of one draw call per entity, we batch by shape:

```
Current (slow):
  for each entity:
    vkCmdPushConstants(...)   # CPU overhead
    vkCmdDraw(3, 1, ...)      # Draw call overhead

Target (fast):
  Upload all instance data to GPU buffer
  vkCmdDrawIndexed(vertices, instanceCount=entityCount, ...)  # ONE draw call
```

#### 2. GPU Buffer Layout

```
┌────────────────────────────────────────────────────────┐
│              Instance Storage Buffer                    │
├────────────────────────────────────────────────────────┤
│ struct InstanceData {                                  │
│     vec2 position;    // 8 bytes                       │
│     vec2 scale;       // 8 bytes                       │
│     vec4 color;       // 16 bytes                      │
│ };  // 32 bytes per instance, aligned                  │
│                                                        │
│ [Instance 0][Instance 1][Instance 2]...[Instance N]    │
└────────────────────────────────────────────────────────┘
```

#### 3. Vertex Shader Access

```glsl
#version 450

layout(std430, set = 0, binding = 0) readonly buffer InstanceBuffer {
    InstanceData instances[];
};

struct InstanceData {
    vec2 position;
    vec2 scale;
    vec4 color;
};

void main() {
    InstanceData inst = instances[gl_InstanceIndex];
    vec2 pos = vertices[gl_VertexIndex] * inst.scale + inst.position;
    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = inst.color;
}
```

### Data Flow Per Frame

```
┌─────────────────────────────────────────────────────────────────┐
│                         FRAME N                                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  1. ECS UPDATE PHASE                                            │
│     ┌──────────────┐                                            │
│     │ MovementSys  │──▶ Updates Position components             │
│     │ HealthSys    │──▶ Updates Health, may remove entities     │
│     │ SpawnSys     │──▶ Creates new entities                    │
│     └──────────────┘                                            │
│            │                                                     │
│            ▼                                                     │
│  2. RENDER EXTRACT PHASE                                        │
│     ┌──────────────────────────────────────────────────┐        │
│     │ RenderSystem queries: (Position, Shape, Color)   │        │
│     │                                                   │        │
│     │ Groups entities by Shape type:                   │        │
│     │   circles[]    = [(pos, color, scale), ...]      │        │
│     │   triangles[]  = [(pos, color, scale), ...]      │        │
│     └──────────────────────────────────────────────────┘        │
│            │                                                     │
│            ▼                                                     │
│  3. GPU UPLOAD PHASE                                            │
│     ┌──────────────────────────────────────────────────┐        │
│     │ Map staging buffer[frame % 2]                    │        │
│     │ memcpy(circles instance data)                    │        │
│     │ memcpy(triangles instance data)                  │        │
│     │ Unmap / Flush                                    │        │
│     └──────────────────────────────────────────────────┘        │
│            │                                                     │
│            ▼                                                     │
│  4. COMMAND RECORDING PHASE                                     │
│     ┌──────────────────────────────────────────────────┐        │
│     │ vkBeginCommandBuffer                             │        │
│     │ vkCmdBeginRenderPass                             │        │
│     │                                                   │        │
│     │ // Draw all circles (one call)                   │        │
│     │ vkCmdBindPipeline(circle_pipeline)               │        │
│     │ vkCmdBindDescriptorSets(circle_instances)        │        │
│     │ vkCmdDraw(circle_verts, circle_count, 0, 0)      │        │
│     │                                                   │        │
│     │ // Draw all triangles (one call)                 │        │
│     │ vkCmdBindPipeline(triangle_pipeline)             │        │
│     │ vkCmdBindDescriptorSets(triangle_instances)      │        │
│     │ vkCmdDraw(triangle_verts, triangle_count, 0, 0)  │        │
│     │                                                   │        │
│     │ vkCmdEndRenderPass                               │        │
│     │ vkEndCommandBuffer                               │        │
│     └──────────────────────────────────────────────────┘        │
│            │                                                     │
│            ▼                                                     │
│  5. SUBMIT & PRESENT                                            │
│     ┌──────────────────────────────────────────────────┐        │
│     │ vkQueueSubmit(cmd, signal: renderComplete)       │        │
│     │ vkQueuePresentKHR(swapchain image)               │        │
│     └──────────────────────────────────────────────────┘        │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Double Buffering for CPU-GPU Sync

To avoid stalls, maintain two instance buffers:

```
Frame 0: Write to buffer[0], GPU reads buffer[1]
Frame 1: Write to buffer[1], GPU reads buffer[0]
Frame 2: Write to buffer[0], GPU reads buffer[1]
...
```

```python
class InstanceBufferPool:
    def __init__(self, max_instances: int, frames_in_flight: int = 2):
        self.buffers = []
        for _ in range(frames_in_flight):
            self.buffers.append(create_buffer(
                size=max_instances * INSTANCE_SIZE,
                usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                memory=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            ))
        self.current_frame = 0

    def get_write_buffer(self):
        return self.buffers[self.current_frame % len(self.buffers)]

    def advance(self):
        self.current_frame += 1
```

### Memory Layout Considerations

#### Struct Alignment (std430)
```
InstanceData (32 bytes, aligned):
  offset 0:  vec2 position  (8 bytes)
  offset 8:  vec2 scale     (8 bytes)
  offset 16: vec4 color     (16 bytes)
```

#### Buffer Sizing
```
Max entities: 10,000
Instance size: 32 bytes
Buffer size: 320,000 bytes (~312 KB per buffer)
Total (2 buffers): ~625 KB
```

### Shape Registry

```python
@dataclass
class ShapeDef:
    name: str
    vertex_count: int
    vertex_offset: int  # Offset in shared vertex buffer
    pipeline: VkPipeline

class ShapeRegistry:
    def __init__(self):
        self.shapes: dict[str, ShapeDef] = {}
        self.vertex_buffer: VkBuffer  # All shapes' vertices

    def register(self, name: str, vertices: list[vec2]):
        # Append to vertex buffer, record offset
        ...

    def get(self, name: str) -> ShapeDef:
        return self.shapes[name]
```

### Rendering Components (ECS)

```python
@dataclass
class Position:
    x: float = 0.0
    y: float = 0.0

@dataclass
class Scale:
    x: float = 1.0
    y: float = 1.0

@dataclass
class Color:
    r: float = 1.0
    g: float = 1.0
    b: float = 1.0
    a: float = 1.0

@dataclass
class Shape:
    type: str = "circle"  # References ShapeRegistry
```

### RenderSystem Implementation

```python
class RenderSystem(System):
    def __init__(self, renderer: VulkanRenderer):
        self.renderer = renderer
        self.instance_data: dict[str, list[InstanceData]] = {}

    def update(self, delta_time: float):
        # Clear previous frame's data
        self.instance_data.clear()

        # Extract render data from ECS
        for entity, (pos, shape) in self.world.query(Position, Shape):
            color = self.world.get_component(entity, Color) or Color()
            scale = self.world.get_component(entity, Scale) or Scale()

            if shape.type not in self.instance_data:
                self.instance_data[shape.type] = []

            self.instance_data[shape.type].append(InstanceData(
                position=(pos.x, pos.y),
                scale=(scale.x, scale.y),
                color=(color.r, color.g, color.b, color.a)
            ))

        # Submit to renderer
        self.renderer.draw_instanced(self.instance_data)
```

## Performance Results

**Measured on RTX 4090:**

| Entity Count | Draw Calls | Measured FPS | Bottleneck |
|--------------|------------|--------------|------------|
| 100          | 1          | 60+ (vsync)  | None       |
| 1,000        | 1          | 60+ (vsync)  | None       |
| 10,000       | 1          | ~25          | Python ECS |
| 100,000      | 1          | ~2-3         | Python ECS |

**Key Finding:** GPU is essentially free (<1ms draw time). The bottleneck is entirely Python:
- ECS `world.query()` iteration with 4 `get_component()` calls per entity
- Data packing loop in `update_instance_data()`

**Potential Optimizations:**
- Use numpy arrays for bulk data operations
- Cache component lookups in ECS
- Move to compiled ECS library (esper, Cython)

## Future Optimizations

1. **Frustum Culling:** Skip off-screen entities before upload
2. **Spatial Partitioning:** Accelerate culling with grid/quadtree
3. **Indirect Drawing:** `vkCmdDrawIndirect` for GPU-driven culling
4. **Compute Shaders:** Update positions on GPU, skip CPU round-trip
5. **Multi-threaded Extraction:** Parallel query across archetypes
