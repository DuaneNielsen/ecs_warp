# Code Snippets Reference

Quick copy-paste reference for common patterns.

---

## Create Entity with Components

```python
from ecs import World
from components import Position, Velocity, Scale, Color, Renderable, WorldId

world = World()

entity = world.create_entity()
world.add_component(entity, WorldId(0))  # Assign to world 0-3
world.add_component(entity, Position(100, 100))
world.add_component(entity, Velocity(50, 25))
world.add_component(entity, Scale(0.5, 0.5))
world.add_component(entity, Color(1.0, 0.5, 0.2, 1.0))
world.add_component(entity, Renderable())
```

---

## Query Entities

```python
# Simple query - returns list of (entity, component1, component2, ...)
for entity, position in world.query(Position):
    print(f"{entity}: {position.x}, {position.y}")

# Get optional component
color = world.get_component(entity, Color)
if color:
    print(f"Color: {color.r}, {color.g}, {color.b}")
```

---

## Archetype Query (Cache-Efficient)

```python
# Best for bulk operations - iterates contiguous arrays
for archetype, entities, (positions, velocities) in world.query_archetype(Position, Velocity):
    for i in range(len(entities)):
        positions[i].x += velocities[i].dx * delta_time
        positions[i].y += velocities[i].dy * delta_time
```

---

## Create a System

```python
from ecs import System
from components import Position, Velocity

class MovementSystem(System):
    def update(self, delta_time: float):
        for entity, pos, vel in self.world.query(Position, Velocity):
            pos.x += vel.dx * delta_time
            pos.y += vel.dy * delta_time

# Register system
world.add_system(MovementSystem())
```

---

## Timer Profiling

```python
from timer import timer

timer.start('my_section')
# ... do work ...
timer.stop('my_section')

# Print averages (call once per second)
timer.report()
```

---

## Coordinate Conversion

```python
from config import WIDTH, HEIGHT

# Pixel to NDC (-1 to 1)
ndc_x = (pixel_x / WIDTH) * 2.0 - 1.0
ndc_y = (pixel_y / HEIGHT) * 2.0 - 1.0

# NDC to Pixel
pixel_x = (ndc_x + 1.0) * 0.5 * WIDTH
pixel_y = (ndc_y + 1.0) * 0.5 * HEIGHT
```

---

## Renderer Instance Data

```python
# Pack instance: (x, y, scale_x, scale_y, r, g, b, a, world_id)
instances = []
instances.append((ndc_x, ndc_y, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0))  # Red triangle, world 0

renderer.update_instance_data(instances)
renderer.draw_frame()
```

---

## Main Loop

```python
import time
from timer import timer

clock = time.perf_counter
last_time = clock() * 1000
last_frame = clock()
fps = 0

while renderer.running:
    now = clock()
    delta_time = now - last_frame
    last_frame = now

    # FPS counter
    fps += 1
    if clock() * 1000 - last_time >= 1000:
        print(f"FPS: {fps}")
        timer.report()
        last_time = clock() * 1000
        fps = 0

    if not renderer.process_events():
        break

    world.update(delta_time)
```

---

## GLSL: Storage Buffer Shader (Multi-World)

```glsl
#version 450

struct InstanceData {
    vec2 position;
    vec2 scale;
    vec4 color;
    float world_id;
    float _pad1, _pad2, _pad3;
};

layout(std430, set = 0, binding = 0) readonly buffer InstanceBuffer {
    InstanceData instances[];
};

layout(location = 0) out vec4 fragColor;
layout(location = 1) flat out uint fragWorldId;

void main() {
    InstanceData inst = instances[gl_InstanceIndex];
    vec2 pos = vertices[gl_VertexIndex] * inst.scale + inst.position;

    // Map to 2x2 viewport grid
    uint wid = uint(inst.world_id);
    float col = float(wid & 1u);
    float row = float(wid >> 1u);
    pos = pos * 0.5;
    pos.x += col - 0.5;
    pos.y += row - 0.5;

    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = inst.color;
    fragWorldId = wid;
}
```

---

## Compile Shaders

```bash
glslangValidator -V shaders/triangle_ssbo.vert -o shaders/triangle_ssbo_vert.spv
glslangValidator -V shaders/triangle_ssbo.frag -o shaders/triangle_ssbo_frag.spv
```

---

## Instance Data Layout (std430)

```
struct InstanceData {  // 48 bytes total (std430 aligned)
    vec2 position;     // offset 0,  8 bytes
    vec2 scale;        // offset 8,  8 bytes
    vec4 color;        // offset 16, 16 bytes
    float world_id;    // offset 32, 4 bytes
    float _pad[3];     // offset 36, 12 bytes (align to 16)
};
```

---

## Double Buffering Pattern

```python
FRAMES_IN_FLIGHT = 2

frame_idx = current_frame % FRAMES_IN_FLIGHT
buffer = instance_buffers[frame_idx]
descriptor_set = descriptor_sets[frame_idx]
fence = in_flight_fences[frame_idx]

# Wait for this buffer to be free
vkWaitForFences(device, 1, [fence], VK_TRUE, UINT64_MAX)
```
