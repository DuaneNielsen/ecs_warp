# ECS Warp - Code Structure & Rendering

This document describes the modular code structure and key rendering patterns.

## Project Structure

```
ecs_warp/
├── main.py              # Entry point - game loop
├── config.py            # Constants (WIDTH, HEIGHT, MAX_INSTANCES)
├── timer.py             # Low-overhead profiling
├── components.py        # All ECS components
├── systems.py           # All ECS systems
├── ecs/                 # Core ECS package
│   ├── __init__.py      # Exports: Entity, World, System
│   ├── entity.py        # Entity class
│   ├── archetype.py     # Archetype storage (SoA)
│   ├── world.py         # World manager
│   └── system.py        # System base class
├── renderer/            # Vulkan rendering (ECS-agnostic)
│   ├── __init__.py      # Exports: VulkanRenderer
│   └── vulkan.py        # Vulkan implementation
└── shaders/             # GLSL shaders
    ├── triangle_ssbo.vert
    ├── triangle_ssbo.frag
    └── *.spv            # Compiled SPIR-V
```

## Components (components.py)

```python
@dataclass
class Position:
    x: float = 0.0
    y: float = 0.0

@dataclass
class Velocity:
    dx: float = 0.0
    dy: float = 0.0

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
class Renderable:
    visible: bool = True

@dataclass
class Health:
    current: float = 100.0
    maximum: float = 100.0

@dataclass
class Name:
    value: str = ""
```

## Systems (systems.py)

### MovementSystem

```python
class MovementSystem(System):
    def update(self, delta_time: float):
        for archetype, entities, (positions, velocities) in self.world.query_archetype(Position, Velocity):
            for i in range(len(entities)):
                positions[i].x += velocities[i].dx * delta_time
                positions[i].y += velocities[i].dy * delta_time
```

### RenderSystem

Bridges ECS world with the Vulkan renderer:

```python
class RenderSystem(System):
    def __init__(self, renderer):
        self.renderer = renderer

    def update(self, delta_time: float):
        instances = []

        for entity, position in self.world.query(Position):
            renderable = self.world.get_component(entity, Renderable)
            if renderable and not renderable.visible:
                continue

            color = self.world.get_component(entity, Color)
            scale = self.world.get_component(entity, Scale)

            # Convert pixel coords to NDC (-1 to 1)
            ndc_x = (position.x / WIDTH) * 2.0 - 1.0
            ndc_y = (position.y / HEIGHT) * 2.0 - 1.0

            instances.append((ndc_x, ndc_y, scale.x, scale.y, color.r, color.g, color.b, color.a))

        self.renderer.update_instance_data(instances)
        self.renderer.draw_frame()
```

## Renderer (renderer/vulkan.py)

The VulkanRenderer has **no knowledge of ECS**. It receives pre-packed instance data:

```python
class VulkanRenderer:
    def update_instance_data(self, instances: list):
        """Write instance data to GPU buffer.
        Each instance: (x, y, scale_x, scale_y, r, g, b, a)"""
        # Map GPU memory, pack floats, copy
        ...

    def draw_frame(self):
        """Submit frame for rendering."""
        # Wait for fence, acquire image, record commands, submit, present
        ...
```

## Storage Buffer Shader (shaders/triangle_ssbo.vert)

```glsl
#version 450

struct InstanceData {
    vec2 position;
    vec2 scale;
    vec4 color;
};

layout(std430, set = 0, binding = 0) readonly buffer InstanceBuffer {
    InstanceData instances[];
};

const vec2 vertices[3] = vec2[](
    vec2(0.0, -0.1),
    vec2(0.1, 0.1),
    vec2(-0.1, 0.1)
);

layout(location = 0) out vec4 fragColor;

void main() {
    InstanceData inst = instances[gl_InstanceIndex];
    vec2 pos = vertices[gl_VertexIndex] * inst.scale + inst.position;
    gl_Position = vec4(pos, 0.0, 1.0);
    fragColor = inst.color;
}
```

## Instance Data Layout (32 bytes, std430)

```
offset 0:  vec2 position  (8 bytes)
offset 8:  vec2 scale     (8 bytes)
offset 16: vec4 color     (16 bytes)
```

## Double Buffering

Two instance buffers and descriptor sets prevent CPU-GPU conflicts:

```python
FRAMES_IN_FLIGHT = 2

# Frame N: Write to buffer[N % 2], GPU renders from buffer[(N-1) % 2]
frame_idx = self.current_frame % FRAMES_IN_FLIGHT
memory = self.instance_memories[frame_idx]
```

## Creating Entities (main.py)

```python
entity = world.create_entity()
world.add_component(entity, Position(100, 100))
world.add_component(entity, Velocity(50, 25))
world.add_component(entity, Scale(0.5, 0.5))
world.add_component(entity, Color(1.0, 0.5, 0.2, 1.0))
world.add_component(entity, Renderable())
```

## Profiling (timer.py)

```python
from timer import timer

timer.start('ecs_iteration')
# ... do work ...
timer.stop('ecs_iteration')

# Print report every second
timer.report()
```

Output:
```
FPS: 25
  ecs_iteration: 33.2ms (25 samples)
  gpu_upload: 7.0ms (25 samples)
  gpu_draw: 0.4ms (25 samples)
```

## Coordinate System

- **Pixel coords:** (0, 0) top-left → (WIDTH, HEIGHT) bottom-right
- **NDC:** (-1, -1) → (1, 1)
- **Conversion:** `ndc = (pixel / dimension) * 2.0 - 1.0`
