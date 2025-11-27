# ECS Vulkan Renderer - Key Code Snippets

This document contains the essential code for entity-driven rendering. Boilerplate Vulkan setup is omitted.

## Rendering Components

```python
@dataclass
class Color:
    """RGBA color component."""
    r: float = 1.0
    g: float = 1.0
    b: float = 1.0
    a: float = 1.0

@dataclass
class Renderable:
    """Marks entity as renderable."""
    visible: bool = True
```

## Shader Push Constants

The vertex shader uses 6 scalar floats (24 bytes) to avoid alignment issues:

```glsl
// shaders/triangle_push.vert
layout(push_constant) uniform PushConstants {
    float offsetX;
    float offsetY;
    float r;
    float g;
    float b;
    float a;
} push;
```

**Important:** Using `vec2` + `vec4` causes alignment padding issues. Scalar floats work correctly.

## Queueing Triangles for Rendering

```python
def queue_triangle(self, x: float, y: float, r: float, g: float, b: float, a: float = 1.0):
    """Queue a triangle at position (x, y) with color (r, g, b, a).
    Position is in NDC: -1 to 1 range."""
    self.draw_list.append((x, y, r, g, b, a))
```

## Push Constants in Command Buffer

```python
for (x, y, r, g, b, a) in self.draw_list:
    push_data = ffi.new('float[6]', [x, y, r, g, b, a])
    vkCmdPushConstants(cmd, self.pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, 24, push_data)
    vkCmdDraw(cmd, 3, 1, 0, 0)
```

## RenderSystem

Queries entities with `Position` and renders them as triangles:

```python
class RenderSystem(System):
    DEFAULT_COLORS = {
        'Player': (0.2, 0.6, 1.0, 1.0),   # Blue
        'Enemy': (1.0, 0.3, 0.3, 1.0),    # Red
        'Rock': (0.5, 0.5, 0.5, 1.0),     # Gray
        'Powerup': (1.0, 0.9, 0.2, 1.0),  # Gold
    }

    def __init__(self, renderer: VulkanRenderer):
        super().__init__()
        self.renderer = renderer

    def update(self, delta_time: float):
        for entity, position in self.world.query(Position):
            # Skip invisible entities
            renderable = self.world.get_component(entity, Renderable)
            if renderable and not renderable.visible:
                continue

            # Get color from component or default by name
            color = self.world.get_component(entity, Color)
            if color:
                r, g, b, a = color.r, color.g, color.b, color.a
            else:
                name = self.world.get_component(entity, Name)
                name_str = name.value if name else 'default'
                r, g, b, a = self.DEFAULT_COLORS.get(name_str, (1.0, 1.0, 1.0, 1.0))

            # Convert pixel coords to NDC (-1 to 1)
            ndc_x = (position.x / WIDTH) * 2.0 - 1.0
            ndc_y = (position.y / HEIGHT) * 2.0 - 1.0

            self.renderer.queue_triangle(ndc_x, ndc_y, r, g, b, a)

        self.renderer.draw_frame()
```

## Creating Entities

```python
# Player with explicit color
player = world.create_entity()
world.add_component(player, Name("Player"))
world.add_component(player, Position(100, 100))
world.add_component(player, Velocity(100, 50))
world.add_component(player, Health(100, 100))
world.add_component(player, Renderable())

# Enemy using default color from name
enemy = world.create_entity()
world.add_component(enemy, Name("Enemy"))
world.add_component(enemy, Position(600, 300))
world.add_component(enemy, Velocity(-80, 30))
world.add_component(enemy, Health(50, 50))
world.add_component(enemy, Renderable())

# Entity with custom color
powerup = world.create_entity()
world.add_component(powerup, Name("Powerup"))
world.add_component(powerup, Position(400, 200))
world.add_component(powerup, Color(1.0, 0.9, 0.2, 1.0))  # Gold
world.add_component(powerup, Renderable())
```

## Registering Systems

```python
world.add_system(MovementSystem())
world.add_system(HealthDecaySystem(decay_rate=5.0))
world.add_system(RenderSystem(renderer))
```

## Coordinate System

- **Pixel coordinates:** (0, 0) top-left, (WIDTH, HEIGHT) bottom-right
- **NDC (Normalized Device Coordinates):** (-1, -1) to (1, 1)
- **Conversion:** `ndc = (pixel / dimension) * 2.0 - 1.0`
