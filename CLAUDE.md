# ECS Warp

Vulkan-based ECS renderer with multi-world support (16 worlds in 4x4 grid at 1920x1080).

## File Structure

### Core
- `main.py` - Application entry point, creates 10K entities across 16 worlds
- `config.py` - Global constants: window size, instance buffer config, NUM_WORLDS
- `components.py` - ECS component definitions: Position, Velocity, Color, Scale, WorldId, Shape, Ball, Wall
- `bouncing_ball.py` - Physics demo: balls bouncing off wall entities with collision detection
- `systems.py` - ECS systems: MovementSystem, RenderSystem (packs instance data)
- `timer.py` - Low-overhead profiling timer

### ECS Package (`ecs/`)
- `ecs/world.py` - World class with archetype-based entity management
- `ecs/archetype.py` - Archetype storage (Structure of Arrays pattern)
- `ecs/entity.py` - Entity class with unique IDs
- `ecs/system.py` - Base System class

### Renderer (`renderer/`)
- `renderer/vulkan.py` - VulkanRenderer: SSBO instancing, double-buffered, single draw call

### Shaders (`shaders/`)
- `shaders/triangle_ssbo.vert` - Unified vertex shader: supports triangle/quad/circle via ShapeType
- `shaders/triangle_ssbo.frag` - Fragment shader: viewport clipping, circle anti-aliasing
