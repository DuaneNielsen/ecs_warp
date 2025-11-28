# ECS Warp

Vulkan-based ECS renderer with multi-world support (16 worlds in 4x4 grid at 1920x1080).

## File Structure

### Core
- `main.py` - Application entry point, creates 10K entities across 16 worlds
- `config.py` - Global constants: window size, instance buffer config, NUM_WORLDS
- `components.py` - ECS component definitions: Position, Velocity, Color, Scale, WorldId, etc.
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
- `shaders/triangle_ssbo.vert` - Vertex shader: reads SSBO, maps world_id to 4x4 grid
- `shaders/triangle_ssbo.frag` - Fragment shader: clips fragments to viewport bounds

### Legacy/Reference
- `ecs.py` - Simple dict-based ECS (non-archetype reference)
- `archetype_ecs.py` - Standalone archetype ECS (duplicate)
- `shaders/triangle_push.*` - Push constant approach (slower)
- `shaders/triangle_instanced.*` - Vertex attribute instancing (unused)
