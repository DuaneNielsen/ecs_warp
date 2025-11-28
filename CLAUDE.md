# ECS Warp

GPU-accelerated ECS using NVIDIA Warp for physics and Vulkan for rendering.
Multi-world support (16 worlds in 4x4 grid at 1920x1080).

## File Structure

### Core
- `main.py` - Application entry point, creates 10K entities across 16 worlds
- `config.py` - Global constants: window size, instance buffer config, NUM_WORLDS
- `components.py` - Python ECS component definitions (legacy)
- `systems.py` - Python ECS systems (legacy)
- `timer.py` - Low-overhead profiling timer

### Demos
- `bouncing_ball_warp.py` - **GPU-accelerated** physics using Warp ECS (recommended)
- `bouncing_ball.py` - Python physics demo (legacy, for comparison)

### Warp ECS (`warp_ecs/`) - GPU-Accelerated
- `warp_ecs/components.py` - SoA component arrays (ball/wall data on GPU)
- `warp_ecs/world.py` - WarpWorld class + physics kernels (integrate, collide)

### Python ECS (`ecs/`) - Legacy
- `ecs/world.py` - World class with archetype-based entity management
- `ecs/archetype.py` - Archetype storage (Structure of Arrays pattern)
- `ecs/entity.py` - Entity class with unique IDs
- `ecs/system.py` - Base System class

### Renderer (`renderer/`)
- `renderer/vulkan.py` - VulkanRenderer: SSBO instancing, double-buffered, single draw call

### Shaders (`shaders/`)
- `shaders/triangle_ssbo.vert` - Unified vertex shader: supports triangle/quad/circle via ShapeType
- `shaders/triangle_ssbo.frag` - Fragment shader: viewport clipping, circle anti-aliasing

### Documentation (`docs/`)
- `docs/architecture.md` - System architecture and design decisions
- `docs/warp_codesnips.md` - NVIDIA Warp code reference
- `docs/render_architecture.md` - Vulkan renderer details

## Quick Start

```bash
# GPU-accelerated bouncing balls (Warp + Vulkan)
uv run python bouncing_ball_warp.py

# Legacy Python physics version
uv run python bouncing_ball.py
```
