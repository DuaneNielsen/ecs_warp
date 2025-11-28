# ECS Warp

GPU-accelerated ECS using NVIDIA Warp for physics and Vulkan for rendering.
Multi-world support (16 worlds in 4x4 grid at 1920x1080).

## Dependency Management

This project uses **uv** for dependency management. All commands should be run via `uv run`.

```bash
# Install dependencies
uv sync

# Run a script
uv run python script.py

# Add a new dependency
uv add package_name
```

## Warp OpenGLRenderer Coordinate System

When using `warp.render.OpenGLRenderer` for 3D/2D rendering:

```
Default camera position: (0, 2, 10)
Default camera direction: (0, 0, -1) looking toward -Z
Default camera up: (0, 1, 0)

Coordinate axes:
  +X = screen right (red)
  +Y = screen up (green)
  +Z = toward viewer (blue)

Standard OpenGL right-handed coordinate system.
```

For **top-down 2D view** (looking down at XZ plane):
```python
renderer.camera_pos = (center_x, height, center_z)
renderer.camera_front = (0.0, -1.0, 0.0)  # Looking down (-Y)
renderer.camera_up = (0.0, 0.0, -1.0)     # Screen-up is -Z

# Mapping 2D to 3D:
#   2D X -> 3D X (screen horizontal)
#   2D Y -> 3D -Z (screen vertical, +Y maps to screen-up)
#   3D Y = 0 (flat on XZ plane)
```

## File Structure

### Core
- `main.py` - Application entry point, creates 10K entities across 16 worlds
- `config.py` - Global constants: window size, instance buffer config, NUM_WORLDS
- `components.py` - Python ECS component definitions (legacy)
- `systems.py` - Python ECS systems (legacy)
- `timer.py` - Low-overhead profiling timer

### Demos
- `bouncing_ball_warp.py` - **GPU-accelerated** physics using Warp ECS + Vulkan renderer
- `bouncing_ball_opengl.py` - Warp ECS + OpenGL renderer (WIP - zero-copy goal)
- `bouncing_ball.py` - Python physics demo (legacy, for comparison)
- `test_opengl_coords.py` - Test script for OpenGLRenderer coordinate system

### Warp ECS (`warp_ecs/`) - GPU-Accelerated
- `warp_ecs/components.py` - SoA component arrays (ball/wall data on GPU)
- `warp_ecs/world.py` - WarpWorld class + physics kernels (integrate, collide)
- `warp_ecs/renderer.py` - WarpRenderer using OpenGLRenderer (WIP)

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
