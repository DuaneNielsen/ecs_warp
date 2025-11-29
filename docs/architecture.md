# ECS Architecture

GPU-accelerated Entity Component System using NVIDIA Warp.

## Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                         Simulation                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌─────────┐     ┌─────────────┐     ┌──────────────────────┐  │
│   │  World  │────▶│   Systems   │────▶│  transforms[]        │  │
│   └─────────┘     └─────────────┘     │  (shared GPU array)  │  │
│        │                              └──────────┬───────────┘  │
│        │                                         │              │
│        ▼                                         ▼              │
│   ┌─────────────┐                         ┌──────────────┐      │
│   │ Archetypes  │                         │   Renderer   │      │
│   │ - instance_id ─────────────────────────▶ draws at    │      │
│   │ - velocity   │                         │ transforms  │      │
│   │ - radius     │                         └──────────────┘      │
│   └─────────────┘                                               │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

## Core Concepts

### Transforms Array

The central data structure is a shared `wp.array(dtype=wp.transform)`:

- **Indexed by `instance_id`** - each entity has an instance_id component
- **Shared between physics and renderer** - no data copying
- **Contains position + rotation** - `wp.transform` = vec3 position + quaternion

```python
transforms[instance_id] = wp.transform(
    wp.vec3(x, y, z),      # position in render coordinates
    wp.quat(qx, qy, qz, qw) # rotation
)
```

### Entity = instance_id + auxiliary data

Entities don't store positions separately. Instead:

- `instance_id` indexes into the transforms array (defines position/rotation)
- Other components are simulation-specific (velocity, radius, etc.)

```python
BALL_ARCHETYPE = Archetype("ball", [
    INSTANCE_ID,      # → transforms[instance_id] holds position
    VELOCITY_X,       # Physics data
    VELOCITY_Y,
    RADIUS,           # Collision data
    WORLD_ID,
])
```

### Assets

Assets define **what** to draw (geometry). The `instance_id` implicitly links to an asset through the renderer:

```python
# Create asset
sphere_asset = assets.create_sphere("ball", radius=5.0)

# Create instance - renderer tracks which asset this instance uses
instance_id = renderer.create_instance(sphere_asset, tile_id=0)

# Entity stores instance_id - renderer knows it's a sphere
entity.instance_id = instance_id
```

Asset types:
- `SphereAsset` - radius
- `BoxAsset` - extents (half-widths)
- `PlaneAsset` - width, height
- `SpriteAsset` - texture (planned)
- `MeshAsset` - vertices, indices (planned)

## Data Flow

### Per Frame

```
1. Systems read/write transforms[]
   └─▶ PhysicsSystem: updates ball positions
   └─▶ RotationSystem: updates wall positions from local offsets + world rotation
   └─▶ CollisionSystem: reads positions for spatial hashing

2. Renderer draws at transforms[]
   └─▶ update_transforms(transforms)
   └─▶ render()
```

### Coordinate Systems

Physics and rendering use different scales:

- **Physics units**: large values (e.g., -100 to 100)
- **Render units**: small values (physics × scale, e.g., scale=0.01)

Kernels handle the conversion:

```python
# Reading from transform (render → physics)
pos = wp.transform_get_translation(transforms[iid])
px = pos[0] / scale
py = pos[2] / scale  # Z in 3D = Y in 2D

# Writing to transform (physics → render)
transforms[iid] = wp.transform(
    wp.vec3(px * scale, 0.0, py * scale),
    wp.quat(...)
)
```

## Directory Structure

```
├── core/                  # Generic ECS framework
│   ├── component.py       # ComponentType, ComponentStorage
│   ├── archetype.py       # Archetype, ArchetypeStorage
│   ├── system.py          # System base class
│   ├── world.py           # World (orchestrates everything)
│   └── asset.py           # Asset types and AssetLibrary
│
├── renderer/              # Generic renderer
│   └── opengl.py          # OpenGLRenderer, TileConfig
│
└── apps/                  # Applications
    └── bouncing_balls/
        ├── components.py  # App-specific components
        ├── archetypes.py  # Ball, Wall archetypes
        ├── kernels.py     # Warp GPU kernels
        ├── systems.py     # Physics, Collision, Rotation systems
        ├── assets.py      # Asset creation helpers
        └── simulation.py  # Main orchestration
```

## Framework vs Application

### Framework (core/, renderer/)

Generic, reusable code:

- `ComponentType` - defines a named, typed data field
- `Archetype` - defines an entity type (list of components)
- `System` - base class for update logic
- `World` - manages archetypes, systems, resources
- `AssetLibrary` - manages renderable primitives
- `OpenGLRenderer` - draws assets at transforms

### Application (apps/)

App-specific code:

- Which components exist (velocity, radius, etc.)
- Which archetypes exist (ball, wall)
- System implementations (physics kernels)
- Simulation orchestration

## Example: Adding a New Entity Type

1. **Define components** (if new data needed):
```python
# components.py
HEALTH = ComponentType("health", float, 100.0)
```

2. **Define archetype**:
```python
# archetypes.py
ENEMY_ARCHETYPE = Archetype("enemy", [
    INSTANCE_ID,
    VELOCITY_X, VELOCITY_Y,
    HEALTH,
])
```

3. **Create asset and instances**:
```python
enemy_asset = assets.create_sphere("enemy", radius=8.0)
instance_id = renderer.create_instance(enemy_asset, tile_id=0)
```

4. **Write system** (if new behavior needed):
```python
class EnemySystem(System):
    def __init__(self, transforms, scale):
        self.transforms = transforms
        self.scale = scale

    def run(self, world, dt):
        enemies = world.get_archetype("enemy")
        wp.launch(enemy_update_kernel, dim=enemies.count, ...)
```

## Performance Considerations

- **Structure of Arrays (SoA)**: Components stored as separate GPU arrays for coalesced memory access
- **Shared transforms**: No CPU↔GPU copies between physics and rendering
- **Spatial hashing**: `wp.HashGrid` for O(1) neighbor queries in collision detection
- **Tiled rendering**: Per-tile viewports for multi-world simulations
