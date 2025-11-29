# Bouncing Balls

Physics simulation with balls bouncing inside rotating boxes.

## Run

```bash
python -m ecs.apps.bouncing_balls
```

## Features

- 64 worlds in an 8x8 tiled grid
- 2048 balls with GPU-accelerated physics
- Ball-ball collision via spatial hashing (HashGrid)
- Rotating boxes with local coordinate physics
- Asset-based rendering with instanced draw calls
