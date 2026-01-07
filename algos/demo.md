# Demo Commands

Visualize trained MCTS agents with GPU rendering.

## T-Maze (no lava)

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-v0 --load checkpoints/tmaze_trained.pkl --eval-only --visualize gpu --eval-envs 4
```

## T-Maze with Lava

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-lava-v0 --load checkpoints/tmaze_lava_trained.pkl --eval-only --visualize gpu --eval-envs 4
```

## Checkpoints

| File | Environment | Return | Training |
|------|-------------|--------|----------|
| `tmaze_trained.pkl` | gridworld-tmaze-v0 | 1.00 | 60 iters |
| `tmaze_lava_trained.pkl` | gridworld-tmaze-lava-v0 | 0.93 | 120 iters |
| `tmaze_lava_60iters.pkl` | gridworld-tmaze-lava-v0 | 0.22 | 60 iters |
