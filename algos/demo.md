# Demo Commands

Visualize trained agents with GPU rendering.

## PPO - T-Maze

```bash
uv run python algos/ppo.py --load checkpoints/ppo_tmaze.pt --eval-only --render gpu
```

## MCTS - T-Maze (no lava)

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-v0 --load checkpoints/tmaze_trained.pkl --eval-only --visualize gpu --eval-envs 4
```

## T-Maze with Lava

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-lava-v0 --load checkpoints/tmaze_lava_trained.pkl --eval-only --visualize gpu --eval-envs 4
```

## Checkpoints

| File | Algorithm | Environment | Return |
|------|-----------|-------------|--------|
| `ppo_tmaze.pt` | PPO | gridworld-tmaze-lava-goalonly-v0 | 1.00 |
| `tmaze_trained.pkl` | MCTS | gridworld-tmaze-v0 | 1.00 |
| `tmaze_lava_trained.pkl` | MCTS | gridworld-tmaze-lava-v0 | 0.93 |
| `tmaze_lava_60iters.pkl` | MCTS | gridworld-tmaze-lava-v0 | 0.22 |
