# Benchmarks

Standard benchmark commands for training and evaluation.

## T-Maze Lava

Challenging navigation task with lava obstacles. Agent must navigate to goal while avoiding lava.

### MCTS (AlphaZero-style)

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-lava-v0 --num-envs 64 --num-simulations 32 --max-iters 200 --eval-interval 20 --save tmaze_lava_trained.pkl --gamma 0.9
```

### PPO

```bash
uv run python algos/ppo.py
```

Uses `gridworld-tmaze-lava-goalonly-v0` by default (no lava penalty, only goal reward).
