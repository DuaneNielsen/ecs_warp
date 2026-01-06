# Benchmarks

Standard benchmark commands for training and evaluation.

## T-Maze Lava

Challenging navigation task with lava obstacles. Agent must navigate to goal while avoiding lava.

### MCTS (AlphaZero-style)

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-lava-v0 --num-envs 64 --num-simulations 32 --max-iters 60 --eval-interval 20 --save tmaze_lava_trained.pkl --gamma 0.9
```

```
Iter    0 | loss: p=1.386 v=0.012 ent=1.39 | eval: r=-0.72 len=44.0 n=677 | sp: r=0.19 len=383.6 n=69 | 38.3s/iter
Iter   20 | loss: p=1.339 v=0.012 ent=1.38 | eval: r=-0.45 len=33.3 n=893 | sp: r=0.96 len=44.8 n=674 | 35.6s/iter
Iter   40 | loss: p=1.284 v=0.006 ent=1.36 | eval: r=-0.22 len=41.7 n=718 | sp: r=0.94 len=54.4 n=530 | 30.3s/iter

Evaluation: return=0.022 len=52.5 episodes=558
```

### PPO

```bash
uv run python algos/ppo.py
```

Uses `gridworld-tmaze-lava-goalonly-v0` by default (no lava penalty, only goal reward).
