# Benchmarks

Standard benchmark commands for training and evaluation.

## T-Maze Lava

Challenging navigation task with lava obstacles. Agent must navigate to goal while avoiding lava.

### MCTS (AlphaZero-style)

```bash
uv run python algos/mcts_train.py --env gridworld-tmaze-lava-v0 --num-envs 64 --num-simulations 32 --max-iters 60 --eval-interval 20 --gamma 0.9
```

```
Iter    0 | loss: p=1.386 v=0.012 ent=1.39 | eval: r=-0.72 len=44.0 n=677 | sp: r=0.19 len=383.6 n=69 | 37.3s/iter
Iter   20 | loss: p=1.339 v=0.012 ent=1.38 | eval: r=-0.45 len=33.3 n=893 | sp: r=0.96 len=44.8 n=674 | 36.5s/iter
Iter   40 | loss: p=1.284 v=0.006 ent=1.36 | eval: r=-0.22 len=41.7 n=718 | sp: r=0.94 len=54.4 n=530 | 32.4s/iter

Evaluation: return=0.021 len=51.4 episodes=570
```

### PPO

```bash
uv run python algos/ppo.py
```

Uses `gridworld-tmaze-lava-goalonly-v0` by default (no lava penalty, only goal reward).

```
[11s] Steps 81,920 | r=0.00 ent=1.384 vl=0.000 pl=-0.000 (7584 sps)
  Eval: greedy=0 eps, r=0.00, len=0.0 | sample=76 eps, r=0.00, len=9.5
[38s] Steps 163,840 | r=0.00 ent=1.374 vl=0.000 pl=-0.000 (13949 sps)
  Eval: greedy=0 eps, r=0.00, len=0.0 | sample=85 eps, r=0.00, len=9.3
[66s] Steps 245,760 | r=0.02 ent=1.300 vl=0.002 pl=-0.002 (12350 sps)
  Eval: greedy=0 eps, r=0.00, len=0.0 | sample=85 eps, r=0.00, len=9.2
[108s] Steps 327,680 | r=0.28 ent=0.887 vl=0.007 pl=-0.007 (5414 sps)
  Eval: greedy=264 eps, r=0.00, len=3.0 | sample=77 eps, r=0.39, len=10.3
[153s] Steps 409,600 | r=0.55 ent=0.773 vl=0.007 pl=-0.001 (5349 sps)
  Eval: greedy=60 eps, r=1.00, len=13.0 | sample=69 eps, r=0.48, len=11.2

Done: 409,600 steps, 50 updates in 191.2s
```
