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

```
[12s] Steps 81,920 | r=0.00 ent=1.384 vl=0.000 pl=-0.000 (7051 sps)
  Eval: greedy=0 eps, r=0.00, len=0.0 | sample=76 eps, r=0.00, len=9.5
[38s] Steps 163,840 | r=0.00 ent=1.374 vl=0.000 pl=-0.000 (13236 sps)
  Eval: greedy=0 eps, r=0.00, len=0.0 | sample=85 eps, r=0.00, len=9.3
[65s] Steps 245,760 | r=0.02 ent=1.300 vl=0.002 pl=-0.002 (11687 sps)
  Eval: greedy=0 eps, r=0.00, len=0.0 | sample=83 eps, r=0.01, len=9.4
[95s] Steps 327,680 | r=0.27 ent=0.890 vl=0.007 pl=-0.007 (12960 sps)
  Eval: greedy=264 eps, r=0.00, len=3.0 | sample=72 eps, r=0.40, len=10.8
[129s] Steps 409,600 | r=0.56 ent=0.775 vl=0.007 pl=-0.000 (12433 sps)
  Eval: greedy=60 eps, r=1.00, len=13.0 | sample=68 eps, r=0.49, len=11.3

Done: 409,600 steps, 50 updates in 164.2s
```
