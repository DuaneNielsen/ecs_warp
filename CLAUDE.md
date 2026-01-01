# Project Context

Stateless MDP architecture. These files are the reference implementation:

## Core
- `core/mdp_core.py` - MDP factory: create_mdp, create_mdp_from_module with obs/legal_actions overrides
- `core/jax_wrapper.py` - JAX/Gymnax wrappers: WarpEnvWrapper, LogWrapper
- `core/mdp_wrappers.py` - wrappers pattern and implementations of common use cases 

## Registry & Algorithms
- `registry.py` - MDP registry: make(), register(), list_mdps(), MDPSpec
- `algos/ppo.py` - PPO implementation for Warp MDPs

## Gridworld Environment
- `envs/gridworld.py` - Vectorized gridworld: Config, State, Obs, ImageObs, kernels, obs/image_obs functions
- `envs/gridworld_levels.py` - Level registry: LEVELS dict, apply_level(), register_level()
- `envs/gridworld_render.py` - ASCII rendering: render(), render_tiled(), print_grid()
- `envs/GRIDWORLD.md` - Gridworld documentation

## Third Party
- `third_party/purejaxrl/` - Reference JAX PPO implementation

## Docs

- `README.md` - Documentation for the project