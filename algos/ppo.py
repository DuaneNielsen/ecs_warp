"""PPO with native Warp interface.

Uses jax_callable for GPU-only integration (no CPU round-trips).
Uses native log_episodes wrapper for episode tracking.

Key patterns:
- create_jax_step wraps Warp step function as JAX primitive (data stays on GPU)
- State flows as pytree through jax.lax.scan (truly stateless)
- log_episodes wrapper tracks episode returns/lengths natively in Warp
"""
import sys
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Disable CUDA graphs before importing JAX (don't work with Warp FFI)
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer="

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
import warp as wp
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import distrax

from registry import make
from core.jax_wrapper import create_jax_step


class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        actor_mean = nn.Dense(
            64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(actor_mean)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        critic = activation(critic)
        critic = nn.Dense(
            64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(critic)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)


def make_train(config):
    num_updates = int(
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )

    # ==========================================================================
    # Native Warp MDP setup via create_jax_step
    # ==========================================================================
    mdp = make(config["ENV_NAME"], num_envs=config["NUM_ENVS"])
    num_envs = mdp.num_envs
    obs_dim = mdp.obs_type.spec.size
    num_actions = mdp.action_spec.n

    # Create JAX-callable step function (GPU-only, no CPU round-trip)
    # Stateless: state pytree flows in/out
    initial_state, initial_obs, env_step = create_jax_step(mdp)

    # ==========================================================================
    # Network and optimizer
    # ==========================================================================
    network = ActorCritic(num_actions, activation=config["ACTIVATION"])

    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / num_updates
        return config["LR"] * frac

    # ==========================================================================
    # Jitted functions
    # ==========================================================================

    @jax.jit
    def get_action_and_value(params, obs, rng):
        pi, value = network.apply(params, obs)
        action = pi.sample(seed=rng)
        log_prob = pi.log_prob(action)
        return action, value, log_prob

    @jax.jit
    def get_value(params, obs):
        _, value = network.apply(params, obs)
        return value

    @jax.jit
    def compute_gae(rewards, values, dones, last_val):
        num_steps = rewards.shape[0]

        def _gae_step(gae, t):
            done = dones[t]
            value = values[t]
            next_value = jnp.where(t == num_steps - 1, last_val, values[t + 1])
            next_done = jnp.where(t == num_steps - 1, jnp.zeros_like(done), dones[t + 1])
            delta = rewards[t] + config["GAMMA"] * next_value * (1 - next_done) - value
            gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
            return gae, gae

        _, advantages = jax.lax.scan(_gae_step, jnp.zeros(num_envs), jnp.arange(num_steps - 1, -1, -1))
        advantages = advantages[::-1]
        returns = advantages + values
        return advantages, returns

    @jax.jit
    def update_step(train_state, batch, rng):
        obs, actions, log_probs, values, advantages, returns = batch
        batch_size = obs.shape[0]

        def _loss_fn(params, mb_obs, mb_actions, mb_log_probs, mb_values, mb_advantages, mb_returns):
            pi, value = network.apply(params, mb_obs)
            log_prob = pi.log_prob(mb_actions)

            value_pred_clipped = mb_values + (value - mb_values).clip(-config["CLIP_EPS"], config["CLIP_EPS"])
            value_losses = jnp.square(value - mb_returns)
            value_losses_clipped = jnp.square(value_pred_clipped - mb_returns)
            value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

            ratio = jnp.exp(log_prob - mb_log_probs)
            adv_normalized = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
            loss_actor1 = ratio * adv_normalized
            loss_actor2 = jnp.clip(ratio, 1.0 - config["CLIP_EPS"], 1.0 + config["CLIP_EPS"]) * adv_normalized
            policy_loss = -jnp.minimum(loss_actor1, loss_actor2).mean()

            entropy = pi.entropy().mean()
            total_loss = policy_loss + config["VF_COEF"] * value_loss - config["ENT_COEF"] * entropy
            return total_loss, (value_loss, policy_loss, entropy)

        def _update_epoch(carry, _):
            train_state, rng = carry
            rng, perm_rng = jax.random.split(rng)

            perm = jax.random.permutation(perm_rng, batch_size)
            mb_obs = jnp.take(obs, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1, obs_dim)
            mb_actions = jnp.take(actions, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_log_probs = jnp.take(log_probs, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_values = jnp.take(values, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_advantages = jnp.take(advantages, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_returns = jnp.take(returns, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)

            def _update_minibatch(train_state, minibatch):
                grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                (loss, aux), grads = grad_fn(train_state.params, *minibatch)
                train_state = train_state.apply_gradients(grads=grads)
                return train_state, (loss, aux)

            train_state, losses = jax.lax.scan(
                _update_minibatch, train_state,
                (mb_obs, mb_actions, mb_log_probs, mb_values, mb_advantages, mb_returns),
            )
            return (train_state, rng), losses

        (train_state, _), losses = jax.lax.scan(
            _update_epoch, (train_state, rng), None, length=config["UPDATE_EPOCHS"]
        )
        return train_state, losses

    # ==========================================================================
    # Trajectory collection with scan (truly stateless - state flows through)
    # ==========================================================================

    def collect_trajectory(params, state, obs, rng):
        """Collect trajectory using JAX scan with full state recording."""
        def _step(carry, _):
            state, obs, rng = carry
            rng, action_rng = jax.random.split(rng)

            # Get action from policy
            action, value, log_prob = get_action_and_value(params, obs, action_rng)

            # Step environment - state flows through (scannable!)
            new_state, next_obs, reward, done, returned_returns = env_step(state, action)

            transition = {
                "obs": obs,
                "action": action,
                "value": value,
                "log_prob": log_prob,
                "reward": reward,
                "done": done,
                "returned_returns": returned_returns,
                "state": state,  # Record full state pytree
            }

            return (new_state, next_obs, rng), transition

        (final_state, final_obs, _), trajectory = jax.lax.scan(
            _step, (state, obs, rng), None, length=config["NUM_STEPS"]
        )

        return final_state, final_obs, trajectory

    # ==========================================================================
    # Single training step
    # ==========================================================================

    def train_step(train_state, state, obs, rng):
        """One training iteration: collect rollout + PPO update.

        Returns trajectory with full state pytrees for replay.
        """
        rng, rollout_rng = jax.random.split(rng)
        final_state, final_obs, trajectory = collect_trajectory(
            train_state.params, state, obs, rollout_rng
        )

        # Compute GAE
        last_val = get_value(train_state.params, final_obs)
        advantages, returns = compute_gae(
            trajectory["reward"], trajectory["value"], trajectory["done"], last_val
        )

        # Flatten batch
        batch = (
            trajectory["obs"].reshape(-1, obs_dim),
            trajectory["action"].reshape(-1),
            trajectory["log_prob"].reshape(-1),
            trajectory["value"].reshape(-1),
            advantages.reshape(-1),
            returns.reshape(-1),
        )

        # PPO update
        rng, update_rng = jax.random.split(rng)
        train_state, losses = update_step(train_state, batch, update_rng)

        # Metric for logging
        mean_return = trajectory["returned_returns"][-1].mean()

        return train_state, final_state, final_obs, rng, mean_return, trajectory

    # ==========================================================================
    # Main training
    # ==========================================================================

    def train(rng):
        import time as t
        t0 = t.time()
        print(f"    [train +{t.time()-t0:.2f}s] Initializing network...")

        rng, init_rng = jax.random.split(rng)
        init_x = jnp.zeros((obs_dim,))
        network_params = network.init(init_rng, init_x)
        print(f"    [train +{t.time()-t0:.2f}s] Network initialized")

        if config["ANNEAL_LR"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["MAX_GRAD_NORM"]),
                optax.adam(config["LR"], eps=1e-5),
            )

        train_state = TrainState.create(
            apply_fn=network.apply,
            params=network_params,
            tx=tx,
        )
        print(f"    [train +{t.time()-t0:.2f}s] TrainState created")

        # Training loop - Python loop, state flows as pytree
        state = initial_state
        obs = initial_obs

        all_returns = []
        all_trajectories = []  # Full trajectory recording (pytrees from scan)

        print(f"    [train +{t.time()-t0:.2f}s] Starting updates...")
        for update in range(num_updates):
            if update == 0:
                print(f"    [train +{t.time()-t0:.2f}s] First update...")

            train_state, state, obs, rng, mean_return, trajectory = train_step(
                train_state, state, obs, rng
            )

            if update == 0:
                print(f"    [train +{t.time()-t0:.2f}s] First update done")

            all_returns.append(float(mean_return))
            # Store trajectory state pytrees (shape: [num_steps, num_envs, ...])
            all_trajectories.append(trajectory["state"])

        metrics = {"mean_return": jnp.array(all_returns)}

        return {"train_state": train_state, "metrics": metrics, "trajectories": all_trajectories}

    return train


if __name__ == "__main__":
    import time as time_module

    t_start = time_module.time()
    print(f"[{time_module.time()-t_start:.2f}s] Starting...")

    # Enable JAX persistent compilation cache
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
    jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
    print(f"[{time_module.time()-t_start:.2f}s] JAX cache configured")

    wp.init()
    print(f"[{time_module.time()-t_start:.2f}s] Warp initialized")

    config = {
        "LR": 2.5e-4,
        "NUM_ENVS": 64,
        "NUM_STEPS": 128,
        "TOTAL_TIMESTEPS": 1e5,  # 100k for testing
        "UPDATE_EPOCHS": 4,
        "NUM_MINIBATCHES": 4,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "CLIP_EPS": 0.2,
        "ENT_COEF": 0.01,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": "tanh",
        "ENV_NAME": "gridworld-tmaze-v0",
        "ANNEAL_LR": True,
        "DEBUG": True,
    }

    print(f"[{time_module.time()-t_start:.2f}s] Creating RNG...")
    rng = jax.random.PRNGKey(42)
    print(f"[{time_module.time()-t_start:.2f}s] Calling make_train...")
    train_fn = make_train(config)
    print(f"[{time_module.time()-t_start:.2f}s] make_train done")

    num_updates = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
    print("PPO Native - Fast JAX scan training")
    print(f"  {config['NUM_ENVS']} envs, {config['NUM_STEPS']} steps/rollout, {num_updates} updates")

    print(f"[{time_module.time()-t_start:.2f}s] Starting training (JIT compile on first update)...")
    t0 = time_module.time()
    out = train_fn(rng)
    elapsed = time_module.time() - t0
    print(f"[{time_module.time()-t_start:.2f}s] Training complete")

    # Print metrics
    mean_returns = out["metrics"]["mean_return"]
    print(f"\nDone in {elapsed:.1f}s ({config['TOTAL_TIMESTEPS']/elapsed:.0f} steps/sec)")
    print(f"Final mean return: {mean_returns[-1]:.2f}")
    print(f"Max mean return: {mean_returns.max():.2f}")

    # Learning curve
    print("\nLearning curve:")
    for i in range(0, len(mean_returns), max(1, len(mean_returns) // 6)):
        print(f"  update {i:3d}: {mean_returns[i]:.2f}")

    # ==========================================================================
    # Replay recorded trajectories
    # ==========================================================================
    from core.jax_wrapper import pytree_to_warp_struct, pytree_to_numpy

    trajectories = out["trajectories"]
    num_updates = len(trajectories)
    num_steps = config["NUM_STEPS"]
    total_steps = num_updates * num_steps
    print(f"\nRecorded {num_updates} updates × {num_steps} steps = {total_steps} total steps")

    # Convert to numpy for easier slicing (moves off GPU)
    print("Converting trajectories to numpy...")
    traj_numpy = [pytree_to_numpy(t) for t in trajectories]

    # Create viz env for replay (show first 4 of 64 training envs)
    viz_mdp = make(config["ENV_NAME"], num_envs=4)
    viz_result = viz_mdp.init(viz_mdp.config)
    viz_state = viz_result[0]

    renderer = viz_mdp.create_renderer("gpu", tile_size=32, grid_cols=2)
    print(f"Replaying training trajectory...")

    # Replay every Nth frame to keep it reasonable
    total_frames = sum(t["pos"]["x"].shape[0] for t in traj_numpy)
    target_frames = 500
    step_size = max(1, total_frames // target_frames)

    frame_count = 0
    for update_idx, traj in enumerate(traj_numpy):
        # traj["pos"]["x"] has shape [num_steps, num_envs]
        for step_idx in range(traj["pos"]["x"].shape[0]):
            frame_count += 1
            if frame_count % step_size != 0:
                continue

            if not renderer.is_running():
                break

            # Extract positions for first 4 envs
            pos_x = traj["pos"]["x"][step_idx, :4].astype(np.int32)
            pos_y = traj["pos"]["y"][step_idx, :4].astype(np.int32)

            wp.copy(viz_state.pos.x, wp.array(pos_x, dtype=wp.int32))
            wp.copy(viz_state.pos.y, wp.array(pos_y, dtype=wp.int32))
            wp.synchronize()

            renderer.render(viz_state)
            time_module.sleep(0.02)  # ~50 fps

        if not renderer.is_running():
            break

        if update_idx % 2 == 0:
            print(f"  Update {update_idx}/{num_updates}")

    # Keep window open for a bit
    print("  Done! Holding final state...")
    for _ in range(30):
        if not renderer.is_running():
            break
        renderer.render(viz_state)
        time_module.sleep(0.1)

    renderer.close()
    print("Done!")

    # Force clean exit to avoid JAX/Warp DLPack cleanup race condition
    wp.synchronize()
    jax.clear_caches()
    import os
    os._exit(0)
