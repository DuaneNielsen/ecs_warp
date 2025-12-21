"""PPO with native Warp interface.

Uses io_callback + jax.lax.scan for both trajectory collection and training loop.
No dependency on WarpEnvWrapper or LogWrapper.

Key patterns:
- Warp state held in closure (not passed through JAX)
- io_callback wraps Warp step to prevent JAX tracing
- Episode tracking mimics LogWrapper (persists last completed return per-env)
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
import warp as wp
from jax.experimental import io_callback
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import distrax

from registry import make, MDPSpec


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
    # Native Warp MDP setup (no wrapper)
    # ==========================================================================
    mdp = make(config["ENV_NAME"], num_envs=config["NUM_ENVS"])
    num_envs = mdp.num_envs
    obs_dim = mdp.obs_dim
    num_actions = mdp.num_actions

    # Allocate persistent Warp buffers
    obs_buf = mdp.module.Obs.allocate(mdp.config)
    action_mask_buf = mdp.module.ActionMask.allocate(mdp.config)
    reward_buf = wp.zeros(num_envs, dtype=wp.float32)
    done_buf = wp.zeros(num_envs, dtype=wp.int32)
    info_buf = mdp.module.Info.allocate(mdp.config)
    action_buf = wp.zeros(num_envs, dtype=wp.int32)

    # Mutable state in closure
    warp_state = [None]

    # Episode tracking (like LogWrapper)
    episode_returns = np.zeros(num_envs, dtype=np.float32)
    episode_lengths = np.zeros(num_envs, dtype=np.int32)
    # Persists last completed return per-env (like LogWrapper)
    returned_episode_returns = np.zeros(num_envs, dtype=np.float32)

    # ==========================================================================
    # Native Warp step via io_callback
    # ==========================================================================

    def warp_reset_impl():
        """Reset and return initial obs."""
        nonlocal episode_returns, episode_lengths, returned_episode_returns
        warp_state[0] = mdp.init(mdp.config)
        mdp.module.obs(warp_state[0], obs_buf, mdp.config)
        wp.synchronize()

        obs_x = np.array(obs_buf.x.numpy(), dtype=np.float32)
        obs_y = np.array(obs_buf.y.numpy(), dtype=np.float32)
        obs = np.stack([obs_x, obs_y], axis=-1)

        episode_returns = np.zeros(num_envs, dtype=np.float32)
        episode_lengths = np.zeros(num_envs, dtype=np.int32)
        returned_episode_returns = np.zeros(num_envs, dtype=np.float32)

        return obs

    def warp_step_impl(action):
        """Step and return (obs, reward, done, info)."""
        nonlocal episode_returns, episode_lengths, returned_episode_returns

        # Copy action to GPU
        action_np = np.asarray(action, dtype=np.int32)
        wp.copy(action_buf, wp.array(action_np, dtype=wp.int32))

        # Step MDP
        warp_state[0] = mdp.step(
            warp_state[0], action_buf, mdp.config,
            obs_buf, action_mask_buf, reward_buf, done_buf, info_buf
        )
        wp.synchronize()

        # Get outputs as numpy (will be converted to JAX by io_callback)
        obs_x = np.array(obs_buf.x.numpy(), dtype=np.float32)
        obs_y = np.array(obs_buf.y.numpy(), dtype=np.float32)
        obs = np.stack([obs_x, obs_y], axis=-1)
        reward = np.array(reward_buf.numpy(), dtype=np.float32)
        done = np.array(done_buf.numpy(), dtype=np.float32)

        # Update episode tracking
        episode_returns += reward
        episode_lengths += 1

        # Update returned_episode_returns (like LogWrapper):
        # - Keep previous value if not done
        # - Update to new_episode_return if done
        done_mask = done > 0
        returned_episode_returns = np.where(
            done_mask, episode_returns, returned_episode_returns
        ).astype(np.float32)

        # Reset tracking for done episodes
        episode_returns = np.where(done_mask, 0.0, episode_returns).astype(np.float32)
        episode_lengths = np.where(done_mask, 0, episode_lengths).astype(np.int32)

        # Return the persistent returned_episode_returns (for logging)
        return obs, reward, done, returned_episode_returns.copy()

    def env_reset():
        return io_callback(
            warp_reset_impl,
            jax.ShapeDtypeStruct((num_envs, obs_dim), jnp.float32),
            ordered=True,
        )

    def env_step(action):
        result_shape = (
            jax.ShapeDtypeStruct((num_envs, obs_dim), jnp.float32),
            jax.ShapeDtypeStruct((num_envs,), jnp.float32),
            jax.ShapeDtypeStruct((num_envs,), jnp.float32),
            jax.ShapeDtypeStruct((num_envs,), jnp.float32),  # returned_returns
        )
        return io_callback(warp_step_impl, result_shape, action, ordered=True)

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
    # Trajectory collection with scan
    # ==========================================================================

    def collect_trajectory(params, obs, rng):
        """Collect trajectory using scan + io_callback."""

        def _step(carry, _):
            obs, rng = carry
            rng, action_rng = jax.random.split(rng)

            # Get action from policy
            action, value, log_prob = get_action_and_value(params, obs, action_rng)

            # Step environment
            next_obs, reward, done, returned_returns = env_step(action)

            transition = {
                "obs": obs,
                "action": action,
                "value": value,
                "log_prob": log_prob,
                "reward": reward,
                "done": done,
                "returned_returns": returned_returns,
            }

            return (next_obs, rng), transition

        (final_obs, _), trajectory = jax.lax.scan(
            _step, (obs, rng), None, length=config["NUM_STEPS"]
        )

        return final_obs, trajectory

    # ==========================================================================
    # Single training step (for outer scan)
    # ==========================================================================

    def train_step(runner_state, _):
        """One training iteration: collect rollout + PPO update."""
        train_state, obs, rng = runner_state

        rng, rollout_rng = jax.random.split(rng)
        final_obs, trajectory = collect_trajectory(train_state.params, obs, rollout_rng)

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

        return (train_state, final_obs, rng), {"mean_return": mean_return}

    # ==========================================================================
    # Main training
    # ==========================================================================

    def train(rng):
        rng, init_rng = jax.random.split(rng)
        init_x = jnp.zeros((obs_dim,))
        network_params = network.init(init_rng, init_x)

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

        # Reset environment
        obs = env_reset()

        # Training loop with outer scan
        runner_state = (train_state, obs, rng)
        runner_state, metrics = jax.lax.scan(
            train_step, runner_state, None, length=num_updates
        )

        train_state, final_obs, _ = runner_state
        return {"train_state": train_state, "metrics": metrics}

    return train


if __name__ == "__main__":
    wp.init()

    config = {
        "LR": 2.5e-4,
        "NUM_ENVS": 64,
        "NUM_STEPS": 128,
        "TOTAL_TIMESTEPS": 5e5,
        "UPDATE_EPOCHS": 4,
        "NUM_MINIBATCHES": 4,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "CLIP_EPS": 0.2,
        "ENT_COEF": 0.01,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": "tanh",
        "ENV_NAME": "gridworld-maze-v0",
        "ANNEAL_LR": True,
        "DEBUG": True,
    }

    rng = jax.random.PRNGKey(30)
    train_fn = make_train(config)

    num_updates = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
    print("PPO Native - Full scan (inner + outer)")
    print(f"  {config['NUM_ENVS']} envs, {config['NUM_STEPS']} steps/rollout, {num_updates} updates")

    import time
    t0 = time.time()
    out = train_fn(rng)
    elapsed = time.time() - t0

    # Print metrics
    mean_returns = out["metrics"]["mean_return"]
    print(f"\nDone in {elapsed:.1f}s ({config['TOTAL_TIMESTEPS']/elapsed:.0f} steps/sec)")
    print(f"Final mean return: {mean_returns[-1]:.2f}")
    print(f"Max mean return: {mean_returns.max():.2f}")

    # Learning curve
    print("\nLearning curve:")
    for i in range(0, len(mean_returns), max(1, len(mean_returns) // 6)):
        print(f"  update {i:3d}: {mean_returns[i]:.2f}")
