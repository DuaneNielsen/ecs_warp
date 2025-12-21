"""PPO with native Warp interface.

Uses jax_callable for GPU-only integration (no CPU round-trips).
Uses native log_episodes wrapper for episode tracking.

Key patterns:
- jax_callable wraps Warp step function as JAX primitive (data stays on GPU)
- Warp state held in closure (not passed through JAX)
- log_episodes wrapper tracks episode returns/lengths natively in Warp
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
import warp as wp
from warp.jax_experimental import jax_callable
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState
import distrax

from registry import make, MDPSpec
from core.mdp_wrappers import log_episodes
from core.mdp_core import create_mdp_from_module


# Kernel for int32 to float32 conversion
@wp.kernel
def _copy_int_to_float(src: wp.array(dtype=wp.int32), dst: wp.array(dtype=wp.float32)):
    i = wp.tid()
    dst[i] = wp.float32(src[i])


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
    # Native Warp MDP setup with log_episodes wrapper
    # ==========================================================================
    mdp = make(config["ENV_NAME"], num_envs=config["NUM_ENVS"])
    num_envs = mdp.num_envs
    obs_dim = mdp.obs_dim
    num_actions = mdp.num_actions

    # Wrap module with log_episodes for episode tracking
    wrapped_module = log_episodes(mdp.module)
    init_fn, step_fn = create_mdp_from_module(wrapped_module)

    # Initialize MDP once - allocates state and all buffers, computes initial obs
    state, mdp_config, obs_buf, action_mask_buf, reward_buf, done_buf, info_buf = init_fn(mdp.config)
    warp_state = [state]  # Mutable reference for step updates

    # ==========================================================================
    # JAX-callable step (GPU-only, no CPU round-trip)
    # ==========================================================================

    def jax_step_func(
        action: wp.array(dtype=wp.int32),
        # Outputs (allocated by jax_callable)
        obs_x_out: wp.array(dtype=wp.float32),
        obs_y_out: wp.array(dtype=wp.float32),
        reward_out: wp.array(dtype=wp.float32),
        done_out: wp.array(dtype=wp.float32),
        returned_returns_out: wp.array(dtype=wp.float32),
    ):
        """Step MDP and copy outputs."""
        warp_state[0] = step_fn(
            warp_state[0], action, mdp_config,
            obs_buf, action_mask_buf, reward_buf, done_buf, info_buf
        )
        wp.copy(obs_x_out, obs_buf.x)
        wp.copy(obs_y_out, obs_buf.y)
        wp.copy(reward_out, reward_buf)
        wp.launch(_copy_int_to_float, dim=num_envs, inputs=[done_buf, done_out])
        wp.copy(returned_returns_out, warp_state[0].returned_episode_return)

    jax_step = jax_callable(jax_step_func, num_outputs=5)

    output_dims = {
        "obs_x_out": (num_envs,),
        "obs_y_out": (num_envs,),
        "reward_out": (num_envs,),
        "done_out": (num_envs,),
        "returned_returns_out": (num_envs,),
    }

    def env_step(action):
        """Step environment via jax_callable (GPU-only)."""
        obs_x, obs_y, reward, done, returned_returns = jax_step(action, output_dims=output_dims)
        obs = jnp.stack([obs_x, obs_y], axis=-1)
        return obs, reward, done, returned_returns

    # Initial observation (from init_fn, stays on GPU via DLPack)
    initial_obs = jnp.stack([
        jax.dlpack.from_dlpack(obs_buf.x),
        jax.dlpack.from_dlpack(obs_buf.y),
    ], axis=-1)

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

        # Training loop with outer scan
        runner_state = (train_state, initial_obs, rng)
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
