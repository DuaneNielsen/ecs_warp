"""PPO with native Warp interface.

Uses jax_callable for GPU-only integration (no CPU round-trips).
State flows as pytree through jax.lax.scan (truly stateless).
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
from core.jax_wrapper import create_jax_step, pytree_to_warp_struct


class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        actor_mean = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(actor_mean)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        critic = activation(critic)
        critic = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(critic)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)

        return pi, jnp.squeeze(critic, axis=-1)


def make_ppo(config, mdp):
    """Create PPO trainer for a given MDP.

    Returns (init_fn, train_step_fn, network) where:
    - init_fn(rng) -> (train_state, env_state, obs, rng)
    - train_step_fn(train_state, env_state, obs, rng) -> (train_state, env_state, obs, rng, mean_return)
    - network: the ActorCritic network for running eval
    """
    num_envs = mdp.num_envs
    obs_dim = mdp.obs_type.spec.size
    num_actions = mdp.action_spec.n

    # Create JAX step function
    initial_state, initial_obs, env_step = create_jax_step(mdp)

    network = ActorCritic(num_actions, activation=config["ACTIVATION"])

    def linear_schedule(count):
        total_updates = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / total_updates
        return config["LR"] * frac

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

    def collect_trajectory(params, state, obs, rng):
        """Collect trajectory using JAX scan."""
        def _step(carry, _):
            state, obs, rng = carry
            rng, action_rng = jax.random.split(rng)
            action, value, log_prob = get_action_and_value(params, obs, action_rng)
            new_state, next_obs, reward, done, returned_returns = env_step(state, action)
            transition = {
                "obs": obs,
                "action": action,
                "value": value,
                "log_prob": log_prob,
                "reward": reward,
                "done": done,
                "returned_returns": returned_returns,
            }
            return (new_state, next_obs, rng), transition

        (final_state, final_obs, _), trajectory = jax.lax.scan(
            _step, (state, obs, rng), None, length=config["NUM_STEPS"]
        )
        return final_state, final_obs, trajectory

    def train_step(train_state, state, obs, rng):
        """One training step: collect rollout + PPO update."""
        rng, rollout_rng = jax.random.split(rng)
        final_state, final_obs, trajectory = collect_trajectory(train_state.params, state, obs, rollout_rng)

        last_val = get_value(train_state.params, final_obs)
        advantages, returns = compute_gae(trajectory["reward"], trajectory["value"], trajectory["done"], last_val)

        batch = (
            trajectory["obs"].reshape(-1, obs_dim),
            trajectory["action"].reshape(-1),
            trajectory["log_prob"].reshape(-1),
            trajectory["value"].reshape(-1),
            advantages.reshape(-1),
            returns.reshape(-1),
        )

        rng, update_rng = jax.random.split(rng)
        train_state, _ = update_step(train_state, batch, update_rng)

        mean_return = trajectory["returned_returns"][-1].mean()
        return train_state, final_state, final_obs, rng, mean_return

    def init_fn(rng):
        """Initialize training state."""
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

        train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)
        return train_state, initial_state, initial_obs, rng

    return init_fn, train_step, network


if __name__ == "__main__":
    import time as time_module

    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
    jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")

    wp.init()

    config = {
        "LR": 2.5e-4,
        "NUM_ENVS": 64,
        "NUM_STEPS": 128,
        "TOTAL_TIMESTEPS": 8e5,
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
        "TRAIN_INTERVAL": 50,  # Updates between evals
        "EVAL_STEPS": 200,     # Steps per eval
    }

    rng = jax.random.PRNGKey(42)

    # Create training MDP and PPO
    train_mdp = make(config["ENV_NAME"], num_envs=config["NUM_ENVS"])
    init_fn, train_step, network = make_ppo(config, train_mdp)

    # Create eval MDPs (smaller for visualization)
    eval_mdp_greedy = make(config["ENV_NAME"], num_envs=4)
    eval_mdp_sample = make(config["ENV_NAME"], num_envs=4)

    greedy_state, greedy_obs, greedy_step = create_jax_step(eval_mdp_greedy)
    sample_state, sample_obs, sample_step = create_jax_step(eval_mdp_sample)

    # Renderers
    renderer_greedy = eval_mdp_greedy.create_renderer("gpu", tile_size=32, grid_cols=2, title="Eval (Greedy)")
    renderer_sample = eval_mdp_sample.create_renderer("gpu", tile_size=32, grid_cols=2, title="Eval (Sample)")
    ascii_renderer = eval_mdp_greedy.create_renderer("ascii")

    # Warp states for rendering
    viz_greedy = eval_mdp_greedy.init(eval_mdp_greedy.config)[0]
    viz_sample = eval_mdp_sample.init(eval_mdp_sample.config)[0]

    num_updates = int(config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"])
    train_interval = config["TRAIN_INTERVAL"]

    print(f"PPO Training: {config['NUM_ENVS']} envs, {num_updates} updates")
    print(f"Eval every {train_interval} updates")

    # Initialize
    train_state, env_state, obs, rng = init_fn(rng)
    update_count = 0
    t_start = time_module.time()

    # Train + eval loop
    while update_count < num_updates and renderer_greedy.is_running() and renderer_sample.is_running():
        # Train for train_interval updates
        t0 = time_module.time()
        for _ in range(min(train_interval, num_updates - update_count)):
            train_state, env_state, obs, rng, mean_return = train_step(train_state, env_state, obs, rng)
            update_count += 1
        wp.synchronize()
        elapsed = time_module.time() - t0
        print(f"Updates {update_count}/{num_updates}: mean_return={float(mean_return):.2f} ({elapsed:.1f}s)")

        # Eval
        params = train_state.params
        eval_rng = jax.random.PRNGKey(update_count)

        # Reset eval states
        greedy_state, greedy_obs, _ = create_jax_step(eval_mdp_greedy)
        sample_state, sample_obs, _ = create_jax_step(eval_mdp_sample)

        for eval_step in range(config["EVAL_STEPS"]):
            if not renderer_greedy.is_running() or not renderer_sample.is_running():
                break

            # Greedy
            pi, _ = network.apply(params, greedy_obs)
            action = jnp.argmax(pi.logits, axis=-1)
            greedy_state, greedy_obs, _, _, _ = greedy_step(greedy_state, action)
            pytree_to_warp_struct(greedy_state, viz_greedy)
            wp.synchronize()
            if eval_step < 5:
                print(f"\n=== Eval step {eval_step} ===")
                print(f"Action: {int(action[0])}")
                print(ascii_renderer.render(viz_greedy))
            renderer_greedy.render(viz_greedy)

            # Sample
            pi, _ = network.apply(params, sample_obs)
            eval_rng, action_rng = jax.random.split(eval_rng)
            action = pi.sample(seed=action_rng)
            sample_state, sample_obs, _, _, _ = sample_step(sample_state, action)
            pytree_to_warp_struct(sample_state, viz_sample)
            wp.synchronize()
            renderer_sample.render(viz_sample)
            time_module.sleep(0.03)

    renderer_greedy.close()
    renderer_sample.close()

    print(f"\nDone: {update_count} updates in {time_module.time()-t_start:.1f}s")

    wp.synchronize()
    jax.clear_caches()
    os._exit(0)
