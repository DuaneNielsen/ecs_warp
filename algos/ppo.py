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
# Suppress CUDA executor interconnect warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import pickle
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


def save_checkpoint(path: str, params, config: dict):
    """Save model checkpoint."""
    checkpoint = {
        'params': jax.tree_util.tree_map(np.array, params),
        'config': config,
    }
    with open(path, 'wb') as f:
        pickle.dump(checkpoint, f)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(path: str):
    """Load model checkpoint."""
    with open(path, 'rb') as f:
        checkpoint = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.array, checkpoint['params'])
    config = checkpoint['config']
    print(f"Loaded checkpoint from {path}")
    return params, config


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
    initial_state, initial_obs, _, env_step = create_jax_step(mdp)

    network = ActorCritic(num_actions, activation=config["activation"])

    def linear_schedule(count):
        total_updates = int(config["total_timesteps"] // config["num_steps"] // config["num_envs"])
        frac = 1.0 - (count // (config["num_minibatches"] * config["update_epochs"])) / total_updates
        return config["lr"] * frac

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
            # Use (1 - done) to zero out next_value when current step is terminal
            delta = rewards[t] + config["gamma"] * next_value * (1 - done) - value
            gae = delta + config["gamma"] * config["gae_lambda"] * (1 - done) * gae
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

            value_pred_clipped = mb_values + (value - mb_values).clip(-config["clip_eps"], config["clip_eps"])
            value_losses = jnp.square(value - mb_returns)
            value_losses_clipped = jnp.square(value_pred_clipped - mb_returns)
            value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

            ratio = jnp.exp(log_prob - mb_log_probs)
            adv_normalized = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
            loss_actor1 = ratio * adv_normalized
            loss_actor2 = jnp.clip(ratio, 1.0 - config["clip_eps"], 1.0 + config["clip_eps"]) * adv_normalized
            policy_loss = -jnp.minimum(loss_actor1, loss_actor2).mean()

            entropy = pi.entropy().mean()
            total_loss = policy_loss + config["vf_coef"] * value_loss - config["ent_coef"] * entropy
            return total_loss, (value_loss, policy_loss, entropy)

        def _update_epoch(carry, _):
            train_state, rng = carry
            rng, perm_rng = jax.random.split(rng)

            perm = jax.random.permutation(perm_rng, batch_size)
            mb_obs = jnp.take(obs, perm, axis=0).reshape(config["num_minibatches"], -1, obs_dim)
            mb_actions = jnp.take(actions, perm, axis=0).reshape(config["num_minibatches"], -1)
            mb_log_probs = jnp.take(log_probs, perm, axis=0).reshape(config["num_minibatches"], -1)
            mb_values = jnp.take(values, perm, axis=0).reshape(config["num_minibatches"], -1)
            mb_advantages = jnp.take(advantages, perm, axis=0).reshape(config["num_minibatches"], -1)
            mb_returns = jnp.take(returns, perm, axis=0).reshape(config["num_minibatches"], -1)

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
            _update_epoch, (train_state, rng), None, length=config["update_epochs"]
        )
        return train_state, losses

    def collect_trajectory(params, state, obs, rng):
        """Collect trajectory using JAX scan."""
        def _step(carry, _):
            state, obs, rng = carry
            rng, action_rng = jax.random.split(rng)
            action, value, log_prob = get_action_and_value(params, obs, action_rng)
            new_state, next_obs, reward, done, returned_returns, _ = env_step(state, obs, action)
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
            _step, (state, obs, rng), None, length=config["num_steps"]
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
        train_state, losses = update_step(train_state, batch, update_rng)

        # Extract mean losses across epochs and minibatches
        # losses shape: (update_epochs, num_minibatches, (loss, (value_loss, policy_loss, entropy)))
        _, (value_loss, policy_loss, entropy) = losses
        mean_value_loss = value_loss.mean()
        mean_policy_loss = policy_loss.mean()
        mean_entropy = entropy.mean()

        mean_return = trajectory["returned_returns"][-1].mean()
        return train_state, final_state, final_obs, rng, mean_return, mean_value_loss, mean_policy_loss, mean_entropy

    def init_fn(rng):
        """Initialize training state."""
        rng, init_rng = jax.random.split(rng)
        init_x = jnp.zeros((obs_dim,))
        network_params = network.init(init_rng, init_x)

        if config["anneal_lr"]:
            tx = optax.chain(
                optax.clip_by_global_norm(config["max_grad_norm"]),
                optax.adam(learning_rate=linear_schedule, eps=1e-5),
            )
        else:
            tx = optax.chain(
                optax.clip_by_global_norm(config["max_grad_norm"]),
                optax.adam(config["lr"], eps=1e-5),
            )

        train_state = TrainState.create(apply_fn=network.apply, params=network_params, tx=tx)
        return train_state, initial_state, initial_obs, rng

    return init_fn, train_step, network


# Default config (keys match argparse dest names)
DEFAULTS = dict(
    lr=2.5e-4,
    num_envs=64,
    num_steps=128,
    total_timesteps=4.1e5,
    update_epochs=4,
    num_minibatches=4,
    gamma=0.9,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    activation="tanh",
    env="gridworld-tmaze-lava-goalonly-v0",
    anneal_lr=True,
    train_interval=10,
    eval_steps=200,
    seed=0,
    no_eval=False,
)


def parse_args():
    import argparse
    p = argparse.ArgumentParser()
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):
            p.add_argument(f"--{k.replace('_', '-')}", action="store_true", default=v)
        else:
            p.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    p.add_argument("--render", type=str, default=None, metavar="TYPE",
                   help="Renderer type: gpu, ascii (default: disabled)")
    p.add_argument("--save", type=str, default=None, metavar="PATH",
                   help="Path to save final checkpoint")
    p.add_argument("--load", type=str, default=None, metavar="PATH",
                   help="Path to load checkpoint from")
    p.add_argument("--eval-only", action="store_true",
                   help="Run evaluation only (requires --load)")
    return p.parse_args()


if __name__ == "__main__":
    import time as time_module

    args = parse_args()
    config = vars(args)

    # Validate args
    if config["eval_only"] and not config["load"]:
        print("Error: --eval-only requires --load")
        sys.exit(1)

    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_cache")
    jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")

    wp.init()

    rng = jax.random.PRNGKey(config["seed"])

    # Create training MDP and PPO
    train_mdp = make(config["env"], num_envs=config["num_envs"])
    init_fn, train_step, network = make_ppo(config, train_mdp)

    num_updates = int(config["total_timesteps"] // config["num_steps"] // config["num_envs"])
    train_interval = config["train_interval"]

    # Initialize
    train_state, env_state, obs, rng = init_fn(rng)

    # Load checkpoint if specified
    if config["load"]:
        loaded_params, loaded_config = load_checkpoint(config["load"])
        train_state = train_state.replace(params=loaded_params)
        print(f"Loaded model trained on: {loaded_config.get('env', 'unknown')}")

    update_count = 0
    total_timesteps = 0
    t_start = time_module.time()
    steps_per_update = config["num_steps"] * config["num_envs"]
    render_type = config["render"]  # None, "gpu", or "ascii"

    if config["eval_only"]:
        # Eval-only mode
        print(f"PPO Eval-only mode: {config['env']}")

        eval_mdp_greedy = make(config["env"], num_envs=4)
        eval_mdp_sample = make(config["env"], num_envs=4)
        _, _, _, greedy_step = create_jax_step(eval_mdp_greedy)
        _, _, _, sample_step = create_jax_step(eval_mdp_sample)

        renderer_greedy, renderer_sample = None, None
        viz_greedy, viz_sample = None, None
        if render_type:
            renderer_greedy = eval_mdp_greedy.create_renderer(render_type, tile_size=32, grid_cols=2, title="Eval (Greedy)")
            renderer_sample = eval_mdp_sample.create_renderer(render_type, tile_size=32, grid_cols=2, title="Eval (Sample)")
            viz_greedy = eval_mdp_greedy.init(eval_mdp_greedy.config)[0]
            viz_sample = eval_mdp_sample.init(eval_mdp_sample.config)[0]

        def renderers_running():
            if not render_type:
                return True
            return renderer_greedy.is_running() and renderer_sample.is_running()

        params = train_state.params
        eval_rng = jax.random.PRNGKey(config["seed"])
        greedy_state, greedy_obs, _, _ = create_jax_step(eval_mdp_greedy)
        sample_state, sample_obs, _, _ = create_jax_step(eval_mdp_sample)

        greedy_returns, greedy_dones, greedy_lengths = 0.0, 0, 0
        sample_returns, sample_dones, sample_lengths = 0.0, 0, 0

        step_count = 0
        while renderers_running():
            # Greedy eval
            pi, _ = network.apply(params, greedy_obs)
            action = jnp.argmax(pi.logits, axis=-1)
            greedy_state, greedy_obs, g_reward, g_done, _, _ = greedy_step(greedy_state, greedy_obs, action)
            n_done = int(g_done.sum())
            if n_done > 0:
                greedy_returns += float((greedy_state["returned_episode_return"] * g_done).sum())
                greedy_lengths += int((greedy_state["returned_episode_length"] * g_done).sum())
            greedy_dones += n_done

            # Sample eval
            pi, _ = network.apply(params, sample_obs)
            eval_rng, action_rng = jax.random.split(eval_rng)
            action = pi.sample(seed=action_rng)
            sample_state, sample_obs, s_reward, s_done, _, _ = sample_step(sample_state, sample_obs, action)
            n_done = int(s_done.sum())
            if n_done > 0:
                sample_returns += float((sample_state["returned_episode_return"] * s_done).sum())
                sample_lengths += int((sample_state["returned_episode_length"] * s_done).sum())
            sample_dones += n_done

            if render_type:
                pytree_to_warp_struct(greedy_state, viz_greedy)
                pytree_to_warp_struct(sample_state, viz_sample)
                wp.synchronize()
                renderer_greedy.render(viz_greedy)
                renderer_sample.render(viz_sample)
                time_module.sleep(0.03)

            step_count += 1
            if step_count % 200 == 0:
                g_avg_r = greedy_returns / max(1, greedy_dones)
                s_avg_r = sample_returns / max(1, sample_dones)
                g_avg_l = greedy_lengths / max(1, greedy_dones)
                s_avg_l = sample_lengths / max(1, sample_dones)
                print(f"  Eval: greedy={greedy_dones} eps, r={g_avg_r:.2f}, len={g_avg_l:.1f} | sample={sample_dones} eps, r={s_avg_r:.2f}, len={s_avg_l:.1f}")

        if render_type:
            renderer_greedy.close()
            renderer_sample.close()

        g_avg_r = greedy_returns / max(1, greedy_dones)
        s_avg_r = sample_returns / max(1, sample_dones)
        print(f"\nFinal: greedy r={g_avg_r:.2f} ({greedy_dones} eps) | sample r={s_avg_r:.2f} ({sample_dones} eps)")

    elif config["no_eval"]:
        # Training only, no visualization
        print(f"PPO Training: {config['num_envs']} envs, {num_updates} updates")
        while update_count < num_updates:
            t0 = time_module.time()
            for _ in range(min(train_interval, num_updates - update_count)):
                train_state, env_state, obs, rng, mean_return, v_loss, p_loss, entropy = train_step(train_state, env_state, obs, rng)
                update_count += 1
                total_timesteps += steps_per_update
            wp.synchronize()
            elapsed_interval = time_module.time() - t0
            elapsed_total = time_module.time() - t_start
            sps = (train_interval * steps_per_update) / elapsed_interval
            print(f"[{elapsed_total:.0f}s] Steps {total_timesteps:,} | r={float(mean_return):.2f} ent={float(entropy):.3f} vl={float(v_loss):.3f} pl={float(p_loss):.3f} ({sps:.0f} sps)")

        if config["save"]:
            save_checkpoint(config["save"], train_state.params, config)

        print(f"\nDone: {total_timesteps:,} steps, {update_count} updates in {time_module.time()-t_start:.1f}s")

    else:
        # Training with eval
        print(f"PPO Training: {config['num_envs']} envs, {num_updates} updates")
        print(f"Eval every {train_interval} updates")

        eval_mdp_greedy = make(config["env"], num_envs=4)
        eval_mdp_sample = make(config["env"], num_envs=4)
        _, _, _, greedy_step = create_jax_step(eval_mdp_greedy)
        _, _, _, sample_step = create_jax_step(eval_mdp_sample)

        renderer_greedy, renderer_sample = None, None
        viz_greedy, viz_sample = None, None
        if render_type:
            renderer_greedy = eval_mdp_greedy.create_renderer(render_type, tile_size=32, grid_cols=2, title="Eval (Greedy)")
            renderer_sample = eval_mdp_sample.create_renderer(render_type, tile_size=32, grid_cols=2, title="Eval (Sample)")
            viz_greedy = eval_mdp_greedy.init(eval_mdp_greedy.config)[0]
            viz_sample = eval_mdp_sample.init(eval_mdp_sample.config)[0]

        def renderers_running():
            if not render_type:
                return True
            return renderer_greedy.is_running() and renderer_sample.is_running()

        while update_count < num_updates and renderers_running():
            t0 = time_module.time()
            for _ in range(min(train_interval, num_updates - update_count)):
                train_state, env_state, obs, rng, mean_return, v_loss, p_loss, entropy = train_step(train_state, env_state, obs, rng)
                update_count += 1
                total_timesteps += steps_per_update
            wp.synchronize()
            elapsed_interval = time_module.time() - t0
            elapsed_total = time_module.time() - t_start
            sps = (train_interval * steps_per_update) / elapsed_interval
            print(f"[{elapsed_total:.0f}s] Steps {total_timesteps:,} | r={float(mean_return):.2f} ent={float(entropy):.3f} vl={float(v_loss):.3f} pl={float(p_loss):.3f} ({sps:.0f} sps)")

            # Eval
            params = train_state.params
            eval_rng = jax.random.PRNGKey(update_count)
            greedy_state, greedy_obs, _, _ = create_jax_step(eval_mdp_greedy)
            sample_state, sample_obs, _, _ = create_jax_step(eval_mdp_sample)

            greedy_returns, greedy_dones, greedy_lengths = 0.0, 0, 0
            sample_returns, sample_dones, sample_lengths = 0.0, 0, 0

            for step_i in range(config["eval_steps"]):
                if not renderers_running():
                    break

                # Greedy eval
                pi, _ = network.apply(params, greedy_obs)
                action = jnp.argmax(pi.logits, axis=-1)
                greedy_state, greedy_obs, g_reward, g_done, _, _ = greedy_step(greedy_state, greedy_obs, action)
                n_done = int(g_done.sum())
                if n_done > 0:
                    greedy_returns += float((greedy_state["returned_episode_return"] * g_done).sum())
                    greedy_lengths += int((greedy_state["returned_episode_length"] * g_done).sum())
                greedy_dones += n_done

                # Sample eval
                pi, _ = network.apply(params, sample_obs)
                eval_rng, action_rng = jax.random.split(eval_rng)
                action = pi.sample(seed=action_rng)
                sample_state, sample_obs, s_reward, s_done, _, _ = sample_step(sample_state, sample_obs, action)
                n_done = int(s_done.sum())
                if n_done > 0:
                    sample_returns += float((sample_state["returned_episode_return"] * s_done).sum())
                    sample_lengths += int((sample_state["returned_episode_length"] * s_done).sum())
                sample_dones += n_done

                if render_type:
                    pytree_to_warp_struct(greedy_state, viz_greedy)
                    pytree_to_warp_struct(sample_state, viz_sample)
                    wp.synchronize()
                    renderer_greedy.render(viz_greedy)
                    renderer_sample.render(viz_sample)
                    time_module.sleep(0.03)

            g_avg_r = greedy_returns / max(1, greedy_dones)
            s_avg_r = sample_returns / max(1, sample_dones)
            g_avg_l = greedy_lengths / max(1, greedy_dones)
            s_avg_l = sample_lengths / max(1, sample_dones)
            print(f"  Eval: greedy={greedy_dones} eps, r={g_avg_r:.2f}, len={g_avg_l:.1f} | sample={sample_dones} eps, r={s_avg_r:.2f}, len={s_avg_l:.1f}")

        if render_type:
            renderer_greedy.close()
            renderer_sample.close()

        if config["save"]:
            save_checkpoint(config["save"], train_state.params, config)

        print(f"\nDone: {total_timesteps:,} steps, {update_count} updates in {time_module.time()-t_start:.1f}s")

    wp.synchronize()
    jax.clear_caches()
    os._exit(0)
