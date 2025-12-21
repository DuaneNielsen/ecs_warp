"""PPO implementation for Warp MDPs.

Shows how to adapt Warp MDPs to the Gymnax interface used by PureJaxRL.
Uses Python loops for env interaction (Warp) and jitted functions for network updates (JAX).
"""
import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Any
from flax.training.train_state import TrainState
import distrax

from registry import make, MDPSpec
from core.jax_wrapper import WarpEnvWrapper, LogWrapper


# =============================================================================
# Warp MDP -> Gymnax Adapter
# =============================================================================

def wrap_mdp_for_ppo(mdp: MDPSpec) -> tuple:
    """Wrap a Warp MDPSpec for use with PPO.

    Args:
        mdp: MDPSpec from registry.make()

    Returns:
        (env, env_params) tuple compatible with Gymnax/PureJaxRL
    """
    # Step 1: Wrap with WarpEnvWrapper for JAX compatibility
    env = WarpEnvWrapper(
        mdp_module=mdp.module,
        config=mdp.config,
        obs_dim=mdp.obs_dim,
        num_actions=mdp.num_actions,
    )

    # Step 2: Wrap with LogWrapper for episode tracking
    env = LogWrapper(env)

    # env_params not used by Warp envs (config is baked in)
    env_params = None

    return env, env_params


# =============================================================================
# Network
# =============================================================================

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


# =============================================================================
# Training
# =============================================================================

def make_train(config):
    num_updates = int(
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    minibatch_size = int(
        config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )

    # ==========================================================================
    # Create environment from registry and wrap for Gymnax compatibility
    # ==========================================================================
    mdp = make(config["ENV_NAME"], num_envs=config["NUM_ENVS"])
    env, env_params = wrap_mdp_for_ppo(mdp)

    # ==========================================================================
    # Create network and optimizer
    # ==========================================================================
    network = ActorCritic(mdp.num_actions, activation=config["ACTIVATION"])

    def linear_schedule(count):
        frac = 1.0 - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"])) / num_updates
        return config["LR"] * frac

    # ==========================================================================
    # Jitted functions for pure JAX operations
    # ==========================================================================

    @jax.jit
    def get_action_and_value(params, obs, rng):
        """Get action, value, and log_prob from network."""
        pi, value = network.apply(params, obs)
        action = pi.sample(seed=rng)
        log_prob = pi.log_prob(action)
        return action, value, log_prob

    @jax.jit
    def get_value(params, obs):
        """Get value from network."""
        _, value = network.apply(params, obs)
        return value

    @jax.jit
    def compute_gae(rewards, values, dones, last_val):
        """Compute GAE advantages."""
        num_steps = len(rewards)
        advantages = jnp.zeros_like(rewards)
        gae = jnp.zeros_like(last_val)

        # Reverse scan for GAE
        def _gae_step(gae, t):
            done = dones[t]
            value = values[t]
            next_value = jnp.where(t == num_steps - 1, last_val, values[t + 1])
            next_done = jnp.where(t == num_steps - 1, jnp.zeros_like(done), dones[t + 1])

            delta = rewards[t] + config["GAMMA"] * next_value * (1 - next_done) - value
            gae = delta + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - done) * gae
            return gae, gae

        _, advantages = jax.lax.scan(_gae_step, gae, jnp.arange(num_steps - 1, -1, -1))
        advantages = advantages[::-1]  # Reverse to get correct order
        returns = advantages + values
        return advantages, returns

    @jax.jit
    def update_step(train_state, batch, rng):
        """Single PPO update over all minibatches and epochs."""
        obs, actions, log_probs, values, advantages, returns = batch
        batch_size = obs.shape[0]

        def _loss_fn(params, mb_obs, mb_actions, mb_log_probs, mb_values, mb_advantages, mb_returns):
            pi, value = network.apply(params, mb_obs)
            log_prob = pi.log_prob(mb_actions)

            # Value loss
            value_pred_clipped = mb_values + (value - mb_values).clip(
                -config["CLIP_EPS"], config["CLIP_EPS"]
            )
            value_losses = jnp.square(value - mb_returns)
            value_losses_clipped = jnp.square(value_pred_clipped - mb_returns)
            value_loss = 0.5 * jnp.maximum(value_losses, value_losses_clipped).mean()

            # Policy loss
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

            # Shuffle and create minibatches
            perm = jax.random.permutation(perm_rng, batch_size)
            mb_obs = jnp.take(obs, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1, obs.shape[-1])
            mb_actions = jnp.take(actions, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_log_probs = jnp.take(log_probs, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_values = jnp.take(values, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_advantages = jnp.take(advantages, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)
            mb_returns = jnp.take(returns, perm, axis=0).reshape(config["NUM_MINIBATCHES"], -1)

            def _update_minibatch(train_state, minibatch):
                mb_obs, mb_actions, mb_log_probs, mb_values, mb_advantages, mb_returns = minibatch
                grad_fn = jax.value_and_grad(_loss_fn, has_aux=True)
                (loss, aux), grads = grad_fn(
                    train_state.params, mb_obs, mb_actions, mb_log_probs, mb_values, mb_advantages, mb_returns
                )
                train_state = train_state.apply_gradients(grads=grads)
                return train_state, (loss, aux)

            train_state, losses = jax.lax.scan(
                _update_minibatch,
                train_state,
                (mb_obs, mb_actions, mb_log_probs, mb_values, mb_advantages, mb_returns),
            )
            return (train_state, rng), losses

        (train_state, _), losses = jax.lax.scan(
            _update_epoch, (train_state, rng), None, length=config["UPDATE_EPOCHS"]
        )
        return train_state, losses

    # ==========================================================================
    # Main training function
    # ==========================================================================

    def train(rng):
        # Init network
        rng, init_rng = jax.random.split(rng)
        init_x = jnp.zeros((mdp.obs_dim,))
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

        # Init env
        rng, reset_rng = jax.random.split(rng)
        obs, env_state = env.reset(reset_rng, env_params)

        # Training loop (Python loop - contains Warp calls)
        for update in range(num_updates):
            # Collect trajectory (Python loop - env.step uses Warp)
            trajectory_obs = []
            trajectory_actions = []
            trajectory_log_probs = []
            trajectory_values = []
            trajectory_rewards = []
            trajectory_dones = []

            for step in range(config["NUM_STEPS"]):
                rng, action_rng, step_rng = jax.random.split(rng, 3)

                # Get action (jitted)
                action, value, log_prob = get_action_and_value(train_state.params, obs, action_rng)

                # Store transition
                trajectory_obs.append(obs)
                trajectory_actions.append(action)
                trajectory_log_probs.append(log_prob)
                trajectory_values.append(value)

                # Step env (Warp)
                next_obs, env_state, reward, done, info = env.step(step_rng, env_state, action, env_params)

                trajectory_rewards.append(reward)
                trajectory_dones.append(done)

                obs = next_obs

            # Stack trajectory
            trajectory_obs = jnp.stack(trajectory_obs)  # (num_steps, num_envs, obs_dim)
            trajectory_actions = jnp.stack(trajectory_actions)  # (num_steps, num_envs)
            trajectory_log_probs = jnp.stack(trajectory_log_probs)
            trajectory_values = jnp.stack(trajectory_values)
            trajectory_rewards = jnp.stack(trajectory_rewards)
            trajectory_dones = jnp.stack(trajectory_dones)

            # Compute GAE (jitted)
            last_val = get_value(train_state.params, obs)
            advantages, returns = compute_gae(
                trajectory_rewards, trajectory_values, trajectory_dones, last_val
            )

            # Flatten batch
            batch_obs = trajectory_obs.reshape(-1, mdp.obs_dim)
            batch_actions = trajectory_actions.reshape(-1)
            batch_log_probs = trajectory_log_probs.reshape(-1)
            batch_values = trajectory_values.reshape(-1)
            batch_advantages = advantages.reshape(-1)
            batch_returns = returns.reshape(-1)

            # Update network (jitted)
            rng, update_rng = jax.random.split(rng)
            train_state, losses = update_step(
                train_state,
                (batch_obs, batch_actions, batch_log_probs, batch_values, batch_advantages, batch_returns),
                update_rng,
            )

            # Logging
            if config.get("DEBUG") and update % 10 == 0:
                mean_return = info.get("returned_episode_returns", jnp.zeros(1)).mean()
                print(f"update={update}, mean_return={mean_return:.2f}")

        return {"train_state": train_state, "env_state": env_state}

    return train


if __name__ == "__main__":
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
    out = train_fn(rng)
