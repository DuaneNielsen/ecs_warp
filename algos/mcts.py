"""MCTS with MCTX for Warp MDPs.

Uses our stateless JAX wrapper with DeepMind's MCTX library.
The MDP state pytree serves as the MCTS "embedding".
"""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer="
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import mctx
import warp as wp
from flax.linen.initializers import constant, orthogonal
import distrax

from registry import make
from core.jax_wrapper import create_jax_step


class PolicyValueNet(nn.Module):
    """Simple policy-value network for MCTS."""
    action_dim: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.tanh(x)
        x = nn.Dense(64, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.tanh(x)

        # Policy head
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)

        # Value head
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
        value = jnp.squeeze(value, axis=-1)

        return logits, value


class MaxEntropyNetwork(nn.Module):
    """Uniform policy network - provides no guidance to MCTS.

    Action selection is based entirely on balanced tree search.
    Useful as a baseline to verify MCTS search is working.
    """
    action_dim: int

    @nn.compact
    def __call__(self, x):
        # Handle both single obs and batched obs
        if x.ndim == 1:
            # Single observation
            logits = jnp.zeros(self.action_dim)  # Uniform policy (equal logits)
            value = jnp.array(0.0)  # Zero value estimate
        else:
            # Batched observations
            batch_size = x.shape[0]
            logits = jnp.zeros((batch_size, self.action_dim))
            value = jnp.zeros(batch_size)
        return logits, value


def make_mcts_policy(mdp, network, num_simulations=32, use_gumbel=False):
    """Create an MCTS policy function for a Warp MDP.

    Args:
        mdp: MDPSpec from registry
        network: PolicyValueNet instance
        num_simulations: Number of MCTS simulations per action
        use_gumbel: If True, use gumbel_muzero_policy (better exploration)

    Returns:
        (init_fn, policy_fn) where:
        - init_fn(rng) -> params
        - policy_fn(params, rng, state, obs, action_mask) -> (action, policy_output)
    """
    num_actions = mdp.action_spec.n
    obs_dim = mdp.obs_type.spec.size

    # Create step function (now returns action_mask)
    _, _, _, env_step = create_jax_step(mdp)

    def init_fn(rng):
        """Initialize network parameters."""
        dummy_obs = jnp.zeros((obs_dim,))
        return network.init(rng, dummy_obs)

    def recurrent_fn(params, rng, action, embedding):
        """MCTX recurrent function - steps the environment.

        Args:
            params: Network parameters
            rng: JAX random key (unused for deterministic env)
            action: Action to take (scalar int)
            embedding: MDP state pytree

        Returns:
            (RecurrentFnOutput, new_embedding)
        """
        state = embedding

        # Step the environment (now returns action_mask)
        new_state, obs, reward, done, _, action_mask = env_step(state, action)

        # Get policy/value for new state
        logits, value = network.apply(params, obs)

        # Phase 1 fixes:
        # 1. Logit normalization - prevent numerical issues
        logits = logits - jnp.max(logits, axis=-1, keepdims=True)

        # 2. Invalid action masking - mask illegal actions
        legal_mask = action_mask.astype(jnp.bool_)
        logits = jnp.where(legal_mask, logits, jnp.finfo(logits.dtype).min)

        # 3. Terminal value handling - terminal states have no future value
        value = jnp.where(done > 0.5, 0.0, value)

        # Discount is (1 - done) for continuing, 0 for terminal
        discount = 1.0 - done

        recurrent_output = mctx.RecurrentFnOutput(
            reward=reward,
            discount=discount,
            prior_logits=logits,
            value=value,
        )

        return recurrent_output, new_state

    def policy_fn(params, rng, state, obs, action_mask):
        """Run MCTS and return action.

        Args:
            params: Network parameters
            rng: JAX random key
            state: MDP state pytree (batch dimension required)
            obs: Observations (batch_size, obs_dim)
            action_mask: Legal action mask (batch_size, num_actions)

        Returns:
            (action, policy_output) where action is (batch_size,)
        """
        rng, action_rng = jax.random.split(rng)

        # Get root policy/value from network
        prior_logits, value = network.apply(params, obs)

        # Normalize and mask root logits
        prior_logits = prior_logits - jnp.max(prior_logits, axis=-1, keepdims=True)
        legal_mask = action_mask.astype(jnp.bool_)
        prior_logits = jnp.where(legal_mask, prior_logits, jnp.finfo(prior_logits.dtype).min)

        # Create root node
        root = mctx.RootFnOutput(
            prior_logits=prior_logits,
            value=value,
            embedding=state,
        )

        # Run MCTS with invalid action masking
        if use_gumbel:
            # Gumbel MuZero - better exploration, returns action_weights for sampling
            policy_output = mctx.gumbel_muzero_policy(
                params=params,
                rng_key=rng,
                root=root,
                recurrent_fn=recurrent_fn,
                num_simulations=num_simulations,
                max_depth=50,
                invalid_actions=~legal_mask,
                qtransform=mctx.qtransform_completed_by_mix_value,
                gumbel_scale=1.0,
            )
            # Sample action from action_weights instead of using argmax
            action = jax.random.categorical(action_rng, jnp.log(policy_output.action_weights + 1e-8), axis=-1)
        else:
            # Standard MuZero - deterministic action selection
            policy_output = mctx.muzero_policy(
                params=params,
                rng_key=rng,
                root=root,
                recurrent_fn=recurrent_fn,
                num_simulations=num_simulations,
                max_depth=50,
                invalid_actions=~legal_mask,
            )
            action = policy_output.action

        return action, policy_output

    return init_fn, policy_fn


def run_episode(policy_fn, params, env_step, initial_state, initial_obs, initial_action_mask, rng, max_steps=100):
    """Run a single episode with MCTS policy.

    Returns:
        (total_reward, episode_length, final_state)
    """
    state = initial_state
    obs = initial_obs
    action_mask = initial_action_mask
    total_reward = 0.0

    for step in range(max_steps):
        rng, policy_rng = jax.random.split(rng)
        action, _ = policy_fn(params, policy_rng, state, obs, action_mask)

        state, obs, reward, done, _, action_mask = env_step(state, action)
        total_reward += float(reward.sum())

        # Check if all envs are done
        if done.sum() > 0:
            break

    return total_reward, step + 1, state


if __name__ == "__main__":
    import time
    import argparse

    parser = argparse.ArgumentParser(description="MCTS with MCTX for Warp MDPs")
    parser.add_argument("--env", type=str, default="gridworld-maze-v0",
                        help="Environment ID from registry (default: gridworld-maze-v0)")
    parser.add_argument("--num-envs", type=int, default=4,
                        help="Number of parallel environments (default: 4)")
    parser.add_argument("--num-simulations", type=int, default=16,
                        help="MCTS simulations per action - more = better search but slower (default: 16)")
    parser.add_argument("--num-episodes", type=int, default=10,
                        help="Number of episodes to run (default: 10)")
    parser.add_argument("--max-steps", type=int, default=100,
                        help="Maximum steps per episode (default: 100)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed (default: 0)")
    parser.add_argument("--uniform", action="store_true",
                        help="Use uniform policy (MaxEntropy) for pure tree search without learned guidance")
    parser.add_argument("--gumbel", action="store_true",
                        help="Use gumbel_muzero_policy for better exploration (samples from action_weights)")
    args = parser.parse_args()

    wp.init()

    # Create environment
    mdp = make(args.env, num_envs=args.num_envs)
    net_type = "MaxEntropy (uniform)" if args.uniform else "PolicyValueNet"
    policy_type = "gumbel_muzero" if args.gumbel else "muzero"
    print(f"MCTS on {args.env}: {args.num_envs} envs, {args.num_simulations} simulations, {net_type}, {policy_type}")

    # Create network and MCTS policy
    if args.uniform:
        network = MaxEntropyNetwork(action_dim=mdp.action_spec.n)
    else:
        network = PolicyValueNet(action_dim=mdp.action_spec.n)
    init_fn, policy_fn = make_mcts_policy(mdp, network, num_simulations=args.num_simulations, use_gumbel=args.gumbel)

    # Initialize
    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    params = init_fn(init_rng)

    # Get initial state/obs/action_mask
    initial_state, initial_obs, initial_action_mask, env_step = create_jax_step(mdp)

    # JIT compile
    policy_fn_jit = jax.jit(policy_fn)

    print("\nCompiling MCTS policy...")
    t0 = time.time()
    rng, policy_rng = jax.random.split(rng)
    action, _ = policy_fn_jit(params, policy_rng, initial_state, initial_obs, initial_action_mask)
    action.block_until_ready()
    print(f"  Compilation: {time.time() - t0:.2f}s")

    # Run episodes
    print(f"\nRunning {args.num_episodes} episodes...")
    t0 = time.time()
    total_rewards = []

    for ep in range(args.num_episodes):
        # Reset by getting fresh state
        state, obs, action_mask, _ = create_jax_step(mdp)

        rng, ep_rng = jax.random.split(rng)
        reward, length, _ = run_episode(
            policy_fn_jit, params, env_step, state, obs, action_mask, ep_rng, args.max_steps
        )
        total_rewards.append(reward)
        print(f"  Episode {ep}: reward={reward:.1f}, length={length}")

    elapsed = time.time() - t0
    avg_reward = sum(total_rewards) / len(total_rewards)
    print(f"\nCompleted {args.num_episodes} episodes in {elapsed:.2f}s")
    print(f"Average reward: {avg_reward:.2f}")

    wp.synchronize()
    jax.clear_caches()
    os._exit(0)
