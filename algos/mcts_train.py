"""MCTS Training for Warp MDPs.

AlphaZero-style training using MCTX library.
Based on reference implementations from mctx_bench and gygax.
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
import optax
import warp as wp
from flax.linen.initializers import constant, orthogonal
from typing import NamedTuple, Callable
import time
import pickle

from registry import make
from core.jax_wrapper import create_jax_step, pytree_to_warp_struct


# =============================================================================
# Checkpoint Save/Load
# =============================================================================

def save_checkpoint(path: str, params, config: dict):
    """Save model checkpoint.

    Args:
        path: File path to save to
        params: Model parameters (pytree)
        config: Training config dict
    """
    checkpoint = {
        'params': jax.tree_util.tree_map(np.array, params),  # Convert to numpy
        'config': config,
    }
    with open(path, 'wb') as f:
        pickle.dump(checkpoint, f)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(path: str):
    """Load model checkpoint.

    Args:
        path: File path to load from

    Returns:
        (params, config) tuple
    """
    with open(path, 'rb') as f:
        checkpoint = pickle.load(f)
    # Convert numpy arrays back to jax arrays
    params = jax.tree_util.tree_map(jnp.array, checkpoint['params'])
    config = checkpoint['config']
    print(f"Loaded checkpoint from {path}")
    return params, config


# =============================================================================
# Network Architecture
# =============================================================================

class PolicyValueNet(nn.Module):
    """Simple policy-value network for MCTS."""
    action_dim: int
    hidden_dim: int = 64

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.tanh(x)
        x = nn.Dense(self.hidden_dim, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.tanh(x)

        # Policy head
        logits = nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)

        # Value head
        value = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)
        value = jnp.squeeze(value, axis=-1)

        return logits, value


# =============================================================================
# Self-Play Data Structures
# =============================================================================

class SelfplayOutput(NamedTuple):
    """Data collected during self-play."""
    obs: jnp.ndarray           # (max_steps, batch, obs_dim)
    action_weights: jnp.ndarray # (max_steps, batch, num_actions)
    reward: jnp.ndarray        # (max_steps, batch)
    terminated: jnp.ndarray    # (max_steps, batch)
    discount: jnp.ndarray      # (max_steps, batch)
    episode_length: jnp.ndarray # (max_steps, batch) - returned episode length when done


class Sample(NamedTuple):
    """Training sample with computed targets."""
    obs: jnp.ndarray           # (max_steps, batch, obs_dim)
    policy_tgt: jnp.ndarray    # (max_steps, batch, num_actions)
    value_tgt: jnp.ndarray     # (max_steps, batch)
    mask: jnp.ndarray          # (max_steps, batch) - valid value targets


# =============================================================================
# MCTS Components
# =============================================================================

def make_recurrent_fn(env_step, network, gamma=0.99):
    """Create MCTX recurrent function for tree search.

    Args:
        env_step: JAX step function from create_jax_step
        network: Flax neural network module
        gamma: Discount factor

    Returns:
        recurrent_fn compatible with MCTX
    """
    def recurrent_fn(params, rng, action, embedding):
        """MCTX recurrent function - steps the environment."""
        state, obs = embedding

        # Step the environment (obs flows through for correct branching)
        new_state, new_obs, reward, done, _, action_mask = env_step(state, obs, action)

        # Get policy/value for new state
        logits, value = network.apply(params, new_obs)

        # Logit normalization
        logits = logits - jnp.max(logits, axis=-1, keepdims=True)

        # Invalid action masking
        legal_mask = action_mask.astype(jnp.bool_)
        logits = jnp.where(legal_mask, logits, jnp.finfo(logits.dtype).min)

        # Terminal value handling
        value = jnp.where(done > 0.5, 0.0, value)

        # Discount: 0 for terminal, gamma for continuing
        discount = gamma * (1.0 - done)

        recurrent_output = mctx.RecurrentFnOutput(
            reward=reward,
            discount=discount,
            prior_logits=logits,
            value=value,
        )

        return recurrent_output, (new_state, new_obs)

    return recurrent_fn


# =============================================================================
# Auto-Reset Wrapper
# =============================================================================

def make_auto_reset(mdp):
    """Create an auto-resetting step function.

    On termination, automatically resets to initial state.

    Args:
        mdp: MDPSpec from registry

    Returns:
        (initial_state, initial_obs, initial_action_mask, auto_reset_step)
    """
    initial_state, initial_obs, initial_action_mask, env_step = create_jax_step(mdp)

    def auto_reset_step(state, obs, action):
        """Step with auto-reset on termination."""
        new_state, new_obs, reward, done, returned_returns, action_mask = env_step(state, obs, action)

        # The MDP already handles auto-reset internally via reset_f(done, state, config)
        # So we just need to return the new state directly
        return new_state, new_obs, reward, done, returned_returns, action_mask

    return initial_state, initial_obs, initial_action_mask, auto_reset_step


# =============================================================================
# Self-Play
# =============================================================================

def make_selfplay(mdp, network, num_simulations=32, max_steps=100, gamma=0.99):
    """Create self-play function for trajectory collection.

    Args:
        mdp: MDPSpec from registry
        network: Flax neural network module
        num_simulations: MCTS simulations per step
        max_steps: Maximum steps per trajectory
        gamma: Discount factor

    Returns:
        selfplay_fn(params, rng) -> SelfplayOutput
    """
    initial_state, initial_obs, initial_action_mask, env_step = make_auto_reset(mdp)
    recurrent_fn = make_recurrent_fn(env_step, network, gamma)

    def selfplay(params, rng):
        """Generate self-play trajectories.

        Args:
            params: Network parameters
            rng: JAX random key

        Returns:
            SelfplayOutput with trajectory data
        """
        def step_fn(carry, rng_step):
            """Single self-play step."""
            state, obs, action_mask = carry
            rng_search, rng_action = jax.random.split(rng_step)

            # Get root policy/value from network
            logits, value = network.apply(params, obs)

            # Normalize and mask root logits
            logits = logits - jnp.max(logits, axis=-1, keepdims=True)
            legal_mask = action_mask.astype(jnp.bool_)
            logits = jnp.where(legal_mask, logits, jnp.finfo(logits.dtype).min)

            # Create root node - embedding includes (state, obs) for correct branching
            root = mctx.RootFnOutput(
                prior_logits=logits,
                value=value,
                embedding=(state, obs),
            )

            # Run Gumbel MuZero MCTS
            policy_output = mctx.gumbel_muzero_policy(
                params=params,
                rng_key=rng_search,
                root=root,
                recurrent_fn=recurrent_fn,
                num_simulations=num_simulations,
                max_depth=50,
                invalid_actions=~legal_mask,
                qtransform=mctx.qtransform_completed_by_mix_value,
                gumbel_scale=1.0,
            )

            # Sample action from action_weights
            action = jax.random.categorical(rng_action, jnp.log(policy_output.action_weights + 1e-8), axis=-1)

            # Step environment (obs flows through)
            new_state, new_obs, reward, done, _, new_action_mask = env_step(state, obs, action)

            # Compute discount
            discount = gamma * (1.0 - done)

            # Get episode length (only valid when done)
            ep_length = new_state['returned_episode_length']

            # Output for this step
            step_output = SelfplayOutput(
                obs=obs,
                action_weights=policy_output.action_weights,
                reward=reward,
                terminated=done,
                discount=discount,
                episode_length=ep_length,
            )

            return (new_state, new_obs, new_action_mask), step_output

        # Initialize with fresh state
        rng, init_rng = jax.random.split(rng)
        # Use the initial state/obs from make_auto_reset
        state = initial_state
        obs = initial_obs
        action_mask = initial_action_mask

        # Generate trajectory with jax.lax.scan
        rng_steps = jax.random.split(rng, max_steps)
        _, trajectory = jax.lax.scan(step_fn, (state, obs, action_mask), rng_steps)

        return trajectory

    return selfplay


# =============================================================================
# Value Target Computation (Phase 4)
# =============================================================================

def compute_value_targets(data: SelfplayOutput, max_steps: int) -> Sample:
    """Compute TD value targets with backward scan.

    Args:
        data: SelfplayOutput from self-play
        max_steps: Length of trajectory

    Returns:
        Sample with computed value targets and validity mask
    """
    batch_size = data.reward.shape[1]

    # Mask for valid value targets (before first termination from end)
    # If episode truncated, we don't have valid value target
    value_mask = jnp.cumsum(data.terminated[::-1, :], axis=0)[::-1, :] >= 1

    # Compute value target with backward scan
    # v_t = r_t + discount_t * v_{t+1}
    def body_fn(carry, i):
        ix = max_steps - i - 1
        v = data.reward[ix] + data.discount[ix] * carry
        return v, v

    _, value_tgt = jax.lax.scan(
        body_fn,
        jnp.zeros(batch_size),
        jnp.arange(max_steps),
    )
    value_tgt = value_tgt[::-1, :]  # Reverse to get correct order

    return Sample(
        obs=data.obs,
        policy_tgt=data.action_weights,
        value_tgt=value_tgt,
        mask=value_mask.astype(jnp.float32),
    )


# =============================================================================
# Training (Phase 5)
# =============================================================================

def make_loss_fn(network):
    """Create loss function for training.

    Args:
        network: Flax neural network module

    Returns:
        loss_fn(params, samples) -> (loss, metrics)
    """
    def loss_fn(params, samples: Sample):
        """Compute policy and value loss."""
        # Get network outputs
        logits, value = network.apply(params, samples.obs)

        # Policy loss: cross-entropy with MCTS action_weights
        policy_loss = optax.softmax_cross_entropy(logits, samples.policy_tgt)
        policy_loss = jnp.mean(policy_loss)

        # Value loss: L2 with TD returns, masked for truncated episodes
        value_loss = optax.l2_loss(value, samples.value_tgt)
        value_loss = jnp.mean(value_loss * samples.mask)

        # Policy entropy: -sum(p * log(p))
        probs = jax.nn.softmax(logits, axis=-1)
        entropy = -jnp.sum(probs * jnp.log(probs + 1e-8), axis=-1).mean()

        total_loss = policy_loss + value_loss

        metrics = {
            'policy_loss': policy_loss,
            'value_loss': value_loss,
            'total_loss': total_loss,
            'entropy': entropy,
        }

        return total_loss, metrics

    return loss_fn


def make_train_step(network, optimizer):
    """Create training step function.

    Args:
        network: Flax neural network module
        optimizer: Optax optimizer

    Returns:
        train_step(params, opt_state, samples) -> (params, opt_state, metrics)
    """
    loss_fn = make_loss_fn(network)

    @jax.jit
    def train_step(params, opt_state, samples):
        """Single training step."""
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, samples)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, metrics

    return train_step


# =============================================================================
# Evaluation (Phase 6)
# =============================================================================

def make_evaluate(mdp, network, num_simulations=32, max_steps=100, gamma=0.99):
    """Create evaluation function.

    Args:
        mdp: MDPSpec from registry
        network: Flax neural network module
        num_simulations: MCTS simulations per step
        max_steps: Maximum steps per episode
        gamma: Discount factor

    Returns:
        evaluate_fn(params, rng) -> metrics_dict
    """
    initial_state, initial_obs, initial_action_mask, env_step = create_jax_step(mdp)
    recurrent_fn = make_recurrent_fn(env_step, network, gamma)

    def evaluate(params, rng):
        """Evaluate policy without exploration."""
        def step_fn(carry, rng_step):
            state, obs, action_mask = carry

            # Get root policy/value
            logits, value = network.apply(params, obs)
            logits = logits - jnp.max(logits, axis=-1, keepdims=True)
            legal_mask = action_mask.astype(jnp.bool_)
            logits = jnp.where(legal_mask, logits, jnp.finfo(logits.dtype).min)

            # Embedding includes (state, obs) for correct branching
            root = mctx.RootFnOutput(
                prior_logits=logits,
                value=value,
                embedding=(state, obs),
            )

            # Run MCTS (use standard muzero for evaluation, more deterministic)
            policy_output = mctx.muzero_policy(
                params=params,
                rng_key=rng_step,
                root=root,
                recurrent_fn=recurrent_fn,
                num_simulations=num_simulations,
                max_depth=50,
                invalid_actions=~legal_mask,
            )

            # Take argmax action (deterministic)
            action = policy_output.action

            # Step environment (obs flows through)
            new_state, new_obs, reward, done, _, new_action_mask = env_step(state, obs, action)

            # Collect episode stats from LogWrapper (returned_episode_return updated on done)
            returned_return = new_state['returned_episode_return']
            returned_length = new_state['returned_episode_length']

            return (new_state, new_obs, new_action_mask), (done, returned_return, returned_length)

        # Run evaluation
        rng_steps = jax.random.split(rng, max_steps)
        initial_carry = (initial_state, initial_obs, initial_action_mask)

        _, (dones, returns, lengths) = jax.lax.scan(
            step_fn, initial_carry, rng_steps
        )

        # Compute metrics from LogWrapper data
        done_mask = dones > 0.5
        num_episodes = done_mask.sum()
        safe_num_episodes = jnp.maximum(num_episodes, 1)

        avg_return = (returns * done_mask).sum() / safe_num_episodes
        avg_length = (lengths * done_mask).sum() / safe_num_episodes

        return {
            'avg_return': avg_return,
            'avg_length': avg_length,
            'num_episodes': num_episodes,
        }

    return jax.jit(evaluate)


def make_visual_evaluate(mdp, network, num_simulations=32, max_steps=100, gamma=0.99, render_format="gpu"):
    """Create evaluation function with visualization.

    Args:
        mdp: MDPSpec from registry
        network: Flax neural network module
        num_simulations: MCTS simulations per step
        max_steps: Maximum steps per episode
        gamma: Discount factor
        render_format: Renderer format (e.g., "gpu", "ascii")

    Returns:
        (evaluate_fn, renderer, viz_state) tuple
    """
    initial_state, initial_obs, initial_action_mask, env_step = create_jax_step(mdp)
    recurrent_fn = make_recurrent_fn(env_step, network, gamma)

    # Create renderer and visualization state
    renderer = mdp.create_renderer(render_format, tile_size=32, grid_cols=2, title="MCTS Eval")
    viz_state = mdp.init(mdp.config)[0]

    def single_step(params, rng, state, obs, action_mask):
        """Single MCTS step for visualization."""
        # Get root policy/value
        logits, value = network.apply(params, obs)
        logits = logits - jnp.max(logits, axis=-1, keepdims=True)
        legal_mask = action_mask.astype(jnp.bool_)
        logits = jnp.where(legal_mask, logits, jnp.finfo(logits.dtype).min)

        # Embedding includes (state, obs) for correct branching
        root = mctx.RootFnOutput(
            prior_logits=logits,
            value=value,
            embedding=(state, obs),
        )

        # Run MCTS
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
        new_state, new_obs, reward, done, _, new_action_mask = env_step(state, obs, action)

        return new_state, new_obs, new_action_mask, reward, done

    single_step_jit = jax.jit(single_step)

    def evaluate(params, rng, render_delay=0.1):
        """Run visual evaluation with rendering.

        Args:
            params: Network parameters
            rng: Random key
            render_delay: Seconds to wait between frames

        Returns:
            metrics dict
        """
        state = initial_state
        obs = initial_obs
        action_mask = initial_action_mask
        total_rewards = jnp.zeros(obs.shape[0])
        done_flags = jnp.zeros(obs.shape[0])

        for step in range(max_steps):
            if not renderer.is_running():
                break

            # Render current state
            pytree_to_warp_struct(state, viz_state)
            wp.synchronize()
            output = renderer.render(viz_state)
            # ASCII renderer returns string, GPU renderer returns None
            if output is not None:
                print("\033[H\033[J", end="")  # Clear screen
                print(output)
            time.sleep(render_delay)

            # Take step
            rng, step_rng = jax.random.split(rng)
            state, obs, action_mask, reward, done = single_step_jit(params, step_rng, state, obs, action_mask)

            # Update rewards only for non-done envs
            total_rewards = total_rewards + reward * (1.0 - done_flags)
            done_flags = jnp.maximum(done_flags, done)

            # Check if all done
            if done_flags.sum() >= done_flags.shape[0]:
                break

        return {
            'success_rate': float((total_rewards > 0).mean()),
            'avg_reward': float(total_rewards.mean()),
        }

    return evaluate, renderer, viz_state


# =============================================================================
# Main Training Loop
# =============================================================================

def train(
    env_id: str = "gridworld-tmaze-v0",
    num_envs: int = 64,
    num_simulations: int = 32,
    max_steps: int = None,  # Default to env's max_steps
    max_iters: int = 100,
    learning_rate: float = 1e-3,
    gamma: float = 0.99,
    eval_interval: int = 10,
    seed: int = 0,
    save_path: str = None,
    load_path: str = None,
    visualize: str = None,
    eval_envs: int = 4,
    eval_only: bool = False,
):
    """Main training/evaluation loop.

    Modes:
        - Train + eval (default): Train with periodic evaluation
        - Train only: Set eval_interval=0 to skip periodic eval
        - Eval only: Set eval_only=True (requires load_path)

    Args:
        env_id: Environment ID from registry
        num_envs: Number of parallel environments
        num_simulations: MCTS simulations per step
        max_steps: Maximum steps per trajectory (default: env's max_steps)
        max_iters: Number of training iterations
        learning_rate: Adam learning rate
        gamma: Discount factor
        eval_interval: Evaluate every N iterations (0 to disable periodic eval)
        seed: Random seed
        save_path: Path to save final model checkpoint
        load_path: Path to load model checkpoint from
        visualize: Renderer format for visualization (e.g., "gpu", "ascii"). None to disable.
        eval_envs: Number of environments for evaluation/visualization
        eval_only: If True, only run evaluation (requires load_path)
    """
    # Validate eval_only mode
    if eval_only and not load_path:
        raise ValueError("--eval-only requires --load to specify a checkpoint")

    # Initialize
    wp.init()
    rng = jax.random.PRNGKey(seed)

    # Create environment
    mdp = make(env_id, num_envs=num_envs)

    # Use env's max_steps if not specified
    if max_steps is None:
        max_steps = mdp.max_steps if mdp.max_steps else 100

    mode = "Eval" if eval_only else "Train"
    print(f"MCTS {mode}: {env_id}")
    print(f"  num_envs={num_envs}, num_simulations={num_simulations}, max_steps={max_steps}")
    print(f"  max_iters={max_iters}, learning_rate={learning_rate}, gamma={gamma}")
    if load_path:
        print(f"  loading from: {load_path}")
    if save_path:
        print(f"  saving to: {save_path}")
    if visualize:
        print(f"  visualization={visualize} ({eval_envs} envs)")

    num_actions = mdp.action_spec.n
    obs_dim = mdp.obs_type.spec.size

    # Create network
    network = PolicyValueNet(action_dim=num_actions)
    rng, init_rng = jax.random.split(rng)
    dummy_obs = jnp.zeros((num_envs, obs_dim))

    # Load or initialize params
    if load_path:
        params, loaded_config = load_checkpoint(load_path)
        print(f"  loaded config: {loaded_config}")
    else:
        params = network.init(init_rng, dummy_obs)

    # Create optimizer
    optimizer = optax.adam(learning_rate)
    opt_state = optimizer.init(params)

    # Create training functions (skip if eval_only)
    selfplay_jit = None
    train_step = None
    if not eval_only:
        selfplay_fn = make_selfplay(mdp, network, num_simulations, max_steps, gamma)
        selfplay_jit = jax.jit(selfplay_fn)
        train_step = make_train_step(network, optimizer)

    evaluate_fn = make_evaluate(mdp, network, num_simulations, max_steps, gamma)

    # Create visual evaluation if requested
    visual_eval_fn = None
    renderer = None
    if visualize:
        eval_mdp = make(env_id, num_envs=eval_envs)
        visual_eval_fn, renderer, _ = make_visual_evaluate(
            eval_mdp, network, num_simulations, max_steps, gamma, render_format=visualize
        )

    # JIT compile
    print("\nCompiling...")
    if not eval_only:
        t0 = time.time()
        rng, compile_rng = jax.random.split(rng)
        _ = selfplay_jit(params, compile_rng)
        print(f"  Selfplay compilation: {time.time() - t0:.2f}s")

    t0 = time.time()
    rng, eval_rng = jax.random.split(rng)
    _ = evaluate_fn(params, eval_rng)
    print(f"  Evaluate compilation: {time.time() - t0:.2f}s")

    # Training loop (skip if eval_only)
    if not eval_only:
        print(f"\nTraining for {max_iters} iterations...")
        for iteration in range(max_iters):
            # Check if renderer closed
            if renderer and not renderer.is_running():
                print("\nRenderer closed, stopping training.")
                break

            iter_start = time.time()

            # Self-play
            rng, selfplay_rng = jax.random.split(rng)
            data = selfplay_jit(params, selfplay_rng)

            # Compute value targets
            samples = compute_value_targets(data, max_steps)

            # Train on samples (one gradient step per iteration for simplicity)
            # Reshape for training: (max_steps * num_envs, ...)
            flat_samples = jax.tree_util.tree_map(
                lambda x: x.reshape((-1,) + x.shape[2:]) if x.ndim > 2 else x.reshape(-1),
                samples
            )

            params, opt_state, metrics = train_step(params, opt_state, flat_samples)

            iter_time = time.time() - iter_start

            # Compute episode stats from selfplay data
            done_mask = data.terminated > 0.5
            num_episodes = done_mask.sum()
            safe_num_episodes = jnp.maximum(num_episodes, 1)

            # Average return and length of completed episodes
            sp_avg_return = (data.reward * done_mask).sum() / safe_num_episodes
            sp_avg_len = (data.episode_length * done_mask).sum() / safe_num_episodes

            # Logging and evaluation (skip if eval_interval=0)
            if eval_interval > 0 and iteration % eval_interval == 0:
                rng, eval_rng = jax.random.split(rng)
                eval_metrics = evaluate_fn(params, eval_rng)

                print(f"Iter {iteration:4d} | "
                      f"loss: p={metrics['policy_loss']:.3f} v={metrics['value_loss']:.3f} ent={metrics['entropy']:.2f} | "
                      f"eval: r={eval_metrics['avg_return']:.2f} len={eval_metrics['avg_length']:.1f} n={int(eval_metrics['num_episodes'])} | "
                      f"sp: r={sp_avg_return:.2f} len={sp_avg_len:.1f} n={int(num_episodes)} | "
                      f"{iter_time:.1f}s/iter")

                # Visual evaluation if enabled
                if visual_eval_fn and renderer and renderer.is_running():
                    rng, visual_rng = jax.random.split(rng)
                    visual_eval_fn(params, visual_rng, render_delay=0.05)
            elif eval_interval == 0 and iteration % 10 == 0:
                # Minimal logging when eval disabled
                print(f"Iter {iteration:4d} | "
                      f"loss: p={metrics['policy_loss']:.3f} v={metrics['value_loss']:.3f} ent={metrics['entropy']:.2f} | "
                      f"sp: r={sp_avg_return:.2f} len={sp_avg_len:.1f} n={int(num_episodes)} | "
                      f"{iter_time:.1f}s/iter")

        print("\nTraining complete!")

    # Final evaluation
    print("\nEvaluation:")
    rng, eval_rng = jax.random.split(rng)
    eval_metrics = evaluate_fn(params, eval_rng)
    print(f"  return={eval_metrics['avg_return']:.3f} len={eval_metrics['avg_length']:.1f} "
          f"episodes={int(eval_metrics['num_episodes'])}")

    # Visual evaluation (run longer in eval_only mode)
    if visual_eval_fn and renderer and renderer.is_running():
        num_episodes = 10 if eval_only else 1
        for ep in range(num_episodes):
            if not renderer.is_running():
                break
            rng, visual_rng = jax.random.split(rng)
            visual_eval_fn(params, visual_rng, render_delay=0.1 if eval_only else 0.05)

    # Close renderer if open
    if renderer:
        renderer.close()

    # Save final checkpoint
    if save_path:
        config = {
            'env_id': env_id,
            'num_actions': num_actions,
            'obs_dim': obs_dim,
            'num_simulations': num_simulations,
            'max_steps': max_steps,
        }
        save_checkpoint(save_path, params, config)

    return params


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="MCTS Training for Warp MDPs")
    parser.add_argument("--env", type=str, default="gridworld-tmaze-v0",
                        help="Environment ID from registry")
    parser.add_argument("--num-envs", type=int, default=64,
                        help="Number of parallel environments")
    parser.add_argument("--num-simulations", type=int, default=32,
                        help="MCTS simulations per step")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Maximum steps per trajectory (default: env's max_steps)")
    parser.add_argument("--max-iters", type=int, default=100,
                        help="Number of training iterations")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                        help="Adam learning rate")
    parser.add_argument("--gamma", type=float, default=0.99,
                        help="Discount factor")
    parser.add_argument("--eval-interval", type=int, default=10,
                        help="Evaluate every N iterations (0 to disable periodic eval)")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed")
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save final checkpoint (e.g., model.pkl)")
    parser.add_argument("--load", type=str, default=None,
                        help="Path to load checkpoint from")
    parser.add_argument("--eval-only", action="store_true",
                        help="Only run evaluation (requires --load)")
    parser.add_argument("--visualize", type=str, default=None,
                        help="Renderer format for visualization (e.g., 'gpu', 'ascii')")
    parser.add_argument("--eval-envs", type=int, default=4,
                        help="Number of environments for visualization")
    args = parser.parse_args()

    train(
        env_id=args.env,
        num_envs=args.num_envs,
        num_simulations=args.num_simulations,
        max_steps=args.max_steps,
        max_iters=args.max_iters,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        eval_interval=args.eval_interval,
        seed=args.seed,
        save_path=args.save,
        load_path=args.load,
        eval_only=args.eval_only,
        visualize=args.visualize,
        eval_envs=args.eval_envs,
    )

    wp.synchronize()
    jax.clear_caches()
    os._exit(0)
