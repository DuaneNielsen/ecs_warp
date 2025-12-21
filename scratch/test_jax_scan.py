"""Test if we can use jax.scan with Warp MDP step function.

The step function is stateless: step(state, action, ...) -> new_state
This is exactly what jax.scan needs for the carry.

Key insight: Warp state is opaque to JAX. We just pass it through as carry.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import jax
import jax.numpy as jnp
from jax.experimental import io_callback
import warp as wp

wp.init()

# Import gridworld MDP
from envs import gridworld
from core.mdp_core import create_mdp_from_module


def test_basic_scan():
    """Test basic jax.scan over step function."""

    # Create config using the allocate method
    num_worlds = 4
    config = gridworld.Config.allocate(
        num_worlds=num_worlds,
        grid_width=5,
        grid_height=5,
        max_goals=1,
    )

    # Set spawn and goal for each world
    for i in range(num_worlds):
        gridworld.set_spawn(config, i, 0, 0)
        gridworld.add_goal(config, i, 4, 4)
    wp.synchronize()

    # Create MDP
    init_fn, step_fn = create_mdp_from_module(gridworld)

    # Allocate output buffers
    obs_buf = gridworld.Obs.allocate(config)
    action_mask = gridworld.ActionMask.allocate(config)
    reward_buf = wp.zeros(num_worlds, dtype=wp.float32)
    done_buf = wp.zeros(num_worlds, dtype=wp.int32)

    # Initialize
    state = init_fn(config)
    gridworld.obs(state, obs_buf, config)
    wp.synchronize()

    print("Initial state:")
    print(f"  pos: ({obs_buf.x.numpy()}, {obs_buf.y.numpy()})")

    # Define scan body - this wraps the Warp step
    def scan_step(carry, action):
        """Single step for jax.scan.

        carry: Warp state (opaque to JAX)
        action: JAX array of actions

        Returns: (new_state, outputs)
        """
        state = carry

        # Convert JAX action to Warp
        action_wp = wp.from_dlpack(action.astype(jnp.int32))

        # Step the MDP
        new_state = step_fn(
            state, action_wp, config,
            obs_buf, action_mask, reward_buf, done_buf, None
        )
        wp.synchronize()

        # Get outputs as JAX arrays
        obs_x = jnp.from_dlpack(obs_buf.x)
        obs_y = jnp.from_dlpack(obs_buf.y)
        reward = jnp.from_dlpack(reward_buf)
        done = jnp.from_dlpack(done_buf)

        outputs = {
            'obs_x': obs_x,
            'obs_y': obs_y,
            'reward': reward,
            'done': done,
        }

        return new_state, outputs

    # Create sequence of actions (move right 4 times, then down 4 times)
    # Action: 0=up, 1=down, 2=left, 3=right
    num_steps = 8
    actions = jnp.array([
        [3, 3, 3, 3],  # step 0: all right
        [3, 3, 3, 3],  # step 1: all right
        [3, 3, 3, 3],  # step 2: all right
        [3, 3, 3, 3],  # step 3: all right
        [1, 1, 1, 1],  # step 4: all down
        [1, 1, 1, 1],  # step 5: all down
        [1, 1, 1, 1],  # step 6: all down
        [1, 1, 1, 1],  # step 7: all down
    ], dtype=jnp.int32)

    print(f"\nRunning {num_steps} steps with jax.lax.scan...")

    # Try to use jax.lax.scan
    try:
        final_state, outputs = jax.lax.scan(scan_step, state, actions)

        print("\nScan succeeded!")
        print(f"Output shapes:")
        for k, v in outputs.items():
            print(f"  {k}: {v.shape}")

        print(f"\nTrajectory (obs_x, obs_y):")
        for t in range(num_steps):
            print(f"  step {t}: ({outputs['obs_x'][t]}, {outputs['obs_y'][t]}) "
                  f"r={outputs['reward'][t]} done={outputs['done'][t]}")

    except Exception as e:
        print(f"\nScan failed: {type(e).__name__}: {e}")

        # Fall back to manual loop for comparison
        print("\nFalling back to manual loop...")
        all_outputs = []
        current_state = state

        for t in range(num_steps):
            current_state, step_outputs = scan_step(current_state, actions[t])
            all_outputs.append(step_outputs)
            print(f"  step {t}: ({step_outputs['obs_x']}, {step_outputs['obs_y']}) "
                  f"r={step_outputs['reward']} done={step_outputs['done']}")


def test_token_scan():
    """Test jax.scan using token pattern - Warp state maintained externally."""
    print("\n" + "="*60)
    print("Test 2: Token-based scan (state maintained in closure)")
    print("="*60)

    # Create config
    num_worlds = 4
    config = gridworld.Config.allocate(
        num_worlds=num_worlds,
        grid_width=5,
        grid_height=5,
        max_goals=1,
    )

    for i in range(num_worlds):
        gridworld.set_spawn(config, i, 0, 0)
        gridworld.add_goal(config, i, 4, 4)
    wp.synchronize()

    # Create MDP
    init_fn, step_fn = create_mdp_from_module(gridworld)

    # Allocate output buffers
    obs_buf = gridworld.Obs.allocate(config)
    action_mask = gridworld.ActionMask.allocate(config)
    reward_buf = wp.zeros(num_worlds, dtype=wp.float32)
    done_buf = wp.zeros(num_worlds, dtype=wp.int32)

    # Initialize - state is held externally
    warp_state = [init_fn(config)]  # mutable container

    def token_step(token, action):
        """Scan step using token. Actual state maintained in closure."""
        # Convert JAX action to Warp
        action_wp = wp.from_dlpack(action.astype(jnp.int32))

        # Step using external state
        warp_state[0] = step_fn(
            warp_state[0], action_wp, config,
            obs_buf, action_mask, reward_buf, done_buf, None
        )
        wp.synchronize()

        # Get outputs
        obs_x = jnp.from_dlpack(obs_buf.x)
        obs_y = jnp.from_dlpack(obs_buf.y)
        reward = jnp.from_dlpack(reward_buf)
        done = jnp.from_dlpack(done_buf)

        outputs = {
            'obs_x': obs_x,
            'obs_y': obs_y,
            'reward': reward,
            'done': done,
        }

        return token + 1, outputs  # carry is just a counter

    # Actions
    num_steps = 8
    actions = jnp.array([
        [3, 3, 3, 3],  # right
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [1, 1, 1, 1],  # down
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
    ], dtype=jnp.int32)

    print("\nTrying jax.lax.scan with token carry...")

    try:
        token = jnp.array(0)
        final_token, outputs = jax.lax.scan(token_step, token, actions)

        print(f"\nScan succeeded! Final token: {final_token}")
        print(f"Output shapes:")
        for k, v in outputs.items():
            print(f"  {k}: {v.shape}")

    except Exception as e:
        print(f"\nScan failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_fori_loop():
    """Test using jax.lax.fori_loop with io_callback."""
    print("\n" + "="*60)
    print("Test 3: Using jax.lax.fori_loop with io_callback")
    print("="*60)

    # Create config
    num_worlds = 4
    num_steps = 8
    config = gridworld.Config.allocate(
        num_worlds=num_worlds,
        grid_width=5,
        grid_height=5,
        max_goals=1,
    )

    for i in range(num_worlds):
        gridworld.set_spawn(config, i, 0, 0)
        gridworld.add_goal(config, i, 4, 4)
    wp.synchronize()

    # Create MDP
    init_fn, step_fn = create_mdp_from_module(gridworld)

    # Allocate output buffers
    obs_buf = gridworld.Obs.allocate(config)
    action_mask = gridworld.ActionMask.allocate(config)
    reward_buf = wp.zeros(num_worlds, dtype=wp.float32)
    done_buf = wp.zeros(num_worlds, dtype=wp.int32)

    # State container and trajectory storage
    warp_state = [init_fn(config)]

    # Pre-allocated action buffer on GPU
    action_buf = wp.zeros(num_worlds, dtype=wp.int32)

    # Actions array (will be indexed by step)
    actions = jnp.array([
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
    ], dtype=jnp.int32)

    def warp_step_impl(step_idx):
        """Execute one Warp step (called via callback)."""
        # Get action for this step and copy to GPU
        action = actions[step_idx]
        action_wp = wp.from_dlpack(action)
        wp.copy(action_buf, action_wp)

        # Step the MDP
        warp_state[0] = step_fn(
            warp_state[0], action_buf, config,
            obs_buf, action_mask, reward_buf, done_buf, None
        )
        wp.synchronize()

        # Return observations
        obs_x = jnp.from_dlpack(obs_buf.x)
        obs_y = jnp.from_dlpack(obs_buf.y)
        reward = jnp.from_dlpack(reward_buf)
        done = jnp.from_dlpack(done_buf)

        return obs_x, obs_y, reward, done

    def fori_body(i, carry):
        """Body of fori_loop - uses io_callback to call Warp."""
        trajectory = carry

        # Use io_callback (ordered, allows side effects)
        result_shape = (
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.int32),
        )
        obs_x, obs_y, reward, done = io_callback(
            warp_step_impl, result_shape, i, ordered=True
        )

        # Store in trajectory
        trajectory = trajectory.at[i, 0, :].set(obs_x)
        trajectory = trajectory.at[i, 1, :].set(obs_y)
        trajectory = trajectory.at[i, 2, :].set(reward)
        trajectory = trajectory.at[i, 3, :].set(done.astype(jnp.float32))

        return trajectory

    print("\nTrying jax.lax.fori_loop with io_callback...")

    try:
        # Pre-allocate trajectory: (num_steps, 4, num_worlds)
        # 4 = obs_x, obs_y, reward, done
        trajectory = jnp.zeros((num_steps, 4, num_worlds), dtype=jnp.float32)

        final_trajectory = jax.lax.fori_loop(0, num_steps, fori_body, trajectory)

        print(f"\nfori_loop succeeded!")
        print(f"\nTrajectory:")
        for t in range(num_steps):
            obs_x = final_trajectory[t, 0]
            obs_y = final_trajectory[t, 1]
            reward = final_trajectory[t, 2]
            done = final_trajectory[t, 3]
            print(f"  step {t}: ({obs_x}, {obs_y}) r={reward} done={done}")

    except Exception as e:
        print(f"\nfori_loop failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_scan_with_callback():
    """Test jax.lax.scan with io_callback - the practical pattern for RL."""
    print("\n" + "="*60)
    print("Test 4: jax.lax.scan with io_callback (RL pattern)")
    print("="*60)

    num_worlds = 4
    num_steps = 8
    config = gridworld.Config.allocate(
        num_worlds=num_worlds,
        grid_width=5,
        grid_height=5,
        max_goals=1,
    )

    for i in range(num_worlds):
        gridworld.set_spawn(config, i, 0, 0)
        gridworld.add_goal(config, i, 4, 4)
    wp.synchronize()

    init_fn, step_fn = create_mdp_from_module(gridworld)

    obs_buf = gridworld.Obs.allocate(config)
    action_mask = gridworld.ActionMask.allocate(config)
    reward_buf = wp.zeros(num_worlds, dtype=wp.float32)
    done_buf = wp.zeros(num_worlds, dtype=wp.int32)

    warp_state = [init_fn(config)]
    action_buf = wp.zeros(num_worlds, dtype=wp.int32)

    def warp_step_impl(action):
        """Execute Warp step with action array."""
        # Copy action to GPU (action comes from callback as numpy)
        import numpy as np
        action_np = np.asarray(action).astype(np.int32)
        action_wp = wp.array(action_np, dtype=wp.int32)
        wp.copy(action_buf, action_wp)

        warp_state[0] = step_fn(
            warp_state[0], action_buf, config,
            obs_buf, action_mask, reward_buf, done_buf, None
        )
        wp.synchronize()

        obs_x = jnp.from_dlpack(obs_buf.x)
        obs_y = jnp.from_dlpack(obs_buf.y)
        reward = jnp.from_dlpack(reward_buf)
        done = jnp.from_dlpack(done_buf)

        return obs_x, obs_y, reward, done

    def scan_step(carry, action):
        """Scan body - carry is dummy, action comes from scan input."""
        result_shape = (
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.int32),
        )
        obs_x, obs_y, reward, done = io_callback(
            warp_step_impl, result_shape, action, ordered=True
        )

        outputs = jnp.stack([obs_x, obs_y, reward, done.astype(jnp.float32)])
        return carry, outputs

    actions = jnp.array([
        [3, 3, 3, 3],  # right x4
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [3, 3, 3, 3],
        [1, 1, 1, 1],  # down x4
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
    ], dtype=jnp.int32)

    print("\nTrying jax.lax.scan with io_callback...")

    try:
        dummy_carry = jnp.array(0)
        _, outputs = jax.lax.scan(scan_step, dummy_carry, actions)

        print(f"\nScan succeeded! Output shape: {outputs.shape}")
        print(f"\nTrajectory:")
        for t in range(num_steps):
            print(f"  step {t}: pos=({outputs[t,0]}, {outputs[t,1]}) "
                  f"r={outputs[t,2]} done={outputs[t,3]}")

    except Exception as e:
        print(f"\nScan failed: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def test_state_mutability():
    """Test if state is properly updated through io_callback + scan."""
    print("\n" + "="*60)
    print("Test 5: State mutability check with ASCII rendering")
    print("="*60)

    num_worlds = 1  # Single world for clarity
    num_steps = 6
    config = gridworld.Config.allocate(
        num_worlds=num_worlds,
        grid_width=5,
        grid_height=5,
        max_goals=1,
    )

    gridworld.set_spawn(config, 0, 0, 0)
    gridworld.add_goal(config, 0, 4, 4)
    wp.synchronize()

    init_fn, step_fn = create_mdp_from_module(gridworld)

    obs_buf = gridworld.Obs.allocate(config)
    action_mask = gridworld.ActionMask.allocate(config)
    reward_buf = wp.zeros(num_worlds, dtype=wp.float32)
    done_buf = wp.zeros(num_worlds, dtype=wp.int32)

    warp_state = [init_fn(config)]
    action_buf = wp.zeros(num_worlds, dtype=wp.int32)

    # Get initial obs
    gridworld.obs(warp_state[0], obs_buf, config)
    wp.synchronize()

    print("\nInitial state:")
    print(gridworld.render(warp_state[0], config, 0))
    print(f"  obs: x={obs_buf.x.numpy()[0]:.2f}, y={obs_buf.y.numpy()[0]:.2f}")

    def warp_step_impl(action):
        """Execute Warp step."""
        import numpy as np
        action_np = np.asarray(action).astype(np.int32)
        wp.copy(action_buf, wp.array(action_np, dtype=wp.int32))

        warp_state[0] = step_fn(
            warp_state[0], action_buf, config,
            obs_buf, action_mask, reward_buf, done_buf, None
        )
        wp.synchronize()

        obs_x = jnp.from_dlpack(obs_buf.x)
        obs_y = jnp.from_dlpack(obs_buf.y)
        obs = jnp.stack([obs_x, obs_y], axis=-1)
        reward = jnp.from_dlpack(reward_buf)
        done = jnp.from_dlpack(done_buf).astype(jnp.float32)

        return obs, reward, done

    def env_step(action):
        result_shape = (
            jax.ShapeDtypeStruct((num_worlds, 2), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
            jax.ShapeDtypeStruct((num_worlds,), jnp.float32),
        )
        return io_callback(warp_step_impl, result_shape, action, ordered=True)

    # Actions: right, right, right, right, up, up (should reach goal at 4,4)
    # Action: 0=up, 1=down, 2=left, 3=right
    actions = jnp.array([
        [3],  # right
        [3],  # right
        [3],  # right
        [3],  # right -> now at (4,0)
        [0],  # up
        [0],  # up -> at (4,2)
    ], dtype=jnp.int32)

    print("\n--- Running with Python loop (baseline) ---")
    warp_state[0] = init_fn(config)  # Reset
    for t in range(num_steps):
        obs, reward, done = env_step(actions[t])
        print(f"\nStep {t+1}: action={['up','down','left','right'][actions[t,0]]}")
        print(gridworld.render(warp_state[0], config, 0))
        print(f"  obs={obs[0]}, reward={reward[0]:.1f}, done={done[0]:.0f}")

    print("\n--- Running with jax.lax.scan ---")
    warp_state[0] = init_fn(config)  # Reset

    def scan_step(carry, action):
        obs, reward, done = env_step(action)
        return None, {"obs": obs, "reward": reward, "done": done}

    _, trajectory = jax.lax.scan(scan_step, None, actions)

    print("\nTrajectory from scan:")
    for t in range(num_steps):
        print(f"  Step {t+1}: obs={trajectory['obs'][t,0]}, "
              f"reward={trajectory['reward'][t,0]:.1f}, done={trajectory['done'][t,0]:.0f}")

    print("\nFinal state after scan:")
    print(gridworld.render(warp_state[0], config, 0))


if __name__ == "__main__":
    test_state_mutability()
