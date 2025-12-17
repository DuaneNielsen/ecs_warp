"""
Vectorized MDP design pattern for RL using NVIDIA Warp.

Uses wp.struct with wp.array fields for:
- SoA memory layout (optimal GPU performance)
- Namespace access in kernels (state.position[i])
- Single parameter passing (state: State)

Terminal signal enum:
- 0 = NOT_TERMINATED (episode continues)
- 1 = TERMINATED (goal reached or terminal state)
- 2 = TRUNCATED (max episode length exceeded)

TODO: Add multi-dimensional array example. Currently all fields are scalars per world.
      Need to handle cases like N obstacles per world, variable-length entity lists,
      or 2D grid states. Consider: wp.array2d, nested indexing patterns, and how
      reset handles per-world variable-size data.
      See: scratch/archetypes_and_entity_pooling.md for entity spawn/despawn patterns.

TODO: Add wrapper functions. Currently reset is built into the step loop, but we need
      composable wrappers for:
      - Frameskip (repeat action N times, accumulate reward)
      - Trajectory truncation (max steps independent of environment termination)
      - Observation stacking (last N frames)
      - Reward shaping/normalization

TODO: Consider ECS design patterns. Currently reset takes the entire State, but for ECS
      we want systems that operate on substates (e.g., physics system only needs position
      and velocity). Questions:
      - Can we compose multiple wp.structs or have systems take partial views?

TODO: wp.ScopedCapture / CUDA Graphs benchmarked (see benchmark_graphs.py):
      - At 1M worlds: Graphs 4.75x faster than separate launches (Python overhead dominated)
      - At 10M worlds: Graphs provide NO benefit (memory bandwidth dominated)
      - Fused kernel always wins at scale due to single memory pass vs N passes
      - Conclusion: Graphs help small workloads, but can't fix memory bandwidth problem

TODO: Investigate kernel fusion via wp.Tape + NVRTC. Tape already traces kernel launches
      for autodiff and knows input/output dependencies. Could potentially:
      - Analyze recorded kernel sequence and data dependencies
      - Generate fused CUDA source combining multiple kernels
      - Compile at runtime with NVRTC (which Warp already uses)
      - Replace N kernel launches with 1 fused kernel
      This would give ECS-style code organization with fused-kernel performance.
      See: tape.visualize() for existing dependency graph infrastructure.
"""

import warp as wp
from enum import IntEnum


class TerminalSignal(IntEnum):
    NOT_TERMINATED = 0
    TERMINATED = 1
    TRUNCATED = 2


# =============================================================================
# Gridworld MDP: Struct declarations
# =============================================================================

@wp.struct
class State:
    position: wp.array(dtype=wp.int32)
    episode_length: wp.array(dtype=wp.int32)

    @staticmethod
    def create(num_worlds: int) -> 'State':
        state = State()
        state.position = wp.zeros(num_worlds, dtype=wp.int32)
        state.episode_length = wp.zeros(num_worlds, dtype=wp.int32)
        return state


@wp.struct
class Obs:
    position: wp.array(dtype=wp.float32)

    @staticmethod
    def create(num_worlds: int) -> 'Obs':
        obs = Obs()
        obs.position = wp.zeros(num_worlds, dtype=wp.float32)
        return obs


@wp.struct
class Info:
    final_episode_length: wp.array(dtype=wp.int32)
    terminal_position: wp.array(dtype=wp.int32)

    @staticmethod
    def create(num_worlds: int) -> 'Info':
        info = Info()
        info.final_episode_length = wp.zeros(num_worlds, dtype=wp.int32)
        info.terminal_position = wp.zeros(num_worlds, dtype=wp.int32)
        return info


# =============================================================================
# Gridworld MDP: Kernels
# =============================================================================

@wp.kernel
def reset_kernel(terminated: wp.array(dtype=wp.int32), state: State):
    i = wp.tid()
    if terminated[i] != 0:
        state.position[i] = 2
        state.episode_length[i] = 0


@wp.kernel
def obs_kernel(state: State, obs: Obs):
    i = wp.tid()
    obs.position[i] = wp.float32(state.position[i]) / 4.0


@wp.kernel
def transition_kernel(action: wp.array(dtype=wp.int32), state: State):
    i = wp.tid()
    pos = state.position[i]
    if action[i] == 0:
        pos = pos - 1
    else:
        pos = pos + 1
    # Clamp to [0, 4]
    if pos < 0:
        pos = 0
    if pos > 4:
        pos = 4
    state.position[i] = pos
    state.episode_length[i] = state.episode_length[i] + 1


@wp.kernel
def reward_kernel(state: State, reward: wp.array(dtype=wp.float32)):
    i = wp.tid()
    if state.position[i] == 4:
        reward[i] = 1.0
    else:
        reward[i] = 0.0


@wp.kernel
def terminated_kernel(
    state: State,
    max_episode_length: int,
    terminated: wp.array(dtype=wp.int32),
):
    i = wp.tid()
    if state.position[i] == 4:
        terminated[i] = 1  # TERMINATED
    elif state.episode_length[i] >= max_episode_length:
        terminated[i] = 2  # TRUNCATED
    else:
        terminated[i] = 0  # NOT_TERMINATED


@wp.kernel
def info_clear_kernel(info: Info):
    i = wp.tid()
    info.final_episode_length[i] = 0
    info.terminal_position[i] = -1


@wp.kernel
def info_capture_kernel(terminated: wp.array(dtype=wp.int32), state: State, info: Info):
    i = wp.tid()
    if terminated[i] != 0:
        info.final_episode_length[i] = state.episode_length[i]
        info.terminal_position[i] = state.position[i]


# =============================================================================
# Gridworld MDP: Pure functions
# =============================================================================

def dim(state: State) -> int:
    return state.position.shape[0]


def reset(state: State, terminated: wp.array) -> State:
    wp.launch(reset_kernel, dim=dim(state), inputs=[terminated, state])
    return state


def obs(state: State, obs: Obs) -> Obs:
    wp.launch(obs_kernel, dim=dim(state), inputs=[state, obs])
    return obs


def transition(state: State, action: wp.array) -> State:
    wp.launch(transition_kernel, dim=dim(state), inputs=[action, state])
    return state


def reward(state: State, reward: wp.array) -> wp.array:
    wp.launch(reward_kernel, dim=dim(state), inputs=[state, reward])
    return reward


def terminated(state: State, max_episode_length: int, terminated: wp.array) -> wp.array:
    wp.launch(terminated_kernel, dim=dim(state), inputs=[state, max_episode_length, terminated])
    return terminated


def info_clear(info: Info) -> Info:
    n = info.final_episode_length.shape[0]
    wp.launch(info_clear_kernel, dim=n, inputs=[info])
    return info


def info_capture(state: State, info: Info, term: wp.array) -> Info:
    wp.launch(info_capture_kernel, dim=dim(state), inputs=[term, state, info])
    return info


# =============================================================================
# Demo
# =============================================================================

if __name__ == "__main__":
    wp.init()

    num_worlds = 8
    max_ep_len = 5

    print(f"Vectorized MDP: 1x5 Gridworld with {num_worlds} parallel worlds")
    print("=" * 60)

    # Allocate once
    state = State.create(num_worlds)
    obs_buf = Obs.create(num_worlds)
    info_buf = Info.create(num_worlds)
    reward_buf = wp.zeros(num_worlds, dtype=wp.float32)
    term_buf = wp.zeros(num_worlds, dtype=wp.int32)

    # Initialize (reset all)
    term_buf.fill_(1)
    reset(state, term_buf)
    obs(state, obs_buf)
    print(f"Initial state.position: {state.position.numpy()}")

    # Take some steps (alternating left/right)
    for t in range(6):
        action = wp.array([t % 2] * num_worlds, dtype=wp.int32)
        transition(state, action)
        obs(state, obs_buf)
        reward(state, reward_buf)
        print(f"Step {t+1}: action={action.numpy()[0]}, "
              f"pos={state.position.numpy()}, "
              f"obs={obs_buf.position.numpy()}, reward={reward_buf.numpy()}")

    print("\n" + "=" * 60)
    print("Testing goal-reaching (terminated=1):")

    # Reset and move right repeatedly to reach goal
    term_buf.fill_(1)
    reset(state, term_buf)
    right_action = wp.array([1] * num_worlds, dtype=wp.int32)

    for t in range(4):
        transition(state, right_action)
        info_clear(info_buf)
        terminated(state, max_ep_len, term_buf)
        info_capture(state, info_buf, term_buf)
        reset(state, term_buf)

        print(f"Step {t+1}: pos={state.position.numpy()}, "
              f"ep_len={state.episode_length.numpy()}, "
              f"term={term_buf.numpy()}, "
              f"final_ep_len={info_buf.final_episode_length.numpy()}")

    print("\n" + "=" * 60)
    print("Testing truncation (terminated=2, max_episode_length=5):")

    # Reset and oscillate to trigger truncation
    term_buf.fill_(1)
    reset(state, term_buf)

    for t in range(8):
        action = wp.array([t % 2] * num_worlds, dtype=wp.int32)
        transition(state, action)
        info_clear(info_buf)
        terminated(state, max_ep_len, term_buf)
        info_capture(state, info_buf, term_buf)
        reset(state, term_buf)

        term_str = ["RUN", "TERM", "TRUNC"][term_buf.numpy()[0]]
        print(f"Step {t+1}: pos={state.position.numpy()}, "
              f"ep_len={state.episode_length.numpy()}, "
              f"term={term_str}, "
              f"final_ep_len={info_buf.final_episode_length.numpy()}")
