"""
RL Environment wrapper for World.

Enforces POMDP contract with auto-reset for vectorized environments.
Uses DLPack for zero-copy array export to JAX/PyTorch/NumPy.

Key Design:
    - Vectorized: Multiple parallel worlds share mega-state arrays
    - Auto-reset: Done worlds reset automatically within step()
    - S A S' preserved: Terminal observations captured before auto-reset
    - Zero-copy: GPU arrays exported via DLPack protocol

Auto-Reset Pattern:
    The step() method implements auto-reset to preserve S A S' triples:

    1. Execute physics:  S  →  S'  (via world.step)
    2. Compute done:     Which worlds terminated?
    3. Compute reward:   R for this transition
    4. Capture terminal: Save S' for done worlds (this is the "S'" in S A S')
    5. Auto-reset:       Reset done worlds to initial state S0
    6. Return:           obs=S0 for reset worlds, S' for ongoing
                         info["terminal_observation"]=S' (before reset)

    This ensures:
    - The RL algorithm gets proper (S, A, S', R, done) tuples
    - S' is the terminal state (captured before reset)
    - Returned obs is the initial state for reset worlds

Example:
    class BallsEnv(Environment):
        def __init__(self, world, render=False):
            spec = ObservationSpec(
                components={
                    "ball_vel_x": ("ball", "vel_x"),
                    "ball_vel_y": ("ball", "vel_y"),
                },
            )
            super().__init__(world, spec, render=render)

        def reset(self, world_mask=None) -> Observation:
            self.world.reset(world_mask)
            return self._gather_observation()

        def step(self, actions) -> StepResult:
            # 1. Execute physics
            self.world.step(self.dt, actions)

            # 2-3. Compute done and reward
            done = self._compute_done()
            reward = self._compute_reward()

            # 4-6. Auto-reset with S A S' preservation (handled by base)
            return self._auto_reset_step(done, reward)

        def _compute_done(self) -> wp.array:
            # Return per-world done flags
            ...

        def _compute_reward(self) -> wp.array:
            # Return per-world rewards
            ...
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple, TYPE_CHECKING
import time as time_module

import warp as wp

if TYPE_CHECKING:
    from .world import World
    from renderer import OpenGLRenderer


@dataclass
class ObservationSpec:
    """
    Defines observable state from the world.

    Maps observation names to archetype components or resources.

    Args:
        components: Dict mapping name -> (archetype_name, component_name)
        resources: Dict mapping name -> resource_name (must be wp.array)

    Example:
        spec = ObservationSpec(
            components={
                "velocity_x": ("ball", "vel_x"),
                "velocity_y": ("ball", "vel_y"),
            },
            resources={
                "world_bounds": "bounds_array",
            }
        )
    """
    components: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    resources: Dict[str, str] = field(default_factory=dict)


@dataclass
class Observation:
    """
    Zero-copy observation container using DLPack.

    Arrays remain on GPU and are exported via the DLPack protocol.
    Compatible with JAX, PyTorch, NumPy, CuPy, and other DLPack consumers.

    Usage:
        obs = env.reset()

        # Direct DLPack export
        dlpack_capsule = obs.to_dlpack("velocity_x")

        # Convert all to JAX (zero-copy)
        jax_obs = obs.to_jax()

        # Convert all to PyTorch (zero-copy)
        torch_obs = obs.to_torch()

        # Access raw warp arrays
        vel_x = obs["velocity_x"]
    """
    arrays: Dict[str, wp.array]

    def __getitem__(self, name: str) -> wp.array:
        """Access raw warp array by name."""
        return self.arrays[name]

    def __contains__(self, name: str) -> bool:
        """Check if observation contains a named array."""
        return name in self.arrays

    def keys(self):
        """Return observation names."""
        return self.arrays.keys()

    def to_dlpack(self, name: str) -> Any:
        """Export single array via DLPack (zero-copy)."""
        return self.arrays[name].__dlpack__()

    def to_dlpack_all(self) -> Dict[str, Any]:
        """Export all arrays as DLPack capsules (zero-copy)."""
        return {k: v.__dlpack__() for k, v in self.arrays.items()}

    def to_jax(self) -> Dict[str, Any]:
        """Export all arrays to JAX DeviceArrays (zero-copy)."""
        import jax.dlpack
        return {k: jax.dlpack.from_dlpack(v) for k, v in self.arrays.items()}

    def to_torch(self) -> Dict[str, Any]:
        """Export all arrays to PyTorch tensors (zero-copy)."""
        import torch.utils.dlpack
        return {k: torch.utils.dlpack.from_dlpack(v) for k, v in self.arrays.items()}

    def to_numpy(self) -> Dict[str, Any]:
        """Export all arrays to NumPy (copies from GPU to CPU)."""
        return {k: v.numpy() for k, v in self.arrays.items()}

    def copy(self) -> "Observation":
        """Create a deep copy of the observation (for terminal state capture)."""
        copied = {}
        for k, v in self.arrays.items():
            new_arr = wp.empty_like(v)
            wp.copy(new_arr, v)
            copied[k] = new_arr
        return Observation(arrays=copied)


@dataclass
class StepResult:
    """
    Result from Environment.step() with auto-reset support.

    Contains:
        observation: Current state (initial state for reset worlds, S' for ongoing)
        reward: Per-world rewards for the transition
        done: Per-world termination flags
        info: Additional info including terminal_observation

    The terminal_observation in info contains S' (state before auto-reset)
    for done worlds. This preserves S A S' triples for RL training:
        - S = observation before step (caller maintains this)
        - A = action passed to step
        - S' = info["terminal_observation"] for done worlds

    Usage:
        result = env.step(actions)

        # Standard RL loop access
        obs = result.observation
        reward = result.reward
        done = result.done

        # For done worlds, get the terminal observation (S')
        if result.has_terminal:
            terminal_obs = result.terminal_observation
    """
    observation: Observation
    reward: wp.array
    done: wp.array
    info: Dict[str, Any] = field(default_factory=dict)

    @property
    def has_terminal(self) -> bool:
        """Check if any worlds terminated this step."""
        return "terminal_observation" in self.info

    @property
    def terminal_observation(self) -> Optional[Observation]:
        """Get terminal observation (S' before reset) if any worlds terminated."""
        return self.info.get("terminal_observation")


class Environment(ABC):
    """
    Abstract RL environment wrapping an ECS World.

    Implements auto-reset for vectorized environments where multiple worlds
    may terminate at different times but share a single mega-state.

    Auto-Reset Pattern:
        step() implements auto-reset to preserve S A S' triples:

        1. Subclass calls world.step() to advance physics: S → S'
        2. Subclass computes done mask and reward
        3. Subclass calls _auto_reset_step(done, reward) which:
           - Captures terminal observation S' (before reset)
           - Auto-resets done worlds via world.reset(done)
           - Returns StepResult with terminal_observation in info

        This ensures RL algorithms get proper (S, A, S', R, done) tuples
        where S' is the terminal state (before reset).

    Subclasses must implement:
        - reset(): Reset world state and return initial observation
        - step(): Advance simulation and return StepResult

    For rendering support, subclasses should also implement:
        - _setup_renderer(): Create and configure the renderer
        - _get_transforms(): Return the transforms array for rendering
    """

    def __init__(
        self,
        world: "World",
        observation_spec: ObservationSpec,
        dt: float = 1.0 / 60.0,
        render: bool = False,
    ):
        """
        Initialize the environment.

        Args:
            world: World instance (must be fully initialized)
            observation_spec: Specification of observable state
            dt: Simulation timestep for step()
            render: If True, create a render window
        """
        self.world = world
        self.observation_spec = observation_spec
        self.dt = dt
        self.render_enabled = render
        self._validate_spec()

        # Rendering state
        self._renderer: Optional["OpenGLRenderer"] = None
        self._render_time: float = 0.0
        self._last_frame_time: float = time_module.perf_counter()

        # Setup renderer if enabled
        if self.render_enabled:
            self._renderer = self._setup_renderer()
            if self._renderer is None:
                raise NotImplementedError(
                    f"{self.__class__.__name__} has render=True but _setup_renderer() "
                    "returned None. Implement _setup_renderer() to enable rendering."
                )

    def _validate_spec(self) -> None:
        """Ensure all specified components and resources exist."""
        # Validate archetype components
        for name, (archetype, component) in self.observation_spec.components.items():
            try:
                storage = self.world.get_archetype(archetype)
            except KeyError:
                raise ValueError(
                    f"Observation '{name}': archetype '{archetype}' not found"
                )
            if component not in storage:
                raise ValueError(
                    f"Observation '{name}': component '{component}' not in archetype '{archetype}'"
                )

        # Validate resources
        for name, resource_name in self.observation_spec.resources.items():
            if not self.world.has_resource(resource_name):
                raise ValueError(
                    f"Observation '{name}': resource '{resource_name}' not found"
                )

    def _gather_observation(self) -> Observation:
        """
        Gather observation arrays from world state.

        Returns zero-copy references to GPU arrays.
        """
        arrays: Dict[str, wp.array] = {}

        # Gather from archetypes
        for name, (archetype, component) in self.observation_spec.components.items():
            storage = self.world.get_archetype(archetype)
            arrays[name] = storage[component]

        # Gather from resources (must be wp.array)
        for name, resource_name in self.observation_spec.resources.items():
            arrays[name] = self.world.get_resource(resource_name)

        return Observation(arrays=arrays)

    @property
    def num_worlds(self) -> int:
        """Number of parallel environments."""
        return self.world.num_worlds

    @property
    def device(self) -> str:
        """Device where simulation runs."""
        return self.world.device

    @property
    def render_width(self) -> int:
        """Width of the render viewport in pixels."""
        return self._renderer.width if self._renderer else 0

    @property
    def render_height(self) -> int:
        """Height of the render viewport in pixels."""
        return self._renderer.height if self._renderer else 0

    @property
    def renderer(self) -> Optional["OpenGLRenderer"]:
        """Access the renderer (None if render=False)."""
        return self._renderer

    @abstractmethod
    def reset(self, world_mask: Optional[wp.array] = None) -> Observation:
        """
        Reset environments and return initial observation.

        Args:
            world_mask: Boolean mask of shape (num_worlds,).
                        True = reset that world. None = reset all.

        Returns:
            Initial observation after reset
        """
        pass

    @abstractmethod
    def step(self, actions: wp.array) -> StepResult:
        """
        Step simulation with auto-reset for done worlds.

        Subclass implementation should:
            1. Execute physics: self.world.step(dt, actions)
            2. Compute done mask and reward
            3. Return self._auto_reset_step(done, reward)

        Args:
            actions: Action array from policy

        Returns:
            StepResult containing:
                - observation: Current state (initial for reset worlds)
                - reward: Per-world rewards
                - done: Per-world termination flags
                - info["terminal_observation"]: S' before reset (if any done)

        Example:
            def step(self, actions):
                self.world.step(self.dt, actions)
                done = self._compute_done()
                reward = self._compute_reward()
                return self._auto_reset_step(done, reward)
        """
        pass

    def _auto_reset_step(
        self,
        done: wp.array,
        reward: wp.array,
        extra_info: Optional[Dict[str, Any]] = None,
    ) -> StepResult:
        """
        Handle auto-reset while preserving S A S' triples.

        Call this at the end of step() after computing done and reward.
        This method:
            1. Captures terminal observation (S') for done worlds
            2. Auto-resets done worlds
            3. Returns StepResult with terminal_observation in info

        Args:
            done: Boolean mask, shape (num_worlds,). True = world terminated.
            reward: Float array, shape (num_worlds,). Reward for each world.
            extra_info: Optional additional info to include in StepResult.

        Returns:
            StepResult with observation (after reset), reward, done, and info
        """
        # Check if any worlds are done (need GPU sync to check)
        done_np = done.numpy()
        any_done = done_np.any()

        info: Dict[str, Any] = extra_info.copy() if extra_info else {}

        if any_done:
            # Capture terminal observation BEFORE reset (this is S')
            terminal_obs = self._gather_observation().copy()
            info["terminal_observation"] = terminal_obs

            # Auto-reset done worlds
            self.world.reset(done)

        # Gather current observation (initial state for reset worlds)
        observation = self._gather_observation()

        return StepResult(
            observation=observation,
            reward=reward,
            done=done,
            info=info,
        )

    # =========================================================================
    # Rendering
    # =========================================================================

    def _setup_renderer(self) -> Optional["OpenGLRenderer"]:
        """
        Setup the renderer for visualization.

        Override to enable rendering.
        """
        return None

    def _get_transforms(self) -> Optional[wp.array]:
        """
        Get the transforms array for rendering.

        Override to return entity transforms.
        """
        return None

    def render(self) -> None:
        """Render the current frame."""
        if not self.render_enabled or self._renderer is None:
            return

        transforms = self._get_transforms()
        if transforms is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} has render=True but _get_transforms() "
                "returned None. Implement _get_transforms() to enable rendering."
            )

        current_time = time_module.perf_counter()
        self._render_time += current_time - self._last_frame_time
        self._last_frame_time = current_time

        self._renderer.render(self._render_time, transforms)

    def is_running(self) -> bool:
        """Check if environment should continue running."""
        if not self.render_enabled or self._renderer is None:
            return True
        return self._renderer.is_running()

    def close(self) -> None:
        """Clean up resources."""
        if self.world:
            self.world.cleanup()
        self._renderer = None
