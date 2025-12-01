"""
RL Environment wrapper for World.

Enforces POMDP contract: reset() and step() return observations.
Uses DLPack for zero-copy array export to JAX/PyTorch/NumPy.

Key Design:
    - reset() MUST return an Observation (abstract method forces implementation)
    - step() returns (Observation, Reward, Done) tuple
    - Observations are zero-copy GPU arrays via DLPack protocol
    - ObservationSpec declares what world state is observable
    - Optional rendering via render=True flag

Example:
    class BallsEnv(Environment):
        def __init__(self, world, render=False):
            spec = ObservationSpec(
                components={
                    "ball_vel_x": ("ball", "velocity_x"),
                    "ball_vel_y": ("ball", "velocity_y"),
                },
                resources={
                    "world_half_w": "world_data.world_half_w",
                }
            )
            super().__init__(world, spec, render=render)

        def reset(self, world_mask=None) -> Observation:
            self.world.reset(world_mask)
            return self._gather_observation()

        def step(self, actions):
            self.world.step(self.dt)
            return self._gather_observation(), self._reward(), self._done()

        def _setup_renderer(self) -> "OpenGLRenderer":
            # Create and return renderer with assets
            ...

        def _get_transforms(self) -> wp.array:
            return self._transforms

    # Headless mode (default)
    env = BallsEnv(world, render=False)

    # With rendering window
    env = BallsEnv(world, render=True)
    while env.is_running():
        obs, reward, done = env.step(actions)
        env.render()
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

    Maps observation names to (archetype, component) or resource paths.

    Args:
        components: Dict mapping obs name -> (archetype_name, component_name)
        resources: Dict mapping obs name -> "resource_storage.component"

    Example:
        spec = ObservationSpec(
            components={
                "velocity_x": ("ball", "velocity_x"),
                "velocity_y": ("ball", "velocity_y"),
                "radius": ("ball", "radius"),
            },
            resources={
                "world_bounds_w": "world_data.world_half_w",
                "world_bounds_h": "world_data.world_half_h",
            }
        )
    """
    components: Dict[str, tuple[str, str]] = field(default_factory=dict)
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
        """
        Export single array via DLPack (zero-copy).

        Args:
            name: Name of the observation array

        Returns:
            DLPack capsule that can be consumed by other frameworks
        """
        return self.arrays[name].__dlpack__()

    def to_dlpack_all(self) -> Dict[str, Any]:
        """
        Export all arrays as DLPack capsules (zero-copy).

        Returns:
            Dict mapping names to DLPack capsules
        """
        return {k: v.__dlpack__() for k, v in self.arrays.items()}

    def to_jax(self) -> Dict[str, Any]:
        """
        Export all arrays to JAX DeviceArrays (zero-copy).

        Returns:
            Dict mapping names to JAX arrays

        Raises:
            ImportError: If JAX is not installed
        """
        import jax.dlpack
        return {k: jax.dlpack.from_dlpack(v) for k, v in self.arrays.items()}

    def to_torch(self) -> Dict[str, Any]:
        """
        Export all arrays to PyTorch tensors (zero-copy).

        Returns:
            Dict mapping names to PyTorch tensors

        Raises:
            ImportError: If PyTorch is not installed
        """
        import torch.utils.dlpack
        return {k: torch.utils.dlpack.from_dlpack(v) for k, v in self.arrays.items()}

    def to_numpy(self) -> Dict[str, Any]:
        """
        Export all arrays to NumPy (copies from GPU to CPU).

        Note: Unlike to_jax/to_torch, this performs a copy.

        Returns:
            Dict mapping names to NumPy arrays
        """
        return {k: v.numpy() for k, v in self.arrays.items()}


class Environment(ABC):
    """
    Abstract RL environment wrapping an ECS World.

    Enforces the POMDP contract where reset() and step() must return
    observations. This makes it impossible to forget implementing
    reset logic - the simulation won't work without it.

    Subclasses must implement:
        - reset(): Reset world state and return initial observation
        - step(): Advance simulation and return (obs, reward, done)

    For rendering support, subclasses should also implement:
        - _setup_renderer(): Create and configure the renderer
        - _get_transforms(): Return the transforms array for rendering

    The base class provides:
        - _gather_observation(): Collects arrays per ObservationSpec
        - _validate_spec(): Ensures all specified components exist
        - render(): Render current frame (if render=True)
        - is_running(): Check if render window is still open

    Example:
        class MyEnv(Environment):
            def __init__(self, world: World, render: bool = False):
                spec = ObservationSpec(
                    components={"pos": ("agent", "position_x")},
                )
                super().__init__(world, spec, dt=1/60, render=render)

            def reset(self, world_mask=None) -> Observation:
                self.world.reset(world_mask)
                return self._gather_observation()

            def step(self, actions) -> tuple[Observation, wp.array, wp.array]:
                self._apply_actions(actions)
                self.world.step(self.dt)
                obs = self._gather_observation()
                reward = self._compute_reward()
                done = self._check_done()
                return obs, reward, done

            def _setup_renderer(self):
                # Create renderer, register assets, create instances
                renderer = OpenGLRenderer(...)
                renderer.register_asset(...)
                renderer.create_instances(...)
                renderer.finalize()
                return renderer

            def _get_transforms(self) -> wp.array:
                return self._transforms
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
            world: ECS World instance (must be fully initialized)
            observation_spec: Specification of observable state
            dt: Simulation timestep for step()
            render: If True, create a render window for visualization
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
        """Ensure all specified components and resources exist in world."""
        # Validate archetype components
        for name, (archetype, component) in self.observation_spec.components.items():
            try:
                storage = self.world.get_archetype(archetype)
            except KeyError:
                raise ValueError(
                    f"Observation '{name}': archetype '{archetype}' not found in world"
                )
            if component not in storage:
                raise ValueError(
                    f"Observation '{name}': component '{component}' not in archetype '{archetype}'"
                )

        # Validate resource storage components
        for name, path in self.observation_spec.resources.items():
            if "." not in path:
                raise ValueError(
                    f"Observation '{name}': resource path must be 'storage.component', got '{path}'"
                )
            storage_name, comp = path.split(".", 1)
            try:
                storage = self.world.get_resource_storage(storage_name)
            except KeyError:
                raise ValueError(
                    f"Observation '{name}': resource storage '{storage_name}' not found"
                )
            if comp not in storage:
                raise ValueError(
                    f"Observation '{name}': component '{comp}' not in resource storage '{storage_name}'"
                )

    def _gather_observation(self) -> Observation:
        """
        Gather observation arrays from world state.

        Returns zero-copy references to GPU arrays. The arrays are
        DLPack-compatible for interop with JAX/PyTorch.

        Returns:
            Observation containing all specified component arrays
        """
        arrays: Dict[str, wp.array] = {}

        # Gather from archetypes
        for name, (archetype, component) in self.observation_spec.components.items():
            storage = self.world.get_archetype(archetype)
            arrays[name] = storage[component]

        # Gather from resource storages
        for name, path in self.observation_spec.resources.items():
            storage_name, comp = path.split(".", 1)
            storage = self.world.get_resource_storage(storage_name)
            arrays[name] = storage[comp]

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

        This method MUST be implemented. It should:
        1. Call self.world.reset(world_mask) to reset entity state
        2. Return observation via self._gather_observation()

        Args:
            world_mask: Boolean array of shape (num_worlds,).
                        True = reset that world. None = reset all.

        Returns:
            Initial observation after reset
        """
        pass

    @abstractmethod
    def step(
        self,
        actions: wp.array,
    ) -> tuple[Observation, wp.array, wp.array]:
        """
        Step simulation and return (observation, reward, done).

        This method MUST be implemented. It should:
        1. Apply actions to entities
        2. Call self.world.step(self.dt)
        3. Compute reward and termination
        4. Return observation via self._gather_observation()

        Args:
            actions: Action array from policy, shape depends on action space

        Returns:
            observation: Current observable state (zero-copy GPU arrays)
            reward: Per-world reward, shape (num_worlds,)
            done: Per-world termination flags, shape (num_worlds,)
        """
        pass

    # =========================================================================
    # Rendering
    # =========================================================================

    def _setup_renderer(self) -> Optional["OpenGLRenderer"]:
        """
        Setup the renderer for visualization.

        Override this method to enable rendering. Should:
        1. Create an OpenGLRenderer with appropriate settings
        2. Register assets (spheres, boxes, etc.)
        3. Create instances for each entity
        4. Call renderer.finalize()
        5. Return the renderer

        Returns:
            Configured OpenGLRenderer, or None if rendering not supported
        """
        return None

    def _get_transforms(self) -> Optional[wp.array]:
        """
        Get the transforms array for rendering.

        Override this method to return the GPU array containing
        entity transforms (positions/rotations).

        Returns:
            wp.array of transforms, or None if not available
        """
        return None

    def render(self) -> None:
        """
        Render the current frame.

        Call this after step() to visualize the simulation.
        Does nothing if render=False.
        """
        if not self.render_enabled or self._renderer is None:
            return

        transforms = self._get_transforms()
        if transforms is None:
            raise NotImplementedError(
                f"{self.__class__.__name__} has render=True but _get_transforms() "
                "returned None. Implement _get_transforms() to enable rendering."
            )

        # Track time for animation
        current_time = time_module.perf_counter()
        self._render_time += current_time - self._last_frame_time
        self._last_frame_time = current_time

        # Render frame
        self._renderer.render(self._render_time, transforms)

    def is_running(self) -> bool:
        """
        Check if the environment should continue running.

        Returns False if:
        - Rendering is enabled and the window was closed
        - Rendering is disabled (always returns True for headless)

        Returns:
            True if environment should continue, False to stop
        """
        if not self.render_enabled or self._renderer is None:
            return True
        return self._renderer.is_running()

    def close(self) -> None:
        """
        Clean up resources.

        Call this when done with the environment.
        """
        if self.world:
            self.world.cleanup()
        self._renderer = None
