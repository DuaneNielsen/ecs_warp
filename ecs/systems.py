"""
ECS Systems - Warp kernels that process entities.

Systems operate on entities with specific component signatures.
All worlds are processed simultaneously in parallel on the GPU.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import warp as wp

from .archetype import ArchetypeStorage, ArchetypeRegistry
from .components import WorldComponentStorage


# =============================================================================
# Warp Kernels
# =============================================================================

@wp.kernel
def kernel_update_rotation(
    world_angle: wp.array(dtype=float),
    world_rot_speed: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """Update per-world rotation angles and trig values."""
    wid = wp.tid()
    angle = world_angle[wid] + world_rot_speed[wid] * dt
    world_angle[wid] = angle
    world_cos[wid] = wp.cos(angle)
    world_sin[wid] = wp.sin(angle)


@wp.kernel
def kernel_physics_step(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    world_half_w: wp.array(dtype=float),
    world_half_h: wp.array(dtype=float),
    world_cos: wp.array(dtype=float),
    world_sin: wp.array(dtype=float),
    dt: float,
):
    """Physics step with rotating box collision in local coordinates."""
    tid = wp.tid()

    vx = vel_x[tid]
    vy = vel_y[tid]
    r = radius[tid]
    wid = world_id[tid]

    px = pos_x[tid] + vx * dt
    py = pos_y[tid] + vy * dt

    hw = world_half_w[wid]
    hh = world_half_h[wid]
    cos_a = world_cos[wid]
    sin_a = world_sin[wid]

    # Transform to box-aligned space
    local_x = px * cos_a + py * sin_a
    local_y = -px * sin_a + py * cos_a
    local_vx = vx * cos_a + vy * sin_a
    local_vy = -vx * sin_a + vy * cos_a

    # Collision in axis-aligned space
    if local_x - r < -hw:
        local_x = -hw + r
        local_vx = -local_vx
    elif local_x + r > hw:
        local_x = hw - r
        local_vx = -local_vx

    if local_y - r < -hh:
        local_y = -hh + r
        local_vy = -local_vy
    elif local_y + r > hh:
        local_y = hh - r
        local_vy = -local_vy

    # Transform back to world space
    px = local_x * cos_a - local_y * sin_a
    py = local_x * sin_a + local_y * cos_a
    vx = local_vx * cos_a - local_vy * sin_a
    vy = local_vx * sin_a + local_vy * cos_a

    pos_x[tid] = px
    pos_y[tid] = py
    vel_x[tid] = vx
    vel_y[tid] = vy


@wp.kernel
def kernel_pack_positions_3d(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    out_pos: wp.array(dtype=wp.vec3),
    world_separation: float,
):
    """Pack 2D positions into vec3 for HashGrid. Z separates worlds."""
    tid = wp.tid()
    out_pos[tid] = wp.vec3(pos_x[tid], pos_y[tid], float(world_id[tid]) * world_separation)


@wp.kernel
def kernel_ball_collision(
    grid: wp.uint64,
    positions: wp.array(dtype=wp.vec3),
    vel_x: wp.array(dtype=float),
    vel_y: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    world_id: wp.array(dtype=int),
    spring_k: float,
    damping: float,
    query_radius: float,
    dt: float,
):
    """Apply spring repulsion between overlapping balls."""
    tid = wp.tid()

    pos = positions[tid]
    r1 = radius[tid]
    wid1 = world_id[tid]
    vx1 = vel_x[tid]
    vy1 = vel_y[tid]

    dvx = float(0.0)
    dvy = float(0.0)

    query = wp.hash_grid_query(grid, pos, query_radius)
    index = int(0)

    while wp.hash_grid_query_next(query, index):
        if index != tid:
            wid2 = world_id[index]
            if wid1 == wid2:
                other_pos = positions[index]
                r2 = radius[index]

                dx = pos[0] - other_pos[0]
                dy = pos[1] - other_pos[1]
                dist_sq = dx * dx + dy * dy
                min_dist = r1 + r2

                if dist_sq < min_dist * min_dist and dist_sq > 0.0:
                    dist = wp.sqrt(dist_sq)
                    overlap = min_dist - dist

                    nx = dx / dist
                    ny = dy / dist

                    force = spring_k * overlap

                    vx2 = vel_x[index]
                    vy2 = vel_y[index]
                    rel_vn = (vx1 - vx2) * nx + (vy1 - vy2) * ny

                    if rel_vn < 0.0:
                        force = force - damping * rel_vn * spring_k * 0.1

                    dvx = dvx + nx * force * dt * 0.5
                    dvy = dvy + ny * force * dt * 0.5

    vel_x[tid] = vx1 + dvx
    vel_y[tid] = vy1 + dvy


@wp.kernel
def kernel_compute_wall_transforms(
    world_angle: wp.array(dtype=float),
    wall_local_x: wp.array(dtype=float),
    wall_local_y: wp.array(dtype=float),
    wall_world_id: wp.array(dtype=int),
    scale: float,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Compute wall transforms in local space."""
    tid = wp.tid()
    wid = wall_world_id[tid]

    angle = world_angle[wid]
    local_x = wall_local_x[tid]
    local_y = wall_local_y[tid]

    cos_a = wp.cos(angle)
    sin_a = wp.sin(angle)
    rotated_x = local_x * cos_a - local_y * sin_a
    rotated_y = local_x * sin_a + local_y * cos_a

    render_x = rotated_x * scale
    render_z = rotated_y * scale

    qw = wp.cos(-angle / 2.0)
    qy = wp.sin(-angle / 2.0)

    out_transforms[tid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, qy, 0.0, qw)
    )


@wp.kernel
def kernel_compute_ball_transforms(
    pos_x: wp.array(dtype=float),
    pos_y: wp.array(dtype=float),
    scale: float,
    offset: int,
    out_transforms: wp.array(dtype=wp.transform),
):
    """Compute ball transforms in local space. Writes at offset in transforms array."""
    tid = wp.tid()
    render_x = pos_x[tid] * scale
    render_z = pos_y[tid] * scale

    out_transforms[offset + tid] = wp.transform(
        wp.vec3(render_x, 0.0, render_z),
        wp.quat(0.0, 0.0, 0.0, 1.0)
    )


# =============================================================================
# System Base Class
# =============================================================================

class System(ABC):
    """
    Base class for ECS systems.
    Systems process entities with specific component requirements.
    """

    def __init__(self, name: str, device: str = "cuda"):
        self.name = name
        self.device = device

    @abstractmethod
    def run(self, **kwargs) -> None:
        """Execute the system."""
        pass


# =============================================================================
# Concrete Systems
# =============================================================================

class RotationSystem(System):
    """Updates world rotation angles."""

    def __init__(self, device: str = "cuda"):
        super().__init__("rotation", device)

    def run(self, world_components: WorldComponentStorage, dt: float) -> None:
        num_worlds = world_components.num_worlds
        wp.launch(
            kernel_update_rotation,
            dim=num_worlds,
            inputs=[
                world_components.get("world_angle"),
                world_components.get("world_rot_speed"),
                world_components.get("world_cos"),
                world_components.get("world_sin"),
                dt,
            ],
            device=self.device,
        )


class PhysicsSystem(System):
    """Handles ball-wall collision physics."""

    def __init__(self, device: str = "cuda"):
        super().__init__("physics", device)

    def run(
        self,
        ball_storage: ArchetypeStorage,
        world_components: WorldComponentStorage,
        dt: float,
    ) -> None:
        wp.launch(
            kernel_physics_step,
            dim=ball_storage.count,
            inputs=[
                ball_storage.get("position_x"),
                ball_storage.get("position_y"),
                ball_storage.get("velocity_x"),
                ball_storage.get("velocity_y"),
                ball_storage.get("radius"),
                ball_storage.get("world_id"),
                world_components.get("world_half_w"),
                world_components.get("world_half_h"),
                world_components.get("world_cos"),
                world_components.get("world_sin"),
                dt,
            ],
            device=self.device,
        )


class CollisionSystem(System):
    """Handles ball-ball collisions using spatial hashing."""

    def __init__(
        self,
        num_balls: int,
        num_worlds: int,
        spring_k: float = 800.0,
        damping: float = 0.2,
        max_radius: float = 10.0,
        device: str = "cuda",
    ):
        super().__init__("collision", device)
        self.spring_k = spring_k
        self.damping = damping
        self.world_separation = 1000.0
        self.query_radius = max_radius * 2.5

        # Create hash grid and position buffer
        self.hash_grid = wp.HashGrid(dim_x=128, dim_y=128, dim_z=num_worlds, device=device)
        self.positions_3d = wp.zeros(num_balls, dtype=wp.vec3, device=device)

    def run(self, ball_storage: ArchetypeStorage, dt: float) -> None:
        # Pack 2D positions into 3D (Z separates worlds)
        wp.launch(
            kernel_pack_positions_3d,
            dim=ball_storage.count,
            inputs=[
                ball_storage.get("position_x"),
                ball_storage.get("position_y"),
                ball_storage.get("world_id"),
                self.positions_3d,
                self.world_separation,
            ],
            device=self.device,
        )

        # Build hash grid
        self.hash_grid.build(self.positions_3d, self.query_radius)

        # Apply collision response
        wp.launch(
            kernel_ball_collision,
            dim=ball_storage.count,
            inputs=[
                self.hash_grid.id,
                self.positions_3d,
                ball_storage.get("velocity_x"),
                ball_storage.get("velocity_y"),
                ball_storage.get("radius"),
                ball_storage.get("world_id"),
                self.spring_k,
                self.damping,
                self.query_radius,
                dt,
            ],
            device=self.device,
        )


class WallTransformSystem(System):
    """Computes wall render transforms."""

    def __init__(self, scale: float = 0.01, device: str = "cuda"):
        super().__init__("wall_transform", device)
        self.scale = scale

    def run(
        self,
        wall_storage: ArchetypeStorage,
        world_components: WorldComponentStorage,
        out_transforms: wp.array,
    ) -> None:
        wp.launch(
            kernel_compute_wall_transforms,
            dim=wall_storage.count,
            inputs=[
                world_components.get("world_angle"),
                wall_storage.get("local_offset_x"),
                wall_storage.get("local_offset_y"),
                wall_storage.get("world_id"),
                self.scale,
                out_transforms,
            ],
            device=self.device,
        )


class BallTransformSystem(System):
    """Computes ball render transforms."""

    def __init__(self, scale: float = 0.01, device: str = "cuda"):
        super().__init__("ball_transform", device)
        self.scale = scale

    def run(
        self,
        ball_storage: ArchetypeStorage,
        out_transforms: wp.array,
        offset: int = 0,
    ) -> None:
        wp.launch(
            kernel_compute_ball_transforms,
            dim=ball_storage.count,
            inputs=[
                ball_storage.get("position_x"),
                ball_storage.get("position_y"),
                self.scale,
                offset,
                out_transforms,
            ],
            device=self.device,
        )


# =============================================================================
# System Scheduler
# =============================================================================

class SystemScheduler:
    """
    Manages and executes systems in order.
    Allows for system dependencies and execution scheduling.
    """

    def __init__(self):
        self._systems: List[System] = []
        self._system_map: Dict[str, System] = {}

    def add(self, system: System) -> None:
        """Add a system to the scheduler."""
        self._systems.append(system)
        self._system_map[system.name] = system

    def get(self, name: str) -> System:
        """Get a system by name."""
        return self._system_map[name]

    def run_all(self, **kwargs) -> None:
        """Run all systems in order."""
        for system in self._systems:
            system.run(**kwargs)
