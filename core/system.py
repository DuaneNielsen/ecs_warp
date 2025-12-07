"""
System Pattern for SoA Megakernels

Systems are @wp.func functions that get inlined into megakernels.
This module documents the pattern and provides utilities.

Pattern:
    Systems are NOT abstract classes. Instead:
    1. Define logic as @wp.func (inlined, no kernel launch overhead)
    2. Compose multiple @wp.func into @wp.kernel megakernels
    3. Megakernels operate on SoA component arrays

Example - System Functions:
    @wp.func
    def gravity_system(vel_y: float, gravity: float, dt: float) -> float:
        return vel_y + gravity * dt

    @wp.func
    def integrate_system(pos: float, vel: float, dt: float) -> float:
        return pos + vel * dt

    @wp.func
    def wall_collision_system(
        pos: float, vel: float, radius: float,
        min_bound: float, max_bound: float, restitution: float
    ) -> wp.vec2:
        if pos - radius < min_bound:
            pos = min_bound + radius
            if vel < 0.0:
                vel = -vel * restitution
        elif pos + radius > max_bound:
            pos = max_bound - radius
            if vel > 0.0:
                vel = -vel * restitution
        return wp.vec2(pos, vel)

Example - Megakernel:
    @wp.kernel
    def physics_megakernel(
        # SoA component arrays
        pos_x: wp.array(dtype=float),
        pos_y: wp.array(dtype=float),
        vel_x: wp.array(dtype=float),
        vel_y: wp.array(dtype=float),
        radius: wp.array(dtype=float),
        # Constants
        gravity: float,
        restitution: float,
        bounds_min: float,
        bounds_max: float,
        dt: float,
    ):
        tid = wp.tid()

        # Load components (coalesced reads)
        px, py = pos_x[tid], pos_y[tid]
        vx, vy = vel_x[tid], vel_y[tid]
        r = radius[tid]

        # Apply systems (inlined)
        vy = gravity_system(vy, gravity, dt)
        px = integrate_system(px, vx, dt)
        py = integrate_system(py, vy, dt)

        result_x = wall_collision_system(px, vx, r, bounds_min, bounds_max, restitution)
        result_y = wall_collision_system(py, vy, r, bounds_min, bounds_max, restitution)

        # Store components (coalesced writes)
        pos_x[tid] = result_x[0]
        vel_x[tid] = result_x[1]
        pos_y[tid] = result_y[0]
        vel_y[tid] = result_y[1]

Benefits:
    - Zero overhead: @wp.func is inlined at compile time
    - Memory efficiency: Single pass through data, coalesced access
    - Composable: Mix and match @wp.func in different megakernels
    - GPU friendly: Fewer kernel launches, better occupancy

Multi-Pass Pattern:
    Some operations require multiple passes (e.g., collision detection needs
    spatial data structures). Structure as:

    Pass 1: physics_megakernel (gravity, integration, wall collision)
    Build:  hash_grid.build(positions)
    Pass 2: collision_megakernel (ball-ball collision using hash grid)

    Each pass is a single kernel launch with fused @wp.func systems.
"""

# This module is primarily documentation.
# The actual system implementation is done via @wp.func in application code.

import warp as wp


def system(func):
    """
    Decorator to mark a function as a system.

    This is just @wp.func with documentation intent.
    Systems are inlined into megakernels.

    Usage:
        @system
        def gravity(vel_y: float, g: float, dt: float) -> float:
            return vel_y + g * dt
    """
    return wp.func(func)
