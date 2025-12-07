"""
System Pattern for SoA Megakernels

Systems are @wp.func that get inlined into @wp.kernel megakernels.
This enables composition without kernel launch overhead.

================================================================================
PATTERN OVERVIEW
================================================================================

    ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
    │  @wp.func   │     │  @wp.func   │     │  @wp.func   │
    │  gravity()  │     │ integrate() │     │ collision() │
    └──────┬──────┘     └──────┬──────┘     └──────┬──────┘
           │                   │                   │
           └───────────────────┼───────────────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │     @wp.kernel      │
                    │  physics_megakernel │
                    │   (composes all)    │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │    World.step()     │
                    │  self.launch(kernel,│
                    │    storage.inputs())│
                    └─────────────────────┘

================================================================================
STEP 1: Define Systems as @wp.func
================================================================================

Systems are pure functions that transform component values.
Use @wp.func so they get inlined (zero overhead).

    from core import system

    @system
    def gravity(vel_y: float, gravity: float, dt: float) -> float:
        '''Apply gravity to vertical velocity.'''
        return vel_y + gravity * dt

    @system
    def integrate(pos: float, vel: float, dt: float) -> float:
        '''Euler integration.'''
        return pos + vel * dt

    @system
    def wall_bounce(
        pos: float, vel: float, radius: float,
        bound_min: float, bound_max: float, restitution: float
    ) -> wp.vec2:
        '''Bounce off walls. Returns (new_pos, new_vel).'''
        if pos - radius < bound_min:
            pos = bound_min + radius
            if vel < 0.0:
                vel = -vel * restitution
        elif pos + radius > bound_max:
            pos = bound_max - radius
            if vel > 0.0:
                vel = -vel * restitution
        return wp.vec2(pos, vel)

================================================================================
STEP 2: Compose Systems into Megakernels
================================================================================

A megakernel is a @wp.kernel that:
  - Takes SoA component arrays as inputs
  - Loads components (coalesced reads)
  - Calls @wp.func systems (inlined)
  - Stores results (coalesced writes)

    @wp.kernel
    def physics_megakernel(
        # SoA arrays from ArchetypeStorage
        pos_x: wp.array(dtype=float),
        pos_y: wp.array(dtype=float),
        vel_x: wp.array(dtype=float),
        vel_y: wp.array(dtype=float),
        radius: wp.array(dtype=float),
        # Constants
        gravity: float,
        restitution: float,
        bound_min: float,
        bound_max: float,
        dt: float,
    ):
        tid = wp.tid()

        # Load from SoA (coalesced)
        px, py = pos_x[tid], pos_y[tid]
        vx, vy = vel_x[tid], vel_y[tid]
        r = radius[tid]

        # Compose systems (all inlined)
        vy = gravity(vy, gravity, dt)
        px = integrate(px, vx, dt)
        py = integrate(py, vy, dt)

        result_x = wall_bounce(px, vx, r, bound_min, bound_max, restitution)
        result_y = wall_bounce(py, vy, r, bound_min, bound_max, restitution)

        # Store to SoA (coalesced)
        pos_x[tid] = result_x[0]
        vel_x[tid] = result_x[1]
        pos_y[tid] = result_y[0]
        vel_y[tid] = result_y[1]

================================================================================
STEP 3: Launch from World.step()
================================================================================

World subclasses implement step() to launch megakernels.
Use self.launch() helper and storage.inputs() for clean code.

    class BouncingBalls(World):
        def __init__(self, config):
            super().__init__(num_worlds=config.num_worlds)

            # Register archetype (creates SoA storage)
            self.balls = self.register_archetype(BALL_ARCHETYPE, count=total)

        def step(self, dt: float) -> None:
            # Launch megakernel using World.launch() helper
            # storage.inputs() returns arrays in order for kernel
            self.launch(
                physics_megakernel,
                dim=self.balls.count,
                inputs=[
                    *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius"),
                    self.config.gravity,
                    self.config.restitution,
                    self.config.bound_min,
                    self.config.bound_max,
                    dt,
                ],
            )

================================================================================
MULTI-PASS PATTERN
================================================================================

Some operations need multiple passes (e.g., collision needs spatial hash).

    def step(self, dt: float) -> None:
        # Pass 1: Physics (no dependencies)
        self.launch(physics_megakernel, self.balls.count, [
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y"),
            self.config.gravity, dt,
        ])

        # Build spatial structure between passes
        self.hash_grid.build(self.positions_3d, self.query_radius)

        # Pass 2: Collision (needs hash grid)
        self.launch(collision_megakernel, self.balls.count, [
            *self.balls.inputs("pos_x", "pos_y", "vel_x", "vel_y", "radius"),
            self.hash_grid.id, self.config.spring_k, dt,
        ])

================================================================================
WHY THIS PATTERN?
================================================================================

1. ZERO OVERHEAD: @wp.func is inlined at compile time
2. MEMORY EFFICIENT: Single pass through data, coalesced access
3. COMPOSABLE: Mix systems freely in different megakernels
4. GPU FRIENDLY: Fewer kernel launches, better occupancy
5. READABLE: Systems are small, testable functions

================================================================================
"""

import warp as wp


def system(func):
    """
    Decorator for ECS system functions.

    Systems are @wp.func that get inlined into megakernels.
    This decorator is equivalent to @wp.func but documents intent.

    Usage:
        @system
        def gravity(vel_y: float, g: float, dt: float) -> float:
            return vel_y + g * dt

        # Then compose in a megakernel:
        @wp.kernel
        def physics(vel_y: wp.array(dtype=float), ...):
            tid = wp.tid()
            vy = vel_y[tid]
            vy = gravity(vy, g, dt)  # Inlined!
            vel_y[tid] = vy
    """
    return wp.func(func)
