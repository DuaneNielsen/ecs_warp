"""
Bouncing Balls Fused - Megakernel Architecture

A clean implementation using fused Warp kernels with @wp.func composition.
No ECS framework - direct state management with Warp structs.
"""

from .simulation import FusedBouncingBalls, SimConfig
