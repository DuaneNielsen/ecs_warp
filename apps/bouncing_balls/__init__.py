"""
Bouncing Balls Application

A physics simulation with balls bouncing inside rotating boxes.
Demonstrates the ECS framework with:
- Ball and Wall archetypes
- Physics and Collision systems operating directly on transforms
- Asset-based rendering
"""

from .components import *
from .archetypes import BALL_ARCHETYPE, WALL_ARCHETYPE
from .systems import RotationSystem, PhysicsSystem, CollisionSystem
from .simulation import BouncingBallsSimulation, SimulationConfig
