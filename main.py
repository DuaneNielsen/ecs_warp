#!/usr/bin/env python
"""
ECS Warp - Entity Component System with Vulkan Rendering

Main entry point for the application.
"""

import sys
import time
import random

from config import WIDTH, HEIGHT, MAX_INSTANCES
from timer import timer
from ecs import World
from components import Position, Velocity, Scale, Color, Renderable, WorldId
from systems import MovementSystem, RenderSystem
from renderer import VulkanRenderer


def main():
    """Main application entry point."""
    print("=== ECS Warp - Multi-World Rendering ===\n")
    print("Testing 16 worlds in 4x4 grid with 625 entities each (10,000 total).")
    print()

    # Initialize renderer
    renderer = VulkanRenderer()
    if not renderer.initialize("ECS Warp - Stress Test"):
        print("Failed to initialize renderer!")
        sys.exit(1)

    # Create ECS world
    world = World()

    # Create entities
    NUM_ENTITIES = 10000
    print(f"Creating {NUM_ENTITIES} entities...")

    for i in range(NUM_ENTITIES):
        entity = world.create_entity()
        world.add_component(entity, WorldId(i % 16))  # Distribute across 16 worlds
        world.add_component(entity, Position(
            random.uniform(50, WIDTH - 50),
            random.uniform(50, HEIGHT - 50)))
        world.add_component(entity, Velocity(
            random.uniform(-100, 100),
            random.uniform(-100, 100)))
        world.add_component(entity, Scale(
            random.uniform(0.2, 0.5),
            random.uniform(0.2, 0.5)))
        world.add_component(entity, Color(
            random.random(),
            random.random(),
            random.random(),
            1.0))
        world.add_component(entity, Renderable())

    # Add systems
    world.add_system(MovementSystem())
    world.add_system(RenderSystem(renderer))

    print(f"Created {NUM_ENTITIES} entities across 16 worlds!")
    print("All rendered with ONE draw call via storage buffer!\n")

    # Main loop
    clock = time.perf_counter
    last_time = clock() * 1000
    last_frame = clock()
    fps = 0

    while renderer.running:
        now = clock()
        delta_time = now - last_frame
        last_frame = now

        fps += 1
        if clock() * 1000 - last_time >= 1000:
            last_time = clock() * 1000
            print(f"FPS: {fps}")
            timer.report()
            fps = 0

        if not renderer.process_events():
            break

        world.update(delta_time)

    renderer.cleanup()
    print("\n=== Done ===")


if __name__ == "__main__":
    main()
