"""
All ECS systems for the game engine.

Systems contain the logic that operates on entities with specific components.
"""

from ecs import System
from components import Position, Velocity, Health, Name, Color, Scale, Renderable, WorldId, Shape
from config import WIDTH, HEIGHT, NUM_WORLDS
from timer import timer


class MovementSystem(System):
    """Updates entity positions based on their velocities."""

    def update(self, delta_time: float) -> None:
        # Use archetype query for better cache locality
        for archetype, entities, (positions, velocities) in self.world.query_archetype(Position, Velocity):
            # Process all entities in this archetype together
            for i in range(len(entities)):
                positions[i].x += velocities[i].dx * delta_time
                positions[i].y += velocities[i].dy * delta_time


class HealthDecaySystem(System):
    """Decreases health over time and destroys dead entities."""

    def __init__(self, decay_rate: float = 1.0):
        super().__init__()
        self.decay_rate = decay_rate
        self.entities_to_destroy = []

    def update(self, delta_time: float) -> None:
        self.entities_to_destroy.clear()

        # Use archetype iteration for cache efficiency
        for archetype, entities, (health_components,) in self.world.query_archetype(Health):
            for i, entity in enumerate(entities):
                health = health_components[i]
                health.current = max(0, health.current - self.decay_rate * delta_time)

                if health.current <= 0:
                    self.entities_to_destroy.append(entity)

        # Destroy dead entities (done separately to avoid modifying while iterating)
        for entity in self.entities_to_destroy:
            name = self.world.get_component(entity, Name)
            name_str = name.value if name else str(entity)
            print(f"{name_str} has died!")
            self.world.destroy_entity(entity)


class RenderSystem(System):
    """
    Renders entities with Position components.

    This system bridges the ECS world with the renderer by:
    1. Querying entities with renderable components
    2. Packing their data into instance format
    3. Sending to the renderer
    """

    # Default colors by entity name
    DEFAULT_COLORS = {
        'Player': (0.2, 0.6, 1.0, 1.0),   # Blue
        'Enemy': (1.0, 0.3, 0.3, 1.0),     # Red
        'Rock': (0.5, 0.5, 0.5, 1.0),      # Gray
        'Powerup': (1.0, 0.9, 0.2, 1.0),   # Gold
    }

    def __init__(self, renderer, show_boundaries: bool = True):
        super().__init__()
        self.renderer = renderer
        self.show_boundaries = show_boundaries
        self._boundary_instances = self._create_boundary_instances() if show_boundaries else []

    def _create_boundary_instances(self):
        """Create boundary line instances for each viewport."""
        boundaries = []
        # White color for boundaries
        r, g, b, a = 1.0, 1.0, 1.0, 1.0
        # Thin triangles along edges (using small scale)
        line_scale = 0.015

        for world_id in range(NUM_WORLDS):
            wid = float(world_id)
            # Create border markers at the corners and edges of each viewport
            # These will be transformed by the shader to the correct cell

            # Top edge - line of triangles
            for x in range(-10, 11, 2):
                boundaries.append((x * 0.1, 0.92, line_scale, line_scale, r, g, b, a, wid))
            # Bottom edge
            for x in range(-10, 11, 2):
                boundaries.append((x * 0.1, -0.92, line_scale, line_scale, r, g, b, a, wid))
            # Left edge
            for y in range(-10, 11, 2):
                boundaries.append((-0.92, y * 0.1, line_scale, line_scale, r, g, b, a, wid))
            # Right edge
            for y in range(-10, 11, 2):
                boundaries.append((0.92, y * 0.1, line_scale, line_scale, r, g, b, a, wid))

        return boundaries

    def update(self, delta_time: float):
        # Build instance data from ECS entities
        timer.start('ecs_iteration')
        instances = []

        for entity, position in self.world.query(Position):
            # Check if renderable
            renderable = self.world.get_component(entity, Renderable)
            if renderable and not renderable.visible:
                continue

            # Get color from Color component or default based on name
            color = self.world.get_component(entity, Color)
            if color:
                r, g, b, a = color.r, color.g, color.b, color.a
            else:
                name = self.world.get_component(entity, Name)
                name_str = name.value if name else 'default'
                r, g, b, a = self.DEFAULT_COLORS.get(name_str, (1.0, 1.0, 1.0, 1.0))

            # Convert pixel position to NDC (-1 to 1)
            ndc_x = (position.x / WIDTH) * 2.0 - 1.0
            ndc_y = (position.y / HEIGHT) * 2.0 - 1.0

            # Get scale from Scale component or default to 1.0
            scale = self.world.get_component(entity, Scale)
            scale_x = scale.x if scale else 1.0
            scale_y = scale.y if scale else 1.0

            # Get world_id for multi-world viewport rendering
            world_id_comp = self.world.get_component(entity, WorldId)
            world_id = float(world_id_comp.value) if world_id_comp else 0.0

            # Get shape type (0=triangle, 1=quad)
            shape_comp = self.world.get_component(entity, Shape)
            shape_type = float(shape_comp.type) if shape_comp else 0.0

            # Instance data: (x, y, scale_x, scale_y, r, g, b, a, world_id, shape)
            instances.append((ndc_x, ndc_y, scale_x, scale_y, r, g, b, a, world_id, shape_type))

        # Add boundary markers for debugging
        if self.show_boundaries:
            instances.extend(self._boundary_instances)

        timer.stop('ecs_iteration')

        # Upload all instances to GPU and render
        timer.start('gpu_upload')
        self.renderer.update_instance_data(instances)
        timer.stop('gpu_upload')

        timer.start('gpu_draw')
        self.renderer.draw_frame()
        timer.stop('gpu_draw')
