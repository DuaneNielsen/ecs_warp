"""
All ECS components for the game engine.

Components are pure data containers with no logic.
"""

from dataclasses import dataclass


# =============================================================================
# Transform Components
# =============================================================================

@dataclass
class Position:
    """2D position in world space."""
    x: float = 0.0
    y: float = 0.0

    def __repr__(self):
        return f"Position({self.x:.1f}, {self.y:.1f})"


@dataclass
class Velocity:
    """2D velocity for movement."""
    dx: float = 0.0
    dy: float = 0.0

    def __repr__(self):
        return f"Velocity({self.dx}, {self.dy})"


@dataclass
class Scale:
    """Scale factor for entity size."""
    x: float = 1.0
    y: float = 1.0

    def __repr__(self):
        return f"Scale({self.x:.2f}, {self.y:.2f})"


# =============================================================================
# Visual Components
# =============================================================================

@dataclass
class Color:
    """RGBA color for rendering."""
    r: float = 1.0
    g: float = 1.0
    b: float = 1.0
    a: float = 1.0

    def __repr__(self):
        return f"Color({self.r:.2f}, {self.g:.2f}, {self.b:.2f}, {self.a:.2f})"


@dataclass
class Renderable:
    """Marks an entity as visible for rendering."""
    visible: bool = True


class ShapeType:
    """Shape type constants for rendering."""
    TRIANGLE = 0
    QUAD = 1
    CIRCLE = 2


@dataclass
class Shape:
    """Shape type for rendering."""
    type: int = ShapeType.TRIANGLE


# =============================================================================
# World Components
# =============================================================================

@dataclass
class WorldId:
    """Tags which world (0-3) an entity belongs to for viewport rendering."""
    value: int = 0

    def __repr__(self):
        return f"WorldId({self.value})"


# =============================================================================
# Gameplay Components
# =============================================================================

@dataclass
class Health:
    """Health points for damageable entities."""
    current: float = 100.0
    maximum: float = 100.0

    def __repr__(self):
        return f"Health({self.current:.0f}/{self.maximum:.0f})"


@dataclass
class Name:
    """Human-readable name for an entity."""
    value: str = ""

    def __repr__(self):
        return f"Name('{self.value}')"


# =============================================================================
# Physics Components
# =============================================================================

@dataclass
class Ball:
    """Marks an entity as a ball with collision radius."""
    radius: float = 20.0

    def __repr__(self):
        return f"Ball(radius={self.radius})"


@dataclass
class Wall:
    """A solid wall for collision. Position is the center."""
    width: float = 100.0
    height: float = 10.0
    rotation: float = 0.0  # Radians, 0 = axis-aligned

    def __repr__(self):
        return f"Wall({self.width}x{self.height}, rot={self.rotation:.2f})"
