"""
Human Player Wrapper

Enables human play testing of ECS environments with keyboard input
and a visual overlay showing only the mapped keys.
"""

from dataclasses import dataclass, field
from typing import List, Set, Optional, TYPE_CHECKING
import time
import numpy as np
import warp as wp
import pyglet
from pyglet import shapes, text
from pyglet.window import key as pyglet_key
import pyglet.gl as gl

if TYPE_CHECKING:
    from core.environment import Environment

# Visual constants
KEY_SIZE = 50
KEY_GAP = 8
KEY_PADDING = 10
BG_COLOR = (40, 40, 50, 200)
KEY_COLOR = (60, 60, 70)
KEY_PRESSED_COLOR = (80, 120, 160)
GLOW_COLOR = (0, 200, 255)
TEXT_COLOR = (200, 200, 210, 255)


@dataclass
class KeyBinding:
    """Maps a keyboard key to an action value."""
    key: int              # pyglet key code (e.g., key.W)
    label: str            # Display label (e.g., "W", "UP")
    action_index: int     # Index into action array
    value: float          # Value when pressed
    default: float = 0.0  # Value when not pressed


@dataclass
class _KeyVisual:
    """Internal: visual representation of a bound key."""
    binding: KeyBinding
    x: float
    y: float
    glow_rect: Optional[shapes.Rectangle] = None
    key_rect: Optional[shapes.Rectangle] = None
    label_obj: Optional[text.Label] = None


class HumanPlayer:
    """
    Wrapper for human-playable single-world environments.

    Captures keyboard input, maps it to actions, and renders
    a compact keyboard overlay showing only the bound keys.

    Usage:
        bindings = [
            KeyBinding(key.W, "W", action_index=0, value=1.0),
            KeyBinding(key.S, "S", action_index=0, value=-1.0),
        ]
        player = HumanPlayer(env, bindings, action_size=1)
        player.run()
    """

    def __init__(
        self,
        env: "Environment",
        bindings: List[KeyBinding],
        action_size: int,
        keyboard_height: int = 70,
    ):
        """
        Args:
            env: Environment with render=True and num_worlds=1
            bindings: List of key-to-action mappings
            action_size: Size of the action array
            keyboard_height: Height of keyboard overlay in pixels
        """
        self.env = env
        self.bindings = bindings
        self.action_size = action_size
        self.keyboard_height = keyboard_height

        # Track pressed keys
        self._pressed_keys: Set[int] = set()

        # Build key lookup
        self._key_to_binding = {b.key: b for b in bindings}

        # Visual elements
        self._key_visuals: List[_KeyVisual] = []
        self._overlay_batch = pyglet.graphics.Batch()
        self._bg_rect: Optional[shapes.Rectangle] = None

        # Setup overlay and events
        self._setup_overlay()
        self._setup_events()

    def _setup_overlay(self) -> None:
        """Create keyboard overlay visuals."""
        renderer = self.env._renderer

        # Calculate layout - center keys horizontally
        total_width = len(self.bindings) * (KEY_SIZE + KEY_GAP) - KEY_GAP
        start_x = (renderer.width - total_width) / 2
        y = KEY_PADDING

        # Background bar
        self._bg_rect = shapes.Rectangle(
            0, 0,
            renderer.width, self.keyboard_height,
            color=BG_COLOR[:3],
            batch=self._overlay_batch,
        )
        self._bg_rect.opacity = BG_COLOR[3]

        # Create visuals for each binding
        x = start_x
        for binding in self.bindings:
            visual = _KeyVisual(binding=binding, x=x, y=y)

            # Glow rectangle (behind key, initially invisible)
            glow_pad = 4
            visual.glow_rect = shapes.Rectangle(
                x - glow_pad, y - glow_pad,
                KEY_SIZE + glow_pad * 2, KEY_SIZE + glow_pad * 2,
                color=GLOW_COLOR,
                batch=self._overlay_batch,
            )
            visual.glow_rect.opacity = 0

            # Key rectangle
            visual.key_rect = shapes.Rectangle(
                x, y, KEY_SIZE, KEY_SIZE,
                color=KEY_COLOR,
                batch=self._overlay_batch,
            )

            # Label
            visual.label_obj = text.Label(
                binding.label,
                font_name="Arial",
                font_size=14,
                x=x + KEY_SIZE / 2,
                y=y + KEY_SIZE / 2,
                anchor_x="center",
                anchor_y="center",
                color=TEXT_COLOR,
                batch=self._overlay_batch,
            )

            self._key_visuals.append(visual)
            x += KEY_SIZE + KEY_GAP

        # Register draw callback
        renderer._renderer.render_2d_callbacks.append(self._draw_overlay)

    def _setup_events(self) -> None:
        """Register keyboard event handlers."""
        warp_renderer = self.env._renderer._renderer

        # Register key press callback via warp's system (handles arrow keys properly)
        def on_key_press(symbol, modifiers):
            self._handle_key_press(symbol)
            return None  # Don't consume event

        warp_renderer.register_key_press_callback(on_key_press)

        # For key release, we need to use the pyglet window directly
        window = warp_renderer.window

        @window.event
        def on_key_release(symbol, modifiers):
            self._handle_key_release(symbol)

    def _handle_key_press(self, symbol: int) -> None:
        """Handle key press event."""
        if symbol in self._key_to_binding:
            self._pressed_keys.add(symbol)
            self._update_key_visual(symbol, pressed=True)

    def _handle_key_release(self, symbol: int) -> None:
        """Handle key release event."""
        if symbol in self._key_to_binding:
            self._pressed_keys.discard(symbol)
            self._update_key_visual(symbol, pressed=False)

    def _update_key_visual(self, symbol: int, pressed: bool) -> None:
        """Update visual state of a key."""
        for visual in self._key_visuals:
            if visual.binding.key == symbol:
                if pressed:
                    visual.glow_rect.opacity = 120
                    visual.key_rect.color = KEY_PRESSED_COLOR
                else:
                    visual.glow_rect.opacity = 0
                    visual.key_rect.color = KEY_COLOR
                break

    def _draw_overlay(self) -> None:
        """Draw the keyboard overlay (called by renderer)."""
        renderer = self.env._renderer

        # Setup 2D rendering state
        gl.glViewport(0, 0, renderer.width, renderer.height)

        # Enable blending for transparency
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        # Disable depth test for 2D overlay
        gl.glDisable(gl.GL_DEPTH_TEST)

        self._overlay_batch.draw()

        # Restore state
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)

    def _compute_actions(self) -> wp.array:
        """Build action array from current key states."""
        actions = np.zeros(self.action_size, dtype=np.float32)

        # Only set values for pressed keys (don't overwrite with defaults)
        for binding in self.bindings:
            if binding.key in self._pressed_keys:
                actions[binding.action_index] = binding.value

        return wp.array(actions, device=self.env.device)

    def run(self, target_fps: int = 60) -> None:
        """
        Main game loop - blocking.

        Runs until window is closed. Handles:
        - Keyboard input → actions
        - Environment step
        - Rendering with keyboard overlay
        - Auto-reset on episode done

        Args:
            target_fps: Target frames per second (default 60)
        """
        obs = self.env.reset()
        frame_time = 1.0 / target_fps

        while self.env.is_running():
            frame_start = time.perf_counter()

            # Convert key states to actions
            actions = self._compute_actions()

            # Step environment
            obs, reward, done = self.env.step(actions)

            # Render frame (includes overlay via callback)
            self.env.render()

            # Auto-reset if episode ended
            if done.numpy()[0]:
                obs = self.env.reset()

            # Frame rate limiting
            elapsed = time.perf_counter() - frame_start
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
