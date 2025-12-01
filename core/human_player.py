"""
Human Player Wrapper

Enables human play testing of ECS environments with keyboard input
and a full TKL keyboard overlay showing all keys with bound keys highlighted.
"""

from dataclasses import dataclass, field
from typing import List, Set, Dict, Optional, TYPE_CHECKING
import time
import numpy as np
import warp as wp
import pyglet
from pyglet import shapes, text
from pyglet.window import key
import pyglet.gl as gl

if TYPE_CHECKING:
    from core.environment import Environment

# Keyboard layout constants
KEYBOARD_HEIGHT = 340  # Height needed for full TKL keyboard
KEY_SIZE = 44
KEY_GAP = 4
KEY_PADDING = 10

# Colors
BG_COLOR = (30, 30, 40, 230)
KEY_COLOR = (60, 60, 70)
KEY_PRESSED_COLOR = (80, 120, 160)
KEY_BOUND_COLOR = (70, 90, 70)  # Slight green tint for bound keys
KEY_BOUND_PRESSED_COLOR = (60, 160, 80)  # Green when pressed
GLOW_COLOR = (0, 200, 255)
BOUND_GLOW_COLOR = (0, 255, 100)  # Green glow for bound keys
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
class _KeyDef:
    """Definition of a keyboard key for visual layout."""
    symbol: int
    label: str
    x: float
    y: float
    width: float = KEY_SIZE
    height: float = KEY_SIZE
    is_bound: bool = False
    # Rendering objects
    glow_rect: Optional[shapes.Rectangle] = field(default=None, repr=False)
    key_rect: Optional[shapes.Rectangle] = field(default=None, repr=False)
    label_obj: Optional[text.Label] = field(default=None, repr=False)


def _build_keyboard_layout(window_width: int, window_height: int, bound_keys: Set[int]) -> List[_KeyDef]:
    """Build TKL keyboard layout with positions, centered in window at TOP."""
    keys = []

    # Calculate offset to center keyboard horizontally
    keyboard_width = 810  # Approximate width of TKL layout
    x_offset = (window_width - keyboard_width) / 2

    # Position keyboard at TOP of window (just below top edge)
    # y_base is the TOP row of the keyboard
    y_base = window_height - KEY_PADDING - KEY_SIZE

    # Row 0: Function row (Esc + F1-F12)
    y = y_base
    x = x_offset

    # Escape
    keys.append(_KeyDef(key.ESCAPE, "Esc", x, y, is_bound=key.ESCAPE in bound_keys))
    x += KEY_SIZE + KEY_GAP * 4

    # F1-F4
    for i, sym in enumerate([key.F1, key.F2, key.F3, key.F4]):
        keys.append(_KeyDef(sym, f"F{i+1}", x, y, is_bound=sym in bound_keys))
        x += KEY_SIZE + KEY_GAP
    x += KEY_GAP * 2

    # F5-F8
    for i, sym in enumerate([key.F5, key.F6, key.F7, key.F8]):
        keys.append(_KeyDef(sym, f"F{i+5}", x, y, is_bound=sym in bound_keys))
        x += KEY_SIZE + KEY_GAP
    x += KEY_GAP * 2

    # F9-F12
    for i, sym in enumerate([key.F9, key.F10, key.F11, key.F12]):
        keys.append(_KeyDef(sym, f"F{i+9}", x, y, is_bound=sym in bound_keys))
        x += KEY_SIZE + KEY_GAP

    # Nav cluster positions
    nav_x_start = x_offset + 13 * (KEY_SIZE + KEY_GAP) + (KEY_SIZE * 2 + KEY_GAP) + KEY_GAP * 3

    # Row 1: Number row
    y = y_base - (KEY_SIZE + KEY_GAP)
    x = x_offset

    num_row = [
        (key.GRAVE, "`"), (key._1, "1"), (key._2, "2"), (key._3, "3"),
        (key._4, "4"), (key._5, "5"), (key._6, "6"), (key._7, "7"),
        (key._8, "8"), (key._9, "9"), (key._0, "0"), (key.MINUS, "-"),
        (key.EQUAL, "="),
    ]
    for sym, label in num_row:
        keys.append(_KeyDef(sym, label, x, y, is_bound=sym in bound_keys))
        x += KEY_SIZE + KEY_GAP

    # Backspace (2u)
    bksp_w = KEY_SIZE * 2 + KEY_GAP
    keys.append(_KeyDef(key.BACKSPACE, "Bksp", x, y, width=bksp_w, is_bound=key.BACKSPACE in bound_keys))

    # Nav cluster row 1
    x = nav_x_start
    keys.append(_KeyDef(key.INSERT, "Ins", x, y, is_bound=key.INSERT in bound_keys))
    x += KEY_SIZE + KEY_GAP
    keys.append(_KeyDef(key.HOME, "Hm", x, y, is_bound=key.HOME in bound_keys))
    x += KEY_SIZE + KEY_GAP
    keys.append(_KeyDef(key.PAGEUP, "PU", x, y, is_bound=key.PAGEUP in bound_keys))

    # Row 2: Tab row
    y = y_base - 2 * (KEY_SIZE + KEY_GAP)
    x = x_offset

    tab_w = int(KEY_SIZE * 1.5)
    keys.append(_KeyDef(key.TAB, "Tab", x, y, width=tab_w, is_bound=key.TAB in bound_keys))
    x += tab_w + KEY_GAP

    qwerty_row = [
        (key.Q, "Q"), (key.W, "W"), (key.E, "E"), (key.R, "R"), (key.T, "T"),
        (key.Y, "Y"), (key.U, "U"), (key.I, "I"), (key.O, "O"), (key.P, "P"),
        (key.BRACKETLEFT, "["), (key.BRACKETRIGHT, "]"),
    ]
    for sym, label in qwerty_row:
        keys.append(_KeyDef(sym, label, x, y, is_bound=sym in bound_keys))
        x += KEY_SIZE + KEY_GAP

    keys.append(_KeyDef(key.BACKSLASH, "\\", x, y, width=tab_w, is_bound=key.BACKSLASH in bound_keys))

    # Nav cluster row 2
    x = nav_x_start
    keys.append(_KeyDef(key.DELETE, "Del", x, y, is_bound=key.DELETE in bound_keys))
    x += KEY_SIZE + KEY_GAP
    keys.append(_KeyDef(key.END, "End", x, y, is_bound=key.END in bound_keys))
    x += KEY_SIZE + KEY_GAP
    keys.append(_KeyDef(key.PAGEDOWN, "PD", x, y, is_bound=key.PAGEDOWN in bound_keys))

    # Row 3: Caps row
    y = y_base - 3 * (KEY_SIZE + KEY_GAP)
    x = x_offset

    caps_w = int(KEY_SIZE * 1.75)
    keys.append(_KeyDef(key.CAPSLOCK, "Caps", x, y, width=caps_w, is_bound=key.CAPSLOCK in bound_keys))
    x += caps_w + KEY_GAP

    home_row = [
        (key.A, "A"), (key.S, "S"), (key.D, "D"), (key.F, "F"), (key.G, "G"),
        (key.H, "H"), (key.J, "J"), (key.K, "K"), (key.L, "L"),
        (key.SEMICOLON, ";"), (key.APOSTROPHE, "'"),
    ]
    for sym, label in home_row:
        keys.append(_KeyDef(sym, label, x, y, is_bound=sym in bound_keys))
        x += KEY_SIZE + KEY_GAP

    enter_w = int(KEY_SIZE * 2.25)
    keys.append(_KeyDef(key.RETURN, "Enter", x, y, width=enter_w, is_bound=key.RETURN in bound_keys))

    # Row 4: Shift row
    y = y_base - 4 * (KEY_SIZE + KEY_GAP)
    x = x_offset

    lshift_w = int(KEY_SIZE * 2.25)
    keys.append(_KeyDef(key.LSHIFT, "Shift", x, y, width=lshift_w, is_bound=key.LSHIFT in bound_keys))
    x += lshift_w + KEY_GAP

    bottom_row = [
        (key.Z, "Z"), (key.X, "X"), (key.C, "C"), (key.V, "V"), (key.B, "B"),
        (key.N, "N"), (key.M, "M"), (key.COMMA, ","), (key.PERIOD, "."),
        (key.SLASH, "/"),
    ]
    for sym, label in bottom_row:
        keys.append(_KeyDef(sym, label, x, y, is_bound=sym in bound_keys))
        x += KEY_SIZE + KEY_GAP

    rshift_w = int(KEY_SIZE * 2.75)
    keys.append(_KeyDef(key.RSHIFT, "Shift", x, y, width=rshift_w, is_bound=key.RSHIFT in bound_keys))

    # Arrow Up
    x = nav_x_start + KEY_SIZE + KEY_GAP
    keys.append(_KeyDef(key.UP, "^", x, y, is_bound=key.UP in bound_keys))

    # Row 5: Bottom row
    y = y_base - 5 * (KEY_SIZE + KEY_GAP)
    x = x_offset

    ctrl_w = int(KEY_SIZE * 1.25)
    keys.append(_KeyDef(key.LCTRL, "Ctrl", x, y, width=ctrl_w, is_bound=key.LCTRL in bound_keys))
    x += ctrl_w + KEY_GAP
    keys.append(_KeyDef(key.LWINDOWS, "Win", x, y, width=ctrl_w, is_bound=key.LWINDOWS in bound_keys))
    x += ctrl_w + KEY_GAP
    keys.append(_KeyDef(key.LALT, "Alt", x, y, width=ctrl_w, is_bound=key.LALT in bound_keys))
    x += ctrl_w + KEY_GAP

    space_w = int(KEY_SIZE * 6.25)
    keys.append(_KeyDef(key.SPACE, "Space", x, y, width=space_w, is_bound=key.SPACE in bound_keys))
    x += space_w + KEY_GAP

    keys.append(_KeyDef(key.RALT, "Alt", x, y, width=ctrl_w, is_bound=key.RALT in bound_keys))
    x += ctrl_w + KEY_GAP
    keys.append(_KeyDef(key.RWINDOWS, "Win", x, y, width=ctrl_w, is_bound=key.RWINDOWS in bound_keys))
    x += ctrl_w + KEY_GAP
    keys.append(_KeyDef(key.MENU, "Menu", x, y, width=ctrl_w, is_bound=key.MENU in bound_keys))
    x += ctrl_w + KEY_GAP
    keys.append(_KeyDef(key.RCTRL, "Ctrl", x, y, width=ctrl_w, is_bound=key.RCTRL in bound_keys))

    # Arrow keys: Left, Down, Right
    x = nav_x_start
    keys.append(_KeyDef(key.LEFT, "<", x, y, is_bound=key.LEFT in bound_keys))
    x += KEY_SIZE + KEY_GAP
    keys.append(_KeyDef(key.DOWN, "v", x, y, is_bound=key.DOWN in bound_keys))
    x += KEY_SIZE + KEY_GAP
    keys.append(_KeyDef(key.RIGHT, ">", x, y, is_bound=key.RIGHT in bound_keys))

    return keys


class HumanPlayer:
    """
    Wrapper for human-playable single-world environments.

    Displays a full TKL keyboard overlay with bound keys highlighted.
    Captures keyboard input and maps it to actions.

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
    ):
        """
        Args:
            env: Environment with render=True and num_worlds=1
            bindings: List of key-to-action mappings
            action_size: Size of the action array
        """
        self.env = env
        self.bindings = bindings
        self.action_size = action_size

        # Store dimensions (using Environment's facade properties)
        self._game_width = env.render_width
        self._game_height = env.render_height
        self._window_width = self._game_width
        self._window_height = self._game_height + KEYBOARD_HEIGHT

        # Track pressed keys
        self._pressed_keys: Set[int] = set()

        # Reward tracking
        self._episode_reward: float = 0.0
        self._reward_label: Optional[text.Label] = None

        # Build key lookup
        self._key_to_binding = {b.key: b for b in bindings}
        self._bound_keys = set(self._key_to_binding.keys())

        # Visual elements
        self._keys: List[_KeyDef] = []
        self._key_map: Dict[int, _KeyDef] = {}
        self._overlay_batch = pyglet.graphics.Batch()
        self._bg_rect: Optional[shapes.Rectangle] = None

        # Resize window and offset game viewport to make room for keyboard
        self._setup_window_layout()

        # Setup overlay and events
        self._setup_overlay()
        self._setup_events()

    def _setup_window_layout(self) -> None:
        """Configure window size and game viewport position."""
        renderer = self.env.renderer

        # Resize window to add space for keyboard at bottom
        renderer.set_window_size(self._window_width, self._window_height)

        # Offset the game tile viewport to render above keyboard area
        renderer.set_tile_position(tile_id=0, x=0, y=KEYBOARD_HEIGHT)

    def _setup_overlay(self) -> None:
        """Create full keyboard overlay visuals."""
        # Background panel at bottom of window
        self._bg_rect = shapes.Rectangle(
            0, 0,
            self._window_width, KEYBOARD_HEIGHT,
            color=BG_COLOR[:3],
            batch=self._overlay_batch,
        )
        self._bg_rect.opacity = BG_COLOR[3]

        # Build keyboard layout centered in keyboard area at bottom of window
        self._keys = _build_keyboard_layout(self._window_width, KEYBOARD_HEIGHT, self._bound_keys)
        self._key_map = {k.symbol: k for k in self._keys}

        # Create rendering objects for each key
        for k in self._keys:
            glow_pad = 3

            # Glow rectangle (behind key, initially invisible)
            glow_color = BOUND_GLOW_COLOR if k.is_bound else GLOW_COLOR
            k.glow_rect = shapes.Rectangle(
                k.x - glow_pad, k.y - glow_pad,
                k.width + glow_pad * 2, k.height + glow_pad * 2,
                color=glow_color,
                batch=self._overlay_batch,
            )
            k.glow_rect.opacity = 0

            # Key rectangle
            key_color = KEY_BOUND_COLOR if k.is_bound else KEY_COLOR
            k.key_rect = shapes.Rectangle(
                k.x, k.y, k.width, k.height,
                color=key_color,
                batch=self._overlay_batch,
            )

            # Label
            k.label_obj = text.Label(
                k.label,
                font_name="Arial",
                font_size=11,
                x=k.x + k.width / 2,
                y=k.y + k.height / 2,
                anchor_x="center",
                anchor_y="center",
                color=TEXT_COLOR,
                batch=self._overlay_batch,
            )

        # Reward indicator (top-right of keyboard area)
        self._reward_label = text.Label(
            "Reward: 0",
            font_name="Arial Bold",
            font_size=14,
            x=self._window_width - KEY_PADDING,
            y=KEYBOARD_HEIGHT - KEY_PADDING,
            anchor_x="right",
            anchor_y="top",
            color=(100, 220, 100, 255),
            batch=self._overlay_batch,
        )

        # Register draw callback
        self.env.renderer.add_overlay_callback(self._draw_overlay)

    def _setup_events(self) -> None:
        """Register keyboard event handlers."""
        renderer = self.env.renderer

        # Register key press callback
        def on_key_press(symbol, modifiers):
            self._handle_key_press(symbol)
            return None

        renderer.register_key_press_callback(on_key_press)

        # Register key release callback
        def on_key_release(symbol, modifiers):
            self._handle_key_release(symbol)

        renderer.register_key_release_callback(on_key_release)

    def _handle_key_press(self, symbol: int) -> None:
        """Handle key press event."""
        self._pressed_keys.add(symbol)
        self._update_key_visual(symbol, pressed=True)

    def _handle_key_release(self, symbol: int) -> None:
        """Handle key release event."""
        self._pressed_keys.discard(symbol)
        self._update_key_visual(symbol, pressed=False)

    def _update_key_visual(self, symbol: int, pressed: bool) -> None:
        """Update visual state of a key."""
        if symbol not in self._key_map:
            return

        k = self._key_map[symbol]
        if pressed:
            k.glow_rect.opacity = 150 if k.is_bound else 100
            k.key_rect.color = KEY_BOUND_PRESSED_COLOR if k.is_bound else KEY_PRESSED_COLOR
        else:
            k.glow_rect.opacity = 0
            k.key_rect.color = KEY_BOUND_COLOR if k.is_bound else KEY_COLOR

    def _draw_overlay(self) -> None:
        """Draw the keyboard overlay (called by renderer)."""
        # Set viewport to full window for 2D overlay
        gl.glViewport(0, 0, self._window_width, self._window_height)

        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glDisable(gl.GL_DEPTH_TEST)

        # Pyglet's batch uses its own shader with orthographic projection
        self._overlay_batch.draw()

        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)

    def _compute_actions(self) -> wp.array:
        """Build action array from current key states."""
        actions = np.zeros(self.action_size, dtype=np.float32)

        for binding in self.bindings:
            if binding.key in self._pressed_keys:
                actions[binding.action_index] = binding.value

        return wp.array(actions, device=self.env.device)

    def run(self, target_fps: int = 60) -> None:
        """
        Main game loop - blocking.

        Args:
            target_fps: Target frames per second (default 60)
        """
        obs = self.env.reset()
        self._episode_reward = 0.0
        frame_time = 1.0 / target_fps

        while self.env.is_running():
            frame_start = time.perf_counter()

            actions = self._compute_actions()
            obs, reward, done = self.env.step(actions)

            # Accumulate reward and update display
            step_reward = float(reward.numpy()[0])
            self._episode_reward += step_reward
            self._reward_label.text = f"Reward: {self._episode_reward:.1f}"

            # Set viewport for 3D scene to render above keyboard area
            gl.glViewport(0, KEYBOARD_HEIGHT, self._game_width, self._game_height)

            self.env.render()

            if done.numpy()[0]:
                obs = self.env.reset()
                self._episode_reward = 0.0

            elapsed = time.perf_counter() - frame_start
            sleep_time = frame_time - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
