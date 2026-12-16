"""Mouse, keyboard and gamepad -> Command. Uses GLFW only."""
import glfw
import numpy as np

from .control import Command, JAW_HOME
from .kinematics import JAW_HI

SCALES = (.1, .2, .33, .5, 1.0)      # tool motion per hand motion
# Hand motion at scale 1. Tune these to taste
MOUSE_MOVE = 0.0001     # m per mouse count
MOUSE_POINT = 0.004     # rad per mouse count (never scaled)
WHEEL_MOVE = 0.010      # m per wheel notch
KEY_MOVE = 0.06         # m/s
KEY_TURN = 1.0          # rad/s
PAD_MOVE, PAD_TURN = 0.08, 1.5
ROLL_RATE = 2.0         # rad/s
JAW_RATE = 1.0          # rad/s, changes the open position
WHEEL_SMOOTH = 0.06     # s, spreads out each wheel notch
DEADZONE = 0.12


def stick(x):
    """Dead zone, then a gentle curve for fine motion near the centre."""
    m = max(0.0, (abs(x) - DEADZONE) / (1 - DEADZONE))
    return np.sign(x) * m * m


class Inputs:
    def __init__(self, window):
        self.win = window
        self.scale_i = 2
        self.opening = JAW_HOME      # jaw angle when nothing closes it
        self.mouse = np.zeros(2)
        self.wheel = 0.0
        self._last = None
        self._pad_was = []
        self.pad_name = None

    @property
    def scale(self):
        return SCALES[self.scale_i]

    def change_scale(self, step):
        self.scale_i = int(np.clip(self.scale_i + step, 0, len(SCALES) - 1))

    def on_move(self, x, y):
        if self._last is not None:
            self.mouse += (x - self._last[0], y - self._last[1])
        self._last = (x, y)

    def forget_motion(self):
        """Drop motion made while clutched, so the tool does not jump afterwards."""
        self.mouse[:] = 0
        self.wheel = 0.0

    def key(self, *names):
        return any(glfw.get_key(self.win, getattr(glfw, "KEY_" + n)) == glfw.PRESS for n in names)

    def axis(self, plus, minus):
        return float(self.key(plus)) - float(self.key(minus))

    def button(self, b):
        return glfw.get_mouse_button(self.win, b) == glfw.PRESS

    def read_pad(self):
        """Returns (axes, held buttons, newly pressed buttons) or None."""
        for jid in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1):
            if glfw.joystick_present(jid) and glfw.joystick_is_gamepad(jid):
                state = glfw.get_gamepad_state(jid)
                if state:
                    name = glfw.get_gamepad_name(jid)
                    self.pad_name = name.decode() if isinstance(name, bytes) else name
                    held = [bool(b) for b in state.buttons]
                    was = self._pad_was or held       # ignore buttons held at start
                    self._pad_was = held
                    return list(state.axes), held, [h and not w for h, w in zip(held, was)]
        self.pad_name, self._pad_was = None, []
        return None

    def clutched(self, pad):
        return self.key("SPACE") or bool(pad and pad[1][glfw.GAMEPAD_BUTTON_A])

    def command(self, dt, pad):
        """Motion since the last call. Call only while engaged and not clutched."""
        c = Command()
        s = self.scale * (0.3 if self.key("LEFT_SHIFT") else 1.0)
        dx, dy = self.mouse
        self.mouse[:] = 0
        if self.button(glfw.MOUSE_BUTTON_RIGHT):
            c.point += (dx * MOUSE_POINT, -dy * MOUSE_POINT)
        else:
            c.move[:2] += (dx * MOUSE_MOVE * s, -dy * MOUSE_MOVE * s)
        notch = self.wheel * min(1.0, dt / WHEEL_SMOOTH)
        self.wheel -= notch
        c.move[2] += notch * WHEEL_MOVE * s
        c.move += np.array([self.axis("D", "A"), self.axis("W", "S"),
                            self.axis("R", "F")]) * KEY_MOVE * s * dt
        c.point += np.array([self.axis("RIGHT", "LEFT"), self.axis("UP", "DOWN")]) * KEY_TURN * dt
        c.roll += self.axis("E", "Q") * ROLL_RATE * dt
        open_rate = self.axis("X", "Z")
        close = 1.0 if self.button(glfw.MOUSE_BUTTON_LEFT) or self.key("C") else 0.0
        if pad:
            a, held, _ = pad
            c.move += np.array([stick(a[0]), -stick(a[1]),
                                held[glfw.GAMEPAD_BUTTON_DPAD_UP]
                                - held[glfw.GAMEPAD_BUTTON_DPAD_DOWN]]) * PAD_MOVE * s * dt
            c.point += np.array([stick(a[2]), -stick(a[3])]) * PAD_TURN * dt
            c.roll += (held[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER]
                       - held[glfw.GAMEPAD_BUTTON_LEFT_BUMPER]) * ROLL_RATE * dt
            open_rate += held[glfw.GAMEPAD_BUTTON_DPAD_RIGHT] - held[glfw.GAMEPAD_BUTTON_DPAD_LEFT]
            close = max(close, (a[glfw.GAMEPAD_AXIS_RIGHT_TRIGGER] + 1) / 2)
        self.opening = float(np.clip(self.opening + open_rate * JAW_RATE * dt, 0, JAW_HI))
        c.jaw = self.opening * (1 - close)
        return c
