"""Gamepad -> Command. Uses GLFW only. The mouse only moves the view (see app.py)."""
import glfw
import numpy as np

from .control import Command

SCALES = (.1, .2, .33, .5, 1.0)      # tool motion per stick motion
FINE = 0.3              # extra scaling while the left trigger is fully pressed
# Speeds at full stick and scale 1. Tune these to taste
PAD_MOVE = 0.08         # m/s
PAD_TURN = 2.0          # rad/s
ROLL_RATE = 2.0         # rad/s
DEADZONE = 0.12


def stick(x):
    """Dead zone, then a gentle curve for fine motion near the centre."""
    m = max(0.0, (abs(x) - DEADZONE) / (1 - DEADZONE))
    return np.sign(x) * m * m


class Gamepad:
    def __init__(self):
        self.scale_i = 2
        self.name = None
        self.problem = "no gamepad found"   # shown while there is no name
        self._was = []

    @property
    def scale(self):
        return SCALES[self.scale_i]

    def change_scale(self, step):
        self.scale_i = int(np.clip(self.scale_i + step, 0, len(SCALES) - 1))

    def read(self):
        """Returns (axes, held buttons, newly pressed buttons), or None without a gamepad."""
        for jid in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1):
            if glfw.joystick_present(jid) and glfw.joystick_is_gamepad(jid):
                state = glfw.get_gamepad_state(jid)
                if state:
                    name = glfw.get_gamepad_name(jid)
                    self.name = name.decode() if isinstance(name, bytes) else name
                    held = [bool(b) for b in state.buttons]
                    was = self._was or held       # ignore buttons held at start
                    self._was = held
                    return list(state.axes), held, [h and not w for h, w in zip(held, was)]
        self.name, self._was = None, []
        self.problem = "no gamepad found"
        for jid in range(glfw.JOYSTICK_1, glfw.JOYSTICK_LAST + 1):
            if glfw.joystick_present(jid):       # seen, but its button layout is unknown
                name = glfw.get_joystick_name(jid)
                name = name.decode() if isinstance(name, bytes) else name
                self.problem = f"unknown gamepad: {name} {glfw.get_joystick_guid(jid)}"
        return None

    @staticmethod
    def clutched(pad):
        return bool(pad and pad[1][glfw.GAMEPAD_BUTTON_A])

    def command(self, dt, pad):
        """Motion during dt. Call only while not paused and not clutched."""
        a, held, _ = pad

        def pair(plus, minus):
            return float(held[plus]) - float(held[minus])

        fine = (a[glfw.GAMEPAD_AXIS_LEFT_TRIGGER] + 1) / 2
        s = self.scale * (1 - fine * (1 - FINE))
        c = Command()
        c.move = np.array([stick(a[glfw.GAMEPAD_AXIS_LEFT_X]), -stick(a[glfw.GAMEPAD_AXIS_LEFT_Y]),
                           pair(glfw.GAMEPAD_BUTTON_DPAD_UP, glfw.GAMEPAD_BUTTON_DPAD_DOWN)
                           ]) * PAD_MOVE * s * dt
        c.point = np.array([stick(a[glfw.GAMEPAD_AXIS_RIGHT_X]),
                            -stick(a[glfw.GAMEPAD_AXIS_RIGHT_Y])]) * PAD_TURN * s * dt
        c.roll = pair(glfw.GAMEPAD_BUTTON_RIGHT_BUMPER,
                      glfw.GAMEPAD_BUTTON_LEFT_BUMPER) * ROLL_RATE * s * dt
        c.body = pair(glfw.GAMEPAD_BUTTON_DPAD_RIGHT, glfw.GAMEPAD_BUTTON_DPAD_LEFT)
        c.relax = a[glfw.GAMEPAD_AXIS_RIGHT_TRIGGER] > 0
        return c
