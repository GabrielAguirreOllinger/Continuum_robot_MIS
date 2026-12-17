import glfw
import numpy as np
import pytest

from snake.inputs import FINE, PAD_MOVE, Gamepad

REST = [0, 0, 0, 0, -1, -1]      # sticks centred, triggers released


def command(axes=REST, *buttons):
    held = [b in buttons for b in range(15)]
    g = Gamepad()
    return g, g.command(1.0, (list(axes), held, held))


def test_rest_gives_no_motion():
    _, c = command([.1, -.1, .1, -.1, -1, -1])       # inside the dead zone
    assert not c.move.any() and not c.point.any() and c.roll == 0
    assert c.body == 0 and not c.relax


def test_sticks_and_buttons():
    g, c = command([1, -1, -1, 1, -1, 1], glfw.GAMEPAD_BUTTON_DPAD_DOWN,
                   glfw.GAMEPAD_BUTTON_DPAD_RIGHT, glfw.GAMEPAD_BUTTON_RIGHT_BUMPER)
    v = PAD_MOVE * g.scale
    assert np.allclose(c.move, [v, v, -v])           # right, up, out
    assert c.point[0] < 0 and c.point[1] < 0         # left, down
    assert c.roll > 0 and c.body == 1 and c.relax


def test_left_trigger_gives_fine_motion():
    g, c = command([1, 0, 0, 0, 1, -1])
    assert c.move[0] == pytest.approx(PAD_MOVE * g.scale * FINE)
