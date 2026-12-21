from types import SimpleNamespace

import glfw
import numpy as np
import pytest

from snake.app import App, DIAGRAM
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


def test_diagram_of_the_controls_is_complete():
    with np.load(DIAGRAM) as f:
        for p in (100, 150, 200):
            for kind in ("s", "c", "sf", "cf"):
                assert f[f"{kind}{p}"].shape == (4 * p, 9.6 * p, 3)
                assert f[f"{kind}{p}"].dtype == np.uint8


def test_options_toggles_the_controls_and_circle_pauses():
    app = SimpleNamespace(help=False, active=True, contact=False)

    def press(button):
        new = [b == button for b in range(15)]
        App.pad_buttons(app, (REST, new, new))
        return app.help, app.active
    assert press(glfw.GAMEPAD_BUTTON_START) == (True, True)
    assert press(glfw.GAMEPAD_BUTTON_START) == (False, True)
    assert press(glfw.GAMEPAD_BUTTON_B) == (False, False)
    assert press(glfw.GAMEPAD_BUTTON_B) == (False, True)
