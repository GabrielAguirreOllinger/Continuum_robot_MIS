"""Axes, labels and the legend of the sticks; the start-up question; image resizing."""
import mujoco
import numpy as np
import pytest

from snake import config, overlay as O
from snake.app import VIEW, camera_axes, resize
from snake.control import Command, Teleop
from snake import kinematics as K
from snake.model import Robot


class Cam:
    def __init__(self, az, el):
        self.azimuth, self.elevation = az, el


def test_direction_names():
    assert O.direction([0, 0, 2]) == "+Z" and O.direction([-1, 0, 0]) == "-X"
    assert O.direction([np.sqrt(3) / 2, -.5, 0]) == "+X -Y"      # 30 degrees off X
    assert O.direction([.95, .3, 0]) == "+X"                      # 17 degrees off X


def rows(view, tip_axis):
    return dict(O.stick_legend(view, tip_axis))


def test_legend_in_a_plain_view():
    """Camera looking along +Y, level: right is +X, up is +Z, into the view is +Y."""
    r = rows(camera_axes(Cam(90, 0)), [0, 0, -1])
    assert r["Left stick right"] == "move +X"
    assert r["Left stick up"] == "move +Z"
    assert r["D-pad up"] == "move +Y"
    # tip pointing down, swung to the right (+X): a turn about -Y by the right-hand rule
    assert r["Right stick right"] == "turn -Y"
    assert "R1" not in r                       # roll does not depend on the view
    assert "D-pad right" not in O.stick_legend(camera_axes(Cam(90, 0)), [0, 0, -1], False)


@pytest.mark.parametrize("az, el", ((90, -15), (60, -25), (150, -10), (-30, 40)))
def test_legend_matches_what_the_controller_does(az, el):
    """Every row names the direction in which the target actually moves or turns."""
    view = camera_axes(Cam(az, el))
    t = Teleop()
    r = rows(view, t.target[:3, 2])
    for cmd, row in ((Command(move=np.array([1e-3, 0, 0])), "Left stick right"),
                     (Command(move=np.array([0, 1e-3, 0])), "Left stick up"),
                     (Command(move=np.array([0, 0, 1e-3])), "D-pad up")):
        before = t.target[:3, 3].copy()
        t.update(cmd, view, .005)
        assert r[row] == "move " + O.direction(t.target[:3, 3] - before)
    for cmd, row in ((Command(point=np.array([1e-3, 0])), "Right stick right"),
                     (Command(point=np.array([0, 1e-3])), "Right stick up")):
        t = Teleop()
        before = t.target[:3, :3].copy()
        t.update(cmd, view, .005)
        turn = K.rotvec(t.target[:3, :3] @ before.T)
        assert r[row] == "turn " + O.direction(turn)


def test_labels_project_onto_the_scene():
    """The point the camera looks at lands in the middle; right and up go right and up."""
    r = Robot()
    scene = mujoco.MjvScene(r.model, 100)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = VIEW
    mujoco.mjv_updateScene(r.model, r.data, mujoco.MjvOption(), None, cam,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    rect = mujoco.MjrRect(0, 0, 1280, 800)
    assert O.project(scene, rect, cam.lookat) == pytest.approx((.5, .5), abs=1e-6)
    ax = camera_axes(cam)
    x, y = O.project(scene, rect, cam.lookat + .01 * ax[:, 0] + .01 * ax[:, 1])
    assert x > .5 and y > .5
    assert O.project(scene, rect, cam.lookat - 2 * cam.distance * ax[:, 2]) is None


def test_world_axes_start_at_the_post_base():
    scene = mujoco.MjvScene(Robot().model, 100)
    origin = O.world_origin(-.26)
    O.add_world_axes(scene, origin)
    assert scene.ngeom == 2                    # X and Y; Z is not drawn
    assert np.allclose([scene.geoms[i].pos for i in range(2)], origin)
    assert [t for t, _, _ in O.axis_labels(origin, np.eye(3), 1, O.WORLD_AXES)] == ["X", "Y"]


def test_resize():
    image = np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8)
    assert np.array_equal(resize(image, 60, 40), image)
    assert resize(image, 30, 20).shape == (20, 30, 3)
    assert (resize(np.full((40, 60, 3), 200, np.uint8), 17, 11) == 200).all()


def test_start_up_question():
    answers = iter(["", "7", "x", "3"])
    said = []
    assert config.ask_segments(lambda q: next(answers), said.append) == 6
    assert config.ask_segments(lambda q: next(answers), said.append) == 3
    assert len(said) == 2                       # two wrong answers, asked again each time

    def eof(q):
        raise EOFError
    assert config.ask_segments(eof) == 6


def test_command_line_and_environment_skip_the_question(monkeypatch):
    def never(*a):
        raise AssertionError("asked")
    monkeypatch.setattr(config, "ask_segments", never)
    assert config.segments_from_args(["--segments", "4"], ask=True) == 4
    monkeypatch.setenv(config.ENV, "5")
    assert config.segments_from_args([], ask=True) == 5
    monkeypatch.delenv(config.ENV)
    assert config.segments_from_args(["--help"], ask=True) == config.DEFAULT_SEGMENTS
    monkeypatch.setattr(config, "ask_segments", lambda: 2)
    assert config.segments_from_args([], ask=True) == 2


def test_question_about_the_lines():
    answers = iter(["", "3", "2", "c", "push-pull", "1"])
    said = []
    ask = lambda: config.ask_lines(lambda q: next(answers), said.append)   # noqa: E731
    assert [ask() for _ in range(5)] == ["push-pull", "cables", "cables", "push-pull",
                                         "push-pull"]
    assert len(said) == 1                       # "3" is no answer

    def eof(q):
        raise EOFError
    assert config.ask_lines(eof) == "push-pull"


def test_command_line_and_environment_skip_the_lines_question(monkeypatch):
    def never(*a):
        raise AssertionError("asked")
    monkeypatch.setattr(config, "ask_lines", never)
    monkeypatch.delenv(config.ENV_LINES, raising=False)
    assert config.lines_from_args(["--lines", "cables"], ask=True) == "cables"
    monkeypatch.setenv(config.ENV_LINES, "cables")
    assert config.lines_from_args([], ask=True) == "cables"
    monkeypatch.delenv(config.ENV_LINES)
    assert config.lines_from_args(["--help"], ask=True) == "push-pull"
    with pytest.raises(SystemExit):
        config.lines_from_args(["--lines", "rope"])
