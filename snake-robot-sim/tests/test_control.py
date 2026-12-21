import numpy as np
import pytest

from snake import control as C, kinematics as K
from snake.app import VIEW as START_VIEW, camera_axes
from snake.model import Robot

DT = .005


class Cam:
    azimuth, elevation = START_VIEW[2:]


VIEW = camera_axes(Cam)


@pytest.fixture(scope="module")
def started():
    return C.Teleop()


@pytest.fixture
def t(started):
    started.reset()
    return started


def cmd(move=(0, 0, 0), point=(0, 0), roll=0., body=0., relax=False):
    return C.Command(np.array(move, float), np.array(point, float), roll, body, relax)


def drive(t, c, seconds):
    out = [t.psi.copy()]
    for _ in range(round(seconds / DT)):
        out.append(t.update(c, VIEW, DT).copy())
    return np.array(out)


def off_target(T, t):
    e = K.pose_error(T, K.fk(t.psi))
    return np.linalg.norm(e[:3]), np.linalg.norm(e[3:])


def within_limits(qs):
    assert (qs >= C.LO - 1e-9).all() and (qs <= C.HI + 1e-9).all()
    assert (np.abs(np.diff(qs, axis=0)) <= C.MAX_SPEED * DT + 1e-9).all()


def test_matches_the_pseudoinverse_formula(t):
    """Away from limits: d = J+ e + (I - J+ J) wish."""
    J = K.jacobian(t.psi)
    target = K.fk(t.psi)
    target[:3, 3] += [1e-5, -2e-5, 1e-5]
    wish = np.r_[0, 0, np.random.default_rng(0).normal(0, 1e-4, K.NPSI - 2)]
    Di = np.diag(1 / C.DAMPING)                 # pseudoinverse in the weighted metric
    Jp = Di @ np.linalg.pinv(J @ Di)
    e = K.pose_error(K.fk(t.psi), target)
    d = C.solve_step(t.psi, target, DT, wish)[0] - t.psi
    expected = Jp @ e + (np.eye(K.NPSI) - Jp @ J) @ wish
    assert np.linalg.norm(d - expected) < .05 * np.linalg.norm(expected)


@pytest.mark.parametrize("i", range(3))
def test_tip_moves_the_way_the_hand_moves(t, i):
    move = np.zeros(3)
    move[i] = .01 * DT                     # 10 mm in 1 s
    a = K.fk(t.psi)
    drive(t, cmd(move), 1)
    err = K.pose_error(a, K.fk(t.psi))
    assert np.allclose(VIEW.T @ err[:3], move / DT, atol=2e-4)
    assert np.linalg.norm(err[3:]) < np.radians(.5)


def test_pointing_and_rolling_keep_the_tip_in_place(t):
    a = K.fk(t.psi)
    drive(t, cmd(point=(0, .4 * DT)), 1)
    drive(t, cmd(roll=.4 * DT), 1)
    pos, ori = off_target(a, t)
    assert pos < 2e-4 and ori > .4


@pytest.mark.skipif(not C.REDUNDANT, reason="no spare freedoms")
@pytest.mark.parametrize("side", (1, -1))
def test_body_moves_while_the_tip_stays(t, side):
    """The redundancy at work."""
    a, mid = K.fk(t.psi), K.frames(t.psi)[C.BODY_SEGMENT][:3, 3]
    worst = [0, 0]
    for _ in range(400):
        t.update(cmd(body=side), VIEW, DT)
        worst = np.maximum(worst, off_target(a, t))
    assert np.linalg.norm(K.frames(t.psi)[C.BODY_SEGMENT][:3, 3] - mid) > .005
    assert worst[0] < 2e-4 and worst[1] < np.radians(.5)
    shape = t.psi.copy()
    drive(t, cmd(), 1)                                   # the new shape is kept
    assert np.abs(t.psi - shape).max() < .01
    energy = np.sum(shape[2:]**2)
    drive(t, cmd(relax=True), 4)                         # until it is released
    assert np.sum(t.psi[2:]**2) < energy
    assert off_target(a, t)[0] < 2e-4


@pytest.mark.skipif(C.REDUNDANT, reason="only without spare freedoms")
def test_body_controls_do_nothing_without_spare_freedoms(t):
    """With two segments the tip pose fixes the body shape."""
    psi = t.psi.copy()
    drive(t, cmd(body=1), 1)
    drive(t, cmd(relax=True), 1)
    assert np.abs(t.psi - psi).max() < 1e-9


def test_clutch_holds_and_does_not_jump(t):
    t.relaxing = False
    drive(t, cmd((.1 * DT, 0, 0)), .2)
    t.hold()
    psi = t.psi.copy()
    drive(t, cmd(), .2)
    assert np.abs(t.psi - psi).max() < 1e-4


PUSHES = [cmd(np.array(d) * .1 * DT) for d in np.vstack([np.eye(3), -np.eye(3)])] + \
         [cmd(point=(s * 1.5 * DT, 0)) for s in (1, -1)] + \
         [cmd(point=(0, s * 1.5 * DT)) for s in (1, -1)] + \
         [cmd(roll=s * 2 * DT) for s in (1, -1)] + [cmd(body=s) for s in (1, -1)]


@pytest.mark.parametrize("c", PUSHES)
def test_pushing_into_a_limit_settles(t, c):
    """Held against a limit, the robot comes to rest. Rolling past the shaft's stop twists
    the body until its bends are used up too: about 12 s with three segments."""
    qs = drive(t, c, 20)
    within_limits(qs)
    step = np.diff(qs[-200:], axis=0)
    flips = (step[1:] * step[:-1] < 0) & (np.abs(step[1:]) > .02 * C.MAX_SPEED * DT)
    assert not flips.any()


def test_random_hard_input_is_stable(t):
    rng = np.random.default_rng(1)
    r = Robot()
    r.place(t.psi)
    qs = [t.psi.copy()]
    for _ in range(40):
        c = cmd(rng.normal(0, .1, 3) * DT, rng.normal(0, 2, 2) * DT, rng.normal(0, 2) * DT,
                rng.integers(-1, 2))
        for _ in range(50):
            qs.append(t.update(c, VIEW, DT).copy())
            r.command(t.psi)
            r.step(DT)
            assert np.linalg.norm(K.pose_error(K.fk(t.psi), r.tip())[:3]) < .05
    within_limits(np.array(qs))
    r.step(1)                        # at rest, the robot is where the model says
    assert np.linalg.norm(K.pose_error(K.fk(t.psi), r.tip())[:3]) < .003
    assert not any(x.number for x in r.data.warning)


def lap_error(t, compensate):
    """15 mm radius circle, 6 s, constant orientation. RMS tip error of the robot."""
    t.reset()
    r = Robot(compensate)
    r.place(t.psi)
    w, err = 2 * np.pi / 6, []
    for k in range(round(6.5 / DT)):
        ph = w * k * DT
        v = .015 * w * DT * np.array([np.cos(ph), np.sin(ph), 0])
        t.update(cmd(VIEW.T @ v), VIEW, DT)
        r.command(t.psi)
        r.step(DT)
        if k * DT > .5:
            e = K.pose_error(t.target, r.tip())
            err.append([np.linalg.norm(e[:3]) * 1e3, np.degrees(np.linalg.norm(e[3:]))])
    return np.sqrt(np.mean(np.square(err), axis=0))


def test_compensation_improves_tracking(t):
    on, off = lap_error(t, True), lap_error(t, False)
    print(f"RMS error with compensation {on[0]:.2f} mm, {on[1]:.2f} deg; "
          f"without {off[0]:.2f} mm, {off[1]:.2f} deg")
    assert on[0] < 1.0 and on[1] < 1.0
    assert off[0] > 2 * on[0] and off[1] > 2 * on[1]
