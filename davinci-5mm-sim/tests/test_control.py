import mujoco
import numpy as np
import pytest

from psm5mm import control as C, kinematics as K
from psm5mm.app import VIEW as START_VIEW, camera_axes
from psm5mm.model import build, joint_positions, set_pose

DT = .005


class Cam:
    azimuth, elevation = START_VIEW[2:]


VIEW = camera_axes(Cam)


def cmd(move=(0, 0, 0), point=(0, 0), roll=0., jaw=C.JAW_HOME):
    return C.Command(np.array(move, float), np.array(point, float), roll, jaw)


def drive(t, c, seconds):
    out = [t.q.copy()]
    for _ in range(round(seconds / DT)):
        t.update(c, VIEW, DT)
        out.append(t.q.copy())
    return np.array(out)


def within_limits(qs):
    assert (qs >= C.LO - 1e-9).all() and (qs <= C.HI + 1e-9).all()
    assert (np.abs(np.diff(qs, axis=0)) <= C.MAX_SPEED * DT + 1e-9).all()


@pytest.mark.parametrize("i", range(3))
def test_tip_moves_the_way_the_hand_moves(i):
    t = C.Teleop()
    move = np.zeros(3)
    move[i] = .01 * DT                     # 10 mm in 1 s
    a = K.fk(t.q)
    drive(t, cmd(move), 1)
    err = K.pose_error(a, K.fk(t.q))
    assert np.allclose(VIEW.T @ err[:3], move / DT, atol=1e-4)
    assert np.linalg.norm(err[3:]) < np.radians(.5)      # orientation kept


def test_pointing_keeps_the_tip_still():
    t = C.Teleop()
    a = K.fk(t.q)
    drive(t, cmd(point=(.5 * DT, 0)), 1)
    b = K.fk(t.q)
    assert np.linalg.norm(b[:3, 3] - a[:3, 3]) < 1e-4
    assert VIEW[:, 0] @ b[:3, 2] > .4


def test_clutch_holds_and_does_not_jump():
    t = C.Teleop()
    drive(t, cmd((.1 * DT, 0, 0)), .2)     # released while moving fast
    q = t.q.copy()
    for _ in range(100):
        t.update(cmd((1, 1, 1)), VIEW, DT, engaged=False)
    assert (t.q == q).all()
    drive(t, cmd(), .1)
    assert np.abs(t.q - q).max() < 1e-6


PUSHES = [cmd(np.array(d) * .2 * DT) for d in np.vstack([np.eye(3), -np.eye(3)])] + \
         [cmd(point=(s * 2 * DT, 0)) for s in (1, -1)] + \
         [cmd(point=(0, s * 2 * DT)) for s in (1, -1)] + [cmd(roll=s * 3 * DT) for s in (1, -1)]


@pytest.mark.parametrize("c", PUSHES)
def test_pushing_into_a_limit_settles(c):
    t = C.Teleop()
    qs = drive(t, c, 6)
    within_limits(qs)
    tail = qs[-100:]
    assert np.isfinite(tail).all()
    # no chatter: the joints do not flip direction at speed
    step = np.diff(tail, axis=0)
    flips = (step[1:] * step[:-1] < 0) & (np.abs(step[1:]) > 1e-3 * C.MAX_SPEED * DT)
    assert not flips.any()


@pytest.mark.parametrize("c", PUSHES[6:10])
def test_wrist_limit_barely_drags_the_tip(c):
    t = C.Teleop()
    a = K.fk(t.q)[:3, 3]
    worst = 0
    for _ in range(600):
        t.update(c, VIEW, DT)
        worst = max(worst, np.linalg.norm(K.fk(t.q)[:3, 3] - a))
    assert worst < 1e-3


def test_leaving_a_limit_is_immediate():
    t = C.Teleop()
    drive(t, cmd(VIEW.T @ [0, 0, .1 * DT]), 4)     # pull out to minimum insertion
    assert t.stopped[2]
    z = K.fk(t.q)[2, 3]
    drive(t, cmd(VIEW.T @ [0, 0, -.02 * DT]), .1)  # 2 mm back in
    assert z - K.fk(t.q)[2, 3] > .0014


def test_random_hard_input_is_stable():
    rng = np.random.default_rng(1)
    t = C.Teleop()
    qs = [t.q.copy()]
    for _ in range(40):
        c = cmd(rng.normal(0, .3, 3) * DT, rng.normal(0, 4, 2) * DT, rng.normal(0, 4) * DT)
        qs.extend(drive(t, c, .5)[1:])
    within_limits(np.array(qs))


def test_closed_loop_circle():
    """Handover check: 10 mm radius circle, 3 s a lap, with physics."""
    m, d = build(simple=True)
    t = C.Teleop()
    set_pose(m, d, t.q, t.jaw)
    centre = K.fk(t.q)[:3, 3]
    r, w, err = .01, 2 * np.pi / 3, []
    for k in range(round(6.5 / DT)):
        ph = w * k * DT
        v = r * w * DT * np.array([np.cos(ph), -np.sin(ph), 0])
        t.update(cmd(VIEW.T @ v), VIEW, DT)
        d.ctrl[:] = [*t.q, t.jaw]
        mujoco.mj_step(m, d, 5)
        if k * DT > .5:
            err.append(np.linalg.norm(K.fk(joint_positions(d)[:6])[:3, 3] - t.target[:3, 3]))
    rms = np.sqrt(np.mean(np.square(err)))
    print(f"tracking error {rms*1e3:.2f} mm RMS")
    assert rms < 1e-3
    assert not any(x.number for x in d.warning)
