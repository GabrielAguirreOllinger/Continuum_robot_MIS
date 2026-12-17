"""Contact with the post: stable or not, depending on force feedback and delay."""
import numpy as np
import pytest

from snake import compliance as Q, control as C, kinematics as K
from snake.model import Robot

DT = .005
START = K.fk(C.CONTACT_START)


def push(delay, gain=Q.COMPLIANCE, x=-.012, seconds=6):
    """Move the target to x (m) at 30 mm/s, then hold it. The post's surface stops the
    tip at x = 8 mm. Returns force and tip position in the last 1.5 s."""
    robot = Robot(contact=True)
    remote = Q.RemoteControl(robot, DT, gain, delay)
    psi, target = C.CONTACT_START.copy(), START.copy()
    robot.place(psi)
    out = []
    for _ in range(round(seconds / DT)):
        target[0, 3] = max(x, target[0, 3] - .03 * DT)
        psi, _ = C.solve_step(psi, target, DT)
        remote.step(psi)
        out.append([np.linalg.norm(robot.contact_force()), robot.tip()[0, 3]])
    assert not any(w.number for w in robot.data.warning)
    return np.array(out)[-300:].T


def test_load_estimate_sees_only_contact():
    r = Robot(contact=True)
    r.place(C.CONTACT_START)
    r.step(1)
    assert np.abs(Q.contact_load(*r.drives())).max() < 1e-4
    force = np.array([.05, .02, 0])              # a known pull on the tip
    r.data.xfrc_applied[-1, :3] = force
    r.step(3)
    J = K.jacobian(np.r_[r.data.qpos[[1, 0]], r.bends().ravel()])[:3, 2:]
    load, expected = Q.contact_load(*r.drives()), J.T @ force
    assert np.linalg.norm(load - expected) < .05 * np.linalg.norm(expected)


def test_delay_line():
    line = Q.DelayLine(DT)
    assert [line(i, .015) for i in range(6)] == [0, 0, 0, 0, 1, 2]
    assert line(6, 0) == 6


def test_yielding_lowers_the_force():
    stiff, soft = push(0, gain=0)[0], push(0)[0]
    assert np.ptp(stiff) < .02 and np.ptp(soft) < .02
    assert 0 < soft.mean() < .3 * stiff.mean()


def test_delay_alone_does_not_destabilise():
    f, x = push(.2, gain=0)
    assert np.ptp(f) < .02 and np.ptp(x) < 5e-4


def test_delay_with_force_feedback_is_unstable_in_contact():
    f, x = push(.12)
    assert f.min() == 0 and f.max() > .4         # repeatedly leaves and hits the post
    assert np.ptp(x) > .005


def test_short_delay_stays_stable():
    f, x = push(.02)
    assert np.ptp(f) < .02 and np.ptp(x) < 5e-4


@pytest.mark.parametrize("delay", (.12, .3))
def test_stable_in_free_space_at_any_delay(delay):
    f, x = push(delay, x=.015)                   # stops short of the post
    assert f.max() == 0 and np.ptp(x) < 1e-4
