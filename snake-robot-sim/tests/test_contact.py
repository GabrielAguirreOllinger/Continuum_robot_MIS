"""Contact with the post: stable or not, depending on force feedback and delay.

How strongly the robot yields, and so the longest stable delay, depends on the number
of segments. The expectations come from the linear theory in tools/contact_study.py."""
import sys
from pathlib import Path

import numpy as np
import pytest

from snake import compliance as Q, control as C, kinematics as K
from snake.model import Robot

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import contact_study as S  # noqa: E402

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


@pytest.fixture(scope="module")
def loop():
    """Loop gain of the contact loop at the program's yielding gain."""
    return Q.COMPLIANCE * S.loop_stiffness()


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


def test_yielding_lowers_the_force(loop):
    """Without delay the robot settles, and yielding divides the force by 1 + loop gain:
    about 5 with six segments, 1.4 with two."""
    # Cables: the linear theory holds while no cable is slack. A push of 20 mm past the post
    # slackens six cables without yielding (README, Cables), so push only 4 mm past it
    x = .004 if K.CABLES else -.012
    stiff, soft = push(0, gain=0, x=x)[0], push(0, x=x)[0]
    assert np.ptp(stiff) < .02 and np.ptp(soft) < .02
    assert soft.mean() / stiff.mean() == pytest.approx(1 / (1 + loop), rel=.15)


def test_delay_alone_does_not_destabilise():
    f, x = push(.2, gain=0)
    assert np.ptp(f) < .02 and np.ptp(x) < 5e-4


def test_long_delay_with_force_feedback(loop):
    """Unstable well beyond the predicted limit. Where the theory finds no limit within the
    program's range (loop gain below 1, as with two segments), stable at the longest delay."""
    limit = S.critical_delay(loop)
    # Cables: the finer disk chain, which the theory leaves out, is more stable than
    # predicted at four segments (README, Cables), so test further past the prediction
    margin = 1.6 if K.CABLES else 1.4
    if limit < Q.MAX_DELAY / 1.4:
        delay = min(Q.MAX_DELAY, max(.12, margin * limit))
        f, x = push(delay, seconds=max(6, 40 * delay))   # slower growth at longer delays
        if x.min() < 0:
            # The swings have carried the tip round the post, past its surface at 8 mm, to
            # the target. This happens with cables at four segments, where slack cables
            # let the robot swing sideways
            assert K.CABLES and f.max() == 0
        else:
            assert f.min() == 0 and f.max() > .4     # repeatedly leaves and hits the post
            assert np.ptp(x) > .005
    else:
        f, x = push(Q.MAX_DELAY, seconds=10)
        assert np.ptp(f) < .02 and np.ptp(x) < 5e-4


def test_short_delay_stays_stable():
    f, x = push(.02)
    assert np.ptp(f) < .02 and np.ptp(x) < 5e-4


@pytest.mark.parametrize("delay", (.12, .3))
def test_stable_in_free_space_at_any_delay(delay):
    f, x = push(delay, x=.015)                   # stops short of the post
    assert f.max() == 0 and np.ptp(x) < 1e-4
