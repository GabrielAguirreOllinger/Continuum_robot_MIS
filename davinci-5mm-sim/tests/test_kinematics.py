import mujoco
import numpy as np
import pytest

from psm5mm import kinematics as K
from psm5mm.model import build, set_pose

RNG = np.random.default_rng(0)
POSES = RNG.uniform(K.LO, K.HI, (200, 6))


@pytest.fixture(scope="module")
def sim():
    return build(simple=True)


def test_tip_matches_simulator(sim):
    """Our kinematics against MuJoCo's, at the last wrist pivot."""
    m, d = sim
    for q in POSES:
        set_pose(m, d, q)
        pivot = d.joint("wrist_pitch2").xanchor
        assert np.linalg.norm(K.fk(q, tip=0)[:3, 3] - pivot) < 5e-6   # URDF angles are rounded


def test_tool_axis_matches_simulator(sim):
    m, d = sim
    z0 = d.body("PSM1_wrist_pitch2_link")
    set_pose(m, d, np.zeros(6))
    local = z0.xmat.reshape(3, 3).T @ K.fk(np.zeros(6))[:3, 2]
    for q in POSES[:50]:
        set_pose(m, d, q)
        assert np.allclose(z0.xmat.reshape(3, 3) @ local, K.fk(q)[:3, 2], atol=1e-4)


def test_jacobian():
    for q in POSES[:50]:
        T, J = K.fk_jacobian(q)
        for i in range(6):
            e = np.zeros(6)
            e[i] = 1e-6
            num = (K.pose_error(T, K.fk(q + e)) - K.pose_error(T, K.fk(q - e))) / 2e-6
            assert np.allclose(J[:, i], num, atol=1e-6)


def test_full_wrist_bend():
    q = np.array([0, 0, .1, 0, np.pi/4, np.pi/4])
    tilt = np.degrees(np.arccos(-K.fk(q)[2, 2]))
    assert tilt == pytest.approx(62.8, abs=.05)


def test_where_control_is_lost():
    """24 mm insertion, where the wrist sits on the RCM. Not 2 mm as first documented."""
    def worst(ins):
        J = K.fk_jacobian(np.array([0, 0, ins, 0, 0, 0]))[1] * np.r_[[100.]*3, [1.]*3][:, None]
        return np.linalg.svd(J * [1, 1, .01, 1, 1, 1])[1].min()
    depth = np.arange(0, .24, .001)
    assert depth[np.argmin([worst(i) for i in depth])] == pytest.approx(.024, abs=.001)
    assert worst(.060) > .5


def test_wrist_halves_stay_coupled(sim):
    m, d = sim
    set_pose(m, d, [0, 0, .12, 0, 0, 0])
    d.actuator("wrist_pitch").ctrl[0], d.actuator("wrist_yaw").ctrl[0] = .6, -.5
    for _ in range(500):
        mujoco.mj_step(m, d)
    assert abs(d.joint("wrist_pitch").qpos[0] - .6) < .01
    for n in ("pitch", "yaw"):
        a, b = d.joint(f"wrist_{n}1").qpos[0], d.joint(f"wrist_{n}2").qpos[0]
        assert abs(a - b) < np.radians(.05)
