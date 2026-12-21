import numpy as np

from snake import control as C, kinematics as K
from snake.model import Robot

RNG = np.random.default_rng(0)
POSES = RNG.uniform(C.LO, C.HI, (50, K.NPSI))


def test_arc_is_the_matrix_exponential():
    """Eq. (5), by multiplying many small steps. Includes the straight segment."""
    for bx, by in [(0, 0), (1e-3, 0), (.4, -.9), (-1, 1)]:
        n = 2**14
        X = np.array([[0, 0, by, 0], [0, 0, -bx, 0], [-by, bx, 0, K.L], [0, 0, 0, 0]]) / n
        T = np.linalg.matrix_power(np.eye(4) + X + X @ X / 2, n)
        assert np.allclose(T, K.arc(bx, by), atol=1e-8)


def test_jacobian():
    for psi in [*POSES, np.zeros(K.NPSI)]:
        T, J = K.fk(psi), K.jacobian(psi)
        for i, e in enumerate(np.eye(K.NPSI) * 1e-6):
            num = (K.pose_error(T, K.fk(psi + e)) - K.pose_error(T, K.fk(psi - e))) / 2e-6
            assert np.allclose(J[:, i], num, atol=1e-6)


def test_spare_freedoms():
    """2 + 2N coordinates for a 6-dimensional tip pose: 2N - 4 spare motions, 8 for six
    segments and none for two. The Jacobian has full rank at every pose tried."""
    assert K.SPARE == 2 * K.N - 4
    for psi in POSES:
        assert K.NPSI - np.linalg.matrix_rank(K.jacobian(psi), tol=1e-6) == K.SPARE


def test_line_map_matches_the_simulated_lines():
    """Eq. (12). Second-order differences come from straight lines between disks."""
    r = Robot()
    psi = np.zeros(K.NPSI)
    for i in range(2, K.NPSI):
        p = psi.copy()
        p[i] = .02
        r.place(p)
        assert np.allclose(r.data.ten_length - r.rest, K.J_LINES @ p[2:], atol=2e-6)
    for p in POSES[:10]:
        r.place(p)
        assert np.allclose(r.data.ten_length - r.rest, K.line_lengths(p[2:]), atol=1e-4)


def test_arc_model_is_close_to_the_disk_chain():
    """Same bends: the circular-arc model against the simulated chain of disks."""
    r = Robot()
    t = C.Teleop()
    r.place(t.psi)
    assert np.linalg.norm(K.pose_error(K.fk(t.psi), r.tip())[:3]) < 5e-4
