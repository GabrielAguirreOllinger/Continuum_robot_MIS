"""Kinematics of a multi-segment snake robot. Units: m, rad.

Equation numbers refer to Dupont et al., "Continuum robots for medical
interventions", Proc. IEEE 110(7), 2022, as numbered in the project's summary.

Configuration psi = [base rotation, insertion, bx1, by1, ..., bxN, byN].
The number of segments N is chosen at start-up, see config.py.
bx, by are the bending angles of a segment (curvature times length), so a
straight segment is not a singularity. Each segment is a circular arc.
The base frame is at the trocar; the robot points along -z.
"""
import numpy as np

from .config import CABLES, SEGMENTS

N = SEGMENTS             # bending segments, 2 to 6
L = 0.030                # length of each segment
DIAMETER = 0.008
R_LINE = 0.0032          # distance of the actuation lines from the centre
LINES = 3                # lines per segment
# Disks per segment. Cables squeeze the body with their tension, and a chain of disks
# buckles under that squeeze when the disks are far apart (README, Cables). Closer disks,
# as on a cable-driven robot, keep it straight; the stiffness of a segment is the same
DISKS = 10 if CABLES else 5
NPSI = 2 + 2 * N
TIP_FREEDOMS = 6         # position and orientation of the tip
SPARE = NPSI - TIP_FREEDOMS     # redundant freedoms: 0 for two segments
# Angle of each line around the robot, staggered so that lines do not overlap
LINE_ANGLE = np.array([[2*np.pi*k/LINES + 2*np.pi*j/(LINES*N) for k in range(LINES)]
                       for j in range(N)])
_BASE = np.diag([1., -1., -1.])     # base z axis points down


def _shape(t):
    """a = (1-cos t)/t^2, s = sin t / t, and (da/dt)/t, (ds/dt)/t."""
    if t < 1e-2:
        t2 = t * t
        return .5 - t2/24, 1 - t2/6, -1/12 + t2/180, -1/3 + t2/30
    c, s = np.cos(t), np.sin(t)
    a = (1 - c) / t**2
    return a, s / t, (s/t - 2*a) / t**2, (c - s/t) / t**2


def _hat(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def arc(bx, by, length=L):
    """Pose of the end of an arc, Eq. (5) in closed form."""
    a, s, _, _ = _shape(np.hypot(bx, by))
    K = _hat((bx, by, 0))
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + s * K + a * K @ K
    T[:3, 3] = length * np.array([by * a, -bx * a, s])
    return T


def _arc_jacobian(bx, by):
    """Velocity of the arc's end per bending rate, in the arc's base frame (3x2, 3x2)."""
    t = np.hypot(bx, by)
    a, s, da, ds = _shape(t)
    Jv = L * np.array([[by*da*bx, a + by*da*by], [-a - bx*da*bx, -bx*da*by], [ds*bx, ds*by]])
    b = (1 - s) / t**2 if t > 1e-2 else 1/6 - t*t/120
    K = _hat((bx, by, 0))
    Jw = np.eye(3) + a * K + b * K @ K           # left Jacobian of rotations
    return Jv, Jw[:, :2]


def frames(psi):
    """Pose at the base and at the end of every segment, Eq. (4)."""
    c, s = np.cos(psi[0]), np.sin(psi[0])
    T = np.eye(4)
    T[:3, :3] = _BASE @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    T[2, 3] = -psi[1]
    out = [T]
    for i in range(N):
        out.append(out[-1] @ arc(*psi[2 + 2*i:4 + 2*i]))
    return out


def fk(psi):
    """Tip pose. Its z axis points out of the tip."""
    return frames(psi)[-1]


def jacobian(psi, F=None, end=N):
    """6 x NPSI Jacobian of the end of segment `end`: linear rows, then angular,
    in base axes. This is J_xi_psi of Eq. (11)."""
    F = frames(psi) if F is None else F
    p = F[end][:3, 3]
    J = np.zeros((6, NPSI))
    z = F[0][:3, 2]
    J[:3, 0], J[3:, 0] = np.cross(z, p - F[0][:3, 3]), z
    J[:3, 1] = z
    for i in range(end):
        R = F[i][:3, :3]
        Jv, Jw = _arc_jacobian(*psi[2 + 2*i:4 + 2*i])
        Jv, Jw = R @ Jv, R @ Jw
        r = p - F[i+1][:3, 3]
        J[:3, 2 + 2*i:4 + 2*i] = Jv - _hat(r) @ Jw
        J[3:, 2 + 2*i:4 + 2*i] = Jw
    return J


def _line_map():
    """J_q_psi of Eq. (12) for the bending part: change in line length per bending
    angle. Lines to a far segment also pass through all the nearer ones."""
    J = np.zeros((N * LINES, 2 * N))
    for j in range(N):
        for k in range(LINES):
            x, y = R_LINE * np.cos(LINE_ANGLE[j, k]), R_LINE * np.sin(LINE_ANGLE[j, k])
            for i in range(j + 1):
                J[LINES*j + k, 2*i:2*i + 2] = y, -x
    return J


J_LINES = _line_map()
_HOLES = R_LINE * np.stack([np.cos(LINE_ANGLE), np.sin(LINE_ANGLE)], axis=-1)   # N, LINES, 2


def _through_segment(i, bx, by):
    """Change in length, within segment i, of the lines that pass through it (those of
    segments i to N), for its bending angles."""
    h = L / DISKS
    c, s = np.cos(bx / DISKS), np.sin(bx / DISKS)
    Rx = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = np.cos(by / DISKS), np.sin(by / DISKS)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    p = _HOLES[i:].reshape(-1, 2)
    a = np.c_[p, np.full(len(p), -h/2)]             # hole in one disk
    b = np.c_[p, np.full(len(p), h/2)] @ (Rx @ Ry).T    # and in the next one
    return DISKS * (np.linalg.norm(b - a, axis=1) - h)


def line_lengths(bend):
    """Change in length of every line from the straight robot, for bending angles
    (2N). Lines run straight from disk to disk, so this is J_LINES @ bend plus a
    small second-order part that matters for strong bends."""
    out = np.zeros(N * LINES)
    for i, (bx, by) in enumerate(np.reshape(bend, (N, 2))):
        out[LINES * i:] += _through_segment(i, bx, by)
    return out


def line_jacobian(bend, h=1e-5):
    """Exact change of line lengths per bending angle at `bend` (J_LINES is at zero).
    The bends of segment i change only the lines' length within segment i."""
    J = np.zeros((N * LINES, 2 * N))
    for i, (bx, by) in enumerate(np.reshape(bend, (N, 2))):
        J[LINES * i:, 2*i] = (_through_segment(i, bx + h, by) - _through_segment(i, bx - h, by)) / (2*h)
        J[LINES * i:, 2*i + 1] = (_through_segment(i, bx, by + h)
                                  - _through_segment(i, bx, by - h)) / (2*h)
    return J


def rotvec(R):
    """Rotation matrix -> axis * angle, for any angle below 180 degrees."""
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(v)
    angle = np.arctan2(s, 0.5 * (np.trace(R) - 1))
    return v * (angle / s if s > 1e-9 else 1.0)


def rotmat(v):
    """Axis * angle -> rotation matrix."""
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    K = _hat(v / a)
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def pose_error(A, B):
    """Twist that takes pose A to pose B."""
    return np.r_[B[:3, 3] - A[:3, 3], rotvec(B[:3, :3] @ A[:3, :3].T)]
