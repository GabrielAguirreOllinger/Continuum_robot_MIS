"""da Vinci Classic PSM + 5 mm snake-wrist instrument. Units: m, rad.

q = [yaw, pitch, insertion, roll, wrist_pitch, wrist_yaw]; the jaw is separate.
Modified DH from sawIntuitiveResearchKit PSM.json + NEEDLE_DRIVER_400117.json.
The base frame is the remote centre of motion (RCM); the tool points along -z.
"""
import numpy as np

JOINTS = ("yaw", "pitch", "insertion", "roll", "wrist_pitch", "wrist_yaw")  # dVRK names
H = np.pi / 2
SHAFT = 0.4024   # roll frame to first wrist pivot, Classic
LINK = 0.0034    # spacing of the four wrist pivots
TIP = 0.0171     # last wrist pivot to tip. Measured on the scissors mesh
RCM_TO_CANNULA_TIP = 0.027   # approximate; dVRK source constant for 5 mm tools
# alpha, a, theta offset, d, joint type, index in q, share of that joint
DH = [(H, 0, H, 0, "R", 0, 1), (-H, 0, -H, 0, "R", 1, 1), (H, 0, 0, -0.4318, "P", 2, 1),
      (0, 0, 0, SHAFT, "R", 3, 1), (-H, 0, -H, 0, "R", 4, .5),
      (-H, LINK, 0, 0, "R", 5, .5), (0, LINK, 0, 0, "R", 5, .5), (H, LINK, H, 0, "R", 4, .5)]
LO = np.array([-1.588, -0.925025, 0.0, -4.53786, -np.pi/4, -np.pi/4])
HI = np.array([1.588, 0.925025, 0.24, 4.53786, np.pi/4, np.pi/4])
JAW_LO, JAW_HI = 0.0, 0.872665   # provisional in the dVRK file (from the needle driver)
# motor disks -> [roll, wrist_pitch, wrist_yaw, jaw]. For the cable-lag model (step 4)
DISK_TO_JOINT = np.array([[-1.5, 0, 0, 0], [0, 0, -0.1929, -0.1929],
                          [0, 0, -0.1929, 0.1929], [0, -1.258, 0, 0]])
_R = np.sqrt(0.5)


def _chain(q):
    M = np.eye(4)
    for al, a, th, d, kind, i, share in DH:
        x = q[i] * share
        th, d = (th + x, d) if kind == "R" else (th, d + x)
        ca, sa, c, s = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
        M = M @ np.array([[c, -s, 0, a], [s*ca, c*ca, -sa, -d*sa],
                          [s*sa, c*sa, ca, d*ca], [0, 0, 0, 1]])
        yield M


def _tool(tip):
    return np.array([[_R, _R, 0, 0], [0, 0, -1, -tip], [-_R, _R, 0, 0], [0, 0, 0, 1]])


def fk(q, tip=TIP):
    """Tip pose, 4x4. Its z axis is the tool axis, pointing out of the jaws."""
    *_, M = _chain(q)
    return M @ _tool(tip)


def fk_jacobian(q, tip=TIP):
    """Tip pose and 6x6 Jacobian (linear rows, then angular, both in the base frame)."""
    frames = list(_chain(q))
    T = frames[-1] @ _tool(tip)
    J = np.zeros((6, 6))
    for M, (*_, kind, i, share) in zip(frames, DH):
        z = M[:3, 2]
        if kind == "R":
            r = T[:3, 3] - M[:3, 3]
            J[:3, i] += share * np.array([z[1]*r[2] - z[2]*r[1], z[2]*r[0] - z[0]*r[2],
                                          z[0]*r[1] - z[1]*r[0]])
            J[3:, i] += share * z
        else:
            J[:3, i] += share * z
    return T, J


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
    x, y, z = v / a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def pose_error(A, B):
    """Twist that takes pose A to pose B."""
    return np.r_[B[:3, 3] - A[:3, 3], rotvec(B[:3, :3] @ A[:3, :3].T)]
