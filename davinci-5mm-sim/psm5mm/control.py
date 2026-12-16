"""Hand motion -> joint commands. No graphics or simulator here, so the same
code could later drive a different robot model or a dVRK interface."""
from dataclasses import dataclass, field

import numpy as np

from . import kinematics as K

# The wrist clears the cannula tip at 29.4 mm (pivot at the RCM) + 27 mm = 56.4 mm.
# This also stays away from 24 mm, where the wrist sits on the RCM and control fails.
MIN_INSERTION = 0.060
MARGIN = np.array([.01, .01, .001, .01, .005, .005])
LO = K.LO + MARGIN
HI = K.HI - MARGIN
LO[2] = MIN_INSERTION
HOME = np.array([0, 0, .14, 0, 0, 0])
JAW_HOME = np.radians(30)

# ASSUMED, not da Vinci data: rad/s, and m/s for insertion
MAX_SPEED = np.array([1.5, 1.5, .25, 8, 6, 6])
JAW_SPEED = 6.0

# 1 cm of tip error counts as much as ORI_WEIGHT**-1 rad, so position wins at limits
POS_WEIGHT, ORI_WEIGHT, DAMPING = 100.0, 0.3, 0.02
JOINT_SCALE = np.array([1, 1, 10, .3, .3, .3])   # damping cost per joint
LEVER = np.array([.25, .25, 0, .02, .025, .025])  # longest joint-to-tip distance (m)


def solve_step(q, target, dt, lo=LO, hi=HI, vmax=MAX_SPEED):
    """One damped-least-squares step toward target, inside joint and speed limits.

    Joints that would break a bound are fixed at it and the others re-solved.
    Returns the new q and a mask of the joints stopped by a position limit."""
    T, J = K.fk_jacobian(q)
    w = np.r_[[POS_WEIGHT] * 3, [ORI_WEIGHT] * 3]
    A = J * w[:, None]
    b = K.pose_error(T, target) * w
    low, high = np.maximum(-vmax * dt, lo - q), np.minimum(vmax * dt, hi - q)
    # Extra damping = upper bound on the curvature that plain least squares ignores.
    # It matters at full reach, where the tip moves on an arc, and is tiny otherwise.
    e_pos, e_ori = np.linalg.norm(b[:3]) / POS_WEIGHT, np.linalg.norm(b[3:]) / ORI_WEIGHT
    damp = ((DAMPING * JOINT_SCALE)**2 + POS_WEIGHT**2 * e_pos * LEVER
            + ORI_WEIGHT**2 * e_ori * (LEVER > 0))
    dq, free = np.zeros(6), np.ones(6, bool)
    while free.any():
        Af = A[:, free]
        rhs = b - A[:, ~free] @ dq[~free]
        dq[free] = np.linalg.solve(Af.T @ Af + np.diag(damp[free]),
                                   Af.T @ rhs)
        over = np.maximum(dq - high, low - dq) / (vmax * dt)
        over[~free] = 0
        worst = int(np.argmax(over))
        if over[worst] <= 1e-9:
            break
        dq[worst] = np.clip(dq[worst], low[worst], high[worst])
        free[worst] = False
    # Take the step only if it helps. Without this the wrist overshoots at full reach
    for _ in range(5):
        new = np.clip(q + dq, lo, hi)
        left = K.pose_error(K.fk(new), target) * w
        if left @ left <= b @ b:
            break
        dq = dq / 2
    else:
        new = q.copy()
    return new, (new <= lo + 1e-6) | (new >= hi - 1e-6)


@dataclass
class Command:
    """Hand motion since the last update, seen in the camera view, already scaled."""
    move: np.ndarray = field(default_factory=lambda: np.zeros(3))   # right, up, into view (m)
    point: np.ndarray = field(default_factory=lambda: np.zeros(2))  # swing tool axis right, up (rad)
    roll: float = 0.0        # about the tool axis (rad)
    jaw: float = JAW_HOME    # wanted opening (rad)


class Teleop:
    """Keeps the target pose and the joint command. Moves only while engaged."""
    LEASH = (.005, np.radians(10))        # how far the target may lead the command
    LEASH_LIMIT = (.0005, np.radians(1))  # same, while a joint is at its limit

    def __init__(self):
        self.reset()

    def reset(self):
        self.q = HOME.copy()
        self.jaw = JAW_HOME
        self.stopped = np.zeros(6, bool)
        self.hold()

    def hold(self):
        """Clutch: forget any remaining lead, so nothing moves now or on re-engaging."""
        self.target = K.fk(self.q)
        self.stopped = np.zeros(6, bool)

    def update(self, cmd, view, dt, engaged=True):
        """view: 3x3, columns = camera right, up, forward in the base frame."""
        if not engaged:
            self.hold()
            return self.q, self.jaw
        T = self.target
        axis = T[:3, 2]
        T[:3, 3] += view @ cmd.move
        turn = (np.cross(axis, view[:, 0]) * cmd.point[0]
                + np.cross(axis, view[:, 1]) * cmd.point[1] + axis * cmd.roll)
        T[:3, :3] = K.rotmat(turn) @ T[:3, :3]
        self.q, self.stopped = solve_step(self.q, T, dt)
        step = JAW_SPEED * dt
        self.jaw = float(np.clip(np.clip(cmd.jaw, K.JAW_LO, K.JAW_HI),
                                 self.jaw - step, self.jaw + step))
        self._pull_back()
        return self.q, self.jaw

    def _pull_back(self):
        """Keep the target near the tool, so reversing at a limit responds at once."""
        now = K.fk(self.q)
        e = K.pose_error(now, self.target)
        p_max, r_max = self.LEASH_LIMIT if self.stopped.any() else self.LEASH
        p, r = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
        if p > p_max:
            self.target[:3, 3] = now[:3, 3] + e[:3] * p_max / p
        if r > r_max:
            self.target[:3, :3] = K.rotmat(e[3:] * r_max / r) @ now[:3, :3]
