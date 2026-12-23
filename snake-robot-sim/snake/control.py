"""Position control of the snake robot, after Figure 9 of Dupont et al. (2022).

(1) High-level controller: tip pose error -> twist -> configuration rates, using
    the pseudoinverse of J_xi_psi plus a null-space term that uses the redundancy.
(2) Actuation: configuration -> line positions q, plus the compensation
    eps = tau / ka for line stretch, with tau from the nominal statics, Eq. (13).
(3) Low-level drive control is part of the simulated robot (model.py).

No graphics or simulator here."""
from dataclasses import dataclass, field

import numpy as np

from . import kinematics as K

# ASSUMED robot data. This is an invented robot, not a commercial one
K_BEND = 0.05            # bending stiffness of one segment (Nm/rad)
K_LINE = 2.0e4           # axial stiffness of one actuation line (N/m)
MAX_BEND = 1.0           # rad in each bending direction, per segment
LO = np.r_[-np.pi, 0.0, [-MAX_BEND] * (2*K.N)]
HI = np.r_[np.pi, 0.10, [MAX_BEND] * (2*K.N)]
MAX_SPEED = np.r_[1.5, 0.08, [1.5] * (2*K.N)]      # rad/s, m/s, rad/s
# Cables (config.py) can only pull. Every cable then keeps at least this tension, so that
# none goes slack in free space. ASSUMED
CABLES = K.CABLES
MIN_TENSION = 2.0        # N

# 1 cm of tip error counts as much as 1/ORI_WEIGHT rad
POS_WEIGHT, ORI_WEIGHT = 100.0, 1.0
DAMPING = 0.02 * np.r_[1, 30, [1] * (2*K.N)]       # cost of moving each coordinate
LEVER = np.r_[.1, 0, np.repeat(K.L * np.arange(K.N, 0, -1), 2)]   # distance to tip (m)
# Body control uses the redundancy. With two segments there is none: the tip pose then
# fixes the body shape, and the body controls do nothing
REDUNDANT = K.SPARE > 0
RELAX_RATE = 1.0         # 1/s, how fast the body straightens when it is free to
BODY_SEGMENT = (K.N + 1) // 2     # the body is pushed at the end of this segment
BODY_SPEED = 0.03        # m/s


def pose(insertion, bends):
    """Configuration with the shaft unturned and all segments bent in one plane (by)."""
    return np.r_[0, insertion, np.ravel([[0, b] for b in bends])]


# A curved start pose: the bends fall linearly from the first segment to the last. With
# spare freedoms the body then relaxes to the straightest shape with this tip pose
START_INSERTION, START_BENDS = .03, (.5, -.4)
_START = pose(START_INSERTION, np.linspace(*START_BENDS, K.N))

# Contact experiment. The robot starts beside the post: an S-curve shifts the tip sideways
# and leaves it pointing straight down. Bends fall linearly from +B to -B, the straightest
# such shape for small bends. B gives a shift of CONTACT_SIDE where the robot can reach it
# with bends of at most CONTACT_BEND; otherwise the shift that CONTACT_BEND gives
CONTACT_INSERTION = .063
CONTACT_SIDE = .030          # m, sideways from the shaft axis, where the post is
CONTACT_BEND = .7 * MAX_BEND


def _side_pose(side, insertion, most):
    shape = np.linspace(1, -1, K.N)
    lo, hi = 0., most
    if K.fk(pose(insertion, hi * shape))[0, 3] > side:
        for _ in range(60):                     # bisection: the shift grows with B
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if K.fk(pose(insertion, mid * shape))[0, 3] < side else (lo, mid)
    return pose(insertion, hi * shape)


CONTACT_START = _side_pose(CONTACT_SIDE, CONTACT_INSERTION, CONTACT_BEND)


def solve_step(psi, target, dt, wish=None):
    """One step of redundancy resolution inside the configuration and speed limits.

    Minimises |W(J d - e)|^2 + |D(d - wish)|^2. For small D this is
    d = J+ e + (I - J+ J) wish: the pseudoinverse solution plus the part of
    `wish` that does not move the tip. Coordinates that would break a bound are
    fixed at it and the others re-solved, so the redundancy works around limits.
    Returns the new psi and a mask of the coordinates at a limit."""
    wish = np.zeros(K.NPSI) if wish is None else wish
    F = K.frames(psi)
    w = np.r_[[POS_WEIGHT] * 3, [ORI_WEIGHT] * 3]
    A = K.jacobian(psi, F) * w[:, None]
    b = K.pose_error(F[-1], target) * w
    low, high = np.maximum(-MAX_SPEED * dt, LO - psi), np.minimum(MAX_SPEED * dt, HI - psi)
    e_pos, e_ori = np.linalg.norm(b[:3]) / POS_WEIGHT, np.linalg.norm(b[3:]) / ORI_WEIGHT
    curvature = POS_WEIGHT**2 * e_pos * LEVER + ORI_WEIGHT**2 * e_ori * (LEVER > 0)
    # Plain formula first. If a limit is met, solve again with extra damping: it bounds
    # the curvature that least squares ignores and prevents chatter at full reach
    for damp in (DAMPING**2, DAMPING**2 + curvature):
        d, free = np.zeros(K.NPSI), np.ones(K.NPSI, bool)
        while free.any():
            Af = A[:, free]
            rhs = b - A[:, ~free] @ d[~free]
            d[free] = np.linalg.solve(Af.T @ Af + np.diag(damp[free]),
                                      Af.T @ rhs + damp[free] * wish[free])
            over = np.maximum(d - high, low - d) / (MAX_SPEED * dt)
            over[~free] = 0
            worst = int(np.argmax(over))
            if over[worst] <= 1e-9:
                break
            d[worst] = np.clip(d[worst], low[worst], high[worst])
            free[worst] = False
        if free.all():
            break
    tol = 1e-3     # weighted error (0.01 mm) that a null-space step may leave
    for _ in range(5):
        new = np.clip(psi + d, LO, HI)
        left = K.pose_error(K.fk(new), target) * w
        if np.linalg.norm(left) <= max(np.linalg.norm(b), tol):
            break
        d = d / 2
    else:
        new = psi.copy()
    return new, (new <= LO + 1e-6) | (new >= HI - 1e-6)


def line_forces(bend):
    """Nominal statics, Eq. (13) without tip load: J_q_psi^T tau = grad E.
    Positive force pushes. Push-pull lines: of all balanced sets, the smallest one.
    Cables: the smallest balanced set in which every cable pulls with MIN_TENSION or more."""
    return _pretensioned(bend) if CABLES else _STATICS @ bend


_STATICS = np.linalg.pinv(K.J_LINES.T) * K_BEND
_SEGMENT_OF_LINE = np.repeat(np.arange(K.N), K.LINES)


def _pretensioned(bend):
    """Forces that balance the bends exactly (with the line map at these bends, so the
    pretension adds no moment), plus for each segment just enough tension that its least
    loaded cable pulls with MIN_TENSION. Pretension along a segment's three cables adds no
    bending moment; at a bend, the directions that add none (the null space of J^T) are
    tilted a little, and these are used instead."""
    J = K.line_jacobian(bend)
    pinv = np.linalg.pinv(J.T)
    f = pinv @ (K_BEND * bend)
    ones = np.zeros((K.N * K.LINES, K.N))
    ones[np.arange(K.N * K.LINES), _SEGMENT_OF_LINE] = 1
    tension = ones - pinv @ (J.T @ ones)        # one column per segment, adds no moment
    p = np.zeros(K.N)
    for _ in range(6):                          # converges in 2 or 3 steps
        over = f - tension @ p + MIN_TENSION    # > 0: a cable pulls too little
        p += np.array([over[_SEGMENT_OF_LINE == j].max() for j in range(K.N)])
    return f - tension @ p


def line_positions(psi, compensate=True):
    """Drive positions for a configuration: q, or q + eps with compensation.
    q is the closed-form integral of J_q_psi psi_dot, Eq. (12)."""
    q = K.line_lengths(psi[2:])
    return q + line_forces(psi[2:]) / K_LINE if compensate else q


@dataclass
class Command:
    """Hand motion since the last update, seen in the camera view, already scaled."""
    move: np.ndarray = field(default_factory=lambda: np.zeros(3))   # right, up, into view (m)
    point: np.ndarray = field(default_factory=lambda: np.zeros(2))  # swing tip axis right, up (rad)
    roll: float = 0.0        # about the tip axis (rad)
    body: float = 0.0        # push the body to the right, -1 to 1
    relax: bool = False      # let the body straighten again


class Teleop:
    """Keeps the target tip pose and the configuration psi."""
    LEASH = (.005, np.radians(10))        # how far the target may lead the command
    LEASH_LIMIT = (.0005, np.radians(1))  # same, when a limit keeps the tip from following

    def __init__(self, start=_START):
        psi = start.copy()
        T = K.fk(psi)
        for _ in range(2000 if REDUNDANT else 0):     # straightest body for the start pose
            psi, _ = solve_step(psi, T, .02, self._relax(psi, .02))
        self._home = psi
        self.reset()

    def reset(self):
        self.psi = self._home.copy()
        self.relaxing = True
        self.hold()

    def hold(self):
        """Clutch: forget any remaining lead, so nothing moves now or on re-engaging."""
        self.target = K.fk(self.psi)
        self.stopped = np.zeros(K.NPSI, bool)

    @staticmethod
    def _relax(psi, dt):
        """Downhill on elastic energy, towards straight segments."""
        return np.r_[0, 0, -RELAX_RATE * dt * psi[2:]]

    def _push(self, direction, dt):
        """Configuration step that moves the middle of the body along `direction`
        without moving the tip: the body row is solved in the null space of the tip."""
        Di = 1 / DAMPING
        J = K.jacobian(self.psi) * Di
        body = direction @ K.jacobian(self.psi, end=BODY_SEGMENT)[:3] * Di
        free = body - np.linalg.pinv(J) @ (J @ body)     # part that the tip does not feel
        gain = free @ free
        return Di * free * BODY_SPEED * dt / (gain + 1e-3)

    def update(self, cmd, view, dt):
        """view: 3x3, columns = camera right, up, forward in the base frame."""
        T = self.target
        axis = T[:3, 2]
        T[:3, 3] += view @ cmd.move
        turn = (np.cross(axis, view[:, 0]) * cmd.point[0]
                + np.cross(axis, view[:, 1]) * cmd.point[1] + axis * cmd.roll)
        T[:3, :3] = K.rotmat(turn) @ T[:3, :3]
        self.psi, self.stopped = solve_step(self.psi, T, dt, self._body_wish(cmd, view, dt))
        self._pull_back()
        return self.psi

    def _body_wish(self, cmd, view, dt):
        """The wished body motion z. None without spare freedoms: the body controls then
        do nothing, because any body motion would move the tip."""
        if not REDUNDANT:
            return None
        if cmd.relax:
            self.relaxing = True
        if cmd.body:
            self.relaxing = False          # keep the shape that the person makes
            return self._push(view[:, 0] * cmd.body, dt)
        return self._relax(self.psi, dt) if self.relaxing else None

    def _pull_back(self):
        """Keep the target near the tip, so reversing at a limit responds at once."""
        now = K.fk(self.psi)
        e = K.pose_error(now, self.target)
        p_max, r_max = self.LEASH_LIMIT if self.stopped.any() else self.LEASH
        p, r = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
        if p > p_max:
            self.target[:3, 3] = now[:3, 3] + e[:3] * p_max / p
        if r > r_max:
            self.target[:3, :3] = K.rotmat(e[3:] * r_max / r) @ now[:3, :3]
