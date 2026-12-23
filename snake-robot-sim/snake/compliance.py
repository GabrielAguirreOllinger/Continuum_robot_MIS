"""Compliant motion control over a delayed link.

Section 4.3 of Dupont et al. (2022) describes robots that yield to contact by
turning measured line forces into configuration motion. Here the controller
(operator side) and the robot exchange data over a link with a round-trip delay T:

    drive commands  --- T/2 --->  robot
    controller      <-- T/2 ---   drive positions and line forces

The contact load g is estimated from the line forces with the statics, Eq. (13),
and filtered into a yielding motion y that is added to the commanded bends:

    g = J^T tau_contact,    TAU dy/dt = -y + C g

In free space g = 0, so the delay only makes the robot late. In contact, y changes
g through the stiffness of the robot and the obstacle. That closes a feedback loop
with gain LOOP = C * stiffness and the delay T inside it, which can be unstable."""
from collections import deque

import numpy as np

from . import kinematics as K
from .control import CABLES, HI, K_BEND, K_LINE, LO, MIN_TENSION

COMPLIANCE = 2.0         # C, rad/Nm. ASSUMED
TAU = 0.15               # s, time constant of the yielding motion. ASSUMED
MAX_RATE = 3.0           # rad/s, speed limit of the yielding motion. ASSUMED
MAX_DELAY = 0.3          # s
FORCE_NOISE = 0.05       # N, standard deviation of the line force sensors. ASSUMED
DEADBAND = 0.0005        # Nm, ignores small estimation errors
_PINV = np.linalg.pinv(K.J_LINES)
SLACK = MIN_TENSION / 4     # N, a cable that pulls less than this counts as slack


class DelayLine:
    """Returns what was put in `delay` seconds ago."""

    def __init__(self, dt):
        self.dt = dt
        self.items = deque()

    def __call__(self, item, delay):
        self.items.append(item)
        keep = round(delay / self.dt) + 1
        while len(self.items) > keep:
            self.items.popleft()
        return self.items[0]


def contact_load(drive, force):
    """External load on every bending angle (Nm), from the drive positions relative
    to the straight robot and the line forces (positive pushes).
    A slack cable says nothing about its length (its drive may be anywhere past the point
    where it goes taut), so the bends are found from the taut lines alone."""
    taut = force < -SLACK if CABLES else np.ones(len(force), bool)
    if np.linalg.matrix_rank(K.J_LINES[taut]) < 2 * K.N:
        taut[:] = True                               # too few taut cables: use them all
    force = np.where(taut, force, 0)
    pinv = _PINV if taut.all() else np.linalg.pinv(K.J_LINES[taut])
    length = (drive - force / K_LINE)[taut]          # actual line lengths
    bend = pinv @ length
    bend = bend + pinv @ (length - K.line_lengths(bend)[taut])
    return K_BEND * bend - K.line_jacobian(bend).T @ force


class RemoteControl:
    """Runs the robot over the delayed link, with or without force feedback."""

    def __init__(self, robot, dt, gain=COMPLIANCE, delay=0.0, noise=FORCE_NOISE):
        self.robot, self.dt, self.gain, self.delay = robot, dt, gain, delay
        self.noise = noise
        self.reset()

    def reset(self):
        self.y = np.zeros(2 * K.N)
        self.rng = np.random.default_rng(0)
        self.to_robot, self.from_robot = DelayLine(self.dt), DelayLine(self.dt)

    def step(self, psi):
        """One control period for the configuration psi that the operator asks for."""
        drive, force = self.robot.drives()
        force += self.rng.normal(0, self.noise, len(force))
        measured = self.from_robot((drive, force), self.delay / 2)
        if self.gain:
            self._yield(contact_load(*measured))
        command = psi.copy()
        command[2:] += self.y
        self.robot.command(self.to_robot(np.clip(command, LO, HI), self.delay / 2))
        self.robot.step(self.dt)

    def _yield(self, load):
        g = np.sign(load) * np.maximum(np.abs(load) - DEADBAND, 0)
        step = (self.gain * g - self.y) * (1 - np.exp(-self.dt / TAU))
        self.y += np.clip(step, -MAX_RATE * self.dt, MAX_RATE * self.dt)
