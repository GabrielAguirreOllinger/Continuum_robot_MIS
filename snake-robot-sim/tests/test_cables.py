"""Cables instead of push-pull lines (config.py). Each check runs in a fresh process with
SNAKE_LINES=cables, for several numbers of segments."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from snake.config import ENV, ENV_LINES

CHECK = """
import numpy as np
from snake import compliance as Q, control as C, kinematics as K
from snake.model import Robot
assert K.CABLES
rng = np.random.default_rng(1)
for _ in range(4):                              # random poses in free space
    psi = np.r_[rng.uniform(-1, 1), .05, rng.uniform(-.9, .9, 2 * K.N)]
    f = C.line_forces(psi[2:])
    least = [f[3*j:3*j + 3].max() for j in range(K.N)]
    assert np.allclose(least, -C.MIN_TENSION)   # just enough pretension in every segment
    assert np.abs(K.line_jacobian(psi[2:]).T @ f - C.K_BEND * psi[2:]).max() < 1e-9
    r = Robot()
    r.place(psi)
    for _ in range(200):
        r.command(psi)
        r.step(.005)
    e = K.pose_error(K.fk(psi), r.tip())
    assert np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < np.radians(.5)
    drive, force = r.drives()
    assert force.max() < -.9 * C.MIN_TENSION    # no cable slack
    assert np.abs(Q.contact_load(drive, force)).max() < Q.DEADBAND
# The squeeze of the cables does not buckle the straight robot: every disk stays level
r = Robot()
psi = np.r_[0, .05, np.zeros(2 * K.N)]
r.place(psi)
r.data.qpos[r.disk_joints[:, 0]] += 1e-3 * (-1) ** np.arange(len(r.disk_joints))   # a nudge
for _ in range(400):
    r.command(psi)
    r.step(.005)
assert np.abs(r.data.qpos[r.disk_joints]).max() < 1e-4
# A slack cable is left out of the load estimate: let one cable out by 2 mm, so that it
# goes slack and the other two bend the first segment. There is no outside load
for _ in range(200):
    r.command(psi)
    r.data.ctrl[2] += .002
    r.step(.005)
drive, force = r.drives()
assert force[0] > -1e-6 and np.abs(r.bends()[0]).max() > .02
assert np.abs(Q.contact_load(drive, force)).max() < Q.DEADBAND
print("ok")
"""


@pytest.mark.parametrize("n", (2, 4, 6))
def test_cables(n):
    env = dict(os.environ, **{ENV: str(n), ENV_LINES: "cables"})
    out = subprocess.run([sys.executable, "-c", CHECK], env=env, capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr[-2000:]
