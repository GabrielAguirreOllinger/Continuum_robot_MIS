"""The program for every number of segments and both kinds of lines, each in a fresh
process: N and the kind of lines shape tables when the package is imported, so they
cannot change within one process."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from snake.config import ENV, ENV_LINES, LINE_KINDS, MAX_SEGMENTS, MIN_SEGMENTS

CHECK = """
import numpy as np, mujoco
from snake import control as C, kinematics as K, model as M
n = K.N
assert K.NPSI == 2 + 2*n and K.SPARE == 2*n - 4 and C.REDUNDANT == (n > 2)
for contact in (False, True):
    r = M.Robot(contact=contact)
    assert r.model.ntendon == 3*n and r.model.nu == 3*n + 2 and r.model.nv == 2 + 2*K.DISKS*n
    assert K.DISKS == (10 if K.CABLES else 5)
t = C.Teleop()
assert (t.psi >= C.LO).all() and (t.psi <= C.HI).all()
r.place(C.CONTACT_START)                       # beside the post, not touching it
r.step(.5)
assert np.linalg.norm(r.contact_force()) == 0
tip = K.fk(C.CONTACT_START)
assert np.allclose(tip[:3, 2], [0, 0, -1])     # pointing straight down
assert C.CONTACT_SIDE + 1e-6 >= tip[0, 3] > .015     # clear of the post (contact at 8 mm)
assert M.FLOOR_Z < tip[2, 3] < M.FLOOR_Z + M.POST_HEIGHT   # level with the post
if K.CABLES:                                   # every cable pulls, none is slack
    f = r.data.actuator_force[2:]
    assert f.max() < -.9 * C.MIN_TENSION and f.min() > -60
print("ok", n)
"""


@pytest.mark.parametrize("lines", LINE_KINDS)
@pytest.mark.parametrize("n", range(MIN_SEGMENTS, MAX_SEGMENTS + 1))
def test_every_number_of_segments(n, lines):
    env = dict(os.environ, **{ENV: str(n), ENV_LINES: lines})
    out = subprocess.run([sys.executable, "-c", CHECK], env=env, capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1])
    assert out.returncode == 0, out.stderr[-2000:]


@pytest.mark.parametrize("bad", ("1", "7"))
def test_out_of_range_is_refused(bad):
    out = subprocess.run([sys.executable, "-m", "snake", "--segments", bad], capture_output=True,
                         text=True, cwd=Path(__file__).resolve().parents[1])
    assert out.returncode != 0 and "2 to 6" in out.stderr


def test_unknown_lines_are_refused():
    out = subprocess.run([sys.executable, "-m", "snake", "--segments", "3", "--lines", "rope"],
                         capture_output=True, text=True, cwd=Path(__file__).resolve().parents[1])
    assert out.returncode != 0 and "push-pull or cables" in out.stderr
