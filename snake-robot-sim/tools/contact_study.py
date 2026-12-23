"""Stability of the contact experiment: simulation against linear theory.

Run from the snake-robot-sim folder: python tools/contact_study.py
Takes several minutes. Prints the numbers that the README quotes. For another number of
segments, set SNAKE_SEGMENTS first (Windows: set SNAKE_SEGMENTS=4); for cables, SNAKE_LINES=cables.

Theory. A robot that rests on a rigid post cannot move along the contact normal. A
yielding motion dy then changes the contact force by -(a dy) / c, where a is the
Jacobian of the contact point along the normal, in bending coordinates, and c is
the compliance of the robot at that point. The force acts back on the bends through
a, so the loop gain is LOOP = C * (a a^T) / c. The linear loop is on the edge of
stability where
(TAU s + 1)(DRIVE_LAG s + 1) + LOOP exp(-s (T + T0)) = 0 for s = j w.
c is computed at the level of the single disk joints, because disks inside a segment
also flex on their own when they are pushed from the side.
T0 is the delay that sampling adds: one control period plus half of one for the hold."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snake import compliance as Q, control as C, kinematics as K  # noqa: E402
from snake.model import DRIVE_LAG, Robot  # noqa: E402

DT = .005
HOLD_X = -.012            # m, target position of the tip, 20 mm past where the post stops it


def run(delay, gain, seconds=10., x=HOLD_X, noise=0., timestep=None, kick=True):
    """Push against the post and hold. Returns time, force, tip x, and the robot."""
    r = Robot(contact=True)
    if timestep:
        r.model.opt.timestep = timestep
    remote = Q.RemoteControl(r, DT, gain, delay, noise)
    if timestep:
        r.step = lambda dt: mujoco.mj_step(r.model, r.data, round(dt / timestep))
    psi, target = C.CONTACT_START.copy(), K.fk(C.CONTACT_START)
    r.place(psi)
    out = []
    for k in range(round(seconds / DT)):
        target[0, 3] = max(x, target[0, 3] - .03 * DT)
        psi, _ = C.solve_step(psi, target, DT)
        if kick:                                    # a light tap of 0.05 N for 25 ms
            r.data.xfrc_applied[-1, 0] = .05 if 800 <= k < 805 else 0
        remote.step(psi)
        out.append([k * DT, np.linalg.norm(r.contact_force()), r.tip()[0, 3]])
    return (*np.array(out).T, r)


def loop_stiffness():
    """(a a^T) / c in Nm/rad, from the model in its resting contact pose."""
    *_, r = run(0, Q.COMPLIANCE, 5, kick=False)
    m, d = r.model, r.data
    f, total, normal = np.zeros(6), 0, np.zeros(m.nv)
    for i, con in enumerate(d.contact):             # force-weighted mean of the contacts
        mujoco.mj_contactForce(m, d, i, f)
        jac = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jac, None, con.pos, m.geom_bodyid[max(con.geom1, con.geom2)])
        normal += f[0] * con.frame[:3] @ jac
        total += f[0]
    dofs = np.array([[m.joint(f"{a}{n}").dofadr[0] for a in "xy"] for n in range(K.N * K.DISKS)])
    per_disk = (normal / total)[dofs]                                     # disks, 2
    a = per_disk.reshape(K.N, K.DISKS, 2).mean(axis=1).ravel()
    lines = np.zeros((m.ntendon, 2 * len(dofs)))    # line length per disk joint
    # The line forces also stiffen or soften the chain as it moves, because their moment
    # arms change: cables in tension squeeze it, and soften it against sideways motion
    geometric = np.zeros((2 * len(dofs), 2 * len(dofs)))
    q, force, cols = d.qpos.copy(), d.actuator_force[2:].copy(), dofs.ravel()
    for col, i in enumerate(r.disk_joints.ravel()):
        for sign in (1, -1):
            d.qpos[:] = q
            d.qpos[i] += sign * 1e-5
            mujoco.mj_forward(m, d)
            lines[:, col] += sign * d.ten_length / 2e-5
            geometric[:, col] -= sign * _moment_arms(m, d)[:, cols].T @ force / 2e-5
    stiffness = (C.K_LINE * lines.T @ lines + C.K_BEND * K.DISKS * np.eye(2 * len(dofs))
                 + (geometric + geometric.T) / 2)
    b = per_disk.ravel()
    return float(a @ a / (b @ np.linalg.solve(stiffness, b)))


def _moment_arms(m, d):
    """Line length per joint motion, ntendon x nv."""
    if d.ten_J.size == m.ntendon * m.nv:
        return d.ten_J.reshape(m.ntendon, m.nv)
    dense = np.zeros((m.ntendon, m.nv))
    mujoco.mju_sparse2dense(dense, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
    return dense


def critical_delay(loop):
    """Delay T (s) at the edge of stability; inf if the loop is stable at any delay."""
    if loop <= 1:
        return np.inf
    w = np.linspace(1e-3, 2000, 2_000_000)
    size = np.hypot(1, w * Q.TAU) * np.hypot(1, w * DRIVE_LAG)
    w = w[np.argmin(np.abs(size - loop))]
    return (np.pi - np.arctan(w * Q.TAU) - np.arctan(w * DRIVE_LAG)) / w - 1.5 * DT


def grows(args):
    """Does the swing after the tap grow, or stay large?"""
    delay, gain, timestep = args
    t, f, x, r = run(delay, gain, timestep=timestep)
    early, late = np.ptp(x[(t > 5) & (t < 7)]), np.ptp(x[t > 8])
    return bool(late > early or late > 1e-3)


def simulated_boundary(gain, guess, pool, timestep=None, step=.01):
    """Last stable and first unstable delay on a 10 ms grid near the guess."""
    grid = np.round(np.arange(0, .4, step), 3)
    i = int(np.clip(np.searchsorted(grid, guess) - 3, 0, len(grid) - 7))
    trial = grid[i:i + 7]
    bad = list(pool.map(grows, [(T, gain, timestep) for T in trial]))
    k = bad.index(True) if True in bad else len(bad)
    assert 0 < k < len(bad) and all(bad[k:]), (gain, trial, bad)
    return trial[k - 1], trial[k]


def study(gains=(1., 1.5, 2., 3., 4.)):
    stiff = loop_stiffness()
    print(f"{K.N} segments. Loop gain per unit of C: {stiff:.2f} Nm/rad")
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for c in gains:
            T = critical_delay(c * stiff)
            if T > Q.MAX_DELAY:          # nothing to find within the program's range
                rows.append((c, c * stiff, T, None, None))
                print(f"C {c}: loop gain {c*stiff:.2f}, predicted "
                      + ("stable at any delay" if np.isinf(T) else f"{T*1e3:.0f} ms")
                      + f", beyond the longest delay of {Q.MAX_DELAY*1e3:.0f} ms", flush=True)
                continue
            lo, hi = simulated_boundary(c, T, pool)
            rows.append((c, c * stiff, T, lo, hi))
            print(f"C {c}: loop gain {c*stiff:.2f}, predicted {T*1e3:.0f} ms, "
                  f"simulated between {lo*1e3:.0f} and {hi*1e3:.0f} ms", flush=True)
        if critical_delay(2 * stiff) <= Q.MAX_DELAY:
            lo, hi = simulated_boundary(2., critical_delay(2 * stiff), pool, timestep=5e-4)
            print(f"C 2.0 with half the time step: between {lo*1e3:.0f} and {hi*1e3:.0f} ms")
    return stiff, rows


if __name__ == "__main__":
    study()
