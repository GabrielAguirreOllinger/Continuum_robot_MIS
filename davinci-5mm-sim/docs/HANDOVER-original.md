# Handover: live simulation of the 5 mm da Vinci instrument

Written 16 December 2026 for Claude Code. This file is self-contained; the original chat is not needed.

## Goal

Control a simulated Intuitive Surgical 5 mm wristed EndoWrist instrument ("the Instrument") live on the user's own computer.

**Settled by the user:** live control, on their computer, built in Claude Code.

**Proposed, not explicitly confirmed:** MuJoCo as the simulator, and the Classic Round Tip Scissors (400141) as the first tool, because it is the only 5 mm tool with a complete public mesh set.

**Ask the user before building:**

1. Which operating system, and is there a GPU?
2. Which input device: mouse and keyboard, gamepad, SpaceMouse or haptic device?
3. Are the scissors acceptable, or is another tip needed (needle driver, Maryland dissector, bowel grasper)?
4. Is real da Vinci Research Kit (dVRK) hardware or ROS 2 ever in scope? If so, keep dVRK joint names and conventions throughout.

## What the Instrument is

This covers the wristed tools for da Vinci Classic (part numbers 400xxx) and S/Si (420xxx). The 5 mm tools for X/Xi are a different line, Single-Site. The numbers below do not describe them.

| Parameter | Value | Source |
|---|---|---|
| Diameter | 5.0 mm | Meshes, measured |
| Roll frame to first wrist pivot | 402.4 mm Classic, 453.2 mm S/Si | dVRK tool files |
| Wrist pivots | 4, spaced 3.4 mm: pitch, yaw, yaw, pitch | dVRK tool files; matches meshes |
| Limit per pivot | ±22.5° (so ±45° total pitch, ±45° total yaw) | dVRK tool files |
| Roll limit | ±260° | dVRK tool files |
| Jaw | 0 to 50°; commanded to −20° for grip force | dVRK tool files |
| Arm limits (Classic) | yaw ±91°, pitch ±53°, insertion 0 to 240 mm | dVRK `PSM.json` |
| Cannula tip to remote centre | about 27 mm for 5 mm tools | dVRK source constant |

Distance from the last wrist pivot to the tip, along the tool axis:

| Tool | Distance | Status |
|---|---|---|
| Needle driver 400117 / 420117 | 17.1 mm | dVRK file and Intuitive guide agree |
| Maryland dissector 400143 | 26.9 mm | dVRK file and Intuitive guide agree |
| Bowel grasper 400177 / 420177 | 38.5 mm | dVRK file and Intuitive guide agree |
| Round tip scissors 400141 / 420141 | 17.1 mm | Measured on the mesh; see Trap 1 |

**Actuation.** Four motor disks drive roll, pitch, yaw and jaw. Pitch and yaw are each split equally over two pivots, so the wrist always satisfies `pitch1 = pitch2` and `yaw1 = yaw2`. The disk-to-joint matrix is in `kinematics.py` below.

## Sources, pinned

| Repository | Commit | Use |
|---|---|---|
| https://github.com/jhu-dvrk/dvrk_model | `85543781b1420c6e2618087c6cec9ac50ae75e49` | URDF and meshes. Main source |
| https://github.com/jhu-dvrk/sawIntuitiveResearchKit | `fade4cc0b233d5ff271f91bee55fb0d9b01ff0b5` | Tool parameters and reference C++ controller |
| https://github.com/zixingjiang/dvrk_description | `2a29763608fd619082dec112f07014256cc62c22` | Origin of the 5 mm meshes |

Files worth reading in `sawIntuitiveResearchKit`:

- `share/tool/NEEDLE_DRIVER_400117.json`: geometry, limits, motor coupling
- `share/kinematic/PSM.json`: arm geometry
- `core/components/code/robManipulatorPSMSnake.cpp`: forward and constrained inverse kinematics for this wrist
- `share/system/console-PSM1_SNAKE_KIN_SIMULATED.json`: simulated-arm configuration for the full dVRK software

Intuitive's guide: https://research.intusurg.com/images/2/26/User_Guide_DVRK_Jan_2019.pdf (Appendix C, 5 mm tools).

**Licences.** All three are MIT; keep their licence files when copying meshes. The `dvrk_model` README adds that some instrument models were created from models provided by Intuitive, "as is". Check this before any commercial use.

## Setup

```bash
git lfs install
git clone https://github.com/jhu-dvrk/dvrk_model third_party/dvrk_model
cd third_party/dvrk_model
git checkout 85543781b1420c6e2618087c6cec9ac50ae75e49
git lfs pull
cd ../..
pip install mujoco==4.1.0 xacrodoc==2.0.2 numpy
```

**Check the meshes are real.** `third_party/dvrk_model/meshes/instruments/wrist/0034/pitch1.stl` should be 103,584 bytes. If it is about 130 bytes, it is a Git LFS pointer. `git lfs pull` was refused by the chat sandbox's network, so that step is untested. This direct download did work, one file at a time:

```
https://media.githubusercontent.com/media/jhu-dvrk/dvrk_model/<commit>/<path-in-repo>
```

ROS is not needed. `xacrodoc` expands the robot description on its own.

## Starter code (tested)

Tested on Linux with Python 3.13.18, MuJoCo 4.1.0, xacrodoc 2.0.2 and NumPy 2.5.3.

### `kinematics.py`

```python
"""da Vinci Classic PSM + 5 mm snake-wrist instrument. Units: m, rad.
q = [yaw, pitch, insertion, roll, wrist_pitch, wrist_yaw] (jaw is separate).
Modified DH from sawIntuitiveResearchKit PSM.json + NEEDLE_DRIVER_400117.json."""
import numpy as np

H = np.pi / 2
ROLL_D = {"Classic": 0.4024, "Si": 0.4532}  # Si also needs a different arm table
# alpha, a, theta offset, d, joint type
DH = [(H, 0, H, 0, "R"), (-H, 0, -H, 0, "R"), (H, 0, 0, -0.4318, "P"),
      (0, 0, 0, ROLL_D["Classic"], "R"), (-H, 0, -H, 0, "R"),
      (-H, 0.0034, 0, 0, "R"), (0, 0.0034, 0, 0, "R"), (H, 0.0034, H, 0, "R")]
TIP = 0.0171  # last wrist pivot to tip, along the tool axis
LO = np.array([-1.588, -0.925025, 0.0, -4.53786, -np.pi/4, -np.pi/4])
HI = np.array([1.588, 0.925025, 0.24, 4.53786, np.pi/4, np.pi/4])
# motor disks -> [roll, wrist_pitch, wrist_yaw, jaw]
DISK_TO_JOINT = np.array([[-1.5, 0, 0, 0], [0, 0, -0.1929, -0.1929],
                          [0, 0, -0.1929, 0.1929], [0, -1.258, 0, 0]])

def full(q):
    """6 driven joints -> 8 physical joints (pitch, yaw, yaw, pitch halves)."""
    return np.array([*q[:4], q[4]/2, q[5]/2, q[5]/2, q[4]/2])

def fk(q, tip=TIP):
    M = np.eye(4)
    for (al, a, th, d, kind), x in zip(DH, full(q)):
        th, d = (th + x, d) if kind == "R" else (th, d + x)
        ca, sa, c, s = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
        M = M @ np.array([[c, -s, 0, a], [s*ca, c*ca, -sa, -d*sa],
                          [s*sa, c*sa, ca, d*ca], [0, 0, 0, 1]])
    r = np.sqrt(0.5)
    return M @ np.array([[r, r, 0, 0], [0, 0, -1, -tip], [-r, r, 0, 0], [0, 0, 0, 1]])

def pose_error(A, B):
    return np.r_[B[:3, 3] - A[:3, 3],
                 0.5 * sum(np.cross(A[:3, i], B[:3, i]) for i in range(3))]

def jacobian(q, tip=TIP, h=1e-6):
    A, J = fk(q, tip), np.zeros((6, 6))
    for i in range(6):
        e = np.zeros(6); e[i] = h
        J[:, i] = (pose_error(A, fk(q + e, tip)) - pose_error(A, fk(q - e, tip))) / (2*h)
    return J

def ik(q0, target, tip=TIP, iters=100, tol=1e-10):
    """Newton IK from a nearby seed. Returns q or None. Does NOT enforce LO/HI."""
    q = np.array(q0, float)
    for _ in range(iters):
        dq = np.linalg.lstsq(jacobian(q, tip), pose_error(fk(q, tip), target), rcond=None)[0]
        q += dq
        if np.linalg.norm(dq) < tol:
            return q
    return None
```

### `load_model.py`

```python
"""Expand the dVRK URDF for the 5 mm scissors and load it in MuJoCo."""
import re, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
from xacrodoc import XacroDoc, packages

def load(repo="third_party/dvrk_model", instrument="400141"):
    repo = Path(repo).resolve()
    packages.update_package_cache({"dvrk_model": str(repo)})
    doc = XacroDoc.from_file(str(repo / "urdf/Classic/PSM1.urdf.xacro"),
                             subargs={"instrument": instrument})
    root = ET.fromstring(doc.to_urdf_string())
    for link in root.findall("link"):           # MuJoCo cannot read .dae
        for g in link.findall("visual") + link.findall("collision"):
            mesh = g.find("geometry/mesh")
            if mesh is None: continue
            mesh.set("filename", re.sub(r"^file://", "", mesh.get("filename")))
            if mesh.get("filename").endswith(".dae"): link.remove(g)
    opts = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
    for k, v in dict(strippath="false", fusestatic="false", discardvisual="false",
                     balanceinertia="true", boundmass="1e-4", boundinertia="1e-9").items():
        opts.set(k, v)
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    return root, spec

if __name__ == "__main__":
    root, spec = load(*sys.argv[1:])
    m = spec.compile()
    print("nq", m.nq, "neq", m.neq, "nu", m.nu, "ngeom", m.ngeom)
```

Run `python load_model.py`. Expected last line: `nq 18 neq 11 nu 0 ngeom 49`. The duplicate-name warnings about pivots are harmless.

## What has been verified

| Check | Result |
|---|---|
| `fk` against the MuJoCo model, 200 random poses over the full joint range | Agree within 0.001 mm at the last wrist pivot |
| `ik` from a nearby start, 200 random poses | 200 recovered |
| Wrist coupling | MuJoCo imports the URDF's 11 mimic joints as equality constraints automatically |
| Closed loop: 10 mm radius circle, 3 s per lap, IK every 10 ms, 1 ms physics step | Stable; 1.0 mm RMS tracking error; 6 s simulated in 2.5 s |
| Full pitch plus full yaw | Tool axis tilts 62.8° |

The closed-loop run used position actuators with arbitrary gains, armature of 1e-4 on every joint, the `implicitfast` integrator, and **no gravity or contact**. It shows that the approach works. It does not show how the real tool performs.

## Traps

1. **Wrong scissors tip frame.** In both `dvrk_model` and the dVRK tool file, the scissors' `tool_tip_link` is 7.7 mm past the last pivot and 5 mm **sideways** off the tool axis. The 7.7 mm point is really the jaw hinge; the blades end at 17.1 mm. Use `TIP = 0.0171`. The original chat first quoted 7.7 mm as the tip distance; that was wrong.
2. **Do not use the older "snake" files.** `PSM1_snake.urdf.xacro` allows ±80° per pivot, and its launch file looks for `PSM1_Snake`, with different capitals. Use `urdf/Classic/PSM1.urdf.xacro` with `instrument:=400141`.
3. **Shaft length conflict.** Intuitive's guide gives 0.46 m for the needle driver against 0.4024 m in the dVRK file. That guide page also reuses the bowel grasper's part number, so it may contain errors. Use 0.4024 m and measure a real tool if accuracy matters.
4. **`ik` ignores joint limits** and needs a nearby starting pose. Live control must handle limits and large jumps (see Build order).
5. **Control degrades near the remote centre.** The tip sits almost on it at about 2 mm insertion. Start around 100 mm and keep a minimum insertion.
6. **MuJoCo cannot read `.dae` files.** The loader drops the instrument housing for this reason. Convert it to STL or OBJ if the look matters.
7. **The loader's masses and inertias are numerical placeholders.**
8. **`kinematics.py` covers the Classic arm only.** The Si arm has its own table, `PSM_Si.json`.
9. **`pitch2.stl` is not watertight.** This is fine for display. Use simple shapes for contact.
10. **MuJoCo's passive viewer on macOS** must be started with `mjpython`, not `python`.

## Not available publicly

None of these were found for the 5 mm tools:

- cable stiffness, friction, backlash or hysteresis
- link masses and inertias
- native CAD of the wrist (the SolidWorks files in the older `dvrk-ros` repo are the robot arm)
- tip meshes for the needle driver, Maryland dissector and bowel grasper

Scissors jaw limits in the dVRK file are provisional, copied from the needle driver. Label every assumed value as an assumption, in code and in results.

## Build order

1. **Project skeleton.** Git repo, the two files above, pinned dependencies, licences. Turn the checks above into automated tests.
2. **Live viewer.** Add actuators and drive the tip from the chosen input device. Include a clutch (reposition the hand without moving the tool), motion scaling, and separate jaw control.
   *Done when* the tip follows the input smoothly in real time, with no jumps when the clutch engages.
3. **Safe inverse kinematics.** Damped least squares with joint and speed limits, starting each solve from the last solution.
   *Done when* pushing against any limit slows or stops the tool without instability.
4. **Cable-lag model.** Adjustable backlash, friction and stretch between motor disks and joints, with an on/off switch.
   *Done when* commanded and actual joint angles can be plotted side by side, with every parameter marked as assumed.
5. **Something to touch.** Simple contact shapes and a training task such as peg transfer.

This is a research and training simulation. Do not use it to command a real robot without separate validation.

## First message to paste into Claude Code

> Read HANDOVER.md in this folder. Ask me the open questions under "Ask the user before building", then do step 1 and step 2 of the build order. Run the checks before adding features, and tell me if any result differs from the handover.
