# 5 mm instrument simulator

Live control of a simulated da Vinci Classic arm (PSM) holding Intuitive's 5 mm snake-wrist
round tip scissors (400141). It runs on MuJoCo. A gamepad moves the instrument and the mouse moves the view.

Research and training simulation only. Do not use it to command a real robot without
separate validation.

## Start (Windows)

You need 64-bit [Python 3.11 or newer](https://www.python.org/downloads/) and
[Git for Windows](https://git-scm.com/download/win). Visual Studio is not required.

1. Double-click `setup.bat` once. It installs the packages, downloads the 3D meshes and runs the checks.
2. Double-click `run.bat`.
3. Connect a gamepad. It controls the instrument straight away; **OPTIONS** pauses.

If the meshes cannot be downloaded, the simulator uses simple shapes with the same motion.

## Controls

Button names are those of a DualShock 4 style gamepad, such as the GAMINJA P48.

| Instrument | Gamepad | Xbox name |
|---|---|---|
| Move tip left, right, up, down | Left stick | |
| Move tip in and out | D-pad up, down | |
| Point the jaws | Right stick | |
| Roll | L1, R1 | LB, RB |
| Close jaws | R2 (proportional) | RT |
| Jaw opening | D-pad left, right | |
| Fine motion | L2, held | LT |
| Motion scale down, up | Square, Triangle | X, Y |
| Clutch: tool holds still | Cross, held | A |
| Pause or resume control | OPTIONS | Start |
| Return to start position | SHARE | Back |
| Show or hide the instructions | Circle | B |

| View | Mouse |
|---|---|
| Rotate | Left drag |
| Pan | Right or middle drag |
| Zoom | Wheel |
| Reset | Double-click |

Tool motion follows the current view. The window's title bar shows the gamepad's name, or why
none is in use. The gamepad also works while another window is in front; press OPTIONS to pause.
Speeds are at the top of `psm5mm/inputs.py`.

## Layout

| File | Purpose |
|---|---|
| `psm5mm/kinematics.py` | Arm and wrist geometry, limits, Jacobian |
| `psm5mm/control.py` | Clutch, joint and speed limits, inverse kinematics. Independent of the simulator |
| `psm5mm/inputs.py` | Gamepad |
| `psm5mm/model.py` | MuJoCo model, servos, scene |
| `psm5mm/app.py` | Window, mouse view control and main loop |

Joint names and order follow the da Vinci Research Kit (dVRK).
Run the tests with `.venv\Scripts\python -m pytest`.

## Assumed values

These are not da Vinci data:

- joint inertias and servo bandwidth (`model.py`)
- joint speed limits (`control.py`)
- input sensitivities (`inputs.py`)
- jaw range 0 to 50 degrees, which the dVRK file copies from the needle driver

Gravity and contact are off, so the tool passes through the pegs.

## Known behaviour

When the tip is pushed past its reach, the wrist bends to gain the last few millimetres, because
tip position has priority over jaw direction.

## Changes from the original handover

See `docs/HANDOVER-original.md`. Differences found while building:

1. **Control is lost near 24 mm insertion, not 2 mm.** At 24 mm the wrist sits on the remote centre, so the
   arm cannot move it sideways. Minimum insertion is set to 60 mm, which also keeps the wrist clear of the cannula.
2. **The public model allows less arm travel than the dVRK controller:** yaw ±90° against ±91°, and pitch ±45°
   against ±53°. The controller's values are used.

## Next steps

1. Cable-lag model: backlash, friction and stretch between motor disks and joints.
2. Contact and a training task such as peg transfer.

Third-party licences: `THIRD_PARTY_LICENSES.txt`. Check them before any commercial use.
