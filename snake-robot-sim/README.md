# Snake robot simulator

Live control of the tip pose of a redundant, snake-like robot. It runs on MuJoCo. A gamepad
moves the tip and the mouse moves the view. The robot is an invented design for research. It is
not a model of a commercial product, and the code must not command a real robot without separate
validation.

## Start (Windows)

Double-click `run_snake.bat`. If `davinci-5mm-sim` is already set up, nothing else is needed.
Otherwise run `setup.bat` once first (64-bit Python 3.11 or newer).

`run_snake.bat --no-compensation` turns off the correction for line stretch, to see its effect.

## Controls

Button names are those of a DualShock 4 style gamepad, such as the GAMINJA P48.

| Robot | Gamepad |
|---|---|
| Move tip left, right, up, down | Left stick |
| Move tip in and out | D-pad up, down |
| Point the tip | Right stick |
| Roll the tip | L1, R1 |
| Fine motion | L2, held |
| **Push the body sideways while the tip stays** | D-pad left, right |
| **Let the body straighten while the tip stays** | R2 |
| Motion scale down, up | Square, Triangle |
| Clutch: robot holds still | Cross, held |
| Pause or resume control | Circle |
| Return to start pose | SHARE |
| Show or hide the diagram of the controls | OPTIONS |

The diagram is hidden at the start. For now it leaves out the labels of these buttons, which still
work as in the table above: **L2, R2, OPTIONS, Triangle, Cross and Square**. To restore a label,
remove its name from `HIDDEN` in `tools/draw_gamepad.py` and run that script.
Run it as well after changing a control.

Mouse: left drag rotates the view, right or middle drag pans, the wheel zooms, double-click resets.
Motion follows the current view. The arrows at the tip are its x (red), y (green) and z (blue) axes.

## The robot

A straight shaft slides and turns in the trocar. It carries six bending segments, each 30 mm long
and 8 mm wide. Each segment bends in two directions, so the robot has 2 + 6 x 2 = 14 controlled
freedoms. A tip pose needs 6, which leaves **8 redundant freedoms**. The segments have no twist
freedom.

The simulated robot is a chain of 30 disks on 60 elastic joints, bent by 18 lines. The lines run
from drives at the base, pass through the nearer segments and stretch under load. They can push as
well as pull, as in a multibackbone robot.

## The control method

This is the position control loop of Figure 9 in P. E. Dupont, N. Simaan, H. Choset and C. Rucker,
"Continuum robots for medical interventions", Proc. IEEE 110(7), 2022. Equation numbers are those
of the project's summary of that article.

| Step in Figure 9 | Here | Code |
|---|---|---|
| Direct kinematics | Each segment is a circular arc, Eq. (4) and (5) | `kinematics.fk` |
| Tip error to configuration rates | Pseudoinverse of the Jacobian, Eq. (11), plus a null-space term | `control.solve_step` |
| Configuration to drive positions | Line lengths, the integral of Eq. (12) | `kinematics.line_lengths` |
| Actuation compensation | Nominal statics, Eq. (13), then stretch = force / stiffness | `control.line_positions` |
| Low-level control | First-order lag of 10 ms in place of a motor PID loop | `model.build` |

Two additions to the article's scheme:

- **Null-space term.** It uses the redundancy to straighten the body, or to push it sideways.
- **Limits.** Bending, travel and speed limits are respected. When one segment reaches a limit, the
  others take over.

As in Figure 9, the controller uses its own model of the configuration. It has no shape or tip sensor.

## Simulation results

| Test | With compensation | Without |
|---|---|---|
| Circle, 15 mm radius, 6 s, RMS tip error | 0.19 mm, 0.02° | 3.2 mm, 3.2° |
| Random poses at rest, up to 1 rad in each bending direction, worst of 8 | 1.1 mm | 8.2 mm |

With compensation, what remains is mostly the difference between the circular arcs in the controller
and the chain of disks in the simulated robot. The controller also knows the exact line and bending
stiffness here. A real robot would not be known that well, so expect larger errors.

## Assumed values

All of these are assumptions: dimensions, bending and line stiffness, limits and speeds
(`kinematics.py`, `control.py`), and masses, damping and drive lag (`model.py`). Gravity, friction,
backlash and contact are not modelled, so the robot passes through the post and the floor.
