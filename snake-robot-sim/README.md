# Snake robot simulator

Live control of the tip pose of a redundant, snake-like robot. It runs on MuJoCo. A gamepad
moves the tip and the mouse moves the view. The robot is an invented design for research. It is
not a model of a commercial product, and the code must not command a real robot without separate
validation.

## Start (Windows)

Double-click `run_snake.bat`. If `davinci-5mm-sim` is already set up, nothing else is needed.
Otherwise run `setup.bat` once first (64-bit Python 3.11 or newer).

From a command prompt in this folder, `.venv\Scripts\python -m snake` does the same.

At start the program asks two questions in its console window: the number of bending segments,
2 to 6 (Enter keeps 6), and the kind of actuation lines, 1 for push-pull lines or 2 for cables
(Enter keeps push-pull lines). `--segments N` and `--lines push-pull` or `--lines cables` give the
answers on the command line and skip the questions, for example
`run_contact.bat --segments 4 --lines cables`. See [Number of segments](#number-of-segments) and
[Cables](#cables). The questions are in `snake/config.py` (`ask_segments`, `ask_lines`).

**On screen.** The world axes X (red) and Y (green) start at the base of the yellow post, on the
floor; Z, not drawn, points up. The small axes on the tip are its own x, y and z; z points out of the tip. The text at
the top left says along which world axes each stick moves or turns the tip in the current view: it
changes as you turn the view. The opposite stick direction does the reverse. A turn is given by
its axis, with the right-hand rule (thumb along the axis, fingers show the turn). Two axes, as in
"+X -Y", mean a direction between them. Controls that do not depend on the view (insertion,
roll) are not listed. OPTIONS opens the diagram of the controls in a window of its own,
which you can move, resize or close.

`--no-compensation` turns off the correction for line stretch, to see its effect.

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

A straight shaft slides and turns in the trocar. It carries N bending segments (six unless you
choose otherwise), each 30 mm long and 8 mm wide. Each segment bends in two directions, so the robot
has 2 + 2N controlled freedoms, 14 with six segments. A tip pose needs 6, which leaves 2N - 4
redundant freedoms: **8 with six segments**, none with two. The segments have no twist freedom.

The simulated robot is a chain of 5N disks on 10N elastic joints, bent by 3N lines: 30 disks,
60 joints and 18 lines with six segments. The lines run
from drives at the base, pass through the nearer segments and stretch under load. They can push as
well as pull, as in a multibackbone robot. With cables instead, see [Cables](#cables).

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

## Contact experiment

Double-click `run_contact.bat`. The robot starts beside the post and can touch it. A trace shows the
contact force.

1. Push the tip against the post with the left stick, then let go. The robot rests quietly on it.
2. Press the **right stick** like a button to add delay, 20 ms at a time. The **left stick** removes it.
3. At 80 ms or more the robot starts to bounce on and off the post within a few seconds.

Options: `--delay 120` starts with that round-trip delay (ms). `--no-force-feedback` stops the robot
from yielding to contact.

**Why it happens.** The controller follows the compliant motion control described in Section 4.3 of
the same article. It estimates the contact load from the line forces, Eq. (13), and bends the robot
away from it. This lowers the contact force, but it also closes a feedback loop through the contact.
When the force signal arrives late, the robot still backs off after it has left the post, then still
pushes after it has hit it.

| Force feedback | Delay | In contact | In free space |
|---|---|---|---|
| Off | Any | Stable, high force | Stable |
| On | Short | Stable, low force | Stable |
| On | Long | **Unstable** | Stable |

Delay alone is not enough: without force feedback it only makes the robot respond later.

Resting on the post with the target 20 mm inside it, the contact force is 0.95 N without force feedback
and 0.18 N with it. At 120 ms delay it swings between 0 and 0.56 N, about 2.3 impacts per second.

The limit depends on the yielding gain (`COMPLIANCE`, 2 rad/Nm in the program):

| Gain (rad/Nm) | Predicted limit | Longest stable | Shortest unstable |
|---|---|---|---|
| 1 | 142 ms | 150 ms | 160 ms |
| 1.5 | 75 ms | 80 ms | 90 ms |
| **2** | **49 ms** | **60 ms** | **70 ms** |
| 3 | 26 ms | 30 ms | 40 ms |
| 4 | 16 ms | 20 ms | 30 ms |

The prediction is a linear delay equation with the robot's computed stiffness and nothing fitted.
It is 4 to 11 ms below the longest stable delay. The limits belong to this invented robot.

The code is in `snake/compliance.py`, and `tools/contact_study.py` computes these numbers.

## Number of segments

Choose N when the program starts with `--segments N`, from 2 to 6. Tools and tests read the
environment variable `SNAKE_SEGMENTS` instead (`set SNAKE_SEGMENTS=4` on Windows). N cannot change
while the program runs, because the limits, line map and MuJoCo model are built for it at start.

Everything else follows from N: the lines (3 per segment, spread evenly around the robot), the
floor and post (17 mm below the tip of the straight robot at the contact experiment's insertion),
both camera views, the start poses and the diagram of the controls. The numbers in this README are
for six segments unless stated.

| Segments | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Length of the bending part | 60 mm | 90 mm | 120 mm | 150 mm | 180 mm |
| Lines, disk joints | 6, 20 | 9, 30 | 12, 40 | 15, 50 | 18, 60 |
| Controlled freedoms, spare | 6, **0** | 8, 2 | 10, 4 | 12, 6 | 14, 8 |
| Contact: loop gain at C = 2 | 0.43 | 1.05 | 1.87 | 2.99 | 4.38 |
| Contact force without, with force feedback | 5.6, 4.0 N | 2.4, 1.2 N | 1.6, 0.58 N | 1.2, 0.31 N | 0.95, 0.18 N |
| Delay limit, predicted | none | 1.3 s | 191 ms | 91 ms | 53 ms |
| Delay limit, simulated | stable at 300 ms | stable at 300 ms | 200 to 210 ms | 100 to 110 ms | 60 to 70 ms |

The predicted limits here use 3.5 ms for the delay that sampling adds. A shorter robot is stiffer,
and its bends have shorter levers to the contact point. The same yielding gain therefore relieves
less force and closes a weaker loop: with two or three segments it stays stable at every delay that
the program allows.

**Two segments.** The tip pose then fixes the body shape. The body controls (D-pad left and right,
R2) do nothing, and the diagram of the controls says so. When a segment reaches its bending limit,
no other segment can take over, so the tip falls behind in position or angle near the edge of its
range. The contact experiment starts with the tip 20 mm to the side of the shaft axis instead of
30 mm, because two segments reach 30 mm only near their bending limit.

## Cables

Choose cables with `--lines cables` or by answering 2 at start-up. Tools and tests read the
environment variable `SNAKE_LINES` (`push-pull` or `cables`). A cable can pull but not push. The
three cables of a segment, 120 degrees apart, can still bend it in any direction, so the
controller is the same: the same tip-pose control and line map. Three things change.

**Pretension that follows the pose.** Any cable that would have to push instead pulls less. For
each segment the controller adds just enough tension to all three of its cables that the least
loaded one still pulls with 2 N (`MIN_TENSION` in `control.py`). Equal tension in a segment's
cables adds no bending moment, so the pose does not change. At a bend the directions that add no
moment tilt a little, and the controller uses those, from the exact line map at that bend.

**Closer disks.** Every cable squeezes the body with its tension, and the squeeze adds up towards
the base: the first segment carries all 3N cables, about 150 N in total with six segments. A chain
of disks 6 mm apart buckles under that squeeze into an S-shape inside each segment, which the
cables cannot see or correct. A cable model on the usual 5 disks per segment had a median tip
error of 5 mm, up to 17 mm. A stiffer chain does not help: the tension needed to bend it, and so
the squeeze, rise with its stiffness (ten times stiffer joints gave 25 mm). Closer disks do help,
as on a real cable-driven robot. With cables the model has 10 disks per segment, 3 mm apart, with
the same stiffness per segment. That doubles the disk joints, and the simulation runs about two
to four times slower, still in real time.

**Load estimate.** A slack cable reads zero force and says nothing about its length, so the
contact load is estimated from the taut lines only. In a test where one cable was let out until
slack, this kept the estimate within 1e-5 Nm; using all lines gave 0.018 Nm, enough to make the
robot yield to a load that is not there.

| 20 random poses, held for 1 s | Tip error, median (largest) | Slack cables | Squeeze at the base, median |
|---|---|---|---|
| Push-pull lines, 6 segments | 0.38 mm (1.0 mm), 0.46 degrees | | |
| Cables, 6 segments | 0.13 mm (0.33 mm), 0.07 degrees | none | 148 N |
| Cables, 4 segments | 0.08 mm (0.21 mm) | none | 102 N |
| Cables, 2 segments | 0.03 mm (0.06 mm) | none | 45 N |

The cable robot is more accurate here because of its closer disks (the push-pull model on 10 disks
per segment does as well) and because its forces come from the exact line map.

**Pushed on the body.** A sideways push on the middle of the body moves the tip about as much as
with push-pull lines while all cables stay taut: 4.2 mm for 0.5 N with six segments (push-pull
4.0 mm). Larger pushes slacken cables on one side, and the robot gets softer: 1 N moves the tip
9.7 mm (push-pull 8.1 mm), 2 N 23 mm (16 mm). The pretension sets this limit: a higher
`MIN_TENSION` keeps more cables taut, but adds squeeze.

**Contact experiment.** Yielding works as with push-pull lines: pushed 20 mm past the post with
six segments, the robot settles at 0.19 N in both cases. Without yielding the cable robot presses
with 0.73 N instead of 0.95 N, because six cables go slack and the robot gets softer. With six
segments the contact loop turns unstable between 60 and 70 ms of delay, as with push-pull lines
(predicted 51 ms). With four segments the cable robot stayed stable up to 280 ms and turned
unstable at 300 ms, where push-pull lines turn unstable at 200 to 210 ms (predicted about 195 ms
for both). The theory leaves out the dynamics of the disk chain, which differ with 10 disks; we
have not checked further why. At 300 ms the swings carry the tip round the side of the post.

Not modelled: friction of the cables in their holes, which grows with tension and with the bends
they pass through, and which is usually the largest error in real cable-driven robots.

## Assumed values

All of these are assumptions: the number of segments (`--segments`), the kind of lines
(`--lines`), the minimum cable tension, disks per segment, dimensions, bending and line stiffness, limits and speeds
(`kinematics.py`, `control.py`), masses, damping, drive lag and post friction (`model.py`), and the
yielding gain, its time constant and the force sensor noise (`compliance.py`). Gravity, line
friction and backlash are not modelled. In the normal simulation there is no contact, so the robot
passes through the post and the floor. In the contact experiment it can touch the post, but not
the floor.
