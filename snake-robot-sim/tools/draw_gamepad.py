"""Maintainers only: redraw snake/assets/gamepad.npz, the diagram of the controls.

Needs `pip install matplotlib`. Run it after changing a control in inputs.py or app.py.
The result is committed, so users never run this.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, PathPatch  # noqa: E402
from matplotlib.path import Path as Curve  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "snake" / "assets" / "gamepad.npz"
W, H = 960, 400                       # size at 100 % display scaling
SCALES = (100, 150, 200)              # percent
# Labels left out of the diagram for now, at the user's request (17 December 2026).
# The buttons still work. To restore a label, remove its name here and run this script
HIDDEN = {"L2, hold", "R2", "OPTIONS", "Triangle", "Cross, hold", "Square"}
# Text that differs in the contact experiment
CONTACT_TEXT = {"Left stick": "move tip; press for less delay",
                "Right stick": "point the tip; press for more delay"}
# Text that differs for a robot without spare freedoms (two segments)
FIXED_TEXT = {"D-pad left, right": "no effect with 2 segments",
              "R2": "no effect with 2 segments"}
LINE, BODY, PART, TEXT, SOFT = "#4a4f57", "#eef0f3", "#ffffff", "#15181c", "#666c75"


def draw(percent, contact=False, spare=True):
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=percent)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, W), ylim=(0, H))
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((1, 1), W-2, H-2, boxstyle="square,pad=0", fc="#fbfbfc",
                                ec="#9a9fa6", lw=1))

    def box(x, y, w, h, fc=PART, r=5):
        ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h, fc=fc, ec=LINE, lw=1.2,
                                    boxstyle=f"round,pad=0,rounding_size={r}"))

    def label(points, text, key, side):
        """Leader line from a control to its label. side -1 is left, 1 is right."""
        if key in HIDDEN:
            return
        if contact:
            text = CONTACT_TEXT.get(key, text)
        if not spare:
            text = FIXED_TEXT.get(key, text)
        ax.plot(*zip(*points), color="#9aa1ab", lw=1, zorder=5, solid_capstyle="round")
        ax.add_patch(Circle(points[0], 2.4, fc="#1F3864", ec="none", zorder=6))
        x, y = points[-1]
        ax.text(x + 7*side, y + 8, key, ha="left" if side > 0 else "right", va="center",
                fontsize=8, color=SOFT)
        ax.text(x + 7*side, y - 6, text, ha="left" if side > 0 else "right", va="center",
                fontsize=9.5, color=TEXT)

    m = W / 2
    for s in (-1, 1):                                   # triggers and shoulder buttons
        box(m + 108*s, 337, 62, 26, r=8)
        box(m + 108*s, 309, 70, 16, r=5)
        ax.text(m + 108*s, 337, "L2" if s < 0 else "R2", ha="center", va="center", fontsize=8)
        ax.text(m + 108*s, 308.5, "L1" if s < 0 else "R1", ha="center", va="center", fontsize=7.5)
    right = [(0, 300), (70, 300), (100, 304), (150, 300), (172, 280), (192, 240), (212, 150),
             (214, 100), (200, 66), (172, 62), (150, 84), (132, 122), (116, 144), (80, 146),
             (0, 146)]
    pts = right + [(-x, y) for x, y in right[::-1][1:-1]]
    pts = np.array([(m + x, y) for x, y in pts])
    mid = (pts + np.roll(pts, -1, axis=0)) / 2          # smooth closed outline
    verts, codes = [mid[-1]], [Curve.MOVETO]
    for p, q in zip(pts, mid):
        verts += [p, q]
        codes += [Curve.CURVE3] * 2
    ax.add_patch(PathPatch(Curve(verts, codes), fc=BODY, ec=LINE, lw=1.6))

    dx, dy = m - 122, 238                               # D-pad
    a, b = 11, 33
    ax.add_patch(Polygon([(dx+x, dy+y) for x, y in
                          [(-a, b), (a, b), (a, a), (b, a), (b, -a), (a, -a), (a, -b), (-a, -b),
                           (-a, -a), (-b, -a), (-b, a), (-a, a)]], fc=PART, ec=LINE, lw=1.2,
                         joinstyle="round"))
    for ux, uy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        c, n = np.array([dx + 23*ux, dy + 23*uy]), np.array([-uy, ux])
        u = np.array([ux, uy])
        ax.add_patch(Polygon([c + 5*u, c - 3*u + 5*n, c - 3*u - 5*n], fc=SOFT, ec="none"))
    fx, fy, d = m + 122, 238, 27                        # face buttons
    for ux, uy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        ax.add_patch(Circle((fx + d*ux, fy + d*uy), 13, fc=PART, ec=LINE, lw=1.2))
    sym = dict(fc="none", ec=LINE, lw=1.4)
    ax.add_patch(Polygon([(fx, fy+d+6.5), (fx-6, fy+d-4), (fx+6, fy+d-4)], **sym))
    ax.add_patch(Circle((fx+d, fy), 5.6, **sym))
    ax.add_patch(Polygon([(fx-d+x, fy+y) for x, y in ((-5, -5), (5, -5), (5, 5), (-5, 5))], **sym))
    for k in (1, -1):
        ax.plot([fx-5, fx+5], [fy-d-5*k, fy-d+5*k], color=LINE, lw=1.4)
    for s in (-1, 1):                                   # sticks, small buttons
        ax.add_patch(Circle((m + 58*s, 182), 30, fc="#dfe2e7", ec=LINE, lw=1.2))
        ax.add_patch(Circle((m + 58*s, 182), 20, fc=PART, ec=LINE, lw=1.2))
        box(m + 58*s, 272, 11, 22, r=5)

    L, R = 232, W - 232
    label([(m-120, 342), (L+16, 362), (L, 362)], "fine motion", "L2, hold", -1)
    label([(m-134, 309), (L+16, 316), (L, 316)], "roll tip left", "L1", -1)
    label([(m-58, 280), (m-82, 293), (m-150, 293), (L+22, 270), (L, 270)],
          "return to start pose", "SHARE", -1)
    label([(dx, dy+23), (dx-26, dy+23), (L+30, 224), (L, 224)],
          "move tip in, out", "D-pad up, down", -1)
    label([(dx-23, dy), (L+38, 178), (L, 178)],
          "push body sideways, tip stays", "D-pad left, right", -1)
    label([(m-58, 182), (m-108, 120), (m-140, 40), (L, 40)],
          "move tip left, right, up, down", "Left stick", -1)
    label([(m+120, 342), (R-16, 362), (R, 362)], "straighten body, tip stays", "R2", 1)
    label([(m+134, 309), (R-16, 316), (R, 316)], "roll tip right", "R1", 1)
    label([(m+58, 280), (m+82, 293), (m+150, 293), (R-22, 270), (R, 270)],
          "show or hide this window", "OPTIONS", 1)
    label([(fx+10, fy+d+4), (R-30, 224+2), (R, 226)], "faster", "Triangle", 1)
    label([(fx+d+10, fy-4), (R-38, 182), (R, 182)], "pause or resume", "Circle", 1)
    label([(fx+9, fy-d-7), (R-46, 138), (R, 138)], "robot holds still", "Cross, hold", 1)
    label([(fx-d-4, fy-11), (fx-d+2, 178), (R-70, 94), (R, 94)], "slower", "Square", 1)
    label([(m+58, 182), (m+108, 120), (m+140, 40), (R, 40)], "point the tip", "Right stick", 1)
    fig.canvas.draw()
    rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    assert rgb.shape == (H * percent // 100, W * percent // 100, 3)
    return rgb


if __name__ == "__main__":
    # Keys: s (normal) or c (contact experiment), f if the body cannot move on its own,
    # then the display scaling in percent
    images = {f"{kind}{fixed}{p}": draw(p, kind == "c", not fixed)
              for p in SCALES for kind in "sc" for fixed in ("", "f")}
    OUT.parent.mkdir(exist_ok=True)
    np.savez_compressed(OUT, **images)
    print("wrote", OUT, OUT.stat().st_size // 1024, "KB")
