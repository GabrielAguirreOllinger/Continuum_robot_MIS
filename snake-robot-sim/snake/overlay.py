"""What is drawn on top of the scene: the world axes, axis labels and the legend that
says which way the gamepad moves the tip in the current view. The world frame is shown
by its X and Y axes only, on the floor; Z is up.

The world frame has its origin at the base of the post (on the floor, below the shaft
axis) and the directions of MuJoCo's world: z up, x and y level."""
import mujoco
import numpy as np

AXIS_COLORS = ((.85, .2, .2), (.2, .62, .3), (.15, .35, .9))     # x, y, z
WORLD_AXES = "XY"            # drawn world axes; Z (up) is left out
WORLD_AXIS_LENGTH = .06      # m
WORLD_AXIS_WIDTH = .0012     # m
LABEL_GAP = 1.25             # labels sit a little beyond the end of each axis


def world_origin(floor_z):
    return np.array([0., 0., floor_z])


def add_world_axes(scene, origin, length=WORLD_AXIS_LENGTH, width=WORLD_AXIS_WIDTH,
                   names=WORLD_AXES):
    """An arrow from the origin for each named axis, added after mjv_updateScene."""
    for i in ("XYZ".index(n) for n in names):
        axis, rgb = np.eye(3)[i], AXIS_COLORS[i]
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                            np.zeros(9), np.array([*rgb, 1.]))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, origin, origin + axis * length)
        g.size[2] *= 2      # an arrow is drawn half as long as its length field
        scene.ngeom += 1


def axis_labels(origin, rotation, length, names):
    """(text, 3D point, colour) at the end of each named axis of a frame (x, y, z in any
    case)."""
    return [(n, origin + rotation[:, i] * length * LABEL_GAP, AXIS_COLORS[i])
            for n, i in ((n, "xyz".index(n.lower())) for n in names)]


def project(scene, viewport, point):
    """Where a 3D point appears, in coordinates relative to the viewport (0 to 1), or None
    if it is behind the camera. Uses the camera that mjv_updateScene set up."""
    cam = mujoco.mjv_averageCamera(scene.camera[0], scene.camera[1])   # the two stereo eyes
    pos, fwd, up = np.array(cam.pos), np.array(cam.forward), np.array(cam.up)
    d = np.asarray(point) - pos
    depth = d @ fwd
    if depth <= cam.frustum_near:
        return None
    right = np.cross(fwd, up)
    half_h = (cam.frustum_top - cam.frustum_bottom) / 2
    mid_h = (cam.frustum_top + cam.frustum_bottom) / 2
    half_w = cam.frustum_width or half_h * viewport.width / viewport.height
    x = (d @ right * cam.frustum_near / depth - cam.frustum_center) / half_w
    y = (d @ up * cam.frustum_near / depth - mid_h) / half_h
    return (x + 1) / 2, (y + 1) / 2


def draw_labels(scene, viewport, ctx, labels, font=mujoco.mjtFont.mjFONT_BIG):
    for text, point, rgb in labels:
        at = project(scene, viewport, point)
        if at and 0 <= at[0] <= 1 and 0 <= at[1] <= 1:
            mujoco.mjr_text(font, text, ctx, at[0], at[1], *(c * .8 for c in rgb))


OFF_AXIS = np.sin(np.radians(22.5))    # a direction this far off an axis also names it


def direction(v, names="XYZ"):
    """The world axes that a direction lies along, with signs and no numbers: '+X', or
    '+X -Y' when it lies between two axes (each at least 22.5 degrees from the other)."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    order = np.argsort(-np.abs(v))
    return " ".join(f"{'+' if v[i] > 0 else '-'}{names[i]}" for i in order
                    if abs(v[i]) >= OFF_AXIS)


def stick_legend(view, tip_axis, redundant=True):
    """Rows (control, effect) for the controls whose effect depends on the view: where
    they move or turn the tip, in world axes. Turns are given by their axis, with the
    right-hand rule. The opposite stick direction does the reverse.

    view: columns camera right, up, forward (world). tip_axis: the tip's z axis."""
    a = np.asarray(tip_axis) / np.linalg.norm(tip_axis)
    rows = [("Tip, in world axes", "turns: right-hand rule"),
            ("Left stick right", "move " + direction(view[:, 0])),
            ("Left stick up", "move " + direction(view[:, 1])),
            ("D-pad up", "move " + direction(view[:, 2]))]
    for name, toward in (("Right stick right", view[:, 0]), ("Right stick up", view[:, 1])):
        turn = np.cross(a, toward)
        rows.append((name, "none" if np.linalg.norm(turn) < .05 else "turn " + direction(turn)))
    if redundant:
        rows.append(("D-pad right", "body " + direction(view[:, 0])))
    return rows


def draw_legend(ctx, viewport, rows, margin=10, gap=24):
    """Black text in two columns at the top left, with no background."""
    font = mujoco.mjtFont.mjFONT_NORMAL
    width = max(sum(ctx.charWidth[ord(c)] for c in left) for left, _ in rows)
    for i, (left, right) in enumerate(rows):
        y = 1 - (margin + (i + 1) * ctx.charHeight * 1.05) / viewport.height
        for x, text in ((margin, left), (margin + width + gap, right)):
            mujoco.mjr_text(font, text, ctx, x / viewport.width, y, 0, 0, 0)
