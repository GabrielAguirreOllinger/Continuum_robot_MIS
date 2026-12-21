"""What is drawn on top of the scene: the world axes, axis labels and the legend that
says which way the gamepad moves the tip in the current view.

The world frame has its origin at the base of the post (on the floor, below the shaft
axis) and the directions of MuJoCo's world: z up, x and y level."""
import mujoco
import numpy as np

AXIS_COLORS = ((.85, .2, .2), (.2, .62, .3), (.15, .35, .9))     # x, y, z
WORLD_AXIS_LENGTH = .06      # m; the z axis rises 15 mm above the 45 mm post
WORLD_AXIS_WIDTH = .0012     # m
LABEL_GAP = 1.25             # labels sit a little beyond the end of each axis


def world_origin(floor_z):
    return np.array([0., 0., floor_z])


def add_world_axes(scene, origin, length=WORLD_AXIS_LENGTH, width=WORLD_AXIS_WIDTH):
    """Three arrows from the origin, added to the scene after mjv_updateScene."""
    for axis, rgb in zip(np.eye(3), AXIS_COLORS):
        if scene.ngeom >= scene.maxgeom:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3),
                            np.zeros(9), np.array([*rgb, 1.]))
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, origin, origin + axis * length)
        g.size[2] *= 2      # an arrow is drawn half as long as its length field
        scene.ngeom += 1


def axis_labels(origin, rotation, length, names):
    """(text, 3D point, colour) at the end of each axis of a frame."""
    return [(n, origin + rotation[:, i] * length * LABEL_GAP, AXIS_COLORS[i])
            for i, n in enumerate(names)]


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


def direction(v, names="XYZ"):
    """A direction in world axes, such as '+X' or '+0.87X -0.50Y'."""
    v = np.asarray(v, float)
    v = v / np.linalg.norm(v)
    i = int(np.argmax(np.abs(v)))
    if abs(v[i]) > .985:
        return f"{'+' if v[i] > 0 else '-'}{names[i]}"
    return " ".join(f"{c:+.2f}{n}" for c, n in zip(v, names) if abs(c) >= .05)


def stick_legend(view, tip_axis, redundant=True):
    """Two columns for mjr_overlay: control, and what it does in world axes.

    view: columns camera right, up, forward (world). tip_axis: the tip's z axis.
    Each move is the direction the tip travels. Each turn is a rotation axis, with the
    right-hand rule: thumb along the axis, fingers curl the way the tip turns."""
    a = np.asarray(tip_axis) / np.linalg.norm(tip_axis)
    rows = [("STICKS IN WORLD AXES", "these change when the view turns"),
            ("Left, down, L1", "the reverse of the line below"),
            ("Left stick right", "move tip  " + direction(view[:, 0])),
            ("Left stick up", "move tip  " + direction(view[:, 1])),
            ("D-pad up", "move tip  " + direction(view[:, 2]) + "  (into the view)")]
    for name, toward in (("Right stick right", view[:, 0]), ("Right stick up", view[:, 1])):
        turn = np.cross(a, toward)
        rows.append((name, "no turn: tip points this way" if np.linalg.norm(turn) < .05 else
                     "turn about " + direction(turn) + "  (right-hand rule)"))
    rows.append(("R1", "roll about tip axis z  " + direction(a)))
    if redundant:
        rows.append(("D-pad right", "push body " + direction(view[:, 0]) + ", tip stays"))
    return "\n".join(r[0] for r in rows), "\n".join(r[1] for r in rows)
