"""Live viewer. Run: python -m snake [--segments N] [--lines push-pull|cables] [--contact]

The gamepad moves the robot tip; the mouse moves the view. OPTIONS opens the diagram of
the controls in a window of its own, which can be moved and resized."""
import argparse
import time
from collections import deque
from pathlib import Path

import glfw
import mujoco
import numpy as np

from . import config, overlay
from .compliance import COMPLIANCE, MAX_DELAY, RemoteControl
from .control import CONTACT_START, REDUNDANT, Teleop
from .inputs import Gamepad
from .kinematics import CABLES, N
from .model import FLOOR_Z, TIP_AXIS_LENGTH, Robot

CONTROL_DT = 0.005
# Camera: lookat, distance, azimuth, elevation. Both views follow the size of the scene,
# from the trocar (z = 0) to the floor, which depends on the number of segments
_DEPTH = -FLOOR_Z
VIEW = ((.115 * _DEPTH, 0, -_DEPTH / 2), 1.54 * _DEPTH, 90, -15)      # whole robot
CONTACT_VIEW = ((.005, 0, FLOOR_Z + .055), .20, 90, -12)            # robot and post
DELAY_STEP = 0.02          # s
TRACE_TIME, TRACE_POINTS = 5.0, 250      # force trace: seconds shown, points
# Diagram of the controls, one image per display scaling. Drawn by tools/draw_gamepad.py
DIAGRAM = Path(__file__).resolve().parent / "assets" / "gamepad.npz"
TITLE = f"Snake robot simulator, {N} segments, {'cables' if CABLES else 'push-pull lines'}"
CONTROLS_TITLE = "Snake robot controls"


def camera_axes(cam):
    """Columns: camera right, up, forward in the base frame."""
    az, el = np.radians([cam.azimuth, cam.elevation])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    return np.column_stack([np.cross(fwd, up), up, fwd])


class App:
    def __init__(self, compensate=True, contact=False, gain=COMPLIANCE, delay=0.0):
        if not glfw.init():
            raise SystemExit("Could not start the graphics window system (GLFW).")
        self.contact = contact
        self.view = CONTACT_VIEW if contact else VIEW
        self.robot = Robot(compensate, contact)
        self.remote = RemoteControl(self.robot, CONTROL_DT, gain if contact else 0, delay)
        self.model, self.data = self.robot.model, self.robot.data
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(1280, 800, TITLE, None, None)
        if not self.win:
            glfw.terminate()
            raise SystemExit("Could not open an OpenGL window. Update the graphics driver.")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.teleop = Teleop(CONTACT_START) if contact else Teleop()
        self.forces = deque(maxlen=round(TRACE_TIME / CONTROL_DT))
        self.figure = self._make_figure() if contact else None
        self.pad = Gamepad()
        self.cursor = None
        self.active = True         # False while paused with Circle
        self.title = TITLE
        self.clutch = False
        self.help = False          # OPTIONS shows the diagram of the controls
        self.diagram = self._load_diagram()
        self.controls, self.controls_ctx = self._make_controls_window()
        self._fitted = None        # the diagram resized to the controls window
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self._aim(self.cam, self.view)
        self.scene = mujoco.MjvScene(self.model, maxgeom=2000)
        self.ctx = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
        # Fonts 1.5 times larger, for the legend and the force graph
        self.text_ctx = mujoco.MjrContext(mujoco.MjModel.from_xml_string("<mujoco/>"),
                                          mujoco.mjtFontScale.mjFONTSCALE_150)
        self.home()
        glfw.set_cursor_pos_callback(self.win, self.on_cursor)
        glfw.set_scroll_callback(self.win, self.on_scroll)
        glfw.set_mouse_button_callback(self.win, self.on_button)
        self.last_click = -1.0

    # --- events
    @staticmethod
    def _aim(cam, v):
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = v

    def home(self):
        self.teleop.reset()
        self.robot.place(self.teleop.psi)
        self.remote.reset()
        self.forces.clear()

    def on_button(self, _, button, action, mods):
        """Double-click resets the view."""
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            now = glfw.get_time()
            if now - self.last_click < .3:
                self._aim(self.cam, self.view)
            self.last_click = now

    def on_cursor(self, _, x, y):
        """Left drag turns the view; right or middle drag pans it."""
        before, self.cursor = self.cursor, (x, y)
        if before is None:
            return
        dx, dy = x - before[0], y - before[1]

        def down(b):
            return glfw.get_mouse_button(self.win, b) == glfw.PRESS
        if down(glfw.MOUSE_BUTTON_LEFT):
            self.cam.azimuth -= dx * .3
            self.cam.elevation = float(np.clip(self.cam.elevation - dy * .3, -89, 89))
        elif down(glfw.MOUSE_BUTTON_RIGHT) or down(glfw.MOUSE_BUTTON_MIDDLE):
            r = camera_axes(self.cam)
            self.cam.lookat += (-dx * r[:, 0] + dy * r[:, 1]) * self.cam.distance / 800

    def on_scroll(self, _, dx, dy):
        self.cam.distance = float(np.clip(self.cam.distance * .9**dy, .03, 3))

    def pad_buttons(self, pad):
        if not pad:
            return
        new = pad[2]
        if new[glfw.GAMEPAD_BUTTON_START]:          # OPTIONS
            self.help = not self.help
        if new[glfw.GAMEPAD_BUTTON_X]:
            self.pad.change_scale(-1)
        if new[glfw.GAMEPAD_BUTTON_Y]:
            self.pad.change_scale(1)
        if new[glfw.GAMEPAD_BUTTON_BACK]:
            self.home()
        if new[glfw.GAMEPAD_BUTTON_B]:              # Circle
            self.active = not self.active
        if self.contact:                            # press a stick: less or more delay
            step = (float(new[glfw.GAMEPAD_BUTTON_RIGHT_THUMB])
                    - float(new[glfw.GAMEPAD_BUTTON_LEFT_THUMB])) * DELAY_STEP
            self.remote.delay = float(np.clip(self.remote.delay + step, 0, MAX_DELAY))

    # --- one control period, then physics
    def tick(self, pad):
        self.clutch = self.pad.clutched(pad)
        moving = bool(pad) and self.active and not self.clutch
        if moving:
            cmd = self.pad.command(CONTROL_DT, pad)
            self.teleop.update(cmd, camera_axes(self.cam), CONTROL_DT)
        else:
            self.teleop.hold()
        self.remote.step(self.teleop.psi)
        if self.contact:
            self.forces.append(np.linalg.norm(self.robot.contact_force()))

    # --- drawing
    def draw(self):
        w, h = glfw.get_framebuffer_size(self.win)
        if not w or not h:
            return
        full = mujoco.MjrRect(0, 0, w, h)
        self._render(full, self.cam)
        if self.contact:
            self._draw_forces(w, h)

    def show_status(self):
        """Gamepad name and state, in the window's title bar."""
        status = self.pad.name or self.pad.problem
        if self.pad.name and not self.active:
            status += " - PAUSED, press Circle"
        elif self.pad.name and not self.help:
            status += " - press OPTIONS for the controls"
        title = f"{TITLE} - {status}"
        if title != self.title:
            glfw.set_window_title(self.win, title)
            self.title = title

    @staticmethod
    def _make_figure():
        f = mujoco.MjvFigure()
        mujoco.mjv_defaultFigure(f)
        f.flg_extend, f.flg_legend = 0, 0
        f.flg_ticklabel[:] = 1
        f.gridsize[:] = 6, 5
        f.xformat, f.yformat = "%.0f", "%.2f"
        f.xlabel = "seconds"
        f.range[0] = -TRACE_TIME, 0
        f.linewidth = 2
        f.figurergba[:] = .97, .97, .98, 1
        f.panergba[:] = 1, 1, 1, 1
        f.gridrgb[:] = .85, .85, .87
        f.textrgb[:] = .1, .1, .1
        f.linergb[0] = .75, .25, .1
        return f

    def _draw_forces(self, w, h):
        """Force between robot and post over the last seconds, bottom right."""
        f, n = self.figure, len(self.forces)
        skip = self.forces.maxlen // TRACE_POINTS
        y = np.array(self.forces)[::-1][::skip]
        f.linepnt[0] = len(y)
        f.linedata[0][:2*len(y):2] = -np.arange(len(y)) * skip * CONTROL_DT
        f.linedata[0][1:2*len(y):2] = y
        f.range[1] = 0, max(1.0, np.ceil(y.max())) if n else 1.0
        feedback = "" if self.remote.gain else ", no force feedback"
        f.title = f"Contact force (N), delay {self.remote.delay * 1e3:.0f} ms{feedback}"
        fw, fh = min(w, 640), min(h, 330)
        # Drawn twice, one pixel apart, with nothing behind the second copy: bold text
        mujoco.mjr_figure(mujoco.MjrRect(w - fw - 12, 12, fw, fh), f, self.text_ctx)
        back, pane = f.figurergba[3], f.panergba[3]
        f.figurergba[3] = f.panergba[3] = 0
        mujoco.mjr_figure(mujoco.MjrRect(w - fw - 11, 12, fw, fh), f, self.text_ctx)
        f.figurergba[3], f.panergba[3] = back, pane

    def _load_diagram(self):
        """The images at every size (100, 150, 200 %), smallest first, upside down for
        mjr_drawPixels."""
        with np.load(DIAGRAM) as f:
            kind = ("c" if self.contact else "s") + ("" if REDUNDANT else "f")
            sizes = sorted(int(k[len(kind):]) for k in f.files
                           if k.rstrip("0123456789") == kind)
            return [np.ascontiguousarray(f[f"{kind}{p}"][::-1]) for p in sizes]

    # --- the diagram of the controls, in a window of its own
    def _make_controls_window(self):
        """Hidden until OPTIONS is pressed. It keeps the diagram's proportions when it is
        resized, and it has its own drawing context."""
        ih, iw = self.diagram[0].shape[:2]
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.FOCUS_ON_SHOW, glfw.FALSE)
        win = glfw.create_window(iw, ih, CONTROLS_TITLE, None, None)
        glfw.default_window_hints()
        if not win:
            return None, None
        glfw.set_window_aspect_ratio(win, iw, ih)
        x, y = glfw.get_window_pos(self.win)
        w, _ = glfw.get_window_size(self.win)
        glfw.set_window_pos(win, x + max(0, w - iw), y + 40)   # over the main window's right
        glfw.make_context_current(win)
        glfw.swap_interval(0)          # the main window already waits for the screen
        ctx = mujoco.MjrContext(mujoco.MjModel.from_xml_string("<mujoco/>"),
                                mujoco.mjtFontScale.mjFONTSCALE_100)
        glfw.make_context_current(self.win)
        return win, ctx

    def _sync_controls(self):
        """Show or hide the controls window to match OPTIONS. Closing it counts as OPTIONS."""
        if not self.controls:
            return
        if glfw.window_should_close(self.controls):
            glfw.set_window_should_close(self.controls, False)
            self.help = False
        shown = bool(glfw.get_window_attrib(self.controls, glfw.VISIBLE))
        if self.help and not shown:
            glfw.show_window(self.controls)
        elif shown and not self.help:
            glfw.hide_window(self.controls)

    def _draw_controls(self):
        if not (self.controls and self.help):
            return
        glfw.make_context_current(self.controls)
        w, h = glfw.get_framebuffer_size(self.controls)
        if w and h:
            image = self._fit_diagram(w, h)
            ih, iw = image.shape[:2]
            mujoco.mjr_rectangle(mujoco.MjrRect(0, 0, w, h), 1, 1, 1, 1)
            mujoco.mjr_drawPixels(image.ravel(), None,
                                  mujoco.MjrRect((w - iw) // 2, (h - ih) // 2, iw, ih),
                                  self.controls_ctx)
            glfw.swap_buffers(self.controls)
        glfw.make_context_current(self.win)

    def _fit_diagram(self, w, h):
        """The diagram scaled to fit w x h pixels, from the smallest stored size that is
        large enough. Kept until the window changes size."""
        if self._fitted is None or self._fitted[0] != (w, h):
            src = next((i for i in self.diagram if i.shape[1] >= w and i.shape[0] >= h),
                       self.diagram[-1])
            k = min(w / src.shape[1], h / src.shape[0])
            size = max(1, round(src.shape[1] * k)), max(1, round(src.shape[0] * k))
            self._fitted = (w, h), np.ascontiguousarray(resize(src, *size))
        return self._fitted[1]

    # --- the scene, with axes, labels and the legend of the sticks
    def _render(self, rect, cam):
        mujoco.mjv_updateScene(self.model, self.data, self.opt, None, cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        origin = overlay.world_origin(FLOOR_Z)
        overlay.add_world_axes(self.scene, origin)
        mujoco.mjr_render(rect, self.scene, self.ctx)
        tip = self.data.site("tip")
        labels = overlay.axis_labels(origin, np.eye(3), overlay.WORLD_AXIS_LENGTH,
                                     overlay.WORLD_AXES)
        labels += overlay.axis_labels(tip.xpos.copy(), tip.xmat.reshape(3, 3).copy(),
                                      TIP_AXIS_LENGTH, "xyz")
        overlay.draw_labels(self.scene, rect, self.ctx, labels)
        overlay.draw_legend(self.text_ctx, rect,
                            overlay.stick_legend(camera_axes(cam), self.teleop.target[:3, 2],
                                                 REDUNDANT))

    def screenshot(self):
        w, h = glfw.get_framebuffer_size(self.win)
        rgb = np.empty((h, w, 3), np.uint8)
        mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, w, h), self.ctx)
        return np.ascontiguousarray(rgb[::-1])

    def run(self, on_frame=None):
        last, owed = time.perf_counter(), 0.0
        while not glfw.window_should_close(self.win):
            glfw.poll_events()
            pad = self.pad.read()
            self.pad_buttons(pad)
            self._sync_controls()
            self.show_status()
            now = time.perf_counter()
            owed = min(owed + now - last, .1)      # after a stall, skip time rather than race
            last = now
            while owed >= CONTROL_DT:
                self.tick(pad)
                owed -= CONTROL_DT
            self.draw()
            if on_frame and on_frame(self) is False:
                break
            glfw.swap_buffers(self.win)
            self._draw_controls()
        self.ctx.free()
        self.text_ctx.free()
        if self.controls_ctx:
            self.controls_ctx.free()
        glfw.terminate()


def resize(image, w, h):
    """Bilinear resizing of an RGB image to w x h pixels, with NumPy only."""
    ih, iw = image.shape[:2]
    y = np.clip((np.arange(h) + .5) * ih / h - .5, 0, ih - 1)
    x = np.clip((np.arange(w) + .5) * iw / w - .5, 0, iw - 1)
    y0, x0 = y.astype(int), x.astype(int)
    y1, x1 = np.minimum(y0 + 1, ih - 1), np.minimum(x0 + 1, iw - 1)
    fy, fx = (y - y0)[:, None, None], (x - x0)[None, :, None]
    im = image.astype(np.float32)
    top = im[y0][:, x0] * (1 - fx) + im[y0][:, x1] * fx
    bottom = im[y1][:, x0] * (1 - fx) + im[y1][:, x1] * fx
    return (top * (1 - fy) + bottom * fy + .5).astype(np.uint8)


def main():
    p = argparse.ArgumentParser(prog="snake", description=__doc__)
    p.add_argument("--segments", type=int, default=N, metavar="N",
                   choices=range(config.MIN_SEGMENTS, config.MAX_SEGMENTS + 1),
                   help=f"number of bending segments, {config.MIN_SEGMENTS} to "
                        f"{config.MAX_SEGMENTS} (default {config.DEFAULT_SEGMENTS}). "
                        "With 2 the robot has no spare freedoms, so the body controls do nothing")
    p.add_argument("--lines", default=config.LINES, choices=config.LINE_KINDS,
                   help="push-pull lines (default), or cables, which can only pull. Without "
                        "--segments and --lines, the program asks for both at start-up")
    p.add_argument("--no-compensation", action="store_true",
                   help="turn off the correction for line stretch, to see its effect")
    p.add_argument("--contact", action="store_true",
                   help="contact experiment: the robot can touch the post and yields to it")
    p.add_argument("--delay", type=float, default=0, metavar="MS",
                   help="contact experiment: round-trip delay at the start (ms)")
    p.add_argument("--no-force-feedback", action="store_true",
                   help="contact experiment: the robot does not yield to contact")
    a = p.parse_args()
    if not 0 <= a.delay <= MAX_DELAY * 1e3:
        p.error(f"--delay must be between 0 and {MAX_DELAY * 1e3:.0f}")
    App(not a.no_compensation, a.contact, 0 if a.no_force_feedback else COMPLIANCE,
        a.delay / 1e3).run()
