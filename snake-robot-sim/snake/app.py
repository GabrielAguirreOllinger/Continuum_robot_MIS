"""Live viewer. Run: python -m snake [--segments N] [--contact]

The gamepad moves the robot tip; the mouse moves the view."""
import argparse
import time
from collections import deque
from pathlib import Path

import glfw
import mujoco
import numpy as np

from . import config
from .compliance import COMPLIANCE, MAX_DELAY, RemoteControl
from .control import CONTACT_START, REDUNDANT, Teleop
from .inputs import Gamepad
from .kinematics import N
from .model import FLOOR_Z, Robot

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
TITLE = f"Snake robot simulator, {N} segments"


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
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self._aim(self.cam, self.view)
        self.scene = mujoco.MjvScene(self.model, maxgeom=2000)
        self.ctx = mujoco.MjrContext(self.model, mujoco.mjtFontScale.mjFONTSCALE_100)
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
        if self.contact and not self.help:
            self._draw_forces(w, h)
        if self.help:
            self._draw_diagram(w, h)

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
        fw, fh = min(w, 460), min(h, 240)
        mujoco.mjr_figure(mujoco.MjrRect(w - fw - 12, 12, fw, fh), f, self.ctx)

    def _load_diagram(self):
        """The images, largest first, up to the display scaling (100, 150, 200 %)."""
        scale = max(100, round(glfw.get_window_content_scale(self.win)[0] * 100))
        with np.load(DIAGRAM) as f:
            kind = ("c" if self.contact else "s") + ("" if REDUNDANT else "f")
            sizes = sorted((int(k[len(kind):]) for k in f.files
                            if k.rstrip("0123456789") == kind), reverse=True)
            return [np.ascontiguousarray(f[f"{kind}{p}"][::-1]) for p in sizes if p <= scale]

    def _draw_diagram(self, w, h):
        """Bottom centre, in the largest size that fits the window."""
        image = next((i for i in self.diagram if i.shape[1] <= w and i.shape[0] <= h),
                     self.diagram[-1])
        ih, iw = image.shape[:2]
        rect = mujoco.MjrRect(max(0, (w - iw) // 2), min(12, max(0, h - ih)), iw, ih)
        # This also turns off depth testing, which would hide the image behind the scene
        mujoco.mjr_rectangle(rect, 1, 1, 1, 1)
        mujoco.mjr_drawPixels(image.ravel(), None, rect, self.ctx)

    def _render(self, rect, cam):
        mujoco.mjv_updateScene(self.model, self.data, self.opt, None, cam,
                               mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        mujoco.mjr_render(rect, self.scene, self.ctx)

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
        self.ctx.free()
        glfw.terminate()


def main():
    p = argparse.ArgumentParser(prog="snake", description=__doc__)
    p.add_argument("--segments", type=int, default=N, metavar="N",
                   choices=range(config.MIN_SEGMENTS, config.MAX_SEGMENTS + 1),
                   help=f"number of bending segments, {config.MIN_SEGMENTS} to "
                        f"{config.MAX_SEGMENTS} (default {config.DEFAULT_SEGMENTS}). "
                        "With 2 the robot has no spare freedoms, so the body controls do nothing")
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
