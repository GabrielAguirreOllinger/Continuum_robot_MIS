"""Live viewer. Run: python -m snake

The gamepad moves the robot tip; the mouse moves the view."""
import argparse
import time
from pathlib import Path

import glfw
import mujoco
import numpy as np

from .control import Teleop
from .inputs import Gamepad
from .model import Robot

CONTROL_DT = 0.005
# lookat, distance, azimuth, elevation
VIEW = ((.03, 0, -.13), .40, 90, -15)
# Diagram of the controls, one image per display scaling. Drawn by tools/draw_gamepad.py
DIAGRAM = Path(__file__).resolve().parent / "assets" / "gamepad.npz"
TITLE = "Snake robot simulator"


def camera_axes(cam):
    """Columns: camera right, up, forward in the base frame."""
    az, el = np.radians([cam.azimuth, cam.elevation])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    return np.column_stack([np.cross(fwd, up), up, fwd])


class App:
    def __init__(self, compensate=True):
        if not glfw.init():
            raise SystemExit("Could not start the graphics window system (GLFW).")
        self.robot = Robot(compensate)
        self.model, self.data = self.robot.model, self.robot.data
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(1280, 800, TITLE, None, None)
        if not self.win:
            glfw.terminate()
            raise SystemExit("Could not open an OpenGL window. Update the graphics driver.")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.teleop = Teleop()
        self.pad = Gamepad()
        self.cursor = None
        self.active = True         # False while paused with Circle
        self.title = TITLE
        self.clutch = False
        self.help = False          # OPTIONS shows the diagram of the controls
        self.diagram = self._load_diagram()
        self.opt = mujoco.MjvOption()
        self.cam = mujoco.MjvCamera()
        self._aim(self.cam, VIEW)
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

    def on_button(self, _, button, action, mods):
        """Double-click resets the view."""
        if button == glfw.MOUSE_BUTTON_LEFT and action == glfw.PRESS:
            now = glfw.get_time()
            if now - self.last_click < .3:
                self._aim(self.cam, VIEW)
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

    # --- one control period, then physics
    def tick(self, pad):
        self.clutch = self.pad.clutched(pad)
        moving = bool(pad) and self.active and not self.clutch
        if moving:
            cmd = self.pad.command(CONTROL_DT, pad)
            self.teleop.update(cmd, camera_axes(self.cam), CONTROL_DT)
        else:
            self.teleop.hold()
        self.robot.command(self.teleop.psi)
        self.robot.step(CONTROL_DT)

    # --- drawing
    def draw(self):
        w, h = glfw.get_framebuffer_size(self.win)
        if not w or not h:
            return
        full = mujoco.MjrRect(0, 0, w, h)
        self._render(full, self.cam)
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

    def _load_diagram(self):
        """The images, largest first, up to the display scaling (100, 150, 200 %)."""
        scale = max(100, round(glfw.get_window_content_scale(self.win)[0] * 100))
        with np.load(DIAGRAM) as f:
            sizes = sorted((int(k[1:]) for k in f.files), reverse=True)
            return [np.ascontiguousarray(f[f"s{p}"][::-1]) for p in sizes if p <= scale]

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
    p.add_argument("--no-compensation", action="store_true",
                   help="turn off the correction for line stretch, to see its effect")
    a = p.parse_args()
    App(compensate=not a.no_compensation).run()
