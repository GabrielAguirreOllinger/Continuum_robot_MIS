"""Live viewer. Run: python -m psm5mm

The gamepad moves the instrument; the mouse moves the view."""
import argparse
import time

import glfw
import mujoco
import numpy as np

from . import kinematics as K
from .control import Teleop
from .inputs import Gamepad
from .model import TIMESTEP, build, joint_positions, set_pose

CONTROL_DT = 0.005
# lookat, distance, azimuth, elevation
VIEW = ((0, 0, -.145), .11, 90, -35)
INSET = ((0, 0, -.075), .28, 35, -10)
HELP_KEYS = ("GAMEPAD\nStart\nA (hold)\nLeft stick\nD-pad up, down\nRight stick\nBumpers\n"
             "Right trigger\nD-pad left, right\nX, Y\nLeft trigger (hold)\nBack\nB")
HELP_TEXT = (" \ntake or release control\nclutch: tool holds still\nmove tip in the view\n"
             "move tip in and out\npoint the jaws\nroll\nclose jaws\njaw opening\n"
             "motion scale\nfine motion\nreturn to start position\nshow or hide this list")


def camera_axes(cam):
    """Columns: camera right, up, forward in the base frame."""
    az, el = np.radians([cam.azimuth, cam.elevation])
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    up = np.array([-np.sin(el) * np.cos(az), -np.sin(el) * np.sin(az), np.cos(el)])
    return np.column_stack([np.cross(fwd, up), up, fwd])


class App:
    def __init__(self, simple=None):
        if not glfw.init():
            raise SystemExit("Could not start the graphics window system (GLFW).")
        self.model, self.data = build(simple)
        glfw.window_hint(glfw.SAMPLES, 4)
        self.win = glfw.create_window(1280, 800, "5 mm instrument simulator", None, None)
        if not self.win:
            glfw.terminate()
            raise SystemExit("Could not open an OpenGL window. Update the graphics driver.")
        glfw.make_context_current(self.win)
        glfw.swap_interval(1)
        self.teleop = Teleop()
        self.pad = Gamepad()
        self.cursor = None
        self.active = False        # has the person taken control?
        self.clutch = False
        self.help = True
        self.opt = mujoco.MjvOption()
        self.cam, self.inset = mujoco.MjvCamera(), mujoco.MjvCamera()
        self._aim(self.cam, VIEW)
        self._aim(self.inset, INSET)
        self.scene = mujoco.MjvScene(self.model, maxgeom=500)
        self.ctx = mujoco.MjrContext(self.model, self._font_scale())
        self.home()
        glfw.set_cursor_pos_callback(self.win, self.on_cursor)
        glfw.set_scroll_callback(self.win, self.on_scroll)
        glfw.set_mouse_button_callback(self.win, self.on_button)
        self.last_click = -1.0

    def _font_scale(self):
        """Match the Windows display scaling (100, 150, 200 %...)."""
        s = int(np.clip(round(glfw.get_window_content_scale(self.win)[0] * 2) * 50, 100, 300))
        return mujoco.mjtFontScale(s)

    # --- events
    @staticmethod
    def _aim(cam, v):
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = v

    def home(self):
        self.teleop.reset()
        set_pose(self.model, self.data, self.teleop.q, self.teleop.jaw)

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
        # Unplugged, or another window is in front: let go of the tool
        if not pad or not glfw.get_window_attrib(self.win, glfw.FOCUSED):
            self.active = False
            return
        new = pad[2]
        if new[glfw.GAMEPAD_BUTTON_START]:
            self.active = not self.active
        if new[glfw.GAMEPAD_BUTTON_X]:
            self.pad.change_scale(-1)
        if new[glfw.GAMEPAD_BUTTON_Y]:
            self.pad.change_scale(1)
        if new[glfw.GAMEPAD_BUTTON_BACK]:
            self.home()
        if new[glfw.GAMEPAD_BUTTON_B]:
            self.help = not self.help

    # --- one control period, then physics
    def tick(self, pad):
        self.clutch = self.pad.clutched(pad)
        moving = self.active and not self.clutch
        if moving:
            cmd = self.pad.command(CONTROL_DT, pad)
            self.teleop.update(cmd, camera_axes(self.cam), CONTROL_DT)
        else:
            self.teleop.hold()
        for n, v in zip(K.JOINTS, self.teleop.q):
            self.data.actuator(n).ctrl[0] = v
        self.data.actuator("jaw").ctrl[0] = self.teleop.jaw
        mujoco.mj_step(self.model, self.data, round(CONTROL_DT / TIMESTEP))

    # --- drawing
    def draw(self):
        w, h = glfw.get_framebuffer_size(self.win)
        if not w or not h:
            return
        full = mujoco.MjrRect(0, 0, w, h)
        self._render(full, self.cam)
        x, y, iw, ih = w - w // 4 - 12, 12, w // 4, h // 3
        mujoco.mjr_rectangle(mujoco.MjrRect(x - 2, y - 2, iw + 4, ih + 4), .6, .6, .6, 1)
        self._render(mujoco.MjrRect(x, y, iw, ih), self.inset)
        q = joint_positions(self.data)
        state = "CONTROL" if self.active else "RELEASED - press Start"
        if not self.pad.name:
            state = "CONNECT A GAMEPAD"
        if self.active and self.clutch:
            state = "CLUTCH - tool holds still"
        limits = [n.replace("_", " ") for n, s in zip(K.JOINTS, self.teleop.stopped) if s]
        names = "State\nScale\nGamepad\nWrist pitch, yaw\nRoll\nJaw\nInsertion\nAt limit"
        deg = np.round(np.degrees(q)) + 0.0     # + 0.0 turns -0 into 0
        values = (f"{state}\n{self.pad.scale:g}\n"
                  f"{self.pad.name or 'none'}\n{deg[4]:.0f}, {deg[5]:.0f} deg\n{deg[3]:.0f} deg\n"
                  f"{deg[6]:.0f} deg\n{q[2]*1e3:.0f} mm\n{', '.join(limits) or '-'}")
        self._table(full, names, values, top=True)
        if self.help:
            self._table(full, HELP_KEYS, HELP_TEXT, top=False)

    def _table(self, full, left, right, top):
        """Two columns of dark text on a light panel, at the left of the window."""
        cols = [left.split("\n"), right.split("\n")]
        line, gap = round(self.ctx.charHeight * 1.15), 10

        def width(t):
            return sum(int(self.ctx.charWidth[ord(c) if ord(c) < 127 else 63]) for c in t)
        wide = [max(map(width, c)) for c in cols]
        w, h = sum(wide) + 3 * gap, line * len(cols[0]) + gap
        y0 = full.height - h - 12 if top else 12
        mujoco.mjr_rectangle(mujoco.MjrRect(11, y0 - 1, w + 2, h + 2), .6, .6, .6, 1)
        mujoco.mjr_rectangle(mujoco.MjrRect(12, y0, w, h), .97, .97, .97, 1)
        for x, col, shade in ((gap, cols[0], .35), (2 * gap + wide[0], cols[1], .05)):
            for i, text in enumerate(col):
                y = h - gap / 2 - line * (i + .8)
                # position is a fraction of the rectangle drawn last, the panel
                mujoco.mjr_text(mujoco.mjtFont.mjFONT_NORMAL, text, self.ctx,
                                x / w, y / h, shade, shade, shade)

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
    p = argparse.ArgumentParser(prog="psm5mm", description=__doc__)
    p.add_argument("--simple", action="store_true", help="plain shapes instead of the meshes")
    a = p.parse_args()
    app = App(True if a.simple else None)
    app.run()
