"""Live viewer. Run: python -m psm5mm"""
import argparse
import time

import glfw
import mujoco
import numpy as np

from . import kinematics as K
from .control import Teleop
from .inputs import Inputs
from .model import TIMESTEP, build, joint_positions, set_pose

CONTROL_DT = 0.005
VIEWS = (  # lookat, distance, azimuth, elevation
    ("Scope", (0, 0, -.145), .11, 90, -35),
    ("Close", (0, 0, -.140), .06, 90, -35),
    ("Side", (0, 0, -.10), .20, 0, -8),
    ("Whole arm", (0, -.18, .05), 1.5, 140, -12),
)
INSET = ("Inset", (0, 0, -.075), .28, 35, -10)
HELP_KEYS = ("Enter\nSpace (hold)\nMouse\nWheel\nRight button + mouse\nLeft button\n"
             "W A S D, R F\nArrows, Q E\nZ X, C\n- =, Shift (hold)\nV, Backspace, F1, Esc\n \n"
             "GAMEPAD  Start\nA (hold)\nLeft stick, D-pad up/down\nRight stick, bumpers\n"
             "Right trigger\nD-pad left/right\nX Y, B")
HELP_TEXT = ("take or release control\nclutch: tool holds still\nmove tip in the view\n"
             "move tip in and out\npoint the jaws\nclose jaws\nmove tip\npoint, roll\n"
             "jaw opening, close\nmotion scale, fine motion\nview, home, help, release\n \n"
             "take or release control\nclutch\nmove tip\npoint, roll\nclose jaws\njaw opening\n"
             "motion scale, view")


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
        self.inp = Inputs(self.win)
        self.active = False        # has the person taken control?
        self.clutch = False
        self.help = True
        self.opt = mujoco.MjvOption()
        self.cam, self.inset = mujoco.MjvCamera(), mujoco.MjvCamera()
        self.set_view(0)
        self._aim(self.inset, INSET)
        self.scene = mujoco.MjvScene(self.model, maxgeom=500)
        self.ctx = mujoco.MjrContext(self.model, self._font_scale())
        self.home()
        glfw.set_key_callback(self.win, self.on_key)
        glfw.set_cursor_pos_callback(self.win, self.on_cursor)
        glfw.set_scroll_callback(self.win, self.on_scroll)
        glfw.set_window_focus_callback(self.win, self.on_focus)

    def _font_scale(self):
        """Match the Windows display scaling (100, 150, 200 %...)."""
        s = int(np.clip(round(glfw.get_window_content_scale(self.win)[0] * 2) * 50, 100, 300))
        return mujoco.mjtFontScale(s)

    # --- events
    @staticmethod
    def _aim(cam, v):
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = v[1], v[2], v[3], v[4]

    def set_view(self, i):
        self.view_i = i % len(VIEWS)
        self._aim(self.cam, VIEWS[self.view_i])

    def home(self):
        self.teleop.reset()
        set_pose(self.model, self.data, self.teleop.q, self.teleop.jaw)

    def take(self, on):
        self.active = on
        glfw.set_input_mode(self.win, glfw.CURSOR,
                            glfw.CURSOR_DISABLED if on else glfw.CURSOR_NORMAL)
        if glfw.raw_mouse_motion_supported():
            glfw.set_input_mode(self.win, glfw.RAW_MOUSE_MOTION, on)
        self.inp._last = None      # the cursor may be moved by the mode change
        self.inp.forget_motion()

    def on_focus(self, _, focused):
        if not focused and self.active:
            self.take(False)

    def on_key(self, _, key, sc, action, mods):
        if action != glfw.PRESS:
            return
        if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
            self.take(not self.active)
        elif key == glfw.KEY_ESCAPE:
            self.take(False)
        elif key == glfw.KEY_BACKSPACE:
            self.home()
        elif key == glfw.KEY_F1:
            self.help = not self.help
        elif key == glfw.KEY_V:
            self.set_view(self.view_i + 1)
        elif key in (glfw.KEY_EQUAL, glfw.KEY_KP_ADD):
            self.inp.change_scale(1)
        elif key in (glfw.KEY_MINUS, glfw.KEY_KP_SUBTRACT):
            self.inp.change_scale(-1)

    def on_cursor(self, _, x, y):
        before = self.inp._last
        self.inp.on_move(x, y)
        if self.active or before is None:
            return
        dx, dy = x - before[0], y - before[1]      # not in control: the mouse turns the view
        if self.inp.button(glfw.MOUSE_BUTTON_LEFT):
            self.cam.azimuth -= dx * .3
            self.cam.elevation = float(np.clip(self.cam.elevation - dy * .3, -89, 89))
        elif self.inp.button(glfw.MOUSE_BUTTON_RIGHT):
            r = camera_axes(self.cam)
            self.cam.lookat += (-dx * r[:, 0] + dy * r[:, 1]) * self.cam.distance / 800

    def on_scroll(self, _, dx, dy):
        if self.active:
            self.inp.wheel += dy
        else:
            self.cam.distance = float(np.clip(self.cam.distance * .9**dy, .03, 3))

    def pad_buttons(self, pad):
        if not pad:
            return
        new = pad[2]
        if new[glfw.GAMEPAD_BUTTON_START]:
            self.take(not self.active)
        if new[glfw.GAMEPAD_BUTTON_X]:
            self.inp.change_scale(-1)
        if new[glfw.GAMEPAD_BUTTON_Y]:
            self.inp.change_scale(1)
        if new[glfw.GAMEPAD_BUTTON_B]:
            self.set_view(self.view_i + 1)

    # --- one control period, then physics
    def tick(self, pad):
        self.clutch = self.inp.clutched(pad)
        moving = self.active and not self.clutch
        if moving:
            cmd = self.inp.command(CONTROL_DT, pad)
            self.teleop.update(cmd, camera_axes(self.cam), CONTROL_DT)
        else:
            self.inp.forget_motion()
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
        if VIEWS[self.view_i][0] != "Whole arm":
            self._render(mujoco.MjrRect(w - w // 4 - 12, 12, w // 4, h // 3), self.inset)
        q = joint_positions(self.data)
        state = "CONTROL" if self.active else "RELEASED - press Enter or Start"
        if self.active and self.clutch:
            state = "CLUTCH - tool holds still"
        limits = [n.replace("_", " ") for n, s in zip(K.JOINTS, self.teleop.stopped) if s]
        names = "State\nScale\nView\nGamepad\nWrist pitch, yaw\nRoll\nJaw\nInsertion\nAt limit"
        deg = np.round(np.degrees(q)) + 0.0     # + 0.0 turns -0 into 0
        values = (f"{state}\n{self.inp.scale:g}\n{VIEWS[self.view_i][0]}\n"
                  f"{self.inp.pad_name or 'none'}\n{deg[4]:.0f}, {deg[5]:.0f} deg\n{deg[3]:.0f} deg\n"
                  f"{deg[6]:.0f} deg\n{q[2]*1e3:.0f} mm\n{', '.join(limits) or '-'}")
        font, pos = mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos
        mujoco.mjr_overlay(font, pos.mjGRID_TOPLEFT, full, names, values, self.ctx)
        if self.help:
            mujoco.mjr_overlay(font, pos.mjGRID_BOTTOMLEFT, full, HELP_KEYS, HELP_TEXT, self.ctx)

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
            pad = self.inp.read_pad()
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
