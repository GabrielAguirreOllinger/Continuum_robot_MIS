"""MuJoCo model of the snake robot: a chain of disks with elastic joints, bent by
actuation lines that stretch. It is more detailed than the controller's model:
the controller knows only circular arcs and nominal stiffness."""
import mujoco
import numpy as np

from . import kinematics as K
from .kinematics import DISKS
from .control import CONTACT_INSERTION, HI, K_BEND, K_LINE, LO, line_positions

TIMESTEP = 0.001
# ASSUMED. Joint inertia and damping also keep the simulation stable
DISK_MASS, JOINT_INERTIA, JOINT_DAMPING = 5e-4, 1e-5, 2e-3
POST_FRICTION = [1, .005, .0001]   # sliding, torsional, rolling. ASSUMED
DRIVE_LAG = 0.01         # s, the low-level drive loop follows its reference with this lag
BASE_INERTIA, BASE_BANDWIDTH = dict(rotation=1e-3, insertion=.2), 100.0
COLORS = ([.20, .33, .55, 1], [.72, .76, .82, 1])
G = mujoco.mjtGeom
# The scene follows the length of the robot: the floor is FLOOR_GAP below the tip of the
# straight robot at the contact experiment's insertion, and the post stands on the floor
POST_RADIUS, POST_HEIGHT, FLOOR_GAP = .004, .045, .017
TIP_AXIS_LENGTH, TIP_AXIS_RADIUS = .0165, .0003     # small axes on the tip, labelled by app.py
CABLE_BREAK = 1e3        # N, only bounds the force of a cable; never reached
FLOOR_Z = -(CONTACT_INSERTION + K.N * K.L + FLOOR_GAP)


def build(contact=False):
    """Return (model, data). contact=True lets the robot touch the post."""
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    _scene(spec, contact)
    h = K.L / DISKS
    base = spec.worldbody.add_body(name="base", quat=[0, 1, 0, 0])     # z axis down
    for name, kind, i in (("insertion", "mjJNT_SLIDE", 1), ("rotation", "mjJNT_HINGE", 0)):
        base.add_joint(name=name, type=getattr(mujoco.mjtJoint, kind), axis=[0, 0, 1],
                       range=[LO[i], HI[i]], armature=BASE_INERTIA[name])
    base.add_geom(type=G.mjGEOM_CYLINDER, fromto=[0, 0, -.15, 0, 0, 0],
                  size=[K.DIAMETER/2, 0, 0], rgba=[.30, .31, .34, 1], mass=.05)
    lines = {}
    for j in range(K.N):
        for k, a in enumerate(K.LINE_ANGLE[j]):
            lines[j, k] = spec.add_tendon(name=f"line{j}_{k}", width=.0002, rgba=[.1, .1, .1, 1])
            base.add_site(name=f"s{j}_{k}_0", pos=_hole(a, -h/2))
            lines[j, k].wrap_site(f"s{j}_{k}_0")
    parent, offset = base, h / 2
    for n in range(K.N * DISKS):
        seg = n // DISKS
        body = parent.add_body(name=f"disk{n}", pos=[0, 0, offset])
        order = ("x", "y") if n % 2 else ("y", "x")     # alternate, so no twist builds up
        for ax in order:
            body.add_joint(name=f"{ax}{n}", type=mujoco.mjtJoint.mjJNT_HINGE,
                           axis=[ax == "x", ax == "y", 0], stiffness=K_BEND * DISKS,
                           damping=JOINT_DAMPING, armature=JOINT_INERTIA)
        body.add_geom(type=G.mjGEOM_CYLINDER, fromto=[0, 0, h*.12, 0, 0, h*.88],
                      size=[K.DIAMETER/2, 0, 0], rgba=COLORS[seg % 2], mass=DISK_MASS)
        body.add_geom(type=G.mjGEOM_SPHERE, size=[.0026, 0, 0], rgba=[.45, .47, .5, 1], mass=1e-6)
        if contact:      # invisible, smooth shape for contact
            body.add_geom(type=G.mjGEOM_CAPSULE, fromto=[0, 0, 0, 0, 0, h], mass=0, group=4,
                          size=[K.DIAMETER/2, 0, 0], contype=1, conaffinity=0)
        for j in range(seg, K.N):
            for k, a in enumerate(K.LINE_ANGLE[j]):
                body.add_site(name=f"s{j}_{k}_{n+1}", pos=_hole(a, h/2))
                lines[j, k].wrap_site(f"s{j}_{k}_{n+1}")
        parent, offset = body, h
    parent.add_site(name="tip", pos=[0, 0, h/2])
    for axis, rgba in zip(np.eye(3), ([.85, .2, .2, 1], [.2, .65, .3, 1], [.15, .35, .9, 1])):
        start = np.array([0, 0, h/2])
        end = start + axis * TIP_AXIS_LENGTH
        parent.add_geom(type=G.mjGEOM_CAPSULE, fromto=[*start, *end],
                        size=[TIP_AXIS_RADIUS, 0, 0], rgba=rgba, mass=1e-6)
    for name in ("rotation", "insertion"):
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        m = BASE_INERTIA[name]
        a.set_to_position(kp=m * BASE_BANDWIDTH**2, kv=2 * m * BASE_BANDWIDTH)
    for (j, k), t in lines.items():
        # force = K_LINE (drive position - line length): a spring between drive and disk.
        # The drive position follows its command with the lag of the low-level loop
        a = spec.add_actuator(name=t.name, target=t.name, trntype=mujoco.mjtTrn.mjTRN_TENDON)
        a.set_to_position(kp=K_LINE, timeconst=DRIVE_LAG)
        if K.CABLES:                                  # a cable can pull but not push
            a.forcelimited, a.forcerange = True, [-CABLE_BREAK, 0]
    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = [0, 0, 0]
    if contact:          # accurate friction, or the robot slowly creeps off the post
        spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 20
    else:
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    for site in spec.sites:
        site.group = 4                                # hidden
    for g in spec.geoms:
        if g.group != 4:                              # drawn shapes never collide
            g.contype = g.conaffinity = 0
    m = spec.compile()
    return m, mujoco.MjData(m)


def _hole(angle, z):
    return [K.R_LINE * np.cos(angle), K.R_LINE * np.sin(angle), z]


def _scene(spec, contact):
    """Floor, post, trocar and light. Only the post can be touched, if contact is on."""
    w = spec.worldbody
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=256, height=256,
                           rgb1=[1, 1, 1], rgb2=[.83, .83, .83])
    mat = spec.add_material(name="grid", texrepeat=[25, 25], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    w.add_geom(type=G.mjGEOM_PLANE, size=[.2, .2, .01], pos=[0, 0, FLOOR_Z], material="grid")
    post = [0, 0, FLOOR_Z + POST_HEIGHT / 2]          # at the centre of the floor
    w.add_geom(name="post", type=G.mjGEOM_CYLINDER, size=[POST_RADIUS, POST_HEIGHT / 2, 0],
               pos=post, rgba=[.95, .75, .2, 1])
    if contact:          # the same shape, with rounded ends of the same height
        w.add_geom(name="post contact", type=G.mjGEOM_CAPSULE,
                   size=[POST_RADIUS, POST_HEIGHT / 2 - POST_RADIUS, 0],
                   pos=post, group=4, contype=0, conaffinity=1,
                   friction=POST_FRICTION, solref=[.004, 1])
    w.add_geom(type=G.mjGEOM_CYLINDER, size=[.006, .03, 0], pos=[0, 0, .025],
               rgba=[.7, .75, .8, .35])              # trocar
    w.add_light(pos=[.12, -.12, .12], dir=[-.4, .4, -1], cutoff=70, exponent=2,
                type=mujoco.mjtLightType.mjLIGHT_SPOT, diffuse=[.55, .55, .55])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, width=128, height=768,
                     rgb1=[1, 1, 1], rgb2=[1, 1, 1])
    v = spec.visual
    v.headlight.ambient, v.headlight.diffuse = [.35] * 3, [.45] * 3
    v.map.znear, v.map.zfar, v.map.shadowscale = .005, 20, 1
    v.quality.shadowsize, v.quality.offsamples = 4096, 4
    v.global_.offwidth, v.global_.offheight = 1920, 1080
    spec.stat.extent, spec.stat.center = 1.5 * -FLOOR_Z, [0, 0, FLOOR_Z / 2]


class Robot:
    """The simulated robot with the interface that a real one would have:
    base and drive position commands in, tip pose out."""

    def __init__(self, compensate=True, contact=False):
        self.compensate = compensate
        self.model, self.data = build(contact)
        self.rest = self.model.tendon_length0.copy()
        self.disk_joints = np.array([[self.model.joint(f"{a}{n}").qposadr[0] for a in "xy"]
                                     for n in range(K.N * DISKS)])

    def command(self, psi):
        self.data.ctrl[:2] = psi[:2]
        self.data.ctrl[2:] = self.rest + line_positions(psi, self.compensate)

    def place(self, psi):
        """Put the robot at psi, at rest."""
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.joint("rotation").qpos[0], d.joint("insertion").qpos[0] = psi[:2]
        d.qpos[self.disk_joints] = np.repeat(psi[2:].reshape(-1, 2), DISKS, axis=0) / DISKS
        self.command(psi)
        d.act[:] = d.ctrl[2:]
        mujoco.mj_forward(self.model, d)

    def step(self, dt):
        mujoco.mj_step(self.model, self.data, round(dt / TIMESTEP))

    def drives(self):
        """Drive positions relative to the straight robot, and line forces."""
        return self.data.act - self.rest, self.data.actuator_force[2:].copy()

    def contact_force(self):
        """Force of the post on the robot (N), summed over all contacts, in base axes."""
        total, f = np.zeros(3), np.zeros(6)
        for i, c in enumerate(self.data.contact):
            mujoco.mj_contactForce(self.model, self.data, i, f)
            sign = 1 if self.model.geom(c.geom2).bodyid[0] else -1     # normal: geom1 to geom2
            total += sign * c.frame.reshape(3, 3).T @ f[:3]
        return total

    def tip(self):
        T = np.eye(4)
        s = self.data.site("tip")
        T[:3, :3], T[:3, 3] = s.xmat.reshape(3, 3), s.xpos
        return T

    def bends(self):
        """Actual bending angles of the segments, N x 2."""
        return self.data.qpos[self.disk_joints].reshape(K.N, DISKS, 2).sum(axis=1)
