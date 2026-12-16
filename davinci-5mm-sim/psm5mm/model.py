"""Build the MuJoCo model of the PSM with the 5 mm scissors (400141)."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from . import kinematics as K

ROOT = Path(__file__).resolve().parents[1]
URDF = Path(__file__).resolve().parent / "assets" / "psm1_400141.urdf"
MESH_ROOT = ROOT / "third_party" / "dvrk_model"
ACTUATED = K.JOINTS + ("jaw",)
TIMESTEP = 0.001

# ASSUMED, not da Vinci data. The public model has no masses, so every joint is
# given a chosen inertia (kg m2, or kg for insertion) and servo bandwidth (rad/s).
INERTIA = dict(yaw=.05, pitch=.05, insertion=.5, roll=1e-4,
               wrist_pitch=1e-4, wrist_yaw=1e-4, jaw=1e-4)
BANDWIDTH = 120.0


def mesh_files():
    return sorted({m.get("filename") for m in ET.parse(URDF).iter("mesh")
                   if m.get("filename").lower().endswith(".stl")})


def _is_mesh(path):
    """False for a missing file or a Git LFS pointer (about 130 bytes of text)."""
    return path.is_file() and path.stat().st_size > 1000


def missing_meshes():
    return [f for f in mesh_files() if not _is_mesh(MESH_ROOT / f)]


def build(simple=None):
    """Return (model, data) at the zero pose. simple=True uses plain shapes."""
    if simple is None:
        simple = bool(missing_meshes())
    root = ET.parse(URDF).getroot()
    for link in root.findall("link"):
        for c in link.findall("collision"):      # nothing to touch until build step 5
            link.remove(c)
        for v in link.findall("visual"):
            v.attrib.pop("name", None)
            mesh = v.find("geometry/mesh")
            # MuJoCo cannot read .dae; the RCM marker sphere would hide the tool
            if link.get("name") == "PSM1_RCM_link" or (
                    mesh is not None and (simple or mesh.get("filename").endswith(".dae"))) or (
                    simple and "wrist" not in link.get("name") and "roll" not in link.get("name")):
                link.remove(v)
    opts = ET.SubElement(ET.SubElement(root, "mujoco"), "compiler")
    for k, v in dict(strippath="false", fusestatic="false", discardvisual="false",
                     meshdir=MESH_ROOT.as_posix(),
                     balanceinertia="true", boundmass="1e-4", boundinertia="1e-9").items():
        opts.set(k, v)
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    _joints(spec)
    _scene(spec)
    if simple:
        _simple_shapes(spec)
    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.gravity = [0, 0, 0]              # masses are placeholders
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    model = spec.compile()
    return model, mujoco.MjData(model)


def _joints(spec):
    # The URDF allows less arm travel (yaw 90, pitch 45 deg) than the dVRK
    # controller (91, 53 deg). Use the controller's values so the two agree.
    for name, lo, hi in zip(K.JOINTS, K.LO, K.HI):
        spec.joint(name).range = [lo, hi]
    for j in spec.joints:
        j.armature = INERTIA.get(j.name, 1e-5)
    for e in spec.equalities:
        e.solref = [.004, 1]                     # stiff coupling between wrist halves
    for name in ACTUATED:
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=INERTIA[name] * BANDWIDTH**2, kv=2 * INERTIA[name] * BANDWIDTH)


def _scene(spec):
    """Visual aids only. Nothing here can be touched."""
    w, G = spec.worldbody, mujoco.mjtGeom
    tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                           builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=256, height=256,
                           rgb1=[1, 1, 1], rgb2=[.83, .83, .83])
    mat = spec.add_material(name="grid", texrepeat=[50, 50], texuniform=True)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    w.add_geom(type=G.mjGEOM_PLANE, size=[.1, .1, .01], pos=[0, 0, -.17], material="grid")
    for x, y, c in ((-.025, .02, [.2, .5, .9, 1]), (.025, .02, [.95, .75, .2, 1]),
                    (-.025, -.02, [.3, .7, .4, 1]), (.025, -.02, [.85, .3, .3, 1])):
        w.add_geom(type=G.mjGEOM_CYLINDER, size=[.002, .0075, 0], pos=[x, y, -.1625], rgba=c)
    w.add_geom(type=G.mjGEOM_CYLINDER, size=[.0042, .035, 0],
               pos=[0, 0, .035 - K.RCM_TO_CANNULA_TIP], rgba=[.7, .75, .8, .35])
    # Below the RCM, like a scope light, so the arm casts no shadow on the scene
    w.add_light(pos=[.06, -.06, -.03], dir=[-.45, .45, -1], cutoff=70, exponent=2,
                type=mujoco.mjtLightType.mjLIGHT_SPOT, diffuse=[.55, .55, .55])
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT, width=128, height=768,
                     rgb1=[1, 1, 1], rgb2=[1, 1, 1])
    v = spec.visual
    v.headlight.ambient, v.headlight.diffuse = [.35] * 3, [.45] * 3
    v.map.znear, v.map.zfar = .005, 20
    v.map.shadowscale = 1                        # shadow map covers the whole light cone
    v.quality.shadowsize, v.quality.offsamples = 4096, 4
    v.global_.offwidth, v.global_.offheight = 1920, 1080
    spec.stat.extent, spec.stat.center = .4, [0, 0, -.05]


def _simple_shapes(spec):
    """Stand-ins for the meshes: wrist and jaw sizes right, shapes not."""
    steel, dark, G = [.75, .77, .8, 1], [.35, .37, .4, 1], mujoco.mjtGeom
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)

    def rod(body, top, bottom, r, rgba, x=0.0):
        """Cylinder along the tool axis, between two heights at the zero pose."""
        p, R = d.body(body).xpos, d.body(body).xmat.reshape(3, 3)
        a, b = (R.T @ (np.array([x, 0, z]) - p) for z in (top, bottom))
        spec.body(body).add_geom(type=G.mjGEOM_CAPSULE, fromto=[*a, *b],
                                 size=[r, 0, 0], rgba=rgba)
    z = [d.body(f"PSM1_wrist_{n}_link").xpos[2] for n in ("pitch1", "yaw1", "yaw2", "pitch2")]
    for i, n in enumerate(("pitch1", "yaw1", "yaw2")):
        rod(f"PSM1_wrist_{n}_link", z[i] - .0008, z[i+1] + .0008, .0022, steel if i % 2 else dark)
    hinge = d.body("PSM1_jaw_mount_link").xpos[2]
    rod("PSM1_wrist_pitch2_link", z[3] - .0008, hinge, .0021, dark)
    for n, rgba in (("jaw_1", steel), ("jaw_2", steel)):
        rod(f"PSM1_{n}_link", hinge, z[3] - K.TIP + .0007, .0007, rgba)


def set_pose(model, data, q, jaw=0.0):
    """Put joints, coupled joints and servo commands at q."""
    for n, v in zip(ACTUATED, [*q, jaw]):
        data.joint(n).qpos[0] = v
        data.actuator(n).ctrl[0] = v
    for e in range(model.neq):
        a, b = model.jnt_qposadr[model.eq_obj1id[e]], model.jnt_qposadr[model.eq_obj2id[e]]
        data.qpos[a] = model.eq_data[e, 0] + model.eq_data[e, 1] * data.qpos[b]
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)


def joint_positions(data):
    """Actual [six joints, jaw], as opposed to the commanded ones."""
    return np.array([data.joint(n).qpos[0] for n in ACTUATED])
