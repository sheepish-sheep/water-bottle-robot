"""
MuJoCo scenes for finding and picking up a water bottle (pickup_sim.py).

    scene = PickupScene(look="marker", table=TableSpec(x=1.2, y=0.3), bottle_xy=(1.1, 0.35))
    m, info = build_pickup_model(scene)

What varies (the problem variations we test):
  table   the bottle stands on a table (or a person holds it out, or it stands on the floor)
  look    how the bottle looks to the cameras, matching the detectors in perception/detection.py:
            clear   clear plastic (hard: YOLO only, the depth camera sees through it)
            marker  ArUco markers (DICT_6X6_250, id 10) on four sides
            sleeve  a bright green sleeve around the middle (color detector)
            mesh    a textured RoboCasa water-bottle mesh over the same body (closest to a
                    real bottle for YOLO)
The physics is always the same simple bottle (cylinder + shoulder + cap, from
handoff_scene), so a grasp behaves the same whatever it looks like; the looks
are visual-only geoms.
"""
import glob
import math
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import mujoco
import numpy as np

from water_bottle_robot.manipulation.handoff_scene import BottleSpec, _person_xml, fix_wheels

ROBOCASA_BOTTLES = os.path.expanduser(
    "~/repos/stretch_mujoco/third_party/robocasa/robocasa/models/assets/objects/objaverse/water_bottle")


@dataclass
class TableSpec:
    x: float = 1.0
    y: float = 0.0
    yaw: float = 0.0             # rad
    size: Tuple[float, float] = (0.8, 0.5)   # m (along its x, along its y)
    height: float = 0.74         # m, top surface


@dataclass
class PickupScene:
    bottle: BottleSpec = field(default_factory=lambda: BottleSpec(radius=0.0235, body_height=0.20, mass=0.06))
    # base look (clear | mesh[:<robocasa folder>]) plus extras, comma-separated:
    #   markers (4 small ArUco on the bottle), tag (one larger flat ArUco card clipped on, printed both
    #   sides: edge-on from the side!), collar (4 tag cards forming a square sleeve: a marker faces every way),
    #   coaster (a big ArUco the bottle stands on: the "fixed spot"), sleeve (green band)
    look: str = "clear,markers"
    bottle_xy: Tuple[float, float] = (1.0, 0.0)   # where it stands (world), if not held by the person
    table: Optional[TableSpec] = None
    person: bool = False         # a person holds the bottle out (handoff)
    marker_id: int = 10
    marker_size: float = 0.03    # m, black square side (markers on the bottle)
    tag_size: float = 0.05       # m, the clip-on tag's marker
    collar_size: float = 0.04    # m, the collar's markers
    taped_size: float = 0.018    # m, the taped-on markers (DICT_4X4_50), bent around the bottle
    taped_margin: float = 0.003  # m of white around each (>= one marker cell); 6 x (1.8 + 0.6) cm = 14.4 cm
                                 # fits around a 4.7 cm bottle (14.8 cm), without strips overlapping
    taped_n: int = 6             # how many around it
    taped_flip: bool = True      # texture orientation on the curved strip (so it isn't mirrored)
    coaster_size: float = 0.12   # m, the coaster's marker
    coaster_id: int = 20
    coaster_offset: float = 0.12  # m from the marker's center to the bottle spot, along the marker's +y
    coaster_yaw: float = 0.0     # rad, how the mat is turned on the table
    distractors: Tuple[Tuple[float, float, float], ...] = ()   # other objects (x, y, z) to confuse detectors


def marker_png(marker_id=10, px=200, border=0.25, dictionary="DICT_6X6_250"):
    """ArUco marker with a white quiet zone, as PNG bytes."""
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    inner = int(px / (1 + 2 * border))
    img = cv2.aruco.generateImageMarker(d, marker_id, inner)
    pad = (px - inner) // 2
    img = cv2.copyMakeBorder(img, pad, px - inner - pad, pad, px - inner - pad, cv2.BORDER_CONSTANT, value=255)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def collar_center(sc: PickupScene):
    """Height of the collar's center above the bottle's bottom (its top at the body's top)."""
    return sc.bottle.body_height - sc.collar_size * 1.5 / 2


def band_center(sc: PickupScene):
    """Height of the colored band's center above the bottle's bottom. With taped markers too:
    near the TOP (markers in the middle are under the fingers once grasped, and a low band ends
    up below them: then nothing is visible to check the grasp); else the middle."""
    return sc.bottle.body_height * (0.82 if "taped" in features(sc)[1] else 0.5)


def taped_detector_spec(sc: PickupScene):
    ids = ",".join(str(sc.marker_id + k) for k in range(sc.taped_n))
    return f"aruco:{ids}@{sc.taped_size}/curved={sc.bottle.radius + 0.0004:.4f},dict=4"


def collar_detector_spec(sc: PickupScene):
    h = sc.collar_size * 1.5 / 2
    below = collar_center(sc) - sc.bottle.total_height / 2
    return f"aruco:{sc.marker_id}@{sc.collar_size}/behind={h + 0.0005:.4f},below={below:.4f}"


def features(sc: PickupScene):
    parts = [p.strip() for p in sc.look.split(",") if p.strip()]
    base = parts[0] if parts and (parts[0].startswith("mesh") or parts[0] == "clear") else "clear"
    return base, set(p for p in parts if not (p.startswith("mesh") or p == "clear"))


def _plate_mesh(name, h, t=0.0004):
    """A thin square plate whose front face (+z) carries a texture exactly once, unmirrored."""
    verts = [(-h, -h, t), (h, -h, t), (h, h, t), (-h, h, t), (-h, -h, -t), (h, -h, -t), (h, h, -t), (-h, h, -t)]
    uv = [(1, 0), (0, 0), (0, 1), (1, 1)] * 2      # u flipped: MuJoCo shows the texture mirrored otherwise
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2),
             (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    return (f'<mesh name="{name}" vertex="{" ".join(str(c) for v in verts for c in v)}" '
            f'texcoord="{" ".join(str(c) for p in uv for c in p)}" face="{" ".join(str(c) for f in faces for c in f)}"/>')


def _facing_out(a):
    """Quaternion turning a plate's +z to point horizontally at azimuth a: Rz(a) * Ry(90 deg)."""
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.array((math.cos(a / 2), 0, 0, math.sin(a / 2))),
                       np.array((math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0)))
    return " ".join(str(v) for v in q)


def _marker_asset(assets, key, marker_id):
    assets[f"{key}.png"] = marker_png(marker_id)
    return (f'<texture name="{key}_tex" type="2d" file="{key}.png"/>'
            f'<material name="{key}_mat" texture="{key}_tex" rgba="1 1 1 1" emission="0.3"/>')


def _looks_xml(sc: PickupScene, assets: dict):
    """(asset xml, geoms inside the bottle body, geoms in the world)"""
    b, r = sc.bottle, sc.bottle.radius
    base, extras = features(sc)
    asset, geoms, world = [], [], []
    if base.startswith("mesh"):
        a_xml, g_xml = _robocasa_bottle(sc, assets)
        asset.append(a_xml)
        geoms.append(g_xml)
    if "markers" in extras:
        asset.append(_marker_asset(assets, "aruco", sc.marker_id))
        h = sc.marker_size * 1.5 / 2      # the texture has a white border
        asset.append(_plate_mesh("marker_plate", h))
        for k in range(4):
            a = k * math.pi / 2
            x, y = (r + 0.0007) * math.cos(a), (r + 0.0007) * math.sin(a)
            geoms.append(f'<geom name="marker{k}" type="mesh" mesh="marker_plate" pos="{x} {y} {b.body_height * 0.55}" '
                         f'quat="{_facing_out(a)}" material="aruco_mat" contype="0" conaffinity="0" mass="0" group="1"/>')
    if "tag" in extras:
        # a flat card clipped to the bottle's side, facing out along -y and +y (both sides printed)
        asset.append(_marker_asset(assets, "tag", sc.marker_id))
        h = sc.tag_size * 1.5 / 2
        asset.append(_plate_mesh("tag_plate", h))
        for k, a in enumerate((0.0, math.pi)):
            x, y = (r + 0.002) * math.cos(a), (r + 0.002) * math.sin(a)
            geoms.append(f'<geom name="tag{k}" type="mesh" mesh="tag_plate" pos="{x} {y} {b.body_height * 0.6}" '
                         f'quat="{_facing_out(a)}" material="tag_mat" contype="0" conaffinity="0" mass="0" group="1"/>')
    if "collar" in extras:
        # four cards forming a square sleeve near the top (above where it's grasped): one always
        # faces the camera. Detector: aruco:<id>@<collar_size>/behind=<h>,below=<center - mid height>
        asset.append(_marker_asset(assets, "collar", sc.marker_id))
        h = sc.collar_size * 1.5 / 2
        asset.append(_plate_mesh("collar_plate", h))
        for k in range(4):
            a = k * math.pi / 2
            x, y = (h + 0.0005) * math.cos(a), (h + 0.0005) * math.sin(a)
            geoms.append(f'<geom name="collar{k}" type="mesh" mesh="collar_plate" pos="{x} {y} {collar_center(sc)}" '
                         f'quat="{_facing_out(a)}" material="collar_mat" contype="0" conaffinity="0" mass="0" group="1"/>')
    if "taped" in extras:
        # small markers printed on paper and TAPED on: bent around the bottle (curved strips), a ring
        # of taped_n, each its own id (10, 11, ...). The printed square includes a thin white margin.
        h = sc.taped_size / 2
        margin = sc.taped_margin                         # white quiet zone around the black square
        half_w, half_h = h + margin, h + margin
        R = r + 0.0004
        th = 2 * half_w / R                              # angle the strip wraps
        nseg = 10
        verts, uv, faces = [], [], []
        for layer, rr in enumerate((R, R - 0.0003)):
            for i in range(nseg + 1):
                a = -th / 2 + th * i / nseg
                u = i / nseg if not sc.taped_flip else 1 - i / nseg
                for zz, v in ((-half_h, 0.0), (half_h, 1.0)):
                    verts.append((rr * math.cos(a), rr * math.sin(a), zz))
                    uv.append((u, v))

        def vid(layer, i, top):
            return layer * (nseg + 1) * 2 + i * 2 + top
        for i in range(nseg):
            a0, a1, b0, b1 = vid(0, i, 0), vid(0, i + 1, 0), vid(0, i, 1), vid(0, i + 1, 1)
            faces += [(a0, a1, b1), (a0, b1, b0)]                         # outside, facing out
            c0, c1, d0, d1 = vid(1, i, 0), vid(1, i + 1, 0), vid(1, i, 1), vid(1, i + 1, 1)
            faces += [(c0, d1, c1), (c0, d0, d1)]                         # inside
        for k in range(sc.taped_n):
            mid = sc.marker_id + k
            assets[f"taped{k}.png"] = marker_png(mid, px=240, border=sc.taped_margin / sc.taped_size,
                                                 dictionary="DICT_4X4_50")
            asset.append(f'<texture name="taped{k}_tex" type="2d" file="taped{k}.png"/>'
                         f'<material name="taped{k}_mat" texture="taped{k}_tex" rgba="1 1 1 1" emission="0.3"/>')
        asset.append(f'<mesh name="taped_strip" vertex="{" ".join(str(c) for p in verts for c in p)}" '
                     f'texcoord="{" ".join(str(c) for p in uv for c in p)}" face="{" ".join(str(c) for f in faces for c in f)}"/>')
        for k in range(sc.taped_n):
            a = 2 * math.pi * k / sc.taped_n
            geoms.append(f'<geom name="taped{k}" type="mesh" mesh="taped_strip" pos="0 0 {b.body_height * 0.55}" '
                         f'euler="0 0 {a}" material="taped{k}_mat" contype="0" conaffinity="0" mass="0" group="1"/>')
    if "sleeve" in extras:
        zc = band_center(sc)
        geoms.append(f'<geom name="sleeve" type="cylinder" size="{r + 0.0008} 0.03" pos="0 0 {zc}" '
                     'rgba="0.1 0.85 0.15 1" contype="0" conaffinity="0" mass="0" group="1"/>')
    if "coaster" in extras:
        # a mat lying flat next to the bottle spot (the bottle would hide a marker under it): the spot is
        # coaster_offset along the marker's +y. Measured: the printed marker's +y is the plate's -y.
        asset.append(_marker_asset(assets, "coaster", sc.coaster_id))
        h = sc.coaster_size * 1.5 / 2
        asset.append(_plate_mesh("coaster_plate", h))
        z = (sc.table.height if sc.table else 0.0) + 0.0005
        c, s_ = math.cos(sc.coaster_yaw), math.sin(sc.coaster_yaw)
        mx, my = sc.bottle_xy[0] - sc.coaster_offset * s_, sc.bottle_xy[1] + sc.coaster_offset * c
        world.append(f'<geom name="coaster" type="mesh" mesh="coaster_plate" pos="{mx} {my} {z}" '
                     f'euler="0 0 {sc.coaster_yaw}" material="coaster_mat" contype="0" conaffinity="0" mass="0" group="1"/>')
    return "\n".join(asset), "\n".join(geoms), "\n".join(world)


def _robocasa_bottle(sc: PickupScene, assets: dict):
    """A RoboCasa water bottle mesh (visual only), scaled sideways and in height separately so
    it matches our physical bottle exactly (the width-based distance assumes the true diameter)."""
    import xml.etree.ElementTree as ET
    base = features(sc)[0]
    name = base.split(":")[1] if ":" in base else "water_bottle_3"
    folder = os.path.join(ROBOCASA_BOTTLES, name)
    path = os.path.join(folder, "model.xml")
    # true size of the visual meshes, as RoboCasa scales them
    probe = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(probe)
    mujoco.mj_forward(probe, data)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(probe.ngeom):
        if probe.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or probe.geom_contype[g] != 0:
            continue
        mid = probe.geom_dataid[g]
        v = probe.mesh_vert[probe.mesh_vertadr[mid]:probe.mesh_vertadr[mid] + probe.mesh_vertnum[mid]]
        w = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
    mxy = (2 * sc.bottle.radius) / max(hi[0] - lo[0], hi[1] - lo[1])
    mz = sc.bottle.total_height / (hi[2] - lo[2])
    ctr = (lo + hi) / 2
    root = ET.parse(path).getroot()
    asset_xml, geom_xml = [], []
    for el in root.find("asset"):
        if el.tag == "mesh" and el.get("name", "").endswith("_vis"):
            sx, sy, sz = (float(v) for v in el.get("scale", "1 1 1").split())
            rq = el.get("refquat", "1 0 0 0")
            asset_xml.append(f'<mesh name="rc_{el.get("name")}" file="{os.path.join(folder, el.get("file"))}" '
                             f'scale="{sx * mxy} {sy * mxy} {sz * mz}" refquat="{rq}"/>')
        elif el.tag == "texture":
            asset_xml.append(f'<texture name="rc_{el.get("name")}" type="2d" file="{os.path.join(folder, el.get("file"))}"/>')
        elif el.tag == "material":
            tex = f' texture="rc_{el.get("texture")}"' if el.get("texture") else ""
            rgba = f' rgba="{el.get("rgba")}"' if el.get("rgba") else ""
            asset_xml.append(f'<material name="rc_{el.get("name")}"{tex}{rgba} specular="0.5" shininess="0.25"/>')
    for g in root.iter("geom"):
        if g.get("type") == "mesh" and g.get("mesh", "").endswith("_vis"):
            mat = f' material="rc_{g.get("material")}"' if g.get("material") else ""
            # bottom center of the mesh at the bottle body's origin (its bottom)
            geom_xml.append(f'<geom name="rcvis_{len(geom_xml)}" type="mesh" mesh="rc_{g.get("mesh")}"{mat} '
                            f'pos="{-ctr[0] * mxy} {-ctr[1] * mxy} {-lo[2] * mz}" contype="0" conaffinity="0" '
                            'mass="0" group="1"/>')
    return "\n".join(asset_xml), "\n".join(geom_xml)


def _bottle_body_xml(sc: PickupScene, looks_geoms):
    b, r, h = sc.bottle, sc.bottle.radius, sc.bottle.body_height
    mesh = features(sc)[0].startswith("mesh")
    alpha = 0.0 if mesh else 0.35                  # the mesh replaces the plain clear look
    clear = f'rgba="0.80 0.92 1.0 {alpha}"'
    cap = 'rgba="0.15 0.35 0.85 1"' if not mesh else 'rgba="0 0 0 0"'
    z0 = (sc.table.height if sc.table else 0.0) + 0.0005
    x0, y0 = (0.0, 3.0) if sc.person else sc.bottle_xy      # held by the person: placed by the script
    return f"""
    <body name="bottle" pos="{x0} {y0} {z0}">
      <freejoint name="bottle_free"/>
      <geom name="bottle_body" type="cylinder" size="{r} {h / 2}" pos="0 0 {h / 2}" mass="{b.mass}"
            friction="{b.friction} 0.02 0.001" condim="4" {clear} group="1"/>
      <geom name="bottle_shoulder" type="cylinder" size="{r * 0.75} 0.015" pos="0 0 {h + 0.015}" mass="0.001"
            friction="{b.friction} 0.02 0.001" condim="4" {clear} group="1"/>
      <geom name="bottle_neck" type="cylinder" size="{r * 0.45} 0.01" pos="0 0 {h + 0.04}" mass="0.001"
            friction="{b.friction} 0.02 0.001" {clear} group="1"/>
      <geom name="bottle_cap" type="cylinder" size="{r * 0.5} 0.01" pos="0 0 {h + 0.06}" mass="0.005" {cap} group="1"/>
      {looks_geoms}
    </body>"""


def build_pickup_model(sc: PickupScene, grip_force=30.0):
    """Compiled MjModel + info dict (names the sim needs)."""
    from stretch_mujoco.utils import get_absolute_path_stretch_xml
    robot = get_absolute_path_stretch_xml({"pos": "0 0 0", "quat": "1 0 0 0"})
    assets = {}
    looks_assets, looks_geoms, looks_world = _looks_xml(sc, assets)
    table_xml = ""
    if sc.table:
        t = sc.table
        table_xml = f"""
    <body name="table" pos="{t.x} {t.y} 0" euler="0 0 {t.yaw}">
      <geom name="table_top" type="box" size="{t.size[0] / 2} {t.size[1] / 2} 0.02" pos="0 0 {t.height - 0.02}"
            rgba="0.55 0.42 0.30 1" friction="0.8 0.02 0.001"/>
      <geom name="table_leg0" type="box" size="0.025 0.025 {(t.height - 0.04) / 2}"
            pos="{t.size[0] / 2 - 0.05} {t.size[1] / 2 - 0.05} {(t.height - 0.04) / 2}" rgba="0.4 0.3 0.2 1"/>
      <geom name="table_leg1" type="box" size="0.025 0.025 {(t.height - 0.04) / 2}"
            pos="{-t.size[0] / 2 + 0.05} {t.size[1] / 2 - 0.05} {(t.height - 0.04) / 2}" rgba="0.4 0.3 0.2 1"/>
      <geom name="table_leg2" type="box" size="0.025 0.025 {(t.height - 0.04) / 2}"
            pos="{t.size[0] / 2 - 0.05} {-t.size[1] / 2 + 0.05} {(t.height - 0.04) / 2}" rgba="0.4 0.3 0.2 1"/>
      <geom name="table_leg3" type="box" size="0.025 0.025 {(t.height - 0.04) / 2}"
            pos="{-t.size[0] / 2 + 0.05} {-t.size[1] / 2 + 0.05} {(t.height - 0.04) / 2}" rgba="0.4 0.3 0.2 1"/>
    </body>"""
    distractors = "\n".join(
        f'<geom name="distractor{i}" type="box" size="0.04 0.04 0.06" pos="{x} {y} {z + 0.06}" '
        f'rgba="{0.3 + 0.2 * i} 0.3 0.6 1"/>' for i, (x, y, z) in enumerate(sc.distractors))
    person = _person_xml() if sc.person else ""
    xml = f"""<mujoco model="stretch bottle pickup">
  <include file="{robot}"/>
  <visual>
    <headlight diffuse="0.5 0.5 0.5" ambient="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <global offwidth="1280" offheight="720"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.82 0.80" rgb2="0.74 0.74 0.72" width="512" height="512"/>
    <material name="floor_mat" texture="grid" texrepeat="8 8" reflectance="0.05"/>
    <texture type="skybox" builtin="gradient" rgb1="0.9 0.93 0.97" rgb2="0.6 0.68 0.78" width="256" height="256"/>
    {looks_assets}
  </asset>
  <worldbody>
    <light pos="0.5 -1 2.5" dir="-0.2 0.4 -1" directional="true" castshadow="true" diffuse="0.6 0.6 0.6"/>
    <light pos="-1 1 2" dir="0.4 -0.4 -1" directional="true" castshadow="false" diffuse="0.25 0.25 0.25"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="floor_mat"/>
    {table_xml}
    {distractors}
    {looks_world}
    {_bottle_body_xml(sc, looks_geoms)}
    {person}
  </worldbody>
  {'<contact><exclude body1="person_hand" body2="bottle"/></contact>' if sc.person else ''}
  {'<equality><weld name="hand_holds_bottle" body1="person_hand" body2="bottle" solref="0.005 1" active="false"/></equality>' if sc.person else ''}
</mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml, assets)
    fix_wheels(m)
    g = m.actuator("gripper")
    m.actuator_forcelimited[g.id] = 1
    m.actuator_forcerange[g.id] = [-grip_force, grip_force]
    # the bottle as a detector should box it: its own body (or the mesh drawn as it), not the
    # marker tag / sleeve decorations (a tag is wider than the bottle)
    bottle_geoms = [m.geom(i).id for i in range(m.ngeom) if m.geom(i).bodyid == m.body("bottle").id
                    and (m.geom(i).name.startswith("bottle_") or m.geom(i).name.startswith("rcvis_"))]
    return m, {"bottle_geoms": bottle_geoms}


def place_bottle(m, d, sc: PickupScene):
    """Stand the bottle at sc.bottle_xy on the table/floor (call before mj_forward)."""
    z = sc.table.height if sc.table else 0.0
    a = m.joint("bottle_free").qposadr[0]
    d.qpos[a:a + 7] = (sc.bottle_xy[0], sc.bottle_xy[1], z + 0.0005, 1, 0, 0, 0)


def robocasa_bottles():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROBOCASA_BOTTLES, "water_bottle_*")))
