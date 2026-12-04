"""Blender's corner normals of the girl base's body (CC0, mkmmd/model/bases/girl/body.npz) bending, for the bend fit's
case on a whole real mesh (tests/data/bend/cases.py `--girl DIR`): the same files the bake's own dump of its bending
meshes writes.

    bl -b --factory-startup --python mkr/mkr-rig/tests/blender/bend_girl.py -- DIR

The body shaded smooth with sharp edges where its faces meet at more than 35 degrees and on a seeded few others, and a
seeded few faces flat; then bent at the waist and the arms lifted through eight shapes. Writes DIR/mesh_girl_body/
(mkmmd/blender/mesh_dump.py, the rest), DIR/blender_girl_body.positions.f32 [8, V, 3] and .normals.f32 [8, L, 3]
(Blender's corner normals of each shape) and DIR/frames.json.
"""
import json
import math
import os
import random
import sys

import bmesh
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "mkmmd/blender"))
import mesh_dump  # noqa: E402

OUT = sys.argv[sys.argv.index("--") + 1]
NAME = "girl_body"
SHAPES = 8

z = np.load(os.path.join(ROOT, "mkmmd/model/bases/girl/body.npz"))
verts = z["verts"].astype(np.float64)
sizes = z["face_sizes"]
flat = z["face_flat"]
starts = np.r_[0, np.cumsum(sizes)[:-1]]
faces = [flat[s:s + n].tolist() for s, n in zip(starts, sizes)]

bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new(NAME)
me.from_pydata(verts.tolist(), [], faces)
ob = bpy.data.objects.new(NAME, me)
bpy.context.scene.collection.objects.link(ob)

rng = random.Random(7)
bm = bmesh.new()
bm.from_mesh(me)
for f in bm.faces:
    f.smooth = rng.random() > 0.02
for e in bm.edges:
    if len(e.link_faces) == 2 and (e.calc_face_angle() > math.radians(35) or rng.random() < 0.01):
        e.smooth = False
bm.to_mesh(me)
bm.free()
me.update()

os.makedirs(OUT, exist_ok=True)
mesh_dump.dump(ob, os.path.join(OUT, f"mesh_{NAME}"))

waist = float(z["waist_z"])
arms = z["membership"][:, [list(z["regions"]).index(r) for r in z["regions"] if r.startswith("arm")]].sum(1)
shoulder = float(z["bust_z"])


def rot_x(p, angle, pivot):
    c, s = math.cos(angle), math.sin(angle)
    q = p - pivot
    return np.stack([q[:, 0], c * q[:, 1] - s * q[:, 2], s * q[:, 1] + c * q[:, 2]], 1) + pivot


pos, nrm = [], []
for k in range(SHAPES):
    t = k / (SHAPES - 1)
    w = np.clip((verts[:, 2] - waist + 0.1) / 0.2, 0, 1)
    w = w * w * (3 - 2 * w)
    p = verts + (rot_x(verts, 0.6 * t, np.array([0, 0, waist])) - verts) * w[:, None]
    side = np.sign(verts[:, 0])
    ang = 0.8 * math.sin(math.pi * t) * arms
    piv = np.array([0, 0, shoulder])
    q = p - piv
    c, s = np.cos(ang), np.sin(ang)
    p = np.stack([c * q[:, 0] - side * s * q[:, 2], q[:, 1], side * s * q[:, 0] + c * q[:, 2]], 1) + piv
    me.vertices.foreach_set("co", p.astype(np.float32).ravel())
    me.update()
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    cn = np.empty(len(me.loops) * 3, np.float32)
    me.corner_normals.foreach_get("vector", cn)
    pos.append(co)
    nrm.append(cn)
np.array(pos).tofile(os.path.join(OUT, f"blender_{NAME}.positions.f32"))
np.array(nrm).tofile(os.path.join(OUT, f"blender_{NAME}.normals.f32"))
with open(os.path.join(OUT, "frames.json"), "w") as fh:
    json.dump({"frames": list(range(1, SHAPES + 1)), "objects": [NAME]}, fh)
print("DONE", NAME, len(me.vertices), len(me.loops))
