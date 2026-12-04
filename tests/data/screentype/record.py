"""Records the cases of tests/test_native_screentype.py: seeded kinetic words built by mk's own text tree
(mkmmd/blender/scn_ext_type.py `_tree_kinetic`, keyed by `_key_kinetic`), each frame evaluated by Blender, drawn as the
bake draws a screen word (bake_lit `_geom`) and fitted by the bake's reference fit (mkmmd.core.fitgeo.Word); with the
part maker's capture of the word at rest (mkmmd/blender/screentype_capture.py).

    bl -b --factory-startup --python tests/data/screentype/record.py -- <repo> <out dir>

Writes <out>/<case>.npz: `meta` (json: constants, frames, window), `ch:<Value node>` (its value on each frame, as
Blender evaluated it), `cap:<array>` (the capture), `fit_lit` (the fitted record's bytes) and `fit` (json: by_frame),
`drawn:<k>` (Blender's drawn positions of frame k, the rest's vertex order)."""
import json
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, argv[0])
OUT = argv[1]
os.makedirs(OUT, exist_ok=True)

from mkmmd.blender import scn_ext_type as XT                 # noqa: E402
from mkmmd.blender import screentype_capture as CAP          # noqa: E402
from mkmmd.blender.build import bake_lit as BL               # noqa: E402
from mkmmd.core import fitgeo as FG                          # noqa: E402
from mkmmd.core import typefx as FX                          # noqa: E402

FPS, N = 30, 16
STRING = {"motion": "Wi", "tilt": "W", "wobble": "iW", "ol_weight": "oW", "reveal": "oWi"}   # the default font's glyphs


class Ctx:
    fps = FPS

    def frame(self, t):
        return 1.0 + t * FPS


def ramp(a, b):
    return [[0.0, a], [N / FPS / 2, b], [(N - 1) / FPS, a]]


def material(name, rgb):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = rgb + (1.0,)
    for key, sock in (("mk_alpha", "Alpha"), ("mk_tint", "Metallic")):
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type, a.attribute_name = "GEOMETRY", key
        nt.links.new(a.outputs["Fac"], bsdf.inputs[sock])
    return m


CASES = {
    "motion": {"kinetic": {"scale": ramp(0.6, 1.3), "sx": ramp(1.0, 1.4), "sy": ramp(1.0, 0.7), "rot": ramp(-8.0, 15.0),
                           "dx": ramp(0.0, 0.8), "dy": ramp(0.0, -0.5), "dxp": ramp(0.0, 0.1), "dyp": ramp(0.0, 0.2),
                           "opacity": ramp(0.2, 1.0), "tint": {"color": "x", "keys": ramp(0.0, 1.0)},
                           "show": [2.0 / FPS, 14.0 / FPS]},
               "backing": True, "world": True, "outline": True},
    "tilt": {"kinetic": {"yaw": ramp(-30.0, 40.0), "pitch": ramp(10.0, -25.0), "persp": 6.0, "tracking": ramp(1.0, 1.8),
                         "weight": ramp(0.0, 0.05), "orbit": {"center": [0.2, -0.3], "keys": ramp(0.0, 70.0)},
                         "scale": ramp(1.0, 1.2)}},
    "wobble": {"kinetic": {"wobble": {"amp": ramp(0.0, 1.0), "phase": [[0.0, 0.0], [(N - 1) / FPS, 1.5]],
                                      "amount": 0.2, "sway": 0.5, "tilt": 12.0, "wave": 3.0},
                           "tracking": ramp(1.0, 1.5), "rot": ramp(0.0, 10.0), "pivot": "bottom"},
               },
    "ol_weight": {"kinetic": {"weight": ramp(0.0, 0.05), "scale": ramp(1.0, 1.2)}, "outline": True,
                  "keep": (3, 4, 8, 12, 13)},          # its quads split the other way from frame 4 to 12
    "reveal": {"kinetic": {"weight": ramp(0.0, 0.03), "rot": ramp(0.0, 6.0)}, "outline": True,
               "reveal": [[0.0, 0.0], [(N - 1) / FPS, 1.0]], "keep": (0, 5, 8, 11, 15)},   # typed one letter at a time
}


def build(name, case):
    kin = FX.kinetic_spec({"kinetic": case["kinetic"]})
    em = 0.12
    P = {"kin": kin, "font": None, "align_x": "CENTER", "tracking": 1.0, "words": 1.0, "em": em, "ls": 1.0,
         "reveal": bool(case.get("reveal")), "pivot": (0.31, 0.07), "panel": (1.6, 0.9), "tx": 0.25, "ty": 0.05,
         "depth": 0.0,
         "outline": None, "backing": None}
    if case.get("outline"):
        P["outline"] = {"width": 0.06, "material": material(name + "_ol", (0.1, 0.1, 0.1)), "dz": 0.002}
    if case.get("backing"):
        P["backing"] = {"size": (0.5, 0.16), "centre": (0.3, 0.06), "seed": 3, "torn": 0.2, "slant": 4.0,
                        "material": material(name + "_tape", (0.9, 0.8, 0.3)), "dz": 0.003}
    mat = material(name + "_ink", (0.8, 0.2, 0.2))
    nt = XT._tree_kinetic("mk_text_" + name, P, STRING[name], mat)
    XT._key_kinetic(Ctx(), nt, kin, P)
    if case.get("reveal"):
        XT._key_node(Ctx(), nt, "Reveal", case["reveal"])
    me = bpy.data.meshes.new(name)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    for m in [mat] + [P[k]["material"] for k in ("outline", "backing") if P[k]]:
        me.materials.append(m)
    mod = ob.modifiers.new("Text", "NODES")
    mod.node_group = nt
    if case.get("world"):
        ob.location = (0.4, -0.2, 0.01)
        ob.rotation_euler = (0.0, 0.0, 0.3)
        ob.scale = (1.3, 1.3, 1.0)
    bpy.context.view_layer.update()
    neutral = {"Pop": 1, "SquashX": 1, "SquashY": 1, "Rot": 0, "Yaw": 0, "Pitch": 0, "Dx": 0, "Dy": 0, "DxPanel": 0,
               "DyPanel": 0, "Orbit": 0, "Weight": 0, "WobAmp": 0, "WobPhase": 0, "Opacity": 1, "Tint": 0, "Show": 1,
               "Reveal": 1, "Drip": -1}
    values = [n.name for n in nt.nodes if n.bl_idname == "ShaderNodeValue"]
    neutral = {k: v for k, v in neutral.items() if k in values}
    constants = {"em": em, "align_x": "CENTER", "tx": P["tx"], "ty": P["ty"], "pivot": P["pivot"],
                 "panel": P["panel"], "persp": kin.get("persp", FX.PERSP) * em,
                 "orbit": kin.get("orbit") and {"center": kin["orbit"]["center"], "track": None},
                 "wobble": kin.get("wobble") and {k: kin["wobble"][k] for k in ("amount", "sway", "tilt", "wave")},
                 "bend": False, "drip": False, "outline": P["outline"] and {"dz": 0.002, "keyed": "weight" in kin},
                 "world": [list(r) for r in ob.matrix_world]}
    return ob, nt, values, neutral, constants


def record(name, case):
    ob, nt, values, neutral, constants = build(name, case)
    kin = FX.kinetic_spec({"kinetic": case["kinetic"]})
    ranges = {"Weight": [min(v for _, v in kin["weight"]), max(v for _, v in kin["weight"])]} if "weight" in kin else {}
    cap = CAP.capture_kinetic(ob, neutral, constants, ranges)
    reads = BL._reads([m.node_tree for m in ob.data.materials])
    mats = [str(m) for m in cap["mats"]]                       # the capture's slots: the same drawn triangle order
    blob = bytearray()

    def put(a, dt):
        a = np.ascontiguousarray(a, BL.DTYPES[dt])
        blob.extend(b"\0" * (-len(blob) % 16))
        at = len(blob)
        blob.extend(a.tobytes())
        return at

    word = FG.Word(N, put)
    out = {}
    ch = {v: np.zeros(N, np.float32) for v in values}
    last, shown = None, []
    for k in range(N):
        bpy.context.scene.frame_set(1 + k)
        for v in values:
            ch[v][k] = nt.nodes[v].outputs[0].default_value
        dg = bpy.context.evaluated_depsgraph_get()
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        g = BL._geom(me, reads, len(mats), world=np.array(ev.matrix_world), generated=False, merge=True) \
            if len(me.polygons) else None
        ev.to_mesh_clear()
        if g is None:
            continue
        shown.append(k)
        attrs = {key: g["named"][s] for key, s in g["alias"].items()}
        topo = (g["tris"], g["slots"], g["src"])
        sig = (len(g["src"]), len(g["tris"]))
        word.add(k, g["attrs"]["position"], g["attrs"]["normal"], attrs, topo=None if sig == last else topo)
        last = sig
        keep = case.get("keep")                        # a word whose triangles change: its drawn mesh on those frames
        if (keep is None and k % 2 == 0) or (keep is not None and k in keep):
            out[f"drawn:{k}"] = g["attrs"]["position"]
        if keep is not None and k in keep:
            out[f"tris:{k}"] = np.asarray(g["tris"], np.uint32)
            out[f"slots:{k}"] = np.asarray(g["slots"], np.int64)
    word.done()
    meta = {"constants": constants, "frames": N, "window": [0, N], "mats": mats, "stats": word.stats, "shown": shown}
    fit = {} if case.get("keep") else {"fit": json.dumps(word.record()), "fit_lit": np.frombuffer(bytes(blob), np.uint8)}
    np.savez_compressed(os.path.join(OUT, name + ".npz"), meta=json.dumps(meta), **fit,
                        **{f"ch:{k}": v for k, v in ch.items()}, **{f"cap:{k}": v for k, v in cap.items()}, **out)
    print(name, word.stats, flush=True)


for name, case in CASES.items():
    if len(argv) < 3 or name in argv[2].split(","):
        record(name, case)
