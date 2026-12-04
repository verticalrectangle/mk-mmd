"""Records tests/data/worldtype/worldtype.npz from a bed bake of three world-placed texts (seeded words: the bed's
timeline holds random letters, seed 7): Blender's golden bake (the truth), the bed's text parts (the part maker's
captures and states) and the channels on the bake's frames from the evaluator on the golden scene.

    PYTHONPATH=. python tests/data/worldtype/record.py BED          # BED: ~/mk-scratch/native/bed/bed_g

Kept: a third of one letter's triangles of the first kinetic word (its capture's arrays for those vertices, its
constants and channels, Blender's positions, normals and mk_alpha on a few frames, the frames it shows); per frame the
Value and Reveal node values of the value and reveal texts and the state (string, characters) whose captured mesh
Blender's bake shows on that frame."""
import json
import sys
from pathlib import Path

import numpy as np

from mkmmd.native import bake as B
from mkmmd.native import rig

bed = Path(sys.argv[1])
gd = json.loads((bed / "golden/bake/bake.json").read_text())
glit = np.memmap(bed / "golden/bake/lit.bin", np.uint8, "r")
gold = {m["name"]: m for m in gd["lit"]["meshes"] if m["kind"] == "by_frame"}
n, frame0 = len(next(iter(gold.values()))["by_frame"]["frames"]), int(gd["frame0"])
frames = frame0 + np.arange(n, dtype=np.float64)
sc = rig.open(bed / "golden/dumps/23_save")
S = B._Scene(bed / "golden/dumps/23_save")


def arr(mm, g, key):
    a = g["attributes"][key]
    return np.frombuffer(mm, "<f4", g["vertices"] * a["comp"], a["offset"]).reshape(-1, a["comp"])


def tree(name):
    return next(m["props"]["node_group"]["name"] for m in S.objects[name]["modifiers"] if m["type"] == "NODES")


out = {}
# ---- the kinetic word
part = bed / "parts/text_w_lyric_l1w1"
meta = json.loads((part / "part.json").read_text())
c = meta["captures"][0]
cap = dict(np.load(part / c["folder"] / "world.npz"))
a = c["args"]
keyed = S.anim_paths(("node_groups", tree("w_lyric_l1w1"), None))
nodes = [k for k in a["defaults"] if f'nodes["{k}"].outputs[0].default_value' in keyed]
vals = sc.sampler(slots=[("node_groups", tree("w_lyric_l1w1"), f'nodes["{k}"].outputs[0].default_value', 0)
                         for k in nodes]).sample(frames)["slots"].astype(np.float32)
letter = cap["li"] == 3
tri = np.flatnonzero(letter[cap["tris"][:, 0]])[::3]
keep = np.unique(cap["tris"][tri].ravel())
remap = np.full(len(cap["P"]), -1, np.int64)
remap[keep] = np.arange(len(keep))
for k in ("P", "N", "li", "cp", "named:mk_alpha"):
    out["kin_" + k] = cap[k][keep]
out["kin_tris"] = remap[cap["tris"][tri]].astype(np.uint32)
for k in ("letter_slope", "s0", "generated", "texspace", "domain", "alias_keys", "alias_srcs", "mats"):
    out["kin_" + k] = cap[k]
out["kin_constants"] = np.array(json.dumps(a["constants"]))
out["kin_defaults"] = np.array(json.dumps(a["defaults"]))
out["kin_nodes"] = np.array(nodes)
out["kin_values"] = vals
g = gold["w_lyric_l1w1"]
gf = np.asarray(g["by_frame"]["frames"])
out["kin_frames"] = gf
pick = np.flatnonzero(gf >= 0)[[0, 5, 20, 60, -1]]
out["kin_at"] = pick
for key, name in (("position", "pos"), ("normal", "nor"), ("attr:mk_alpha", "alpha")):
    out["kin_gold_" + name] = np.stack([arr(glit, g["by_frame"]["geoms"][gf[k]], key)[keep] for k in pick])

# ---- the states texts: per frame the state whose captured mesh is Blender's
for nm in ("w_value", "w_reveal"):
    part = bed / f"parts/text_{nm}"
    meta = json.loads((part / "part.json").read_text())
    e = meta["states"][0]
    path = f'nodes["{e["node"][1]}"].{e["node"][2]}[{e["node"][3]}].default_value'
    v = sc.sampler(slots=[("node_groups", tree(nm), path, 0)]).sample(frames)["slots"][:, 0].astype(np.float32)
    pos = {}
    for key, rel in e["states"].items():
        d = json.loads((part / rel / "lit.json").read_text())["meshes"]
        if not d or not d[0].get("geom"):
            pos[key] = None
            continue
        pos[key] = arr(np.memmap(part / rel / "lit.bin", np.uint8, "r"), d[0]["geom"], "position").tobytes()
    g = gold[nm]
    truth = []
    for k, f in enumerate(g["by_frame"]["frames"]):
        if f < 0:
            truth.append("")
            continue
        b = arr(glit, g["by_frame"]["geoms"][f], "position").tobytes()
        truth.append(next(key for key, p in pos.items() if p == b))
    out[f"{nm}_values"] = v
    out[f"{nm}_states"] = np.array(list(e["states"]))
    out[f"{nm}_node"] = np.array(e["node"][1])
    out[f"{nm}_format"] = np.array(((meta["table"].get("spec") or {}).get("value") or {}).get("format", ""))
    out[f"{nm}_truth"] = np.array(truth)
    # states that draw the same mesh (a typed space) are one: each state's first state of the same mesh
    out[f"{nm}_same"] = np.array([next(k2 for k2, p2 in pos.items() if p2 == p) for p in pos.values()])
np.savez_compressed(Path(__file__).with_name("worldtype.npz"), **out)
print({k: v.shape for k, v in out.items()})
