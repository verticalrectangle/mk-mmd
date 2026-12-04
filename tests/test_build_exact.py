"""What the build does faster must come out the same (probed in Blender, skipped without it): the sim's sampling reads
every bone of an armature at once and makes their world matrices as mathutils does (`xf.matmul`), to the bit; the
stepped stage holds all the windows of a curve without Bezier segments in one write (`stepped.hold_all`) where `hold`
wrote it once a window: the same keys, interpolation and easing, the same value on every quarter frame (the handles,
which nothing reads there, are left to one update), and a curve with a Bezier segment held as before, to the bit."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from mkmmd import bridge
from mkmmd import config as CFG

ROOT = Path(__file__).resolve().parent.parent


def have_blender():
    try:
        return Path(CFG.load()["blender"]).exists() and not os.environ.get("MK_SKIP_BLENDER_TESTS")
    except Exception:  # noqa: BLE001
        return False


def probe(tmp_path, code):
    out = tmp_path / "probe.json"
    cfg = CFG.load()
    r = subprocess.run([cfg["blender"], "-b", str(bridge.empty_blend(cfg)), "-y", "--python-exit-code", "3", "--python-expr",
                        f"ROOT = {str(ROOT)!r}\nOUT = {str(out)!r}\n" + code], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return json.loads(out.read_text())


MATMUL = r'''
import json, sys
import bpy
import numpy as np
from mathutils import Matrix, Vector
sys.path.insert(0, ROOT)
from mkmmd.blender.build import sim
from mkmmd.scn import xf

rng = np.random.default_rng(7)
pairs = 0
for _ in range(3000):
    a = (rng.normal(size=(4, 4)) * rng.choice([1e-3, 1.0, 40.0])).astype(np.float32)
    b = rng.normal(size=(4, 4)).astype(np.float32)
    ref = np.array([list(r) for r in (Matrix(a.tolist()) @ Matrix(b.tolist()))])
    pairs += np.array_equal(ref, xf.matmul(a, b).astype(np.float64))
bpy.ops.object.armature_add()
arm = bpy.context.object
bpy.ops.object.mode_set(mode="EDIT")
prev = arm.data.edit_bones[0]
for i in range(20):
    e = arm.data.edit_bones.new(f"b{i}")
    e.head, e.tail, e.parent = prev.tail, prev.tail + Vector(rng.normal(size=3).tolist()) * 0.2, prev
    prev = e
bpy.ops.object.mode_set(mode="OBJECT")
for pb in arm.pose.bones:
    pb.rotation_mode = "QUATERNION"
    for f in (1, 9):
        q = rng.normal(size=4)
        pb.rotation_quaternion = (q / np.linalg.norm(q)).tolist()
        pb.keyframe_insert("rotation_quaternion", frame=f)
arm.location, arm.rotation_euler, arm.scale = (1.3, -2.7, 0.4), (0.3, -0.2, 1.1), (0.08, 0.08, 0.08)
src = [("bone", arm.name, pb.name) for pb in arm.pose.bones] + [("world", "", "")]
pos, rot = sim.sample_sources(src, [1, 4, 9])
same = True
sc = bpy.context.scene
for i, f in enumerate([1, 4, 9]):
    sc.frame_set(f)
    ae = arm.evaluated_get(bpy.context.evaluated_depsgraph_get())
    for j, (kind, owner, name) in enumerate(src[:-1]):
        M = sim.geom.unscaled(sim._mat(ae.matrix_world @ ae.pose.bones[name].matrix))
        same &= np.array_equal(pos[i, j], M[:3, 3]) and np.array_equal(rot[i, j], M[:3, :3])
json.dump({"pairs": int(pairs), "sampled": bool(same)}, open(OUT, "w"))
'''


@pytest.mark.skipif(not have_blender(), reason="Blender not available")
def test_bones_sampled_at_once_are_the_matrices_mathutils_makes_one_by_one(tmp_path):
    res = probe(tmp_path, MATMUL)
    assert res == {"pairs": 3000, "sampled": True}


HOLD = r'''
import json, sys
import bpy
import numpy as np
sys.path.insert(0, ROOT)
from mkmmd import scn
from mkmmd.blender.build import stepped as STP

rng = np.random.default_rng(3)
ob = bpy.data.objects.new("holder", None)
bpy.context.scene.collection.objects.link(ob)
act = bpy.data.actions.new("a")
ob.animation_data_create().action = act
windows = [
    [{"from": 20, "to": 31, "steps": [20, 25]}, {"from": 31, "to": 50, "steps": [31, 36, 41, 46]}],   # touching
    [{"from": 10, "to": 22, "steps": [10, 15, 20]}, {"from": 40, "to": 47, "steps": [40, 45]},
     {"from": 47, "to": 80, "steps": [47, 52, 60, 70]}],
    [{"from": 5, "to": 9, "steps": [5, 7]}, {"from": 9, "to": 12, "steps": [9, 11]}, {"from": 70, "to": 99, "steps": [70, 90]}],
]
rows = ["frame", "value", "handle_left", "handle_right", "interpolation", "handle_left_type", "handle_right_type",
        "easing"]
sc = scn.current()
one_by_one = STP.hold
diff, batched = 0, 0
for case in range(60):
    for k, kind in enumerate(("dense", "sparse")):
        fcs = [act.fcurves.new(f'["c{case}_{k}_{twin}"]', index=0) for twin in range(2)]
        r = np.random.default_rng(case * 10 + k)
        frames = np.arange(1, 101, dtype=float) if kind == "dense" else \
            np.sort(r.choice(np.arange(1, 101), 14, replace=False)).astype(float)
        vals = r.normal(size=len(frames))
        interp = r.integers(0, 3, len(frames)) if case % 3 else np.full(len(frames), 1 if kind == "dense" else 2)
        hl, hr = r.integers(0, 5, len(frames)), r.integers(0, 5, len(frames))     # FREE AUTO VECTOR ALIGNED AUTO_CLAMPED
        for fc in fcs:
            fc.auto_smoothing = "NONE" if case % 2 else "CONT_ACCEL"
            kp = fc.keyframe_points
            kp.add(len(frames))
            kp.foreach_set("co", np.stack([frames, vals], 1).ravel())
            kp.foreach_set("interpolation", interp.astype(np.int32))
            kp.foreach_set("handle_left_type", hl.astype(np.int32))
            kp.foreach_set("handle_right_type", hr.astype(np.int32))
            fc.update()
        ws = windows[case % len(windows)]
        for w in ws:
            STP.hold(ob, fcs[0].data_path, 0, w)
        calls = []
        STP.hold = lambda *a: (calls.append(a), one_by_one(*a))
        STP.hold_all(ob, fcs[1].data_path, 0, ws)
        STP.hold = one_by_one
        batched += not calls
        a, b = (vars(sc.keys(ob, fc.data_path, 0)) for fc in fcs)
        bezier = (interp == 2).any()
        same = all(np.array_equal(a[n], b[n]) for n in rows if bezier or not n.startswith("handle_"))
        ts = np.arange(-2.0, 104.0, 0.25)
        same &= np.array_equal([fcs[0].evaluate(t) for t in ts], [fcs[1].evaluate(t) for t in ts])
        diff += not same
json.dump({"different": int(diff), "batched": int(batched)}, open(OUT, "w"))
'''


@pytest.mark.skipif(not have_blender(), reason="Blender not available")
def test_holding_every_window_of_a_curve_at_once_keys_what_holding_them_one_by_one_keys(tmp_path):
    res = probe(tmp_path, HOLD)
    assert res["different"] == 0
    assert res["batched"] >= 20                  # the 20 dense linear curves (the sim's kind) take the one write
