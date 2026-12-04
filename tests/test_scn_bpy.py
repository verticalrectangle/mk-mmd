"""The scene interface (mkmmd.scn) and Blender's backend (mkmmd.blender.scn_bpy): a request's asks merge, a walk's
readings survive the memo's round trip, `keys.continuous` flips as the loop it replaced, and (with MK_BLENDER_BIN) one
`sample` call reads what frame_set + reads read, to the bit, and `key` writes what `keys.set_fcurve` wrote."""
import json
import os
import subprocess
import textwrap

import numpy as np
import pytest

from mkmmd import scn


def test_asks_merge_and_every_bone_wins_over_names():
    req = scn.Request()
    req.world("a").bones("arm", ["b1"], head=True).bones("arm", ["b2", "b1"], matrix=True).world("a")
    req.shapes("m", ["k1"]).shapes("m", ["k2"]).prop("a", "mk_x").hidden("m")
    d = req.describe()
    assert d["world"] == ["a"]
    assert d["bones"] == [["arm", ["b1", "b2"], True, True, False]]
    assert d["shapes"] == [["m", ["k1", "k2"]]]
    assert req.objects() == ["a", "arm", "m"]
    req.bones("arm", None, tail=True).bones("arm", ["b3"], head=True)
    assert req.describe()["bones"] == [["arm", None, True, True, True]]
    with pytest.raises(ValueError):
        scn.Request().bones("arm", ["b"])


def test_a_sample_comes_back_whole_from_its_arrays():
    req = scn.Request().world("a").bones("arm", None, matrix=True, head=True).shapes("m").hidden("a").prop("a", "p")
    F = 3
    rng = np.random.default_rng(0)
    s = scn.Sample([5, 1, 9], {"a": rng.random((F, 4, 4), np.float32)},
                   {"arm": scn.Bones(["x", "y"], rng.random((F, 2, 4, 4), np.float32), rng.random((F, 2, 3), np.float32))},
                   {"m": scn.Shapes(["Basis", "k"], rng.random((F, 2), np.float32))},
                   {"a": np.array([True, False, True])}, {("a", "p"): rng.random(F)})
    back = scn.Sample.from_arrays(req, {"arm": ["x", "y"], ("shapes", "m"): ["Basis", "k"]}, dict(s.arrays()))
    assert back.frames.tolist() == [5, 1, 9]
    assert np.array_equal(back.matrix_world("a"), s.matrix_world("a"))
    b = back.bones("arm")
    assert b.tail is None and b.index("y") == 1
    assert np.array_equal(b.head, s.bones("arm").head) and np.array_equal(b.matrix, s.bones("arm").matrix)
    assert np.array_equal(back.shapes("m").value, s.shapes("m").value)
    assert back.hide_render("a").tolist() == [True, False, True]
    assert np.array_equal(back.prop("a", "p"), s.prop("a", "p"))
    t = back.take([2, 0, 2])                                # a walk's own frames out of a shared sample
    assert t.frames.tolist() == [9, 5, 9]
    assert np.array_equal(t.bones("arm").head, s.bones("arm").head[[2, 0, 2]]) and t.bones("arm").tail is None
    assert np.array_equal(t.prop("a", "p"), s.prop("a", "p")[[2, 0, 2]])
    with pytest.raises(KeyError, match="was not requested"):
        back.matrix_world("nope")
    with pytest.raises(KeyError, match="was not sampled"):
        b.index("z")


def _continuous_loop(quats):
    q = np.array(quats, float)
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def test_continuous_flips_as_the_loop_did_through_zeros_and_orthogonal_pairs():
    from mkmmd.blender import keys as K
    rng = np.random.default_rng(1)
    for t in range(500):
        n = int(rng.integers(0, 30))
        q = rng.normal(size=(n, 4))
        if n > 3 and t % 3 == 0:
            q[int(rng.integers(1, n))] = 0.0                 # a dot of 0: the next is never flipped
        if n > 3 and t % 5 == 0:
            q[2] = [q[1][1], -q[1][0], q[1][3], -q[1][2]]   # orthogonal to the one before
        assert np.array_equal(K.continuous(q), _continuous_loop(q)), t


BLENDER_RUN = textwrap.dedent('''
    import json, sys
    import bpy
    import numpy as np
    sys.path.insert(0, sys.argv[-2])
    from mkmmd import scn
    from mkmmd.blender import scn_bpy, keys as K
    from mathutils import Matrix, Vector

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    coll = bpy.context.scene.collection
    arm_d = bpy.data.armatures.new("rig")
    arm = bpy.data.objects.new("rig", arm_d)
    coll.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    a = arm_d.edit_bones.new("a"); a.head, a.tail = (0, 0, 0), (0, 0.3, 1)
    b = arm_d.edit_bones.new("b"); b.head, b.tail = (0, 0.3, 1), (0.2, 0.1, 1.7); b.parent = a
    bpy.ops.object.mode_set(mode="OBJECT")
    holder = bpy.data.objects.new("holder", None)
    coll.objects.link(holder)
    arm.parent = holder
    sc = scn.use(scn_bpy.Scene())
    sc.key(holder, "location", 0, [1, 20], [0.0, 3.25], interp="LINEAR")
    sc.key(holder, "rotation_euler", 2, [1, 20], [0.0, 2.0])
    for c, v in enumerate((0.9, 0.1, 0.3, -0.2)):
        K.set_fcurve(arm, 'pose.bones["a"].rotation_quaternion', c, [1, 10, 20], [1.0, v, 0.4], group="a")
    sc.key(arm, 'pose.bones["b"].location', 1, [1, 20], [0.0, 0.5], interp="CONSTANT")
    K.set_fcurve(arm, 'pose.bones["b"].location', 1, [5, 6], [0.25, 0.25], interp="LINEAR", replace=False)
    frames = [1, 7, 13, 25, -3, 7]
    req = scn.Request().world(holder).world(arm).bones(arm, ["b", "a"], matrix=True, head=True, tail=True)
    bpy.context.scene.frame_set(4)
    got = sc.sample(req, frames)
    out = {"frame_after": bpy.context.scene.frame_current, "equal": True}
    for i, f in enumerate(frames):
        bpy.context.scene.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        ae = arm.evaluated_get(dg)
        bs = got.bones(arm)
        for name in ("a", "b"):
            j = bs.index(name)
            pb = ae.pose.bones[name]
            out["equal"] &= np.array_equal(bs.matrix[i, j], np.array(pb.matrix, np.float32))
            out["equal"] &= np.array_equal(bs.head[i, j], np.array(pb.head, np.float32))
            out["equal"] &= np.array_equal(bs.tail[i, j], np.array(pb.tail, np.float32))
        out["equal"] &= np.array_equal(got.matrix_world(arm)[i], np.array(ae.matrix_world, np.float32))
        out["equal"] &= np.array_equal(got.matrix_world(holder)[i],
                                       np.array(holder.evaluated_get(dg).matrix_world, np.float32))
    k = sc.keys(arm, 'pose.bones["b"].location', 1)
    out["merged"] = [k.frame.tolist(), k.value.tolist(), k.interpolation.tolist()]
    out["curve"] = sc.curve(holder, "location", 0, [1, 10.5, 30]).tolist()
    out["none"] = [sc.keys(holder, "scale", 0), sc.curve(holder, "scale", 0, [1])]
    out["group"] = arm.animation_data.action.fcurves.find('pose.bones["a"].rotation_quaternion', index=0).group.name
    out["action"] = holder.animation_data.action.name
    with open(sys.argv[-1], "w") as fh:
        json.dump(out, fh)
''')


@pytest.mark.skipif(not os.environ.get("MK_BLENDER_BIN"), reason="set MK_BLENDER_BIN=/path/to/blender to run in Blender")
def test_one_sample_reads_what_frame_set_and_reads_read_and_key_writes_as_set_fcurve(tmp_path):
    (tmp_path / "run.py").write_text(BLENDER_RUN)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "out.json"
    subprocess.run([os.environ["MK_BLENDER_BIN"], "-b", "--factory-startup", "--python", str(tmp_path / "run.py"),
                    "--", root, str(out)], check=True, capture_output=True)
    got = json.loads(out.read_text())
    assert got["equal"]
    assert got["frame_after"] == 4                       # back on the frame it was on
    assert got["merged"] == [[1.0, 5.0, 6.0, 20.0], [0.0, 0.25, 0.25, 0.5], [1, 1, 1, 1]]   # merged, all relinked
    assert got["curve"][0] == 0.0 and got["curve"][2] == pytest.approx(3.25)
    assert 0.0 < got["curve"][1] < 3.25
    assert got["none"] == [None, None]
    assert got["group"] == "a"
    assert got["action"] == "holder_act"
