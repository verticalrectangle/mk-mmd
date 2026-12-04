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


BLENDER_VERBS = textwrap.dedent('''
    import json, math, sys
    import bpy
    import numpy as np
    sys.path.insert(0, sys.argv[-2])
    from mkmmd import scn
    from mkmmd.blender import scn_bpy
    from mathutils import Matrix

    out = {}
    sc = scn.use(scn_bpy.Scene())
    sc.clear()
    out["clear"] = [len(bpy.data.objects), len(bpy.data.collections), len(bpy.data.meshes)]
    S = bpy.context.scene
    S.frame_start, S.frame_end = 1, 40
    coll = sc.make("collection", "C")
    sub = sc.make("collection", "Sub", collection=coll)
    out["collection"] = [c.name for c in coll.children] == ["Sub"] and coll.name in S.collection.children
    holder = sc.make("empty", "holder", coll)
    sc.key(holder, "location", 0, [1, 20], [0.0, 3.25], interp="LINEAR")
    sc.key(holder, "rotation_euler", 2, [1, 20], [0.0, 2.0], interp="LINEAR")
    child = sc.make("empty", "child", coll, holder)
    sc.key(child, "location", 1, [1, 20], [0.5, -1.0], interp="LINEAR")

    # fractional frames: one sample against frame_set(floor, subframe) + reads
    frames = [3, 7.5, 12.25, 30]
    req = scn.Request().world(child).basis(child)
    S.frame_set(5)
    got = sc.sample(req, frames)
    ok = got.frames.dtype == np.float64 and S.frame_current == 5
    for i, f in enumerate(frames):
        S.frame_set(int(math.floor(f)), subframe=f - math.floor(f))
        dg = bpy.context.evaluated_depsgraph_get()
        ok &= np.array_equal(got.matrix_world(child)[i], np.array(child.evaluated_get(dg).matrix_world, np.float32))
        ok &= np.array_equal(got.matrix_basis(child)[i], np.array(child.matrix_basis, np.float32))
    out["fractional_and_basis"] = bool(ok)

    # req.mesh, bounds, geometry fields against plain reads
    bpy.ops.mesh.primitive_cube_add(size=1.0)
    cube = bpy.context.active_object
    cube.name = "cube"
    sc.key(cube, "scale", 0, [1, 20], [1.0, 2.0], interp="LINEAR")
    mod = cube.modifiers.new("bevel", "BEVEL")
    g1 = cube.vertex_groups.new(name="g1")
    g2 = cube.vertex_groups.new(name="g2")
    g2.add([0, 1], 0.5, "REPLACE")
    g1.add([1], 0.25, "REPLACE")
    got = sc.sample(scn.Request().mesh(cube), [2, 9])
    ok = True
    for i, f in enumerate([2, 9]):
        S.frame_set(f)
        ev = cube.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = ev.to_mesh()
        a = np.empty(3 * len(me.vertices), np.float32)
        me.vertices.foreach_get("co", a)
        ev.to_mesh_clear()
        ok &= np.array_equal(got.mesh(cube)[i], a.reshape(-1, 3))
    out["req_mesh"] = bool(ok)
    S.frame_set(9)
    ev = cube.evaluated_get(bpy.context.evaluated_depsgraph_get())
    out["bounds"] = np.array_equal(sc.bounds(cube), np.array([tuple(c) for c in ev.bound_box], np.float32))
    g = sc.geometry(cube)
    me = cube.data
    st, grp, wt = g.deform
    out["deform"] = [[int(x) for x in st[:3]], grp.tolist(), [float(x) for x in wt],
                     [[(e.group, round(e.weight, 6)) for e in v.groups] for v in me.vertices][:2], g.group_names]
    out["polys"] = bool(np.array_equal(g.polygon_area, np.array([p.area for p in me.polygons], np.float32))
                        and np.array_equal(g.polygon_center, np.array([tuple(p.center) for p in me.polygons], np.float32))
                        and np.array_equal(g.edges, np.array([tuple(e.vertices) for e in me.edges], np.int32)))
    out["geometry_cache"] = sc.geometry(cube, cache=True) is sc.geometry(cube, cache=True)
    m = sc.mesh(cube, 9)
    out["mesh_loops"] = bool(len(m.loop_start) == len(ev.data.polygons) or len(m.loop_start) > 6)

    # put: read keys back and write them whole: the curve unchanged
    sc.key(holder, "location", 1, [1, 8, 20], [0.0, 1.5, -2.0])        # BEZIER
    fc = holder.animation_data.action.fcurves.find("location", index=1)
    before = [tuple(k.co) + tuple(k.handle_left) + tuple(k.handle_right) + (k.handle_left_type, k.easing)
              for k in fc.keyframe_points]
    k = sc.keys(holder, "location", 1)
    sc.put(holder, "location", 1, k)
    after = [tuple(k.co) + tuple(k.handle_left) + tuple(k.handle_right) + (k.handle_left_type, k.easing)
             for k in fc.keyframe_points]
    out["put"] = before == after and k.handle_left_type.tolist() == [4, 4, 4]

    # place on a frame: as frame_set(f); update; matrix_world = M; frame_set(keep)
    M = Matrix.Translation((1.0, 2.0, 3.0))
    S.frame_set(4)
    sc.place(child, M, frame=15)
    a = [tuple(child.location), S.frame_current]
    child.location = (0.0, 0.0, 0.0)
    S.frame_set(15); bpy.context.view_layer.update(); child.matrix_world = M; S.frame_set(4)
    out["place_frame"] = a == [tuple(child.location), S.frame_current]

    # key_insert as keyframe_insert
    sc.key_insert(child, "hide_render", 3)
    out["key_insert"] = child.animation_data.action.fcurves.find("hide_render") is not None

    # strips: make, key influence, keys, curve
    act = bpy.data.actions.new("walk")
    st = sc.make("strip", "s", owner=holder, action=act, start=10, track="T")
    st.use_animated_influence = True
    sc.key(st, "influence", 0, [10, 20], [0.0, 1.0], interp="LINEAR")
    out["strip"] = [holder.animation_data.nla_tracks[0].name, st.frame_start, sc.keys(st, "influence", 0).value.tolist(),
                    sc.curve(st, "influence", 0, [15]).tolist()]

    # node group, font-free mesh data, view
    ng = sc.make("node_group", "NG")
    ng2 = sc.make("node_group", "NG")
    out["node_group"] = [ng2.name, len([n for n in bpy.data.node_groups if n.name.startswith("NG")])]
    md = sc.make("mesh_data", "md", vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], loop_total=[3, 3],
                 loops=[0, 1, 2, 1, 3, 2], material_index=[0, 1], attributes={"tw": ("POINT", [0.1, 0.2, 0.3, 0.4])})
    out["mesh_data"] = [len(md.vertices), len(md.polygons), len(md.edges), [p.loop_start for p in md.polygons],
                        [round(d.value, 6) for d in md.attributes["tw"].data]]
    ob = sc.make("mesh", "mdo", coll, None, data=md)
    out["mesh_of_data"] = ob.data is md
    cam = sc.make("camera", "cam", coll)
    sc.key(cam, "location", 2, [1, 20], [5.0, 8.0], interp="LINEAR")
    pts = np.array([[0.1, 0.2, 0.0], [0.0, 0.0, 0.0]])
    v = sc.view(cam, [2, 18], pts)
    from mkmmd.blender import fisheye as FE
    ref = []
    for f, p in zip([2, 18], pts):
        S.frame_set(f)
        ref.append(tuple(FE.view(S, cam, p.tolist(), None)))
    out["view"] = np.array_equal(v, np.array(ref))
    # shape_key and attribute, read back through geometry
    bpy.ops.mesh.primitive_plane_add(size=2.0)
    pl = bpy.context.active_object
    base = np.array([tuple(v.co) for v in pl.data.vertices])
    kb = sc.shape_key(pl, "up", base + [0.0, 0.0, 0.1], slider_max=2.0)
    sc.attribute(pl, "tw", [1.0, 2.0, 3.0, 4.0])
    gg = sc.geometry(pl)
    out["shape_key"] = [list(pl.data.shape_keys.key_blocks.keys()), kb.slider_max, kb.value,
                        bool(np.array_equal(gg.shape_keys["up"], (base + [0.0, 0.0, 0.1]).astype(np.float32)))]
    out["attribute"] = [gg.attributes["tw"][0], gg.attributes["tw"][1].tolist()]
    # then="last" and scoped=False against the old walks' own calls
    from mkmmd.blender import scope as SCOPE
    A_ = sc.make("empty", "A_", coll)
    B_ = sc.make("empty", "B_", coll)
    sc.key(A_, "location", 0, [1, 30], [0.0, 3.0], interp="LINEAR")
    sc.key(B_, "location", 1, [1, 30], [0.0, 6.0], interp="LINEAR")
    S.frame_set(5)
    g1 = sc.sample(scn.Request().world(A_), [10, 20], then="last")
    new = [S.frame_current, tuple(B_.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation),
           tuple(B_.location)]
    S.frame_set(5)
    with SCOPE.only([A_]):
        for f in (10, 20):
            S.frame_set(f)
    old = [S.frame_current, tuple(B_.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.translation),
           tuple(B_.location)]
    out["then_last"] = [new == old, new[0]]
    S.frame_set(5)
    B_.select_set(True)
    g2 = sc.sample(scn.Request().world(A_), [10, 20], scoped=False)
    out["scoped_false"] = [B_.select_get(), S.frame_current,
                           bool(np.array_equal(g1.matrix_world(A_), g2.matrix_world(A_)))]
    S.frame_set(5)
    B_.select_set(True)
    sc.sample(scn.Request().world(A_), [10, 20])
    out["scoped_drops_selection"] = B_.select_get()

    # targets.point through sc.world: a use point riding an object, the camera
    import types
    from mkmmd.blender.build import targets as TG
    from mkmmd.blender.build.props import Prop
    S.frame_set(12)
    S.camera = cam
    ctx = types.SimpleNamespace(sc=sc, cast={}, props={"p": Prop("p", A_, {"use": {"look": [{"name": "u", "object": "B_"}]}})})
    out["targets_point"] = [tuple(TG.point(ctx, "p:u")) == tuple(B_.matrix_world.translation),
                            tuple(TG.point(ctx, "camera")) == tuple(cam.matrix_world.translation)]

    # key_many: as key calls in order; curve_many
    fcs = sc.key_many([(A_, "scale", c, [1, 9], [1.0, 1.0 + c], {"interp": "LINEAR"}) for c in range(3)] +
                      [(B_, "scale", 0, [2, 4], [1.0, 2.0])])
    out["key_many"] = [[f.data_path + str(f.array_index) for f in fcs],
                       [v.tolist() for v in sc.curve_many([(A_, "scale", 2, [5]), (B_, "scale", 0, [3])])]]

    # geometry's lazy fields: read on first access, the same values
    lg = sc.geometry(cube)
    out["lazy"] = ["weights" not in lg.__dict__, lg.group_names, "weights" in lg.__dict__,
                   bool(np.array_equal(lg.deform[1], g.deform[1]))]

    # a file part (part_dump.FILE_KINDS): built into its folder, its record returned
    import os, tempfile
    os.environ["MK_PARTS"] = tempfile.mkdtemp(dir=os.path.dirname(sys.argv[-1]))
    from mkmmd.blender import part_dump as PD
    def lut(folder, n):
        open(os.path.join(folder, "lut.bin"), "wb").write(bytes(range(n)))
        return {"n": n}
    if PD.FILE_KINDS:
        kind = sorted(PD.FILE_KINDS)[0]
        try:
            rec = sc.part(kind, "t1", lut, 4, table={"n": 4})
            out["file_part"] = [rec, sorted(os.listdir(os.path.join(os.environ["MK_PARTS"], f"{kind}_t1")))]
        except Exception as e:  # noqa: BLE001 - reported
            out["file_part"] = repr(e)

    em = sc.make("mesh_data", "edges", vertices=[[0, 0, 0], [1, 0, 0], [2, 0, 0]], edges=[[0, 1], [1, 2]],
                 attributes={"f": ("POINT", [[1, 0, 0], [0, 1, 0], [0, 0, 1]]), "w": ("POINT", [0.5, 0.25, 1.0])})
    out["edge_mesh"] = [len(em.vertices), [tuple(e.vertices) for e in em.edges], em.attributes["f"].data_type,
                        [tuple(d.vector) for d in em.attributes["f"].data][2], em.attributes["w"].data[1].value]
    with open(sys.argv[-1], "w") as fh:
        json.dump(out, fh, default=str)
''')


@pytest.mark.skipif(not os.environ.get("MK_BLENDER_BIN"), reason="set MK_BLENDER_BIN=/path/to/blender to run in Blender")
def test_the_verbs_do_what_the_blender_calls_they_replace_do(tmp_path):
    (tmp_path / "run.py").write_text(BLENDER_VERBS)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = tmp_path / "out.json"
    r = subprocess.run([os.environ["MK_BLENDER_BIN"], "-b", "--factory-startup", "--python", str(tmp_path / "run.py"),
                        "--", root, str(out)], capture_output=True, text=True)
    assert out.exists(), r.stdout[-3000:] + r.stderr[-3000:]
    got = json.loads(out.read_text())
    assert got["clear"] == [0, 0, 0]
    assert got["collection"]
    assert got["fractional_and_basis"]
    assert got["req_mesh"] and got["bounds"] and got["polys"] and got["geometry_cache"] and got["mesh_loops"]
    assert got["deform"][0] == [0, 1, 3]                     # vertex 0: g2; vertex 1: g2 then g1 (their own order)
    assert got["deform"][1][:3] == [1, 1, 0] and got["deform"][4] == ["g1", "g2"]
    assert got["put"]
    assert got["place_frame"]
    assert got["key_insert"]
    assert got["strip"][0] == "T" and got["strip"][1] == 10.0 and got["strip"][2] == [0.0, 1.0]
    assert got["strip"][3] == [pytest.approx(0.5)]
    assert got["node_group"] == ["NG", 1]
    assert got["mesh_data"][:4] == [4, 2, 5, [0, 3]] and got["mesh_data"][4] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert got["mesh_of_data"]
    assert got["view"]
    assert got["shape_key"] == [["Basis", "up"], 2.0, 0.0, True]
    assert got["attribute"] == ["POINT", [1.0, 2.0, 3.0, 4.0]]
    assert got["then_last"] == [True, 20]
    assert got["scoped_false"] == [True, 5, True] and got["scoped_drops_selection"] is False
    assert got["targets_point"] == [True, True]
    assert got["key_many"][0] == ["scale0", "scale1", "scale2", "scale0"]
    assert got["key_many"][1] == [[pytest.approx(2.0)], [pytest.approx(1.5)]]
    assert got["lazy"] == [True, ["g1", "g2"], True, True]
    assert isinstance(got["file_part"], list), got["file_part"]
    assert got["file_part"][0] == {"n": 4} and "lut.bin" in got["file_part"][1]
    assert got["edge_mesh"] == [3, [[0, 1], [1, 2]], "FLOAT_VECTOR", [0.0, 0.0, 1.0], 0.25]
