"""The native backend of the scene interface (mkmmd.native.scn_native): each verb on the small scene, `sample` on the
evaluator's little scenes against Blender's truth dumps, and (when the bed is on disk) the yarn stage run with no
Blender against Blender's scene after it. No Blender."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from mkmmd import scn
from mkmmd.native import rig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "mkr" / "mkr-rig" / "tests" / "data"
SMALL = DATA / "scene" / "small"
BED = Path.home() / "mk-scratch" / "native" / "bed" / "bed_a"
PARTS = Path.home() / "mk-scratch" / "native" / "parts" / "out" / "parts"
TOL = 2e-5

if not rig.library_path().is_file():
    pytest.skip(f"mkr-rig's library is not built ({rig.library_path()})", allow_module_level=True)

from mkmmd.native.scn_native import Scene  # noqa: E402


@pytest.fixture
def sc():
    return Scene.read(SMALL)


def test_collections_and_frame(sc):
    assert "Rig" in sc.objects and sc.objects["Rig"].type == "ARMATURE"
    assert sc.frame_current == 1
    assert isinstance(sc.fps, float)
    assert list(sc.objects.keys()) == sorted(sc.objects.keys(), key=str.lower)


def test_sample_shapes_and_dtypes(sc):
    with pytest.raises(Exception, match="easing"):             # the small scene's rig is keyed with a Back easing
        sc.sample(scn.Request().world("Rig"), [1])
    sc = Scene.read(DATA / "eval" / "scaled_bone_parent" / "scene")
    req = scn.Request().world("Prop").bones("Rig", None, matrix=True, head=True, tail=True).hidden("Prop")
    got = sc.sample(req, [1, 5, 2.5])
    assert got.matrix_world("Prop").shape == (3, 4, 4) and got.matrix_world("Prop").dtype == np.float32
    b = got.bones("Rig")
    n = len(sc.objects["Rig"].pose.bones)
    assert b.matrix.shape == (3, n, 4, 4) and b.head.dtype == np.float32
    np.testing.assert_array_equal(b.head, b.matrix[:, :, :3, 3])
    L = np.array([sc.objects["Rig"].data.bones[x].length for x in b.names])
    np.testing.assert_allclose(np.linalg.norm(b.tail - b.head, axis=2), np.broadcast_to(L, (3, n)) *
                               np.linalg.norm(b.matrix[:, :, :3, 1], axis=2), atol=1e-6)
    assert got.hide_render("Prop").dtype == bool
    assert sc.frame_current == 1                           # back where it was
    with pytest.raises(KeyError):
        sc.sample(scn.Request().world("Nobody"), [1])


def test_key_keys_curve_and_sample(sc):
    e = sc.make("empty", "Probe", None)
    fc = sc.key(e, "location", 2, [10.0, 1.0, 20.0], [3.0, 1.0, 5.0], interp="LINEAR")
    k = sc.keys(e, "location", 2)
    np.testing.assert_array_equal(k.frame, [1, 10, 20])           # sorted as FCurve.update sorts
    np.testing.assert_array_equal(k.value, [1, 3, 5])
    assert e.animation_data.action.name == "Probe_act" and fc.data_path == "location"
    np.testing.assert_allclose(sc.curve(e, "location", 2, [0, 5.5, 15, 30]), [1, 2, 4, 5])
    got = sc.sample(scn.Request().world(e), [1, 15])            # the written key reaches the evaluator
    np.testing.assert_allclose(got.matrix_world(e)[:, 2, 3], [1, 4], atol=1e-6)
    # merge: keys inside the new range replaced, the others kept
    sc.key(e, "location", 2, [9.0, 12.0], [7.0, 8.0], interp="CONSTANT", replace=False)
    k = sc.keys(e, "location", 2)
    np.testing.assert_array_equal(k.frame, [1, 9, 12, 20])
    assert sc.keys(e, "location", 0) is None and sc.curve(e, "location", 0, [1]) is None
    # a second action of the same base name takes Blender's unique name
    assert sc.make("action", "Probe_act").name == "Probe_act.001"

def test_first_keys_on_an_object_sampled_before_move_it():
    """An object with no animation when the evaluator was built (sampled, its matrix read), keyed after: the next walk
    turns it, and the matrix a walk leaves on its last frame is the evaluator's (a stage spinning a root it read
    before, then reading the armature's world on the frame its walk ended on)."""
    sc = Scene.read(DATA / "eval" / "scaled_bone_parent" / "scene")
    e = sc.make("empty", "Spun", None)
    sc.sample(scn.Request().world(e), [1, 5])
    sc.world(e)
    sc.key(e, "rotation_euler", 2, [1.0, 11.0], [0.0, 2 * math.pi], interp="LINEAR")
    W = sc.sample(scn.Request().world(e), [6, 11], then="last").matrix_world(e)
    np.testing.assert_allclose(W[0, :2, :2], [[-1, 0], [0, -1]], atol=1e-6)   # half way round
    assert W[1, 0, 1] == np.float32(-1.7484555e-07)   # Blender's world of a root turned by float32 2*pi (recorded)
    np.testing.assert_array_equal(np.asarray(sc.world(e), np.float32), W[1])


def test_first_keys_on_an_object_sampled_before_reach_its_basis():
    """A basis read of an object keyed for the first time after the evaluator was built: the keyed channels."""
    sc = Scene.read(DATA / "eval" / "scaled_bone_parent" / "scene")
    e = sc.make("empty", "Moved", None)
    sc.sample(scn.Request().basis(e), [1])
    sc.key(e, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    B = sc.sample(scn.Request().basis(e), [6, 11]).matrix_basis(e)
    np.testing.assert_allclose(B[:, 0, 3], [5.0, 10.0])



def test_settle_writes_animated_values(sc):
    """What Blender's frame change leaves in the stored data: the animated values of the frame left on."""
    e = sc.make("empty", "Mover", None)
    sc.key(e, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.goto(6)
    sc.stand()                                                  # what a stored read (save, world, a hook) does
    assert e.location[0] == pytest.approx(5.0)
    rec = e._rec
    assert rec["matrix_world"][3] == pytest.approx(5.0)
    e.location = (9.0, 0.0, 0.0)
    sc.sample(scn.Request().world(e), [1, 11])                  # a frame change back to 6: the keys win again
    sc.stand()
    assert e.location[0] == pytest.approx(5.0)


def test_world_and_place(sc):
    e = sc.make("empty", "Placed", None, sc.objects["Dancer"])
    M = xf_matrix(0.3, (0.5, -1.0, 2.0))
    sc.place(e, M)
    np.testing.assert_allclose(np.array(sc.world(e)), M, atol=1e-5)


@pytest.mark.parametrize("name", ["Prop", "Rel", "SideProp", "PropChild"])
def test_place_bone_children_as_blender(name):
    """`place` with Blender's world matrix of a bone's (or a bone child's) child gives back its stored channels."""
    d = DATA / "eval" / "scaled_bone_parent"
    t, arr = _truth(d / "truth")
    sc = Scene.read(d / "scene")
    names = t["objects"]["names"]
    frames = arr(t["frames"])
    W = arr(t["objects"]["matrix_world"]).reshape(len(frames), len(names), 4, 4)
    ob = sc.objects[name]
    want = list(ob.location), list(ob.rotation_euler), list(ob.scale)
    sc.goto(int(frames[0]))
    sc.place(ob, W[0, names.index(name)])
    np.testing.assert_allclose(list(ob.location), want[0], atol=1e-5)
    np.testing.assert_allclose(list(ob.rotation_euler), want[1], atol=1e-5)
    np.testing.assert_allclose(list(ob.scale), want[2], atol=1e-5)


def xf_matrix(angle, t):
    M = np.eye(4)
    c, s = math.cos(angle), math.sin(angle)
    M[:2, :2] = [[c, -s], [s, c]]
    M[:3, 3] = t
    return M


def test_make_remove_and_mesh(sc):
    from mkmmd.core import shell
    coll = sc.make("collection", "Things")
    assert sc.make("collection", "Things") is coll and "Things" in [c.name for c in sc.scene.collection.children]
    mat = sc.make("material", "Red", color="#ff0000", rough=0.9)
    assert sc.make("material", "Red", color="#00ff00") is mat and "Red" in sc.materials
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 1]], float)
    m = shell.Mesh(V, np.array([[0, 1, 2, 3]]), np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]),
                   np.zeros(1, int), np.zeros(4, int))
    o = sc.make("mesh", "Tent", coll, None, mesh=m, materials=lambda i: mat, location=(0, 0, 2))
    assert o.data.name == "Tent" and o in list(coll.objects)
    me = sc.mesh(o)
    np.testing.assert_allclose(me.world()[:, 2], V[:, 2] + 2)
    assert me.triangles.shape == (6, 3) and me.polygon.tolist() == [0, 0, 1, 2, 3, 4]
    g = sc.geometry(o)
    assert g.loop_total.tolist() == [4, 3, 3, 3, 3] and g.materials == ["Red"]
    o2 = sc.make("mesh", "Tent", coll, None, mesh=m, materials=lambda i: mat)     # rebuilt: the old one gone
    assert o2.data.name == "Tent" and len([x for x in sc.objects if x.name.startswith("Tent")]) == 1
    cu = sc.make("curve", "Wire2", coll, o2, splines=[("POLY", np.c_[np.zeros((3, 2)), np.arange(3), np.ones(3)])],
                 materials=[mat])
    assert cu.parent is o2 and len(cu.data.splines[0].points) == 3
    mk = sc.make("marker", "m1", frame=12, camera=sc.objects["Cam"])
    assert mk.frame == 12 and mk.camera.name == "Cam"
    sc.remove(cu)
    assert "Wire2" not in sc.objects and "Wire2" not in sc.curves
    sc.remove("NotThere")


def test_drive(sc):
    e = sc.make("empty", "Driven", None)
    fc = sc.drive(e, "location", 1, "SCRIPTED", "v * 2", [("v", sc.objects["Dancer"], "location.z")])
    d = fc.driver
    assert d.type == "SCRIPTED" and d.expression == "v * 2" and d.variables[0].targets[0].id.name == "Dancer"


def test_save_round_trip(sc, tmp_path):
    e = sc.make("empty", "Saved", None)
    sc.key(e, "location", 0, [1.0, 2.0], [0.5, 0.25], interp="LINEAR")
    sc.save(tmp_path / "out")
    again = Scene.read(tmp_path / "out")
    k = again.keys(again.objects["Saved"], "location", 0)
    np.testing.assert_array_equal(k.value, [0.5, 0.25])


# ----------------------------------------------------------------------------- the evaluator's cases, through sample
def _truth(d):
    t = json.loads((d / "truth.json").read_text())

    def arr(spec):
        return np.fromfile(d / spec["file"], dtype="<f4").reshape(spec["shape"]).astype(np.float64)
    return t, arr


def _eval_cases():
    p = DATA / "eval"
    return sorted(x.name for x in p.iterdir() if (x / "scene" / "scene.json").is_file()) if p.is_dir() else []


@pytest.mark.parametrize("case", _eval_cases())
def test_sample_against_blender(case):
    d = DATA / "eval" / case
    t, arr = _truth(d / "truth")
    sc = Scene.read(d / "scene")
    frames = arr(t["frames"])
    names = t["objects"]["names"]
    W = arr(t["objects"]["matrix_world"]).reshape(len(frames), len(names), 4, 4)
    rs = sc.sync.scene()
    probe = rs.sampler(objects=names, armatures={a["name"]: a["bones"] for a in t["armatures"]})
    ik = dict(zip(names, probe.outputs[0]["ik"]))
    # an armature outside the depsgraph keeps a saved pose the scene file lacks: `sample` refuses it, left out
    held = {u.split("'")[1] for u in probe.unsupported if u.startswith("armature '")}
    if held:
        with pytest.raises(Exception, match="outside the depsgraph"):
            sc.sample(scn.Request().world(sorted(held)[0]), frames)
    req = scn.Request()
    for n in names:
        if n not in held:
            req.world(n).hidden(n)
    for a in t["armatures"]:
        if a["name"] not in held:
            req.bones(a["name"], a["bones"], matrix=True)
    users = {k.name: k.user.name for k in sc.shape_keys}
    for k in t["shape_keys"]:
        ob = next(o for o in sc.objects if o.type == "MESH" and o.data.name == users[k["name"]])
        req.shapes(ob)
    got = sc.sample(req, frames)
    for i, n in enumerate(names):
        if not ik[n] and n not in held:
            np.testing.assert_allclose(got.matrix_world(n), W[:, i], atol=TOL, err_msg=f"{case} {n}")
    hr = arr(t["objects"]["hide_render"])
    for i, n in enumerate(names):
        if n not in held:
            assert np.array_equal(got.hide_render(n), hr[:, i] != 0), n
    for a in t["armatures"]:
        if a["name"] in held:
            continue
        want = arr(a).reshape(len(frames), len(a["bones"]), 4, 4)
        bik = np.array(next(o["ik"] for o in probe.outputs if o.get("name") == a["name"]), bool)
        np.testing.assert_allclose(got.bones(a["name"]).matrix[:, ~bik], want[:, ~bik], atol=TOL)
    for k in t["shape_keys"]:
        ob = next(o for o in sc.objects if o.type == "MESH" and o.data.name == users[k["name"]])
        np.testing.assert_allclose(got.shapes(ob).value, arr(k), atol=TOL)


# ----------------------------------------------------------------------------- the pilot stage with no Blender
@pytest.mark.skipif(not (BED / "golden" / "dumps" / "20_wire" / "scene.json").is_file() or not PARTS.is_dir(),
                    reason="needs ~/mk-scratch/native/bed/bed_a (golden dumps 20_wire, 21_yarn) and the parts")
def test_yarn_without_blender(tmp_path):
    from mkmmd.native import build as B
    dumps = BED / "golden" / "dumps"
    sc = Scene.read(dumps / "20_wire")
    ctx = B.context(BED / "proj", sc, PARTS)
    report, failed = B.run(ctx, ["yarn"], raise_failure=True)
    assert failed is None and "red" in report["yarn"]
    sc.save(tmp_path / "out")
    a = Scene.read(tmp_path / "out")
    g = Scene.read(dumps / "21_yarn")
    for act in [x for x in g.actions if x.name.startswith("red_")]:
        mine = a.actions[act.name]
        assert {(f.data_path, f.array_index) for f in mine.fcurves} == {(f.data_path, f.array_index) for f in act.fcurves}
        for f in act.fcurves:
            kg = _keys(f)
            km = _keys(mine.fcurves.find(f.data_path, index=f.array_index))
            np.testing.assert_array_equal(km[0], kg[0])
            np.testing.assert_array_equal(km[2], kg[2])
            # the ball's rolled rotation integrates the evaluator's last-bit differences: 1.6e-5 (notes/native.md)
            tol = 2e-5 if f.data_path == "rotation_quaternion" else 1e-6
            np.testing.assert_allclose(km[1], kg[1], atol=tol, err_msg=f"{act.name} {f.data_path}[{f.array_index}]")
    for n in ("red", "red_thread", "red_ball", "red_bow"):
        assert a.objects[n].parent is None or a.objects[n].parent.name == g.objects[n].parent.name
    # the frame change's write-back: a marionette thread's keyed point where Blender left it
    np.testing.assert_allclose(list(a.objects["strings_snip_back"].location),
                               list(g.objects["strings_snip_back"].location), atol=1e-6)
    # made materials: their lit records Blender's capture (the golden bake's), no settings in the scene file
    lit = json.loads((tmp_path / "out" / "handover" / "materials.json").read_text())
    gold = json.loads((BED / "golden" / "bake" / "bake.json").read_text())["lit"]["materials"]
    for n in ("red_yarn", "red_wind"):
        assert lit[n] == gold[n], n
    doc = json.loads((tmp_path / "out" / "scene.json").read_text())
    assert {k for r in doc["materials"] if r["name"] == "red_yarn" for k in r} == \
        {"name", "use_nodes", "custom", "custom_ranges", "custom_defaults"}


def _keys(fc):
    n = len(fc.keyframe_points)
    co = np.empty(2 * n)
    ip = np.empty(n, np.uint8)
    fc.keyframe_points.foreach_get("co", co)
    fc.keyframe_points.foreach_get("interpolation", ip)
    return co[0::2], co[1::2], ip



# ----------------------------------------------------------------------------- incremental sync, lazy write-back
def test_keys_only_change_is_handed_over_without_reopening():
    sc = Scene.read(DATA / "eval" / "scaled_bone_parent" / "scene")
    rig_ob = sc.objects["Rig"]
    req = scn.Request().world("Prop")
    before = sc.sample(req, [1, 10]).matrix_world("Prop")
    act = rig_ob.animation_data.action
    fc = next(f for f in act.fcurves if f.data_path.endswith("rotation_quaternion") and f.array_index == 1)
    k = sc.keys(rig_ob, fc.data_path, 1)
    opens = sc.sync.times["opens"]
    sc.key(rig_ob, fc.data_path, 1, k.frame, k.value + 0.2, interp="LINEAR")
    after = sc.sample(req, [1, 10]).matrix_world("Prop")
    assert sc.sync.times["opens"] == opens and sc.sync.times["key_updates"] >= 1
    assert np.abs(after - before).max() > 1e-3                 # the new keys reached the evaluator
    sc.key(rig_ob, fc.data_path, 1, k.frame, k.value, interp=scn.INTERP_NAMES[int(k.interpolation[0])])
    np.testing.assert_allclose(sc.sample(req, [1, 10]).matrix_world("Prop"), before, atol=1e-6)


def test_write_back_is_lazy():
    sc = Scene.read(SMALL)
    e = sc.make("empty", "Lazy", None)
    sc.key(e, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.goto(6)
    sc.sample(scn.Request().world(e), [1, 11])
    assert sc.sync.counts["pays"] == 0                           # sampling and keying never pay it
    assert e.location[0] == pytest.approx(5.0)                   # a stored read does
    assert sc.sync.counts["pays"] >= 1


def test_bezier_keys_written_here_have_blenders_handles():
    sc = Scene.read(SMALL)
    e = sc.make("empty", "Bez", None)
    fr, va = np.array([1.0, 8.0, 20.0, 30.0]), np.array([0.0, 2.0, -1.0, 0.5])
    sc.key(e, "location", 2, fr, va, interp="BEZIER")
    k = sc.keys(e, "location", 2)
    h = rig.recalc_handles(fr, va, "AUTO_CLAMPED", "AUTO_CLAMPED")
    np.testing.assert_allclose(np.c_[k.handle_left, k.handle_right], h, atol=1e-5)
    at = np.linspace(0, 32, 65)
    want = rig.curve_eval(fr, va, "BEZIER", at, handles=h)
    np.testing.assert_allclose(sc.curve(e, "location", 2, at), want, atol=1e-5)
    got = sc.sample(scn.Request().world(e), np.arange(1, 31)).matrix_world(e)[:, 2, 3]
    np.testing.assert_allclose(got, rig.curve_eval(fr, va, "BEZIER", np.arange(1, 31), handles=h), atol=1e-5)


def test_part_merged_with_its_return_value(tmp_path):
    import importlib.util
    from mkmmd.native import parts as P
    spec = importlib.util.spec_from_file_location("tnp", ROOT / "tests" / "test_native_parts.py")
    tnp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tnp)
    sc = Scene.read(SMALL, parts_dir=tmp_path)
    folder = tnp.make_part(tmp_path / "prop_root", 2.0)
    frag = P.Scene.read(folder / "scene")
    model = {r["name"]: r for r in sc.m._doc["objects"]}["Dancer"]   # an object record of the scene file's form
    for r in frag.doc["objects"]:
        for k, v in model.items():
            r.setdefault(k, v)
    frag.doc["shape_keys"] = []                                 # the test fragment's shape keys are not complete
    frag.doc["materials"] = [dict(sc.m._doc["materials"][0], name=n) for n in frag.doc["materials"]]   # records
    frag.doc["meshes"][0]["shape_keys"] = None
    frag.doc["anim"] = [a for a in frag.doc["anim"] if a["owner"]["collection"] != "shape_keys"]
    for a in frag.doc["anim"]:
        for k, v in sc.m._doc["anim"][0].items():
            a.setdefault(k, v)
    for r in frag.doc["fcurves"]:
        for k, v in sc.m._doc["fcurves"][0].items():
            r.setdefault(k, v)
    frag.write(tmp_path / "frag")                               # (not over the files it maps)
    del frag
    import shutil
    shutil.rmtree(folder / "scene")
    (tmp_path / "frag").rename(folder / "scene")
    meta = json.loads((folder / "part.json").read_text())
    s = sc.scene
    clock = {"frame_start": s.frame_start, "frame_end": s.frame_end, "fps": s.render.fps,
             "fps_base": s.render.fps_base, "frame0": None, "frame": sc.frame_current}
    table = {"name": "root", "card": "library:x"}
    meta.update(code_reach=[], versions={}, key=P.key("prop", table, P.code_of([], None, {}), (), None, clock, {}),
                returns={"$tuple": [{"$id": ["objects", "root"]}, {"card": 1}]})
    (folder / "part.json").write_text(json.dumps(meta))
    props = sc.make("collection", "Props")
    held = sc.objects["Dancer"]
    root, card = sc.part("prop", "root", "x:y", table=table)
    assert root is sc.objects["root"] and card == {"card": 1}
    assert sc.objects["x"].parent is root and "root" in [o.name for o in props.objects]
    assert held is sc.objects["Dancer"]                          # handles held across the merge stay valid
    got = sc.sample(scn.Request().world("root"), [1, 10]).matrix_world("root")   # (x: the fragment's constraint is not complete)
    assert got.shape == (2, 4, 4)
    with pytest.raises(AttributeError, match="stale"):
        sc.part("prop", "root", "x:y", table=dict(table, card="library:z"))

    class Maker:                                                # the build's part maker (Blender), faked
        calls = []

        def make(self, kind, name, build, args, kw, table, files, palette, makers, folder, sc):
            self.calls.append((kind, name, folder))
            new = dict(meta, key=P.key(kind, table, P.code_of([], None, {}), (), None, clock, {}))
            (Path(folder) / "part.json").write_text(json.dumps(new))
            return new

    sc2 = Scene.read(SMALL, parts_dir=tmp_path)
    sc2.ctx = type("Ctx", (), {"part_maker": Maker()})()
    sc2.make("collection", "Props")
    root2, _ = sc2.part("prop", "root", "x:y", table=dict(table, card="library:z"))
    assert Maker.calls == [("prop", "root", str(folder))] and root2 is sc2.objects["root"]

    # the breathe probe (the other palette): a part stale in the shared folder is made in `<kind>_<name>~breathe`,
    # the shared one left as the build made it; a fresh shared one is used as is
    class ProbeMaker(Maker):
        def make(self, kind, name, build, args, kw, table, files, palette, makers, folder, sc):
            import shutil
            shutil.copytree(str(folder)[: -len("~breathe")], folder)
            return super().make(kind, name, build, args, kw, table, files, palette, makers, folder, sc)

    shared = (folder / "part.json").read_text()
    sc3 = Scene.read(SMALL, parts_dir=tmp_path)
    sc3.ctx = type("Ctx", (), {"part_maker": ProbeMaker(), "probe": "probe"})()
    sc3.make("collection", "Props")
    Maker.calls.clear()
    sc3.part("prop", "root", "x:y", table=dict(table, card="library:probe"))
    assert Maker.calls == [("prop", "root", str(folder) + "~breathe")] and (folder / "part.json").read_text() == shared
    sc4 = Scene.read(SMALL, parts_dir=tmp_path)
    sc4.ctx = type("Ctx", (), {"part_maker": ProbeMaker(), "probe": "probe"})()
    sc4.make("collection", "Props")
    Maker.calls.clear()
    sc4.part("prop", "root", "x:y", table=dict(table, card="library:z"))     # fresh in the shared folder
    assert Maker.calls == []


def test_keys_written_after_a_frame_change_wait_for_the_next():
    """Blender's order: the frame change wrote the stored values; keys written after it do not reach them."""
    sc = Scene.read(SMALL)
    e = sc.make("empty", "Late", None)
    sc.key(e, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.goto(6)
    sc.key(e, "location", 0, [1.0, 11.0], [0.0, 100.0], interp="LINEAR")
    assert e.location[0] == pytest.approx(5.0)
    sc.goto(6)
    assert e.location[0] == pytest.approx(50.0)


def test_clear_bounds_and_sampled_mesh():
    from mkmmd.core import shell
    sc = Scene.read(SMALL)
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 2, 3]], float)
    o = sc.make("mesh", "Quad", None, None, mesh=shell.Mesh(V, np.array([[0, 1, 2, 3]])), materials=None)
    got = sc.sample(scn.Request().mesh(o), [1, 4])
    assert got.mesh(o).shape == (2, 4, 3) and got.mesh(o).dtype == np.float32
    box = sc.bounds(o)
    np.testing.assert_array_equal(box[0], [0, 0, 0]) and np.testing.assert_array_equal(box[6], [1, 2, 3])
    sc.clear()
    assert len(sc.objects) == 0 and len(sc.collections) == 0 and len(sc.meshes) == 0
    sc.make("empty", "Again", None)


def test_then_last_writes_back_only_the_walks_objects():
    """A walk that ended inside Blender's scope.only on its last frame: only what it evaluated took that frame."""
    sc = Scene.read(SMALL)
    a = sc.make("empty", "Walked", None)
    b = sc.make("empty", "Aside", None)
    for e in (a, b):
        sc.key(e, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.goto(2)
    got = sc.sample(scn.Request().world(a), [3, 9], then="last")
    assert got.frames.tolist() == [3, 9] and sc.frame_current == 9
    assert a.location[0] == pytest.approx(8.0) and b.location[0] == pytest.approx(1.0)



def test_then_last_puts_back_what_depends_on_a_changed_object_unanimated():
    """An object changed since the last frame change (keys written) is evaluated where the scene stands when a walk
    begins (Blender's backend updates the view layer first); leaving Blender's scope.only, an object depending on it
    that the scope hid is put back with its matrices of the walk's last frame, but its own keyed values stay those
    of the frame change before (bed_a sim: an armature's mesh keeps its keyed hide_render)."""
    sc = Scene.read(SMALL)
    a = sc.make("empty", "Walked", None)
    p = sc.make("empty", "Keyed", None)
    c = sc.make("empty", "Child", None, p)
    sc.key(p, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.key(c, "hide_render", 0, [1.0, 5.0], [1.0, 0.0], interp="CONSTANT")
    sc.goto(2)
    sc.sample(scn.Request().world(a), [3, 9], then="last")
    sc.key(p, "location", 0, [1.0, 11.0], [0.0, 100.0], interp="LINEAR")
    sc.sample(scn.Request().world(a), [3, 9], then="last")
    assert p.location[0] == pytest.approx(80.0)
    assert c.hide_render is True
    assert sc.world(c)[0][3] == pytest.approx(80.0)


def test_sample_updates_the_view_layer_before_it_walks():
    """Blender's backend updates the view layer before a walk: an object outside it whose keys were written since
    the last frame change is evaluated on the frame the scene stands on and keeps that after the walk, not the
    walk's last frame's (recorded through Blender 4.2's own verbs: 80, not 40)."""
    sc = Scene.read(SMALL)
    a, p, q = (sc.make("empty", n, None) for n in ("Walked", "Keyed", "Before"))
    for e in (a, p, q):
        sc.key(e, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.goto(2)
    sc.sample(scn.Request().world(a), [3, 9], then="last")
    assert p.location[0] == pytest.approx(1.0) and q.location[0] == pytest.approx(1.0)
    sc.key(p, "location", 0, [1.0, 11.0], [0.0, 100.0], interp="LINEAR")
    sc.sample(scn.Request().world(a), [3, 5], then="last")
    assert sc.frame_current == 5
    assert p.location[0] == pytest.approx(80.0) and q.location[0] == pytest.approx(1.0)


def test_a_keyed_hidden_object_a_shown_one_needs_is_evaluated():
    """Blender evaluates an object its keyed hide_viewport hides on the frame when a shown object needs it (here as
    its parent): it takes its own parent's move at an update; a hidden one nothing shown reads keeps its stored
    matrix (recorded through Blender 4.2's own verbs)."""
    sc = Scene.read(SMALL)
    root = sc.make("empty", "Root", None)
    a = sc.make("empty", "HiddenNeeded", None, root)
    kid = sc.make("empty", "ShownKid", None, a)
    b = sc.make("empty", "HiddenAlone", None, root)
    a.location, kid.location, b.location = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 0.0, 0.0]
    for o in (a, b):
        o.hide_viewport = True
        sc.key(o, "hide_viewport", 0, [1.0, 10.0], [1.0, 1.0], interp="CONSTANT")
    sc.goto(5)
    root.location = [0.0, -0.5, 0.0]
    sc.update()
    assert [sc.world(a)[i][3] for i in range(3)] == pytest.approx([1.0, -0.5, 0.0])
    assert [sc.world(kid)[i][3] for i in range(3)] == pytest.approx([1.0, 0.5, 0.0])
    assert [sc.world(b)[i][3] for i in range(3)] == [0.0, 0.0, 0.0]


def test_put_back_objects_follow_what_the_exit_evaluated():
    """Leaving Blender's scope.only, what it put back is evaluated from its stored channels and what the exit
    evaluated: the child of an object the scene camera reads takes the walk's last frame; a keyed object put back
    keeps its stored turn and its child follows that; the next frame change animates both (recorded through
    Blender 4.2's own verbs)."""
    sc = Scene.read(SMALL)
    w, t, r = sc.make("empty", "Walked", None), sc.make("empty", "Target", None), sc.make("empty", "Turned", None)
    e = sc.make("empty", "TargetChild", None, t)
    k = sc.make("empty", "KeyedTurn", None, r)
    b = sc.make("empty", "KeyedTurnChild", None, k)
    e.location, b.location = [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]
    cam = sc.make("camera", "Cam", None)
    sc.scene.camera = cam
    cam.constraints.new("COPY_LOCATION").target = t
    cam.constraints.new("COPY_ROTATION").target = r
    for o in (w, t):
        sc.key(o, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.key(k, "rotation_euler", 2, [1.0, 11.0], [0.0, 1.0], interp="LINEAR")
    sc.goto(2)
    sc.sample(scn.Request().world(w), [3, 9], then="last")
    assert sc.world(e)[0][3] == pytest.approx(8.0)
    assert k.rotation_euler[2] == pytest.approx(0.1)
    assert sc.world(b)[1][3] == pytest.approx(0.0998334, abs=1e-6)
    sc.goto(9)
    assert k.rotation_euler[2] == pytest.approx(0.8)
    assert sc.world(b)[1][3] == pytest.approx(0.7173561, abs=1e-6)


def test_update_animates_what_was_keyed_not_what_depends_on_it():
    """`update` after keys written: the keyed object is evaluated where the scene stands; its child follows its
    matrix but keeps its own keyed hide_render (recorded through Blender 4.2's own verbs)."""
    sc = Scene.read(SMALL)
    a, p = sc.make("empty", "Walked", None), sc.make("empty", "Keyed", None)
    c = sc.make("empty", "Child", None, p)
    sc.key(p, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.key(c, "hide_render", 0, [1.0, 5.0], [1.0, 0.0], interp="CONSTANT")
    sc.goto(2)
    sc.sample(scn.Request().world(a), [3, 9], then="last")
    sc.key(p, "location", 0, [1.0, 11.0], [0.0, 1000.0], interp="LINEAR")
    sc.update()
    assert p.location[0] == pytest.approx(800.0)
    assert c.hide_render is True
    assert sc.world(c)[0][3] == pytest.approx(800.0)


def test_a_keyed_hide_object_put_back_is_not_animated_again_when_read_back(tmp_path):
    """Leaving Blender's scope.only, an object it hid is put back shown (hide_viewport False) though its key hides
    it on that frame, and an update does not animate it again; a scene file read back holding that state is not
    taken for keys written after Blender's last evaluation (recorded through Blender 4.2's own verbs)."""
    sc = Scene.read(SMALL)
    a, k = sc.make("empty", "Walked", None), sc.make("empty", "KeyedHide", None)
    for o in (a, k):
        sc.key(o, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    sc.key(k, "hide_viewport", 0, [1.0, 6.0], [0.0, 1.0], interp="CONSTANT")
    sc.goto(3)
    sc.sample(scn.Request().world(a), [6, 8], then="last")
    sc.save(str(tmp_path / "x"))
    sc = Scene.read(tmp_path / "x")
    k = sc.objects["KeyedHide"]
    sc.update()
    assert k.hide_viewport is False
    assert k.location[0] == pytest.approx(7.0) and sc.world(k)[0][3] == pytest.approx(7.0)


def _saved_box(path, name):
    ob = next(o for o in json.loads((path / "scene.json").read_text())["objects"] if o["name"] == name)
    return np.asarray(ob["props"]["bound_box"], np.float32).reshape(8, 3)


def test_put_back_mesh_keeps_the_box_of_its_stored_shape_key_values(tmp_path):
    """Leaving Blender's scope.only, a mesh put back with matrices and bounds only (its parent walked) is not
    animated again: its saved box is that of its stored shape key values (the frame change before the walk), not
    the walk's last frame's (bed_a sim: a prop's keyed strings)."""
    from mkmmd.core import shell
    sc = Scene.read(SMALL)
    a = sc.make("empty", "Walked", None)
    sc.key(a, "location", 0, [1.0, 11.0], [0.0, 10.0], interp="LINEAR")
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    o = sc.make("mesh", "Card", None, a, mesh=shell.Mesh(V, np.array([[0, 1, 2, 3]])), materials=None)
    sc.shape_key(o, "lift", V + [0, 0, 1.0])
    sc.key(o.data.shape_keys, 'key_blocks["lift"].value', 0, [1.0, 11.0], [0.0, 1.0], interp="LINEAR")
    sc.goto(3)
    sc.sample(scn.Request().world(a), [3, 9], then="last")
    sc.save(tmp_path / "out")
    assert sc.world(o)[0][3] == pytest.approx(8.0)
    assert o.data.shape_keys.key_blocks["lift"].value == pytest.approx(0.2)
    box = _saved_box(tmp_path / "out", "Card")
    assert box[:, 2].max() == pytest.approx(0.2)


def test_curve_box_after_a_removed_modifier_is_its_stored_points(tmp_path):
    """Blender frees an object's evaluated geometry when one of its modifiers is removed: until a frame change
    evaluates it again, a curve's saved box is its stored control points, each widened by its radius, points
    written after the removal included (bed_a sim: a cable whose hook gives way to keyed points)."""
    sc = Scene.read(SMALL)
    t = sc.make("empty", "Target", None)
    cv = sc.make("curve", "Cord", None, splines=[("NURBS", [[0, 0, 0, 1], [1, 0.5, 0, 1], [2, 1, 0, 1], [3, 1.5, 0, 1]])])
    cv.data.dimensions, cv.data.bevel_depth = "3D", 0.01
    md = cv.modifiers.new("h", "HOOK")
    md.object = t
    sc.goto(2)
    cv.modifiers.remove(md)
    sp = cv.data.splines[0]
    sp.points[3].co = (3, 1.5, 0, 7)
    for i, p in enumerate(sp.points):
        p.radius = 0.5 + i
    sc.save(tmp_path / "out")
    box = _saved_box(tmp_path / "out", "Cord")
    np.testing.assert_array_equal(box[0], [-0.5, -2.0, -3.5])
    np.testing.assert_array_equal(box[6], [6.5, 5.0, 3.5])


def test_key_insert_as_keyframe_insert():
    sc = Scene.read(SMALL)
    e = sc.make("empty", "Ins", None)
    e.hide_render = True
    sc.key_insert(e, "hide_render", 5)
    e.hide_render = False
    sc.key_insert(e, "hide_render", 9)
    sc.key_insert(e, "hide_render", 5)                         # a key there takes the value
    act = e.animation_data.action
    assert act.name == "InsAction"
    k = sc.keys(e, "hide_render", 0)
    np.testing.assert_array_equal(k.frame, [5, 9]) and np.testing.assert_array_equal(k.value, [0, 0])
    assert int(k.interpolation[0]) == scn.INTERP["BEZIER"]
    e.location = (1.0, 2.0, 3.0)
    sc.key_insert(e, "location", 1)
    assert [sc.keys(e, "location", i).value[0] for i in range(3)] == [1.0, 2.0, 3.0]


def test_mesh_data_and_its_geometry():
    sc = Scene.read(SMALL)
    me = sc.make("mesh_data", "Pent", vertices=[[0, 0, 0], [1, 0, 0], [1.3, 1, 0], [0.5, 1.6, 0], [-0.3, 1, 0]],
                 loop_total=[5], loops=[0, 1, 2, 3, 4], attributes={"w": ("POINT", np.arange(5.0))})
    o = sc.make("mesh", "PentOb", None, None, data=me)
    g = sc.geometry(o)
    assert g.triangles.shape == (3, 3) and g.edges.shape == (5, 2)
    assert g.polygon_area[0] > 0 and g.attributes["w"][0] == "POINT"
    assert sc.mesh(o).vertices.shape == (5, 3)


def test_shape_key_attribute_and_the_handover(tmp_path):
    from mkmmd.core import shell
    sc = Scene.read(SMALL)
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    o = sc.make("mesh", "Card", None, None, mesh=shell.Mesh(V, np.array([[0, 1, 2, 3]])), materials=None)
    kb = sc.shape_key(o, "lift", V + [0, 0, 0.5], slider_max=2.0)
    assert kb.slider_max == 2.0 and kb.value == 0.0 and [b.name for b in o.data.shape_keys.key_blocks] == ["Basis", "lift"]
    sc.attribute(o, "mk_u", np.arange(4.0))
    g = sc.geometry(o)
    np.testing.assert_array_equal(g.shape_keys["lift"][:, 2], 0.5) and np.testing.assert_array_equal(g.attributes["mk_u"][1], np.arange(4))
    sc.save(tmp_path / "out")
    h = json.loads((tmp_path / "out" / "handover" / "handover.json").read_text())
    assert h["meshes"] == ["Card"]
    from mkmmd.native.scn_native import _geometry_from_dump
    back = _geometry_from_dump(tmp_path / "out" / "handover" / "meshes" / "Card")
    np.testing.assert_array_equal(back.vertices, V.astype(np.float32))
    assert list(back.shape_keys) == ["Basis", "lift"] and "mk_u" in back.attributes
    assert back.triangles.shape == (2, 3) and back.edges.shape == (4, 2)

def test_handover_carries_over_a_reread_scene(tmp_path):
    """A saved scene read back and saved again keeps the meshes its stages handed over."""
    from mkmmd.core import shell
    sc = Scene.read(SMALL)
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    sc.make("mesh", "Card2", None, None, mesh=shell.Mesh(V, np.array([[0, 1, 2, 3]])))
    sc.save(tmp_path / "a")
    again = Scene.read(tmp_path / "a")
    again.save(tmp_path / "b")
    h = json.loads((tmp_path / "b" / "handover" / "handover.json").read_text())
    assert h["meshes"] == ["Card2"] and (tmp_path / "b" / "handover" / "meshes" / "Card2" / "mesh.bin").is_file()


def test_edge_only_mesh_handed_over(tmp_path):
    """An edge-only made mesh (a centre line): its edges as given, a FLOAT_VECTOR attribute by its shape, and
    material slots through `me.materials` on its object; the hand-over keeps them."""
    sc = Scene.read(SMALL)
    n = 6
    P = np.stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)], 1)
    E = np.stack([np.arange(n - 1), np.arange(1, n)], 1)
    F = np.tile([0.0, 0.0, 1.0], (n, 1))
    mat = sc.make("material", "LineMat", color="#ff0000")
    me = sc.make("mesh_data", "Line", vertices=P, edges=E, materials=[mat],
                 attributes={"mk_f": ("POINT", F), "mk_w": ("POINT", np.linspace(0, 1, n))})
    o = sc.make("mesh", "LineOb", None, None, data=me)
    assert [s.material.name for s in o.material_slots] == ["LineMat"]
    g = sc.geometry(o)
    np.testing.assert_array_equal(g.edges, E) and np.testing.assert_array_equal(g.triangles.shape, (0, 3))
    sc.save(tmp_path / "out")
    meta = json.loads((tmp_path / "out" / "handover" / "meshes" / "LineOb" / "mesh.json").read_text())
    types = {a["name"]: a["data_type"] for a in meta["attributes"]}
    assert meta["edges"] == n - 1 and meta["faces"] == 0 and meta["materials"] == ["LineMat"]
    assert types["mk_f"] == "FLOAT_VECTOR" and types["mk_w"] == "FLOAT"


def test_made_mesh_material_slots(sc):
    """`make("mesh", mesh=, materials=)`: one DATA slot per role used, on the object as on its data."""
    from mkmmd.core import shell
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    m = shell.Mesh(V, np.array([[0, 1, 2, 3]]), np.zeros((0, 3), int), np.array([2]), np.zeros(0, int))
    mats = {2: sc.make("material", "Two", color="#00ff00")}
    o = sc.make("mesh", "Slab", None, None, mesh=m, materials=lambda r: mats[r])
    assert [s.material.name for s in o.material_slots] == ["Two"]
    assert [x.name for x in o.data.materials] == ["Two"]


def test_world_is_the_stored_matrix_and_place_keeps_the_matrix_given(sc):
    """`world` hands out the stored matrix_world (the evaluator's float32 result after a frame change), and right
    after `place` the matrix given, rounded to float32 (Blender's `matrix_world =`), not a product recomputed."""
    e = sc.make("empty", "Placed2", None, sc.objects["Dancer"])
    M = xf_matrix(0.7, (0.123456789, -1.0, 2.0))
    sc.place(e, M)
    np.testing.assert_array_equal(np.array(sc.world(e), np.float64), np.asarray(M, np.float32))
    sc.goto(sc.frame_current)
    W = np.array(sc.world(e), np.float64)
    np.testing.assert_array_equal(W, W.astype(np.float32))
    np.testing.assert_allclose(W, M, atol=1e-5)


def test_key_columns_round_trip_and_the_evaluator_takes_them():
    sc = Scene.read(DATA / "eval" / "scaled_bone_parent" / "scene")
    rig_ob = sc.objects["Rig"]
    fcs = list(rig_ob.animation_data.action.fcurves)
    req = scn.Request().world("Prop")
    before = sc.sample(req, [1, 10]).matrix_world("Prop")
    cols = sc.key_columns(fcs)
    assert len(cols["key_start"]) == len(fcs) + 1 and cols["key_frame"].dtype == np.float32
    cols2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cols.items()}
    cols2["key_value"] = cols2["key_value"] + np.float32(0.1)
    opens = sc.sync.times["opens"]
    sc.put_columns(fcs, cols2)
    moved = sc.sample(req, [1, 10]).matrix_world("Prop")
    assert sc.sync.times["opens"] == opens and np.abs(moved - before).max() > 1e-3
    sc.put_columns(fcs, cols)
    np.testing.assert_allclose(sc.sample(req, [1, 10]).matrix_world("Prop"), before, atol=1e-6)


def test_frame_change_binds_the_marker_camera():
    """Blender's frame change: the scene camera becomes the last marker's (with a camera) at or before the frame."""
    sc = Scene.read(SMALL)
    a, b = sc.make("camera", "CamA", None), sc.make("camera", "CamB", None)
    sc.make("marker", "m1", frame=5, camera=a)
    sc.make("marker", "m2", frame=20, camera=b)
    sc.goto(10)
    assert sc.scene.camera.name == "CamA"
    sc.sample(scn.Request().world(a), [3, 25], then="last")
    assert sc.scene.camera.name == "CamB"


def test_scoped_sample_deselects_what_it_hides():
    """Blender's scope.only hides every visible object the walk does not read: hidden, it is deselected."""
    sc = Scene.read(SMALL)
    a, b = sc.make("empty", "Read", None), sc.make("empty", "Other", None)
    a._rec["props"]["select"] = b._rec["props"]["select"] = True
    sc.sample(scn.Request().world(a), [1])
    assert a._rec["props"]["select"] and not b._rec["props"]["select"]


def test_dimensions_and_armature_box_rules():
    """`_dimensions`: float32 lengths (a reversed box measures negative); `_armature_box`: the world box of the
    heads and tails carried back (a half-turned armature's box is reversed)."""
    from mkmmd.native.scn_native import _armature_box, _dimensions
    W = np.eye(4, dtype=np.float32)
    W[:2, :2] = [[-1, 0], [0, -1]]                          # turned half round z
    P = np.array([[-1, -2, 0], [1, 3, 2]], np.float32)
    box = _armature_box(P, W)
    np.testing.assert_array_equal(box[0], [1, 3, 0]) and np.testing.assert_array_equal(box[6], [-1, -2, 2])
    assert _dimensions(box, W) == [-2.0, -5.0, 2.0]


def test_node_group_handle_answers_its_interface():
    from mkmmd.native.model_rna import NotModelled
    from mkmmd.native.scn_native import NodeGroup
    g = NodeGroup("rib", {"interface": [["INPUT", "Grow", "Socket_2", "NodeSocketFloat", 1.0],
                                        ["OUTPUT", "Geometry", "Socket_1", "NodeSocketGeometry", None]]})
    ins = [s.identifier for s in g.interface.items_tree if s.item_type == "SOCKET" and s.in_out == "INPUT"]
    assert ins == ["Socket_2"] and g.id_type == "NODETREE"
    with pytest.raises(NotModelled):
        g.nodes


def test_bone_tails_are_blenders_float32():
    """pose_bone.tail = head + y axis × length, every step in float32 (300 of 300 recorded Blender cases)."""
    sc = Scene.read(DATA / "eval" / "scaled_bone_parent" / "scene")
    b = sc.sample(scn.Request().bones("Rig", None, matrix=True, head=True, tail=True), [1, 7]).bones("Rig")
    L = np.array([sc.objects["Rig"].data.bones[x].length for x in b.names], np.float32)
    np.testing.assert_array_equal(b.tail, b.head + b.matrix[:, :, :3, 1] * L[None, :, None])


def test_key_many_is_the_key_calls():
    """The one-pass `key_many` writes the same keys, handles and flags as `key` call by call."""
    fr = np.array([1.0, 4.5, 9.0, 20.0])
    out = []
    for batch in (True, False):
        sc = Scene.read(SMALL)
        obs = [sc.make("empty", f"K{i}", None) for i in range(3)]
        writes = [(o, "location", k, fr, np.sin(fr * (k + i + 1)), {"interp": "BEZIER" if k else "LINEAR"})
                  for i, o in enumerate(obs) for k in range(3)] + [(obs[0], '["p"]', 0, fr, fr * 0 + 2.0)]
        obs[0]["p"] = 0.0
        fcs = sc.key_many(writes) if batch else [sc.key(*w[:5], **(w[5] if len(w) > 5 else {})) for w in writes]
        def hl(fc):
            h = np.empty(4 * len(fc.keyframe_points))
            fc.keyframe_points.foreach_get("handle_left", h[:len(h) // 2])
            fc.keyframe_points.foreach_get("handle_right", h[len(h) // 2:])
            return h
        out.append([(_keys(fc), hl(fc), fc._rec["discrete"], fc._rec["integer"]) for fc in fcs])
    assert repr(out[0]) == repr(out[1])


def test_visible_bones_leave_out_hidden_ones():
    """Blender's armature box counts visible bones only (recorded): `hide`, or only in hidden collections."""
    from mkmmd.native.scn_native import _visible_bones
    arm = {"bones": [{"name": "a"}, {"name": "b", "hide": True}, {"name": "c"}, {"name": "d"}],
           "collections": [{"name": "off", "is_visible_effectively": False, "bones": ["c", "d"]},
                           {"name": "on", "is_visible_effectively": True, "bones": ["d"]}]}
    assert _visible_bones(arm) == {"a", "d"}


def test_parentless_matrix_local_is_the_stored_world(sc, tmp_path):
    """An object made parentless keeps its stored world; the file's matrix_local is that world (Blender's getter)."""
    from mkmmd.core import shell
    parent = next(o for o in sc.objects if o.type == "MESH")
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    ob = sc.make("mesh", "Card3", None, parent, mesh=shell.Mesh(V, np.array([[0, 1, 2, 3]])))
    sc.place(ob, xf_matrix(0.7, (1.0, 2.0, 3.0)))
    W = np.asarray(sc.world(ob), np.float32)
    ob.parent = None
    sc.save(tmp_path / "out")
    r = next(r for r in json.loads((tmp_path / "out" / "scene.json").read_text())["objects"] if r["name"] == ob.name)
    assert r["props"]["matrix_local"] == r["matrix_world"]
    np.testing.assert_array_equal(np.asarray(r["matrix_world"], np.float32).reshape(4, 4), W.reshape(4, 4))
