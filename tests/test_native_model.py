"""The native scene model (mkmmd/native/model.py): lossless round trips of scene files, Blender's defaults for new
things and its rules for names and writes (recorded from Blender 4.2.3 into tests/data/native_model.json by
mkmmd/blender/rna_dump.py), navigation and writes for each kind of handle, computed reads refused."""

import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from mkmmd.native import Computed, NotInScene, NotModelled, Scene
from mkmmd.native.model_anim import Own
from mkmmd.native.model_rna import table

ROOT = Path(__file__).resolve().parents[1]
SMALL = ROOT / "mkr/mkr-rig/tests/data/scene/small"
BENCH = Path(os.environ.get("MK_SCENE_BENCH", os.path.expanduser("~/mk-scratch/native/scenes/bench13")))
CASES = json.loads((ROOT / "tests/data/native_model.json").read_text(encoding="utf-8"))


def load(d):
    doc = json.loads((Path(d) / "scene.json").read_text(encoding="utf-8"))
    arrays = {k: np.memmap(Path(d) / v["file"], v["dtype"], "r", shape=tuple(v["shape"])) if np.prod(v["shape"])
              else np.zeros(v["shape"], v["dtype"]) for k, v in doc["arrays"].items()}
    return doc, arrays


def same(a, b):
    """Two scene files hold the same scene: every record equal, every curve's keys and handle rows equal (wherever
    in the arrays they are)."""
    da, A = load(a)
    db, B = load(b)
    rest = lambda d: {k: v for k, v in d.items() if k not in ("arrays", "fcurves")}  # noqa: E731
    assert rest(da) == rest(db)
    assert len(da["fcurves"]) == len(db["fcurves"])
    for fa, fb in zip(da["fcurves"], db["fcurves"]):
        assert {k: v for k, v in fa.items() if k not in ("keys", "ext")} == \
               {k: v for k, v in fb.items() if k not in ("keys", "ext")}
        (sa, n), (sb, m) = fa["keys"], fb["keys"]
        assert n == m
        for k in ("key_frame", "key_value", "key_interp"):
            assert np.array_equal(A[k][sa:sa + n], B[k][sb:sb + n]), (fa["data_path"], k)
        assert (fa["ext"] is None) == (fb["ext"] is None)
        if fa["ext"] is not None:
            for k in ("key_ext_f32", "key_ext_u8"):
                assert np.array_equal(A[k][fa["ext"]:fa["ext"] + n], B[k][fb["ext"]:fb["ext"] + n])
    return True


@pytest.fixture
def sc():
    return Scene.read(SMALL)


# --- round trips -------------------------------------------------------------------------------------------------

def test_small_round_trip_is_byte_for_byte(tmp_path):
    Scene.read(SMALL).write(tmp_path, indent=1)
    doc = json.loads((SMALL / "scene.json").read_text())
    for f in ["scene.json"] + [a["file"] for a in doc["arrays"].values()]:
        assert (tmp_path / f).read_bytes() == (SMALL / f).read_bytes(), f


def test_small_round_trip_with_every_curve_rewritten(tmp_path):
    s = Scene.read(SMALL)
    n = 0
    for a in s.actions:
        for fc in a.fcurves:
            fc._own()  # every curve its own arrays: the streamed write path for all of them
            n += 1
    assert n
    s.write(tmp_path)
    assert same(SMALL, tmp_path)


def _round_trip_with_one_curve_rewritten(src, base):
    """Read `src`, write it (keys reflinked or streamed), then again with one curve rewritten (the others streamed
    from the maps): both lossless. Into a folder of its own under `base`, removed at the end."""
    out = Path(tempfile.mkdtemp(prefix="model_round_trip_", dir=base))
    try:
        t0 = time.process_time()
        s = Scene.read(src)
        t1 = time.process_time()
        fc = next(iter(s.actions[0].fcurves))
        frame, value, interp = fc.key_arrays()
        assert np.shares_memory(frame, s._keys["key_frame"])  # a view into the map, not a copy
        s.write(out / "a")
        t2 = time.process_time()
        print(f"\n{src.name}: read {t1 - t0:.2f} s CPU, write {t2 - t1:.2f} s CPU")
        assert same(src, out / "a")
        a = s.actions[len(s.actions) // 2]
        kp = next(iter(a.fcurves)).keyframe_points
        co = np.empty(2 * len(kp))
        kp.foreach_get("co", co)
        kp.foreach_set("co", co)
        s.write(out / "b")
        assert same(src, out / "b")
    finally:
        shutil.rmtree(out, ignore_errors=True)


def test_small_round_trip_with_one_curve_rewritten(tmp_path):
    _round_trip_with_one_curve_rewritten(SMALL, tmp_path)


def test_written_again_into_its_folder_appends_only_what_changed(tmp_path):
    s = Scene.read(SMALL)
    a = tmp_path / "a"
    s.write(a)
    keys = a / json.loads((a / "scene.json").read_text())["arrays"]["key_frame"]["file"]
    size = keys.stat().st_size
    kp = next(iter(s.actions[len(s.actions) // 2].fcurves)).keyframe_points
    kp.add(1)                                           # one curve one key longer
    co = np.empty(2 * len(kp))
    kp.foreach_get("co", co)
    co[-2:] = co[-4] + 10.0, 0.25
    kp.foreach_set("co", co)
    s.write(a)
    assert keys.stat().st_size == size + 4 * len(kp)   # the other curves' keys kept where they were
    s.write(a)                                          # nothing changed since: nothing appended
    assert keys.stat().st_size == size + 4 * len(kp)
    s.write(tmp_path / "b")                             # the same scene written whole
    assert same(tmp_path / "b", a)
    assert json.loads((a / "scene.json").read_text())["arrays"]["key_frame"]["shape"] == [keys.stat().st_size // 4]

def _longer(s, i):
    """The `i`-th action's first curve one key longer; that curve's key count."""
    kp = next(iter(s.actions[i].fcurves)).keyframe_points
    kp.add(1)
    co = np.empty(2 * len(kp))
    kp.foreach_get("co", co)
    co[-2:] = co[-4] + 10.0, 0.25
    kp.foreach_set("co", co)
    return len(kp)


def _key_file(d):
    return d / json.loads((d / "scene.json").read_text())["arrays"]["key_frame"]["file"]


def test_a_copy_of_the_folder_read_is_appended_to_again_and_again(tmp_path):
    a, c = tmp_path / "a", tmp_path / "c"
    Scene.read(SMALL).write(a)
    shutil.copytree(a, c)                               # the copy a short path writes into
    s = Scene.read(a)
    s.written_at(c)
    size = _key_file(c).stat().st_size
    n1 = _longer(s, len(s.actions) // 2)
    assert s.write(c)["appended"]
    assert _key_file(c).stat().st_size == size + 4 * n1
    n2 = _longer(s, 0)                                  # an append after an append
    assert s.write(c)["appended"]
    assert _key_file(c).stat().st_size == size + 4 * (n1 + n2)
    s.write(tmp_path / "w")                             # the same scene written whole
    assert same(tmp_path / "w", c)
    assert same(c, tmp_path / "w")


def test_a_new_curve_goes_after_what_another_write_appended(tmp_path):
    a, c = tmp_path / "a", tmp_path / "c"
    Scene.read(SMALL).write(a)
    shutil.copytree(a, c)
    s = Scene.read(a)
    s.written_at(c)
    _longer(s, 1)
    assert s.write(c)["appended"]                       # the save
    fc = s.actions.new("clip").fcurves.new("location", index=2)   # the bake's keys: a curve made since
    fc.keyframe_points.add(3)
    assert s.write(c)["appended"]
    s.write(tmp_path / "w")
    assert same(tmp_path / "w", c)
    with open(_key_file(c), "ab") as f:                 # the files grew behind the model's back: written whole
        f.write(b"\0" * 4)
    _longer(s, 0)
    assert not s.write(c)["appended"]
    s.write(tmp_path / "w2")
    assert same(tmp_path / "w2", c)


def test_dead_keys_past_their_share_make_the_next_write_whole(tmp_path, monkeypatch):
    a = tmp_path / "a"
    s = Scene.read(SMALL)
    s.write(a)
    whole = _key_file(a).stat().st_size
    monkeypatch.setattr(type(s), "DEAD_SHARE", 0.0)
    n = _longer(s, 0)
    assert s.write(a)["appended"]                       # the replaced curve's keys left dead
    assert _key_file(a).stat().st_size == whole + 4 * n
    _longer(s, 1)
    assert not s.write(a)["appended"]                   # dead rows past the share: the files written whole
    assert _key_file(a).stat().st_size == whole + 8
    s.write(tmp_path / "w")
    assert same(tmp_path / "w", a)



@pytest.mark.skipif(not (BENCH / "scene.json").exists(),
                    reason=f"the bench scene file is not here ({BENCH}; MK_SCENE_BENCH names another)")
def test_bench_round_trip_lossless():
    # big: on disk (not /tmp, which may be RAM): MK_TEST_SCRATCH, else beside the scene file
    _round_trip_with_one_curve_rewritten(BENCH, os.environ.get("MK_TEST_SCRATCH", str(BENCH.parent)))


def test_writing_into_the_folder_read_is_refused(sc):
    with pytest.raises(ValueError):
        sc.write(SMALL)


# --- names -------------------------------------------------------------------------------------------------------

def test_unique_names_of_datablocks(sc):
    c = CASES["objects_new"]
    got = []
    for step in c["order"]:
        if step.startswith("-"):
            sc.objects.remove(sc.objects[step[1:]])
        else:
            got.append(sc.objects.new(step, None).name)
    assert got == c["names"]


def test_names_past_999(sc):
    for _ in range(1000):
        sc.objects.new("b", None)
    got = [sc.objects.new("b", None).name, sc.objects.new("b.999", None).name]
    sc.objects.remove(sc.objects["b.500"])
    got.append(sc.objects.new("b.999", None).name)
    assert got == CASES["past_999"]["names"]


def test_long_names(sc):
    c = CASES["long_names"]
    assert sc.objects.new("x" * 70, None).name == c["ascii70"]
    assert sc.objects.new("x" * 70, None).name == c["ascii70_again"]
    assert sc.objects.new("é" * 40, None).name == c["e_acute40"]
    assert sc.objects.new("é" * 40, None).name == c["e_acute40_again"]


def test_names_per_kind_rename_and_order(sc):
    sc.objects.new("a", None)
    assert sc.meshes.new("a").name == CASES["per_kind"]["mesh_a"]
    assert sc.cameras.new("a").name == CASES["per_kind"]["camera_a"]
    assert sc.actions.new("a").name == CASES["per_kind"]["action_a"]
    for n in ("a", "a.001", "a.002"):
        sc.objects.new(n, None) if n not in sc.objects else None
    ob = sc.objects["a"]
    for n in ("a.003", "a.004", "a.5", "a.0001", "a.006"):
        sc.objects.new(n, None)
    ob.name = "a.002"
    assert ob.name == CASES["rename"]["names"][0]
    ob.name = "fresh"
    assert ob.name == "fresh" and sc.objects["fresh"] is ob and "a.007" not in sc.objects
    for x in ("b", "a", "C", "a10", "a2", "A", "_z", "Z1", "z0"):
        sc.lights.new(x, "POINT")
    assert [x.name for x in sc.lights] == CASES["iteration_order"]


def test_names_in_stacks_and_lists(sc):
    e = sc.objects.new("e", None)
    cn = [e.constraints.new("IK").name, e.constraints.new("IK").name, e.constraints.new("COPY_LOCATION").name]
    e.constraints[2].name = "IK"
    cn.append(e.constraints[2].name)
    assert cn == CASES["constraint_names"]
    e.constraints.remove(e.constraints[0])
    assert e.constraints.keys() == CASES["constraint_order_after_remove"]["value"]
    m = sc.objects.new("m", sc.meshes.new("m"))
    assert [m.modifiers.new("Hook", "HOOK").name, m.modifiers.new("Hook", "HOOK").name] == CASES["modifier_names"]
    ad = e.animation_data_create()
    assert [ad.nla_tracks.new().name, ad.nla_tracks.new().name] == CASES["nla_track_names"]
    act = sc.actions.new("act")
    assert [ad.nla_tracks[0].strips.new("s", 1, act).name,
            ad.nla_tracks[1].strips.new("s", 100, act).name] == CASES["strip_names"]
    mk = sc.scene.timeline_markers
    assert [mk.new("m", frame=1).name, mk.new("m", frame=2).name] == CASES["marker_names"]
    assert [m.shape_key_add(name="K").name, m.shape_key_add(name="K").name, m.shape_key_add().name,
            m.shape_key_add().name] == CASES["key_block_names"]
    assert [b.frame for b in m.data.shape_keys.key_blocks] == CASES["key_block_frames"]


# --- writes ------------------------------------------------------------------------------------------------------

def _try(f):
    try:
        v = f()
    except (TypeError, ValueError, AttributeError) as e:
        return {"error": type(e).__name__, "message": str(e)}
    if hasattr(v, "__len__") and not isinstance(v, str):
        v = list(v)
    if isinstance(v, float) and math.isnan(v):
        v = "nan"
    return {"value": v}


def test_writes_as_blender_checks_them(sc):
    w = CASES["writes"]
    e = sc.objects.new("e", None)
    c = e.constraints.new("COPY_ROTATION")
    for val in (2.0, -1.0, 0.3, float("nan")):
        assert _try(lambda: (setattr(c, "influence", val), c.influence)[1]) == w[f"constraint.influence={val}"]
    k = e.constraints.new("IK")
    for prop, val in (("chain_count", 1000), ("chain_count", -3), ("iterations", 0), ("pole_angle", 10.0),
                      ("chain_count", True)):
        assert _try(lambda: (setattr(k, prop, val), getattr(k, prop))[1]) == w[f"ik.{prop}={val}"]
    for case, f in (("ik.chain_count=2.5", lambda: setattr(k, "chain_count", 2.5)),
                    ("ik.owner_space=BOGUS", lambda: setattr(k, "owner_space", "BOGUS")),
                    ("ik.no_such=1", lambda: setattr(k, "no_such", 1)),
                    ("ik.target=mesh_data", lambda: setattr(k, "target", sc.meshes.new("m"))),
                    ("object.location=(1,2)", lambda: setattr(e, "location", (1, 2))),
                    ("object.rotation_mode=BOGUS", lambda: setattr(e, "rotation_mode", "BOGUS")),
                    ("object.hide_render=2", lambda: setattr(e, "hide_render", 2))):
        got = _try(f)
        assert got["error"] == w[case]["error"], case
        assert got["message"] == w[case]["message"], case
    cam = sc.cameras.new("cam")
    assert _try(lambda: (setattr(cam, "lens", 0.1), cam.lens)[1]) == w["camera.lens=0.1"]
    assert _try(lambda: (setattr(e, "location", (0.1, 1e20, -0.3)), e.location)[1]) == \
        w["object.location=(0.1,1e20,-0.3)"]
    assert _try(lambda: (setattr(e, "empty_display_size", -1.0), e.empty_display_size)[1]) == \
        w["object.empty_display_size=-1"]
    with pytest.raises(AttributeError):
        sc.objects["Rig"].data.bones[0].head_local = (0, 0, 0)  # rest bones are read-only outside edit mode


def test_custom_properties(sc):
    e = sc.objects.new("e", None)
    for k, v in (("f", 0.3), ("i", 7), ("b", True), ("s", "text"), ("fa", [0.1, 0.2]), ("ia", [1, 2, 3])):
        e[k] = v
        rec = CASES["custom"][k]
        got = e[k]
        assert (list(got) if isinstance(got, list) else got) == rec["value"]
        assert e.id_properties_ui(k).as_dict() == rec["ui"]["value"]
    e.id_properties_ui("f").update(min=0.0, max=1.0)
    e["f"] = 5.0
    assert e["f"] == CASES["custom"]["f_after_max1_write5"]  # a write does not clamp
    assert e.id_properties_ui("f").as_dict() == CASES["custom"]["f_ui_after_update"]
    assert e._rec["custom_ranges"]["f"] == [0.0, 1.0]
    e["swap"] = 1.5
    e.id_properties_ui("swap").update(min=0.0, max=2.0)
    e["swap"] = 3
    c = CASES["custom_type_change"]
    assert e["swap"] == c["value"] and e.id_properties_ui("swap").as_dict() == c["ui"]
    assert "f" in e and "nope" not in e and e.get("nope", 1) == 1 and set(e.keys()) >= {"f", "i", "swap"}


def test_shape_key_values_follow_the_slider_range(sc):
    m = sc.objects.new("m", sc.meshes.new("m"))
    m.shape_key_add(name="K")
    sk = m.shape_key_add(name="K")
    for step, want in CASES["shape_key_ranges"]["writes"].items():
        prop, val = step.split("=")
        setattr(sk, prop, float(val))
        assert [sk.value, sk.slider_min, sk.slider_max] == want["value"], step
    assert sk.relative_key.name == "K" and m.data.shape_keys.reference_key.name == "K"


# --- defaults ----------------------------------------------------------------------------------------------------

def test_new_things_take_blenders_defaults(sc):
    T = table().templates
    for kind in ("EMPTY", "MESH", "CURVE", "CAMERA", "LIGHT", "ARMATURE"):
        data = {"EMPTY": None, "MESH": lambda: sc.meshes.new("d"), "CURVE": lambda: sc.curves.new("d", "CURVE"),
                "CAMERA": lambda: sc.cameras.new("d"), "LIGHT": lambda: sc.lights.new("d", "SPOT"),
                "ARMATURE": lambda: sc.armatures.new("d")}[kind]
        ob = sc.objects.new(f"o_{kind}", data() if data else None)
        rec = T[f"object/{kind}"]["record"]
        assert ob.type == kind
        assert list(ob.location) == rec["location"] and list(ob.scale) == rec["scale"]
        assert ob.empty_display_size == rec["props"]["empty_display_size"]
        assert ob.users_collection == () and ob.parent is None
    e = sc.objects.new("e", None)
    pb = sc.objects["Rig"].pose.bones[0]
    for key in [k for k in T if k.startswith("constraint/object/")]:
        t = key.rsplit("/", 1)[1]
        c = e.constraints.new(t)
        rec = T[key]["record"]
        assert c.type == t and c.name == rec["name"] and c.influence == rec["influence"]
        for name, v in rec["props"].items():
            got = getattr(c, name)
            if isinstance(v, list) and v and not isinstance(v[0], dict):
                assert np.allclose(np.asarray(got, float).reshape(-1), [float(x) for x in v]), (t, name)
            elif not isinstance(v, (dict, list)) and v is not None:
                assert got == (set(v) if isinstance(got, set) else v) or (isinstance(v, str) and got == float(v)), \
                    (t, name)
        e.constraints.remove(c)
        assert pb.constraints.new(t).type == t
    ik = e.constraints.new("IK")
    assert (ik.chain_count, ik.iterations, ik.use_tail, ik.pole_target) == (0, 500, True, None)
    cam = sc.cameras.new("c")
    assert (cam.lens, cam.sensor_width, cam.clip_start, cam.dof.use_dof) == (50.0, 36.0, f32(0.1), False)
    assert cam.angle == T["camera"]["record"]["props"]["angle"]
    cam.lens = 85.0
    small = sc.cameras["LensData"]
    assert cam.angle_x == pytest.approx(2 * math.atan(18 / 85), abs=1e-7)
    assert small.angle == small._rec["props"]["angle"]
    for t in ("POINT", "SUN", "SPOT", "AREA"):
        li = sc.lights.new(t, t)
        assert li.type == t and li.energy == T[f"light/{t}"]["record"]["props"]["energy"]
    act = sc.actions.new("a")
    assert act.frame_range == (0.0, 0.0) and act.id_root == ""
    fc = act.fcurves.new("location", index=1, action_group="G")
    assert (fc.extrapolation, fc.group.name, len(fc.keyframe_points)) == ("CONSTANT", "G", 0)
    fc.keyframe_points.add(2)
    kp = fc.keyframe_points[1]
    k = T["keyframe"]["record"]
    assert (kp.interpolation, kp.handle_left_type, kp.easing, list(kp.co)) == \
        (k["interpolation"], k["handle_left_type"], k["easing"], k["co"])
    sp = sc.curves.new("cu", "CURVE").splines.new("NURBS")
    assert len(sp.points) == 1 and sp.order_u == T["spline/NURBS"]["record"]["props"]["order_u"]
    sp.points.add(2)
    assert list(sp.points[2].co) == T["spline_point"]["record"]["co"]


def f32(x):
    return float(np.float32(x))


# --- animation ---------------------------------------------------------------------------------------------------

def test_action_frame_range_and_curves(sc):
    r = CASES["action_frame_range"]
    a = sc.actions.new("range")
    assert list(a.frame_range) == r["empty"]
    f2 = a.fcurves.new("location", index=0)
    f2.keyframe_points.add(1)
    f2.keyframe_points[0].co = (5.0, 1.0)
    assert list(a.frame_range) == r["one key at 5"]
    f2.keyframe_points.add(1)
    f2.keyframe_points[1].co = (12.0, 2.0)
    f2.keyframe_points[1].handle_right = (20.0, 2.0)
    assert list(a.frame_range) == r["keys 5, 12 (a handle at 20)"]
    f3 = a.fcurves.new("location", index=1)
    f3.keyframe_points.add(1)
    f3.keyframe_points[0].co = (-2.5, 0.0)
    assert list(a.frame_range) == r["and a key at -2.5 on another curve"]
    a.use_frame_range = True
    a.frame_start, a.frame_end = 3.0, 4.0
    assert list(a.frame_range) == r["manual 3, 4"]
    with pytest.raises(RuntimeError) as e:
        a.fcurves.new("location", index=0)
    assert str(e.value) == CASES["fcurves_new_twice"]["message"]
    assert a.fcurves.find("location", index=1) is f3 and a.fcurves.find("scale") is None
    a.fcurves.remove(f3)
    assert a.fcurves.find("location", index=1) is None and len(a.fcurves) == 1


def _rig_lib():
    from mkmmd.native import rig
    try:
        rig.lib()
        return True
    except (rig.RigError, OSError, AttributeError):  # missing, or built before the binding's symbols
        return False


needs_rig = pytest.mark.skipif(not _rig_lib(), reason="libmkr_rig.so not built (MK_RIG_LIB)")

@needs_rig
@pytest.mark.parametrize("indent", [1, 3])
def test_indented_json_is_pythons_byte_for_byte(indent):
    from mkmmd.native.model_json import dumps_indented
    x = {"a\"b\\": ["é\n", {}, [], [[{}]], {"k": "\\\\\"", "": 1.5e-7, "c,{[:": [-1, True]}], "z": None, "e": ""}
    assert dumps_indented(x, indent).tobytes() == json.dumps(x, ensure_ascii=False, indent=indent).encode("utf-8")



@needs_rig
def test_keys_written_and_read_back(sc, tmp_path):
    ob = sc.objects["Spinner"]
    act = sc.actions.new("spin")
    ob.animation_data_create().action = act
    assert act.id_root == "OBJECT"
    fc = act.fcurves.new("rotation_euler", index=2)
    kp = fc.keyframe_points
    kp.add(5)
    kp.foreach_set("co", [10, 1.0, 1, 0.1, 5, 0.5, 20, 2.0, 5.004, 0.7])
    kp.foreach_set("interpolation", [1, 2, 2, 0, 2])
    kp.foreach_set("handle_left_type", [4] * 5)
    kp.foreach_set("handle_right_type", [4] * 5)
    fc.update()  # sorted by frame, keys nearer than 0.01 merged, handles recalculated
    assert len(kp) == 4
    co = np.empty(8)
    kp.foreach_get("co", co)
    assert co[0::2].tolist() == [1, 5, 10, 20]
    assert [k.interpolation for k in kp] == ["BEZIER", "BEZIER", "LINEAR", "CONSTANT"]
    hl, hr = np.empty(8), np.empty(8)
    kp.foreach_get("handle_left", hl)
    kp.foreach_get("handle_right", hr)
    assert hl[0] < 1 < hr[0] and hl[2] < 5 < hr[2] and np.isfinite(hl).all()
    assert hr[1] == co[1] == hl[1]  # AUTO_CLAMPED at the first key (an extreme): flat
    with pytest.raises(TypeError):
        kp.foreach_set("interpolation", [1, 2, 99, 0])
    with pytest.raises(RuntimeError):
        kp.foreach_get("co", np.empty(7))
    kp[3].co[1] = 3.0  # in place, through the wrapped value
    assert fc.key_arrays()[1][3] == 3.0
    sc.write(tmp_path)
    back = Scene.read(tmp_path)
    f = back.actions["spin"].fcurves.find("rotation_euler", index=2)
    assert "recalc_handles" not in f._rec and f._rec["ext"] is not None
    assert f.key_arrays()[0].tolist() == [1, 5, 10, 20] and f.key_arrays()[1][3] == 3.0
    assert [k.handle_right_type for k in f.keyframe_points] == ["AUTO_CLAMPED"] * 4
    assert back.objects["Spinner"].animation_data.action.name == "spin"
    kp.clear()
    assert len(kp) == 0 and fc.is_empty


def test_drivers(sc):
    e = sc.objects.new("e", None)
    e.location = (0.0, 0.25, 0.0)
    fc = e.driver_add("location", 1)
    assert fc.driver.expression == CASES["driver_add_expression"]["location[1]=0.25"]
    assert fc.modifiers[0].type == "GENERATOR"  # driver_add gives its curve a Generator, as Blender's does
    e["cp"] = 7
    assert e.driver_add('["cp"]').driver.expression == CASES["driver_add_expression"]["custom 7"]
    assert [f"{x.data_path}[{x.array_index}]" for x in e.driver_add("scale")] == CASES["driver_add_all"]
    d = fc.driver
    v1, v2 = d.variables.new(), d.variables.new()
    c = CASES["driver_variables"]
    assert [v1.name, v2.name] == c["names"] and len(v1.targets) == c["targets"]
    v1.type = "LOC_DIFF"
    assert len(v1.targets) == c["LOC_DIFF targets"]
    v1.type = "SINGLE_PROP"
    assert len(v1.targets) == c["back to SINGLE_PROP targets"]
    t = v1.targets[0]
    assert t.id_type == CASES["driver_target_id_type_default"]
    with pytest.raises(TypeError) as err:
        t.id = sc.meshes.new("m")
    assert str(err.value) == CASES["driver_target_id_mesh"]["message"]
    t.id = sc.objects["Face"]
    t.data_path = "location[0]"
    d.expression = "var * 2"
    assert d._rec["is_simple_expression"] is None
    sc._resolve_targets()
    assert t._rec["value"] == sc.objects["Face"].location[0]
    assert len(e.animation_data.drivers) == 5 and e.animation_data.drivers.find("location", index=1) is fc
    assert e.driver_remove("scale") and len(e.animation_data.drivers) == 2


def test_driver_simple_expression_not_scripted(sc):
    """Recorded (native_model_simple_expr): a non-SCRIPTED driver reads False once it has a variable; the target's
    `id_type` is not a field of the record once it has an id."""
    case = json.load(open(Path(__file__).parent / "data" / "native_model_simple_expr.json"))
    e = sc.objects.new("e", None)
    e["q"] = 0.0
    for typ in ("AVERAGE", "SUM", "MIN", "MAX"):
        d = e.driver_add('["q"]').driver
        d.type = typ
        assert d.is_simple_expression is case[f"1:AVERAGE:None"]["after_type"]
        v = d.variables.new()
        assert d.is_simple_expression is case[f"1:AVERAGE:None"]["after_var"]
        v.targets[0].id_type = "OBJECT"
        v.targets[0].id = e
        assert "id_type" not in v.targets[0]._rec
        e.driver_remove('["q"]')


def test_nla(sc):
    act = sc.actions.new("strip_action")
    g = act.fcurves.new("location", index=0)
    g.keyframe_points.add(2)
    g.keyframe_points[0].co = (10.0, 0.0)
    g.keyframe_points[1].co = (30.0, 1.0)
    e = sc.objects.new("e", None)
    tr = e.animation_data_create().nla_tracks.new()
    st = tr.strips.new("given", 5, act)
    c = CASES["strip_new"]
    assert {k: getattr(st, k) for k in c} == c
    with pytest.raises(RuntimeError) as err:
        tr.strips.new("again", 20, act)
    assert str(err.value) == CASES["strip_overlap"]["message"]
    st.blend_type = "ADD"
    assert st._rec["blend_type"] == st._rec["props"]["blend_type"] == "ADD"
    st.frame_start_ui = 3
    assert (st.frame_start, st.frame_end) == (3.0, 23.0)
    with pytest.raises(NotModelled):
        st.use_auto_blend = True
    d = sc.objects["Dancer"].animation_data
    assert [s.name for s in d.nla_tracks["Moves"].strips] == ["StepA", "StepB"]
    assert d.nla_tracks["Moves"].strips["StepB"].fcurves.find("influence") is not None
    ka = sc.actions.new("key_rooted")
    ka.id_root = "KEY"
    e.animation_data.action = ka
    assert e.animation_data.action is None  # Blender leaves it unassigned (CASES["action_wrong_root"])
    assert CASES["action_wrong_root"]["value"] is None


# --- navigation --------------------------------------------------------------------------------------------------

def test_objects_navigation_and_parenting(sc, tmp_path):
    rig = sc.objects["Rig"]
    assert sc.objects["Rig"] is rig and "Rig" in sc.objects and rig in sc.objects and sc.objects.get("x") is None
    assert [o.name for o in rig.children] == ["Holder"] and sc.objects["Holder"].parent is rig
    assert rig.data is sc.armatures["RigData"] and rig.data.bones["root"].children[0].name == "upper"
    pb = rig.pose.bones["tip"]
    assert pb.bone is rig.data.bones["tip"] and pb.parent.name == pb.bone.parent.name
    assert pb.constraints["IK"].target is sc.objects["Goal"] and pb.constraints.get("nope") is None
    assert rig.data.bones["tip"].matrix_local.to_translation() is not None
    p = sc.objects.new("p", None)
    ch = sc.objects.new("ch", None)
    ch.parent = p
    ch.matrix_parent_inverse = np.diag([1.0, 1, 1, 1]) + np.eye(4, k=3) * 2.0
    cc = ch.constraints.new("COPY_LOCATION")
    cc.target = p
    assert p.children == (ch,) and cc._rec["target"] == "p" and cc._rec["props"]["target"]["name"] == "p"
    p.name = "q"
    assert cc._rec["target"] == "q" and ch.parent is p and ch._rec["parent"] == "q"
    sc.objects.remove(p)
    c = CASES["remove_parent"]
    assert ch.parent is None and cc.target is None and c["parent"] is None and c["target"] is None
    assert ch.matrix_parent_inverse[0][3] == c["matrix_parent_inverse_03"]
    with pytest.raises(RuntimeError):
        rig.parent = sc.objects["Holder"]  # a cycle
    coll = sc.collections.new("extra")
    sc.scene.collection.children.link(coll)
    coll.objects.link(ch)
    assert ch.users_collection == (coll,) and ch in sc.scene.objects.values()
    sc.write(tmp_path)
    back = Scene.read(tmp_path)
    assert back.objects["ch"]._rec["in_scene"] and back.objects["ch"].matrix_parent_inverse[0][3] == 2.0
    assert "extra" in back._doc["view_layers"][0]["layer_collections"]


def test_channels_write_through_and_32_bits(sc):
    ob = sc.objects["Spinner"]
    loc = ob.location
    loc[0] = 0.1  # in place: Blender's value is the object's
    assert ob.location[0] == 0.1
    ob._flush()
    assert ob._rec["location"][0] == f32(0.1) == ob._rec["props"]["location"][0]
    ob.rotation_mode = "ZXY"
    assert ob.rotation_euler.order == "ZXY" and ob._rec["props"]["rotation_mode"] == "ZXY"
    ob.rotation_quaternion = (1, 0, 0, 0)
    assert list(ob.rotation_quaternion) == [1, 0, 0, 0]
    ob.hide_render = True
    assert ob._rec["hide_render"] is True is ob._rec["props"]["hide_render"]


def test_computed_reads_are_refused_with_their_verb(sc):
    rig = sc.objects["Rig"]
    for f, verb in ((lambda: rig.matrix_world, "sc.sample"), (lambda: rig.pose.bones[0].matrix, "sc.sample"),
                    (lambda: rig.pose.bones[0].head, "sc.sample"), (lambda: rig.pose.bones[0].tail, "sc.sample"),
                    (lambda: rig.bound_box, "sc.mesh"), (lambda: rig.evaluated_get(None), "sc.sample"),
                    (lambda: sc.objects["Face"].to_mesh(), "sc.mesh"),
                    (lambda: sc.meshes["FaceData"].vertices, "sc.geometry"),
                    (lambda: sc.actions[0].fcurves[0].evaluate(1.0), "sc.curve")):
        with pytest.raises(Computed) as e:
            f()
        assert f"computed: use {verb}" in str(e.value)
    with pytest.raises(Computed):
        rig.matrix_world = np.eye(4)  # no backend to place it
    placed = []
    sc.placer = lambda ob, M: placed.append((ob, M))
    rig.matrix_world = np.eye(4)
    assert placed and placed[0][0] is rig
    sc.placer = None
    with pytest.raises(NotInScene):
        rig.pose.bones[0].lock_location  # a pose bone's field the scene file does not keep
    rig.pose.bones[0].lock_location = (True, False, True)  # settable: kept from then on
    assert list(rig.pose.bones[0].lock_location) == [True, False, True]
    with pytest.raises(AttributeError):
        rig.no_such_thing
    with pytest.raises(NotModelled):
        sc.images


def test_curves_cameras_lights_markers_scene(sc):
    wire = sc.objects["Wire"].data
    sp = wire.splines[0]
    n = len(sp.points)
    co = np.empty(4 * n)
    sp.points.foreach_get("co", co)
    sp.points.foreach_set("co", co + 1.0)
    assert list(sp.points[0].co) == (co[:4] + 1.0).tolist()
    hook = sc.objects["Wire"].modifiers["Hook"]
    assert hook.object is sc.objects["HookHandle"] and hook.type == "HOOK"
    hook.falloff_radius = 2.0
    assert hook._rec["props"]["falloff_radius"] == 2.0
    cam = sc.objects["Cam"].data
    assert cam.dof.focus_object is sc.objects["Goal"]
    cam.dof.focus_distance = 3.5
    assert cam._rec["props"]["dof"]["focus_distance"] == 3.5
    s = sc.scene
    s.frame_end = 99
    s.camera = sc.objects["Cam"]
    m = s.timeline_markers.new("shot", frame=12)
    m.camera = sc.objects["Cam"]
    s["mk_frame0"] = 3
    s.render.fps = 60
    assert (s.frame_end, s.camera.name, s.timeline_markers["shot"].frame, s["mk_frame0"], sc.fps) == \
        (99, "Cam", 12, 3, 60.0)
    s.render.resolution_x = 640
    assert s.render.resolution_x == 640 == s._rec["render"]["resolution_x"]
    assert s.render.fps == 60 == s._rec["render"]["fps"]
    s.view_settings.exposure = 0.5
    assert s._rec["view_settings"]["exposure"] == 0.5
    with pytest.raises(TypeError):
        s.view_settings.view_transform = "No such transform"
    s.render.image_settings.file_format = "PNG"
    assert s.eevee.taa_render_samples == s._rec["eevee"]["taa_render_samples"]
    if "unit_settings" in s._rec:
        s.unit_settings.system = "METRIC"
        assert s._rec["unit_settings"]["system"] == "METRIC"
    else:
        with pytest.raises(NotInScene):
            s.unit_settings


def test_worlds_and_materials(sc):
    s = sc.scene
    if s._rec.get("world"):
        w = s.world
        assert w is sc.worlds[s._rec["world"]]
    w2 = sc.worlds.new("w")
    assert w2.use_nodes == table().record("world")["use_nodes"]
    s.world = w2
    assert s._rec["world"] == "w"
    w2.name = "w2"
    for m in sc.materials:
        assert sc.materials[m.name] is m
    if table().has("material"):
        m = sc.materials.new("mat")
        assert m.name == "mat" and sc.materials.new("mat").name == "mat.001"
        m["mk_x"] = 1
        sc.materials.remove(m)
        assert "mat" not in sc.materials


def test_new_objects_carry_the_build_addons_properties_and_curve_fill_follows_dimensions(sc):
    for data in (None, sc.meshes.new("m"), sc.curves.new("c", "CURVE")):
        ob = sc.objects.new("o", data)
        assert {k: ob._rec["props"][k] for k in ("hide", "select", "mmd_type")} == \
            {"hide": False, "select": False, "mmd_type": "NONE"}  # mmd_tools', enabled as a build enables it
    rule = table().rules["curve_dimensions"]
    for old, new in (("2D", "3D"), ("3D", "2D")):
        for fill, want in rule["after"][f"{old}->{new}"].items():
            cu = sc.curves.new("c", "CURVE")
            cu.dimensions = old
            cu.fill_mode = fill
            cu.dimensions = new
            assert cu.fill_mode == want, (old, fill)
    cu = sc.curves.new("c", "CURVE")
    assert (cu.dimensions, cu.fill_mode) == ("2D", "NONE")
    cu.dimensions = "3D"
    assert cu.fill_mode == "FULL"
    with pytest.raises(TypeError):
        cu.fill_mode = "BOTH"  # a 2D fill on a 3D curve


def test_generation_counts_every_change(sc, tmp_path):
    g = sc.generation
    assert sc.generation == g  # reads are not changes
    rig = sc.objects["Rig"]
    _ = rig.location, rig.pose.bones[0].rotation_quaternion, rig.constraints, rig.data.bones[0].matrix_local
    list(sc.actions[0].fcurves)[0].keyframe_points.foreach_get("co", np.empty(2 * len(
        list(sc.actions[0].fcurves)[0].keyframe_points)))
    assert sc.generation == g

    def changed(f):
        nonlocal g
        f()
        now = sc.generation
        assert now > g
        g = now

    loc = rig.location
    changed(lambda: loc.__setitem__(0, 7.0))  # in place, through a value handed out earlier
    changed(lambda: setattr(rig, "hide_render", True))
    changed(lambda: rig.__setitem__("mk_x", 1))
    changed(lambda: rig.id_properties_ui("mk_x").update(min=0))
    changed(lambda: rig.pose.bones[0].constraints.new("IK"))
    e = sc.objects.new("e", None)
    g = sc.generation
    changed(lambda: sc.scene.collection.objects.link(e))
    changed(lambda: setattr(e, "parent", rig))
    changed(lambda: setattr(e, "name", "f"))
    fc = list(sc.actions[0].fcurves)[0]
    co = fc.keyframe_points[0].co
    changed(lambda: co.__setitem__(1, 5.0))
    changed(lambda: fc.keyframe_points.add(1))
    changed(lambda: setattr(fc, "extrapolation", "LINEAR"))
    changed(lambda: e.driver_add("location", 0))
    changed(lambda: sc.objects.remove(e))
    sc.write(tmp_path / "a")
    assert sc.generation == g  # writing is not a change
    sc.write(tmp_path / "b")
    assert (tmp_path / "a/scene.json").read_bytes() == (tmp_path / "b/scene.json").read_bytes()


def test_absent_properties_fall_back_and_computed_ones_do_not(sc):
    pb = sc.objects["Rig"].pose.bones[0]
    assert getattr(pb, "mmd_bone", None) is None and not hasattr(pb, "lock_location")  # not in the scene file
    assert getattr(sc.objects["Rig"], "particle_systems", "x") == "x"  # not modelled
    with pytest.raises(Computed):
        getattr(pb, "matrix", None)



def test_changes_since(sc):
    m = sc.mark()
    rig = sc.objects["Rig"]
    rig.pose.bones["tip"].constraints["IK"].influence = 0.5
    fc = list(sc.actions["RigAction"].fcurves)[0]
    fc.keyframe_points[0].co[1] = 2.0
    e = sc.objects.new("e", None)
    c = e.constraints.new("IK")
    m2 = sc.mark()
    c.influence = 0.2
    new = sc.actions.new("x").fcurves.new("location")
    sc.scene.frame_end = 77
    ch = sc.changes_since(m)
    i = sc._doc["fcurves"].index(fc._rec)
    j = next(k for k, r in enumerate(sc._doc["fcurves"]) if r is new._rec)
    assert ("objects", "Rig") in ch["records"] and ("objects", "e") in ch["records"]
    assert ("scenes", "Scene") in ch["records"] and ("actions", "x") in ch["records"]
    assert i in ch["keys"] and ch["fcurves_new"] == {j} and not ch["all"] and not ch["removed"]
    ch2 = sc.changes_since(m2)
    assert ("objects", "e") in ch2["records"] and ("objects", "Rig") not in ch2["records"] and i not in ch2["keys"]
    m3 = sc.mark()
    sc.objects.remove(e)
    ch3 = sc.changes_since(m3)
    assert ch3["all"] and ch3["removed"] == {("objects", "e")}
    assert sc.changes_since(sc.mark()) == {"generation": sc.generation, "all": False, "keys": set(),
                                           "fcurves_new": set(), "records": set(), "removed": set()}


def test_a_record_at_a_freed_address_changes_under_its_own_name(sc):
    m = sc.mark()
    for ob in sc.objects:  # their lists filed, then replaced: the old ones' addresses are free
        ob.hide_render = not ob.hide_render
    sc.changes_since(m)
    for ob in sc.objects:
        ob.location = ob.scale = (1.0, 2.0, 3.0)
    like, tried = sc.objects["Rig"]._rec, []
    while len(tried) < 20000 and (not tried or id(tried[-1]) not in sc._owners):
        tried.append(dict(like, name="Merged"))
    sc.objects._insert(tried[-1])  # as a merged part's records come in
    m = sc.mark()
    sc.objects["Merged"].location = (0.0, 0.2, 0.5)
    assert sc.changes_since(m)["records"] == {("objects", "Merged")}


def test_store_values_and_before_read(sc):
    rig = sc.objects["Rig"]
    loc = rig.location
    g = sc.generation
    face = sc.shape_keys["FaceKeys"]
    sc.store_values([("objects", "Rig", "location", 1), ("shape_keys", "FaceKeys", 'key_blocks["Smile"].value', 0),
                     ("objects", "Rig", 'pose.bones["tip"].constraints["IK"].influence', 0),
                     ("objects", "Rig", "hide_render", 0)], [0.25, 1.25, 0.5, 1.0])
    assert sc.generation == g  # not a change
    assert loc[1] == 0.25 and rig._rec["location"][1] == 0.25 == rig._rec["props"]["location"][1]
    assert face.key_blocks["Smile"].value == 1.25
    ik = rig.pose.bones["tip"].constraints["IK"]
    assert ik._rec["influence"] == 0.5 == ik._rec["props"]["influence"]
    assert rig._rec["hide_render"] is True
    calls = []

    def hook(who):
        calls.append(who)
        rig.location[2]  # a read inside the hook does not call it again
        sc.store_values([("objects", "Rig", "location", 0)], [9.0])

    sc.before_read = hook
    assert sc.objects["Rig"] is rig and calls == []  # navigation is not a read of a stored value
    assert rig.location[0] == 9.0 and calls == [("objects", "Rig")]
    rig.pose.bones["tip"].constraints["IK"].influence
    face.key_blocks["Smile"].value
    rig.get("anything")
    sc.scene.frame_end
    assert calls[1:] == [("objects", "Rig"), ("shape_keys", "FaceKeys"), ("objects", "Rig"), ("scenes", "Scene")]
    assert sc.before_read is hook  # armed until its owner disarms it
    sc.before_read = None


def test_absorb_keys_and_reindex(sc):
    held = sc.objects["Rig"]
    K = sc._keys
    rec = dict(sc._doc["fcurves"][0], data_path="location", array_index=0, keys=[len(K["key_frame"]), 2], ext=None)
    sc._doc["fcurves"].append(rec)
    obj = json.loads(json.dumps(sc._doc["objects"][-1]))
    obj["name"], obj["parent"] = "merged", "Rig"
    sc._doc["objects"].append(obj)
    sc.absorb_keys({"key_frame": np.concatenate([K["key_frame"], [1, 2]]).astype(np.float32),
                    "key_value": np.concatenate([K["key_value"], [3, 4]]).astype(np.float32),
                    "key_interp": np.concatenate([K["key_interp"], [1, 1]]).astype(np.uint8),
                    "key_ext_f32": K["key_ext_f32"], "key_ext_u8": K["key_ext_u8"]})
    g = sc.generation
    sc.reindex()
    assert sc.generation > g and sc.objects["merged"].parent is held and sc.objects["Rig"] is held
    assert "merged" in [o.name for o in held.children]
    assert sc._handle(rec, type(held.animation_data.action.fcurves[0])).key_arrays()[1].tolist() == [3, 4]


def test_write_after_absorb_keys_saves_the_absorbed_keys(tmp_path):
    sc = Scene.read(SMALL)
    K = sc._keys
    n = len(K["key_frame"])
    rec = dict(sc._doc["fcurves"][0], data_path="location", array_index=0, keys=[n, 2], ext=None)
    sc._doc["fcurves"].append(rec)
    sc._doc["actions"][0]["fcurves"].append(len(sc._doc["fcurves"]) - 1)
    sc.absorb_keys({"key_frame": np.concatenate([K["key_frame"], [1, 2]]).astype(np.float32),
                    "key_value": np.concatenate([K["key_value"], [3, 4]]).astype(np.float32),
                    "key_interp": np.concatenate([K["key_interp"], [1, 1]]).astype(np.uint8),
                    "key_ext_f32": K["key_ext_f32"], "key_ext_u8": K["key_ext_u8"]})
    sc.reindex()
    sc.write(tmp_path)
    assert (tmp_path / "key_frame.f32").stat().st_size == 4 * (n + 2)
    back = Scene.read(tmp_path)
    f = [x for x in back.actions[sc._doc["actions"][0]["name"]].fcurves if x.data_path == "location"][-1]
    assert f.key_arrays()[1].tolist() == [3, 4]


def test_keys_changed_since(sc):
    m = sc.mark()
    fc = list(sc.actions["RigAction"].fcurves)[0]
    fc.keyframe_points[0].co[1] = 2.0
    i = sc._doc["fcurves"].index(fc._rec)
    assert sc.changes_since(m, keys_only=True) == {i}
    sc.objects["Rig"].hide_render = True
    assert sc.keys_changed_since(m) is None
    m = sc.mark()
    sc.actions.new("x").fcurves.new("location")
    assert sc.keys_changed_since(m) is None
    assert sc.keys_changed_since(sc.mark()) == set()


def test_before_read_fires_before_writes_but_not_key_writes(sc):
    calls = []
    fc = list(sc.actions["RigAction"].fcurves)[0]
    sc.before_read = calls.append
    fc.keyframe_points.add(1)
    fc.keyframe_points[-1].co = (99.0, 1.0)
    fc.extrapolation = "LINEAR"
    sc.actions["RigAction"].fcurves.new("scale", index=2)
    assert calls == []
    sc.objects["Rig"]["mk_y"] = 2  # an ID property: the hook first
    assert calls and set(calls) == {("objects", "Rig")}
    for f, who in ((lambda: setattr(sc.objects["Goal"], "hide_render", True), ("objects", "Goal")),
                   (lambda: sc.objects["Goal"].constraints.new("IK"), ("objects", "Goal")),
                   (lambda: setattr(sc.objects["Goal"], "name", "Goal2"), ("objects", "Goal")),  # by its old name
                   (lambda: sc.objects.remove(sc.objects["Goal2"]), ("objects", "Goal2")),
                   (lambda: sc.objects.new("made", None), ("objects", "made"))):
        f()
        assert calls[-1] == who
    sc.objects["Pole"].name = "Pole2"
    sc.objects["Pole2"].location
    assert calls[-1] == ("objects", "Pole2")  # filed under its new name


def test_reads_in_the_keys_domain_are_hook_free(sc):
    calls = []
    sc.before_read = lambda who: calls.append(1)
    rig = sc.objects["Rig"]
    act = rig.animation_data.action
    fc = act.fcurves.find(act.fcurves[0].data_path, index=act.fcurves[0].array_index)
    _ = (fc.extrapolation, fc.mute, len(fc.modifiers), act.use_frame_range, rig.animation_data.action_influence,
         fc.keyframe_points[0].interpolation)
    fc.keyframe_points.foreach_get("co", np.empty(2 * len(fc.keyframe_points)))
    assert calls == []
    rig.location  # a stored value a frame change writes back
    assert calls == [1]


def test_remove_and_rename_in_a_freshly_read_scene():
    m = Scene.read(SMALL)
    m.objects.remove(m.objects["Rig"])
    m.armatures.remove(m.armatures["RigData"])
    assert "Rig" not in m.objects and m.objects.new("Rig", None).name == "Rig"
    m = Scene.read(SMALL)
    m.objects["Goal"].name = "Goal2"
    assert m.objects.new("Goal", None).name == "Goal"


@needs_rig
def test_matrix_basis_write_decomposes_as_blender(sc):
    for i, c in enumerate(CASES["matrix_basis_set"]):
        ob = sc.objects.new(f"mb{i}", None)
        ob.rotation_mode = c["mode"]
        for k in ("delta_location", "delta_scale", "delta_rotation_euler", "delta_rotation_quaternion"):
            setattr(ob, k, c[k])
        ob.rotation_euler = c["before"]["rotation_euler"]
        ob.rotation_quaternion = c["before"]["rotation_quaternion"]
        ob.matrix_basis = np.reshape(c["matrix"], (4, 4))
        for k, want in c["after"].items():
            assert list(getattr(ob, k)) == want, (c["mode"], i, k)  # Blender's bits
    with pytest.raises(Computed):
        ob.matrix_basis


def test_key_columns_and_put_keys(sc, tmp_path):
    F = sc._doc["fcurves"]
    fcs = [fc for a in sc.actions for fc in a.fcurves]
    idx = [fc.index for fc in fcs]
    assert [F[i] for i in idx] == [fc._rec for fc in fcs]
    fcs[1].keyframe_points[0].co = (1.0, 9.0)  # one curve written: from its own arrays
    cols = sc.key_columns(idx)
    for j, fc in enumerate(fcs):
        a, b = cols["key_start"][j], cols["key_start"][j + 1]
        f, v, ip = fc.key_arrays()
        assert cols["key_frame"][a:b].tolist() == np.asarray(f, np.float32).tolist()
        assert cols["key_value"][a:b].tolist() == np.asarray(v, np.float32).tolist()
        assert cols["key_interp"][a:b].tolist() == list(ip)
        e = cols["ext_start"][j]
        assert (e >= 0) == (fc._rec["ext"] is not None or (fc._own_or_none() is not None and (ip > 1).any()))
    m = sc.mark()
    cols2 = dict(cols, key_value=cols["key_value"] + 1)
    sc.before_read = lambda: pytest.fail("put_keys must not call before_read")
    sc.put_keys(idx, cols2)
    sc.before_read = None
    assert sc.keys_changed_since(m) == set(idx)
    again = sc.key_columns(idx)
    for k in ("key_start", "key_frame", "key_value", "key_interp", "ext_start", "key_ext_f32", "key_ext_u8"):
        assert np.array_equal(again[k], cols2[k]), k
    sc.write(tmp_path)
    back = Scene.read(tmp_path)
    assert np.array_equal(back.key_columns(idx)["key_value"], cols2["key_value"])


def test_material_slots_follow_materials(sc):
    face = sc.objects["Face"]
    slots = face.material_slots
    assert [(s.link, s.material.name) for s in slots] == [("DATA", "Skin"), ("OBJECT", "Paint")]
    slots[1].material = sc.materials["Skin"]
    assert face._rec["material_slots"][1]["material"] == "Skin"
    sc.materials["Skin"].name = "Skin2"
    assert [s.material.name for s in face.material_slots] == ["Skin2", "Skin2"]
    sc.materials.remove(sc.materials["Paint"])
    sc.materials.remove(sc.materials["Skin2"])
    assert [s.material for s in face.material_slots] == [None, None]
    with pytest.raises(TypeError):
        slots[0].material = sc.meshes["FaceData"]


def test_material_lit_hand_over(sc, tmp_path):
    m = sc.materials["Paint"]
    assert m.lit is None
    g = sc.generation
    m.lit = {"settings": {}, "tree": None}
    m.lit["keyed"] = []
    assert sc.generation == g
    m.name = "Paint2"
    assert sc.materials["Paint2"].lit == {"settings": {}, "tree": None, "keyed": []}
    sc.write(tmp_path)
    assert "keyed" not in (tmp_path / "scene.json").read_text()
    m.lit = None
    assert m.lit is None


def test_data_materials_and_slots(sc, tmp_path):
    face = sc.objects["Face"]
    me = face.data
    assert [m.name if m else None for m in me.materials] == me._rec["materials"] == ["Skin", "Skin"]
    paint = sc.materials["Paint"]
    me.materials.append(paint)
    assert me._rec["materials"] == ["Skin", "Skin", "Paint"]
    assert face.material_slots[2].link == "DATA" and face.material_slots[2].material is paint
    assert face._rec["props"]["active_material"] == {"id_type": "MATERIAL", "name": "Skin"}
    other = sc.objects.new("other", me)
    assert [s.material.name for s in other.material_slots] == ["Skin", "Skin", "Paint"]
    me.materials[0] = paint
    assert face.material_slots[0].material is paint and face.material_slots[1].material is paint  # 1: OBJECT
    assert face._rec["props"]["active_material"]["name"] == "Paint"
    me.materials.clear()
    assert len(me.materials) == 0 and len(face.material_slots) == 0
    cu = sc.curves.new("c", "CURVE")
    cu.materials.append(None)
    assert list(cu.materials) == [None] and cu._rec["materials"] == [None]
    sc.write(tmp_path)
    assert Scene.read(tmp_path).curves["c"]._rec["materials"] == [None]


def test_new_records_carry_only_the_fields_the_file_has(sc):
    for o in sc._doc["objects"]:
        o.pop("material_slots")
    e = sc.objects.new("e", None)
    assert "material_slots" not in e._rec


CON = json.loads((ROOT / "tests/data/native_model_constraints.json").read_text())  # Blender's is_valid, active


def test_constraint_validity_and_active_follow_blender():
    sc = Scene.read(SMALL)
    rig = sc.objects["Rig"]  # bones root, upper, ... tip
    bones = [b.name for b in rig.data.bones]
    own, other_bone = "tip", bones[0]
    goal = sc.objects["Goal"]
    other = sc.objects.new("other", rig.data)
    from mkmmd.native.model_objects import TARGET_RULE
    for t, r in CON["single"].items():
        if not isinstance(r, dict) or t not in TARGET_RULE and r["new"][0] is False:
            continue  # a type whose validity needs what is not recorded (kept as stored)
        pb = rig.pose.bones[own]
        c = pb.constraints.new(t)
        assert [c.is_valid, c.active] == r["new"], t
        if "target_empty" in r and t in TARGET_RULE:
            c.target = goal
            assert c.is_valid == r["target_empty"], t
            c.target = rig
            assert c.is_valid == r["target_self_armature"], t
            if "subtarget_bone" in r:
                c.subtarget = other_bone
                assert c.is_valid == r["subtarget_bone"], t
                c.subtarget = "nope"
                assert c.is_valid == r["subtarget_missing"], t
                c.subtarget = own
                assert c.is_valid == r["subtarget_self"], t
                c.subtarget = ""
            c.target = None
            assert c.is_valid == r["target_none"], t
        pb.constraints.remove(c)
    for t, r in CON["more"].items():
        if t.startswith("object_"):
            continue
        c = rig.pose.bones[own].constraints.new(t)
        c.target = other
        assert c.is_valid == r["other_armature_no_sub"], t
        c.subtarget = other_bone
        assert c.is_valid == r["other_armature_sub"], t
        c.target = goal
        c.subtarget = "anything"
        assert c.is_valid == r["empty_with_sub_text"], t
        if t == "IK":
            c.subtarget = ""
            c.pole_target = rig
            assert c.is_valid == r["pole_self_armature_no_sub"]
            c.pole_subtarget = "nope"
            assert c.is_valid == r["pole_sub_missing"]
            c.pole_target = None
            assert c.is_valid == r["pole_none"]
            c.target = rig
            c.subtarget = own
            assert c.is_valid == r["self_bone"]
    pb = rig.pose.bones[bones[1]]
    for t in ("COPY_LOCATION", "IK", "LIMIT_ROTATION"):
        pb.constraints.new(t)
    assert [c.active for c in pb.constraints] == CON["single"]["active_after_three"]
    e = sc.objects.new("e", None)
    c = e.constraints.new("COPY_LOCATION")
    assert [c.is_valid, c.active] == CON["single"]["object_new"]
    c.target = goal
    assert c.is_valid == CON["single"]["object_target_other"]
    c.target = e
    assert c.is_valid == CON["single"]["object_target_self"]


def test_spline_resolutions_follow_the_curve(sc):
    c = json.loads((ROOT / "tests/data/native_model_curves.json").read_text())
    cu = sc.curves.new("c", "CURVE")
    assert [cu.resolution_u, cu.resolution_v, cu.render_resolution_u] == c["new_curve"]
    cu.resolution_u, cu.resolution_v, cu.render_resolution_u = 12, 7, 5
    sp = cu.splines.new("NURBS")
    assert [sp.resolution_u, sp.resolution_v] == c["spline_new_after_curve_12_7"]
    assert [[s.resolution_u, s.resolution_v] for s in (cu.splines.new("POLY"), cu.splines.new("BEZIER"))] == \
        c["poly_bezier_new"]
    sp.resolution_u = 20
    cu.resolution_u = 3
    assert [s.resolution_u for s in cu.splines] == c["after_curve_resolution_u_3"]
    cu.resolution_v = 2
    assert [s.resolution_v for s in cu.splines] == c["after_curve_resolution_v_2"]
    cu.render_resolution_u = 9
    assert [s.resolution_u for s in cu.splines] == c["after_render_resolution_u_9"]



def test_watched_values_are_dropped_once_only_the_model_holds_them(sc):
    ob = sc.objects["Rig"]
    loc = ob.location
    fc = list(sc.actions["RigAction"].fcurves)[0]
    co = fc.keyframe_points[0].co
    sc.generation
    assert len(sc._watched) == 2
    g = sc.generation
    loc[0] = 3.0
    co[1] = 4.0
    assert sc.generation == g + 2
    del loc, co
    sc.generation
    assert not sc._watched
    loc = ob.location  # handed out again: watched again
    loc[1] = 5.0
    assert sc.generation > g + 2 and ob._rec["location"][1] != 5.0 or ob._flush() is None
    assert ob.location[1] == 5.0


def test_colour_management_and_units_follow_blender(sc):
    c = json.loads((ROOT / "tests/data/native_model_colour_units.json").read_text())
    vs = sc.scene.view_settings
    vs.view_transform = "Standard"
    vs.look = "High Contrast"
    vs.view_transform = "Filmic"
    assert vs.look == c["std_high_to_filmic"]
    vs.view_transform = "Raw"
    assert vs.look == c["to_raw"]
    vs.view_transform = "AgX"
    vs.look = "AgX - Punchy"
    vs.view_transform = "Standard"
    assert vs.look == c["agx_punchy_to_standard"]
    vs.look = "Very High Contrast"
    vs.view_transform = "AgX"
    assert vs.look == table().rules["colour"]["look_after_transform"]["look_after"]
    with pytest.raises(TypeError):
        vs.look = "High Contrast"  # not a look of AgX
    with pytest.raises(TypeError):
        vs.view_transform = "No such"
    if "unit_settings" in sc.scene._rec:
        u = sc.scene.unit_settings
        for system in ("IMPERIAL", "NONE", "METRIC"):
            u.system = system
            assert [u.length_unit, u.mass_unit, u.time_unit, u.temperature_unit] == c[system]
        u.length_unit = "CENTIMETERS"
        u.system = "IMPERIAL"
        assert u.length_unit == c["cm_then_imperial"]


def test_nla_strip_frames_follow_each_other_as_blender(sc):
    c = json.loads((ROOT / "tests/data/native_model_nla.json").read_text())
    act = sc.actions.new("a")
    g = act.fcurves.new("location", index=0)
    g.keyframe_points.add(2)
    g.keyframe_points[0].co = (10.0, 0.0)
    g.keyframe_points[1].co = (30.0, 1.0)
    ad = sc.objects.new("o", None).animation_data_create()
    for case in c["cases"]:
        st = ad.nla_tracks.new().strips.new("s", 5, act)
        assert {k: getattr(st, k) for k in c["fields"]} == c["initial"]
        for step in case:
            k, v = step["set"]
            setattr(st, k, v)
            got = {f: getattr(st, f) for f in c["fields"]}
            assert got == step["after"], (case, step)


@needs_rig
def test_nla_strip_animated_time_makes_its_curve_and_plays_by_it(sc):
    c = json.loads((ROOT / "tests/data/native_model_nla_curves.json").read_text())
    act = sc.actions.new("a")
    g = act.fcurves.new("location", index=0)
    g.keyframe_points.add(2)
    g.keyframe_points[0].co = (10.0, 0.0)
    g.keyframe_points[1].co = (30.0, 1.0)
    ad = sc.objects.new("o", None).animation_data_create()
    for case in c:
        st = ad.nla_tracks.new().strips.new("s", case["start"], act)
        st.scale = case["scale"]
        st.influence = 0.75
        for step in case["steps"]:
            f = step["set"]
            setattr(st, f.lstrip("-"), not f.startswith("-"))
            keys = ("co", "handle_left", "handle_right", "interpolation", "handle_left_type", "handle_right_type",
                    "easing")
            got = [{"data_path": fc.data_path, "array_index": fc.array_index, "extrapolation": fc.extrapolation,
                    "group": fc.group, "keys": [{a: getattr(k, a) if isinstance(getattr(k, a), str)
                                                 else list(getattr(k, a)) for a in keys} for k in fc.keyframe_points]}
                   for fc in st.fcurves]
            want = [dict(w, keys=[{a: x[a] for a in keys} for x in w["keys"]]) for w in step["curves"]]
            assert got == want, (case, step)
    from mkmmd import scn
    from mkmmd.native.scn_native import Scene as Native
    ns = Native.read(SMALL)
    src = ns.make("empty", "Src", None)
    ns.key(src, "location", 0, [10.0, 30.0], [0.0, 1.0], interp="LINEAR")
    e = ns.make("empty", "Played", None)
    st = e.animation_data_create().nla_tracks.new().strips.new("s", 5, src.animation_data.action)
    st.use_animated_time = True
    ns.key(st, "strip_time", 0, [5.0, 25.0], [30.0, 10.0], interp="LINEAR")  # the action played backward
    got = ns.sample(scn.Request().world(e), [5, 15, 25]).matrix_world(e)[:, 0, 3]
    np.testing.assert_allclose(got, [1.0, 0.5, 0.0], atol=1e-6)


def test_scene_objects_and_all_objects_in_blenders_order(sc):
    c = json.loads((ROOT / "tests/data/native_model_scene_objects.json").read_text())
    for o in list(sc.objects):
        sc.objects.remove(o)
    a, b, m, d, e = (sc.objects.new(n, None) for n in ("zeta", "alpha", "Mid", "beta", "_x"))
    A, B, C = (sc.collections.new(n) for n in "ABC")
    s = sc.scene.collection
    s.children.link(B)
    s.children.link(A)
    A.children.link(C)
    s.objects.link(a)
    B.objects.link(d)
    B.objects.link(m)
    A.objects.link(b)
    A.objects.link(d)
    C.objects.link(e)
    s.objects.link(e)
    assert [o.name for o in sc.scene.objects] == c["scene_objects"]
    assert [o.name for o in A.all_objects] == c["A_all"]


def test_modifier_inputs_drivers_and_foreign_pointers(sc):
    e = sc.objects.new("e", sc.meshes.new("m"))
    md = e.modifiers.new("Ribbon", "NODES")
    md["Socket_2"] = 0.5
    fc = md.driver_add('["Socket_2"]')
    assert (fc.data_path, fc.array_index) == ('modifiers["Ribbon"]["Socket_2"]', 0)
    assert fc.driver.expression == "0.5" and e.animation_data.drivers[0] is fc
    from mkmmd.native.model import Foreign
    nt = Foreign({"id_type": "NODETREE", "name": "mk_ribbon"})
    md.node_group = nt
    assert md._rec["props"]["node_group"] == {"id_type": "NODETREE", "name": "mk_ribbon"} and md.node_group == nt
    import types
    sock = [types.SimpleNamespace(in_out="INPUT", identifier="Socket_0", socket_type="NodeSocketGeometry",
                                  default_value=None),
            types.SimpleNamespace(in_out="INPUT", identifier="Socket_3", socket_type="NodeSocketFloat",
                                  default_value=0.25)]
    held = types.SimpleNamespace(id_type="NODETREE", name="mk_ribbon", interface=types.SimpleNamespace(items_tree=sock))
    md.node_group = held  # inputs as Blender gives them (golden bed_c 09_ribbons)
    assert md["Socket_3"] == 0.25 and md["Socket_3_use_attribute"] is False and md["Socket_2"] == 0.5
    assert md._rec["custom_defaults"]["Socket_3"] == 0.25 and "Socket_0" not in md._rec["custom"]
    sc.foreign["NODETREE"] = {"mk_ribbon": held}.get  # the backend's handle of a part's node group
    assert md.node_group is held
    sc.foreign.clear()
    assert md.driver_remove('["Socket_2"]') and len(e.animation_data.drivers) == 0


def test_shape_key_add_drops_the_empty_active_pointer(sc):
    ob = sc.objects.new("o", sc.meshes.new("m"))
    assert ob._rec["props"]["active_shape_key"] is None  # a new object without keys: as Blender's dump
    ob.shape_key_add(name="Basis")
    assert "active_shape_key" not in ob._rec["props"]


def test_rotation_mode_change_converts_as_blender(sc):
    c = json.loads((ROOT / "tests/data/native_model_rotation_mode.json").read_text())
    pb = sc.objects["Rig"].pose.bones["tip"]
    worst, exact = 0.0, 0
    for case in c:
        t = sc.objects.new("o", None) if case["where"] == "object" else pb
        t.rotation_mode = "XYZ"
        for k, v in case["before"].items():
            setattr(t, k, v)
        t.rotation_mode = case["from"]
        for k, v in case["before"].items():  # the channels as they were when the mode was `from`
            setattr(t, k, v)
        t.rotation_mode = case["to"]
        d = max(float(np.max(np.abs(np.asarray(list(getattr(t, k))) - v))) for k, v in case["after"].items())
        worst = max(worst, d)
        exact += d == 0
    assert worst == 0 and exact == len(c), (worst, exact)


def test_write_keys_many_matches_one_by_one():
    """The batch gives the bits of clear/add/foreach_set/update per curve (unsorted, near keys merged, Bezier, a
    cyclic curve, handle types), as one change."""
    rng = np.random.default_rng(3)
    specs = [(f'["k{c}"]', 0, "g") for c in range(5)]
    data = []
    for c in range(5):
        fr = rng.uniform(0, 50, 12)
        fr[3] = fr[2] + 0.004
        data.append((fr, rng.normal(size=12), ["BEZIER", "LINEAR", "CONSTANT"][c % 3] if c != 4 else
                     rng.choice([0, 1, 2], 12), None if c < 3 else ("AUTO", "AUTO")))
    out = []
    for batch in (False, True):
        s = Scene.read(SMALL)
        a = s.actions.new("kb")
        if batch:
            fcs = a.fcurves.new_many(specs)
        else:
            fcs = [a.fcurves.new(p, index=i, action_group=g) for p, i, g in specs]
        fcs[1].modifiers.new("CYCLES")
        g0 = s.generation
        if batch:
            s.write_keys_many([(fc, fr, v, ip, ht) for fc, (fr, v, ip, ht) in zip(fcs, data)])
            assert s.generation == g0 + 1
        else:
            for fc, (fr, v, ip, ht) in zip(fcs, data):
                kp = fc.keyframe_points
                kp.clear()
                kp.add(len(fr))
                kp.foreach_set("co", np.column_stack([fr, v]).reshape(-1))
                codes = s._codes["interpolation"]
                kp.foreach_set("interpolation", np.broadcast_to(codes[ip] if isinstance(ip, str) else ip, len(fr)))
                if ht is not None:
                    hc = s._codes["handle_type"]
                    kp.foreach_set("handle_left_type", [hc[ht[0]]] * len(fr))
                    kp.foreach_set("handle_right_type", [hc[ht[1]]] * len(fr))
                fc.update()
        out.append([[getattr(s._own[id(fc._rec)], k).copy() for k in Own.__slots__] for fc in fcs])
    for x, y in zip(*out):
        for p, q in zip(x, y):
            assert np.array_equal(p, q)
    assert len(out[1][0][0]) == 11  # the near key merged


def test_schema_fields_bone_collections_mmd_bone_hide(sc):
    """The scene file's armature `collections` (parents first), rest bone `hide`, pose bone `mmd_bone`."""
    ob = next(o for o in sc.objects if o.type == "ARMATURE")
    arm = ob.data
    names = [b.name for b in arm.bones]
    arm._rec["collections"] = [
        {"name": "top", "parent": None, "is_visible": True, "is_solo": False, "is_visible_effectively": True,
         "bones": names[:2]},
        {"name": "sub", "parent": "top", "is_visible": False, "is_solo": False, "is_visible_effectively": False,
         "bones": names[2:3]}]
    assert [c.name for c in arm.collections] == ["top"]
    top, sub = arm.collections_all
    assert sub.parent == top and top.children == [sub] and not sub.is_visible_effectively
    assert [b.name for b in top.bones] == names[:2]
    with pytest.raises(NotModelled):
        sub.is_visible = True
    assert arm.bones[0].hide is False
    pb = ob.pose.bones[0]
    pb._rec["mmd_bone"] = dict(table().record("pose_bone")["mmd_bone"], name_j="頭")
    assert pb.mmd_bone.name_j == "頭"


def test_camera_angles_in_float32_steps(sc):
    """Recorded (bed_e shots golden): lens 30, sensor 36 x 24: angle_y 0.7610128 in float32 (the float64 form gives
    one step less)."""
    cam = sc.cameras.new("c")
    cam.sensor_width, cam.sensor_height, cam.lens = 36.0, 24.0, 30.0
    assert np.float32(cam.angle_y) == np.float32(0.7610128)


def test_child_of_inverse_assignment_clears_pending(sc):
    """Recorded (Blender 4.2.3): a new Child Of has set_inverse_pending True, a setting leaves it, assigning
    inverse_matrix clears it."""
    e = sc.objects.new("e", None)
    c = e.constraints.new("CHILD_OF")
    assert c.set_inverse_pending is True
    c.use_scale_x = False
    assert c.set_inverse_pending is True
    c.inverse_matrix = np.eye(4)
    assert c.set_inverse_pending is False


def test_read_values_reads_what_store_values_stores(sc):
    slots = [("objects", "Rig", "location", 1), ("shape_keys", "FaceKeys", 'key_blocks["Smile"].value', 0),
             ("objects", "Rig", 'pose.bones["tip"].constraints["IK"].influence', 0),
             ("objects", "Rig", "hide_render", 0)]
    rig = sc.objects["Rig"]
    loc = rig.location  # a kept array: read through it
    sc.store_values(slots, [0.25, 1.25, 0.5, 1.0])
    g = sc.generation
    assert sc.read_values(slots).tolist() == [0.25, 1.25, 0.5, 1.0]
    loc[1] = 0.75
    assert sc.read_values(slots[:1])[0] == 0.75
    assert np.isnan(sc.read_values([("objects", "Rig", "mmd_root.nothing", 0), ("objects", "Nobody", "location", 0)])).all()
    assert sc.generation == g + 1  # only the in-place write counted


def test_read_hook_names_the_datablock_key(sc):
    """A two-argument hook gets `attr`: the datablock record's top-level key the read is under (a nested record's
    holder key); a change gets None; a one-argument hook keeps getting `who` only."""
    got = []
    sc.before_read = lambda who, attr: got.append((who, attr))
    rig = sc.objects["Rig"]
    rig.hide_render
    rig.pose.bones["tip"].constraints["IK"].influence
    rig["x"] = 1.0
    rig.location = (1.0, 2.0, 3.0)
    assert got[0] == (("objects", "Rig"), "hide_render")
    assert (("objects", "Rig"), "pose:constraints") in got
    assert got[-1] == (("objects", "Rig"), None)  # the change
    got.clear()
    rig.pose.bones["tip"].location
    assert got[-1] == (("objects", "Rig"), "pose:location")
    got.clear()
    rig.data.bones["tip"].head_local
    assert got[-1] == (("armatures", rig.data.name), "bones:head_local")
    one = []
    sc.before_read = lambda who: one.append(who)
    rig.hide_render
    assert one == [("objects", "Rig")]


def test_material_node_tree_and_diffuse_color_drivers(sc, tmp_path):
    """A material's `node_tree` owns drivers on its lit graph (written as Blender's dump: embedded "node_tree");
    `diffuse_color` is the lit settings' and drivable on the material itself."""
    m = sc.materials.new("mat")
    m.lit = {"settings": {"diffuse_color": [0.5, 0.25, 0.125, 1.0]}, "tree": {"links": [], "nodes": [
        {"name": "BSDF", "type": "BSDF_PRINCIPLED", "inputs": [{"name": "Base Color", "identifier": "Base Color",
                                                                 "value": [0.1, 0.2, 0.3, 1.0]},
                                                                {"name": "Metallic", "identifier": "Metallic",
                                                                 "value": 0.5}],
         "outputs": [{"name": "BSDF", "identifier": "BSDF", "value": None}]}]}}
    nt = m.node_tree
    assert nt.path_resolve('nodes["BSDF"].inputs[1].default_value') == 0.5
    fc = nt.driver_add('nodes["BSDF"].inputs[0].default_value', 2)
    assert fc.array_index == 2 and nt.animation_data.drivers[0] is fc
    m.driver_add("diffuse_color", 0)
    assert len(m.animation_data.drivers) == 1 and len(nt.animation_data.drivers) == 1
    sc.write(tmp_path)
    owners = [a["owner"] for a in Scene.read(tmp_path)._doc["anim"] if a["owner"]["collection"] == "materials"]
    assert sorted(o["embedded"] or "" for o in owners if o["name"] == "mat") == ["", "node_tree"]
    nt.nodes["BSDF"].inputs[1].default_value = 0.75
    assert m.lit["tree"]["nodes"][0]["inputs"][1]["value"] == 0.75
    with pytest.raises(NotInScene):
        sc.materials.new("bare").diffuse_color


def test_driver_target_on_the_scene(sc):
    """A SINGLE_PROP target may be the scene (Blender's dump: {"id_type": "SCENE", "name": ...}); its value is
    resolved on the scene's custom property."""
    sc.scene["mk_breathe"] = 0.25
    e = sc.objects.new("e", None)
    e["q"] = 0.0
    v = e.driver_add('["q"]').driver.variables.new()
    t = v.targets[0]
    t.id_type = "SCENE"
    t.id = sc.scene
    t.data_path = '["mk_breathe"]'
    assert t._rec["id"] == {"id_type": "SCENE", "name": sc.scene.name} and t.id is sc.scene
    sc._resolve_targets()
    assert t._rec["value"] == 0.25


def test_simple_expression_rule_matches_blender(sc, tmp_path):
    """Recorded (native_model_simple_rule): Blender's is_simple_expression of SCRIPTED drivers with variables m, a;
    the model's rule gives every recorded case (None nowhere), on read and in the written file."""
    case = json.loads((ROOT / "tests/data/native_model_simple_rule.json").read_text())
    e = sc.objects.new("e", None)
    got = {}
    for i, (ex, want) in enumerate(case.items()):
        e[f"q{i}"] = 0.0
        d = e.driver_add(f'["q{i}"]').driver
        for n in ("m", "a"):
            d.variables.new().name = n
        d.expression = ex
        got[ex] = d.is_simple_expression
    assert got == case
    d.expression = "m ** 2"
    sc.write(tmp_path)
    back = Scene.read(tmp_path).objects["e"].animation_data.drivers[-1].driver
    assert back._rec["is_simple_expression"] is False


def _fc_index(sc, fc):
    return next(i for i, r in enumerate(sc._doc["fcurves"]) if r is fc._rec)


def test_fcurves_touched_since(sc, tmp_path):
    act = sc.actions.new("touch")
    sc.objects["Spinner"].animation_data_create().action = act
    a, b = act.fcurves.new("location", index=0), act.fcurves.new("location", index=1)
    for f in (a, b):
        f.keyframe_points.add(2)
    mark = sc.mark()
    assert sc.fcurves_touched_since(mark) == set()
    c = act.fcurves.new("location", index=2)                  # made after the mark
    a.keyframe_points[0].co = (3.0, 1.0)                      # written after the mark
    want = {_fc_index(sc, a), _fc_index(sc, c)}
    assert sc.fcurves_touched_since(mark) == want
    ch = sc.changes_since(mark)
    assert ch["keys"] | ch["fcurves_new"] == want              # what the record-to-datablock map says too
    gone = _fc_index(sc, c)
    act.fcurves.remove(c)                                     # removed: its index names no curve of any action
    assert sc.fcurves_touched_since(mark) == want and all(gone not in x["fcurves"] for x in sc._doc["actions"])
    mod = b.modifiers.new("NOISE")
    mark = sc.mark()
    mod.strength = 2.0                                        # a curve's modifier written: the curve counts
    assert sc.fcurves_touched_since(mark) == {_fc_index(sc, b)}
    sc.write(tmp_path)
    back = Scene.read(tmp_path)                               # a mark at the restored state: nothing before it
    mark = back.mark()
    assert back.fcurves_touched_since(mark) == set()
    f = back.actions["touch"].fcurves.find("location", index=1)
    f.keyframe_points[1].co = (9.0, 2.0)
    assert back.fcurves_touched_since(mark) == {_fc_index(back, f)}
