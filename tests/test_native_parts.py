"""Parts merged without Blender (mkmmd/native/parts.py): fragments made here, as part_dump writes them."""
import copy
import json
import os

import numpy as np
import pytest

from mkmmd.native import parts as NP

IDENTITY = [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]


def _obj(name, kind, data=None, parent=None, colls=(), world=IDENTITY, constraints=()):
    return {"name": name, "type": kind, "data": data, "parent": parent, "parent_type": "OBJECT", "parent_bone": "",
            "parent_vertices": [0, 0, 0], "in_scene": True, "collections": list(colls), "rotation_mode": "XYZ",
            "location": [0.0, 0.0, 0.0], "rotation_euler": [0.0, 0.0, 0.0], "rotation_quaternion": [1.0, 0, 0, 0],
            "rotation_axis_angle": [0.0, 0, 1, 0], "scale": [1.0, 1.0, 1.0], "matrix_parent_inverse": list(IDENTITY),
            "matrix_world": list(world), "constraints": list(constraints), "modifiers": [], "pose": None,
            "custom": {}, "custom_ranges": {}, "custom_defaults": {},
            "props": {"name": name, "data": {"id_type": "MESH", "name": data} if data else None}}


def _fcurve(path, index, start, n, ext=None):
    return {"data_path": path, "array_index": index, "extrapolation": "CONSTANT", "mute": False, "group": None,
            "auto_smoothing": "NONE", "sampled": False, "keys": [start, n], "ext": ext, "modifiers": [],
            "discrete": False, "integer": False}


def make_part(folder, value, materials="by_name", images=None, kind="prop", material_ids=None):
    """A prop-like part: an empty `root` and a mesh object `x` under it (data `m`, shape keys `Key` whose `up` is driven
    by root's x location, a Damped Track at root), `x` keyed by the action `x_act` (two curves, the second Bezier),
    in its own collection `p` linked into the stage's `Props`; its keys hold `value` so two parts tell apart."""
    doc = {"format": 1, "fragment": True, "blender": "test", "file": "", "enums": {}}
    con = {"type": "DAMPED_TRACK", "name": "aim", "mute": False, "influence": 1.0, "target": "root", "subtarget": "",
           "props": {"target": {"id_type": "OBJECT", "name": "root"}}}
    xw = [1.0, 0, 0, 1.0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0]
    doc["objects"] = [_obj("root", "EMPTY", colls=["Props"]), _obj("x", "MESH", "m", "root", ["p"], xw, [con])]
    doc["armatures"], doc["curves"], doc["cameras"], doc["lights"] = [], [], [], []
    doc["meshes"] = [{"name": "m", "shape_keys": "Key", "vertices": 8, "custom": {}}]
    doc["shape_keys"] = [{"name": "Key", "user": {"id_type": "MESH", "name": "m"}, "use_relative": True,
                          "reference_key": "Basis", "eval_time": 0.0,
                          "blocks": [{"name": "Basis", "relative_key": "Basis"}, {"name": "up", "relative_key": "Basis"}]}]
    doc["actions"] = [{"name": "x_act", "id_root": "OBJECT", "frame_range": [1.0, 10.0], "use_frame_range": False,
                       "use_cyclic": False, "fcurves": [0, 1]}]
    doc["fcurves"] = [_fcurve("location", 0, 0, 2), _fcurve("location", 1, 2, 2, ext=0),
                      _fcurve('key_blocks["up"].value', 0, 4, 0)]
    var = {"name": "var", "type": "SINGLE_PROP", "targets": [{"id": {"id_type": "OBJECT", "name": "root"},
                                                              "data_path": "location.x", "value": 0.0}]}
    doc["anim"] = [
        {"owner": {"collection": "objects", "name": "x", "embedded": None}, "action": "x_act", "nla_tracks": [],
         "drivers": []},
        {"owner": {"collection": "shape_keys", "name": "Key", "embedded": None}, "action": None, "nla_tracks": [],
         "drivers": [{"fcurve": 2, "type": "SCRIPTED", "expression": "var", "variables": [var]}]}]
    doc["materials"] = ["paint"]
    doc["node_groups"] = []
    doc["collections"] = [
        {"name": "Props", "own": False, "children": ["p"], "objects": ["root"], "hide_render": False,
         "hide_viewport": False, "hide_select": False},
        {"name": "p", "own": True, "children": [], "objects": ["x"], "hide_render": False, "hide_viewport": False,
         "hide_select": False, "layer_collection": {"exclude": False, "hide_viewport": False, "holdout": False,
                                                     "indirect_only": True}}]
    arrays = {"key_frame": [np.array([1, 10, 1, 10], np.float32)],
              "key_value": [np.array([0, value, 0, -value], np.float32)],
              "key_interp": [np.array([1, 1, 2, 2], np.uint8)],
              "key_ext_f32": [np.full((2, 7), value, np.float32)],
              "key_ext_u8": [np.ones((2, 3), np.uint8)]}
    NP.Scene(doc, arrays).write(folder / "scene")
    meta = {"format": 1, "kind": kind, "name": "root", "root": "root", "root_world": list(IDENTITY),
            "objects": ["root", "x"], "materials": materials}
    if images is not None:                              # the maker's records: {name: filepath}, {material: mmd id}
        meta["images"], meta["material_ids"] = images, material_ids or {}
    (folder / "part.json").write_text(json.dumps(meta))
    return folder


def base():
    sc = NP.empty({"name": "Scene", "camera": None, "markers": []})
    sc.doc["collections"][0]["children"].append("Props")
    sc.doc["collections"].append({"name": "Props", "children": [], "objects": [], "hide_render": False,
                                  "hide_viewport": False, "hide_select": False})
    return sc


def by_name(doc, kind):
    return {e["name"]: e for e in doc[kind]}


def curve_values(sc, i):
    s, n = sc.doc["fcurves"][i]["keys"]
    return sc.array("key_value")[s:s + n].tolist()


def test_unique_takes_the_lowest_free_number_as_blender_does():
    # measured in Blender 4.2.3: x, x.001, x.003 taken -> x.002; a taken x.005 asked again -> its base's lowest
    assert NP.unique("x", {"x", "x.001", "x.003"}) == "x.002"
    assert NP.unique("y.005", {"y", "y.005"}) == "y.001"
    assert NP.unique("z", {"z.001"}) == "z"
    assert NP.unique("w", {"w", "w.999"}) == "w.001"


def test_isolate_renumbers_what_came_before_from_the_base():
    own = {"shape_keys": ["Key.012", "Key.013"], "objects": ["solo"]}
    before = {"shape_keys": {"Key", "Key.001", "Key.011"}, "objects": {"other"}}
    assert NP.isolate(own, before) == {"shape_keys": {"Key.012": "Key", "Key.013": "Key.001"}}


def test_two_fragments_merge_with_unique_names_and_their_references_followed(tmp_path):
    a = make_part(tmp_path / "a", 2.0)
    b = make_part(tmp_path / "b", 5.0)
    sc, m1 = NP.merge(base(), a)
    sc, m2 = NP.merge(sc, b, placement={"location": [3.0, 0.0, 0.0]})
    assert m1 == {}
    assert m2["objects"] == {"root": "root.001", "x": "x.001"}
    assert m2["meshes"] == {"m": "m.001"} and m2["shape_keys"] == {"Key": "Key.001"}
    assert m2["actions"] == {"x_act": "x_act.001"} and m2["collections"] == {"p": "p.001"}
    assert "materials" not in m2                                  # a library part's materials are shared by name
    d = sc.doc
    objs = by_name(d, "objects")
    x = objs["x.001"]
    assert (x["parent"], x["data"], x["collections"]) == ("root.001", "m.001", ["p.001"])
    assert x["constraints"][0]["target"] == "root.001"
    assert x["constraints"][0]["props"]["target"]["name"] == "root.001"
    assert x["props"]["data"]["name"] == "m.001"
    assert x["props"]["name"] == "x.001" and objs["root.001"]["props"]["name"] == "root.001"   # its stored name too
    assert by_name(d, "meshes")["m.001"]["shape_keys"] == "Key.001"
    assert by_name(d, "shape_keys")["Key.001"]["user"]["name"] == "m.001"
    anim = {(a["owner"]["collection"], a["owner"]["name"]): a for a in d["anim"]}
    assert anim[("objects", "x.001")]["action"] == "x_act.001"
    drv = anim[("shape_keys", "Key.001")]["drivers"][0]
    assert drv["variables"][0]["targets"][0]["id"]["name"] == "root.001"
    # the second part's curves point at its own keys, after the first's
    act = by_name(d, "actions")
    assert [curve_values(sc, i) for i in act["x_act"]["fcurves"]] == [[0.0, 2.0], [0.0, -2.0]]
    assert [curve_values(sc, i) for i in act["x_act.001"]["fcurves"]] == [[0.0, 5.0], [0.0, -5.0]]
    ext = d["fcurves"][act["x_act.001"]["fcurves"][1]]["ext"]
    assert sc.array("key_ext_f32")[ext].tolist() == [5.0] * 7
    assert d["fcurves"][drv["fcurve"]]["data_path"] == 'key_blocks["up"].value'
    # collections: the part's own added with its view layer settings, the stage's extended
    colls = by_name(d, "collections")
    assert colls["Props"]["objects"] == ["root", "root.001"] and colls["Props"]["children"] == ["p", "p.001"]
    assert colls["p.001"]["objects"] == ["x.001"]
    assert d["view_layers"][0]["layer_collections"]["p.001"]["indirect_only"] is True
    # the placement moves the part's root and every object with it
    assert objs["root.001"]["location"] == [3.0, 0.0, 0.0]
    assert np.allclose(np.reshape(objs["root.001"]["matrix_world"], (4, 4))[:3, 3], [3, 0, 0])
    assert np.allclose(np.reshape(x["matrix_world"], (4, 4))[:3, 3], [4, 0, 0])
    assert np.allclose(np.reshape(objs["x"]["matrix_world"], (4, 4))[:3, 3], [1, 0, 0])


def test_a_merged_scene_written_reads_back_the_same(tmp_path):
    sc, _ = NP.merge(base(), make_part(tmp_path / "a", 2.0))
    sc, _ = NP.merge(sc, make_part(tmp_path / "b", 5.0))
    sc.write(tmp_path / "merged")
    again = NP.Scene.read(tmp_path / "merged")
    rep = NP.compare(sc, again)
    assert rep["diffs"] == [] and rep["only_a"] == {} and rep["only_b"] == {}
    assert again.array("key_frame").shape == (8,) and again.array("key_ext_u8").shape == (4, 3)


def test_compare_names_what_differs(tmp_path):
    one, _ = NP.merge(base(), make_part(tmp_path / "a", 2.0))
    two, _ = NP.merge(base(), make_part(tmp_path / "b", 5.0))
    rep = NP.compare(one, two)
    paths = {(k, n, p.split(" ")[0]) for k, n, p, _, _ in rep["diffs"]}
    assert ("actions", "x_act", ".fcurves.location[0].key_value[1]") in paths
    by_kind = {k for k, *_ in rep["diffs"]}
    assert by_kind == {"actions"}


def test_a_models_materials_are_made_unique_a_librarys_shared(tmp_path):
    sc, _ = NP.merge(base(), make_part(tmp_path / "a", 1.0, materials="unique"))
    sc, m = NP.merge(sc, make_part(tmp_path / "b", 1.0, materials="unique"))
    assert m["materials"] == {"paint": "paint.001"}
    sc, m = NP.merge(sc, make_part(tmp_path / "c", 1.0, materials="by_name"))
    assert "materials" not in m and m["objects"]["root"] == "root.002"


def test_a_models_image_is_the_scenes_of_its_path_or_numbered_as_the_casts_append_names_it(tmp_path):
    sc, m = NP.merge(base(), make_part(tmp_path / "p", 1.0, "unique", {"skin.png": "/p/skin.png"}))
    assert "images" not in m
    member = {"hair.png": "/r/hair.png", "skin.png": "/r/skin.png"}      # its skin.png: another file of that name
    sc, m = NP.merge(sc, make_part(tmp_path / "r1", 1.0, "unique", member))
    assert m["images"] == {"skin.png": "skin.png.001"}
    sc, m = NP.merge(sc, make_part(tmp_path / "r2", 1.0, "unique", member))
    assert m["images"] == {"skin.png": "skin.png.002"}                    # hair.png: the first member's
    sc, m = NP.merge(sc, make_part(tmp_path / "lib", 1.0, "by_name", {"skin.png": "/lib/skin.png"}))
    assert "images" not in m                                              # a library's: shared by name
    assert sorted(sc.doc["images"]) == ["hair.png", "skin.png", "skin.png.001", "skin.png.002"]
    sc.write(tmp_path / "out")
    sc, m = NP.merge(NP.Scene.read(tmp_path / "out"), make_part(tmp_path / "r3", 1.0, "unique", member))
    assert m["images"] == {"skin.png": "skin.png.003"}                    # the paths kept by the scene file


def test_a_models_mmd_material_ids_follow_the_scenes_highest_as_the_casts_append_numbers_them(tmp_path):
    sc, m = NP.merge(base(), make_part(tmp_path / "a", 1.0, "unique", {}, "model", {"paint": 0}))
    assert m["material_ids"] == {"paint": 0}
    sc, m = NP.merge(sc, make_part(tmp_path / "b", 1.0, "unique", {}, "model", {"paint": 0}))
    assert m["material_ids"] == {"paint.001": 1}
    sc, m = NP.merge(sc, make_part(tmp_path / "c", 1.0, "unique", {}, "prop", {"paint": 3}))
    assert "material_ids" not in m                                        # an import's own, not a model's
    sc, m = NP.merge(sc, make_part(tmp_path / "d", 1.0, "unique", {}, "model", {"paint": 0}))
    assert m["material_ids"] == {"paint.003": 4}


def test_a_name_map_renames_first(tmp_path):
    sc, m = NP.merge(base(), make_part(tmp_path / "a", 1.0), name_map={"objects": {"root": "chair"}})
    assert m["objects"] == {"root": "chair"}
    objs = by_name(sc.doc, "objects")
    assert objs["x"]["parent"] == "chair" and by_name(sc.doc, "collections")["Props"]["objects"] == ["chair"]
    with pytest.raises(ValueError):
        NP.merge(sc, make_part(tmp_path / "b", 1.0), name_map={"objects": {"root": "chair"}})


def test_references_are_what_the_fragment_names_but_lacks(tmp_path):
    part = NP.Part.read(make_part(tmp_path / "a", 1.0))
    doc = copy.deepcopy(part.scene.doc)
    doc["objects"][1]["constraints"][0]["target"] = "elsewhere"
    doc["objects"][1]["constraints"][0]["props"]["target"]["name"] = "elsewhere"
    assert NP.references(doc) == {"objects": ["elsewhere"]}


def test_a_makers_return_value_comes_back_by_the_merged_names(tmp_path):
    returns = {"$tuple": [{"$id": ["objects", "root"]}, {"$id": ["collections", "p"]},
                          {"card": [1, 2], "meshes": [{"$id": ["objects", "x"]}]}]}
    sc, _ = NP.merge(base(), make_part(tmp_path / "a", 1.0))
    sc, m = NP.merge(sc, make_part(tmp_path / "b", 1.0))
    objs, colls = by_name(sc.doc, "objects"), by_name(sc.doc, "collections")
    got = NP.decode(returns, lambda coll, name: {"objects": objs, "collections": colls}[coll][name], m)
    assert isinstance(got, tuple) and got[0]["name"] == "root.001" and got[1]["name"] == "p.001"
    assert got[2]["card"] == [1, 2] and got[2]["meshes"][0]["name"] == "x.001"
    assert NP.rename_refs(returns, {"objects": {"x": "y"}})["$tuple"][2]["meshes"] == [{"$id": ["objects", "y"]}]


def test_the_part_caches_memo_keeps_keys_and_an_edited_maker_still_stales(tmp_path):
    src = tmp_path / "src"
    (src / "pkgx").mkdir(parents=True)
    (src / "pkgx" / "__init__.py").write_text("")
    mod = src / "pkgx" / "maker.py"
    mod.write_text("def make(a):\n    return a + 1\n")
    reach = [["pkgx.maker", "make"]]
    parts = tmp_path / "parts"
    parts.mkdir()
    meta = {"kind": "data", "key": NP.key("data", {"t": 1}, NP.code_of(reach, root=src)), "code_reach": reach}
    assert NP.fresh(meta, {"t": 1}, root=src, parts_dir=str(parts))
    assert (parts / NP.MEMO_FILE).exists()
    NP._MEMOS.clear()                                   # another build: the memo comes from the disk
    assert NP.fresh(meta, {"t": 1}, root=src, parts_dir=str(parts))
    st = mod.stat()
    mod.write_text("def make(a):\n    return a + 2\n")   # the same size: the time tells the edit
    os.utime(mod, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    NP._MEMOS.clear()
    assert not NP.fresh(meta, {"t": 1}, root=src, parts_dir=str(parts))
