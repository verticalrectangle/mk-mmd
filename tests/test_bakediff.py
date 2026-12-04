"""mkmmd.bakediff, the gate a bake written without Blender is held to: a small bake folder in the bake's layout (bake.json
with bake.bin and lit.bin, as mkmmd/blender/build/bake.py and bake_lit.py write them; those import bpy, so the files are
written here) compared with itself, with a copy that put its arrays elsewhere and shares its frame-by-frame geometry
otherwise, with one bone moved on one frame, and with one without an array."""
import json

import numpy as np

from mkmmd import bakediff as D

N, FRAME0 = 4, 101
BONES = ["root", "arm.L", "hand.L"]


def _affine(m):
    """(..., 4, 4) -> (..., 12): the top three rows, column by column (bake.affine)."""
    return np.swapaxes(m[..., :3, :], -1, -2).reshape(*m.shape[:-2], 12)


def _rows():
    rng = np.random.default_rng(7)
    M = np.tile(np.eye(4), (N, len(BONES), 1, 1))
    M[..., :3, 3] = rng.normal(size=(N, len(BONES), 3))
    cam = np.tile(np.eye(4), (N, 1, 1))
    cam[:, :3, 3] = rng.normal(size=(N, 3))
    curve = rng.normal(size=(5, 6)).astype(np.float32)
    return {"joints": _affine(M), "node": _affine(np.eye(4)[None]),
            "shown": np.array([1, 1, 0, 1], np.float32), "morphs": rng.random((N, 2)),
            "camera": np.concatenate([_affine(cam), np.full((N, 3), [50.0, 0.0, 0.1])], 1),
            "clip": np.tile([0.1, 100.0], (N, 1)), "curve": curve,
            "curve_tris": np.array([[0, 1, 2, 0], [2, 3, 4, 0]], np.float32),
            "lit_cam": np.tile([1, 3.0, 2.8, 0, 0, 1, 7.3, 36], (N, 1)),
            "lit_matrix": _affine(np.tile(np.eye(4), (N, 1, 1)) + np.arange(N)[:, None, None] * 0.01),
            "position": rng.normal(size=(3, 3)).astype(np.float32),
            "normal": np.tile([0.0, 1.0, 0.0], (3, 1)).astype(np.float32),
            "tris": np.array([[0, 1, 2]], np.uint32)}


def write_bake(folder, rows, reverse=False, shared=True, drop=()):
    """A bake folder: one armature, a still mesh with shape keys and visibility, a camera, a curve baked frame by frame
    (one geometry `shared` by every frame, else one a frame), a lit static mesh; arrays in bake.bin in the writer's
    order, or the other way round."""
    folder.mkdir()
    floats = []                                   # (name, array): bake.bin in this order
    per_frame = {"joints": "armature:rig", "shown": None, "morphs": "mesh:body", "camera": "camera:cam",
                 "clip": "camera:cam", "lit_cam": "camera:cam", "lit_matrix": "mesh:body"}
    names = ["joints", "node", "shown", "morphs", "camera", "clip", "lit_cam", "lit_matrix"]
    names += ["curve", "curve_tris"] if shared else [f"curve{k}" for k in range(N)] + ["curve_tris"]
    for name in reversed(names) if reverse else names:
        floats.append((name, rows["curve" if name.startswith("curve") and name != "curve_tris" else name]))
    at, size, marks = {}, 0, []
    for name, a in floats:
        a = np.ascontiguousarray(a, np.float32).ravel()
        at[name] = size
        if name in per_frame:
            marks.append([size, a.size // N] + ([per_frame[name]] if per_frame[name] else []))
        size += a.size
    np.concatenate([np.ascontiguousarray(a, np.float32).ravel() for _, a in floats]).astype("<f4").tofile(
        folder / "bake.bin")
    lit = {}
    blob = bytearray()
    order = (("position", "<f4"), ("normal", "<f4"), ("tris", "<u4"))
    for name, dt in reversed(order) if reverse else order:
        blob += b"\0" * (-len(blob) % 16)
        lit[name] = len(blob)
        blob += np.ascontiguousarray(rows[name], dt).tobytes()
    (folder / "lit.bin").write_bytes(bytes(blob))
    curve = [[at["curve"], 5, at["curve_tris"], 2]] if shared else \
        [[at[f"curve{k}"], 5, at["curve_tris"], 2] for k in range(N)]
    doc = {"version": 5, "fps": 60.0, "frame0": FRAME0, "frames": N, "duration": N / 60.0, "glb": "scene.glb",
           "outputs": [{"name": "main", "size": [64, 64]}], "cut": {}, "shots": [], "freezes": [],
           "armatures": [{"name": "rig", "bones": BONES, "offset": at["joints"]}],
           "nodes": [{"name": "body", "vertices": "local", "frames": 1, "offset": at["node"], "armature": "rig"}],
           "shown": [{"name": "body", "offset": at["shown"]}],
           "morphs": [{"name": "body", "count": 2, "offset": at["morphs"]}],
           "cameras": [{"name": "cam", "sensor": 36.0, "sensor_height": 24.0, "fit": "AUTO", "offset": at["camera"],
                        "clip_at": at["clip"]}],
           "by_frame": [{"name": "cable", "materials": ["cable"], "geoms": curve,
                         "frames": [0, 0, -1, 0] if shared else [0, 1, -1, 3]}],
           "objects": [], "blocks": [], "materials": {}, "rings": {"table": None, "points": {}, "errors": {}},
           "per_frame": marks,
           "lit": {"file": "lit.bin", "lights": [], "materials": {}, "groups": {}, "images": {}, "objects": {},
                   "cameras": {"cam": {"type": "PERSP", "offset": at["lit_cam"]}},
                   "meshes": [{"name": "body", "kind": "static", "materials": [None], "instance": None, "shown": None,
                               "matrix": {"offset": at["lit_matrix"], "frames": N}, "object_attrs": {},
                               "armature": None, "vertices": 3,
                               "attributes": {k: {"offset": lit[k], "comp": 3, "type": "f32"}
                                              for k in ("position", "normal")},
                               "triangles": {"offset": lit["tris"], "count": 1}, "slots": [[0, 0, 1]], "morphs": None,
                               "bend": None, "by_frame": None}],
                   "points": {}}}
    for key in drop:                              # ("morphs", 0): that record left out
        del doc[key[0]][key[1]]
    (folder / "bake.json").write_text(json.dumps(doc))
    return folder


def test_a_bake_is_its_own_and_its_rearranged_copys_equal(tmp_path):
    rows = _rows()
    a = write_bake(tmp_path / "a.bake", rows)
    b = write_bake(tmp_path / "b.bake", rows, reverse=True, shared=False)
    for other in (a, b):
        rep = D.diff(str(a), str(other))
        assert rep["ok"], [e for e in rep["arrays"] if e["status"] not in ("equal", "within")]
        keys = {e["key"] for e in rep["arrays"]}
        assert {"joints/rig", "lit.meshes/body/attributes/position", "by_frame/cable/vertices"} <= keys
    assert D.main([str(a), str(b)]) == 0


def test_a_bone_moved_on_one_frame_is_found_there(tmp_path, capsys):
    rows = _rows()
    a = write_bake(tmp_path / "a.bake", rows)
    moved = dict(rows, joints=rows["joints"].copy())
    moved["joints"][2, 1, 10] += 1e-3                 # frame k 2, bone arm.L, its translation's y
    b = write_bake(tmp_path / "b.bake", moved)
    rep = D.diff(str(a), str(b))
    assert not rep["ok"]
    worst = rep["arrays"][0]
    assert worst["key"] == "joints/rig" and worst["status"] == "over" and worst["over"] == 1
    assert abs(worst["max"] - 1e-3) < 1e-6
    assert worst["where"] == f"frame {FRAME0 + 2} (k 2), 'arm.L', m[1][3]"
    assert all(e["status"] == "equal" for e in rep["arrays"][1:])
    assert D.main([str(a), str(b), "--tol", "1e-2"]) == 0
    assert D.main([str(a), str(b)]) == 1
    assert "joints/rig" in capsys.readouterr().out


def test_a_missing_array_is_reported(tmp_path):
    rows = _rows()
    a = write_bake(tmp_path / "a.bake", rows)
    b = write_bake(tmp_path / "b.bake", rows, drop=[("morphs", 0)])
    rep = D.diff(str(a), str(b))
    assert not rep["ok"]
    missing = [e for e in rep["arrays"] if e["status"].startswith("missing")]
    assert [(e["key"], e["status"]) for e in missing] == [("morphs/body", "missing_in_b")]
    assert any(e["status"] == "marks" and e["key"] == "per_frame:morphs/body" for e in rep["arrays"])


def _write_glb(path):
    """A scene.glb of one mesh (one triangle's positions)."""
    import struct
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], "<f4").tobytes()
    doc = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(pos)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                          "min": [0, 0, 0], "max": [1, 1, 0]}],
           "meshes": [{"name": "body", "primitives": [{"attributes": {"POSITION": 0}}]}],
           "nodes": [{"name": "body", "mesh": 0}]}
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(pos))
                     + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(pos), 0x004E4942) + pos)


def test_a_bake_without_scene_glb_is_not_missing_its_entries(tmp_path):
    """The native build writes no scene.glb (what reads it writes it): only two bakes that both have one compare it."""
    rows = _rows()
    a = write_bake(tmp_path / "a.bake", rows)
    b = write_bake(tmp_path / "b.bake", rows)
    _write_glb(a / "scene.glb")
    assert any(k.startswith("glb/") for k in D.Bake(str(a)).arrays)
    rep = D.diff(str(a), str(b))
    assert rep["ok"] and not [e for e in rep["arrays"] if e["status"].startswith("missing")]
    (b / "scene.glb").write_bytes((a / "scene.glb").read_bytes()[:-4] + np.array([7.0], "<f4").tobytes())
    moved = D.diff(str(a), str(b))                    # both have one: compared, a moved vertex found
    assert not moved["ok"] and any(e["key"].startswith("glb/") and e["status"] == "over" for e in moved["arrays"])


def test_a_curve_hidden_on_another_frame_is_found(tmp_path):
    rows = _rows()
    a = write_bake(tmp_path / "a.bake", rows)
    b = write_bake(tmp_path / "b.bake", rows, shared=False)
    doc = json.loads((b / "bake.json").read_text())
    doc["by_frame"][0]["frames"] = [0, -1, -1, 3]
    (b / "bake.json").write_text(json.dumps(doc))
    rep = D.diff(str(a), str(b))
    bad = [e for e in rep["arrays"] if e["status"] not in ("equal", "within")]
    assert [e["key"] for e in bad] == ["by_frame/cable/shown"]
    assert bad[0]["where"].startswith(f"frame {FRAME0 + 1} (k 1)")


def test_mmd_tools_hashed_node_names_are_not_a_difference(tmp_path):
    rows = _rows()
    folders = []
    for name, node in (("a", "mmd_bind8739202477614"), ("b", "mmd_bind-9223363297650549922"),
                       ("c", "mmd_bind.000")):               # c: a part's deterministic rename
        f = write_bake(tmp_path / f"{name}.bake", rows)
        doc = json.loads((f / "bake.json").read_text())
        at = doc["morphs"][0]["offset"]               # a value held once: any float of bake.bin will do
        doc["lit"]["materials"]["skin"] = {"tree": {"nodes": [{"name": node}], "links": [[node, "Socket_0", "out", "x"]]},
                                           "anim": [{"node": node, "socket": "Socket_0", "io": "input", "size": 1,
                                                     "offset": at, "frames": 1}]}
        (f / "bake.json").write_text(json.dumps(doc))
        folders.append(f)
    for other in folders[1:]:
        rep = D.diff(str(folders[0]), str(other))
        assert rep["ok"], [e for e in rep["arrays"] if e["status"] not in ("equal", "within")]
        assert "lit.anim/material/skin/mmd_bind#0/input/Socket_0" in {e["key"] for e in rep["arrays"]}


def test_a_flat_polygon_triangulated_otherwise_is_the_same(tmp_path):
    """A curve's cap that Blender cuts one way and a native bake another (the same quad 0-1-2-3, split along either
    diagonal) is the same drawing; a triangle over other vertices is not."""
    rows = dict(_rows(), curve_tris=np.array([[0, 1, 2, 0], [0, 2, 3, 0]], np.float32))
    a = write_bake(tmp_path / "a.bake", rows)
    b = write_bake(tmp_path / "b.bake", dict(rows, curve_tris=np.array([[0, 1, 3, 0], [1, 2, 3, 0]], np.float32)))
    rep = D.diff(str(a), str(b))
    assert rep["ok"], [e for e in rep["arrays"] if e["status"] not in ("equal", "within")]
    tri = next(e for e in rep["arrays"] if e["key"] == "by_frame/cable/triangles")
    assert tri["status"] == "within" and "otherwise" in tri["note"]
    c = write_bake(tmp_path / "c.bake", dict(rows, curve_tris=np.array([[0, 1, 4, 0], [1, 2, 3, 0]], np.float32)))
    bad = [e for e in D.diff(str(a), str(c))["arrays"] if e["status"] == "over"]
    assert [e["key"] for e in bad] == ["by_frame/cable/triangles"]
