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
    moved["joints"][3, 1, 10] += 1e-3                 # frame k 3 (body drawn), bone arm.L, its translation's y
    b = write_bake(tmp_path / "b.bake", moved)
    rep = D.diff(str(a), str(b))
    assert not rep["ok"]
    worst = rep["arrays"][0]
    assert worst["key"] == "joints/rig" and worst["status"] == "over" and worst["over"] == 1
    assert abs(worst["max"] - 1e-3) < 1e-6
    assert worst["where"] == f"frame {FRAME0 + 3} (k 3), 'arm.L', m[1][3]"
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


def test_a_matrix_differing_only_where_both_bakes_hide_the_object_is_its_own_class(tmp_path):
    """The director's ruling: a viewport-disabled object's matrix on frames both bakes hide it is "hidden" (counted,
    not failing); the same difference on a frame shown stays "over"."""
    rows = _rows()                                    # shown [1, 1, 0, 1]: frame k 2 hidden

    def bake(name, frame):
        r = dict(rows, lit_matrix=rows["lit_matrix"].copy())
        if frame is not None:
            r["lit_matrix"][frame, 9] += 0.5          # the translation's x
        folder = write_bake(tmp_path / name, r)
        doc = json.loads((folder / "bake.json").read_text())
        doc["lit"]["meshes"][0]["shown"] = doc["shown"][0]["offset"]   # the lit mesh's visibility: the node's row
        (folder / "bake.json").write_text(json.dumps(doc))
        return folder
    a = bake("a.bake", None)
    rep = D.diff(str(a), str(bake("hidden.bake", 2)))
    e = next(e for e in rep["arrays"] if e["key"] == "lit.meshes/body/matrix")
    assert (e["status"], rep["ok"], rep["counts"].get("hidden")) == ("hidden", True, 1)
    rep = D.diff(str(a), str(bake("shown.bake", 1)))
    e = next(e for e in rep["arrays"] if e["key"] == "lit.meshes/body/matrix")
    assert (e["status"], rep["ok"]) == ("over", False)


def test_an_armatures_joints_differing_only_where_nothing_it_deforms_is_drawn_are_hidden(tmp_path):
    """joints/ARM: "hidden" when every node of that armature is hidden in both bakes on the differing frames."""
    rows = _rows()                                    # node body (armature rig) shown [1, 1, 0, 1]
    a = write_bake(tmp_path / "a.bake", rows)

    def moved(name, frame):
        r = dict(rows, joints=rows["joints"].copy())
        r["joints"][frame, 0, 9] += 0.5
        return write_bake(tmp_path / name, r)
    e = next(e for e in D.diff(str(a), str(moved("h.bake", 2)))["arrays"] if e["key"] == "joints/rig")
    assert e["status"] == "hidden"
    e = next(e for e in D.diff(str(a), str(moved("s.bake", 3)))["arrays"] if e["key"] == "joints/rig")
    assert e["status"] == "over"


def test_a_ribbons_normals_are_their_own_class_only_where_its_positions_agree():
    """The ribbon maker's normals within 6e-4 where positions are within 2.4e-7 and counts agree: "ribbon normals";
    the same numbers on a mesh that is no ribbon, or with its positions further apart, stay "over"."""
    from types import SimpleNamespace
    doc = {"objects": [{"name": "r", "collections": ["Ribbons"], "text": False},
                       {"name": "w", "collections": ["Props"], "text": False}],
           "lit": {"meshes": [{"name": n, "why": "modifiers: nodes"} for n in ("r", "w")]}}
    X = SimpleNamespace(doc=doc)

    def entries(pos):
        out = []
        for n in ("r", "w"):
            out += [D._entry(f"lit.meshes/{n}/by_frame/attributes/normal", "over", max=5e-4),
                    D._entry(f"lit.meshes/{n}/by_frame/attributes/position", "within", max=pos),
                    D._entry(f"lit.meshes/{n}/by_frame/triangles", "equal", max=0.0)]
        return {e["key"]: e["status"] for e in D.ribbon_normals(X, X, out)}
    got = entries(1e-7)
    assert got["lit.meshes/r/by_frame/attributes/normal"] == "ribbon normals"
    assert got["lit.meshes/w/by_frame/attributes/normal"] == "over"
    assert entries(1.79e-7)["lit.meshes/r/by_frame/attributes/normal"] == "ribbon normals"   # bed_c's neon1_glow
    assert entries(3e-7)["lit.meshes/r/by_frame/attributes/normal"] == "over"


def test_a_difference_on_drawn_frames_is_measured_there_only(tmp_path):
    """joints/ARM over on a drawn frame and far more on a hidden one: still "over", its max and count from the drawn
    frame, the hidden one named in the note."""
    rows = _rows()                                    # node body (armature rig) shown [1, 1, 0, 1]
    a = write_bake(tmp_path / "a.bake", rows)
    r = dict(rows, joints=rows["joints"].copy())
    r["joints"][2, 0, 9] += 0.5                       # hidden frame
    r["joints"][3, 1, 10] += 1e-3                     # drawn frame
    e = next(e for e in D.diff(str(a), str(write_bake(tmp_path / "b.bake", r)))["arrays"] if e["key"] == "joints/rig")
    assert (e["status"], e["over"]) == ("over", 1)
    assert abs(e["max"] - 1e-3) < 1e-6 and e["where"].startswith(f"frame {FRAME0 + 3} (k 3)")
    assert e["note"].startswith("+1 frames")


def test_an_image_with_the_same_pixels_in_another_encoding_is_its_own_class(tmp_path):
    """A copied RGB PNG against Blender's RGBA re-pack (alpha 255 everywhere): "image: same pixels, other encoding",
    not failing; one pixel changed is a difference again."""
    from PIL import Image
    rows = _rows()
    a = write_bake(tmp_path / "a.bake", rows)
    b = write_bake(tmp_path / "b.bake", rows)
    px = np.random.default_rng(3).integers(0, 256, (5, 4, 3), np.uint8)
    for d in (a, b):
        (d / "images").mkdir(exist_ok=True)
    Image.fromarray(px, "RGB").save(a / "images" / "000_film.png")
    Image.fromarray(np.dstack([px, np.full((5, 4), 255, np.uint8)]), "RGBA").save(b / "images" / "000_film.png")
    rep = D.diff(str(a), str(b))
    assert rep["ok"] and rep["counts"].get(D.IMAGE_SAME) == 1
    px[2, 1, 0] ^= 1
    Image.fromarray(px, "RGB").save(a / "images" / "000_film.png")
    rep = D.diff(str(a), str(b))
    assert not rep["ok"] and any(e["key"] == "images/000_film.png" and e["status"] == "over" for e in rep["arrays"])


def _fan_bake(folder, ref, beta):
    """A bake of one lit mesh bending on a flat hexagon fan round vertex 0 (z = 0), its other vertices' fans their own;
    vertex 0's normal tilted by alpha 0.2 of its edges' mean angle, at `beta` of a turn round lnor from `ref`."""
    folder.mkdir()
    ang = np.radians(60.0 * np.arange(6))
    pos = np.concatenate([[[0.0, 0.0, 0.0]], np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1)]).astype(np.float32)
    tris = np.array([[0, 1 + i, 1 + (i + 1) % 6] for i in range(6)], np.uint32)
    corners, edges = [], []
    for v in range(7):                            # per vertex (fan) its corners (face, previous, next) and edges
        cs = [(f, int(t[(j - 1) % 3]), int(t[(j + 1) % 3])) for f, t in enumerate(tris) for j in range(3) if t[j] == v]
        corners.append(np.array(cs, np.uint32).ravel())
        edges.append(np.array(sorted({x for c in cs for x in c[1:]}), np.uint32))
    alpha = np.zeros(7, np.float32)
    alpha[0] = 0.2
    bend = np.stack([alpha, np.r_[beta, np.zeros(6)].astype(np.float32)], 1)
    blob, rec = bytearray(), {}

    def put(a, dt="<u4"):
        at = len(blob)
        blob.extend(np.ascontiguousarray(a, dt).tobytes())
        return at

    def lst(parts):
        return {"count": len(parts), "offsets": put(np.r_[0, np.cumsum([len(p) for p in parts])]),
                "items": put(np.concatenate(parts)), "size": int(sum(len(p) for p in parts))}
    rec["attributes"] = {"position": {"offset": put(pos, "<f4"), "comp": 3, "type": "f32"},
                         "fan": {"offset": put(np.arange(7)), "comp": 1, "type": "u32"},
                         "bend": {"offset": put(bend, "<f4"), "comp": 2, "type": "f32"}}
    rec["triangles"] = {"offset": put(tris), "count": 6}
    rec["bend"] = {"fans": 7, "center": put(np.arange(7)), "ref": put(np.r_[ref, np.zeros(6)]),
                   "other": put(np.r_[ref, np.zeros(6)]), "corners": lst(corners), "edges": lst(edges),
                   "faces": lst([np.array([f], np.uint32) for f in range(6)])}
    (folder / "lit.bin").write_bytes(bytes(blob))
    _affine(np.eye(4)[None]).astype("<f4").tofile(folder / "bake.bin")
    rec.update(name="fan", kind="static", vertices=7, matrix={"offset": 0, "frames": 1}, shown=None, morphs=None)
    (folder / "bake.json").write_text(json.dumps({"frames": 2, "frame0": 1, "lit": {"file": "lit.bin",
                                                                                   "meshes": [rec]}}))
    return folder


def test_a_bend_fit_on_another_edge_drawing_the_same_normals_is_its_own_class(tmp_path):
    """Two tables picking other edges of a flat fan (vertex 1 at beta 0, vertex 2 at 5/6 of a turn on: one direction)
    draw the same normals: class "bend fit: same normals"; one bending toward vertex 2 instead stays over."""
    a = _fan_bake(tmp_path / "a", 1, 0.0)
    rep = D.diff(a, _fan_bake(tmp_path / "b", 2, 5 / 6))
    bend = [e for e in rep["arrays"] if "/bend" in e["key"] and e["status"] not in ("equal", "within")]
    assert bend and rep["ok"] and all(e["status"] == D.BEND_SAME for e in bend)
    assert bend[0]["bend"]["max"] < 1e-4
    rep = D.diff(a, _fan_bake(tmp_path / "c", 2, 0.0))
    bend = [e for e in rep["arrays"] if e["key"] == "lit.meshes/fan/bend/ref"]
    assert not rep["ok"] and bend[0]["status"] == "over" and bend[0]["bend"]["max"] > 10.0
