"""mkmmd.native.bake: a bake folder assembled without Blender from a scene file, a part's capture and mkr-rig's rows.

The fixture is made here: the scene file of mkr-rig's scene tests (a mesh with keyed and driven shape keys, a camera,
an armature, curves) with a shot table and the curves hidden, one part holding the mesh's capture (made-up arrays, a
material with a packed image) and a borrowed bake for what is not native (the view LUTs, the bend fit).
Needs the library and `mkr-rig` built with `bakerows` beside it (`MK_RIG_LIB`)."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from mkmmd.native import rig

ROOT = Path(__file__).resolve().parents[1]
SMALL = ROOT / "mkr/mkr-rig/tests/data/scene/small"
FPS, FRAME0, N = 30, 1, 1          # frame 1 of the small scene: its key Smile is 0 there, Frown 1


def _have_rig():
    try:
        return (rig.library_path().parent / "mkr-rig").is_file() and rig.lib() is not None
    except Exception:  # noqa: BLE001 - no library: skipped
        return False


pytestmark = pytest.mark.skipif(not _have_rig(), reason="libmkr_rig.so and mkr-rig (MK_RIG_LIB) not built")


class Blob:
    def __init__(self):
        self.b = bytearray()

    def put(self, a, dt):
        self.b += b"\0" * (-len(self.b) % 16)
        at = len(self.b)
        self.b += np.ascontiguousarray(a, dt).tobytes()
        return at


POS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)      # Face's 4 vertices (Blender axes)
NRM = np.tile(np.array([0, 1, 0], np.float32), (4, 1))
TRI = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
DELTAS = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3) + 1           # Smile, Frown


def _material():
    nodes = [
        {"name": "Out", "type": "OUTPUT_MATERIAL", "props": {"is_active_output": True}, "inputs": [], "outputs": [],
         "image": None, "group": None},
        {"name": "BSDF", "type": "BSDF_PRINCIPLED", "props": {}, "inputs": [], "outputs": [], "image": None,
         "group": None},
        {"name": "Tex", "type": "TEX_IMAGE", "props": {"interpolation": "Closest", "extension": "CLIP"}, "inputs": [],
         "outputs": [], "image": "zeta.png", "group": None},
    ]
    links = [["BSDF", "BSDF", "Out", "Surface"], ["Tex", "Color", "BSDF", "Base Color"]]
    return {"settings": {"diffuse_color": [0.5, 0.25, 0.125, 1.0], "use_nodes": True},
            "tree": {"nodes": nodes, "links": links}, "anim": [], "keyed": [], "receives_shadow": True}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from mkmmd.native import bake as NB
    tmp = tmp_path_factory.mktemp("native_bake")
    # ------------------------------------------------------------------ the scene: shot table, curves hidden
    scene = tmp / "scene"
    shutil.copytree(SMALL, scene)
    doc = json.loads((scene / "scene.json").read_text())
    for o in doc["objects"]:
        if o["type"] == "CURVE":
            o["hide_render"] = o["props"]["hide_render"] = True
    shots = [{"name": "s1", "from": FRAME0, "to": FRAME0 + N, "cameras": {"main": "Cam"}}]
    doc["scene"]["custom"] = {"mk_shots": json.dumps(shots), "mk_frame0": FRAME0}
    (scene / "scene.json").write_text(json.dumps(doc))
    (tmp / "proj").mkdir()
    (tmp / "proj/mk.toml").write_text(f'[project]\nfps = {FPS}\nframe0 = {FRAME0}\nduration = {N / FPS}\n\n'
                                      '[[output]]\nname = "main"\nsize = [64, 48]\n')
    # ------------------------------------------------------------------ the part: Face's capture
    part = tmp / "part"
    (part / "meshes/000").mkdir(parents=True)
    (part / "images").mkdir()
    (part / "images/000_zeta.png").write_bytes(b"\x89PNG fixture")
    blob = Blob()
    geom = {"vertices": 4, "attributes": {"position": {"offset": blob.put(POS @ NB.AXES3.T, "<f4"), "comp": 3,
                                                       "type": "f32"},
                                          "normal": {"offset": blob.put(NRM, "<f4"), "comp": 3, "type": "f32"}},
            "triangles": {"offset": blob.put(TRI, "<u4"), "count": 2}, "slots": [[0, 0, 2]],
            "morphs": {"names": ["Smile", "Frown"], "index": [1, 2], "deltas": blob.put(DELTAS, "<f4"), "count": 2}}
    (part / "lit.bin").write_bytes(bytes(blob.b))
    lit = {"file": "lit.bin", "meshes": [{"name": "Face", "kind": "static", "why": None, "materials": ["Mat"],
                                          "armature": None, "geom": geom, "object_reads": []}],
           "materials": {"Mat": _material()}, "groups": {},
           "images": {"zeta.png": {"file": "images/000_zeta.png", "colorspace": "sRGB", "alpha_mode": "STRAIGHT",
                                   "float": False, "size": [1, 1], "source": "FILE", "format": "PNG",
                                   "missing": False}},
           "node_objects": []}
    (part / "lit.json").write_text(json.dumps(lit))
    (part / "part.json").write_text(json.dumps({"kind": "prop", "name": "face", "root": "Face", "objects": ["Face"],
                                                "meshes": {"Face": "meshes/000"}, "materials": "by_name",
                                                "renamed": {}}))
    mesh = {"arrays": {"position": {"offset": 0, "dtype": "<f4", "shape": [4, 3]}}}
    (part / "meshes/000/mesh.json").write_text(json.dumps(mesh))
    (part / "meshes/000/mesh.bin").write_bytes(POS.tobytes())
    face = next(o for o in doc["objects"] if o["name"] == "Face")
    fkeys = next(k for k in doc["shape_keys"] if k["name"] == "FaceKeys")
    arrays = {k: {"file": f, "dtype": d, "shape": [0] + ([7] if k == "key_ext_f32" else [3] if k == "key_ext_u8"
                                                         else [])}
              for k, f, d in (("key_frame", "key_frame.f32", "float32"), ("key_value", "key_value.f32", "float32"),
                              ("key_interp", "key_interp.u8", "uint8"), ("key_ext_f32", "key_ext.f32", "float32"),
                              ("key_ext_u8", "key_ext.u8", "uint8"))}
    frag = {"objects": [face], "meshes": [m for m in doc["meshes"] if m["name"] == "FaceData"], "shape_keys": [fkeys],
            "armatures": [], "curves": [], "cameras": [], "lights": [], "actions": [], "anim": [], "fcurves": [],
            "collections": [], "materials": ["Mat"], "node_groups": [], "images": ["zeta.png"], "arrays": arrays}
    (part / "scene").mkdir()
    (part / "scene/scene.json").write_text(json.dumps(frag))
    # ------------------------------------------------------------------ the borrowed bake: LUTs, Face's bend fit
    borrow = tmp / "borrow"
    borrow.mkdir()
    for f in ("view_lut.bin", "looks_lut.bin"):
        (borrow / f).write_bytes(b"\0" * 64)
    bb = Blob()
    bend = {"fans": 1, "center": bb.put([0], "<u4"), "ref": bb.put([1], "<u4"), "other": bb.put([3], "<u4"),
            **{k: {"count": 1, "offsets": bb.put([0, 2], "<u4"), "items": bb.put([7, 8], "<u4"), "size": 2}
               for k in ("corners", "edges", "faces")}}
    battrs = {"fan": {"offset": bb.put(np.zeros(4), "<u4"), "comp": 1, "type": "u32"},
              "bend": {"offset": bb.put(np.full((4, 2), 0.25), "<f4"), "comp": 2, "type": "f32"}}
    (borrow / "lit.bin").write_bytes(bytes(bb.b))
    lut = {"n": 2, "lo": -1.0, "hi": 1.0, "zero": [0.0, 0.0, 0.0], "floor": [0.0, 0.0, 0.0]}
    bdoc = {"nodes": [], "by_frame": [], "workbench": {"studio": "Default"},
            "looks": {"lut": dict(lut, file="looks_lut.bin")},
            "lit": {"view": {"transform": "Standard", "lut": {"file": "view_lut.bin", "n": 2, "lo": -1.0, "hi": 1.0},
                             "zero": lut["zero"], "floor": lut["floor"]},
                    "film": {}, "render": {}, "eevee": {}, "world": None,
                    "materials": {}, "groups": {}, "images": {},
                    "meshes": [{"name": "Face", "kind": "static", "materials": ["Mat"], "vertices": 4,
                                "attributes": battrs, "bend": bend}]}}
    (borrow / "bake.json").write_text(json.dumps(bdoc))
    out = tmp / "out.bake"
    rep = NB.assemble(scene, [part], out, project=tmp / "proj", borrow=borrow, bend=False)
    return {"out": out, "rep": rep, "doc": json.loads((out / "bake.json").read_text()), "scene": scene,
            "part": part, "borrow": borrow, "tmp": tmp}


def _dump(folder, pos, cv, faces, edges, corner_edge, cn, shapes=None, materials=("Mat",)):
    """A mesh dump (format 2) of the arrays given."""
    tri = [[f + i for i in (0, 1, 2)] for f in faces[:-1]]
    arrays = {"position": np.asarray(pos, "<f4"), "edge_verts": np.asarray(edges, "<u4"),
              "corner_vert": np.asarray(cv, "<u4"), "corner_edge": np.asarray(corner_edge, "<u4"),
              "face_offsets": np.asarray(faces, "<u4"), "tri_corners": np.asarray(tri, "<u4"),
              "tri_face": np.arange(len(tri), dtype="<u4"), "corner_normal": np.asarray(cn, "<f4")}
    if shapes is not None:
        arrays["shape_key_position"] = np.asarray(shapes, "<f4")
    folder.mkdir(parents=True)
    spec, raw = {}, bytearray()
    for k, a in arrays.items():
        raw += b"\0" * (-len(raw) % 16)
        spec[k] = {"offset": len(raw), "dtype": a.dtype.str, "shape": list(a.shape)}
        raw += a.tobytes()
    (folder / "mesh.bin").write_bytes(bytes(raw))
    (folder / "mesh.json").write_text(json.dumps({
        "format": 2, "object": folder.name, "mesh": folder.name, "vertices": len(pos), "edges": len(edges),
        "faces": len(faces) - 1, "corners": len(cv), "triangles": len(tri), "normals_domain": "CORNER",
        "materials": list(materials), "uv_maps": [], "attributes": [], "vertex_groups": [], "arrays": spec}))


QUAD = dict(cv=[0, 1, 2, 0, 2, 3], faces=[0, 3, 6], edges=[[0, 1], [1, 2], [2, 0], [2, 3], [3, 0]],
            corner_edge=[0, 1, 2, 2, 3, 4])


def _arr(out, spec, n, comp, dt):
    return np.fromfile(out / "lit.bin", dt, n * comp, offset=spec).reshape(n, comp)


def test_static_arrays_are_the_parts_and_the_moving_keys_rows(built):
    out, doc = built["out"], built["doc"]
    face = next(m for m in doc["lit"]["meshes"] if m["name"] == "Face")
    a = face["attributes"]
    assert np.array_equal(_arr(out, a["position"]["offset"], 4, 3, "<f4"), (POS @ np.array(
        [[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]).T).astype(np.float32))
    assert np.array_equal(_arr(out, a["normal"]["offset"], 4, 3, "<f4"), NRM)
    assert np.array_equal(_arr(out, face["triangles"]["offset"], 2, 3, "<u4"), TRI)
    # the rows kept are those of the keys some frame of the clip gives a value other than 0, in the part's order
    vals = rig.open(built["scene"]).sample(np.arange(FRAME0, FRAME0 + N, dtype=float),
                                           shape_keys=["FaceKeys"])["shape_keys"]["FaceKeys"]
    assert np.all(vals[:, 1] == 0) and np.all(vals[:, 2] != 0)
    live, names = [1], ["Frown"]
    assert face["morphs"]["names"] == names
    got = np.fromfile(out / "lit.bin", "<f4", len(live) * 12, offset=face["morphs"]["deltas"]).reshape(-1, 4, 3)
    assert np.array_equal(got, DELTAS[live])
    # the bend fit is the borrowed bake's, bytes and counts
    b = face["bend"]
    assert b["fans"] == 1 and b["corners"]["size"] == 2
    assert np.array_equal(np.fromfile(out / "lit.bin", "<u4", 2, offset=b["edges"]["items"]), [7, 8])
    assert np.array_equal(_arr(out, a["bend"]["offset"], 4, 2, "<f4"), np.full((4, 2), 0.25, np.float32))


def test_records_materials_and_images(built):
    out, doc = built["out"], built["doc"]
    assert doc["frames"] == N and doc["frame0"] == FRAME0 and doc["fps"] == FPS
    assert doc["cut"] == {"main": [{"shot": "s1", "from": 0.0, "to": round(N / FPS, 4), "camera": "Cam"}]}
    assert [c["name"] for c in doc["cameras"]] == ["Cam"] and doc["cameras"][0]["sensor"] == 36.0
    assert [n["name"] for n in doc["nodes"]] == ["Face"] and doc["nodes"][0]["vertices"] == "local"
    assert [m["name"] for m in doc["morphs"]] == ["Face"] and doc["morphs"][0]["count"] == 2
    obj = {o["name"]: o for o in doc["objects"]}
    assert set(obj) == {"Face"}                          # the curves are hidden and keyed nowhere: no look sorts them
    assert obj["Face"]["baked"] == "glb" and obj["Face"]["materials"] == ["Mat", "Mat"]
    assert obj["Face"]["shows"] == [[0, N]]
    # Workbench: the texture the Principled BSDF's Base Color shows is the glb's
    assert doc["materials"]["Mat"] == {"alpha": 1.0, "color": [0.5, 0.25, 0.125], "texture": "glb",
                                       "image": "zeta.png", "cutoff": True, "premul": False, "srgb": True,
                                       "closest": True, "extension": "CLIP"}
    im = doc["lit"]["images"]["zeta.png"]
    assert im["file"] == "images/000_zeta.png" and (out / im["file"]).read_bytes() == b"\x89PNG fixture"
    assert doc["lit"]["materials"]["Mat"]["tree"]["nodes"][2]["image"] == "zeta.png"
    assert built["rep"]["borrowed"]["(v) bend fit"] == ["Face"]


def test_rows_written_by_mkr_rig(built):
    out, doc = built["out"], built["doc"]
    marks = {tuple(m[2:]) for m in doc["per_frame"]}
    assert ("camera:Cam",) in marks
    face = next(m for m in doc["lit"]["meshes"] if m["name"] == "Face")
    rows = np.fromfile(out / "bake.bin", "<f4", N * len(face["morphs"]["names"]), offset=4 * face["morphs"]["values"])
    assert np.isfinite(rows).all() and np.any(rows != 0)
    assert not (out / "scene.glb").exists() and (out / "view_lut.bin").is_file()


def test_without_a_borrowed_bake_what_it_still_needs_is_named(built, tmp_path):
    from mkmmd.native import bake as NB
    with pytest.raises(NB.AssembleError, match=r"not native yet"):
        NB.assemble(built["scene"], [built["part"]], tmp_path / "x.bake", project=built["tmp"] / "proj",
                    borrow=None, bend=False, rows=False)


def test_a_stage_mesh_splits_its_vertices_where_its_corners_differ(tmp_path):
    """bake_lit._geom natively: corners of one vertex with other normals are other vertices, numbered by the mesh's
    vertex then the first corner; Generated from the vertices' float32 bounds (an empty axis scaled by 1)."""
    from mkmmd.native import bake as NB
    cn = [[0, 0, 1]] * 3 + [[0, 0.6, 0.8]] * 3                   # two triangles of a quad, folded along 0-2
    _dump(tmp_path / "Quad", POS, cn=cn, **QUAD)
    g = NB._geom(NB._Dump(tmp_path / "Quad"), set(), 1)
    assert g["src"].tolist() == [0, 0, 1, 2, 2, 3]
    assert g["tris"].tolist() == [[0, 2, 3], [1, 4, 5]]
    assert np.array_equal(g["attrs"]["normal"], (np.array(cn)[g["first"]] @ NB.AXES3.T).astype(np.float32))
    gen = (POS[g["src"]] - [0.5, 0.5, 0.0]) / [0.5, 0.5, 1.0] * 0.5 + 0.5
    assert np.array_equal(g["attrs"]["generated"], gen.astype(np.float32))


def test_a_handed_over_mesh_is_drawn_from_its_dump(built, tmp_path):
    """A mesh in the scene's hand-over (<scene>/handover/) is the stage's: its record is made from its dump (positions,
    triangles, the rows of the keys the clip moves), not taken from its part nor from the borrowed bake."""
    from mkmmd.native import bake as NB
    scene = tmp_path / "scene"
    shutil.copytree(built["scene"], scene)
    moved = POS + [0.0, 0.0, 0.5]
    shapes = [moved, moved + DELTAS[0], moved + DELTAS[1]]          # FaceKeys: Basis, Smile, Frown
    _dump(scene / "handover/meshes/Face", moved, cn=[[0, 0, 1]] * 6, shapes=shapes, **QUAD)
    (scene / "handover/materials.json").write_text("{}")
    (scene / "handover/handover.json").write_text(json.dumps({"meshes": ["Face"], "materials": []}))
    out = tmp_path / "out.bake"
    rep = NB.assemble(scene, [built["part"]], out, project=built["tmp"] / "proj", borrow=built["borrow"],
                      bend=False, rows=False)
    assert rep["native"]["stage meshes (iii)"] == ["Face"]
    static = out.with_name(out.name + ".static")
    doc = json.loads((static / "bake.json").read_text())
    face = next(m for m in doc["lit"]["meshes"] if m["name"] == "Face")
    assert face["vertices"] == 4 and face["materials"] == ["Mat"] and face["morphs"]["names"] == ["Frown"]
    pos = np.fromfile(static / "lit.bin", "<f4", 12, offset=face["attributes"]["position"]["offset"]).reshape(4, 3)
    assert np.array_equal(pos, (moved @ NB.AXES3.T).astype(np.float32))
    deltas = np.fromfile(static / "lit.bin", "<f4", 12, offset=face["morphs"]["deltas"]).reshape(4, 3)
    assert np.array_equal(deltas, (DELTAS[1].astype(float) @ NB.AXES3.T).astype(np.float32))
    tris = np.fromfile(static / "lit.bin", "<u4", 6, offset=face["triangles"]["offset"]).reshape(2, 3)
    assert tris.tolist() == [[0, 1, 2], [0, 2, 3]]


def test_a_ribbons_constants_are_read_off_its_node_group_graph():
    """members_in.json's "ribbons" entry (the walk's by-frame ribbon maker): the numbers ribbon_nodes.tree stored in
    the group's nodes, from any capture of it (the whole-scene capture of a Blender build has no part table)."""
    from types import SimpleNamespace
    from mkmmd.native import bake as NB

    def node(name, kind, ins, **props):
        return {"name": name, "bl_idname": kind, "props": props,
                "inputs": [{"identifier": i, "linked": lk, "value": v} for i, lk, v in ins]}

    def math(name, op, value):                      # operand 0 linked, operand 1 stored
        return node(name, "ShaderNodeMath", [("Value", True, 0.5), ("Value_001", False, value)], operation=op)
    tree = {"nodes": [node("Circle", "GeometryNodeCurvePrimitiveCircle", [("Resolution", False, 7)]),
                      node("Resample", "GeometryNodeResampleCurve", [("Curve", True, None), ("Count", True, 10)]),
                      math("Count", "ADD", 1.0), math("Ceil", "CEIL", 0.5), math("Step", "DIVIDE", 0.02),
                      node("Sub", "GeometryNodeSubdivideCurve", [("Curve", True, None), ("Cuts", True, 1)]),
                      math("Cuts", "MULTIPLY", 3.0), math("Near", "LESS_THAN", 0.03125),
                      math("Radius", "MULTIPLY", 0.03), math("Cap", "MULTIPLY", 1.5), math("Floor", "MAXIMUM", 1e-6),
                      node("Profile", "GeometryNodeTransform", [("Geometry", True, None), ("Scale", False, [0.5, 1, 1])]),
                      node("Mat", "GeometryNodeSetMaterial", [("Geometry", True, None)]),
                      node("Mat.001", "GeometryNodeSetMaterial", [("Geometry", True, None)]),
                      node("Length", "GeometryNodeSplineLength", [])],
            "links": [[a, "Value", b, s] for a, b, s in (("Count", "Resample", "Count"), ("Ceil", "Count", "Value"),
                                                         ("Step", "Ceil", "Value"), ("Length", "Step", "Value"),
                                                         ("Resample", "Sub", "Curve"), ("Cuts", "Sub", "Cuts"),
                                                         ("Near", "Cuts", "Value"), ("Length", "Near", "Value"),
                                                         ("Cap", "Floor", "Value"), ("Radius", "Cap", "Value"),
                                                         ("Length", "Radius", "Value"))]}
    rec = {"interface": [["INPUT", "Geometry", "Socket_0", "NodeSocketGeometry", None],
                         ["INPUT", "Tail", "Socket_7", "NodeSocketFloat", 0.0],
                         ["INPUT", "Grow", "Socket_9", "NodeSocketFloat", 1.0],
                         ["INPUT", "Thick", "Socket_4", "NodeSocketFloat", 1.0]], "tree": tree}
    capture = SimpleNamespace(meta={"kind": "scene"})
    o = {"name": "r_ribbon", "modifiers": [{"type": "NODES", "name": "Ribbon",
                                            "props": {"node_group": {"name": "mk_ribbon_r"}}}]}
    assert NB._ribbon(o, {"mk_ribbon_r": (capture, rec)}) == {
        "resolution": 7, "half": 0.03, "aspect": 0.5, "spacing": 0.02, "near": 0.03125, "cap": 1.5, "cap_cuts": 3,
        "materials": 2, "inputs": {"Tail": "Socket_7", "Grow": "Socket_9", "Thick": "Socket_4"}, "modifier": "Ribbon"}
    with pytest.raises(NB.AssembleError, match="no capture holds its node group"):
        NB._ribbon(o, {})


def test_a_camera_alone_written_into_the_bake_is_a_whole_bake(built, tmp_path):
    """The camera-only bake (mkmmd.native.camerabake: a camera's rows walked alone into a copy of the bake) of a scene
    whose camera moved and changed its lens is the whole bake of that scene, to the bit."""
    from mkmmd import bakediff as D
    from mkmmd.native import bake as NB
    from mkmmd.native import camerabake as CB
    scene = tmp_path / "scene"
    shutil.copytree(built["scene"], scene)
    doc = json.loads((scene / "scene.json").read_text())
    cam = next(o for o in doc["objects"] if o["name"] == "Cam")
    cam["location"] = [0.5, -7.0, 2.25]
    cam["matrix_world"][3], cam["matrix_world"][7], cam["matrix_world"][11] = cam["location"]
    data = next(c for c in doc["cameras"] if c["name"] == cam["data"])
    data["props"]["lens"] = 50.0
    (scene / "scene.json").write_text(json.dumps(doc))
    whole = tmp_path / "whole" / "out.bake"
    whole.parent.mkdir()
    NB.assemble(scene, [built["part"]], whole, project=built["tmp"] / "proj", borrow=built["borrow"], bend=False)
    short = tmp_path / "short" / "out.bake"
    short.parent.mkdir()
    shutil.copytree(built["out"], short)
    shutil.copy(built["out"].parent / "walk.json", short.parent / "walk.json")
    before = (short / "bake.bin").read_bytes()
    rep, keys = CB.write(str(short), str(scene), ["Cam"])
    assert rep["cameras"] == ["Cam"] and keys == []
    assert (short / "bake.bin").read_bytes() != before
    got = D.diff(str(short), str(whole), ["0"])
    bad = [e for e in got["arrays"] if e["status"] not in ("equal", "within") + D.CLASSES
           and not e["key"].endswith("_lut.bin")]   # the fixture's borrowed LUTs are no LUTs: compared as bytes
    assert not bad and got["json_differences"] == 0, bad[:5]
    for f in ("looks_lut.bin", "view_lut.bin"):
        assert (short / f).read_bytes() == (whole / f).read_bytes()
