"""mkmmd.native.bake: a bake folder assembled without Blender from a scene file, a part's capture and mkr-rig's rows.

The fixture is made here: the scene file of mkr-rig's scene tests (a mesh with keyed and driven shape keys, a camera,
an armature, curves) with a shot table and the curves hidden, one part holding the mesh's capture (made-up arrays, a
material with a packed image) and a borrowed bake for what is not native (the view LUTs, scene.glb, the bend fit).
Needs the library and `mkr-rig` built with `bakerows` beside it (`MK_RIG_LIB`)."""
import json
import os
import shutil
import struct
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


def _glb(path, nodes):
    doc = {"asset": {"version": "2.0"}, "nodes": [], "meshes": [], "accessors": []}
    for name, lo, hi in nodes:
        doc["accessors"].append({"min": lo, "max": hi})
        doc["meshes"].append({"primitives": [{"attributes": {"POSITION": len(doc["accessors"]) - 1}}]})
        doc["nodes"].append({"name": name, "mesh": len(doc["meshes"]) - 1})
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 20 + len(js)) + struct.pack("<II", len(js), 0x4E4F534A) + js)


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
    # ------------------------------------------------------------------ the borrowed bake: LUTs, glb, Face's bend fit
    borrow = tmp / "borrow"
    borrow.mkdir()
    for f in ("view_lut.bin", "looks_lut.bin"):
        (borrow / f).write_bytes(b"\0" * 64)
    gpos = POS @ NB.AXES3.T
    _glb(borrow / "scene.glb", [("Face", gpos.min(0).tolist(), gpos.max(0).tolist())])
    bb = Blob()
    bend = {"fans": 1, "center": bb.put([0], "<u4"), "ref": bb.put([1], "<u4"), "other": bb.put([3], "<u4"),
            **{k: {"count": 1, "offsets": bb.put([0, 2], "<u4"), "items": bb.put([7, 8], "<u4"), "size": 2}
               for k in ("corners", "edges", "faces")}}
    battrs = {"fan": {"offset": bb.put(np.zeros(4), "<u4"), "comp": 1, "type": "u32"},
              "bend": {"offset": bb.put(np.full((4, 2), 0.25), "<f4"), "comp": 2, "type": "f32"}}
    (borrow / "lit.bin").write_bytes(bytes(bb.b))
    bdoc = {"nodes": [], "by_frame": [], "workbench": {"studio": "Default"}, "looks": {"lut": {"file": "looks_lut.bin"}},
            "lit": {"view": {"transform": "Standard"}, "film": {}, "render": {}, "eevee": {}, "world": None,
                    "materials": {}, "groups": {}, "images": {},
                    "meshes": [{"name": "Face", "kind": "static", "materials": ["Mat"], "vertices": 4,
                                "attributes": battrs, "bend": bend}]}}
    (borrow / "bake.json").write_text(json.dumps(bdoc))
    out = tmp / "out.bake"
    rep = NB.assemble(scene, [part], out, project=tmp / "proj", borrow=borrow)
    return {"out": out, "rep": rep, "doc": json.loads((out / "bake.json").read_text()), "scene": scene}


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
    assert built["rep"]["borrowed"]["bend fit (v)"] == ["Face"]


def test_rows_written_by_mkr_rig(built):
    out, doc = built["out"], built["doc"]
    marks = {tuple(m[2:]) for m in doc["per_frame"]}
    assert ("camera:Cam",) in marks
    face = next(m for m in doc["lit"]["meshes"] if m["name"] == "Face")
    rows = np.fromfile(out / "bake.bin", "<f4", N * len(face["morphs"]["names"]), offset=4 * face["morphs"]["values"])
    assert np.isfinite(rows).all() and np.any(rows != 0)
    assert os.path.getsize(out / "scene.glb") > 0 and (out / "view_lut.bin").is_file()


def test_no_borrowed_bake_names_what_is_still_borrowed(built, tmp_path):
    from mkmmd.native import bake as NB
    with pytest.raises(NB.AssembleError, match=r"\(vi\).*\(vii\).*\(v\).*\(iii\)"):
        NB.assemble(built["scene"], [], tmp_path / "x.bake", project=built["out"].parent / "proj", borrow=None)
