"""bakediff: whether two bakes (`<name>.bake/` folders: mkmmd/blender/build/bake.py, bake_lit.py) hold the same scene,
array by array, by the names the bakes hold; the gate a bake written without Blender is held to.

    python -m mkmmd.bakediff A.bake B.bake [--tol 1e-5] [--tol GLOB=TOL ...] [--json OUT] [--all]

Every array of both folders is found from its bake.json and compared under a key of names, not of offsets (a bake that
put its arrays elsewhere in bake.bin or lit.bin is the same bake):

  joints/ARMATURE            bake.bin [frames, bones, 12]         nodes/MESH          bake.bin [1 or frames, 12]
  shown/MESH                 bake.bin [frames]                    morphs/MESH         bake.bin [frames, targets]
  cameras/CAMERA             bake.bin [frames, 15]                camera_clip/CAMERA  bake.bin [frames, 2]
  by_frame/OBJECT/vertices   bake.bin, the geometry each frame shows: [vertices, 6] (position, normal)
  by_frame/OBJECT/triangles  bake.bin, the same: [triangles, 4] (three vertices, slot)
  rings/RING                 bake.bin [frames, 3]                 tints/OBJECT.PROP   bake.bin [frames]
  lit.lights/LIGHT           bake.bin [1 or frames, 22]           lit.cameras/CAMERA  bake.bin [frames, 8]
  lit.objects/OBJECT         bake.bin [1 or frames, 12]           lit.points/KEY      bake.bin [frames, 3]
  lit.anim/KIND/OWNER/NODE/IO/SOCKET   bake.bin [1 or frames, size]
  lit.meshes/MESH/matrix     bake.bin [1 or frames, 12]           lit.meshes/MESH/shown  bake.bin [frames]
  lit.meshes/MESH/morph_values  bake.bin [frames, keys]           lit.meshes/MESH/object_attrs/KEY  [1 or frames, 4]
  lit.meshes/MESH/attributes/KEY  lit.bin [vertices, comp]        lit.meshes/MESH/triangles  lit.bin [triangles, 3]
  lit.meshes/MESH/morph_deltas  lit.bin [keys, vertices, 3]       lit.meshes/MESH/bend/...  lit.bin (u32 tables)
  lit.meshes/MESH/by_frame/KEY  lit.bin, the geometry each frame shows (attributes, triangles)
  lit.screen/WORD/KEY        lit.bin, each frame of a screen type word decoded (mkmmd.core.fitgeo.decode)
  FILE.bin (the LUTs)        [n, n, n, 3]                         glb/...             scene.glb's accessors
  images/FILE, other files   their bytes

Rows that differ only on frames where neither bake draws what they move (a lit mesh's matrix or a node's rows with its
`shown` row 0 in both; an armature's joints with every node and lit mesh it deforms hidden in both: a hidden thing's
rows are unspecified, Blender keeps whatever it last held) are their own class, "hidden": counted and printed apart,
not a failure. A difference on a frame either bake draws stays one.
So are a ribbon's normals ("ribbon normals": a by-frame mesh of the "Ribbons" collection drawn by its geometry nodes)
within 6e-4 where its positions are within 2.4e-7 (two float32 steps) and its counts, triangles and slots equal: the
ribbon maker's vertex normals on rings under a millimetre apart amplify the positions' last bits (`ribbon_normals`).
So are a layer point's positions within 1e-3 ("points": `lit.points`, world positions hundreds of metres out, where
the walk's last float32 steps are 1e-4), and an image file whose bytes differ but whose decoded pixels are the same
("image: same pixels, other encoding": Blender re-packs a copied RGB PNG as RGBA; the native bake copies it as is).
So is a screen word's frame whose vertex counts differ where its triangles are the same ("outline weld": per slot every
triangle of each bake matched to the other's closest by its corners, those corners' positions, normals and attributes
within the tolerance; the counts may differ by near-duplicate triangles): Blender welds an outline's corner discs on
their letters within 1e-5 em (and their rims onto the bands when a wobbling letter's turn is a multiple of 360/32
degrees, and drops a polygon whose vertices weld onto another's); the native bake holds each disc apart
(mkmmd/native/screentype.py), so the same picture comes with more vertices (`welded_gap`).
An array held once in one bake and per frame in the other (a matrix that does not move: `frames` 1) is compared
frame by frame. A by-frame geometry is compared on every frame through the geometry each bake shows there, however
each bake shared its geometries between frames. The rest of bake.json (names, records, ranges, the shot table) is
compared as JSON, offsets left out, numbers within the tolerance; `per_frame`'s marks are compared as the arrays they
name. mmd_tools' hashed node names (`mmd_bind<hash>`, new on every build) are numbered in the order they come in both
bake.json files. The self-check's measurements (`lit.check`) are reported, not gated.

Reports per array whether the shapes agree, the largest absolute difference and where (frame, bone, mesh, vertex...),
worst first; exit 1 when anything is beyond the tolerance, missing on one side, of another shape, or JSON differs."""
import argparse
import fnmatch
import json
import mmap
import os
import re
import struct
import sys
import time

import numpy as np

AFFINE = tuple(f"m[{r}][{c}]" for c in range(4) for r in range(3))      # 3x4, column by column
CAMERA = AFFINE + ("lens", "shift_x", "shift_y")
CLIP = ("clip_start", "clip_end")
LIT_CAMERA = ("use_dof", "focus_distance", "fstop", "blades", "rotation", "ratio", "ortho_scale", "sensor_width")
LIGHT = ("x", "y", "z", "forward_x", "forward_y", "forward_z", "right_x", "right_y", "right_z", "up_x", "up_y", "up_z",
         "r", "g", "b", "energy", "size_x", "size_y", "spot_size", "spot_blend", "radius", "shown")
XYZ = ("x", "y", "z")
FLEX_VERTEX = ("x", "y", "z", "nx", "ny", "nz")
FLEX_TRIANGLE = ("v0", "v1", "v2", "slot")
ATTR_COMPS = {"position": XYZ, "normal": XYZ, "generated": XYZ, "bend": ("alpha", "beta")}
DTYPES = {"f32": "<f4", "u16": "<u2", "u32": "<u4", "u8": "u1"}
GLB_TYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
GLB_COMPS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
BATCH = 1 << 23                       # elements compared at once
# mmd_tools names these nodes after a hash, new on every build (reuse.py); a part renames them `mmd_bind.<i>` to be
# deterministic: either way they are numbered in the order they first come
VOLATILE = re.compile(r"mmd_bind(?:-?\d+|\.\d+)")
JSON_KEEP = 200                       # JSON differences listed (all are counted)
# bake.json paths ("/"-joined, list items "#") compared as arrays or not at all, not as JSON
JSON_SKIP = ("per_frame", "*/offset", "cameras/#/clip_at", "by_frame/#/geoms", "by_frame/#/frames", "rings/points",
             "nodes/#/frames", "lit/check", "lit/lights/#/frames", "lit/objects/*/frames", "lit/*/anim/#/frames",
             "lit/world/anim/#/frames", "lit/meshes/#/shown", "lit/meshes/#/matrix/frames", "lit/meshes/#/morphs/deltas",
             "lit/meshes/#/morphs/values", "lit/meshes/#/object_attrs/*/frames", "lit/meshes/#/bend",
             "lit/meshes/#/triangles", "lit/meshes/#/by_frame", "lit/screen/meshes/#/shown",
             "lit/screen/meshes/#/by_frame", "lit/screen/meshes/#/matrix/frames")
GLB_SKIP = ("buffers", "bufferViews", "accessors/#/bufferView", "accessors/#/byteOffset", "accessors/#/sparse/*/bufferView",
            "accessors/#/sparse/*/byteOffset", "images/#/bufferView")


# ================================================================================================= what a bake holds
class Arr:
    """An array of a bake: `file` (a path relative to the folder), BYTE `offset`, `dtype`, `shape`, and per axis what
    its index means: "frame", a list of names (bones, shape keys: quoted), a tuple of fields (a row's values), or a word
    ("vertex": "vertex 17")."""
    __slots__ = ("key", "file", "offset", "dtype", "shape", "axes")

    def __init__(self, key, file, offset, dtype, shape, axes):
        self.key, self.file, self.offset, self.dtype = key, file, int(offset), np.dtype(dtype)
        self.shape, self.axes = tuple(int(s) for s in shape), tuple(axes)


class Geoms:
    """What a frame-by-frame object shows on each frame: `frames` (geometry per frame, -1 hidden) and per geometry
    {part: (file, BYTE offset, dtype, rows, comps)}, with `fields` {part: names of a row's values}."""
    __slots__ = ("key", "frames", "geoms", "fields", "slots")

    def __init__(self, key, frames, geoms, fields, slots=None):
        self.key, self.frames, self.geoms, self.fields = key, np.asarray(frames, np.int64), geoms, fields
        self.slots = slots


class Bake:
    """A bake folder: bake.json, its arrays (`arrays` {key: Arr}, `geoms` {key: Geoms}, `screen` {key: by_frame record}),
    the files read as bytes, and `marks` (per_frame as {(key, floats a row, scope)})."""

    def __init__(self, folder):
        self.folder = folder
        with open(os.path.join(folder, "bake.json"), encoding="utf-8") as fh:
            self.doc = _stable(json.load(fh))
        self.n = int(self.doc["frames"])
        self.frame0 = int(self.doc["frame0"])
        self.arrays, self.geoms, self.screen, self.problems = {}, {}, {}, []
        self.maps, self.files_mm, self.covers = {}, {}, set()
        self.glb = _glb_doc(os.path.join(folder, self.doc.get("glb") or "scene.glb"))
        self._layout()

    # ------------------------------------------------------------------------------------------------- reading
    def view(self, file, dtype):
        """The whole of `file` as `dtype` (memory-mapped, little-endian; a tail shorter than one item left out)."""
        key = (file, np.dtype(dtype).str)
        if key not in self.maps:
            if file not in self.files_mm:
                path = os.path.join(self.folder, file)
                size = os.path.getsize(path) if os.path.exists(path) else 0
                if size:
                    with open(path, "rb") as fh:
                        self.files_mm[file] = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
                else:
                    self.files_mm[file] = b""
            mm = self.files_mm[file]
            it = np.dtype(dtype).itemsize
            self.maps[key] = np.frombuffer(mm, dtype, len(mm) // it)
        return self.maps[key]

    def label(self, i, axis):
        if axis == "frame":
            return f"frame {self.frame0 + i} (k {i})"
        if isinstance(axis, (list, tuple)):
            name = axis[i] if i < len(axis) else f"#{i}"
            return repr(name) if isinstance(axis, list) else name
        return f"{axis} {i}"

    # ------------------------------------------------------------------------------------------------- the layout
    def _add(self, key, file, offset, dtype, shape, axes):
        if key in self.arrays or key in self.geoms:
            self.problems.append(f"two arrays named {key}")
        self.arrays[key] = Arr(key, file, offset, dtype, shape, axes)

    def _f(self, key, at, shape, axes):
        """An array of bake.bin at FLOAT offset `at`."""
        self._add(key, "bake.bin", 4 * int(at), "<f4", shape, axes)

    def _held(self, key, at, frames, fields):
        self._f(key, at, (int(frames or 1), len(fields)), ("frame", fields))

    def _layout(self):
        d, n = self.doc, self.n
        for a in d.get("armatures") or ():
            self._f(f"joints/{a['name']}", a["offset"], (n, len(a["bones"]), 12), ("frame", list(a["bones"]), AFFINE))
        for e in d.get("nodes") or ():
            self._held(f"nodes/{e['name']}", e["offset"], e.get("frames"), AFFINE)
        for e in d.get("shown") or ():
            self._f(f"shown/{e['name']}", e["offset"], (n,), ("frame",))
        targets = _glb_targets(self.glb)
        for e in d.get("morphs") or ():
            names = targets.get(e["name"])
            names = list(names) if names and len(names) == e["count"] else "target"
            self._f(f"morphs/{e['name']}", e["offset"], (n, e["count"]), ("frame", names))
        for c in d.get("cameras") or ():
            self._f(f"cameras/{c['name']}", c["offset"], (n, 15), ("frame", CAMERA))
            self._f(f"camera_clip/{c['name']}", c["clip_at"], (n, 2), ("frame", CLIP))
        for e in d.get("by_frame") or ():
            geoms = [{"vertices": ("bake.bin", 4 * v, "<f4", nv, 6), "triangles": ("bake.bin", 4 * t, "<f4", nt, 4)}
                     for v, nv, t, nt in e["geoms"]]
            self.geoms[f"by_frame/{e['name']}"] = Geoms(f"by_frame/{e['name']}", e["frames"], geoms,
                                                        {"vertices": FLEX_VERTEX, "triangles": FLEX_TRIANGLE})
        for i, at in ((d.get("rings") or {}).get("points") or {}).items():
            self._f(f"rings/{i}", at, (n, 3), ("frame", XYZ))
        for t in (d.get("looks") or {}).get("tints") or ():
            self._f(f"tints/{t['object']}.{t['prop']}", t["offset"], (n,), ("frame",))
        luts = [(d.get("looks") or {}).get("lut")]
        lit = d.get("lit")
        if lit:
            self._lit(lit, luts)
        for lut in luts:
            if lut and lut.get("file") and lut["file"] not in self.arrays:     # a LUT two records name: once
                m = int(lut.get("n") or 65)
                self._add(lut["file"], lut["file"], 0, "<f4", (m, m, m, 3), ("b", "g", "r", ("r", "g", "b")))
        if lit:
            self.covers.add(lit.get("file") or "lit.bin")      # screen type's tables are read through the decoder
        self._glb_arrays()

    def _lit(self, lit, luts):
        n = self.n
        view = lit.get("view") or {}
        luts.append(view.get("lut"))
        luts.extend(s.get("lut") for s in view.get("spans") or ())
        lb = lit.get("file") or "lit.bin"
        for L in lit.get("lights") or ():
            self._held(f"lit.lights/{L['name']}", L["offset"], L.get("frames"), LIGHT)
        for c, rec in (lit.get("cameras") or {}).items():
            self._f(f"lit.cameras/{c}", rec["offset"], (n, 8), ("frame", LIT_CAMERA))
        for name, m in (lit.get("objects") or {}).items():
            self._held(f"lit.objects/{name}", m["offset"], m.get("frames"), AFFINE)
        owners = [("material", k, v) for k, v in (lit.get("materials") or {}).items()]
        owners += [("group", k, v) for k, v in (lit.get("groups") or {}).items()]
        if lit.get("world"):
            owners.append(("world", lit["world"].get("name"), lit["world"]))
        for kind, owner, rec in owners:
            for a in (rec or {}).get("anim") or ():
                size = int(a.get("size") or 1)
                self._held(f"lit.anim/{kind}/{owner}/{a['node']}/{a['io']}/{a['socket']}", a["offset"], a.get("frames"),
                           tuple(f"[{i}]" for i in range(size)))
        for key, p in (lit.get("points") or {}).items():
            self._f(f"lit.points/{key}", p["offset"], (n, 3), ("frame", XYZ))
        for m in lit.get("meshes") or ():
            self._mesh(m, lb, "lit.meshes")
        scr = lit.get("screen")
        if scr:
            luts.append(scr.get("lut"))
            for m in scr.get("meshes") or ():
                pre = f"lit.screen/{m['name']}"
                if m.get("matrix"):
                    self._held(f"{pre}/matrix", m["matrix"]["offset"], m["matrix"].get("frames"), AFFINE)
                if isinstance(m.get("shown"), int) and not isinstance(m.get("shown"), bool):
                    self._f(f"{pre}/shown", m["shown"], (n,), ("frame",))
                self.screen[pre] = m["by_frame"]

    def _mesh(self, m, lb, top):
        n, pre = self.n, f"{top}/{m['name']}"
        mx = m.get("matrix")
        if mx:
            self._held(f"{pre}/matrix", mx["offset"], mx.get("frames"), AFFINE)
        if isinstance(m.get("shown"), int) and not isinstance(m.get("shown"), bool):
            self._f(f"{pre}/shown", m["shown"], (n,), ("frame",))
        for k, a in (m.get("object_attrs") or {}).items():
            self._held(f"{pre}/object_attrs/{k}", a["offset"], a.get("frames"), ("r", "g", "b", "a"))
        nv = m.get("vertices")
        for k, a in (m.get("attributes") or {}).items():
            comps = ATTR_COMPS.get(k) or tuple(f"c{i}" for i in range(int(a["comp"])))
            self._add(f"{pre}/attributes/{k}", lb, a["offset"], DTYPES[a["type"]], (nv, int(a["comp"])),
                      ("vertex", comps))
        t = m.get("triangles")
        if t:
            self._add(f"{pre}/triangles", lb, t["offset"], "<u4", (t["count"], 3), ("triangle", ("v0", "v1", "v2")))
        mo = m.get("morphs")
        if mo:
            names = list(mo["names"])
            self._add(f"{pre}/morph_deltas", lb, mo["deltas"], "<f4", (len(names), nv, 3), (names, "vertex", XYZ))
            self._f(f"{pre}/morph_values", mo["values"], (n, len(names)), ("frame", names))
        b = m.get("bend")
        if b:
            for k in ("center", "ref", "other"):
                self._add(f"{pre}/bend/{k}", lb, b[k], "<u4", (b["fans"],), ("fan",))
            for k in ("corners", "edges", "faces"):
                self._add(f"{pre}/bend/{k}/offsets", lb, b[k]["offsets"], "<u4", (b[k]["count"] + 1,), (k[:-1],))
                self._add(f"{pre}/bend/{k}/items", lb, b[k]["items"], "<u4", (b[k]["size"],), ("item",))
        bf = m.get("by_frame")
        if bf:
            geoms, fields = [], {}
            for g in bf["geoms"]:
                parts = {f"attributes/{k}": (lb, a["offset"], DTYPES[a["type"]], g["vertices"], int(a["comp"]))
                         for k, a in g["attributes"].items()}
                parts["triangles"] = (lb, g["triangles"]["offset"], "<u4", g["triangles"]["count"], 3)
                for k, a in g["attributes"].items():
                    fields[f"attributes/{k}"] = ATTR_COMPS.get(k) or tuple(f"c{i}" for i in range(int(a["comp"])))
                geoms.append(parts)
            fields["triangles"] = ("v0", "v1", "v2")
            self.geoms[f"{pre}/by_frame"] = Geoms(f"{pre}/by_frame", bf["frames"], geoms, fields,
                                                  [g.get("slots") for g in bf["geoms"]])

    def _glb_arrays(self):
        g = self.glb
        if g is None:
            return
        names = {}
        for mi, mesh in enumerate(g.get("meshes") or ()):
            for pi, p in enumerate(mesh.get("primitives") or ()):
                base = f"glb/mesh {mesh.get('name', mi)}/{pi}"
                for k, a in (p.get("attributes") or {}).items():
                    names.setdefault(a, f"{base}/{k}")
                if "indices" in p:
                    names.setdefault(p["indices"], f"{base}/indices")
                for ti, t in enumerate(p.get("targets") or ()):
                    for k, a in t.items():
                        names.setdefault(a, f"{base}/target {ti}/{k}")
        for ii, im in enumerate(g.get("images") or ()):         # textures the glb holds: their bytes
            if "bufferView" in im:
                n = int(g["bufferViews"][im["bufferView"]]["byteLength"])
                self._glb_view(f"glb/image {ii} {im.get('name', '')}", im["bufferView"], 0, np.dtype("u1"), (n,),
                               ("byte",))
        for si, s in enumerate(g.get("skins") or ()):
            if "inverseBindMatrices" in s:
                names.setdefault(s["inverseBindMatrices"], f"glb/skin {s.get('name', si)}/inverse_bind")
        for i, acc in enumerate(g.get("accessors") or ()):
            key = names.get(i, f"glb/accessor {i}")
            dt = np.dtype(GLB_TYPES[acc["componentType"]])
            comps = GLB_COMPS[acc["type"]]
            fields = ("element", tuple(f"c{j}" for j in range(comps)))
            if "bufferView" in acc:
                self._glb_view(key, acc["bufferView"], acc.get("byteOffset", 0), dt, (acc["count"], comps), fields)
            sp = acc.get("sparse")
            if sp:                               # compared as written: which elements, and their values
                ix = sp["indices"]
                self._glb_view(f"{key}/sparse_indices", ix["bufferView"], ix.get("byteOffset", 0),
                               np.dtype(GLB_TYPES[ix["componentType"]]), (sp["count"],), ("entry",))
                vs = sp["values"]
                self._glb_view(f"{key}/sparse_values", vs["bufferView"], vs.get("byteOffset", 0), dt,
                               (sp["count"], comps), ("entry", fields[1]))

    def _glb_view(self, key, view, offset, dt, shape, axes):
        g = self.glb
        bv = g["bufferViews"][view]
        row = dt.itemsize * int(np.prod(shape[1:]))
        if int(bv.get("byteStride") or row) != row:
            self.problems.append(f"{key}: an interleaved accessor (not compared)")
            return
        at = g["_bin"] + int(bv.get("byteOffset", 0)) + int(offset)
        if at % dt.itemsize:
            self.problems.append(f"{key}: a misaligned accessor (not compared)")
            return
        self._add(key, self.doc.get("glb") or "scene.glb", at, dt, shape, axes)

    # ------------------------------------------------------------------------------------------------- per_frame
    def marks(self):
        """`per_frame` as {(key, floats a row, scope)}: what each mark's offset names (a mark naming no array: "?FLOAT")."""
        at = {}
        for a in self.arrays.values():
            if a.file == "bake.bin" and int(np.prod(a.shape)):
                at.setdefault(a.offset // 4, a.key)
        return {(at.get(int(r[0]), f"?{r[0]}"), int(r[1]), r[2] if len(r) > 2 else None)
                for r in self.doc.get("per_frame") or ()}

    def files(self):
        out = set()
        for root, _, names in os.walk(self.folder):
            for name in names:
                out.add(os.path.relpath(os.path.join(root, name), self.folder))
        return out


def _stable(doc):
    """bake.json with mmd_tools' hashed node names (or a part's `mmd_bind.<i>` renames) numbered within each graph
    (a lit material, group, the world) in the order they first come (`mmd_bind#0`, ...): the same scene built twice
    names them otherwise, a bake written without Blender has no hash to give them."""
    def renumber(rec):
        seen = {}
        text = VOLATILE.sub(lambda m: seen.setdefault(m.group(0), f"mmd_bind#{len(seen)}"), json.dumps(rec))
        return json.loads(text) if seen else rec
    lit = doc.get("lit") or {}
    for key in ("materials", "groups"):
        if isinstance(lit.get(key), dict):
            lit[key] = {k: renumber(v) for k, v in lit[key].items()}
    if isinstance(lit.get("world"), dict):
        lit["world"] = renumber(lit["world"])
    return doc


def _glb_doc(path):
    """scene.glb's JSON chunk, with `_bin` the BYTE offset of its BIN chunk's data; None without a glb."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        head = fh.read(20)
        if len(head) < 20 or struct.unpack_from("<I", head, 0)[0] != 0x46546C67:
            return None
        size = struct.unpack_from("<I", head, 12)[0]
        doc = json.loads(fh.read(size))
    doc["_bin"] = 20 + size + 8
    return doc


def _glb_targets(g):
    """{node name: its mesh's morph target names}."""
    out = {}
    for node in (g or {}).get("nodes") or ():
        if "mesh" in node:
            names = (g["meshes"][node["mesh"]].get("extras") or {}).get("targetNames")
            if names:
                out[node.get("name")] = names
    return out


# ================================================================================================= comparing
class Tol:
    """The tolerance of an array: the last GLOB=TOL its key matches, else the default."""

    def __init__(self, specs):
        self.default, self.rules = 1e-5, []
        for s in specs or ():
            if "=" in s:
                pat, _, v = s.rpartition("=")
                self.rules.append((pat, float(v)))
            else:
                self.default = float(s)

    def __call__(self, key):
        tol = self.default
        for pat, v in self.rules:
            if fnmatch.fnmatchcase(key, pat):
                tol = v
        return tol


def _segments(xa, xb, sa, sb, lens, tol):
    """The largest |a - b| over segments: elements sa[i] + j of `xa` against sb[i] + j of `xb`, j < lens[i] (NaN equals
    NaN; NaN against a number is infinite): (max, segment, j, a, b, elements over `tol`), segment -1 when there is none."""
    sa, sb, lens = (np.asarray(v, np.int64) for v in (sa, sb, lens))
    best = (0.0, -1, -1, None, None)
    over = 0

    def take(i0, x, y, base_seg, starts):
        nonlocal best, over
        x = x.astype(np.float64)
        y = y.astype(np.float64)
        d = np.abs(x - y)
        na, nb = np.isnan(x), np.isnan(y)
        if na.any() or nb.any():
            d[na & nb] = 0.0
            d[na ^ nb] = np.inf
        over += int(np.count_nonzero(d > tol))
        if not d.size:
            return
        p = int(np.argmax(d))
        if d[p] > best[0] or best[1] < 0:
            s = int(np.searchsorted(starts, p, "right")) - 1
            best = (float(d[p]), base_seg + s, i0 + p - int(starts[s]), float(x[p]), float(y[p]))

    i, m = 0, len(lens)
    while i < m:
        if lens[i] >= BATCH:                        # a big one: in slices
            for j in range(0, int(lens[i]), BATCH):
                e = min(int(lens[i]), j + BATCH)
                take(j, xa[sa[i] + j:sa[i] + e], xb[sb[i] + j:sb[i] + e], i, np.zeros(1, np.int64))
            i += 1
            continue
        j, total = i, 0
        while j < m and lens[j] < BATCH and total + lens[j] <= BATCH:
            total += int(lens[j])
            j += 1
        ln = lens[i:j]
        starts = np.concatenate([[0], np.cumsum(ln)[:-1]])
        rel = np.arange(total, dtype=np.int64) - np.repeat(starts, ln)
        take(0, xa[np.repeat(sa[i:j], ln) + rel], xb[np.repeat(sb[i:j], ln) + rel], i, starts)
        i = j
    return best + (over,)


def _entry(key, status, **kw):
    return dict({"key": key, "status": status}, **kw)


def _result(key, best, tol, where, shape, note=None):
    mx, seg, _, a, b, over = best
    status = "equal" if seg < 0 or mx == 0.0 else ("within" if mx <= tol else "over")
    e = _entry(key, status, max=mx, tol=tol, shape=list(shape), over=over)
    if seg >= 0 and mx > 0.0:
        e.update(where=where, a=a, b=b)
    if note:
        e["note"] = note
    return e


def compare_array(A, B, xa, xb, tol):
    """Compare two arrays of one key (an axis-0 of 1 against n: the one row against each of the other's)."""
    key = xa.key
    sa, sb = xa.shape, xb.shape
    note = None
    if sa != sb:
        if len(sa) == len(sb) and sa[1:] == sb[1:] and xa.axes[0] == "frame" and 1 in (sa[0], sb[0]):
            note = f"held once in {'A' if sa[0] == 1 else 'B'}, per frame in the other"
        else:
            return _entry(key, "shape", shape_a=list(sa), shape_b=list(sb))
    if xa.dtype.kind != xb.dtype.kind and not (xa.dtype.kind in "fiu" and xb.dtype.kind in "fiu"):
        return _entry(key, "shape", note=f"dtype {xa.dtype} against {xb.dtype}")
    va, vb = A.view(xa.file, xa.dtype), B.view(xb.file, xb.dtype)
    ia, ib = xa.offset // xa.dtype.itemsize, xb.offset // xb.dtype.itemsize
    shape = tuple(max(p, q) for p, q in zip(sa, sb))
    size = int(np.prod(shape))
    for x, v, i, side in ((xa, va, ia, "A"), (xb, vb, ib, "B")):
        if x.offset % x.dtype.itemsize or i + int(np.prod(x.shape)) > len(v):
            return _entry(key, "shape", note=f"{side}'s {x.file} is too short for it (or it is misaligned)")
    if note is None:
        best = _segments(va, vb, [ia], [ib], [size], tol)
    else:
        row = int(np.prod(shape[1:]))
        k = np.arange(shape[0], dtype=np.int64) * row
        best = _segments(va, vb, ia + (k if sa[0] > 1 else 0 * k), ib + (k if sb[0] > 1 else 0 * k),
                         np.full(shape[0], row), tol)
        best = (best[0], 0 if best[1] >= 0 else -1, best[1] * row + best[2]) + best[3:]
    where = None
    if best[1] >= 0:
        idx = np.unravel_index(best[2], shape)
        where = ", ".join(A.label(int(i), ax) for i, ax in zip(idx, xa.axes))
    return _result(key, best, tol, where, shape, note)


def _rows_of(X, a):
    n = int(np.prod(a.shape))
    return np.asarray(X.view(a.file, a.dtype)[a.offset // a.dtype.itemsize:][:n], np.float64).reshape(a.shape)


def _drawn(X, key, n):
    """(n,) bool: the frames on which bake X draws what the rows of `key` move, or None when it cannot tell: a
    lit mesh's `.../matrix` by its `.../shown`; `nodes/NAME` by `shown/NAME`; `joints/ARM` by every node and lit mesh
    of that armature (one without a `shown` row drawn on every frame)."""
    def row(k):
        if k not in X.arrays:
            return np.ones(n, bool)
        r = _rows_of(X, X.arrays[k]).ravel()
        return r > 0 if len(r) == n else None
    kind, _, name = key.partition("/")
    if key.endswith("/matrix"):
        sib = key[:-len("matrix")] + "shown"
        return row(sib) if sib in X.arrays else None
    if kind == "nodes":
        return row(f"shown/{name}") if f"shown/{name}" in X.arrays else None
    if kind == "joints":
        users = [f"shown/{e['name']}" for e in X.doc.get("nodes") or [] if e.get("armature") == name]
        users += [f"lit.meshes/{e['name']}/shown" for e in (X.doc.get("lit") or {}).get("meshes") or []
                  if e.get("armature") == name]
        if not users:
            return None
        drawn = np.zeros(n, bool)
        for k in users:
            r = row(k)
            if r is None:
                return None
            drawn |= r
        return drawn
    return None


def hidden_only(A, B, e, tol):
    """An entry over the tolerance whose differing frames all draw nothing it moves in either bake (a lit mesh's
    matrix or a node's rows with the object hidden, an armature's joints with every mesh it deforms hidden: `_drawn`):
    the entry as class "hidden". One that also differs on drawn frames stays "over", measured on those frames only
    (its max, where and count; the hidden frames named in its note). Else the entry as it was."""
    key = e["key"]
    if e["status"] != "over" or not (key.endswith("/matrix") or key.startswith(("nodes/", "joints/"))):
        return e
    ma, mb = _rows_of(A, A.arrays[key]), _rows_of(B, B.arrays[key])
    n = max(len(ma), len(mb))
    da, db = _drawn(A, key, n), _drawn(B, key, n)
    if da is None or db is None:
        return e
    va = np.broadcast_to(ma, (n,) + ma.shape[1:]).reshape(n, -1)
    vb = np.broadcast_to(mb, (n,) + mb.shape[1:]).reshape(n, -1)
    nan_a, nan_b = np.isnan(va), np.isnan(vb)
    d = np.where(nan_a | nan_b, np.where(nan_a & nan_b, 0.0, np.inf), np.abs(va - vb))
    off = (d > tol).any(1)
    drawn = da | db
    if not off.any():
        return e
    if not (off & drawn).any():
        return dict(e, status="hidden", note=f"only on {int(off.sum())} frames both bakes draw nothing it moves")
    hid = int((off & ~drawn).sum())
    if not hid:
        return e
    dd = np.where(drawn[:, None], d, 0.0)
    k, j = np.unravel_index(int(np.argmax(dd)), dd.shape)
    axes = A.arrays[key].axes
    shape = A.arrays[key].shape
    idx = np.unravel_index(int(j), shape[1:]) if len(shape) > 1 else ()
    where = ", ".join([A.label(int(k), "frame")] + [A.label(int(i), ax) for i, ax in zip(idx, axes[1:])])
    return dict(e, max=float(dd[k, j]), where=where, a=float(va[k, j]), b=float(vb[k, j]),
                over=int((dd > tol).sum()), note=f"+{hid} frames both bakes draw nothing it moves (not counted)")


def compare_geoms(A, B, ga, gb, tol_of):
    """Each part of a frame-by-frame object on every frame, through the geometry each bake shows there."""
    out = []
    fa, fb = ga.frames, gb.frames
    if len(fa) != len(fb):
        return [_entry(ga.key, "shape", note=f"frames {len(fa)} against {len(fb)}")]
    vis = (fa >= 0) != (fb >= 0)
    if vis.any():
        k = int(np.argmax(vis))
        out.append(_entry(f"{ga.key}/shown", "over", max=float("inf"), over=int(vis.sum()), tol=0.0,
                          where=f"{A.label(k, 'frame')}: {'shown' if fa[k] >= 0 else 'hidden'} in A, "
                                f"{'shown' if fb[k] >= 0 else 'hidden'} in B"))
    both = (fa >= 0) & (fb >= 0)
    ks = np.flatnonzero(both)
    pairs, first = np.unique(fa[ks] * (len(gb.geoms) + 1) + fb[ks], return_index=True)
    pa, pb, pk = pairs // (len(gb.geoms) + 1), pairs % (len(gb.geoms) + 1), ks[first]
    if ga.slots is not None and gb.slots is not None:              # lit by_frame: each geometry's slot runs
        bad = [int(k) for i, j, k in zip(pa, pb, pk) if ga.slots[i] != gb.slots[j]]
        if bad:
            out.append(_entry(f"{ga.key}/slots", "over", max=float("inf"), tol=0.0, over=len(bad),
                              where=A.label(min(bad), "frame")))
    parts = sorted({p for g in ga.geoms + gb.geoms for p in g})
    for part in parts:
        key = f"{ga.key}/{part}"
        tol = tol_of(key)
        fields = ga.fields.get(part) or gb.fields.get(part)
        have = np.array([part in ga.geoms[i] and part in gb.geoms[j] for i, j in zip(pa, pb)], bool)
        if (~have).any():
            k = int(pk[np.argmax(~have)])
            out.append(_entry(key, "missing_in_" + ("b" if part in ga.geoms[pa[np.argmax(~have)]] else "a"),
                              where=A.label(k, "frame")))
            continue
        if not len(pa):
            out.append(_entry(key, "equal", max=0.0, tol=tol, shape=[0]))
            continue
        pta = [ga.geoms[i][part] for i in pa]
        ptb = [gb.geoms[j][part] for j in pb]
        rows = np.array([[x[3], y[3], x[4], y[4]] for x, y in zip(pta, ptb)], np.int64)
        odd = (rows[:, 0] != rows[:, 1]) | (rows[:, 2] != rows[:, 3])
        if odd.any():
            i = int(np.argmax(odd))
            out.append(_entry(key, "shape", where=A.label(int(pk[i]), "frame"),
                              shape_a=[int(rows[i, 0]), int(rows[i, 2])], shape_b=[int(rows[i, 1]), int(rows[i, 3])],
                              over=int(odd.sum())))
            continue
        best, n_over = (0.0, -1, -1, None, None), 0
        keep, retri = range(len(pta)), 0
        if part == "triangles":                # another triangulation of the same flat polygon (a cap at a tie)
            same = [_retriangulated(A, B, x, y) for x, y in zip(pta, ptb)]
            retri = sum(same)
            keep = [i for i, r in enumerate(same) if not r]
        by_dtype = {}
        for i in keep:
            x, y = pta[i], ptb[i]
            by_dtype.setdefault((x[0], x[2], y[0], y[2]), []).append(i)
        for (file_a, dt_a, file_b, dt_b), idx in by_dtype.items():
            va, vb = A.view(file_a, dt_a), B.view(file_b, dt_b)
            ia = np.array([pta[i][1] for i in idx], np.int64) // np.dtype(dt_a).itemsize
            ib = np.array([ptb[i][1] for i in idx], np.int64) // np.dtype(dt_b).itemsize
            ln = rows[idx, 0] * rows[idx, 2]
            got = _segments(va, vb, ia, ib, ln, tol)
            n_over += got[5]
            if got[1] >= 0 and (got[0] > best[0] or best[1] < 0):
                best = (got[0], idx[got[1]], got[2], got[3], got[4])
        where = None
        if best[1] >= 0:
            i = best[1]
            r, c = divmod(best[2], int(rows[i, 2]))
            where = (f"{A.label(int(pk[i]), 'frame')} (first of the frames showing geometry {int(pa[i])} in A, "
                     f"{int(pb[i])} in B), {'triangle' if part == 'triangles' else 'vertex'} {r}, "
                     f"{A.label(c, tuple(fields or ()))}")
        note = (f"{retri} of {len(pa)} geometries triangulate a polygon otherwise (the same boundary edges)"
                if retri else None)
        e = _result(key, best + (n_over,), tol, where, [int(len(pa)), "rows"], note)
        if retri and e["status"] == "equal":
            e["status"] = "within"
        out.append(e)
    return out


def _retriangulated(A, B, x, y):
    """Whether two parts `triangles` of a geometry (rows of three vertex indices, then a material in bake.bin's) differ
    only by how some polygons are cut into triangles: as many rows, the rows that differ (as index triples) use the
    same boundary edges in both, and their materials are equal (a curve's flat cap, whose sweep Blender orders by
    float32 heights that tie, comes out another valid way). False when they are equal by index."""
    if x[3] != y[3] or x[4] != y[4] or x[4] < 3:
        return False
    ta = A.view(x[0], x[2])[x[1] // np.dtype(x[2]).itemsize:][:x[3] * x[4]].reshape(x[3], x[4])
    tb = B.view(y[0], y[2])[y[1] // np.dtype(y[2]).itemsize:][:y[3] * y[4]].reshape(y[3], y[4])
    d = np.any(ta != tb, axis=1)
    if not d.any() or np.any(ta[d, 3:] != tb[d, 3:]):
        return False

    def edges(t):
        t = t[:, :3].astype(np.int64)
        e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
        u, c = np.unique(e, axis=0, return_counts=True)
        return u[c % 2 == 1]

    ea, eb = edges(ta[d]), edges(tb[d])
    return ea.shape == eb.shape and bool(np.array_equal(ea, eb))


def compare_screen(A, B, key, ra, rb, tol_of):
    """A screen type word on every frame it shows, decoded from each bake's lit.bin (mkmmd.core.fitgeo.decode)."""
    from .core import fitgeo as FG
    la, lb = A.view(A.doc["lit"].get("file") or "lit.bin", "u1"), B.view(B.doc["lit"].get("file") or "lit.bin", "u1")
    fa, fb = np.asarray(ra["frames"]), np.asarray(rb["frames"])
    if len(fa) != len(fb):
        return [_entry(key, "shape", note=f"frames {len(fa)} against {len(fb)}")]
    worst, out, welded = {}, [], {}
    for k in np.flatnonzero((fa >= 0) | (fb >= 0)):                # a word's frames: tens to hundreds
        da, db = FG.decode(la, ra, int(k)), FG.decode(lb, rb, int(k))
        if (da is None) != (db is None):
            worst.setdefault("shown", (float("inf"), int(k), "shown in one bake only"))
            continue
        if da is None:
            continue
        if da["position"].shape != db["position"].shape:            # one bake welds what the other does not
            for part, mx in welded_gap(da, db, tol_of(f"{key}/position")).items():
                if mx > welded.get(part, (-1.0,))[0]:
                    welded[part] = (mx, int(k))
            continue
        arrays = {"position": (da["position"], db["position"]), "normal": (da["normal"], db["normal"]),
                  "triangles": (da["tris"], db["tris"])}
        arrays.update({f"attributes/{a}": (da["attrs"][a], db["attrs"].get(a)) for a in da["attrs"]})
        for part, (x, y) in arrays.items():
            if y is None or x.shape != y.shape:
                worst.setdefault(part, (float("inf"), int(k), f"shape {x.shape} against "
                                                               f"{None if y is None else y.shape}"))
                continue
            d = np.abs(x.astype(np.float64) - y.astype(np.float64))
            if d.size and d.max() > worst.get(part, (-1.0,))[0]:
                p = int(np.argmax(d))
                worst[part] = (float(d.flat[p]), int(k),
                               "element " + ", ".join(str(int(i)) for i in np.unravel_index(p, d.shape)))
    for part, (mx, k, what) in sorted(worst.items()):
        tol = tol_of(f"{key}/{part}")
        e = _entry(f"{key}/{part}", "over" if mx > tol else ("within" if mx > 0 else "equal"), max=mx, tol=tol)
        if mx > 0:
            e["where"] = f"{A.label(k, 'frame')}, {what}"
        out.append(e)
    for part, (mx, k) in sorted(welded.items()):
        tol = tol_of(f"{key}/{part}")
        out.append(_entry(f"{key}/{part}", OUTLINE_WELD if mx <= tol else "over", max=mx, tol=tol,
                          where=f"{A.label(k, 'frame')}", note="vertex counts differ: the same triangles, matched "
                          "by their corners (an outline welded in one bake only)"))
    return out


def _cyclic_gap(x, y):
    """(t, 3, c) corners of matched triangles: per pair the largest corner difference under the cyclic turn of y's
    corners that fits best, and that turn."""
    g = np.stack([np.abs(x - np.roll(y, -r, axis=1)).max(axis=(1, 2)) for r in range(3)], 1)
    return g.min(1), g.argmin(1)


def welded_gap(da, db, tol):
    """Two decoded frames of a screen word with other vertex counts (Blender's bake welds an outline's discs on their
    letters, the native one holds them apart: mkmmd/native/screentype.py): {part: the largest difference} of their
    triangles, per slot each matched to the other bake's triangle closest by its corners under a cyclic turn (both ways,
    within `tol`): the positions' largest difference, then the normals and attributes at those corners; inf where
    the slots differ or a triangle has no match. The counts may differ by triangles twice over: Blender's weld drops a
    polygon on the same vertices as an earlier one, and on a wobbling letter whether two band quads under 1e-5 em apart
    weld into one changes with its turn's last float32 bits."""
    inf = {"position": float("inf")}
    if [s[0] for s in da["slots"]] != [s[0] for s in db["slots"]]:
        return inf
    keys = [a for a in da["attrs"] if a in db["attrs"]]
    out = {"position": 0.0, "normal": 0.0, **{f"attributes/{a}": 0.0 for a in keys}}
    for (_, fa, na), (_, fb, nb) in zip(da["slots"], db["slots"]):
        ta, tb = da["tris"][fa:fa + na].astype(np.int64), db["tris"][fb:fb + nb].astype(np.int64)
        pa, pb = da["position"].astype(np.float64)[ta], db["position"].astype(np.float64)[tb]
        for x, y, tx, ty, dx, dy in ((pa, pb, ta, tb, da, db), (pb, pa, tb, ta, db, da)):
            m, gap, turn = _match(x, y, tol)
            if (m < 0).any():
                return inf
            out["position"] = max(out["position"], float(gap.max(initial=0.0)))
            corner = ty[m][np.arange(len(m))[:, None], (np.arange(3)[None] + turn[:, None]) % 3]
            for part, u, v in [("normal", dx["normal"], dy["normal"])] + \
                    [(f"attributes/{a}", dx["attrs"][a], dy["attrs"][a]) for a in keys]:
                d = np.abs(np.asarray(u, np.float64)[tx] - np.asarray(v, np.float64)[corner])
                out[part] = max(out[part], float(d.max(initial=0.0)))
    return out


def _match(x, y, r):
    """Each triangle of `x` (m, 3, 3: corners) to the triangle of `y` (n, 3, 3) whose corners are closest under a
    cyclic turn, among those whose centroid's x is within `r` (a sweep along x): (its index or -1 past `r`, the
    largest corner difference, the turn)."""
    a, b = x.mean(1), y.mean(1)
    order = np.argsort(b[:, 0], kind="stable")
    xs = b[order, 0]
    lo, hi = np.searchsorted(xs, a[:, 0] - r), np.searchsorted(xs, a[:, 0] + r, side="right")
    best, arg, turn = np.full(len(a), np.inf), np.full(len(a), -1, np.int64), np.zeros(len(a), np.int64)
    for off in range(int((hi - lo).max(initial=0))):
        i = lo + off
        ok = i < hi
        j = order[np.minimum(i, len(xs) - 1)]
        g, t = _cyclic_gap(x, y[j])
        g = np.where(ok, g, np.inf)
        better = g < best
        best[better], arg[better], turn[better] = g[better], j[better], t[better]
    arg[best > r] = -1
    return arg, best, turn


def _skipper(globs):
    """A test of a "/"-joined path against fnmatch `globs`, made once."""
    return re.compile("|".join(fnmatch.translate(s) for s in globs)).match


def json_diff(a, b, tol, skip, path=(), out=None, count=None):
    """Differences of two JSON values outside the paths `skip` (_skipper) matches: [(path, a, b)] (the first JSON_KEEP;
    count[0] counts them all)."""
    if out is None:
        out, count = [], [0]
    p = "/".join(path)
    if path and skip(p):
        return out, count

    def differ(x, y):
        count[0] += 1
        if len(out) < JSON_KEEP:
            out.append((p, _brief(x), _brief(y)))
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                sub = "/".join(path + (k,))
                if not skip(sub):
                    count[0] += 1
                    if len(out) < JSON_KEEP:
                        out.append((sub, _brief(a.get(k, "<missing>")), _brief(b.get(k, "<missing>"))))
                continue
            json_diff(a[k], b[k], tol, skip, path + (k,), out, count)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            differ(f"{len(a)} items", f"{len(b)} items")
            return out, count
        if a and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in a) and \
                all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in b):
            d = np.abs(np.asarray(a, float) - np.asarray(b, float))
            if d.size and not (d <= tol).all():                    # NaN never within
                i = int(np.argmax(np.where(np.isnan(d), np.inf, d)))
                count[0] += 1
                if len(out) < JSON_KEEP:
                    out.append((f"{p}/{i}", a[i], b[i]))
            return out, count
        for x, y in zip(a, b):
            json_diff(x, y, tol, skip, path + ("#",), out, count)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
            and not isinstance(b, bool):
        if not abs(float(a) - float(b)) <= tol and not (a != a and b != b):
            differ(a, b)
    elif a != b or type(a) is not type(b):
        differ(a, b)
    return out, count


def _brief(v):
    s = json.dumps(v, ensure_ascii=False)
    return v if len(s) <= 120 else s[:117] + "..."


def _bytes_equal(pa, pb):
    """(equal, first differing BYTE or None)."""
    sa, sb = os.path.getsize(pa), os.path.getsize(pb)
    if sa != sb:
        return False, min(sa, sb)
    if sa == 0:
        return True, None
    a, b = np.memmap(pa, "u1", "r"), np.memmap(pb, "u1", "r")
    for i in range(0, sa, BATCH):
        d = np.flatnonzero(a[i:i + BATCH] != b[i:i + BATCH])
        if d.size:
            return False, i + int(d[0])
    return True, None


RIBBON_NORMALS, RIBBON_POSITIONS = 6e-4, 2.4e-7         # the director's ruling (two float32 steps at these coordinates)
POINTS = 1e-3                    # the director's ruling: lit.points (world positions far from the origin: float32 steps)
IMAGE_SAME = "image: same pixels, other encoding"
OUTLINE_WELD = "outline weld"
CLASSES = ("hidden", "ribbon normals", "points", IMAGE_SAME, OUTLINE_WELD)   # named classes: counted apart, not failing


def point_positions(entries):
    """A layer point's positions (`lit.points/KEY`) over the tolerance but within POINTS: class "points"."""
    return [dict(e, status="points", note=f"within {POINTS:g}") if e["status"] == "over" and
            e["key"].startswith("lit.points/") and (e.get("max") or 0.0) <= POINTS else e for e in entries]


def _same_pixels(pa, pb):
    """Whether two image files decode to the same pixels (RGB against RGBA with alpha 255 everywhere: the same);
    False when either is no image PIL reads."""
    try:
        from PIL import Image
        with Image.open(pa) as ia, Image.open(pb) as ib:
            if ia.size != ib.size:
                return False
            a, b = np.asarray(ia.convert("RGBA")), np.asarray(ib.convert("RGBA"))
    except Exception:  # noqa: BLE001 - not an image: its bytes are the comparison
        return False
    return bool(np.array_equal(a, b))



def _ribbons(X):
    """The by-frame meshes of bake X made by the ribbon maker, from its own records: a mesh of the ribbons stage's
    collection "Ribbons", not a text, drawn per frame because of its geometry nodes (`why` "modifiers: nodes")."""
    objs = {o["name"]: o for o in X.doc.get("objects") or []}
    return {m["name"] for m in (X.doc.get("lit") or {}).get("meshes") or []
            if m.get("why") == "modifiers: nodes" and m["name"] in objs and not objs[m["name"]].get("text")
            and "Ribbons" in (objs[m["name"]].get("collections") or [])}


def ribbon_normals(A, B, entries):
    """A ribbon's normals over the tolerance but within RIBBON_NORMALS where the same mesh's positions are within
    RIBBON_POSITIONS and its counts, triangles and slots equal (the ribbon maker's vertex normals on rings under a
    millimetre apart: Blender's positions through it give its normals within 7e-7, notes/walkkinds_doc.md): the
    entries as class "ribbon normals"; a ribbon's world vertices (`by_frame/NAME/vertices`) the same when its matrix
    rows agree too."""
    by_key, rib = {e["key"]: e for e in entries}, _ribbons(A) & _ribbons(B)
    ok = ("equal", "within")
    out = []
    for e in entries:
        name = None
        if e["status"] == "over" and (e.get("max") or 0.0) <= RIBBON_NORMALS:
            if e["key"].startswith("lit.meshes/") and e["key"].endswith("/by_frame/attributes/normal"):
                name = e["key"][len("lit.meshes/"):-len("/by_frame/attributes/normal")]
            elif e["key"].startswith("by_frame/") and e["key"].endswith("/vertices"):
                name = e["key"][len("by_frame/"):-len("/vertices")]
        if name is None or name not in rib:
            out.append(e)
            continue
        lit = f"lit.meshes/{name}"
        pos = by_key.get(f"{lit}/by_frame/attributes/position")
        same = (pos is not None and pos["status"] in ok and (pos.get("max") or 0.0) <= RIBBON_POSITIONS
                and all(by_key[k]["status"] in ok for k in (f"{lit}/by_frame/triangles", f"by_frame/{name}/triangles")
                        if k in by_key)
                and not any(x["key"].startswith((f"{lit}/", f"by_frame/{name}/")) and x["status"] in ("shape",)
                            or x["key"] in (f"{lit}/by_frame/slots", f"{lit}/by_frame/shown",
                                            f"by_frame/{name}/shown") for x in entries))
        if same and e["key"].startswith("by_frame/"):
            m = by_key.get(f"{lit}/matrix")
            same = m is None or m["status"] in ok
        out.append(dict(e, status="ribbon normals", note=f"within {RIBBON_NORMALS:g}, positions within "
                                                            f"{RIBBON_POSITIONS:g}") if same else e)
    return out


# ------------------------------------------------------------------------------------------------- bend fit
# A bend table's ref/other entries are discrete choices (an edge of the fan: an index, not a size), alpha/beta follow
# them: two fits of one mesh are compared by what the renderer draws, the corner normals each bake's own tables rebuild
# (mkmmd.core.bend.normals, mkr/src/bend.rs) on the same posed vertices on BEND_FRAMES frames baked. A mesh whose normals
# agree within BEND_SHARE of its vertex-frames over BEND_DEG and a 99th percentile within BEND_P99 degrees is class
# BEND_SAME (bounds from the beds and the bench: docs/native_build.md "bakediff's classes"); else it stays "over".
BEND_SAME = "bend fit: same normals"
BEND_DEG, BEND_SHARE, BEND_P99 = 1.0, 1e-3, 0.05
CLASSES += (BEND_SAME,)
BEND_CELLS = 1 << 21                 # corner-frames evaluated at once
BEND_FRAMES = 64                     # frames measured per mesh: evenly over those A shows it (all when fewer)


def _bend_tables(X, rec):
    """A lit mesh's bend arrays as bend.normals reads them, plus its triangles, rest positions and skin; None when
    the record lacks one."""
    lb = X.doc["lit"].get("file") or "lit.bin"
    nv, a, b = int(rec["vertices"]), rec.get("attributes") or {}, rec.get("bend")
    if not b or "fan" not in a or "bend" not in a:
        return None

    def arr(off, count, dt="<u4", comp=1):
        v = X.view(lb, dt)[int(off) // np.dtype(dt).itemsize:][:int(count) * comp]
        return v.reshape(-1, comp) if comp > 1 else v

    def att(k):
        return arr(a[k]["offset"], nv, DTYPES[a[k]["type"]], int(a[k]["comp"]))
    ab = att("bend")
    t = {"fan": att("fan").reshape(-1).astype(np.int64), "alpha": ab[:, 0].astype(np.float64),
         "beta": ab[:, 1].astype(np.float64), "pos": att("position").astype(np.float64),
         "tris": arr(rec["triangles"]["offset"], rec["triangles"]["count"], comp=3).astype(np.int64)}
    for k in ("center", "ref", "other"):
        t[k] = arr(b[k], b["fans"]).astype(np.int64)
    for k in ("corners", "edges", "faces"):
        t[k] = (arr(b[k]["offsets"], b[k]["count"] + 1).astype(np.int64), arr(b[k]["items"], b[k]["size"]).astype(np.int64))
    if rec.get("kind") == "skinned":
        t["joints"] = np.concatenate([att(j) for j in ("joints", "joints2") if j in a], 1).astype(np.int64)
        t["weights"] = np.concatenate([att(w) for w in ("weights", "weights2") if w in a], 1).astype(np.float64)
    return t


def _runs(off, sel):
    """Items of the runs `sel` of a list (offsets `off`): (item indices, run of each, run starts in the result)."""
    ln = off[sel + 1] - off[sel]
    starts = np.concatenate([[0], np.cumsum(ln)[:-1]]).astype(np.int64)
    return np.repeat(off[sel], ln) + np.arange(int(ln.sum())) - np.repeat(starts, ln), np.repeat(np.arange(len(sel)), ln), starts


def _unit3(v):
    return v / np.maximum(np.sqrt(np.einsum("...j,...j->...", v, v)), 1e-30)[..., None]


def _angle3(a, b):
    return np.arccos(np.clip(np.einsum("...j,...j->...", _unit3(a), _unit3(b)), -1.0, 1.0))


class _BendPlan:
    """bend.normals on the vertices `verts`, every array renumbered onto the vertices `U` it reads, evaluated on a
    batch of frames at once (P: [frames, len(U), 3]): the fans (corners, edges, faces) of table `t`, and per table of
    `sides` (each with `t`'s fans) its reference and other edges, alpha and beta: one normal array per side."""

    def __init__(self, t, verts, U, sides):
        loc = lambda v: np.searchsorted(U, v)                     # noqa: E731 - U holds every vertex used
        fans = np.unique(t["fan"][verts])
        self.vfan = np.searchsorted(fans, t["fan"][verts])
        ci, self.cfan, self.cstart = _runs(t["corners"][0], fans)
        c = t["corners"][1].reshape(-1, 3)[ci]
        faces = np.unique(c[:, 0])
        ti, tface, self.fstart = _runs(t["faces"][0], faces)
        self.tris = loc(t["tris"][t["faces"][1][ti]])
        self.cface, self.cprev, self.cnext = np.searchsorted(faces, c[:, 0]), loc(c[:, 1]), loc(c[:, 2])
        center = t["center"][fans]
        self.ccenter = loc(center[self.cfan])
        ei, self.efan, self.estart = _runs(t["edges"][0], fans)
        self.efar, self.ecenter = loc(t["edges"][1][ei]), loc(center[self.efan])
        self.ecount = np.maximum(np.diff(np.r_[self.estart, len(ei)]), 1)
        self.center = loc(center)
        self.sides = [(loc(s["ref"][fans]), loc(s["other"][fans]), s["alpha"][verts], s["beta"][verts]) for s in sides]
        self.cells = len(c) + len(ti) + len(ei)

    def normals(self, P):
        def seg(x, starts):                                       # sums over runs, along axis 1
            return np.add.reduceat(x, starts, axis=1) if len(starts) else x[:, :0]
        T = P[:, self.tris]
        face_n = _unit3(seg(np.cross(T[:, :, 1] - T[:, :, 0], T[:, :, 2] - T[:, :, 0]), self.fstart))
        c = P[:, self.ccenter]
        w = face_n[:, self.cface] * _angle3(P[:, self.cprev] - c, P[:, self.cnext] - c)[..., None]
        ln = _unit3(seg(w, self.cstart))
        ra = seg(_angle3(P[:, self.efar] - P[:, self.ecenter], ln[:, self.efan]), self.estart) / self.ecount
        pc = P[:, self.center]
        f = self.vfan
        lnf, raf = ln[:, f], ra[:, f]

        def flat(wv):
            d = P[:, wv] - pc
            return _unit3(d - ln * np.einsum("fij,fij->fi", d, ln)[..., None])
        out = []
        for ref, other, alpha, beta in self.sides:
            r, oth = flat(ref), flat(other)
            o = np.cross(ln, r)
            d = np.clip(np.einsum("fij,fij->fi", r, oth), -1.0, 1.0)
            span = np.where(d >= 1.0 - 1e-6, 2 * np.pi,
                            np.where(np.einsum("fij,fij->fi", o, oth) < 0.0, 2 * np.pi - np.arccos(d), np.arccos(d)))
            al = np.where(alpha >= 0.0, alpha * raf, 2 * np.pi + alpha * (2 * np.pi - raf))
            be = beta * span[:, f]
            out.append(_unit3(np.cos(al)[..., None] * lnf + np.sin(al)[..., None] *
                              (np.cos(be)[..., None] * r[:, f] + np.sin(be)[..., None] * o[:, f])))
        return out


def _posed(X, rec, t, U, ks):
    """The vertices U of a lit mesh posed by bake X's rows on bake frames `ks` as the renderer poses them (shape keys,
    the mesh's matrix, its armature: mkr's skin.wgsl): [len(ks), len(U), 3] float64."""
    p = np.broadcast_to(t["pos"][U], (len(ks),) + t["pos"][U].shape).copy()
    mo = rec.get("morphs")
    if mo:
        nk = len(mo["names"])
        vals = _rows_of(X, X.arrays[f"lit.meshes/{rec['name']}/morph_values"])[ks]
        d = X.view(X.doc["lit"].get("file") or "lit.bin", "<f4")[int(mo["deltas"]) // 4:][:nk * int(rec["vertices"]) * 3]
        p += np.einsum("fk,kvj->fvj", vals, d.reshape(nk, -1, 3)[:, U].astype(np.float64))
    M = _rows_of(X, X.arrays[f"lit.meshes/{rec['name']}/matrix"])
    M = M[ks if len(M) > 1 else np.zeros(len(ks), np.int64)].reshape(-1, 4, 3).transpose(0, 2, 1)
    p = np.einsum("fij,fvj->fvi", M[:, :, :3], p) + M[:, None, :, 3]
    if "joints" in t:
        J = _rows_of(X, X.arrays[f"joints/{rec['armature']}"])[ks]           # [frames, bones, 12]
        J = J.reshape(len(ks), J.shape[1], 4, 3).transpose(0, 1, 3, 2)
        W, JI = t["weights"][U], t["joints"][U]
        S = np.einsum("vk,fvkij->fvij", W, J[:, JI])
        S[:, W.sum(1) <= 0.0] = np.eye(4)[:3]
        p = np.einsum("fvij,fvj->fvi", S[:, :, :, :3], p) + S[..., 3]
    return p


def _bend_inputs(A, B, rec, n, tol_of):
    """The rows feeding a mesh's fit that differ between the bakes on its fit frames (bake_lit.Lit's: eight frames of
    the clip, the check frames left out): its morph values, and a skinned mesh's matrix and armature's joints (the fit
    reads the mesh in its own space: a still mesh's matrix moves nothing it fits)."""
    check = {0, n // 2, n - 1}
    fit = sorted({int(round(x)) for x in np.linspace(0, n - 1, 10)[1:-1]} - check) or [0]
    keys = [f"lit.meshes/{rec['name']}/morph_values"]
    if rec.get("armature"):
        keys += [f"lit.meshes/{rec['name']}/matrix", f"joints/{rec['armature']}"]
    out = []
    for k in keys:
        if k in A.arrays and k in B.arrays:
            ra, rb = _rows_of(A, A.arrays[k]), _rows_of(B, B.arrays[k])
            ra, rb = (r[fit] if len(r) > 1 else r for r in (ra, rb))
            if ra.shape[1:] == rb.shape[1:] and np.abs(ra - rb).max(initial=0.0) > tol_of(k):
                out.append(f"{k} (max {np.abs(ra - rb).max():.3g})")
    return out


def bend_measure(A, B, ra, rb, n):
    """Corner normals of one mesh rebuilt by each bake's own tables on bake A's posed vertices on BEND_FRAMES frames A shows
    it: {"vertex_frames", "vertices" (rebuilt), "over_1deg" (count), "share", "p99", "max" (degrees), "where",
    "untouched_deg"}, or a reason (str) it cannot be measured. Only vertices whose fan's frame (center, ref, other,
    corners, edges) differs or whose alpha or beta differ by more than BEND_ULP are rebuilt; the others count as 0 in
    the share and percentile, and `untouched_deg` bounds them: a change d of alpha or beta turns a normal by at most
    2 pi d radians (alpha scales an angle under a whole turn, beta one under a whole turn round lnor). The percentile
    is a histogram's (bins of 1/100 of a decade from 1e-7 degree: its upper edge, within 2.4 %)."""
    ta, tb = _bend_tables(A, ra), _bend_tables(B, rb)
    if ta is None or tb is None:
        return "a bake has no bend arrays for it"
    if len(ta["pos"]) != len(tb["pos"]) or not np.array_equal(ta["pos"], tb["pos"]) or \
            not np.array_equal(ta["tris"], tb["tris"]):
        return "rest positions or triangles differ"

    def fan_key(t):                  # per vertex what its fan's rebuild reads: center, ref, other, corners, edges
        f = t["fan"]
        lc = t["corners"][0][f + 1] - t["corners"][0][f]
        le = t["edges"][0][f + 1] - t["edges"][0][f]
        return np.stack([t["center"][f], t["ref"][f], t["other"][f], lc, le], 1)
    dab = np.abs(ta["alpha"] - tb["alpha"]) + np.abs(ta["beta"] - tb["beta"])
    diff_v = (dab > BEND_ULP) | (fan_key(ta) != fan_key(tb)).any(1)
    same_lists = all(np.array_equal(ta[k][0], tb[k][0]) and np.array_equal(ta[k][1], tb[k][1])
                     for k in ("corners", "edges", "faces")) and np.array_equal(ta["fan"], tb["fan"])
    if not same_lists:
        diff_v[:] = True
    verts = np.flatnonzero(diff_v)
    shown = f"lit.meshes/{ra['name']}/shown"
    ks = np.flatnonzero(_rows_of(A, A.arrays[shown]).ravel() > 0) if shown in A.arrays else np.arange(n)
    if len(ks) > BEND_FRAMES:        # a sample: the share and percentile are estimates over evenly spaced frames
        ks = ks[np.unique(np.linspace(0, len(ks) - 1, BEND_FRAMES).round().astype(np.int64))]
    total = len(ta["pos"]) * len(ks)
    res = {"vertex_frames": total, "vertices": int(len(verts)), "over_1deg": 0, "share": 0.0, "p99": 0.0, "max": 0.0,
           "where": None, "untouched_deg": float(np.degrees(2 * np.pi * dab[~diff_v].max(initial=0.0)))}
    if not len(verts) or not len(ks):
        return res
    plans = []
    for t in (ta, tb):
        fans = np.unique(t["fan"][verts])
        ci = _runs(t["corners"][0], fans)[0]
        c = t["corners"][1].reshape(-1, 3)[ci]
        ti = _runs(t["faces"][0], np.unique(c[:, 0]))[0]
        plans.append(np.concatenate([t["center"][fans], t["ref"][fans], t["other"][fans], c[:, 1:].ravel(),
                                     t["edges"][1][_runs(t["edges"][0], fans)[0]], t["tris"][t["faces"][1][ti]].ravel()]))
    U = np.unique(np.concatenate(plans))
    if same_lists:                   # one set of fans: their lnor and edge angle once, each bake's frames on them
        plans = [_BendPlan(ta, verts, U, (ta, tb))]
    else:
        plans = [_BendPlan(ta, verts, U, (ta,)), _BendPlan(tb, verts, U, (tb,))]
    step = max(1, BEND_CELLS // max(max(p.cells for p in plans), len(U), 1))
    hist = np.zeros(BEND_BINS + 1, np.int64)
    over, worst, where = 0, 0.0, None
    for i in range(0, len(ks), step):
        kk = ks[i:i + step]
        P = _posed(A, ra, ta, U, kk)
        na, nb = [n for p in plans for n in p.normals(P)]
        deg = np.nan_to_num(np.degrees(_angle3(na, nb)), nan=180.0)
        over += int(np.count_nonzero(deg > BEND_DEG))
        hist += np.bincount(_bend_bin(deg.ravel()), minlength=BEND_BINS + 1)
        j = int(np.argmax(deg))
        if deg.flat[j] > worst:
            f, v = np.unravel_index(j, deg.shape)
            worst, where = float(deg.flat[j]), f"{A.label(int(kk[f]), 'frame')}, vertex {int(verts[v])}"
    hist[0] += total - len(verts) * len(ks)                # the vertices not rebuilt
    b = int(np.searchsorted(np.cumsum(hist), int(np.ceil(0.99 * total))))
    p99 = 0.0 if b == 0 else float(10.0 ** (BEND_LOG0 + b / 100.0))
    res.update(over_1deg=over, share=over / total, p99=p99, max=worst, where=where)
    return res


BEND_ULP = 1e-6                      # alpha/beta differences up to this are not rebuilt (bounded: `bend_measure`)
BEND_LOG0, BEND_BINS = -7.0, 950     # the percentile's histogram: 1e-7 to 180 degrees, 100 bins a decade


def _bend_bin(deg):
    """Histogram bins of angles (degrees): 0 under 1e-7, else 1 + hundredths of a decade above it."""
    b = np.floor((np.log10(np.maximum(deg, 1e-300)) - BEND_LOG0) * 100.0) + 1
    return np.clip(b, 0, BEND_BINS).astype(np.int64)
def bend_normals(A, B, entries, tol_of):
    """A mesh whose bend entries (`bend/...`, `attributes/bend`, `attributes/fan`) are over: measured by the normals
    its tables draw (`bend_measure`); within the bounds, those entries as class BEND_SAME with the numbers in their
    note, else they stay "over" with the numbers and, either way, the fit's inputs that differ (`_bend_inputs`: a
    differing input, else the fit's own ties)."""
    meshes = {}
    for e in entries:
        k = e["key"]
        if e["status"] == "over" and k.startswith("lit.meshes/") and \
                re.search(r"/(bend/|attributes/bend$|attributes/fan$)", k):
            meshes.setdefault(k[len("lit.meshes/"):].split("/")[0], []).append(e)
    if not meshes:
        return entries
    recs = [{m["name"]: m for m in (X.doc.get("lit") or {}).get("meshes") or []} for X in (A, B)]
    verdict = {}
    for name in meshes:
        ra, rb = recs[0].get(name), recs[1].get(name)
        m = bend_measure(A, B, ra, rb, A.n) if ra and rb else "not a lit mesh of both bakes"
        if isinstance(m, str):
            verdict[name] = ("over", f"bend fit not measured: {m}")
            continue
        inputs = _bend_inputs(A, B, ra, A.n, tol_of)
        same = m["share"] <= BEND_SHARE and m["p99"] <= BEND_P99
        cause = ("input: " + ", ".join(inputs)) if inputs else "the fit's own ties (its inputs equal)"
        verdict[name] = (BEND_SAME if same else "over",
                         f"bend fit: normals of each bake's tables on A's posed vertices, {m['vertices']} vertices "
                         f"rebuilt: {m['over_1deg']} of {m['vertex_frames']} vertex-frames over {BEND_DEG:g} deg "
                         f"({100 * m['share']:.4f} %), p99 {m['p99']:.4f} deg, max {m['max']:.3f} deg at {m['where']} "
                         f"(the others within {m['untouched_deg']:.1e} deg); "
                         f"{cause}", m)
    out = []
    for e in entries:
        name = e["key"][len("lit.meshes/"):].split("/")[0] if e["key"].startswith("lit.meshes/") else None
        if name in verdict and any(e is x for x in meshes[name]):
            v = verdict[name]
            e = dict(e, status=v[0], note=v[1])
            if len(v) > 2:
                e["bend"] = v[2]
        out.append(e)
    return out

def diff(a_dir, b_dir, tols=None):
    """The report of two bakes (module docstring): {"ok", "arrays": [entry, worst first], "json": [...], ...}."""
    t0 = time.time()
    tol_of = tols if isinstance(tols, Tol) else Tol(tols)
    A, B = Bake(a_dir), Bake(b_dir)
    entries = []
    if A.n != B.n or A.frame0 != B.frame0:
        entries.append(_entry("frames", "shape", note=f"A frames {A.frame0} + {A.n}, B {B.frame0} + {B.n}"))
    # a bake without scene.glb (the native build's: what reads it writes it, mkmmd/scene_glb.py) is not missing its
    # entries: the glb is compared only when both bakes have one
    no_glb = A.glb is None or B.glb is None
    glb_file = {X.doc.get("glb") or "scene.glb" for X in (A, B)} if no_glb else set()
    for key in sorted(k for k in set(A.arrays) | set(B.arrays) if not (no_glb and k.startswith("glb/"))):
        if key not in B.arrays:
            entries.append(_entry(key, "missing_in_b", shape_a=list(A.arrays[key].shape)))
        elif key not in A.arrays:
            entries.append(_entry(key, "missing_in_a", shape_b=list(B.arrays[key].shape)))
        else:
            entries.append(hidden_only(A, B, compare_array(A, B, A.arrays[key], B.arrays[key], tol_of(key)),
                                       tol_of(key)))
    for key in sorted(set(A.geoms) | set(B.geoms)):
        if key not in B.geoms or key not in A.geoms:
            entries.append(_entry(key, "missing_in_b" if key in A.geoms else "missing_in_a"))
        else:
            entries.extend(compare_geoms(A, B, A.geoms[key], B.geoms[key], tol_of))
    for key in sorted(set(A.screen) | set(B.screen)):
        if key not in B.screen or key not in A.screen:
            entries.append(_entry(key, "missing_in_b" if key in A.screen else "missing_in_a"))
        else:
            entries.extend(compare_screen(A, B, key, A.screen[key], B.screen[key], tol_of))
    # the files no array covers: compared as bytes
    covered = {x.file for x in A.arrays.values()} | {x.file for x in B.arrays.values()} | A.covers | B.covers
    covered.add("bake.json")
    for f in sorted((A.files() | B.files()) - covered - glb_file):
        if f not in B.files() or f not in A.files():
            entries.append(_entry(f, "missing_in_b" if f in A.files() else "missing_in_a"))
            continue
        same, at = _bytes_equal(os.path.join(a_dir, f), os.path.join(b_dir, f))
        if same:
            entries.append(_entry(f, "equal", max=0.0))
        elif _same_pixels(os.path.join(a_dir, f), os.path.join(b_dir, f)):
            entries.append(_entry(f, IMAGE_SAME, note=f"bytes differ from byte {at}, decoded pixels the same"))
        else:
            entries.append(_entry(f, "over", max=float("inf"), where=f"byte {at}", note="bytes differ"))
    for f in sorted(covered - {"bake.json"} - glb_file):
        gone = [side for side, X in (("a", A), ("b", B)) if not os.path.exists(os.path.join(X.folder, f))]
        if len(gone) == 2:
            entries.append(_entry(f, "problem", note="named by both bakes, in neither"))
        elif gone:
            entries.append(_entry(f, f"missing_in_{gone[0]}"))
    # bake.json beyond its arrays
    jd, count = json_diff(A.doc, B.doc, tol_of("bake.json"), _skipper(JSON_SKIP))
    if A.glb is not None and B.glb is not None:
        ga = {k: v for k, v in A.glb.items() if k != "_bin"}
        gb = {k: v for k, v in B.glb.items() if k != "_bin"}
        jd2, c2 = json_diff(ga, gb, tol_of("glb"), _skipper(GLB_SKIP))
        jd += [("glb:" + p, x, y) for p, x, y in jd2]
        count[0] += c2[0]
    for p, x, y in jd:
        entries.append(_entry("bake.json:" + p if not p.startswith("glb:") else p, "json", a=x, b=y))
    ma, mb = A.marks(), B.marks()
    for m in sorted(ma ^ mb, key=lambda m: (m[0], m[1], m[2] or "")):
        entries.append(_entry(f"per_frame:{m[0]}", "marks", note=f"{m[1]} floats a row, scope {m[2]}: only in "
                                                                f"{'A' if m in ma else 'B'}"))
    for side, X in (("A", A), ("B", B)):
        for p in X.problems:
            entries.append(_entry(f"layout:{side}", "problem", note=p))
    entries = bend_normals(A, B, point_positions(ribbon_normals(A, B, entries)), tol_of)
    rank = {"missing_in_a": 0, "missing_in_b": 0, "shape": 0, "marks": 1, "json": 1, "problem": 1}
    entries.sort(key=lambda e: (rank.get(e["status"], 2), -(e.get("max") or 0.0), e["key"]))
    bad = [e for e in entries if e["status"] not in ("equal", "within") + CLASSES]
    check = {side: ((X.doc.get("lit") or {}).get("check") or {}).get("worst_mm") for side, X in (("a", A), ("b", B))}
    return {"a": a_dir, "b": b_dir, "tol": tol_of.default, "ok": not bad, "arrays": entries,
            "json_differences": count[0], "check_worst_mm": check, "seconds": round(time.time() - t0, 2),
            "counts": {s: sum(1 for e in entries if e["status"] == s) for s in sorted({e["status"] for e in entries})}}


def _line(e):
    mx = e.get("max")
    val = "" if mx is None else ("inf" if mx == float("inf") else f"{mx:.3e}")
    bits = [f"{e['status']:<13}", f"{val:>10}", e["key"]]
    if e.get("where"):
        bits.append(f"at {e['where']}")
    if "a" in e or "b" in e:
        bits.append(f"a={e.get('a')!r} b={e.get('b')!r}")
    for k in ("shape_a", "shape_b", "note"):
        if e.get(k) is not None:
            bits.append(f"{k}={e[k]}")
    if e.get("over"):
        bits.append(f"({e['over']} over)")
    return "  ".join(bits)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m mkmmd.bakediff", description=__doc__.split("\n\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tol", action="append", default=[],
                    help="the largest absolute difference allowed (default 1e-5), or GLOB=TOL for the arrays whose key "
                         "matches GLOB (the last match wins)")
    ap.add_argument("--json", help="write the whole report here")
    ap.add_argument("--all", action="store_true", help="list every array, not only those that differ and the 20 worst")
    args = ap.parse_args(argv)
    for d in (args.a, args.b):
        if not os.path.isfile(os.path.join(d, "bake.json")):
            ap.error(f"{d} is not a bake (no bake.json)")
    rep = diff(args.a, args.b, args.tol)
    shown = 0
    for e in rep["arrays"]:
        if args.all or e["status"] not in ("equal", "within") or (e["status"] == "within" and shown < 20):
            print(_line(e))
            shown += e["status"] == "within"
    if rep["json_differences"] > JSON_KEEP:
        print(f"... {rep['json_differences'] - JSON_KEEP} more JSON differences")
    worst = next((e for e in rep["arrays"] if e.get("max")), None)
    print(f"{'SAME' if rep['ok'] else 'DIFFERENT'} within {rep['tol']:g}: {len(rep['arrays'])} entries "
          f"{rep['counts']}; worst {worst['key'] + ' ' + format(worst['max'], '.3e') if worst else '-'}; "
          f"self-check worst mm A {rep['check_worst_mm']['a']} B {rep['check_worst_mm']['b']}; {rep['seconds']} s")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, ensure_ascii=False, indent=1, default=float)
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
