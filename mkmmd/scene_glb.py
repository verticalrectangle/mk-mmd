"""A build's scene.glb, written when the build did not write it (docs/native_build.md: "scene.glb"). The bake folder
holds what mkr and mk render's plan read; scene.glb holds every mesh the bake draws from it (`bake.json` `nodes`) as
Blender's glTF exporter writes them, read by the site's scene viewer and `mk export web` (scene/draw.js `SceneGL`, its
`openGLB`) and mk render's engine "mk" (render/passes.js `PassGL`). `scene_glb(bake_dir)` answers its path, writing it
first when it is missing: with a saved .blend beside the bake (a Blender build), Blender exports it as the bake did (op
`bake_glb`, mkmmd/blender/ops_bake.py); else (a native build) `write_native` writes it from the bake folder itself.

What the readers read, and so what `write_native` writes: each node of `nodes` by its name with its mesh (and skin:
`joints` as nodes named by the armature's bones, in the bake's bone order); each primitive's mode, POSITION (with
min/max: the viewer's bounds), NORMAL, TEXCOORD_0, JOINTS_0, WEIGHTS_0, indices, material and morph targets' POSITION
(the bake's `morphs` order: a target the bake never weights is all zeros); each material's name, baseColorFactor,
baseColorTexture (its image's bytes and mimeType), alphaMode, alphaCutoff and doubleSided. Nothing else (no node
transforms: the bake's rows place every node; no inverse binds, no extensions, no other material fields).

The arrays are the bake's lit meshes (`lit.meshes`: the glTF exporter's vertex space, `nodes[].vertices`), as the
exporter writes them: a slot's triangles as a primitive; UV v flipped; normals rounded to 4 digits and normalised in
float32 in Blender's axes (a zero normal +Z), and for a mesh an armature deforms rotated by its node matrix in float64
and normalised again; a "world" mesh's positions and targets through its matrix on frame0 in float64; weights
of 1e-4 or less dropped and the rest normalised in float32. Materials follow the exporter's reading of the node tree
(`_GltfMaterial`) on the material records (`lit.materials`, MMD materials as `plain_materials` leaves them). Where the
bake's records hold less than Blender had, the result is the nearest: a lit vertex merges corners whose normals or
weights Blender held apart below lit's own split (a few in ten thousand corners, within 1e-4)."""
import json
import os
import struct
from pathlib import Path

import numpy as np


class SceneGlbError(RuntimeError):
    """scene.glb is missing and cannot be written."""


def scene_glb(bake_dir):
    """The bake's scene.glb (a Path), written when it is missing: from the saved .blend beside the bake when there is
    one no newer than the bake, else natively from the bake folder."""
    bake_dir = Path(bake_dir)
    glb = bake_dir / "scene.glb"
    if glb.is_file():
        return glb
    if not (bake_dir / "bake.json").is_file():
        raise SceneGlbError(f"no bake at {bake_dir}: `mk build` bakes it")
    blend = bake_dir.with_suffix(".blend")
    tmp = bake_dir / f"scene.{os.getpid()}.tmp.glb"
    try:
        if blend.is_file() and blend.stat().st_mtime <= (bake_dir / "bake.json").stat().st_mtime:
            from . import bridge
            bridge.run("bake_glb", {"bake": str(bake_dir), "out": str(tmp)}, blend=blend, timeout=3600)
        else:
            write_native(bake_dir, tmp)
        os.replace(tmp, glb)
    finally:
        tmp.unlink(missing_ok=True)
    return glb


# ------------------------------------------------------------------------------------------------- the native writer
F32, U32 = np.float32, np.uint32
FLOAT, UINT, USHORT = 5126, 5125, 5123
TO_BL = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)      # glTF axes -> Blender's (x, -z, y): exact
MIN_INFLUENCE = 1e-4                                            # the exporter's skin weight floor
MIME = {"PNG": "image/png", "JPEG": "image/jpeg"}               # kept as they are; any other format becomes a PNG


def _norm32(v):
    """The exporter's normalize_vecs: in float32, a zero vector left zero."""
    v = np.ascontiguousarray(v, F32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    np.divide(v, n, out=v, where=n != 0)
    return v


def _normals(N, skin_rot):
    """The exporter's NORMAL of lit normals N (glTF axes): in Blender's axes rounded to 4 digits and normalised in
    float32, a zero one +Z; a mesh an armature deforms then through `skin_rot` (Blender axes; float64),
    normalised again."""
    b = np.round(np.ascontiguousarray(N @ TO_BL.T, F32), 4)
    n = np.linalg.norm(b, axis=1, keepdims=True)
    np.divide(b, n, out=b, where=n != 0)
    b[n[:, 0] == 0] = (0.0, 0.0, 1.0)
    if skin_rot is not None:
        b = _norm32(b.astype(float) @ skin_rot.T)
    return np.ascontiguousarray((b.astype(float) @ TO_BL).astype(F32))


def _weights(J, W):
    """JOINTS_0, WEIGHTS_0 of lit's four influences: those over MIN_INFLUENCE by weight (a stable sort), normalised in
    float32; an empty place joint 0, weight 0."""
    W = np.where(W > MIN_INFLUENCE, W, F32(0)).astype(F32)
    order = np.argsort(-W, axis=1, kind="stable")
    W, J = np.take_along_axis(W, order, 1), np.take_along_axis(J.astype(np.uint16), order, 1)
    J = np.where(W > 0, J, 0).astype(np.uint16)
    s = W.sum(axis=1, keepdims=True, dtype=F32)
    np.divide(W, s, out=W, where=s != 0)
    return J, W


class _Out:
    """The glb being written: its JSON and one binary buffer, an accessor per array."""

    def __init__(self):
        self.doc = {"asset": {"version": "2.0", "generator": "mk native scene.glb"}, "scene": 0, "scenes": [{"nodes": []}],
                    "nodes": [], "meshes": [], "accessors": [], "bufferViews": [], "buffers": []}
        self.chunks, self.size = [], 0

    def view(self, data):
        data = bytes(data)
        pad = -self.size % 4
        if pad:
            self.chunks.append(b"\0" * pad)
            self.size += pad
        self.doc["bufferViews"].append({"buffer": 0, "byteOffset": self.size, "byteLength": len(data)})
        self.chunks.append(data)
        self.size += len(data)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, a, kind, minmax=False):
        a = np.ascontiguousarray(a)
        ct = {np.dtype(F32): FLOAT, np.dtype(U32): UINT, np.dtype(np.uint16): USHORT}[a.dtype]
        acc = {"bufferView": self.view(a.tobytes()), "componentType": ct, "count": len(a), "type": kind}
        if minmax:
            acc.update(min=[float(x) for x in a.min(0)], max=[float(x) for x in a.max(0)])
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def target(self, D):
        """A morph target's POSITION: sparse over its nonzero rows (the readers take a sparse one as it is), or no
        buffer at all when it is all zeros (glTF: an accessor without one is zeros)."""
        nz = np.flatnonzero(D.any(axis=1)).astype(U32)
        acc = {"componentType": FLOAT, "count": len(D), "type": "VEC3"}
        if len(nz):
            acc["sparse"] = {"count": len(nz), "indices": {"bufferView": self.view(nz.tobytes()), "componentType": UINT},
                             "values": {"bufferView": self.view(np.ascontiguousarray(D[nz], F32).tobytes())}}
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def write(self, path):
        doc = {k: v for k, v in self.doc.items() if v != [] or k in ("nodes", "scenes")}
        if self.size:
            doc["buffers"] = [{"byteLength": self.size}]
        js = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        js += b" " * (-len(js) % 4)
        binary = b"".join(self.chunks)
        binary += b"\0" * (-len(binary) % 4)
        total = 12 + 8 + len(js) + (8 + len(binary) if binary else 0)
        with open(path, "wb") as fh:
            fh.write(struct.pack("<III", 0x46546C67, 2, total))
            fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
            if binary:
                fh.write(struct.pack("<II", len(binary), 0x004E4942) + binary)


def _affine(row):
    """A bake row of 12 floats (3x4, column by column) as a 4x4 float64 matrix."""
    M = np.eye(4)
    M[:3, :] = np.asarray(row, F32).reshape(4, 3).T
    return M


def write_native(bake_dir, out):
    """scene.glb of the bake `bake_dir` from its own folder (module docstring): no Blender."""
    bake_dir = Path(bake_dir)
    with open(bake_dir / "bake.json", encoding="utf-8") as fh:
        bj = json.load(fh)
    lit = bj.get("lit") or {}
    bb = np.memmap(bake_dir / "bake.bin", F32, "r") if (bake_dir / "bake.bin").is_file() else None
    lb = np.memmap(bake_dir / "lit.bin", np.uint8, "r") if (bake_dir / "lit.bin").is_file() else None
    meshes = {m["name"]: m for m in lit.get("meshes") or []}
    arms = {a["name"]: a for a in bj.get("armatures") or []}
    morphs = {m["name"]: m for m in bj.get("morphs") or []}
    frames = bj["frames"]
    o = _Out()
    mats = _Materials(o, lit, bake_dir)
    skins = {}

    def arr(spec, dtype, count, comp):
        return np.frombuffer(lb, dtype, count * comp, spec["offset"]).reshape(count, comp)

    for e in bj.get("nodes") or []:
        name = e["name"]
        m = meshes.get(name)
        if m is None:
            raise SceneGlbError(f"{name!r}: a node of the bake with no lit mesh to write it from")
        nv, A = m["vertices"], m["attributes"]
        P = arr(A["position"], F32, nv, 3)
        N = arr(A["normal"], F32, nv, 3)
        uvk = next((k for k in A if k.startswith("uv:")), None)
        U = arr(A[uvk], F32, nv, 2) if uvk else None
        T = np.frombuffer(lb, U32, m["triangles"]["count"] * 3, m["triangles"]["offset"]).reshape(-1, 3)
        skinned = bool(e.get("armature")) and "joints" in A
        world = e["vertices"] == "world"
        if world:          # the exporter's world on the export frame (frame0, row 0), in Blender's axes, float64
            M = _affine(bb[m["matrix"]["offset"]:m["matrix"]["offset"] + 12])
            R, t = TO_BL @ M[:3, :3] @ TO_BL.T, TO_BL @ M[:3, 3]
            to_world = lambda X: ((np.ascontiguousarray(X @ TO_BL.T, F32).astype(float) @ R.T + t)  # noqa: E731
                                  .astype(F32).astype(float) @ TO_BL).astype(F32)
            Pw = to_world(P)
        else:
            R, Pw = np.eye(3), P
        Nw = _normals(N, R if skinned else None)
        Uw = None
        if U is not None:
            Uw = np.array(U, F32)
            Uw[:, 1] = F32(1) - Uw[:, 1]
        if skinned:
            J, W = _weights(arr(A["joints"], np.uint16, nv, 4), arr(A["weights"], F32, nv, 4))
        targets = None
        if e["name"] in morphs:                # every target of the bake's rows; lit's (those ever weighted) by row
            mrow = morphs[e["name"]]
            rows = np.asarray(bb[mrow["offset"]:mrow["offset"] + mrow["count"] * frames]).reshape(frames, -1)
            targets = [None] * mrow["count"]
            mm = m.get("morphs")
            if mm:
                nk = len(mm["names"])
                vals = np.asarray(bb[mm["values"]:mm["values"] + nk * frames]).reshape(frames, nk)
                D = np.frombuffer(lb, F32, nk * nv * 3, mm["deltas"]).reshape(nk, nv, 3)
                for k in range(nk):
                    col = np.flatnonzero((rows == vals[:, [k]]).all(axis=0) & ~np.isin(
                        np.arange(rows.shape[1]), [i for i, x in enumerate(targets) if x is not None]))
                    if not len(col):
                        raise SceneGlbError(f"{name!r}: morph {mm['names'][k]!r} matches no row of the bake's morphs")
                    targets[col[0]] = to_world(P + D[k]) - Pw if world else D[k]
        prims = []
        slots = m.get("slots") or [[0, 0, len(T)]]
        for s, start, count in slots:
            if not count:
                continue
            tri = T[start:start + count]
            used, inv = np.unique(tri, return_inverse=True)
            attrs = {"POSITION": o.accessor(Pw[used], "VEC3", minmax=True), "NORMAL": o.accessor(Nw[used], "VEC3")}
            if Uw is not None:
                attrs["TEXCOORD_0"] = o.accessor(Uw[used], "VEC2")
            if skinned:
                attrs["JOINTS_0"] = o.accessor(J[used], "VEC4")
                attrs["WEIGHTS_0"] = o.accessor(W[used], "VEC4")
            prim = {"attributes": attrs, "indices": o.accessor(inv.reshape(-1).astype(U32), "SCALAR"), "mode": 4}
            mi = mats.index(m["materials"][s] if s < len(m["materials"]) else None)
            if mi is not None:
                prim["material"] = mi
            if targets is not None:
                prim["targets"] = [{"POSITION": o.target(np.zeros((len(used), 3), F32) if d is None else d[used])}
                                   for d in targets]
            prims.append(prim)
        node = {"name": name}
        if prims:
            o.doc["meshes"].append({"name": name, "primitives": prims})
            node["mesh"] = len(o.doc["meshes"]) - 1
        if skinned:
            arm = e["armature"]
            if arm not in skins:
                at = len(o.doc["nodes"])
                o.doc["nodes"].extend({"name": b} for b in arms[arm]["bones"])
                o.doc.setdefault("skins", []).append({"name": arm, "joints": list(range(at, at + len(arms[arm]["bones"])))})
                skins[arm] = len(o.doc["skins"]) - 1
            node["skin"] = skins[arm]
        o.doc["nodes"].append(node)
        o.doc["scenes"][0]["nodes"].append(len(o.doc["nodes"]) - 1)
    o.write(out)


# ------------------------------------------------------------------------- the exporter's reading of a node tree
class _Sock:
    __slots__ = ("tree", "node", "rec", "out")

    def __init__(self, tree, node, rec, out):
        self.tree, self.node, self.rec, self.out = tree, node, rec, out

    @property
    def type(self):
        return self.rec["type"]

    @property
    def name(self):
        return self.rec["name"]

    def links(self):
        """(from node, from socket) of the links into this input."""
        return self.tree.into.get((self.node["name"], self.rec["identifier"]), [])


class _Tree:
    """A node tree record with its links by socket."""

    def __init__(self, rec, groups):
        self.rec, self.groups = rec, groups
        self.nodes = {n["name"]: n for n in rec["nodes"]}
        self.into, self.outof = {}, {}
        for fn, fs, tn, ts in rec["links"]:
            self.into.setdefault((tn, ts), []).append((fn, fs))
            self.outof.setdefault((fn, fs), []).append((tn, ts))

    def input(self, node, key):
        """An input of `node` by identifier ('#ident'), by name, or by index."""
        ins = node["inputs"]
        if isinstance(key, int):
            rec = ins[key]
        elif key.startswith("#"):
            rec = next(i for i in ins if i["identifier"] == key[1:])
        else:
            rec = next(i for i in ins if i["name"] == key)
        return _Sock(self, node, rec, False)

    def output(self, node, ident):
        return _Sock(self, node, next(s for s in node["outputs"] if s["identifier"] == ident), True)

    def sub(self, node):
        g = self.groups.get(node.get("group")) if node["type"] == "GROUP" else None
        return _Tree(g["tree"], self.groups) if g and g.get("tree") else None


class _Nav:
    """The exporter's NodeNav on a tree record."""

    def __init__(self, tree, node, in_socket=None):
        self.tree, self.node, self.in_socket, self.out_socket, self.stack, self.moved = tree, node, in_socket, None, [], False

    def copy(self):
        n = _Nav(self.tree, self.node, self.in_socket)
        n.out_socket, n.stack, n.moved = self.out_socket, list(self.stack), self.moved
        return n

    def assign(self, other):
        self.tree, self.node, self.in_socket = other.tree, other.node, other.in_socket
        self.out_socket, self.stack, self.moved = other.out_socket, list(other.stack), other.moved

    def select(self, key):
        if key is not None:
            self.in_socket = self.tree.input(self.node, key)

    def _out_index(self):
        return next(i for i, s in enumerate(self.node["outputs"]) if s["identifier"] == self.out_socket.rec["identifier"])

    def move_back(self, key=None):
        self.moved = False
        self.select(key)
        if self.in_socket is None or not self.in_socket.links():
            return
        fn, fs = self.in_socket.links()[0]
        self.node = self.tree.nodes[fn]
        self.out_socket = self.tree.output(self.node, fs)
        self.in_socket = None
        self.moved = True
        if self.node["type"] == "REROUTE":
            self.move_back(0)
        elif self.node["type"] == "GROUP":
            sub = self.tree.sub(self.node)
            if sub is not None:
                i = self._out_index()
                self.stack.append((self.tree, self.node, self.out_socket))
                self.tree = sub
                self.node = next(n for n in sub.rec["nodes"] if n["type"] == "GROUP_OUTPUT")
                self.in_socket = sub.input(self.node, i)
                self.out_socket = None
                self.move_back()
        elif self.node["type"] == "GROUP_INPUT" and self.stack:
            i = self._out_index()
            self.tree, self.node, self.out_socket = self.stack.pop()
            self.in_socket = self.tree.input(self.node, i)
            self.move_back()

    def peek_back(self, key=None):
        s = self.copy()
        s.select(key)
        s.move_back()
        return s

    def get_constant(self, key=None):
        self.select(key)
        sk = self.in_socket
        if sk is None:
            return None
        if not sk.links():
            v = sk.rec.get("value")
            return {"RGBA": lambda: list(v)[:3], "SHADER": lambda: [0.0, 0.0, 0.0], "VECTOR": lambda: list(v),
                    "VALUE": lambda: v}.get(sk.type, lambda: None)()
        nav = self.peek_back()
        if nav.moved:
            if sk.type in ("RGBA", "SHADER") and nav.node["type"] == "RGB":
                return list(nav.out_socket.rec.get("value"))[:3]
            if sk.type == "VALUE" and nav.node["type"] == "VALUE":
                return nav.out_socket.rec.get("value")
        return None


def _multiply_factors(nav):
    prev = nav.peek_back()
    if not prev.moved:
        return None, None
    p = prev.node["props"]
    if nav.in_socket.type == "RGBA":
        if (prev.node["type"] == "MIX" and p.get("data_type") == "RGBA" and p.get("blend_type") == "MULTIPLY"
                and prev.copy().get_constant("Factor") == 1):
            f1, f2 = prev, prev.copy()
            f1.select("#A_Color")
            f2.select("#B_Color")
            return f1, f2
    elif nav.in_socket.type == "VALUE" and prev.node["type"] == "MATH" and p.get("operation") == "MULTIPLY":
        f1, f2 = prev, prev.copy()
        f1.select(0)
        f2.select(1)
        return f1, f2
    return None, None


def _multiply_by_constant(nav):
    f1, f2 = _multiply_factors(nav)
    if f1 is None:
        return None
    for a, b in ((f1, f2), (f2, f1)):
        c = a.copy().get_constant()
        if c is not None:
            nav.assign(b)
            return c
    return None


def _color_attrib(nav):
    n = nav.peek_back()
    if not n.moved:
        return None
    if n.node["type"] == "VERTEX_COLOR":
        return n.node["props"].get("layer_name", "")
    if n.node["type"] == "ATTRIBUTE" and n.node["props"].get("attribute_type") == "GEOMETRY":
        return n.node["props"].get("attribute_name", "")
    return None


def _multiply_by_color_attrib(nav):
    f1, f2 = _multiply_factors(nav)
    if f1 is None:
        return None
    for a, b in ((f1, f2), (f2, f1)):
        if _color_attrib(a) is not None:
            nav.assign(b)
            return True
    return None


def _factor(nav, scalar):
    """gather_color_info's / gather_alpha_info's factor: a constant, or a constant multiplied in, past a colour
    attribute multiplied in."""
    attrib = None
    for _ in range(2):
        c = nav.get_constant()
        if c is not None:
            return c[:3] if not scalar else c
        c = _multiply_by_constant(nav)
        if c is not None:
            return c[:3] if not scalar else c       # the exporter goes on for the attribute only
        if attrib is None:
            if _color_attrib(nav) is not None:
                return None
            if _multiply_by_color_attrib(nav):
                attrib = True
                continue
        break
    return None


def _alpha(nav):
    """gather_alpha_info: (mode, cutoff, factor)."""
    if nav is None:
        return None, None, None
    if nav.copy().get_constant() == 1:
        return "OPAQUE", None, None
    mode, cutoff = None, None
    prev = nav.peek_back()
    if prev.moved and prev.node["type"] == "MATH":
        op = prev.node["props"].get("operation")
        if op == "ROUND":
            prev.select(0)
            nav.assign(prev)
            mode, cutoff = "MASK", 0.5
        elif op == "SUBTRACT" and prev.copy().get_constant(0) == 1.0:
            n2 = prev.peek_back(1)
            if n2.moved and n2.node["type"] == "MATH" and n2.node["props"].get("operation") == "LESS_THAN":
                c0, c1 = n2.copy().get_constant(0), n2.copy().get_constant(1)
                if c0 is None and c1 is not None:
                    n2.select(0)
                    nav.assign(n2)
                    mode, cutoff = "MASK", c1
        elif op == "GREATER_THAN":
            c0, c1 = prev.copy().get_constant(0), prev.copy().get_constant(1)
            if c0 is None and c1 is not None:
                prev.select(0)
                nav.assign(prev)
                mode, cutoff = "MASK", c1
    factor = _factor(nav, True)
    if mode is None:
        if factor == 0:
            mode, cutoff = "MASK", 0.5
        else:
            mode = "BLEND"
    return mode, cutoff, factor


def _linked_to_active_output(tree, node, out_ident, path):
    """check_if_is_linked_to_active_output from `node`'s output `out_ident`."""
    for tn, ts in tree.outof.get((node["name"], out_ident), []):
        to = tree.nodes[tn]
        if to["type"] == "GROUP":
            sub = tree.sub(to)
            if sub is None:
                continue
            name = next(i["name"] for i in to["inputs"] if i["identifier"] == ts)
            gi = next(n for n in sub.rec["nodes"] if n["type"] == "GROUP_INPUT")
            sock = next((s for s in gi["outputs"] if s["name"] == name), None)
            if sock and _linked_to_active_output(sub, gi, sock["identifier"], path + [(tree, to)]):
                return True
            continue
        if to["type"] == "GROUP_OUTPUT" and path:
            ptree, gnode = path[-1]
            name = next(i["name"] for i in to["inputs"] if i["identifier"] == ts)
            sock = next((s for s in gnode["outputs"] if s["name"] == name), None)
            if sock and _linked_to_active_output(ptree, gnode, sock["identifier"], path[:-1]):
                return True
            continue
        if to["type"] == "OUTPUT_MATERIAL" and to["props"].get("is_active_output"):
            return True
        for o in to["outputs"]:
            if _linked_to_active_output(tree, to, o["identifier"], path):
                return True
    return False


def _material_nodes(tree, path, kind):
    """get_material_nodes: unmuted nodes of type `kind`, then those inside groups, depth first."""
    out = [(n, tree, path) for n in tree.rec["nodes"] if n["type"] == kind and not n["mute"]]
    for n in tree.rec["nodes"]:
        if n["type"] == "GROUP" and not n["mute"]:
            sub = tree.sub(n)
            if sub is not None:
                out += _material_nodes(sub, path + [(tree, n)], kind)
    return out


def _socket(tree, kind, name):
    """get_node_socket: input `name` of the first node of type `kind` that feeds the active output."""
    for node, t, path in _material_nodes(tree, [], kind):
        if node["outputs"] and _linked_to_active_output(t, node, node["outputs"][0]["identifier"], path):
            ins = [i for i in node["inputs"] if i["name"] == name]
            if ins:
                nav = _Nav(t, node, _Sock(t, node, ins[0], False))
                nav.stack = [(pt, pn, None) for pt, pn in path]
                return nav
    return None


def _image_upstream(nav):
    """from_socket(socket, TEX_IMAGE)[0]: the first image texture node behind an input, depth first through groups."""
    def search(tree, node_name, ident, path):
        for fn, fs in tree.into.get((node_name, ident), []):
            n = tree.nodes[fn]
            if n["type"] == "GROUP":
                sub = tree.sub(n)
                if sub is None:
                    continue
                go = next(x for x in sub.rec["nodes"] if x["type"] == "GROUP_OUTPUT")
                name = next(o["name"] for o in n["outputs"] if o["identifier"] == fs)
                sock = next((i for i in go["inputs"] if i["name"] == name), None)
                r = search(sub, go["name"], sock["identifier"], path + [(tree, n)]) if sock else None
                if r:
                    return r
                continue
            if n["type"] == "GROUP_INPUT":
                if not path:
                    continue
                ptree, gnode = path[-1]
                name = next(o["name"] for o in n["outputs"] if o["identifier"] == fs)
                sock = next((i for i in gnode["inputs"] if i["name"] == name), None)
                r = search(ptree, gnode["name"], sock["identifier"], path[:-1]) if sock else None
                if r:
                    return r
                continue
            if n["type"] == "TEX_IMAGE":
                return n
            for i in n["inputs"]:
                r = search(tree, n["name"], i["identifier"], path)
                if r:
                    return r
        return None
    node = search(nav.tree, nav.node["name"], nav.in_socket.rec["identifier"],
                  [(t, n) for t, n, _ in nav.stack])
    return node if node is not None and node.get("image") else None


def _plain(rec):
    """plain_materials on a material record: an active output fed by a group gets a Principled BSDF instead, its Base
    Color `mmd_base_tex`'s colour (and its alpha the Alpha when the material blends), else the group's Diffuse
    Color."""
    tree = rec["tree"]
    out = next((n for n in tree["nodes"] if n["type"] == "OUTPUT_MATERIAL" and n["props"].get("is_active_output")), None)
    if out is None:
        return tree
    src = [ln for ln in tree["links"] if ln[2] == out["name"] and ln[3] == "Surface"]
    if not src:
        return tree
    group = next(n for n in tree["nodes"] if n["name"] == src[0][0])
    if group["type"] != "GROUP":
        return tree
    tex = next((n for n in tree["nodes"] if n["name"] == "mmd_base_tex"), None)
    links = [ln for ln in tree["links"] if not (ln[2] == out["name"] and ln[3] == "Surface")]
    bsdf = {"name": "\0plain", "type": "BSDF_PRINCIPLED", "mute": False, "props": {}, "group": None, "image": None,
            "outputs": [{"identifier": "BSDF", "name": "BSDF", "type": "SHADER"}],
            "inputs": [{"identifier": "Base Color", "name": "Base Color", "type": "RGBA", "value": [0.8, 0.8, 0.8, 1.0]},
                       {"identifier": "Alpha", "name": "Alpha", "type": "VALUE", "value": 1.0}]}
    if tex is not None and tex.get("image"):
        links.append([tex["name"], "Color", bsdf["name"], "Base Color"])
        if rec["settings"].get("blend_method", "OPAQUE") != "OPAQUE":
            links.append([tex["name"], "Alpha", bsdf["name"], "Alpha"])
    else:
        col = next((i for i in group["inputs"] if i["name"] == "Diffuse Color"), None)
        rgb = col["value"][:3] if col is not None and col.get("value") is not None else rec["settings"]["diffuse_color"][:3]
        bsdf["inputs"][0]["value"] = [*rgb, 1.0]
    links.append([bsdf["name"], "BSDF", out["name"], "Surface"])
    return dict(tree, nodes=tree["nodes"] + [bsdf], links=links)


def _unlit_socket(tree):
    """detect_shadeless_material without its light path and mix-alpha tricks: a Background node feeding the output,
    or a colour plugged straight into the active output's Surface. The nav of the colour socket, or None."""
    bg = _socket(tree, "BACKGROUND", "Color")
    if bg is not None:
        return bg
    out = next((n for n in tree.rec["nodes"] if n["type"] == "OUTPUT_MATERIAL" and n["props"].get("is_active_output")),
               None)
    if out is None:
        return None
    nav = _Nav(tree, out, tree.input(out, 0))
    prev = nav.peek_back()
    if prev.moved and prev.out_socket.type == "RGBA":
        return nav
    return None


class _Materials:
    """The glb's materials (and their textures and images) by material name, as the exporter gathers them."""

    def __init__(self, out, lit, bake_dir):
        self.o, self.recs, self.groups, self.images = out, lit.get("materials") or {}, lit.get("groups") or {}, \
            lit.get("images") or {}
        self.bake_dir, self.done, self.tex = bake_dir, {}, {}

    def index(self, name):
        if name is None or name not in self.recs:
            return None
        if name not in self.done:
            self.o.doc.setdefault("materials", []).append(self.gather(name))
            self.done[name] = len(self.o.doc["materials"]) - 1
        return self.done[name]

    def gather(self, name):
        rec = self.recs[name]
        st = rec["settings"]
        mat = {"name": name}
        if not st.get("use_backface_culling"):
            mat["doubleSided"] = True
        if not st.get("use_nodes", True) or rec.get("tree") is None:
            rgba = [*st["diffuse_color"][:3], 1.0]
            if rgba != [1, 1, 1, 1]:
                mat["pbrMetallicRoughness"] = {"baseColorFactor": rgba}
            return mat
        tree = _Tree(_plain(rec), self.groups)
        unlit = _unlit_socket(tree)
        color = unlit if unlit is not None else _socket(tree, "BSDF_PRINCIPLED", "Base Color")
        alpha = None if unlit is not None else _socket(tree, "BSDF_PRINCIPLED", "Alpha")
        mode, cutoff, a = _alpha(alpha)
        rgb = _factor(color.copy(), False) if color is not None else None
        rgb = [min(max(c, 0.0), 1.0) for c in (rgb if rgb is not None else [1.0, 1.0, 1.0])]
        rgba = [*rgb, 1.0 if a is None else a]
        pbr = {}
        if rgba != [1, 1, 1, 1]:
            pbr["baseColorFactor"] = rgba
        img = _image_upstream(color) if color is not None else None
        if img is not None:
            t = self.texture(img["image"])
            if t is not None:
                pbr["baseColorTexture"] = {"index": t}
        if pbr:
            mat["pbrMetallicRoughness"] = pbr
        if mode not in (None, "OPAQUE"):
            mat["alphaMode"] = mode
        if mode == "MASK" and cutoff is not None and cutoff != 0.5:
            mat["alphaCutoff"] = cutoff
        return mat

    def texture(self, image):
        if image in self.tex:
            return self.tex[image]
        rec = self.images.get(image)
        if rec is None or rec.get("missing"):
            self.tex[image] = None
            return None
        path = Path(rec["file"])
        if not path.is_absolute():
            path = self.bake_dir / path
        data = path.read_bytes()
        mime = MIME.get(rec.get("format"))
        if mime is None:                          # the exporter writes any other format as a PNG
            import io
            from PIL import Image
            buf = io.BytesIO()
            Image.open(io.BytesIO(data)).save(buf, "PNG")
            data, mime = buf.getvalue(), "image/png"
        doc = self.o.doc
        doc.setdefault("images", []).append({"name": image.rsplit(".", 1)[0] if "." in image else image,
                                             "mimeType": mime, "bufferView": self.o.view(data)})
        doc.setdefault("textures", []).append({"source": len(doc["images"]) - 1})
        self.tex[image] = len(doc["textures"]) - 1
        return self.tex[image]
