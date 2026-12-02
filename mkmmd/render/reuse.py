"""Which of mkr's frames a rebuilt scene left as they were, so `mk render` keeps them instead of drawing them again.

mkr draws the same picture from the same input, bit for bit (but for a speck of the driver's colour compression in a
frame now and then: docs/design.md, mkr, `RADV_DEBUG=nodcc`), and a frame's input is the bake, the run's settings and
the frame's own layers. The bake says which of its values it holds a row a frame (bake.json `per_frame`: [float offset,
floats a row] into bake.bin, marked where the bake stage writes them: bones, matrices, visibility, shape keys, lights,
cameras, keyed node values), and whose rows they are where only some frames read them ([float offset, floats a row,
scope]: "camera:NAME" the frames seen through it, "armature:NAME" the frames that show a mesh it bends, "mesh:NAME" the
frames that show it). What is not a row is a thing's own where the frames that read it are known, and every frame's
where they are not:

- a record's offset into bake.bin or lit.bin is read as what it points at wherever the build put it (`_Bytes`): the
  digest of the bytes the record reads from there (each record's length rule: attributes by vertices, components and
  type, triangles by three indices, matrices by 12 floats a frame, a light's 22, an animated socket's size, the bend
  tables...), or a row block's place in its scope; so a build that moved every array (a change earlier in the file)
  reads as the one before it. The bytes no record reads (but lit.bin's alignment) are every frame's.
- each mesh (`mesh:NAME`: its record, its arrays, its materials and their animated values, the Workbench record of
  each), each armature (`armature:NAME`) and each camera (`camera:NAME`) is its frames' own, as its rows are; a mesh
  held frame by frame (`by_frame`) has the geometry it shows on a frame as that frame's row. A material another record
  names (screen type) stays every frame's.
- the rest (the world, lights, node groups, the images by content, the render's and the view's settings, the cut, the
  names and order of every mesh, armature, camera and material...) is every frame's, but for the looks of
  [[look.span]]s (bake.json lit.view `spans`: a run of frames seen through another look's LUT), which are their
  frames' own, and each shot's `styles` (its looks and their rules), which are the frames' own that read that shot.

Left out as what no picture reads: the self-check's measurements (`lit.check`), the site viewer's records (`nodes`,
`shown`, `morphs`, `by_frame`, `scene.glb`: mkr and mk render's plan read none of them) and mmd_tools' bind node names
(numbered in the order they come: a build names them after a hash). So

    signature(bake)   {"static": a digest of every frame's statics, "parts": what it is made of, "things": {scope:
                       digest of its statics}, "frames": [a digest of frame k's rows of no scope], "scoped": {scope:
                       [a digest of its rows of frame k]}, "shows": {scope: [whether frame k shows it]} for the
                       armatures and meshes some frames do not, "view": [a digest of the look frame k is seen
                       through, None for the view's own], "styles": {shot: a digest of its styles}}
    keys(...)         {frame: key}: the static digest, the run's settings, the frame's layers, the frame's look, the
                      styles of the shots it reads, the statics of the things it reads, and the rows of the frames a
                      shutter can reach (RADIUS either side of it): all those of no scope, and those of the cameras it
                      is seen through and of the armatures and meshes it shows

and a frame on disk whose stored key (keys.json beside the frames: `load`, `save`) is its key now shows what a render
now would draw, however old the file is. The scopes are what makes a change stay where it is: a camera's clip range
follows what its shot shows and is written on every frame, a character keeps moving (her hair, by the sim) while a
later scene hides her, a rebuild after one member's pose changed rewrites that member's arrays and moves everyone
else's; a span's new exposure draws the span's frames again and no others. What the attribution does not cover costs
frames, never a wrong one. `why` says, for a frame drawn again, which part of its key changed. Pure numpy, outside
Blender."""
import bisect
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

FILE = "keys.json"
VERSION = 2
RADIUS = 2                                   # frames either side whose rows a picture can read: mkr's shutter is at
#                                              most 2 frames long, wherever the scene's motion blur puts it
PARTS = ("view_lut.bin", "looks_lut.bin", "screen_lut.bin")   # the bake's other files mkr reads: whole
VOLATILE = re.compile(r"mmd_bind-?\d+")      # mmd_tools names these nodes after a hash: new on every build
VIEWER = ("nodes", "shown", "morphs", "by_frame")   # the site viewer's records (with scene.glb): mkr reads none
BIN, LIT = "bake.bin", "lit.bin"
SIZE = {"f32": 4, "u32": 4, "i32": 4, "u16": 2, "i16": 2, "u8": 1, "i8": 1}
ALIGN = 16                                   # lit.bin's arrays start 16-byte aligned (bake_lit._Blob)


class ReuseError(ValueError):
    pass


def _digest():
    return hashlib.blake2b(digest_size=16)


def _hex(obj):
    """The digest of a JSON value, mmd_tools' bind node names numbered in the order they come in it."""
    seen = {}
    text = VOLATILE.sub(lambda m: seen.setdefault(m.group(0), f"mmd_bind#{len(seen)}"),
                        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")))
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def _file(h, path):
    """Feed a file's bytes to `h` ("-" for one that is not there)."""
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
    except OSError:
        h.update(b"-")


def _map(path):
    return np.memmap(path, np.uint8, "r") if path.exists() and path.stat().st_size else np.zeros(0, np.uint8)


class _Bytes:
    """bake.bin and lit.bin as a signature reads them: `ref` names what a record's offset points at wherever the build
    put it, `rest` digests the bytes no record reads."""

    def __init__(self, files, blocks):
        self.files = files                                 # {BIN: bytes, LIT: bytes}
        self.blocks = blocks                               # bake.bin's row blocks [(b0, b1, scope, ordinal)], sorted
        self.starts = [b[0] for b in blocks]
        self.read = {BIN: [], LIT: []}
        self.seen = {}

    def ref(self, file, at, nbytes, digest=True):
        """What offset `at` (floats into bake.bin, bytes into lit.bin) names when its record reads `nbytes` from there:
        ["rows", scope, its block's place among the scope's, the float in a row] for a row block's, else ["bytes", the
        digest of those bytes, how many]; None with `digest` off (a record no picture reads: its bytes are only
        marked read). An offset that is not a number stays what it is."""
        if not isinstance(at, int) or isinstance(at, bool):
            return at
        b0 = at * 4 if file == BIN else at
        if file == BIN:
            i = bisect.bisect_right(self.starts, b0) - 1
            if i >= 0 and b0 < self.blocks[i][1]:
                return ["rows", self.blocks[i][2], self.blocks[i][3], (b0 - self.blocks[i][0]) // 4]
        b1 = b0 + int(nbytes)
        self.read[file].append((b0, b1))
        if not digest:
            return None
        key = (file, b0, b1)
        if key not in self.seen:
            data = self.files[file]
            if b1 > len(data):
                self.seen[key] = "past the end"
            else:
                h = _digest()
                h.update(memoryview(data[b0:b1]))
                self.seen[key] = h.hexdigest()
        return ["bytes", self.seen[key], int(nbytes)]

    def rest(self, file, h):
        """Feed `h` the bytes of `file` no record reads (but bake.bin's rows and lit.bin's alignment), run by run."""
        data = self.files[file]
        spans = sorted(self.read[file] + ([(b[0], b[1]) for b in self.blocks] if file == BIN else []))
        at = 0
        for b0, b1 in spans + [(len(data), len(data))]:
            if b0 > at:
                gap = data[at:b0]
                if not (file == LIT and b0 - at < ALIGN and b0 % ALIGN == 0 and not gap.any()):
                    h.update(f"{b0 - at}:".encode())
                    h.update(memoryview(gap))
            at = max(at, b1)


def _attrs(attrs, vertices, by):
    return {k: dict(a, offset=by.ref(LIT, a.get("offset"), vertices * int(a.get("comp") or 1) *
                                     SIZE.get(a.get("type") or "f32", 4)))
            for k, a in (attrs or {}).items()}


def _tris(t, by):
    return dict(t, offset=by.ref(LIT, t.get("offset"), 12 * int(t.get("count") or 0))) if isinstance(t, dict) else t


def _geom(g, by):
    """A geometry of a mesh held frame by frame (`fit`, screen type's, stays as it is: its records are every frame's)."""
    if not isinstance(g, dict) or g.get("fit"):
        return g
    v = int(g.get("vertices") or 0)
    return dict(g, attributes=_attrs(g.get("attributes"), v, by), triangles=_tris(g.get("triangles"), by))


def _bend(b, by):
    """A bending mesh's normal tables (mkr crate::bend): per fan its centre, reference and other corner (u32), and
    the corners', edges' and faces' lists (offsets: count + 1 u32, items: size u32)."""
    if not isinstance(b, dict):
        return b
    b, fans = dict(b), int(b.get("fans") or 0)
    for k in ("center", "ref", "other"):
        if k in b:
            b[k] = by.ref(LIT, b[k], 4 * fans)
    for k in ("corners", "edges", "faces"):
        t = b.get(k)
        if isinstance(t, dict):
            b[k] = dict(t, offsets=by.ref(LIT, t.get("offsets"), 4 * (int(t.get("count") or 0) + 1)),
                        items=by.ref(LIT, t.get("items"), 4 * int(t.get("size") or 0)))
    return b


def _mesh(m, by, n):
    """A lit mesh's record with what its offsets point at (its by_frame geometries and their frames apart: `_flex`)."""
    m, v = dict(m), int(m.get("vertices") or 0)
    if m.get("attributes"):
        m["attributes"] = _attrs(m["attributes"], v, by)
    m["triangles"] = _tris(m.get("triangles"), by)
    if isinstance(m.get("matrix"), dict):
        m["matrix"] = dict(m["matrix"], offset=by.ref(BIN, m["matrix"].get("offset"),
                                                      48 * int(m["matrix"].get("frames") or 1)))
    if m.get("shown") is not None:
        m["shown"] = by.ref(BIN, m["shown"], 4 * n)
    if m.get("object_attrs"):
        m["object_attrs"] = {k: dict(a, offset=by.ref(BIN, a.get("offset"), 16 * int(a.get("frames") or 1)))
                             for k, a in m["object_attrs"].items()}
    mo = m.get("morphs")
    if isinstance(mo, dict):
        k = len(mo.get("names") or ())
        m["morphs"] = dict(mo, deltas=by.ref(LIT, mo.get("deltas"), 12 * v * k),
                           values=by.ref(BIN, mo.get("values"), 4 * k * n))
    m["bend"] = _bend(m.get("bend"), by)
    bf = m.get("by_frame")
    if isinstance(bf, dict):
        m["by_frame"] = {k: x for k, x in bf.items() if k not in ("geoms", "frames")}
    return m


def _anim(rec, by):
    """A material's or node group's record with its animated sockets' offsets read (`size` floats a frame)."""
    if not isinstance(rec, dict) or not rec.get("anim"):
        return rec
    return dict(rec, anim=[dict(a, offset=by.ref(BIN, a.get("offset"),
                                                 4 * int(a.get("size") or 1) * int(a.get("frames") or 1)))
                           for a in rec["anim"]])


def _rows(by, at):
    """A row block's offset: what it names (an offset outside every row block stays the number it is)."""
    r = by.ref(BIN, at, 0, digest=False) if isinstance(at, int) and not isinstance(at, bool) else at
    return r if isinstance(r, list) else at


def _statics(doc, by, n):
    """(the JSON every frame reads, {scope: [what of it the scope's frames read]}, {scope: [per frame k: the digest of
    the geometry a by_frame mesh shows]})."""
    doc = {k: v for k, v in doc.items() if k not in VIEWER and k != "per_frame"}
    things, flex = {}, {}
    if isinstance(doc.get("shots"), list):
        doc["shots"] = [{k: v for k, v in s.items() if k != "styles"} if isinstance(s, dict) else s
                        for s in doc["shots"]]
    for a in doc.get("armatures") or ():
        things.setdefault("armature:" + a["name"], []).append(dict(a, offset=_rows(by, a.get("offset"))))
    for c in doc.get("cameras") or ():
        things.setdefault("camera:" + c["name"], []).append(
            dict(c, offset=_rows(by, c.get("offset")), clip_at=_rows(by, c.get("clip_at"))))
    doc["armatures"] = [a["name"] for a in doc.get("armatures") or ()]
    doc["cameras"] = [c["name"] for c in doc.get("cameras") or ()]
    if isinstance(doc.get("looks"), dict) and doc["looks"].get("tints"):
        doc["looks"] = dict(doc["looks"], tints=[dict(t, offset=_rows(by, t.get("offset"))) for t in doc["looks"]["tints"]])
    if isinstance(doc.get("rings"), dict) and isinstance(doc["rings"].get("points"), dict):
        doc["rings"] = dict(doc["rings"], points={k: _rows(by, v) for k, v in doc["rings"]["points"].items()})
    lit = doc.get("lit")
    if not isinstance(lit, dict):
        return doc, things, flex
    lit = {k: v for k, v in lit.items() if k != "check"}
    if isinstance(lit.get("view"), dict):
        lit["view"] = {k: v for k, v in lit["view"].items() if k != "spans"}
    for name, c in (lit.get("cameras") or {}).items():
        things.setdefault("camera:" + name, []).append(dict(c, offset=_rows(by, c.get("offset"))))
    lit["cameras"] = sorted(lit.get("cameras") or ())
    lit["lights"] = [dict(x, offset=by.ref(BIN, x.get("offset"), 88 * int(x.get("frames") or 1)))
                     for x in lit.get("lights") or ()]
    lit["points"] = {k: dict(p, offset=_rows(by, p.get("offset"))) for k, p in (lit.get("points") or {}).items()}
    lit["groups"] = {k: _anim(g, by) for k, g in (lit.get("groups") or {}).items()}
    meshes = lit.get("meshes") or []
    screen = lit.get("screen") if isinstance(lit.get("screen"), dict) else {}
    shared = {x for m in screen.get("meshes") or () for x in (m.get("materials") or ()) if x}
    owned = {x for m in meshes for x in (m.get("materials") or ()) if x} - shared
    mats = dict(lit.get("materials") or {})
    wb = dict(doc["materials"]) if isinstance(doc.get("materials"), dict) else {}   # their Workbench records
    mat_hex = {x: _hex([_anim(mats.pop(x, None), by), wb.pop(x, None)]) for x in sorted(owned)}
    lit["materials"] = {k: _anim(x, by) for k, x in mats.items()}
    lit["owned_materials"] = sorted(owned)
    if isinstance(doc.get("materials"), dict):
        doc["materials"] = wb
    for m in meshes:
        scope = "mesh:" + m["name"]
        part = things.setdefault(scope, [])
        part.append(_mesh(m, by, n))
        part.append([mat_hex.get(x) for x in m.get("materials") or ()])
        bf = m.get("by_frame")
        if isinstance(bf, dict) and bf.get("geoms") is not None:
            geoms = [_hex(_geom(g, by)) for g in bf["geoms"]]
            at = bf.get("frames") or ()
            rows = flex.setdefault(scope, [[] for _ in range(n)])
            for k in range(n):
                i = at[k] if k < len(at) else None
                rows[k].append(geoms[i] if isinstance(i, int) and 0 <= i < len(geoms) else "-")
    lit["meshes"] = [m["name"] for m in meshes]
    doc["lit"] = lit
    return doc, things, flex


def _viewer(raw, by):
    """Mark the site viewer's static arrays in bake.bin read (no picture reads them: they are left out, not made every
    frame's): a node's still matrix (12 floats), a frame-by-frame object's vertices (6 floats each: position and
    normal) and triangles (4 floats each)."""
    for e in raw.get("nodes") or ():
        if int(e.get("frames") or 1) == 1:
            by.ref(BIN, e.get("offset"), 48, digest=False)
    for e in raw.get("by_frame") or ():
        for g in e.get("geoms") or ():
            if isinstance(g, list) and len(g) == 4:
                by.ref(BIN, g[0], 24 * int(g[1]), digest=False)
                by.ref(BIN, g[2], 16 * int(g[3]), digest=False)



def _blocks(doc, n, size):
    """bake.bin's row blocks [(first byte, end, scope, its place among the scope's blocks)] from `per_frame`, sorted;
    ReuseError when they overlap or run past `size` bytes (None: not checked)."""
    out, count, at = [], {}, 0
    for b0, per, scope in sorted((4 * int(r[0]), 4 * int(r[1]), r[2] if len(r) > 2 else None)
                                 for r in doc.get("per_frame") or ()):
        if b0 < at or (size is not None and b0 + per * n > size):
            raise ReuseError("bake.json's per_frame rows overlap or run past bake.bin")
        out.append((b0, b0 + per * n, scope, count.get(scope, 0)))
        count[scope] = count.get(scope, 0) + 1
        at = b0 + per * n
    return out


def _views(bake, doc, n):
    """[hex or None per frame]: the digest of the look frame k is seen through where a [[look.span]] holds it (bake.json
    lit.view `spans`: its record but for its frames and its LUT's file name, and the LUT's bytes), None where the
    view's own holds it (in the static digest)."""
    out = [None] * n
    frame0, luts = int(doc.get("frame0") or 0), {}
    for s in (((doc.get("lit") or {}).get("view") or {}).get("spans") or ()):
        rec = {k: v for k, v in s.items() if k != "frames"}
        rec["lut"] = {k: v for k, v in rec["lut"].items() if k != "file"}
        if s["lut"]["file"] not in luts:
            h = _digest()
            _file(h, bake / s["lut"]["file"])
            luts[s["lut"]["file"]] = h.hexdigest()
        h = _digest()
        h.update(json.dumps([rec, luts[s["lut"]["file"]]], sort_keys=True).encode("utf-8"))
        look = h.hexdigest()
        for k in range(max(int(s["frames"][0]) - frame0, 0), min(int(s["frames"][1]) - frame0 + 1, n)):
            out[k] = look
    return out


def _shows(doc, data, n):
    """{scope: (n,) bool} the frames mkr shows a mesh on ("mesh:NAME": its `shown` flags, a row a frame in bake.bin; a
    mesh without them is on every frame) or any mesh an armature bends ("armature:NAME"), from the lit section's
    meshes. A scope that is not in it is read by every frame."""
    out = {}
    floats = data[:len(data) // 4 * 4].view("<f4")
    for m in ((doc.get("lit") or {}).get("meshes") or []):
        at = m.get("shown")
        flags = np.ones(n, bool) if at is None else np.asarray(floats[at:at + n]) != 0.0
        for scope in ["mesh:" + m["name"]] + (["armature:" + m["armature"]] if m.get("armature") else []):
            out[scope] = out[scope] | flags if scope in out else flags
    return out


def signature(bake, doc=None):
    """{"static": hex, "parts": {name: hex} (what the static digest is made of: bake.json's statics every frame reads,
    the bytes of bake.bin and lit.bin no record reads, each other file of the bake mkr reads, the textures), "things":
    {scope: hex} (each mesh's, armature's and camera's statics), "frames": (n, 16) uint8 (the digest of each frame's
    rows of no scope), "scoped": {scope: (n, 16) uint8}, "shows": {scope: [bool per frame]}, "view": [hex or None per
    frame] (`_views`), "styles": {shot: hex}} of the bake folder `bake` (`doc`: its bake.json, read already); None
    when the bake does not say what it holds a row a frame (an older mk's: `mk build --bake` writes it). ReuseError
    for a `per_frame` table that does not fit bake.bin."""
    bake = Path(bake)
    if doc is None:
        doc = json.loads((bake / "bake.json").read_text(encoding="utf-8"))
    n = int(doc.get("frames") or 0)
    if doc.get("per_frame") is None or n < 1:
        return None
    data = _map(bake / BIN)
    lit_doc = doc.get("lit") if isinstance(doc.get("lit"), dict) else {}
    blocks = _blocks(doc, n, len(data))
    by = _Bytes({BIN: data, LIT: _map(bake / (lit_doc.get("file") or LIT))}, blocks)
    groups = {}                                            # scope: its row blocks' (first byte, bytes a row), in order
    for b0, b1, scope, _ in blocks:
        groups.setdefault(scope, []).append((b0, (b1 - b0) // n))
    layout = {s: [per // 4 for _, per in g] for s, g in groups.items()}
    glob, things, flex = _statics(doc, by, n)
    _viewer(doc, by)
    glob["per_frame"] = layout.get(None, [])
    for scope, per in layout.items():
        if scope is not None:
            things.setdefault(scope, []).append({"per_frame": per})
    rows = {s: _row_digests(data, g, n) for s, g in groups.items()}
    for scope, geo in flex.items():                       # a by_frame mesh's geometry on each frame: its rows too
        was = rows.get(scope)
        rows[scope] = _join([(was[k].tobytes() if was is not None else b"") + "|".join(geo[k]).encode()
                             for k in range(n)])
    frames = rows.pop(None, None)
    if frames is None:
        frames = _join([b""] * n)
    parts = {name: _digest() for name in (BIN, LIT, *PARTS, "images")}
    parts = {"bake.json": _hex(glob), **parts}
    for name in (BIN, LIT):
        by.rest(name, parts[name])
    for name in PARTS:
        _file(parts[name], bake / name)
    for name, rec in sorted((lit_doc.get("images") or {}).items()):   # the textures, where they are
        parts["images"].update(name.encode("utf-8"))
        if rec.get("file"):
            _file(parts["images"], bake / rec["file"])     # an absolute path stays one
    parts = {name: h if isinstance(h, str) else h.hexdigest() for name, h in parts.items()}
    static = _digest()
    static.update(json.dumps(parts, sort_keys=True).encode())
    return {"static": static.hexdigest(), "parts": parts,
            "things": {s: _hex(p) for s, p in sorted(things.items())},
            "frames": frames, "scoped": rows,
            "shows": {s: flags.tolist() for s, flags in _shows(doc, data, n).items()
                      if (s in rows or s in things) and not flags.all()},
            "view": _views(bake, doc, n),
            "styles": {s["name"]: hashlib.blake2b(json.dumps(s.get("styles"), sort_keys=True, ensure_ascii=False)
                                                  .encode("utf-8"), digest_size=16).hexdigest()
                       for s in doc.get("shots") or [] if isinstance(s, dict) and "name" in s}}


def _join(rows):
    """(len(rows), 16) uint8: the digest of each of `rows` (bytes)."""
    return np.frombuffer(b"".join(hashlib.blake2b(r, digest_size=16).digest() for r in rows),
                         np.uint8).reshape(len(rows), 16)


def _row_digests(data, blocks, n):
    """(n, 16) uint8: the digest of each frame's rows of `blocks` ([(first byte, bytes a row)] in bake.bin), one
    after the other."""
    arr = (np.asarray(data[blocks[0][0]:blocks[0][0] + blocks[0][1] * n]).reshape(n, blocks[0][1])
           if len(blocks) == 1 else
           np.concatenate([np.asarray(data[b0:b0 + per * n]).reshape(n, per) for b0, per in blocks], axis=1))
    return _join([memoryview(arr[k]) for k in range(n)])


def _reach(flags):
    """(n,) bool: whether frame k's shutter can reach a frame of `flags` (RADIUS either side)."""
    c = np.concatenate([[0], np.cumsum(np.asarray(flags, bool))])
    k = np.arange(len(flags))
    return c[np.minimum(k + RADIUS + 1, len(flags))] > c[np.maximum(k - RADIUS, 0)]


def keys(sig, frame0, frames, settings, layers, cameras=None, shots=None, parts=None):
    """{frame: key} of `frames` (Blender frames; one outside the clip gets none) under the signature `sig`:
    `settings` is what the run draws with and for (JSON: the renderer, its samples and tunables, the size, the
    shutter, the output), `layers(frame)` the frame's own layers (JSON), `cameras(frame)` the names of the cameras the
    frame and its layers are seen through (None, or no `cameras`: every camera's), `shots(frame)` the names of the
    shots whose styles it reads (None, or no `shots`: every shot's). A frame reads the scopes (meshes, armatures,
    cameras) its shutter reaches a frame of that shows them, of the cameras only those it is seen through (one the bake
    has nothing of by its name): their statics and their rows. `parts`, a dict: filled with {frame: [the digest of its
    rows, of its layers, its look, the scopes it reads, the shots it reads or None]} (`about`, `why`)."""
    styles, things = sig.get("styles") or {}, sig.get("things") or {}
    n = len(sig["frames"])
    views = sig.get("view")                                # per frame: the look of the [[look.span]] that holds it
    base = _digest()
    base.update(json.dumps([VERSION, sig["static"], settings], sort_keys=True, ensure_ascii=False).encode("utf-8"))
    order = sorted(set(sig["scoped"]) | set(things))
    at = {s: i for i, s in enumerate(order)}
    pad = np.full((RADIUS, 16), 255, np.uint8)             # beyond the clip
    glob = np.concatenate([pad, sig["frames"], pad])
    none = np.full((n, 16), 254, np.uint8)                 # a scope without rows: its statics alone
    rows = np.stack([np.concatenate([pad, sig["scoped"].get(s, none), pad]) for s in order]) if order else \
        np.zeros((0, n + 2 * RADIUS, 16), np.uint8)
    named = _join([f"{s}:{things.get(s, '-')}".encode("utf-8") for s in order]) if order else np.zeros((0, 16), np.uint8)
    reach = np.ones((len(order), n), bool)
    for s, flags in sig["shows"].items():
        if s in at:
            reach[at[s]] = _reach(flags)
    camera = np.array([s.startswith("camera:") for s in order], bool)
    out = {}
    for f in frames:
        k = int(f) - int(frame0)
        if not 0 <= k < n:
            continue
        h = base.copy()
        lay = hashlib.blake2b(json.dumps(layers(f), sort_keys=True, ensure_ascii=False).encode("utf-8"),
                              digest_size=16).hexdigest()
        h.update(b"layers:" + lay.encode())
        look = views[k] if views else None
        if look is not None:                               # a [[look.span]]'s: the view's own is in the static digest
            h.update(b"view:" + look.encode())
        names = shots(f) if shots is not None else None
        for name in sorted(styles) if names is None else sorted(set(names)):
            h.update(b"styles:" + name.encode("utf-8") + b":" + styles.get(name, "-").encode())
        seen = cameras(f) if cameras is not None else None
        mask, extra = reach[:, k].copy(), []
        if seen is not None:
            mask &= ~camera
            for c in sorted({"camera:" + c for c in seen}):
                if c in at:
                    mask[at[c]] = reach[at[c], k]
                else:
                    extra.append(c)
        h.update(named[mask].tobytes())                    # what it reads: by name and statics
        h.update("|".join(extra).encode("utf-8"))
        r = _digest()
        r.update(glob[k:k + 2 * RADIUS + 1].tobytes())
        r.update(rows[mask, k:k + 2 * RADIUS + 1].tobytes())
        r = r.hexdigest()
        h.update(b"rows:" + r.encode())
        out[int(f)] = h.hexdigest()
        if parts is not None:
            parts[int(f)] = [r, lay, look, [order[i] for i in np.flatnonzero(mask)] + extra, names]
    return out

def about(sig, settings, parts):
    """What keys were made under, stored with them for `changed` and `why`: the signature's parts and things, the
    shots' styles, the run's settings, and per frame (`keys`' `parts`) the digests of its rows and layers, its look."""
    return {"parts": sig["parts"], "things": sig.get("things") or {}, "styles": sig.get("styles") or {},
            "settings": settings, "frames": {f"{f:05d}": p[:3] for f, p in parts.items()}}


def why(was, now, frame, part):
    """What of frame `frame`'s key changed between two `about` records (the stored one `was`, this run's `now`; `part`
    the frame's `keys` parts of this run): "settings", "statics: NAME" (a part every frame reads), "statics of
    SCOPE" (a mesh's, armature's or camera's it reads), "styles of SHOT", "rows", "layers", "look"; ["new"] for a
    frame no key was stored for."""
    a = (was.get("frames") or {}).get(f"{frame:05d}")
    if a is None:
        return ["new"]
    out = ["settings"] if was.get("settings") != now.get("settings") else []
    wp, np_ = was.get("parts") or {}, now.get("parts") or {}
    out += [f"statics: {p}" for p in sorted(set(wp) | set(np_)) if wp.get(p) != np_.get(p)]
    wt, nt = was.get("things") or {}, now.get("things") or {}
    out += [f"statics of {s}" for s in part[3] if wt.get(s) != nt.get(s)]
    ws, ns = was.get("styles") or {}, now.get("styles") or {}
    out += [f"styles of {s}" for s in (sorted(set(ws) | set(ns)) if part[4] is None else sorted(set(part[4])))
            if ws.get(s) != ns.get(s)]
    out += [w for w, x, y in zip(("rows", "layers", "look"), a, part[:3]) if x != y]
    return out


def load(d, about=False):
    """{frame: key} stored beside the frames of the folder `d` ({} without a readable file); with `about`, what was
    stored with them instead (`save`'s: {} without)."""
    try:
        doc = json.loads((Path(d) / FILE).read_text(encoding="utf-8"))
        if doc.get("version") != VERSION:
            return {}
        return dict(doc.get("about") or {}) if about else {int(f): str(k) for f, k in doc["keys"].items()}
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        return {}


def save(d, stored, about=None):
    """Store {frame: key} beside the frames of `d`, whole or not at all, and `about` with them (JSON: what the keys were
    made under, a signature's parts and the run's settings, for `changed`; None keeps what is stored)."""
    path = Path(d) / FILE
    part = path.with_suffix(".json.part")
    about = load(d, about=True) if about is None else about
    part.write_text(json.dumps({"version": VERSION, "about": about,
                                "keys": {f"{f:05d}": k for f, k in sorted(stored.items())}}), encoding="utf-8")
    os.replace(part, path)


def changed(was, now):
    """The names of what differs between two `about` records ({"parts": {name: hex}, "settings": {...}}): the parts
    of the bake every frame reads, and "settings" (the renderer, its samples, the size...). What a render says when
    it has to draw every frame again."""
    parts = sorted(k for k in set(was.get("parts") or {}) | set(now.get("parts") or {})
                   if (was.get("parts") or {}).get(k) != (now.get("parts") or {}).get(k))
    return parts + (["settings"] if was.get("settings") != now.get("settings") else [])
