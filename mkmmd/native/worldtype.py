"""World type natively: a [[text]] placed in the world (on a surface, a sign, a prop; not screen type) whose words change
per frame, as Blender's bake draws it: a by-frame lit mesh (bake_lit `_Flex`): per geometry its object-space arrays
(`_geom`: position, normal, what the materials read; triangles grouped by slot), per frame the geometry it shows (-1:
none). bake.bin holds no such record (bake.py leaves type to Blender's drawing); its lit `shown` and `matrix` rows are
the walk's (`mkr-rig bake`: a by-frame mesh it copies, `Make::Copy`, with these `frames`).

Two kinds, by what the text's tree keys:

  states   a `value` text (Value -> Value to String) and a `reveal` text (the typewriter's Reveal ramp): the geometry is
           a function of the string shown, captured per state by the part maker (part.json `states`: each state's
           evaluated mesh, `states/<entry>/<state>/lit.json`, drawn by bake_lit's own `_geom`). A frame picks its state
           from the keyed value on the bake's frames (one evaluator call): a value text by the string `format` gives
           Blender's float32 value (`NumberFormat.format`, the Value to String the tree builds), a reveal text by the
           count the tree computes (`typeset.reveal_count` in float32: floor(r (n - 1) + 1e-5) + 1 characters once r
           > -1e-6, n the string's characters: a space is an instance too, as Blender's bake shows). No text is evaluated.
  kinetic  a kinetic word (lyrics, calls, `kinetic`) on a surface: its keyed channels move RIGID pieces, as screen type's
           (mkmmd/native/screentype.py `frame_maps`), here in the object's own space (world = rest world = identity,
           the object's matrix being the walk's row). The part maker's capture (mkmmd/blender/worldtype_capture.py,
           `world.npz`) holds the word at rest drawn as `_Flex` draws it; each frame's positions are the maps applied
           (fitgeo.apply), its normals the rest normals turned by the cofactor of the map's Jacobian (fitgeo.turn,
           normalised: a flat face's plane normal, exact for every map the tree makes of a flat word), `mk_alpha` and
           `mk_tint` the channels, Generated (when read) the moved positions in the base mesh's texture space.

What a frame shows is Blender's rule: the object shows (not `hide_render`, or `mk_aspect` without keyed hiding), its
matrix is not scaled to nothing, its mesh is not empty (a reveal before its first character, a word switched off by
Show); a frame whose arrays all equal the last stored geometry's shows that one, an array equal to the last one's is
shared.

Refused by name (`refuses`, from a text's tables alone, so `mk build` sends the project to Blender first; `left_out` at
bake time): what screen type refuses of a kinetic word (`screentype.refuses`, the same rule: drip, an orbit tracking an
object, Weight with an outline, an outline on a wobbling word or on a keyed Tracking, bend with tracking/wobble/weight,
the typewriter on a kinetic word); `value` and `reveal` together (their states are captured apart); at bake time a
kinetic word with depth and Yaw or Pitch (its sides are no longer flat), a mesh whose normals are per corner, a frame
whose string or count has no captured state, a text part without its states or capture.

    records, left_out = texts(sc, S, parts, frame0, n, put, reads)      # the assembler's one call (see `texts`)
"""
import json
from pathlib import Path

import numpy as np

from ..core import fitgeo as FG
from ..core import typeset as T
from . import screentype as ST

CAPTURE = "mkmmd.blender.worldtype_capture:capture"
AXES3 = ST.AXES3
F32 = np.float32


class WorldTypeError(ValueError):
    pass


# ================================================================================================= the tables
def refuses(v):
    """Why the native bake cannot draw the per-frame words of the resolved [[text]] entry `v` (one output's view,
    `core.screentype.per_output`), from its tables alone, or None: screen type is screentype's (None here), block type
    is keyed objects (None), a static text has no per-frame words (None)."""
    from ..blender.build import blocktype as BTB
    from ..blender.build import text as TX
    from ..core import screentype as SR
    if SR.screen_spec(v) is not None or BTB.is_blocks(v):
        return None
    if v.get("value") is not None and v.get("reveal") is not None:
        return "value and reveal together (their states are captured apart, not as a product)"
    for kin, outline, reveal in TX._looks(v):
        why = ST.refuses(kin, outline, reveal)
        if why:
            return "world type: " + why.split(": ", 1)[-1]
        if outline and "weight" in kin:     # screen type's moving outline reach (P_weight) is not in world.npz
            return "world type: a keyed Weight with an outline (the outline's reach moves) is not native"
        if reveal:                          # typed letters change the kinetic word's mesh: not in world.npz
            return "world type: Reveal (the typewriter) on a kinetic word is not native"
    return None


def refusal(data, outputs):
    """The bake's text refusal of a project (`native_refuses`): the first entry's view (extends resolved, per output)
    `refuses` names, as "text NAME: why", or None. A bad table is the text stage's to report (None)."""
    from ..core import screentype as SR
    try:
        entries = SR.resolve_entries(data.get("text", []) or [])
    except ValueError:
        return None
    for s in entries:
        try:
            views = SR.per_output(s, outputs)
        except ValueError:
            continue
        for _asp, v in views:
            why = refuses(v)
            if why:
                return f"text {v.get('name', '?')!r}: {why}"
    return None


# ================================================================================================= the parts
def _part_index(parts):
    """{scene object: {"states": (part folder, entry) | None, "world": (world.npz, args) | None, "table": the part's
    text table}} of the parts' text objects; `parts` [(part folder, its merge mapping)]."""
    out = {}
    for folder, mapping in parts:
        folder = Path(folder)
        meta = json.loads((folder / "part.json").read_text(encoding="utf-8"))
        if not meta.get("states") and not meta.get("captures"):
            continue
        ren = {k: (mapping or {}).get(k, {}) for k in ("objects", "materials", "node_groups")}
        for e in meta.get("states") or []:
            nm = ren["objects"].get(e["object"], e["object"])
            out.setdefault(nm, {"table": meta.get("table") or {}, "mats": ren["materials"]})["states"] = (folder, e)
        for c in meta.get("captures") or []:
            if c["function"] != CAPTURE:
                continue
            a = dict(c["args"])
            nm = ren["objects"].get(a["object"], a["object"])
            a["tree"] = ren["node_groups"].get(a["tree"], a["tree"])
            out.setdefault(nm, {"table": meta.get("table") or {}, "mats": ren["materials"]})["world"] = (
                folder / c["folder"] / "world.npz", a)
    return out


def _state_geom(folder, rel):
    """A captured state's static lit record (`geom`, materials) and its lit.bin mapped, or None (an empty mesh)."""
    d = Path(folder) / rel
    doc = json.loads((d / "lit.json").read_text(encoding="utf-8"))
    m = doc["meshes"][0] if doc.get("meshes") else None
    if m is None or not m.get("geom"):
        return None
    return m["geom"], m["materials"], np.memmap(d / "lit.bin", np.uint8, "r")


# ================================================================================================= the geometries
class _Store:
    """One object's geometries as `_Flex.add` stores them: a frame's arrays equal to the last stored geometry's (and
    its slots) show that one, an array equal to the last one's is shared; slots numbered in the object's merged list
    (materials in the order frames first show them)."""

    def __init__(self, n, put):
        self.frames = np.full(n, -1, np.int64)
        self.geoms, self.mats, self.last, self.put = [], [], None, put

    def add(self, ks, arrays, tris, slots, mats):
        """Frames `ks` show the geometry `arrays` ({key: (v, comp) f32}), `tris` (t, 3), `slots` [[slot, first,
        count]] of the object's slots `mats`."""
        sl = []
        for s in slots:
            m = mats[s[0]]
            if m not in self.mats:
                self.mats.append(m)
            sl.append([self.mats.index(m), int(s[1]), int(s[2])])
        arrays = dict(arrays, tris=tris)
        last = self.last
        if (last is not None and last[1]["slots"] == sl and last[0].keys() == arrays.keys()
                and all(np.array_equal(last[0][k], a) for k, a in arrays.items())):
            self.frames[ks] = len(self.geoms) - 1
            return
        at = {}
        for k, a in arrays.items():
            same = last is not None and k in last[0] and np.array_equal(last[0][k], a)
            at[k] = last[2][k] if same else self.put(a, "u32" if k == "tris" else "f32")
        rec = {"vertices": int(len(arrays["position"])), "attributes": {},
               "triangles": {"offset": at["tris"], "count": int(len(tris))}, "slots": sl}
        for k, a in arrays.items():
            if k != "tris":
                rec["attributes"][k] = {"offset": at[k], "comp": int(a.shape[1]), "type": "f32"}
        self.geoms.append(rec)
        self.last = (arrays, rec, at)
        self.frames[ks] = len(self.geoms) - 1


def _runs(key):
    """[(k0, k1, value)] of the runs of equal values in `key` (n,) int, -1 runs left out."""
    key = np.asarray(key)
    if not len(key):
        return []
    cut = np.flatnonzero(np.diff(key)) + 1
    a = np.r_[0, cut]
    b = np.r_[cut, len(key)]
    return [(int(i), int(j), int(key[i])) for i, j in zip(a, b) if key[i] >= 0]


def _generated(P, texspace):
    """bake_lit `_geom`'s Generated of object-space glTF positions P in the texture space (location, size)."""
    co = np.asarray(P, F32).astype(float) @ AXES3            # glTF -> Blender axes (a permutation and a sign: exact)
    loc, size = np.asarray(texspace[0], float), np.asarray(texspace[1], float)
    size = np.where(np.abs(size) > 0.0, size, 1.0)
    return (((co - loc) / size) * 0.5 + 0.5).astype(F32)


# ================================================================================================= states
def reveal_count(r, n):
    """Characters the typewriter shows at ramp values r (array) of `n` instances, in the tree's float32 maths."""
    r = np.asarray(r, F32)
    shown = np.floor(r * F32(n - 1) + F32(1e-5)) + F32(1.0)
    return (shown * (r > F32(-1e-6))).astype(np.int64)


def state_of(table, entry, vals):
    """Per frame the state (a key of `entry["states"]`, or None) of a states text: `vals` the keyed node's float32
    values on the bake's frames."""
    keys = list(entry["states"])
    node = entry["node"][1]
    if node == "Value":
        nf = T.parse_format(((table.get("spec") or {}).get("value") or {}).get("format", "{:.0f}"))
        uniq, inv = np.unique(np.asarray(vals, F32), return_inverse=True)
        strs = [nf.format(float(v)) for v in uniq]
        return [strs[i] if strs[i] in entry["states"] else None for i in inv.ravel()]
    if node == "Reveal":                                        # states 0 .. L characters of an L-character string;
        cnt = reveal_count(vals, len(keys) - 1)                 # every character (a space too) is an instance
        return [str(int(c)) if str(int(c)) in entry["states"] else None for c in cnt]
    raise WorldTypeError(f"world type: a state of node {node!r} is not one this module picks")


def states_record(entry, folder, picks, shown, reads, mats_of, put):
    """The by-frame record of a states text: `picks` per frame the state key (None: no state), `shown` (n,) bool."""
    n = len(shown)
    keys = sorted({p for p in picks if p is not None})
    code = {k: i for i, k in enumerate(keys)}
    idx = np.array([code[p] if p is not None else -2 for p in picks], np.int64)
    if np.any(shown & (idx == -2)):
        k = int(np.flatnonzero(shown & (idx == -2))[0])
        raise WorldTypeError(f"world type: frame {k}'s string has no captured state")
    idx = np.where(shown, idx, -1)
    st = _Store(n, put)
    cache = {}
    for k0, k1, i in _runs(idx):
        key = keys[i]
        if key not in cache:
            cache[key] = _state_geom(folder, entry["states"][key])
        got = cache[key]
        if got is None:                                         # an empty mesh: nothing to draw
            continue
        geom, mats, mm = got
        mats = [mats_of(m) for m in mats] or [None]
        arrays = {}
        for name, a in geom["attributes"].items():
            if name == "generated" and "generated" not in reads(mats):
                continue                                        # the static capture always holds it; `_Flex` if read
            if name == "generated":
                raise WorldTypeError("world type: its materials read Generated (the state mesh's texture space is "
                                     "not the text object's)")
            arrays[name] = np.frombuffer(mm, "<f4", geom["vertices"] * a["comp"], a["offset"]).reshape(-1, a["comp"])
        tris = np.frombuffer(mm, "<u4", 3 * geom["triangles"]["count"], geom["triangles"]["offset"]).reshape(-1, 3)
        st.add(np.arange(k0, k1), arrays, tris, geom["slots"], mats)
    return st


# ================================================================================================= kinetic
def layout(cap):
    """Per drawn vertex its piece (letter, weight-ring copy) as an index into the pieces, and the pieces' frame_maps
    layout."""
    li = np.asarray(cap["li"], np.int64) - 1
    cp = np.asarray(cap["cp"], np.int64) - 1
    cp = np.where(cp >= ST.WEIGHT_COPIES, -1, cp)
    pairs, grp = np.unique(np.stack([li, cp], 1), axis=0, return_inverse=True)
    return grp.ravel(), {"letter": pairs[:, 0], "copy": pairs[:, 1],
                         "slope": cap.get("letter_slope"), "pivot": cap.get("letter_pivot")}


def kinetic_record(cap, P, ch, shown, put, mats_of):
    """The by-frame record of a kinetic word in the world: `P` its constants (make_text's mk_kinetic `constants`),
    `ch` {Value node: (n,) f32}, `shown` (n,) bool (the object shows and its matrix is not scaled to nothing)."""
    n = len(shown)
    if str(cap["domain"]) == "CORNER":
        raise WorldTypeError("world type: a kinetic word whose normals are per corner (split by the moving normals)")
    if float(P.get("depth", 0.0)) > 0.0 and ("Yaw" in ch or "Pitch" in ch):
        raise WorldTypeError("world type: a kinetic word with depth and Yaw or Pitch (its sides bend) is not native")
    if P.get("outline") and ST._varies(ch.get("Weight")):
        raise WorldTypeError("world type: a keyed Weight with an outline (the outline's reach moves) is not native")
    if ST._varies(ch.get("Reveal")):
        raise WorldTypeError("world type: Reveal (the typewriter) on a kinetic word is not native")
    grp, lay = layout(cap)
    P = dict(P, world=np.eye(4), rest_world=np.eye(4), s0=float(cap["s0"]) if "s0" in cap else 0.0)
    try:
        F, alpha, tint, on = ST.frame_maps(P, lay, ch, n)
    except ST.ScreenTypeError as e:
        raise WorldTypeError("world type: " + str(e).split(": ", 1)[-1]) from None
    shown = shown & on
    rest = {k[6:]: np.asarray(cap[k], F32) for k in cap if k.startswith("named:")}
    alias = dict(zip((str(x) for x in cap["alias_keys"]), (str(x) for x in cap["alias_srcs"])))
    tint_l = ST._channel(ch, "Tint", n, 0.0)                     # Tint on the letters (0 on the strip)
    letter_v = np.asarray(lay["letter"])[grp] >= 0
    Pr, Nr = np.asarray(cap["P"], float), np.asarray(cap["N"], float)
    tris = np.asarray(cap["tris"], np.uint32)
    slots = [list(map(int, s)) for s in cap["slots"]]
    mats = [mats_of(str(m)) if str(m) else None for m in cap["mats"]]
    st = _Store(n, put)
    ks = np.flatnonzero(shown)
    if not len(ks):
        return st
    # a frame's arrays are a function of its maps and values alone: one geometry per run of shown frames whose inputs
    # equal the frame before's (a loop over the geometries, not the frames)
    sig = np.concatenate([F[ks].reshape(len(ks), -1), alpha[ks, :1].astype(float), tint_l[ks, None].astype(float)], 1)
    new = np.r_[True, np.any(sig[1:] != sig[:-1], 1) | (np.diff(ks) > 1)]
    starts = np.flatnonzero(new)
    ends = np.r_[starts[1:], len(ks)]
    for a, b in zip(starts, ends):
        k = ks[a]
        M = F[k].astype(float)
        pos = FG.apply(M, Pr, grp).astype(F32)
        nor = FG.turn(M, Pr, Nr, grp)
        nor = (nor / np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-12)).astype(F32)
        arrays = {"position": pos, "normal": nor}
        if bool(cap["generated"]):
            arrays["generated"] = _generated(pos, cap["texspace"])
        for key, src in alias.items():
            if src == "mk_alpha":
                v = np.full((len(pos), 1), alpha[k, 0], F32)
            elif src == "mk_tint":
                v = np.where(letter_v, tint_l[k], F32(0.0)).astype(F32)[:, None]
            else:
                v = rest[src]
            arrays[key] = v.reshape(len(pos), -1)
        st.add(ks[a:b], arrays, tris, slots, mats)
    return st


# ================================================================================================= the assembler's call
def texts(sc, S, parts, frame0, n, put, reads, extra=()):
    """The world-placed texts with per-frame words, natively: (records, left_out).

    sc      the evaluator (`mkmmd.native.rig.open(scene_dir)`)
    S       the assembler's scene file reader (objects by name with `custom`; `anim_paths(owner)`, `is_type`,
            `keyed_hide`, `order`)
    parts   [(part folder, merge mapping)] in the build's order (their `states` and worldtype captures)
    frame0, n, put: the bake's first Blender frame, its frame count, and lit.bin's put(array, dtype) -> BYTE offset
    reads   reads(materials) -> the attribute keys those materials (scene names) read off a mesh (bake_lit._reads)
    extra   Blender frames outside the bake the clip search draws (`clip_frames`)

    Per text object (a NODES modifier of the text stage's tree, no `mk_screen`) whose tree keys a Value node, in the
    scene's order: its part's states or capture, its matrix, visibility and keyed nodes from the evaluator in one
    sampler; `records` [{name, materials (the object's merged list, scene names), by_frame {geoms, frames},
    clip_frames {"<extra frame>": geometry or -1}, stats}] for bake_lit's by-frame lit mesh record, one per text handled
    (no geometry: it never shows, Blender's bake leaves it out; the walk must not make it from the part's evaluated dump
    either), `left_out` [{name, why}]. Each record's arrays are put one after another (a record's own part of lit.bin);
    the extra frames' geometries come after the bake's, in the same list."""
    idx = _part_index(parts)
    todo, left = [], []
    for name in S.order:
        o = S.objects[name]
        cu = o.get("custom") or {}
        if "mk_screen" in cu or not S.is_type(o):
            continue
        tree = next(m["props"]["node_group"]["name"] for m in o.get("modifiers", [])
                    if m["type"] == "NODES" and (m["props"].get("node_group") or {}).get("name", "").startswith("mk_text_"))
        keyed = sorted(p for p in S.anim_paths(("node_groups", tree, None)) if p.startswith("nodes["))
        if not keyed:
            continue                                            # the same mesh on every frame: the walk's Dump
        got = idx.get(name) or {}
        if "states" in got and "world" not in got:
            todo.append((name, o, tree, "states", got))
        elif "world" in got:
            todo.append((name, o, tree, "kinetic", got))
        else:
            left.append({"name": name, "why": "world type: its text part has no states or capture"})
    if not todo:
        return [], left
    slots, owners = [], []
    for name, o, tree, kind, got in todo:
        if kind == "states":
            e = got["states"][1]
            path = f'nodes["{e["node"][1]}"].{e["node"][2]}[{e["node"][3]}].default_value'
            owners.append((name, e["node"][1]))
            slots.append(("node_groups", tree, path, 0))
        else:
            for node in got["world"][1]["defaults"]:
                p = f'nodes["{node}"].outputs[0].default_value'
                if p in S.anim_paths(("node_groups", tree, None)):
                    owners.append((name, node))
                    slots.append(("node_groups", tree, p, 0))
    names = [t[0] for t in todo]
    extra = [int(f) for f in extra]
    m = n + len(extra)
    frames = np.r_[frame0 + np.arange(n, dtype=np.float64), np.asarray(extra, np.float64)]
    got_all = sc.sampler(objects=names, hide_render=names, slots=slots).sample(frames)
    col = {key: i for i, key in enumerate(owners)}
    records = []
    for j, (name, o, tree, kind, got) in enumerate(todo):
        W = got_all["objects"][:, j]
        always = "mk_aspect" in (o.get("custom") or {}) and not S.keyed_hide(name)
        shown = (always | ~got_all["hide_render"][:, j].astype(bool)) & (np.abs(np.linalg.det(W[:, :3, :3])) >= 1e-12)
        mats_map = got["mats"]

        def mats_of(m, mats_map=mats_map):
            return None if m is None else mats_map.get(m, m)
        try:
            if kind == "states":
                folder, e = got["states"]
                v = got_all["slots"][:, col[(name, e["node"][1])]].astype(F32)
                picks = state_of(got["table"], e, v)
                st = states_record(e, folder, picks, shown, reads, mats_of, put)
            else:
                path, a = got["world"]
                z = np.load(path)
                cap = {k: z[k] for k in z.files}
                ch = {}
                for node, dv in a["defaults"].items():
                    i = col.get((name, node))
                    ch[node] = np.full(m, dv, F32) if i is None else got_all["slots"][:, i].astype(F32)
                st = kinetic_record(cap, a["constants"], ch, shown, put, mats_of)
        except WorldTypeError as e:
            left.append({"name": name, "why": str(e)})
            continue
        records.append({"name": name, "materials": st.mats or [None],
                        "by_frame": {"geoms": st.geoms, "frames": [int(f) for f in st.frames[:n]]},
                        "clip_frames": {str(f): int(g) for f, g in zip(extra, st.frames[n:])},
                        "stats": {"kind": kind, "geoms": len(st.geoms), "frames": int((st.frames[:n] >= 0).sum())}})
    return records, left


def clip_extra(S, frame0, n):
    """The frames outside the bake [frame0, frame0 + n) the clip search draws: the union over the scene's `mk_shots`
    of trunc(keyed[0]) ..= trunc(keyed[1]) (clipwalk `shots`, clip::walk::live)."""
    shots = json.loads(S.custom.get("mk_shots") or "[]")
    live = set()
    for s in shots:
        a, b = (int(x) for x in s["keyed"])
        live.update(range(a, b + 1))
    return sorted(f for f in live if not frame0 <= f < frame0 + n)
    return records, left
