"""cloth: the cloth copies a cast member's rig declares (rig.json `cloth`, mkmmd.model.cloth), or that its table makes
from the model's own garments (`make`, mkmmd.core.garment), simulated with Blender's cloth over the build's frames, the
garment's faces following the simulated cloth (docs/design.md: Cloth).

[cloth.<cast>] switches it on for that member (every key optional):
  enabled = true   false: no cloth (the table can stay)
  pieces = [...]   the copies to simulate, by name (default every one the rig declares or the table makes)
  quality, mass, tension, shear, bending, air, distance, hold, grip: the cloth, over the garment's own (rig.json): steps
                   a frame, kg a vertex, stiffness against stretching, shearing and bending, air damping, the gap it keeps
                   off the body (m), how much the free cloth is held where the armature carries it (0..1, each vertex
                   at least its copy's holds) and how hard what is held is pulled back there (Blender's pin stiffness)
  cache = true     reuse a simulation of the same copy, settings and motion (<cache>/cloth/<key>.pc2)
  [[cloth.<cast>.make]]  a copy made from the model's own faces (a model mk did not build): name, materials (the
                   garment: its outside is the cloth, the rest follows it), collide (the materials of the body it
                   collides with), trims (materials of what lies on it, a button or a badge, within `gap` m: each piece
                   rides the cloth whole), pin {above, fade}, sleeves {hold, collides}, inset, reach, thick
                   (mkmmd.core.garment.make), gap (0.01)

Per copy: <root>_<name>_cloth, the simulated cloth (hidden from render), rides the armature and plays its frames from
<blend>.cloth/<cast>.<name>.pc2 (a Mesh Cache modifier: the saved scene holds no physics), and the model's faces of the
copy's materials move to a mesh of their own, <root>_<name>, bound to that cloth on the first frame (Surface Deform) as
far as the copy is free there; a made copy's trims move to <root>_<name>_trims*, one object per piece, each parented to
the three vertices of the cloth triangle nearest it. The simulation: the copy skinned to the armature, pinned where its
pins say and the rest held by the larger of its holds and `hold`, its rest shape the skinned copy's on every frame
(Dynamic Mesh), colliding with the copy's skin (skinned too), baked from the build's first frame to its last. Fold
shapes on a piece the cloth simulates are left to it (the folds stage skips them).

The stage talks to the scene through ctx.sc (mkmmd.scn); what only Blender does (its cloth simulation, moving a
garment's faces out, binding to the cloth, the skinned meshes it makes) is the scene's extension `sc.ext("cloth")`
(mkmmd.blender.scn_ext_cloth)."""
import hashlib
import io
import json
import os
import shutil
import struct

import numpy as np

from ...core import garment as GM
from ...scn import Request, xf
from .. import scene as S
from . import BuildError
from .cast import material_name

STAGE = 10                      # the set-up's version: a cached simulation from an older one is not reused
PIN = "mk_pin"
DEFAULTS = {"quality": 8, "mass": 0.3, "tension": 10.0, "shear": 5.0, "bending": 0.5, "air": 1.0, "distance": 0.003,
            "hold": 0.3, "grip": 1.0}


def made(ctx, name):
    """{copy name: its table} of the copies `[[cloth.<name>.make]]` makes from the model's own faces (their keys are
    checked with the table's, mkmmd.core.tables.CLOTH)."""
    out = {}
    for e in (ctx.section("cloth", name) or {}).get("make") or []:
        if not e.get("name") or not e.get("materials") or not e.get("collide"):
            raise BuildError(f"cloth.{name}.make: each copy needs a name, its materials and the materials it collides with")
        if e["name"] in out:
            raise BuildError(f"cloth.{name}.make: two copies are named {e['name']!r}")
        out[e["name"]] = e
    return out

def native_refuses(ctx):
    """Why the native build cannot run this stage for the project, from its tables alone (None when it can): a cast
    member's `[cloth.<cast>]` table not switched off asks for Blender's cloth simulation and for its garment bound to
    the cloth by Surface Deform (mkmmd/native/scn_ext_cloth.py), which only Blender does."""
    names = {spec["name"] for spec in ctx.data.get("cast", [])}
    on = sorted(n for n in ctx.section("cloth") if n in names and (ctx.section("cloth", n) or {}).get("enabled", True))
    if not on:
        return None
    return (f"[cloth.{on[0]}]{' and others' if len(on) > 1 else ''}: Blender's cloth simulation and its garment "
            f"bound to it by Surface Deform (only Blender does them)")



def simulated(ctx, name, m):
    """The names of the cloth copies this stage simulates for cast member `name`: none without its table (an empty one
    switches it on) or with enabled = false; else `pieces` (default every copy its rig declares or the table makes)."""
    if name not in ctx.section("cloth"):
        return []
    spec = ctx.section("cloth", name) or {}
    if not spec.get("enabled", True):
        return []
    have = [c["name"] for c in (m.rig or {}).get("cloth") or []]
    have += [k for k in made(ctx, name) if k not in have]
    want = list(spec.get("pieces") or have)
    unknown = [p for p in want if p not in have]
    if unknown:
        raise BuildError(f"cloth.{name}: no cloth copy {unknown} in its rig.json or its table's make (it has {have or 'none'})")
    return want


def load(m, entry):
    """(arrays {name: array}, sha1) of a cloth entry, read from its file beside the member's model."""
    path = os.path.join(os.path.dirname(m.pmx), entry["file"])
    try:
        with open(path, "rb") as fh:
            data = fh.read()
    except OSError:
        raise BuildError(f"cloth.{m.name}: the cloth copy {entry['name']!r} needs {path} (mk model build writes it)") from None
    sha = hashlib.sha1(data).hexdigest()
    if entry.get("sha1") and sha != entry["sha1"]:
        raise BuildError(f"cloth.{m.name}: {path} is not the cloth copy its rig.json describes (rebuild the model)")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k.split(".", 1)[1]: z[k] for k in entry["arrays"]}, sha


def unbutton(sc, sim, opened, f0, f1):
    """A shape key `mk_open` on the copy `sim` with its points at `opened` (n, 3), eased in from frame f0 to f1: the
    unbuttoned shape the cloth's rest (Dynamic Mesh) and goal take on over the settle, so its front swings open."""
    k = sc.ext("cloth").open_shape(sc, sim, "mk_open", opened)
    for f, v in ((f0, 0.0), (f1, 1.0)):
        k.value = v
        sc.key_insert(k, "value", f)


def motion_key(ctx, m, entry, sha, settings):
    """The hash of what a simulation depends on: the copy, its settings, the frames, and on every frame where each
    bone that carries it is in the world (one walk)."""
    sc = ctx.sc
    h = hashlib.sha256(json.dumps({"stage": STAGE, "blender": sc.ext("cloth").version(sc), "name": entry["name"],
                                   "npz": sha, "settings": settings, "frames": [ctx.start, ctx.end], "fps": ctx.fps},
                                  sort_keys=True).encode())
    arm = m.arm
    got = sc.sample(Request().world(arm).bones(arm, entry["bones"], matrix=True), ctx.frames,
                    then="last")
    bs, W = got.bones(arm), got.matrix_world(arm)
    idx = [bs.index(b) for b in entry["bones"]]
    for i in range(len(ctx.frames)):                 # the pose matrices in the layout foreach_get gave: the same bits
        buf = np.ascontiguousarray(bs.matrix[i].transpose(0, 2, 1)).ravel()
        M = np.asarray(W[i], float) @ buf.reshape(-1, 4, 4).transpose(0, 2, 1)[idx]
        h.update(np.round(M, 6).astype(np.float32).tobytes())
    return h.hexdigest()[:24]


def write_pc2(path, X):
    """Frames X (F, n, 3) as a PC2 point cache (what Blender's Mesh Cache modifier plays: sample i on its start frame
    plus i)."""
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<12siiffi", b"POINTCACHE2\0", 1, X.shape[1], 0.0, 1.0, X.shape[0]))
        fh.write(np.ascontiguousarray(X, "<f4").tobytes())
    os.replace(tmp, path)


def edges(faces):
    """(e, 2) the unique edges of faces (f, k): quads, or a made copy's triangles."""
    Q = np.asarray(faces)
    return np.unique(np.sort(np.stack([Q, np.roll(Q, -1, axis=1)], 2).reshape(-1, 2), 1), axis=0)


def checks(X, G, faces, pins, collides, C, tris, frames, window):
    """What the simulation did over the clip's frames `window` (frame numbers, inclusive): X (F, n, 3) the cloth, G its
    goal (the copy where the armature carries it) and C (F, m, 3) the body it collides with on `frames`, in one space.
    Deepest the free cloth that collides goes into that body (mm) and on which frame, the share of its vertex-frames
    deeper than 2 mm, how far the free cloth trails its goal (mm: most of it, p99, and the most), the largest change of
    a vertex's frame-to-frame motion of the free cloth and of the pinned (mm: the pinned move as her skin does, so the
    free cloth's beyond them is the cloth's own jump), and the most an edge with a free end stretches beyond its goal
    (%); `pen_vertex` and `stretch_edge` say which (the copy's vertex indices)."""
    k = np.flatnonzero((frames >= window[0]) & (frames <= window[1]))
    free = np.flatnonzero(pins < 0.5)
    touch = np.flatnonzero((pins < 0.5) & (np.asarray(collides) > 0))
    deep, deep_at, deep_j, over = 0.0, int(frames[k[0]]), -1, 0
    T = np.asarray(tris)
    tri_e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    _, inv, n = np.unique(tri_e, axis=0, return_inverse=True, return_counts=True)
    rim = (n[inv.reshape(3, -1)] == 1).any(0)                # a face on the skin's open edge: no inside there
    for i in k:
        tree = xf.BVHTree.FromPolygons(C[i].tolist(), T.tolist(), all_triangles=True)
        for j in touch:
            loc, nrm, f, d = tree.find_nearest(X[i, j])
            if loc is not None and not rim[f] and (X[i, j] - np.asarray(loc)) @ np.asarray(nrm) < 0.0:
                over += d > 0.002
                if d > deep:
                    deep, deep_at, deep_j = d, int(frames[i]), int(j)
    A = np.linalg.norm(X[k][2:] - 2.0 * X[k][1:-1] + X[k][:-2], axis=2) if len(k) > 2 else np.zeros((1, len(pins)))
    E = edges(faces)
    E = E[(pins[E[:, 0]] < 0.5) | (pins[E[:, 1]] < 0.5)]
    L0 = np.linalg.norm(G[k][:, E[:, 0]] - G[k][:, E[:, 1]], axis=2)
    L = np.linalg.norm(X[k][:, E[:, 0]] - X[k][:, E[:, 1]], axis=2)
    lag = np.linalg.norm(X[k][:, free] - G[k][:, free], axis=2)
    pinned = np.flatnonzero(pins >= 0.5)
    ratio = (L / np.maximum(L0, 1e-9)).max(0)
    return {"pen_mm": round(deep * 1000.0, 2), "pen_frame": deep_at, "pen_vertex": deep_j,
            "pen_over_2mm": round(over / max(len(k) * len(touch), 1), 5),
            "lag_mm": [round(float(np.quantile(lag, q)) * 1000.0, 1) for q in (0.5, 0.99, 1.0)] if len(free) else [],
            "jerk_mm": round(float(A[:, free].max()) * 1000.0, 2) if len(free) else 0.0,
            "jerk_pinned_mm": round(float(A[:, pinned].max()) * 1000.0, 2) if len(pinned) else 0.0,
            "stretch_pct": round(float(ratio.max() - 1.0) * 100.0, 1) if len(E) else 0.0,
            "stretch_edge": [int(x) for x in E[int(np.argmax(ratio))]] if len(E) else []}


def simulate(ctx, sim, col, coll, A, settings):
    """Bake Blender's cloth on `sim` against `col` over the build's frames (sc.ext("cloth").simulate); returns (cloth
    (F, n, 3), its goal (F, n, 3), body (F, m, 3)) in the armature's space and the seconds the simulation took."""
    goal = A["pins"] + (1.0 - A["pins"]) * np.maximum(A["holds"], float(settings["hold"]))   # pinned, else held
    return ctx.sc.ext("cloth").simulate(ctx.sc, sim, col, coll, goal, A["collides"], settings, ctx.frames,
                                        ctx.start, ctx.end, PIN)


SKELETON = ("lower_body", "upper_body", "upper_body2", "neck", "head", "shoulder.L", "shoulder.R", "arm.L", "arm.R",
            "elbow.L", "elbow.R", "wrist.L", "wrist.R", "leg.L", "leg.R", "knee.L", "knee.R", "ankle.L", "ankle.R")


def _arrays(sc, obs, arm, col, materials=None):
    """(V (n, 3) in the armature's space at rest, T (f, 3) triangles of the stacked vertices, W (n, len(col))) of the faces
    of `materials` (PMX names; every face when None) of the objects `obs`; `col` maps a bone (vertex group) to its
    column."""
    Vs, Ts, Ws, off = [], [], [], 0
    inv = sc.world(arm).inverted()
    for ob in obs:
        g = sc.geometry(ob)
        M = np.asarray(inv @ sc.world(ob), float)
        V = g.vertices.astype(float) @ M[:3, :3].T + M[:3, 3]
        tri = g.triangles.astype(np.int64)
        if materials is not None:
            slots = [i for i, n in enumerate(g.materials) if n and material_name(sc.materials[n]) in materials]
            tri = tri[np.isin(g.material_index[g.triangle_polygon], slots)]
        if not len(tri):
            continue
        used, inv_t = np.unique(tri, return_inverse=True)
        W = np.zeros((len(used), len(col)))
        for name, w in g.weights.items():
            c = col.get(name)
            if c is not None:
                W[:, c] = w[used]
        Vs.append(V[used])
        Ts.append(inv_t.reshape(-1, 3) + off)
        Ws.append(W)
        off += len(used)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, len(col)))
    return np.concatenate(Vs), np.concatenate(Ts), np.concatenate(Ws)


def make_copy(sc, m, spec):
    """A copy `[[cloth.<cast>.make]]` makes from the member's own faces: (entry, arrays, sha1, the garment's objects, the
    trims' objects). The garment's faces move to their objects first (`separate`), so the body it collides with is the
    rest of the model."""
    ext = sc.ext("cloth")
    piece, mats = spec["name"], set(spec["materials"])
    parts = ext.separate(sc, m, mats, piece)
    if not parts:
        raise BuildError(f"cloth.{m.name}.make {piece!r}: the model has no faces of {sorted(mats)}")
    arm = m.arm
    bones = [b.name for b in arm.data.bones if b.use_deform]
    col = {b: i for i, b in enumerate(bones)}
    V, T, W = _arrays(sc, parts, arm, col)
    Vc, Tc, Wc = _arrays(sc, m.meshes, arm, col, set(spec["collide"]))
    if not len(Tc):
        raise BuildError(f"cloth.{m.name}.make {piece!r}: collide: the model has no faces of {sorted(spec['collide'])}")
    smap = S.semantic_map(arm)
    seg = [arm.data.bones[smap[s]] for s in SKELETON if s in smap]
    A = np.array([b.head_local[:] for b in seg], float)
    B = np.array([b.tail_local[:] for b in seg], float)
    roots = [arm.data.bones[smap[s]] for s in ("arm.L", "arm.R") if s in smap]
    under = {b.name for r in roots for b in [r, *r.children_recursive]}
    try:
        arrays = GM.make(V, T, W, A, B, np.array([b in under for b in bones]), (Vc, Tc, Wc), pin=spec.get("pin"),
                         sleeves=spec.get("sleeves"), inset=float(spec.get("inset", 0.003)),
                         reach=float(spec.get("reach", 0.15)), thick=float(spec.get("thick", 0.003)))
    except (KeyError, ValueError) as e:
        raise BuildError(f"cloth.{m.name}.make {piece!r}: {e}") from None
    keep = np.flatnonzero((arrays["sim_weights"] > 0).any(0) | (arrays["collide_weights"] > 0).any(0))
    arrays["sim_weights"], arrays["collide_weights"] = arrays["sim_weights"][:, keep], arrays["collide_weights"][:, keep]
    entry = {"name": piece, "materials": sorted(mats), "bones": [bones[i] for i in keep], "settings": {}}
    h = hashlib.sha1(json.dumps(spec, sort_keys=True, default=str).encode())
    for k in sorted(arrays):
        h.update(np.ascontiguousarray(arrays[k]).tobytes())
    trims = []
    if spec.get("trims"):
        kd = xf.KDTree(len(V))
        for i, p in enumerate(V):
            kd.insert(p, i)
        kd.balance()
        trims = ext.separate(sc, m, set(spec["trims"]), f"{piece}_trims", near=(kd, float(spec.get("gap", 0.01))))
    return entry, arrays, h.hexdigest(), parts, trims


def follow(sc, ob, rest, pins):
    """(n,) how much each vertex of `ob` follows the cloth: 1 minus the pins of the copy (`rest` (n, 3), in the space of
    `ob`'s own vertices) near it, by inverse distance over its three nearest: what a band holds keeps its skin's motion
    exactly, the free knit goes with the cloth."""
    kd = xf.KDTree(len(rest))
    for i, p in enumerate(rest):
        kd.insert(p, i)
    kd.balance()
    co = sc.geometry(ob).vertices.tolist()
    out = np.zeros(len(co))
    for i, v in enumerate(co):
        near = kd.find_n(v, 3)
        w = np.array([1.0 / max(d, 1e-6) for _, _, d in near])
        out[i] = 1.0 - float(np.dot(w, [pins[j] for _, j, _ in near]) / w.sum())
    return out


def own_colours(sc, ob, rest, faces, colours):
    """(n,) the part of a lapped copy (`rest` (m, 3), `faces`, its vertices' `colours`: garment.lap_colours) each vertex of
    `ob` follows (garment.bound_colours): one within 2 mm of the copy that of the face nearest it, any other its own
    side's through the garment's edges."""
    F = np.asarray(faces)
    tree = xf.BVHTree.FromPolygons(np.asarray(rest, float).tolist(), F.tolist())
    fc = np.array([np.bincount(colours[f]).argmax() for f in F])
    g = sc.geometry(ob)
    R = g.vertices.astype(float)
    n = len(R)
    on, at = np.zeros(n, bool), np.zeros(n, np.int64)
    for i, p in enumerate(R.tolist()):
        _, _, fi, d = tree.find_nearest(p)
        if fi is not None:
            on[i], at[i] = d < 0.002, fc[fi]
    return GM.bound_colours(R, g.edges, on, at)


def play(ob, pc2, start):
    """The cloth's frames on `ob` (a copy, or a part of one: the same vertices): a Mesh Cache of `pc2` from frame
    `start`, triangulated the same way on every frame (what the garment binds to: triangles, always valid) and set a
    tenth of a millimetre off the garment it carries (the copy's corners are garment points, and one lying exactly on a
    cloth corner breaks Surface Deform's weights); hidden from render."""
    mc = ob.modifiers.new("frames", "MESH_CACHE")
    mc.cache_format, mc.filepath, mc.frame_start = "PC2", pc2, float(start)
    tri = ob.modifiers.new("faces", "TRIANGULATE")
    tri.quad_method = "FIXED"
    off = ob.modifiers.new("off", "DISPLACE")
    off.strength, off.mid_level = 1e-4, 0.0
    ob.hide_render = True
    ob.display_type = "WIRE"


def lapped_part(sc, sim, faces, colours, k, coll, pc2, start):
    """Part `k` of a copy that laps over itself (`colours`: garment.lap_colours): an object with all of `sim`'s vertices
    (it plays the same frames) and those of its `faces` with a vertex of colour `k`, riding the armature like it: what the
    garment's vertices on that side of the lap bind to, so a jacket's closure does not tie one panel to the other."""
    co = sc.geometry(sim).vertices
    F = np.asarray(faces)
    ob = sc.ext("cloth").plain_mesh(sc, f"{sim.name}_lap{k}", co.astype(float), F[(colours[F] == k).any(1)], coll)
    ob.parent = sim.parent
    ob.matrix_parent_inverse = sim.matrix_parent_inverse.copy()
    ob.matrix_basis = sim.matrix_basis.copy()
    play(ob, pc2, start)
    return ob


def bind(sc, ob, target, frame, group, sparse=False):
    """A Surface Deform on `ob` right after its armature, named after the vertex group `group`, following `target` as
    much as that group says, bound on `frame`; `sparse` binds the group's vertices only."""
    md = ob.modifiers.new(group, "SURFACE_DEFORM")
    md.target = target
    md.vertex_group = group
    md.use_sparse_bind = sparse
    at = next((i for i, x in enumerate(ob.modifiers) if x.type == "ARMATURE"), -1)
    ob.modifiers.move(len(ob.modifiers) - 1, at + 1)
    return sc.ext("cloth").bind(sc, ob, md, frame)


def run(ctx):
    ctx.check_tables("cloth")
    out = {}
    sc = ctx.sc
    ext = sc.ext("cloth")
    for name, m in ctx.cast.items():
        want = simulated(ctx, name, m)
        if not want:
            if name in ctx.section("cloth") and (ctx.section("cloth", name) or {}).get("enabled", True):
                ctx.log("WARNING", f"cloth.{name}: the model has no cloth copy (rig.json `cloth`) and the table makes "
                                   f"none, so nothing is simulated")
            continue
        spec = ctx.section("cloth", name) or {}
        entries = {c["name"]: c for c in (m.rig or {}).get("cloth") or []}
        makes = made(ctx, name)
        twice = sorted(set(entries) & set(makes))
        if twice:
            raise BuildError(f"cloth.{name}.make: {twice} is a cloth copy its rig.json has already: give it another name")
        out[name] = {}
        for piece in want:
            parts, trims = None, []
            if piece in makes:
                e, A, sha, parts, trims = make_copy(sc, m, makes[piece])
            else:
                e = entries[piece]
                A, sha = load(m, e)
                missing = [b for b in e["bones"] if b not in m.arm.data.bones]
                if missing:
                    raise BuildError(f"cloth.{name}: the cloth copy {piece!r} is weighted to bones the armature lacks: "
                                     f"{missing}")
            settings = dict(DEFAULTS, **(e.get("settings") or {}))
            settings.update({k: spec[k] for k in DEFAULTS if k in spec})
            coll = sc.make("collection", f"{m.root.name}_{piece}_cloth")
            sim = ext.skinned_mesh(sc, f"{m.root.name}_{piece}_cloth", A["sim"], A["sim_faces"], coll, m.arm,
                                   e["bones"], A["sim_weights"])
            op = makes[piece].get("open") if piece in makes else None
            if op:                                                  # unbuttoned: the front swings open over the settle
                o = op if isinstance(op, dict) else {"deg": op}
                free = (1.0 - A["pins"]) * (A["holds"] == 0.0)
                opened = GM.open_front(A["sim"], A["sim_faces"], free, float(o["deg"]), below=o.get("below"),
                                       fade=float(o.get("fade", 0.06)))
                unbutton(sc, sim, opened, ctx.start, ctx.start + ctx.settle)
            key = motion_key(ctx, m, e, sha, settings)
            cdir = os.path.join(ctx.cache, "cloth")
            os.makedirs(cdir, exist_ok=True)
            cached = os.path.join(cdir, f"{key}.pc2")
            rep_path = os.path.join(cdir, f"{key}.json")
            if spec.get("cache", True) and os.path.exists(cached) and os.path.exists(rep_path):
                with open(rep_path, encoding="utf-8") as fh:
                    rep = dict(json.load(fh), cached=True)
            else:
                col = ext.skinned_mesh(sc, f"{m.root.name}_{piece}_body", A["collide"], A["collide_faces"], coll, m.arm,
                                       e["bones"], A["collide_weights"])
                X, G, C, seconds = simulate(ctx, sim, col, coll, A, settings)
                sc.remove(col)
                rep = {"seconds": round(seconds, 1), "per_frame_ms": round(seconds * 1000.0 / len(ctx.frames), 1),
                       **checks(X, G, A["sim_faces"], A["pins"], A["collides"], C, A["collide_faces"], ctx.frames,
                                (min(ctx.frame0, ctx.end - 2), ctx.end))}         # a still: its frame and two before
                write_pc2(cached, X)
                with open(rep_path, "w", encoding="utf-8") as fh:
                    json.dump(rep, fh)
                rep["cached"] = False
            sim.modifiers.remove(sim.modifiers["armature"])        # the frames hold where the armature took it too
            # the scene keeps the frames beside the .blend, played on the cloth by a Mesh Cache
            side = os.path.splitext(ctx.path(ctx.out))[0] + ".cloth" if ctx.out else cdir
            os.makedirs(side, exist_ok=True)
            pc2 = os.path.join(side, f"{name}.{piece}.pc2")
            if os.path.abspath(pc2) != os.path.abspath(cached):
                shutil.copyfile(cached, pc2)
            play(sim, pc2, ctx.start)
            parts = parts or ext.separate(sc, m, set(e["materials"]), piece)
            if not parts:
                raise BuildError(f"cloth.{name}: the model has no faces of {e['materials']} for {piece!r} to follow")
            # a copy that laps over itself (a jacket's closure): each side of the lap binds to its own part of the cloth
            laps = GM.laps(A["sim"], A["sim_faces"], np.asarray(A["pins"]) < 1.0)
            colours = GM.lap_colours(A["sim"], A["sim_faces"], laps)
            lapped = [lapped_part(sc, sim, A["sim_faces"], colours, k, coll, pc2, ctx.start)
                      for k in range(int(colours.max()) + 1)] if colours.any() else []
            for ob in parts:
                w = follow(sc, ob, A["sim"], A["pins"])
                if not lapped:
                    bind(sc, ob, sim, ctx.start, ext.group(sc, ob, "mk_cloth", w))
                    continue
                own = own_colours(sc, ob, A["sim"], A["sim_faces"], colours)
                for k, target in enumerate(lapped):
                    if (w * (own == k) > 0.0).any():
                        bind(sc, ob, target, ctx.start, ext.group(sc, ob, f"mk_cloth{k}", w * (own == k)), sparse=True)
            riders = ext.ride(sc, trims, sim, A["sim"], A["sim_faces"], ctx.start) if trims else []
            sc.goto(ctx.frame0)
            rep.update(verts=len(A["sim"]), faces=len(A["sim_faces"]), collide_faces=len(A["collide_faces"]),
                       frames=[ctx.start, ctx.end], settings=settings, key=key, pc2=pc2,
                       follows={ob.name: len(sc.geometry(ob).vertices) for ob in parts}, laps=len(laps),
                       lapped=[ob.name for ob in lapped])
            rest = np.asarray(A["sim"], float)                      # where on the garment, in its rest space
            if rep.get("pen_vertex", -1) >= 0:
                rep["pen_at"] = [round(float(x), 3) for x in rest[rep["pen_vertex"]]]
            if rep.get("stretch_edge"):
                rep["stretch_at"] = [round(float(x), 3) for x in rest[rep["stretch_edge"]].mean(0)]
            if piece in makes:
                rep["made"] = {"trims": len(riders), "pinned": int((A["pins"] >= 0.5).sum()),
                               "sleeves": int((A["holds"] > 0.0).sum())}
            out[name][piece] = rep
            ctx.log("cloth", name, piece, "cached" if rep["cached"] else f"simulated in {rep['seconds']} s",
                    f"pen {rep['pen_mm']} mm (frame {rep['pen_frame']}), lag {rep['lag_mm']} mm, jerk {rep['jerk_mm']} "
                    f"mm (pinned {rep['jerk_pinned_mm']}), stretch {rep['stretch_pct']} %")
    return out
