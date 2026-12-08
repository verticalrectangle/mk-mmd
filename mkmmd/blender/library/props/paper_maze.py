"""paper_maze: a board of folded-paper partitions, two loops of corridor with paper pawns running round them on
threads, little desks in the dead ends, a bait hung on its own thread from the same control, the whole board turning
about an axis if asked (the plan, the motion and the card are mkmmd/core/paper_maze.py; docs/design.md: Props).

    [[prop]]
    name = "maze"
    card = "library:paper_maze"
    at = [0.0, 0.0, 0.0]                              # `face`, `control`, `turn` and `bait` are in the prop's frame
    [prop.slots]
    picture = ["pictures/run_1.png", "pictures/run_2.png", "pictures/run_3.png"]   # the pawns' poses (RGBA)
    cells = [10, 10]
    face = [0.0, -2.6, 4.4]                           # the lens: the pawns' cards turn to it
    control = [0.0, -1.6, 3.4]                        # the pawns' threads and the bait's gather here
    turn = { from = 5.8333, to = 8.4, axis = [0.0, -0.5, 0.866] }
    bait = { at = [0.0, -1.5, 2.6] }
    step = 12

Objects: `<name>_axis` (an empty at the turn's pivot, its Z the axis), `<name>_spin` (keyed about its Z on every frame
of the turn), `<name>_board` (everything that turns: `<name>_slab`, `<name>_tiles`, `<name>_walls`, `<name>_desks`,
`<name>_track`, and the pawns `<name>_pawn<p>` (empties keyed on the steps) with their cards
`<name>_pawn<p>_<pose>` and `..._<pose>m` (the picture mirrored), one shown at a time), the threads
`<name>_thread<p>` (keyed on every frame of the run), `<name>_bait` and `<name>_bait_thread`. Card and paper are flat
on purpose (`mk_form_exempt`)."""
import math

import bpy
import numpy as np

from ....core import paper_maze as PM
from ....core import paper_office as PO
from ....core import paper_theatre as PT
from ....core import paper_theatre_stage as PS
from ....core import shell as S
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import paper_theatre_parts as PTP
from . import paper_toy_parts as P
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK
from .electric_guitar_geo import slab
from .paper_office import _picture

FLAT = "card and paper: a paper maze"
SLAB = 0.02                  # the board's card, m


def _paper(name, spec, slots, what):
    c = SK.rgb(spec, slots, what)
    return MT.paper(name, c, tuple(min(1.0, 1.1 * v + 0.02) for v in c))


def _empty(name, coll, parent, loc=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0), size=0.05):
    SH.purge(name)
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = size
    coll.objects.link(o)
    o.parent = parent
    o.rotation_mode = "XYZ"
    o.location = tuple(float(v) for v in loc)
    o.rotation_euler = tuple(float(v) for v in rot)
    return o


def _obj(name, mesh, coll, parent, mats, loc=(0.0, 0.0, 0.0)):
    o = SH.mesh_object(name, mesh, coll, parent, lambda i: mats[i], loc=loc)
    o.rotation_mode = "XYZ"
    return SH.exempt(o, FLAT)


def _key(o, path, keys, values, interp, index=None):
    V = np.asarray(values, float)
    cols = [(index, V)] if V.ndim == 1 else list(enumerate(V.T))
    for i, v in cols:
        if np.ptp(v) < 1e-9:
            getattr(o, path)[i] = float(v[0])
        else:
            set_fcurve(o, path, i, keys, v, interp=interp)


def _key_shown(o, keys, shown):
    shown = np.asarray(shown, bool)
    for attr in ("hide_render", "hide_viewport"):
        setattr(o, attr, not bool(shown[0]))
    if shown.all() or not shown.any():
        return
    ch = np.concatenate([[True], shown[1:] != shown[:-1]])
    for attr in ("hide_render", "hide_viewport"):
        set_fcurve(o, attr, 0, np.asarray(keys, float)[ch], (~shown[ch]).astype(float), interp="CONSTANT")


# ===================================================================================================================
# meshes
# ===================================================================================================================
def _quads(V, Q, mats):
    V = np.asarray(V, float)
    Q = np.asarray(Q, np.int64).reshape(-1, 4)
    return S.Mesh(V, Q, np.zeros((0, 3), np.int64), np.asarray(mats, np.int64), np.zeros(0, np.int64))


def _quad_out(V, q, out):
    """q (4 indices) wound so its normal points along `out`."""
    a, b, c = V[q[0]], V[q[1]], V[q[2]]
    n = np.cross(b - a, c - a)
    return q if float(n @ out) >= 0.0 else q[::-1]


def wall_mesh(o, mats):
    """Every partition: each straight run a strip folded accordion-wise, `thick` thick, `wall` tall, its top band
    the rail's paper."""
    Vs, Qs, Ms, base = [], [], [], 0
    h, z0 = o["wall"], o["wall"] * (1.0 - PM.RAIL)
    zs = (0.0, z0, h)
    lay_walls = o["_walls"]
    for p0, p1 in lay_walls:
        C = PM.fold_strip(o, p0, p1)
        d = np.diff(C, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        nseg = np.stack([-d[:, 1], d[:, 0]], 1)
        nv = np.vstack([nseg[:1], nseg[:-1] + nseg[1:], nseg[-1:]])
        nv /= np.linalg.norm(nv, axis=1)[:, None]
        cosv = np.einsum("ij,ij->i", nv, np.vstack([nseg[:1], nseg])) if len(nseg) else np.ones(len(C))
        off = 0.5 * o["thick"] / np.maximum(np.abs(cosv), 0.3)
        L, R = C + nv * off[:, None], C - nv * off[:, None]
        m = len(C)
        V = []
        for side in (L, R):
            for z in zs:
                V.append(np.concatenate([side, np.full((m, 1), z)], 1))
        V = np.vstack(V)                                  # (side, level, point)
        idx = lambda s, lv, i: base + (s * 3 + lv) * m + i                                # noqa: E731
        for i in range(m - 1):
            mid = 0.5 * (C[i] + C[i + 1])
            for s, sgn in ((0, 1.0), (1, -1.0)):
                out = np.array([*(sgn * nseg[i]), 0.0])
                for lv, mat in ((0, "panel"), (1, "rail")):
                    q = [idx(s, lv, i), idx(s, lv, i + 1), idx(s, lv + 1, i + 1), idx(s, lv + 1, i)]
                    Qs.append(q)
                    Ms.append((mats[mat], out, mid))
            Qs.append([idx(0, 2, i), idx(0, 2, i + 1), idx(1, 2, i + 1), idx(1, 2, i)])
            Ms.append((mats["rail"], np.array([0.0, 0.0, 1.0]), mid))
        for i, sgn in ((0, -1.0), (m - 1, 1.0)):          # the strip's two cut ends
            dd = d[0] if i == 0 else d[-1]
            out = np.array([*(sgn * dd), 0.0])
            for lv, mat in ((0, "panel"), (1, "rail")):
                Qs.append([idx(0, lv, i), idx(1, lv, i), idx(1, lv + 1, i), idx(0, lv + 1, i)])
                Ms.append((mats[mat], out, C[i]))
        Vs.append(V)
        base += len(V)
    V = np.vstack(Vs)
    Q, M = [], []
    for q, (mat, out, _mid) in zip(Qs, Ms):
        Q.append(_quad_out(V, q, out))
        M.append(mat)
    return _quads(V, Q, M)


def board_meshes(o, lay, mats):
    """The board's card and its carpet tiles (every other cell a second paper)."""
    nx, ny = o["cells"]
    c = o["cell"]
    W, D = nx * c + 0.24 * c, ny * c + 0.24 * c
    board = S.rounded_box((W, D, SLAB), center=(0.0, 0.0, -0.5 * SLAB), r=0.004, mat=mats["board"])
    V, Q = [], []
    g = 0.47 * c
    for x in range(nx):
        for y in range(ny):
            if (x + y) % 2:
                continue
            p = PM.cell_xy(o, (x, y))
            k = len(V)
            V += [[p[0] - g, p[1] - g, 0.0006], [p[0] + g, p[1] - g, 0.0006], [p[0] + g, p[1] + g, 0.0006],
                  [p[0] - g, p[1] + g, 0.0006]]
            Q.append([k, k + 1, k + 2, k + 3])
    tiles = _quads(V, Q, [mats["tile"]] * len(Q))
    return board, tiles


def track_mesh(o, lay, mats):
    """The slots the pawns ride: a dark line round each loop."""
    V, Q = [], []
    for T in lay["tracks"]:
        n = len(T)
        d = np.roll(T, -1, axis=0) - np.roll(T, 1, axis=0)
        d /= np.linalg.norm(d, axis=1)[:, None]
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) * (0.5 * PM.TRACK_W)
        k = len(V)
        for p, q in zip(T + nrm, T - nrm):
            V += [[p[0], p[1], 0.0012], [q[0], q[1], 0.0012]]
        for i in range(n):
            j = (i + 1) % n
            Q.append([k + 2 * i + 1, k + 2 * j + 1, k + 2 * j, k + 2 * i])
    return _quads(V, Q, [mats["track"]] * len(Q))


def desk_meshes(o, lay, mats):
    """A little desk in every dead end: a folded card table against the end's back wall, a screen on it facing the
    way in, a stool before it."""
    c = o["cell"]
    w, dd, hd = 0.56 * c, 0.30 * c, 0.55 * o["wall"]
    out = []
    for cell, (dx, dy) in lay["desks"]:
        p = PM.cell_xy(o, cell)
        d = np.array([dx, dy], float)
        a = np.array([-dy, dx], float)
        ctr = p - d * (0.5 * c - 0.5 * dd - 0.012)

        def box(across, depth, height, at_d, at_a, z0, mat, r=0.002):
            sx = abs(a[0]) * across + abs(d[0]) * depth
            sy = abs(a[1]) * across + abs(d[1]) * depth
            q = ctr + d * at_d + a * at_a
            return S.rounded_box((sx, sy, height), center=(q[0], q[1], z0 + 0.5 * height), r=r, mat=mat)
        out += [box(w, dd, 0.008, 0.0, 0.0, hd - 0.008, mats["desk"]),
                box(0.008, dd * 0.92, hd - 0.008, 0.0, 0.5 * w - 0.01, 0.0, mats["desk"]),
                box(0.008, dd * 0.92, hd - 0.008, 0.0, -0.5 * w + 0.01, 0.0, mats["desk"]),
                box(0.42 * w, 0.01, 0.42 * hd, -0.28 * dd, 0.0, hd, mats["rail"]),
                box(0.36 * w, 0.004, 0.34 * hd, -0.28 * dd + 0.006, 0.0, hd + 0.04 * hd, mats["screen"], r=0.001),
                box(0.30 * w, 0.30 * w, 0.5 * hd, 0.5 * dd + 0.2 * w, 0.0, 0.0, mats["rail"])]
    return out


def carrot_mesh(size, mats):
    """A paper carrot: a tapering root and three leaves, card in the x-z plane facing -y, its origin the leaves' top
    (where its thread is tied)."""
    t = 0.0025
    n = 24
    u = np.linspace(0.0, 1.0, n)
    top, tip = -0.30 * size, -size
    half = 0.15 * size * (1.0 - u) ** 0.8 * (0.85 + 0.15 * np.sin(math.pi * np.minimum(u * 3.0, 1.0)))
    zs = top + (tip - top) * u
    right = np.stack([half, zs], 1)
    left = np.stack([-half[::-1], zs[::-1]], 1)
    shoulder = np.stack([0.15 * size * np.cos(np.linspace(0.0, math.pi, 9)),
                         top + 0.04 * size * np.sin(np.linspace(0.0, math.pi, 9))], 1)
    body = np.vstack([right[::-1], shoulder[1:-1], left[::-1]])
    meshes = [slab(PT.ccw(body), lambda x, z: np.full_like(x, -0.5 * t), lambda x, z: np.full_like(x, 0.5 * t),
                   r=0.001, n=1, spacing=0.01 * size + 0.002, mat=mats["carrot"])]
    for ang, ln in ((-28.0, 0.30), (0.0, 0.34), (28.0, 0.30)):
        s = np.linspace(0.0, 1.0, 12)
        wv = 0.045 * size * np.sin(math.pi * s) ** 0.7
        r = np.radians(ang)
        ax, az = math.sin(r), math.cos(r)
        L = ln * size
        cx, cz = s * L * ax, top + s * L * az
        pts = np.vstack([np.stack([cx + wv * az, cz - wv * ax], 1), np.stack([cx - wv * az, cz + wv * ax], 1)[::-1]])
        meshes.append(slab(PT.ccw(pts), lambda x, z: np.full_like(x, 0.5 * t), lambda x, z: np.full_like(x, 1.5 * t),
                           r=0.0008, n=1, spacing=0.008 * size + 0.002, mat=mats["leaf"]))
    m = S.merge(meshes)
    tie = top + 0.32 * size
    return S.Mesh(m.V - np.array([0.0, 0.0, tie]), m.Q, m.T, m.Qm, m.Tm, UV=m.UV)


# ===================================================================================================================
# the builder
# ===================================================================================================================
@register("paper_maze")
def paper_maze(name, coll, root, slots=None):
    from ..sets.paper_theatre import _print
    slots = dict(slots or {})
    O = PM.options(slots)
    lay = PM.layout(O)
    O["_walls"] = lay["walls"]
    roles = SK.roles(slots, PM.ROLES, "paper_maze")
    order = list(PM.MATS)
    mlist = [_paper(f"{name}_{r}", roles[r], slots, f"paper_maze: {r}") for r in order]
    mats = {r: i for i, r in enumerate(order)}
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    grid = PM.Grid(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"], O["on"])

    aeul, piv = PM.axis_frame(O)
    axis = _empty(f"{name}_axis", coll, root, piv, aeul)
    spin = _empty(f"{name}_spin", coll, axis)
    Rx = PM._rodrigues([1.0, 0.0, 0.0], aeul[0])
    Ry = PM._rodrigues([0.0, 1.0, 0.0], aeul[1])
    Rz = PM._rodrigues([0.0, 0.0, 1.0], aeul[2])
    Ra = Rz @ Ry @ Rx
    board = _empty(f"{name}_board", coll, spin, -(Ra.T @ piv), PM.euler_xyz(Ra.T))
    if O["turn"] is not None:
        T = O["turn"]
        fa = math.floor(f0 + T["from"] * fps) - 1
        fb = math.floor(f0 + T["to"] * fps) + 1
        fr = np.arange(fa, fb + 1, dtype=float)
        set_fcurve(spin, "rotation_euler", 2, fr, PM.turn_angle(O, (fr - f0) / fps), interp="LINEAR")

    slab_m, tiles = board_meshes(O, lay, mats)
    _obj(f"{name}_slab", slab_m, coll, board, mlist)
    _obj(f"{name}_tiles", tiles, coll, board, mlist)
    _obj(f"{name}_walls", wall_mesh(O, mats), coll, board, mlist)
    if O["desks"] and lay["desks"]:
        _obj(f"{name}_desks", S.merge(desk_meshes(O, lay, mats)), coll, board, mlist)
    _obj(f"{name}_track", track_mesh(O, lay, mats), coll, board, mlist)
    objects = {"board": board.name, "spin": spin.name, "pawns": [], "threads": []}

    pawns = []
    if O["count"]:
        pics = [_picture(p, "paper_maze") for p in O["picture"]]
        if any(p.shape != pics[0].shape for p in pics):
            raise PM.MazeError("paper_maze: the pictures are not all of one size")
        alpha0 = pics[0][..., 3]
        mpp, ax, _hands, head = PO.figure(alpha0, O["height"])
        paper = tuple(float(v) for v in SK.SS.resolve_colour(roles["card_edge"], SK.palette(slots, False)))
        shape = alpha0.shape
        cards = []
        for k, rgba in enumerate(pics):
            art = _print(f"{name}_print{k + 1}", PS.on_card(rgba, paper))
            alpha = rgba[..., 3]
            outline = PS.card_outline(alpha, alpha[:, ::-1], mpp, ax)
            per = []
            for mirror in (False, True):
                sgn = -1.0 if mirror else 1.0
                plate = PT._plate("card_edge", PT.ccw(outline * (sgn, 1.0)), -0.5 * PO.CARD, PO.CARD, PT.SNIP_FINE)

                def uv(V, sgn=sgn):
                    return PS.card_uv(V * (sgn, 1.0, 1.0), mpp, ax, shape)
                m = PTP.card_mesh(plate, PTP.seed_of(O["seed"], name, k, mirror), uv, uv)
                per.append((S.Mesh(m.V, m.Q, m.T, np.where(m.Qm == 2, 1, 0), np.where(m.Tm == 2, 1, 0), UV=m.UV),
                            [art, mlist[mats["card_edge"]]]))
            cards.append(per)
        pawns = PM.pawn_motion(O, lay, grid, head)
        for p, pw in enumerate(pawns, start=1):
            e = _empty(f"{name}_pawn{p}", coll, board, size=0.1)
            _key(e, "location", grid.keys, pw["loc"], grid.interp)
            _key(e, "rotation_euler", grid.keys, pw["euler"], grid.interp)
            for k, per in enumerate(cards):
                for mirror, (mesh, order_k) in zip((False, True), per):
                    nm = f"{name}_pawn{p}_{k + 1}{'m' if mirror else ''}"
                    o = SH.exempt(SH.mesh_object(nm, mesh, coll, e, lambda i, ok=order_k: ok[i]), FLAT)
                    _key_shown(o, grid.keys, (pw["pose"] == k) & (pw["mirror"] == mirror))
            objects["pawns"].append(e.name)
        if O["control"] is not None:
            run = O["run"]
            if run is None:
                fr = np.arange(sc.frame_start, sc.frame_end + 1, dtype=float)
            else:
                fr = np.arange(math.floor(f0 + run[0] * fps) - 1, math.floor(f0 + run[1] * fps) + 2, dtype=float)
            for p, (eul, ln, shown, knot) in enumerate(PM.thread_keys(O, grid, fr, f0, fps, pawns), start=1):
                th = _obj(f"{name}_thread{p}", P.thread_mesh(O["thread_r"], mats["thread"]), coll, root, mlist,
                          loc=tuple(O["control"]))
                _key(th, "location", fr, knot, "LINEAR")
                _key(th, "rotation_euler", fr, eul, "LINEAR")
                _key(th, "scale", fr, ln, "LINEAR", index=2)
                _key_shown(th, fr - 0.5, shown)
                objects["threads"].append(th.name)
    if O["bait"] is not None:
        B, beul, c = PM.bait_motion(O, grid)
        bait = _obj(f"{name}_bait", carrot_mesh(O["bait"]["size"], mats), coll, root, mlist)
        _key(bait, "location", grid.keys, B, grid.interp)
        _key(bait, "rotation_euler", grid.keys, beul, grid.interp)
        eul, ln = PM.aim(c, B)
        th = _obj(f"{name}_bait_thread", P.thread_mesh(O["thread_r"], mats["thread"]), coll, root, mlist,
                  loc=tuple(O["control"]))
        _key(th, "location", grid.keys, c, grid.interp)
        _key(th, "rotation_euler", grid.keys, eul, grid.interp)
        _key(th, "scale", grid.keys, ln, grid.interp, index=2)
        objects["bait"] = bait.name
    if O["shadow"] is not None:
        sh = O["shadow"]
        rgba = _picture(sh["picture"], "paper_maze")
        alpha = rgba[..., 3]
        mpp, ax, _hands, _head = PO.figure(alpha, sh["height"])
        outline = PS.card_outline(alpha, alpha[:, ::-1], mpp, ax, rim=0.0)
        outline = outline - np.array([0.0, 0.5 * sh["height"]])        # its origin its middle
        m = slab(PT.ccw(outline), lambda x, z: np.full_like(x, -0.0005), lambda x, z: np.full_like(x, 0.0005),
                 r=0.0003, n=1, spacing=0.01 * sh["height"] + 0.004, mat=mats["shade"])
        flat = S.Mesh(np.stack([m.V[:, 0], m.V[:, 2], -m.V[:, 1]], 1), m.Q, m.T, m.Qm, m.Tm, UV=m.UV)
        so = _obj(f"{name}_shadow", flat, coll, board, mlist)
        loc, eul, shown = PM.shadow_motion(O, grid)
        _key(so, "location", grid.keys, loc, grid.interp)
        _key(so, "rotation_euler", grid.keys, eul, grid.interp)
        _key_shown(so, grid.keys, shown)
        objects["shadow"] = so.name
    del O["_walls"]
    return PM.card(name, O, roles, lay, objects)
