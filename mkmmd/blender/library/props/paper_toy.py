"""paper_toy_theatre, paper_speech_balloon and paper_coffee_cup: the things on a café table, of card and paper (their
numbers, motion and cards are mkmmd/core/paper_toy.py, paper_balloon.py and paper_cup.py, their meshes
paper_toy_parts.py; docs/design.md: Props), sized round a seated figure 1.5 m tall. Each keys its own motion on its
step grid (`step`, `step_from`, `on`: give them her [[stepped]] window's, so they change pose on her frames).

    [[prop]]
    name = "toy"
    card = "library:paper_toy_theatre"
    at = [0.0, -0.29, 0.66]                      # on the table, its opening toward the lens
    scale = 0.70
    slots = { lift = [[7.5, 0.0], [8.1, 0.04]], tilt = [[8.52, 0], [8.69, 10], [8.95, 0]], step = 12, step_from = 0.0 }

    [[prop]]
    name = "say"
    card = "library:paper_speech_balloon"
    at = [-0.30, -0.25, 1.22]                    # where it rests
    slots = { swing = { on = 0.73, out = 3.5 }, tail = [-1.0, -0.35], step = 12 }

    [[prop]]
    name = "cup"
    card = "library:paper_coffee_cup"
    at = [-0.24, -0.36, 0.66]                    # its place on the table
    slots = { hold = [[0.0, 3.73]], held = [0.24, 0.12, 0.42], leap = 0.03, step = 12 }

The theatre: `<name>_box` (the front with its opening, the sides, the roof with its slot, the back, the base),
`<name>_decor` (the gilt band, the pillars' panels, the medallion), `<name>_valance`, `<name>_curtain_L` (+X) and
`<name>_curtain_R`, `<name>_cross` (keyed), `<name>_thread_<head|back|L|R>` (each from its knot down through the slot,
keyed), the empties `<name>_hand_L`, `<name>_hand_R` (riding the cross), a hidden collider `<name>_col`. The balloon:
`<name>_balloon`
(keyed), its drawings `<name>_scribble<k>` (one shown at a time), the empty `<name>_top`, `<name>_thread`. The cup:
`<name>_cup` (keyed while held or jolted), `<name>_drop1` .. `3` (children of the cup). Flat card and paper are form
exempt."""
import bpy
import numpy as np

from ....core import paper_balloon as PB
from ....core import paper_cup as PU
from ....core import paper_token as PK
from ....core import paper_toy as PY
from ....core import shell as CS
from ...keys import set_fcurve
from .. import mesh as LM
from .. import shell as SH
from . import paper_toy_parts as P
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "card and paper: a toy on a café table"


def _paper(name, spec, slots, what):
    c = SK.rgb(spec, slots, what)
    return MT.paper(name, c, tuple(min(1.0, 1.1 * v + 0.02) for v in c))


def _mats(name, roles, slots, kind, order):
    return [_paper(f"{name}_{role}", roles[role], slots, f"{kind}: {role}") for role in order]


def _obj(name, mesh, coll, parent, mats, loc=(0.0, 0.0, 0.0)):
    o = SH.mesh_object(name, mesh, coll, parent, lambda i: mats[i], loc=loc)
    o.rotation_mode = "XYZ"
    return o


def _empty(name, coll, parent, loc=(0.0, 0.0, 0.0), size=0.01):
    SH.purge(name)
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = size
    coll.objects.link(o)
    o.parent = parent
    o.location = loc
    o.rotation_mode = "XYZ"
    return o


def _grid(o):
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    return PY.Grid(sc.frame_start, sc.frame_end, f0, fps, o["step"], o["step_from"], o["on"])


def _key(o, path, grid, values, index=None):
    """Keys on the grid: values (n,) on one index, or (n, k) on indices 0..k-1; a channel that never changes is set."""
    V = np.asarray(values, float)
    cols = [(index, V)] if V.ndim == 1 else list(enumerate(V.T))
    for i, v in cols:
        if np.ptp(v) < 1e-9:
            getattr(o, path)[i] = float(v[0])
        else:
            set_fcurve(o, path, i, grid.keys, v, interp=grid.interp)


def _key_shown(o, keys, shown):
    """hide_render and hide_viewport keyed CONSTANT where `shown` (per key) changes, and on the first key."""
    shown = np.asarray(shown, bool)
    for attr in ("hide_render", "hide_viewport"):
        setattr(o, attr, not bool(shown[0]))
    if shown.all() or not shown.any():
        return
    ch = np.concatenate([[True], shown[1:] != shown[:-1]])
    for attr in ("hide_render", "hide_viewport"):
        set_fcurve(o, attr, 0, np.asarray(keys, float)[ch], (~shown[ch]).astype(float), interp="CONSTANT")


@register("paper_toy_theatre")
def paper_toy_theatre(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PY.theatre_options(slots)
    lay = PY.layout(O)
    roles = SK.roles(slots, PY.ROLES, "paper_toy_theatre")
    mats = _mats(name, roles, slots, "paper_toy_theatre", PY.MATS)
    seed = O["seed"]
    SH.exempt(_obj(f"{name}_box", P.box_meshes(seed, lay), coll, root, mats), FLAT)
    SH.exempt(_obj(f"{name}_decor", P.decor_meshes(seed, lay), coll, root, mats), FLAT)
    SH.exempt(_obj(f"{name}_valance", P.valance_meshes(seed, lay), coll, root, mats), FLAT)
    for side, tag in ((1, "L"), (-1, "R")):
        SH.exempt(_obj(f"{name}_curtain_{tag}", P.curtain_mesh(side, seed + side, lay), coll, root, mats), FLAT)
    cross = SH.exempt(_obj(f"{name}_cross", P.cross_mesh(), coll, root, mats, loc=tuple(PY.rest_point())),
                      "flat stirrers: a toy's control")
    grid = _grid(O)
    t = grid.times
    loc, turn = PY.cross_motion(O, grid, t)
    _key(cross, "location", grid, loc)
    _key(cross, "rotation_euler", grid, turn, index=1)
    thread = PY.MATS.index("thread")
    names = {"cross": cross.name, "threads": {}}
    for k, off in PY.HOLDS.items():                       # her hands' places, riding the cross
        names[k] = _empty(f"{name}_{k}", coll, cross, off).name
    for k, (eul, length, knot) in PY.threads(O, grid, t).items():
        th = _obj(f"{name}_thread_{k}", P.thread_mesh(O["thread_r"], thread), coll, root, mats)
        _key(th, "location", grid, knot)
        _key(th, "rotation_euler", grid, eul)
        _key(th, "scale", grid, length, index=2)
        names["threads"][k] = th.name
    w, d, h = lay["width"], PY.SIZE[1], PY.SIZE[2]
    col = SH.mesh_object(f"{name}_col", CS.rounded_box((w, d, h), center=(0.0, 0.0, 0.5 * h), r=0.006), coll, root,
                         lambda i: mats[0])
    LM.as_collider(col)
    SH.exempt(col, "a collider: never rendered")
    colliders = [{"type": "box", "object": col.name, "rnd": 0.006, "tag": name}]
    return PY.card(name, O, roles, names, colliders)


@register("paper_speech_balloon")
def paper_speech_balloon(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PB.options(slots)
    roles = SK.roles(slots, PB.ROLES, "paper_speech_balloon")
    mats = _mats(name, roles, slots, "paper_speech_balloon", PB.MATS)
    seed = O["seed"]
    balloon = SH.exempt(_obj(f"{name}_balloon", P.balloon_meshes(O, seed), coll, root, mats), FLAT)
    ink = PB.MATS.index("ink")
    drawings = [SH.exempt(_obj(f"{name}_scribble{k}", P.scribble_mesh(O, k, ink), coll, balloon, mats),
                          "ink on the balloon's face") for k in range(O["variants"])]
    top = _empty(f"{name}_top", coll, balloon, (0.0, 0.0, 0.5 * PB.height(O)))
    thread = _obj(f"{name}_thread", P.thread_mesh(O["thread_r"], PB.MATS.index("thread")), coll, root, mats)
    grid = _grid(O)
    t = grid.times
    mid, eul, end, thread_on = PB.motion(O, grid, t)
    shown = PB.shown(O, grid, t)
    _key(balloon, "location", grid, mid)
    _key(balloon, "rotation_euler", grid, eul)
    _key_shown(balloon, grid.keys, shown)
    eul_t, length = PY.aim(end, np.array([[0.0, 0.0, 0.5 * PB.height(O) + O["high"]]]))
    _key(thread, "location", grid, end)
    _key(thread, "rotation_euler", grid, eul_t)
    _key(thread, "scale", grid, length, index=2)
    _key_shown(thread, grid.keys, thread_on)
    sc = bpy.context.scene
    frames = np.arange(sc.frame_start, sc.frame_end + 1, dtype=float)
    held = np.clip(np.searchsorted(grid.frames, frames, side="right") - 1, 0, len(grid.frames) - 1)
    on_f = shown[held]
    redraw, order = PB.scribble_frames(O, grid, sc.frame_start, sc.frame_end)
    which = np.asarray(order)[np.clip(np.searchsorted(redraw, frames, side="right") - 1, 0, len(order) - 1)]
    keys = frames - 0.5
    keys[0] = sc.frame_start - 0.5
    for k, dr in enumerate(drawings):
        _key_shown(dr, keys, on_f & (which == k))
    names = {"balloon": balloon.name, "top": top.name, "thread": thread.name,
             "scribbles": [d.name for d in drawings]}
    return PB.card(name, O, roles, names)


@register("paper_coffee_cup")
def paper_coffee_cup(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PU.options(slots)
    roles = SK.roles(slots, PU.ROLES, "paper_coffee_cup")
    mats = _mats(name, roles, slots, "paper_coffee_cup", PU.MATS)
    seed = O["seed"]
    cup = _obj(f"{name}_cup", P.cup_meshes(), coll, root, mats)
    grid = _grid(O)
    t = grid.times
    _key(cup, "location", grid, PU.place(O, grid, t))
    drop = PU.MATS.index("drop")
    names = {"cup": cup.name, "drops": []}
    for k, at in PU.anchor_points().items():               # her palms' places, the rim, the coffee: riding the cup
        names[k] = _empty(f"{name}_{k}", coll, cup, at).name
    for k, (on, p, turn, width) in enumerate(PU.drops(O, grid, t)):
        d = SH.exempt(_obj(f"{name}_drop{k + 1}", P.drop_mesh(drop, seed + 7 * k), coll, cup, mats), FLAT)
        _key(d, "location", grid, p)
        _key(d, "rotation_euler", grid, turn, index=1)
        _key(d, "scale", grid, width, index=0)
        _key_shown(d, grid.keys, on)
        names["drops"].append(d.name)
    return PU.card(name, O, roles, names)


@register("paper_token")
def paper_token(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PK.options(slots)
    roles = SK.roles(slots, PK.ROLES, "paper_token")
    mats = _mats(name, roles, slots, "paper_token", PK.MATS)
    tok = SH.exempt(_obj(f"{name}_token", P.token_meshes(O, O["seed"]), coll, root, mats), FLAT)
    names = {"token": tok.name, "pinch": _empty(f"{name}_pinch", coll, tok).name}
    for k, at in PK.WRISTS.items():
        names[k] = _empty(f"{name}_{k}", coll, tok, at).name
    grid = _grid(O)
    _key(tok, "location", grid, PK.place(O, grid, grid.times))
    _key_shown(tok, grid.keys, PK.shown(O, grid, grid.times))
    return PK.card(name, O, roles, names)
