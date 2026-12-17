"""paper_cowboy_hat, backpack, school_desk, spiral_notebook, pencil, paper_ball and closet_interior: everyday props
(the pieces, the motions and the cards are mkmmd/core/everyday_props.py; docs/design.md: Props).

    [[prop]]
    name = "hat"
    card = "library:paper_cowboy_hat"
    attach = "<cast>:head"
    attach_rot = [-90, 0, 0]                      # stands it on a head bone (+Y up); tilt it back by a few more
    slots = { on = 13.0, holes = [[0.07, -0.035, 0.036, 0.026], [-0.075, -0.02, 0.036, 0.024]], step = 12 }

    [[prop]]
    name = "bag_floor"
    card = "library:backpack"
    at = [0.4, -0.3, 0.0]
    slots = { drop = [12.2, 0.8], straps = "loose", step = 12 }

    [[prop]]
    name = "ball_1"
    card = "library:paper_ball"
    slots = { throw = { t = 0.0833, from = [1.2, -0.6, 1.8], to = [0.1, 0.0, 1.3], bounce = [0.6, -0.4, 0.9] }, step = 12 }

Objects: the hat `<name>_hat`; the backpack `<name>_bag` under the empty `<name>_body` (the drop: its location and
rotation about X); the desk `<name>_desk`; the notebook `<name>_book` and, with `key = true`, `<name>_page_key` (the
right page's card, flat, in the `key` colour); the pencil `<name>_pencil`; the ball `<name>_ball` (its throw on its
location and rotation); the closet `<name>_walls` (flat panels), `<name>_closet` (shelf, rods, coats) and `<name>_door` (origin on the hinge, opening on rotation z).
Card and paper are flat on purpose (`mk_form_exempt`); the turned and bent pieces are forms."""

import bpy
import numpy as np

from ....core import everyday_props as EP
from ....core import paper_theatre as PT
from ...keys import set_fcurve
from .. import shell as SH
from . import register
from . import showkit as SK
from .paper_office import _empty, _key_shown, _mats, _object

FLAT = "card and paper"


def _times(o):
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    return PT.key_times(sc.frame_start, sc.frame_end, f0, fps, o["step"], o["step_from"])


def _shown_keys(objs, o, extra=None):
    if o["on"] is None and o["off"] is None and extra is None:
        return
    keys, times, _interp = _times(o)
    vis = EP.shown(o, times) if extra is None else extra(times)
    for ob in objs:
        _key_shown(ob, keys, vis)


def _setup(name, slots, roles, kind):
    slots = dict(slots or {})
    r = SK.roles(slots, roles, kind)
    return slots, r, _mats(name, r, slots, kind)


@register("paper_cowboy_hat")
def paper_cowboy_hat(name, coll, root, slots=None):
    crown = {"crown": EP.HAT_ROLES["card"]} if "crown" in (slots or {}) else {}
    slots, roles, mats = _setup(name, slots, {**EP.HAT_ROLES, **crown}, "paper_cowboy_hat")
    o = EP.hat_options(slots)
    hat = _object(f"{name}_hat", EP.hat_meshes(o), coll, root, mats, EP.hat_mats(o))
    SH.exempt(hat, FLAT + ": a hat folded of card")
    _shown_keys([hat], o)
    return EP.hat_card(name, o, roles)


@register("backpack")
def backpack(name, coll, root, slots=None):
    slots, roles, mats = _setup(name, slots, EP.BAG_ROLES, "backpack")
    o = EP.bag_options(slots)
    body = _empty(f"{name}_body", coll, root)
    bag = _object(f"{name}_bag", EP.bag_meshes(o), coll, body, mats, EP.BAG_MATS)
    objs = [bag]
    if o["path"] is not None:                      # fitted straps (`strap_path`): their own object
        objs.append(_object(f"{name}_straps", EP.bag_strap_meshes(o), coll, body, mats, EP.BAG_MATS))
    if o["drop"] is not None:
        keys, times, interp = _times(o)
        loc, rx, _vis = EP.bag_motion(o, times)
        body.rotation_mode = "XYZ"
        for i in range(3):
            set_fcurve(body, "location", i, keys, loc[:, i], interp=interp)
        set_fcurve(body, "rotation_euler", 0, keys, np.radians(rx), interp=interp)
        _shown_keys(objs, o, lambda t: EP.bag_motion(o, t)[2])
    else:
        _shown_keys(objs, o)
    return EP.bag_card(name, o, roles)


@register("school_desk")
def school_desk(name, coll, root, slots=None):
    slots, roles, mats = _setup(name, slots, EP.DESK_ROLES, "school_desk")
    _object(f"{name}_desk", EP.desk_meshes(), coll, root, mats, EP.DESK_MATS)
    return EP.desk_card(name, roles)


@register("spiral_notebook")
def spiral_notebook(name, coll, root, slots=None):
    slots, roles, mats = _setup(name, slots, EP.BOOK_ROLES, "spiral_notebook")
    o = EP.common_options(slots, "spiral_notebook")
    key = bool(slots.get("keyed", False))
    parts = EP.book_meshes(key)
    objs = [SH.exempt(_object(f"{name}_book", parts["book"], coll, root, mats, EP.BOOK_MATS), FLAT + ": a notebook")]
    if key:
        objs.append(SH.exempt(_object(f"{name}_page_key", parts["key"], coll, root, mats, EP.BOOK_MATS),
                              FLAT + ": a page a picture is keyed into"))
    _shown_keys(objs, o)
    return EP.book_card(name, key, roles)


@register("pencil")
def pencil(name, coll, root, slots=None):
    slots, roles, mats = _setup(name, slots, EP.PENCIL_ROLES, "pencil")
    o = EP.common_options(slots, "pencil")
    ob = _object(f"{name}_pencil", EP.pencil_meshes(), coll, root, mats, EP.PENCIL_MATS)
    _shown_keys([ob], o)
    return EP.pencil_card(name, roles)


@register("paper_ball")
def paper_ball(name, coll, root, slots=None):
    slots, roles, mats = _setup(name, slots, EP.BALL_ROLES, "paper_ball")
    o = EP.ball_options(slots)
    ob = _object(f"{name}_ball", EP.ball_meshes(o), coll, root, mats, EP.BALL_MATS)
    SH.exempt(ob, FLAT + ": a crumpled sheet")
    if o["throw"] is not None:
        keys, times, interp = _times(o)
        pos, rot, _vis = EP.ball_motion(o, times)
        for i in range(3):
            set_fcurve(ob, "location", i, keys, pos[:, i], interp=interp)
            set_fcurve(ob, "rotation_euler", i, keys, rot[:, i], interp=interp)
        _shown_keys([ob], o, lambda t: EP.ball_motion(o, t)[2])
    else:
        _shown_keys([ob], o)
    return EP.ball_card(name, o, roles)


@register("closet_interior")
def closet_interior(name, coll, root, slots=None):
    slots, roles, mats = _setup(name, slots, EP.CLOSET_ROLES, "closet_interior")
    o = EP.closet_options(slots)
    parts = EP.closet_meshes(o)
    walls = SH.exempt(_object(f"{name}_walls", parts["walls"], coll, root, mats, EP.CLOSET_MATS),
                      "the walls of a room seen from inside")
    room = _object(f"{name}_closet", parts["room"], coll, root, mats, EP.CLOSET_MATS)
    door = _object(f"{name}_door", parts["door"], coll, root, mats, EP.CLOSET_MATS, loc=EP.closet_hinge())
    if o["open"] is not None:
        keys, times, interp = _times(o)
        set_fcurve(door, "rotation_euler", 2, keys, np.radians(EP.door_angle(o, times)), interp=interp)
    _shown_keys([walls, room, door], o)
    return EP.closet_card(name, o, roles)
