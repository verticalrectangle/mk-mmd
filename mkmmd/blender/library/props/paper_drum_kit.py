"""paper_drum_kit: a small toy drum kit of card and paper for the paper theatre (the layout, the pieces, the struck motion
and the card are mkmmd/core/paper_drum_kit.py; docs/design.md: Props), sized for a seated figure 1.4 to 1.5 m tall.

    [[prop]]
    name = "kit"
    card = "library:paper_drum_kit"
    at = [-1.05, 0.75, 0.0]
    yaw = 20
    slots = { kick = [0.23, 1.11], snare = [0.67], hat = [0.23, 0.45, 0.67], open = [[3.2, 3.5]], step = 12 }
    # [pose.<cast>] sit = "kit:seat"; her feet on the card's use.feet `pedals`

Objects (each `<name>_<part>`): `stool`, `seat`, `kick`, `kick_head` (the batter head: gives), `pedal` (the kick pedal's
card frame), `beater` (origin on its axle), `footboard` (origin on its heel's hinge), `snare` (the drum, origin on its
head's middle: it shivers) with `snare_head` under it (gives), `snare_stand`, `hat_stand`, `hat_bottom` with `hat_top`
under it (lifted when open, tipped when struck), `hat_pedal`, `hat_board`, `cymbal_stand`, `cymbal` (origin on its
pivot), `stick_L` and `stick_R` (origin on the grip, under the root: re-parent them to a hand), hidden colliders
`col_seat` (a cylinder) and `col_snare` (a box). The struck motion is keyed here on the step grid of the core's `grid`.
Card is flat on purpose: the flat pieces (the pedals, the footboards, the seat) are scissor-cut plates
(`mk_form_exempt`)."""
import bpy
import numpy as np

from ....core import paper_drum_kit as DK
from ....core import shell as CS
from ...keys import set_fcurve
from .. import shell as SH
from . import paper_cafe as CAFE
from . import register
from . import showkit as SK


def _pins(pins, mat):
    """The split pins (point, outward normal) of a part as one Mesh in its frame."""
    out = []
    head = DK.pin(mat)
    for p, n in pins:
        up = (0.0, 0.0, 1.0) if abs(float(np.asarray(n, float)[2])) < 0.9 else (0.0, 1.0, 0.0)
        out.append(CS.place(head, p, n, up))
    return out


@register("paper_drum_kit")
def paper_drum_kit(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = DK.options(slots)
    roles = SK.roles(slots, DK.ROLES, "paper_drum_kit")
    mats = CAFE._mats(name, roles, slots, "paper_drum_kit")
    order = DK.MATS
    parts = DK.parts()
    obj = {}
    for p in parts:
        mesh = CAFE._mesh(list(p.pieces) + _pins(p.pins, order.index("brad")), order)
        parent = root if p.parent is None else obj[p.parent]
        o = CAFE._object(f"{name}_{p.key}", mesh, coll, parent, mats, order, loc=p.loc)
        o.rotation_euler = p.rot
        if p.card:
            SH.exempt(o, CAFE.CARD)
        obj[p.key] = o
    lo, hi = DK.footprint(parts)
    sx, sy, top, sr, _spread = DK.STOOL
    seat = CAFE._collider(f"{name}_col_seat", CS.rounded_box((2 * sr, 2 * sr, 0.04), r=0.012), coll, root,
                          mats["stool"], loc=(sx, sy, top - 0.02))
    (nx, ny), (nz, nr, nd) = DK.snare_centre(), DK.SNARE[2:]
    box = CAFE._collider(f"{name}_col_snare", CS.rounded_box((2 * nr + 0.02, 2 * nr + 0.02, nd + 0.03), r=0.01), coll,
                         root, mats["snare_shell"], loc=(nx, ny, nz - 0.5 * nd))
    colliders = [{"type": "cylinder", "object": seat.name, "half_h": 0.02, "rnd": 0.012, "tag": name},
                 {"type": "box", "object": box.name, "rnd": 0.01, "tag": name}]
    moments = O["kick"] or O["snare"] or O["hat"] or O["cymbal"] or O["open"]
    if moments:
        sc = bpy.context.scene
        f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
        keys, times, interp = DK.grid(sc.frame_start, sc.frame_end, f0, fps, O)
        M = DK.motion(O, times, fps)
        if O["kick"]:
            set_fcurve(obj["beater"], "rotation_euler", 0, keys, M["beater"], interp=interp)
            set_fcurve(obj["footboard"], "rotation_euler", 0, keys, M["footboard"], interp=interp)
            set_fcurve(obj["kick_head"], "scale", 1, keys, M["kick_head"], interp=interp)
        if O["snare"]:
            set_fcurve(obj["snare_head"], "scale", 2, keys, M["snare_head"], interp=interp)
            set_fcurve(obj["snare"], "rotation_euler", 0, keys, M["snare_rx"], interp=interp)
            set_fcurve(obj["snare"], "rotation_euler", 1, keys, M["snare_ry"], interp=interp)
            set_fcurve(obj["snare"], "location", 2, keys, nz + M["snare_z"], interp=interp)
        if O["hat"] or O["open"]:
            set_fcurve(obj["hat_bottom"], "rotation_euler", 0, keys, -M["hat_tip"], interp=interp)
            z0 = obj["hat_top"].location[2]
            set_fcurve(obj["hat_top"], "location", 2, keys, z0 + M["hat_lift"], interp=interp)
            set_fcurve(obj["hat_top"], "rotation_euler", 0, keys, -M["hat_top_tip"], interp=interp)
            set_fcurve(obj["hat_board"], "rotation_euler", 0, keys, M["hat_board"], interp=interp)
        if O["cymbal"]:
            set_fcurve(obj["cymbal"], "rotation_euler", 0, keys, M["cymbal"], interp=interp)
    return DK.card(name, roles, O, colliders, hi - lo)
