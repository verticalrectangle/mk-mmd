"""cassette_multitrack: a small cassette multitrack recorder whose spools turn behind the cassette well's window, a
needle meter with no marks, plain knobs and faders, one record light (the layout and the motion are
mkmmd/core/cassette_multitrack.py, the meshes cassette_multitrack_parts.py beside it).

    [[prop]]
    name = "tape"
    card = "library:cassette_multitrack"
    slots = { spin = [[0.0, 25.5]], rec = true, rate = 0.7, step = 12, step_from = 0.0 }

Origin the middle of its underside, front toward -Y, 0.32 x 0.24 m, its deck 0.058 m up. `spin` (true, false or
[[from, to], ...]: the spools turn at `rate` turns a second, the needle trembling near the middle; outside, they hold
and the needle drops to rest), `rec` (the same: the record light lit), `faders` (four levels 0..1). Held on `step`
poses a second from `step_from`. Objects `<name>_body`, `<name>_caps`, `<name>_spool_L` / `_R`, `<name>_needle`,
`<name>_light` (lit) and `<name>_light_off`. Anchors and look points `light`, `spools`, `meter`. Roles
mkmmd.core.cassette_multitrack.ROLES (`light` the record light's red)."""
import math

import bpy
import numpy as np

from ....core import cassette_multitrack as C
from ....core import paper_theatre as PT
from ...keys import set_fcurve
from .. import shell as SH
from . import cassette_multitrack_parts as CP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK


@register("cassette_multitrack")
def cassette_multitrack(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = C.options(slots)
    roles = SK.roles(slots, C.ROLES, "cassette_multitrack")
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    mats = []
    for k in C.MATS:
        col = SK.rgb(roles[k], slots, f"cassette_multitrack: {k}")
        mats.append(MT.paper(f"{name}_{k}", col, tuple(min(1.0, 1.1 * v + 0.03) for v in col)))

    def obj(nm, mesh, loc=(0.0, 0.0, 0.0)):
        o = SH.mesh_object(f"{name}_{nm}", mesh, coll, root, lambda i: mats[i], loc=loc)
        o.rotation_mode = "XYZ"
        return o

    h = C.SIZE[2]
    obj("body", CP.body())
    obj("caps", CP.caps(O))
    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    times = np.asarray(times)
    turn = C.spun(O, times)
    for side, (x, y) in zip(("L", "R"), C.SPOOLS):
        o = obj(f"spool_{side}", CP.spool(side == "L"), loc=(x, y, C.SPOOL_Z))
        set_fcurve(o, "rotation_euler", 2, keys, turn, interp=interp)
    mx, my = C.METER
    o = obj("needle", CP.needle_mesh(), loc=(mx, my - 0.016, h + 0.0135))
    set_fcurve(o, "rotation_euler", 2, keys, 0.75 + C.needle(O, times), interp=interp)
    on = C.lit(O, times)
    lx, ly = C.LIGHT
    o = obj("light", CP.light(True), loc=(lx, ly, h))
    set_fcurve(o, "hide_render", 0, keys, 1.0 - on, interp="CONSTANT")
    o = obj("light_off", CP.light(False), loc=(lx, ly, h - 0.0005))
    set_fcurve(o, "hide_render", 0, keys, on, interp="CONSTANT")
    return C.card(name, O, roles)
