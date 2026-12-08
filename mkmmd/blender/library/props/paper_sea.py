"""paper_sea: a sea of cut paper worked as a toy theatre's wave machine (the layout, the motion and the card are
mkmmd/core/paper_sea.py, the meshes paper_sea_parts.py beside it).

    [[prop]]
    name = "sea"
    card = "library:paper_sea"
    at = [-60.0, 0.0, 0.0]
    slots = { rows = 7, level = [[20.33, -1.4], [21.0, 0.0], [21.5, 0.0], [21.9, -1.2]], step = 12, step_from = 20.3333 }

Rows of card waves stand across the sea (along X) from `front` to `back` (y, metres), `rows` of them, the front one
`low` and the back one `high` (metres to the crests), each a long strip `width` wide plus what its slide needs, with a
scalloped top whose swells lean and hook over like breaking waves, `period` metres crest to crest ([front row's,
back row's]) and a strip of foam paper glued along its crest. Each row slides to and fro along X on its own crank
(`slide` of its period either way, once in `crank` seconds, [shortest, longest]), the neighbours against each other;
`lanes` ([[y0, y1], ...]) are kept clear of rows (a board floats in one). `level` (keys [[t, z], ...]: eased between,
held outside) cranks the rows up or down, row k `stagger` x k s after the front row: a tide rising out of the stage, or
the rows sinking out of sight under the floor for a camera straight above; `water` (keys; default the level's) moves
the floor. Under the rows lies the water's floor (`floor_size` [w, d]) and behind them hangs the back cloth (`backdrop = {y, z, size}`),
each one flat colour (`floor` and `cloth`: the key blue #0099CD by default, so a frame effect's `key` can burn footage
through them; give them flat tones in the vector look, not the set's paper). Motion is held on the set's grid: `step`
poses a second from `step_from` (0: every frame). `seed` draws the rows. Roles: mkmmd.core.paper_sea.ROLES.

Objects `<name>_row<k>` (front to back; each its card and its foam strip, materials `<name>_<role>`),
`<name>_floor`, `<name>_cloth`. Flat card: everything is tagged `mk_form_exempt`."""
import bpy
import numpy as np

from ....core import paper_sea as PS
from ....core import paper_theatre as PT
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import nightkit as NK
from ..sets import paper_theatre_parts as P
from . import paper_sea_parts as PSP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "flat card: a paper sea (rows of card waves, a floor and a back cloth)"


def _plain(name, c):
    m, nb = NK.new_material(name)
    nb.output(nb.principled((*c, 1.0), rough=0.9, spec=0.1))
    m.diffuse_color = (*c, 1.0)
    return m


@register("paper_sea")
def paper_sea(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PS.options(slots)
    roles = SK.roles(slots, PS.ROLES, "paper_sea")
    col = {k: SK.rgb(v, slots, f"paper_sea: {k}") for k, v in roles.items()}
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    if O["step"] > fps:
        raise ValueError(f"paper_sea: step = {O['step']:g} poses a second is more than the scene's {fps:g} frames")
    mats = {}
    for key in PS.MATS:
        c = col[key]
        if key in ("cloth", "floor"):
            mats[key] = _plain(f"{name}_{key}", c)
        else:
            mats[key] = MT.paper(f"{name}_{key}", c, tuple(min(1.0, 1.1 * v + 0.03) for v in c))

    def mat_of(i):
        return mats[PS.MATS[i]]

    R = PS.rows(O)
    ob = PS.objects(name, O)
    objs = {}
    for k, r in enumerate(R):
        o = SH.mesh_object(ob[r["name"]], PSP.row(r, P.seed_of("paper_sea", O["seed"], k)), coll, root, mat_of,
                           loc=(0.0, r["y"], 0.0))
        SH.exempt(o, FLAT)
        objs[r["name"]] = o
    fw, fd = O["floor"]["size"]
    floor = SH.mesh_object(ob["floor"], PSP.sheet(fw, fd, PS.MI["floor"], up=True), coll, root, mat_of)
    SH.exempt(floor, FLAT)
    cw, ch = O["cloth"]["size"]
    cloth = SH.mesh_object(ob["cloth"], PSP.sheet(cw, ch, PS.MI["cloth"]), coll, root, mat_of,
                           loc=(0.0, O["cloth"]["y"], O["cloth"]["z"] + 0.5 * ch))
    SH.exempt(cloth, FLAT)
    if PS.moving(O):
        keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
        m = PS.motion(O, R, np.asarray(times))
        for r in R:
            x, z = m[r["name"]]
            set_fcurve(objs[r["name"]], "location", 0, keys, x, interp=interp)
            if O["level"]:
                set_fcurve(objs[r["name"]], "location", 2, keys, z, interp=interp)
        if O["water"]:
            set_fcurve(floor, "location", 2, keys, m["floor"], interp=interp)
    return PS.card(name, O, roles, R)
