"""paper_room: a room box of card whose walls and ceiling come off panel by panel on their times (the layout, the
drawings, the motion and the card are mkmmd/core/paper_room.py, the meshes paper_room_parts.py beside it).

    [[prop]]
    name = "room"
    card = "library:paper_room"
    slots = { off = { front = [{ t = 0.5833, tear = true }, { t = 1.4166, tear = true }], left = [3.6666, 4.2166, 4.5],
                      ceiling = [19.4166, 21.3333] },
              glow = { at = [-1.0, 1.55, 0.85] }, sky = true, house = { at = [-5.0, 60.0] }, step = 12, step_from = 0.0 }

The root is the floor's middle (z = 0); the room runs x from -width/2 to width/2 (2.6 m), y from `front` (-1.2) to
`front` + `depth` (3.0), `height` (2.5) high, the lens on the -Y side. Walls are named as one sees them standing inside
facing the front wall: `left` is the +X wall, `right` the -X wall; each wall's panels are numbered left to right as
one sees them from inside facing it. `panels` ({front = 2, left = 3, back = 5, right = 4}, whole numbers 1 to 12: the
back an odd number from 3, its middle panel the window), `off` ({wall: [entry per panel]}, `ceiling` two entries,
`ceiling[0]` the flap on the left wall; an entry is nothing (it stays), a clip second, or {t, tear, crack, sweep,
across}: the panel's first pose of motion is the step of the `step` grid that holds `t` (the paper theatre's `held`: a
time written to four decimals counts as the step it truncates or rounds to), tipping outward on its lower edge with a
card's wobble (its own, by the panel's name), out of sight half a second after that step; `tear` (true or false, front
panels only) rips it about its outer edge, counted in steps: with `crack` (true) it parts by a crack ON its step and
is flung at the lens (turned, tipped and lifted toward it) the next, without at the lens ON its step; held there a
step, it sweeps on past the lens over `sweep` seconds (1/30) with a pose on every frame, and is gone; `across` (0.12
m) is how far its torn edge comes across the seam at the lens (where the lens stands from the seam); a flap swings up
and outward from its step and falls away), `dress` ({wall: [[item, ...] per
panel]} of `poster`, `photo`, `photos`, `hoop`, `shelf`, `lights`: cut-paper pictures, never a letter; nothing on the
window panel; an item that does not fit its panel is refused), `window` ({panel 0.68, opening [0.5, 0.75], sill
0.95, blind 0.42 (the share of the opening the blind covers from the top)}; never false), `peep` ({z 1.15, size
[0.5, 0.44], frame 0.015 (its pale frame's width), rings (none, or [inner, outer]: how far two bands of the lamp's
light, `halo` then the dimmer `halo2`, reach beyond its frame on the outside, hugging it)}: the front wall's small
window, its middle on the two panels' seam; false:
none), `seat` ([0, 0.2, 0.5]: an anchor only), `glow` ({at, radius 0.95, on}: a lamp's amber pool glued on the walls
round `at`, three rings; with `on` (a clip second) the pool is its own object on each panel, `<name>_pool_<panel>`,
out of sight until the step that holds `on` and with its panel; `tops` [[x0, y0, x1, y1, z], ...]: level
rectangles in the room's frame (a desk's top) the pool also lies on, `<name>_pool_top<k>`), `sky` ({distance 80, height 70, below 200, front true,
night true, box}: a backdrop card round
each open side, facing the box, in the flat key colour footage replaces, one before the front in `night`; with
`night` a plum card half a metre before each side's, hidden from its wall's first panel's step; the backdrops cast no
shadow; `box` {at (the room's own frame), half 2.4, gone}: three more key-coloured faces `<name>_box_left|back|right`,
each `half` out from `at` behind its wall, 2 half wide and 1.5 half tall about at's height (the faces of a box round a
seat, each a 90-degree 4:3 picture seen from it, meeting at the back corners), each shown from its wall's first panel's
step until `gone`; a panel whose face is nearer than it is tall tips only as
far as its face allows and sinks below the floor instead, gone as soon, and a night card `<name>_skirt` hangs
under the floor's front edge so it is never seen there), `house` ({at [-5,
60], height 3.4, window 2.0, open (none, or [[t, openness 0..1], ...]: its casement's two leaves swing outward,
eased between the keys), rings (the same bands beyond its window, clipped to its walls)}: a far cut-paper house facing -Y),
`seed` (1). Motion is held on `step` poses a second from `step_from`.

Objects `<name>_floor`, `<name>_<wall><k>` (a panel and what hangs on it, its origin the middle of its lower edge),
`<name>_ceiling0` / `1` (origin on the hinge), with `door` `<name>_<door name>` (its panel's child, origin on its
hinge; `door` {name, wall, panel, width, height, at, hinge, open, swing} or a list of them: each opening notched out of
its panel, the leaf swung
inward on `open` keys; roles `leaf`, `knob`), with `sky` `<name>_sky_left|back|right|top|front` and
`<name>_night_left|back|right|top`, with `house` `<name>_house`, `<name>_house_window` (the light inside) and
`<name>_house_leaf_L` / `_R` (origin on each hinge). Materials `<name>_<role>` (mkmmd.core.paper_room.ROLES). Anchors
`seat`, `sill`, `peep`, `wall_<wall>`, `<wall><k>`, `ceiling<k>`, `house_window`. Flat card: tagged
`mk_form_exempt`."""
import math

import bpy
import numpy as np

from ....core import paper_room as R
from ....core import paper_theatre as PT
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import paper_theatre_parts as P
from . import paper_room_parts as RP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "flat card: a paper room (card panels, glued paper pictures)"


def _mat(name, col):
    return MT.paper(name, col, tuple(min(1.0, 1.1 * v + 0.03) for v in col))


@register("paper_room")
def paper_room(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = R.options(slots)
    roles = SK.roles(slots, {**R.ROLES, **R.DOOR_ROLES} if O["doors"] else R.ROLES, "paper_room")
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    if O["step"] > fps:
        raise ValueError(f"paper_room: step = {O['step']:g} poses a second is more than the scene's {fps:g} frames")
    mats = [_mat(f"{name}_{k}", SK.rgb(roles[k], slots, f"paper_room: {k}"))
            for k in R.MATS + (tuple(R.DOOR_ROLES) if O["doors"] else ())]

    def mat_of(i):
        return mats[i]

    ob = R.objects(name, O)
    seed = P.seed_of("paper_room", O["seed"])

    def obj(key, mesh, loc=(0.0, 0.0, 0.0)):
        o = SH.mesh_object(ob[key], mesh, coll, root, mat_of, loc=loc)
        o.rotation_mode = "XYZ"
        SH.exempt(o, FLAT)
        o.display.show_shadows = R.casts_shadow(key)        # the backdrops never shade the room (the vector look's shadow)
        return o

    obj("floor", RP.floor(O, seed))
    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    times = np.asarray(times)
    pooled = {p["name"] for p in R.pool_panels(O)} if O["glow"] is not None and O["glow"]["on"] is not None else set()
    for p in R.panels(O):
        o = obj(p["name"], RP.panel(O, p, seed + 1000 + R.hash_name(p["name"])), loc=p["hinge"])
        o.rotation_euler = (0.0, 0.0, math.radians(p["yaw"]))
        if p["name"] in pooled:                             # the lamp's pool rides its panel, out of sight until `on`
            po = SH.mesh_object(ob[f"pool_{p['name']}"], RP.pool(O, p, seed + 1000 + R.hash_name(p["name"])), coll, o,
                                mat_of)
            SH.exempt(po, FLAT)
            po.display.show_shadows = False
            ph = R.pool_hidden(O, times)
            if p["off"] is not None:
                ph = np.maximum(ph, R.pose(O, p, times)[2])
            set_fcurve(po, "hide_render", 0, keys, ph, interp="CONSTANT")
        d = R.door_on(O, p)
        leaf = None
        if d is not None:                                   # the leaf rides its panel, swinging inward on its keys
            (x0, _z0), (x1, _z1) = R.door_opening(d)
            hinge_x, sd = (x1, 1.0) if d["hinge"] == "right" else (x0, -1.0)
            leaf = SH.mesh_object(ob[d["name"]], RP.door_leaf(d, seed + 2000 + R.hash_name(d["name"])), coll, o, mat_of,
                                  loc=(hinge_x, 0.0, 0.0))
            leaf.rotation_mode = "XYZ"
            SH.exempt(leaf, FLAT)
            if d["open"]:
                set_fcurve(leaf, "rotation_euler", 2, keys, sd * math.radians(d["swing"]) * R.door_openness(d, times),
                           interp=interp)
        if p["off"] is None:
            continue
        pk, pt = keys, times
        extra = R.tear_times(O, p, fps)
        if extra:                                           # its sweep past the lens: a pose on every frame
            fx = np.array([f0 + round(t * fps) - 0.5 for t in extra])
            keep = ~np.isin(pk, fx)
            pk = np.concatenate([pk[keep], fx])
            pt = np.concatenate([pt[keep], np.asarray(extra)])
            order = np.argsort(pk, kind="stable")
            pk, pt = pk[order], pt[order]
        loc, rot, hidden = R.pose(O, p, pt)
        for c in range(3):
            set_fcurve(o, "location", c, pk, loc[:, c], interp=interp)
            set_fcurve(o, "rotation_euler", c, pk, rot[:, c], interp=interp)
        set_fcurve(o, "hide_render", 0, pk, hidden, interp="CONSTANT")
        if leaf is not None:                                # out of sight with its panel
            set_fcurve(leaf, "hide_render", 0, pk, hidden, interp="CONSTANT")
    for f in R.flaps(O):
        o = obj(f["name"], RP.flap(O, f, seed + 3000 + f["k"]), loc=f["hinge"])
        if f["off"] is None:
            continue
        swing, drop, hidden = R.flap_motion(O, f, times)
        set_fcurve(o, "rotation_euler", 1, keys, f["side"] * np.radians(swing), interp=interp)
        set_fcurve(o, "location", 2, keys, f["hinge"][2] - drop, interp=interp)
        set_fcurve(o, "hide_render", 0, keys, hidden, interp="CONSTANT")
    if O["sky"] is not None:
        for side in ("left", "back", "right", "top") + (("front",) if O["sky"]["front"] else ()):
            obj(f"sky_{side}", RP.sky(O, side))
        for side in (R.BOX_SIDES if O["sky"]["box"] is not None else ()):
            o = obj(f"box_{side}", RP.sky_box(O, side))
            set_fcurve(o, "hide_render", 0, keys, R.box_hidden(O, side, times), interp="CONSTANT")
        if O["sky"]["box"] is not None:
            obj("skirt", RP.skirt(O))
        for side in (R.SIDES if O["sky"]["night"] else ()):
            o = obj(f"night_{side}", RP.sky(O, side, night=True))
            t = R.night_gone(O, side)
            if t is not None:
                set_fcurve(o, "hide_render", 0, keys, (times + 1e-6 >= R.start(O, t)).astype(float),
                           interp="CONSTANT")
    for k in range(len(O["glow"]["tops"]) if O["glow"] is not None else 0):   # the pool on a desk's top, from `on`
        o = obj(f"pool_top{k}", RP.pool_top(O, k, seed + 5000 + k))
        o.display.show_shadows = False
        set_fcurve(o, "hide_render", 0, keys, R.pool_hidden(O, times), interp="CONSTANT")
    if O["house"] is not None:
        obj("house", RP.house(O, seed + 4000))
        obj("house_window", RP.house_window(O, seed + 4001))
        hx, hy = O["house"]["at"]
        ww = 0.16 * O["house"]["height"]
        opened = R.house_openness(O, times)
        for side, s in (("L", 1.0), ("R", -1.0)):
            o = obj(f"house_leaf_{side}", RP.house_leaf(O, side, seed + 4010 + int(s > 0)),
                    loc=(hx - s * 0.5 * ww, hy, 0.0))
            if O["house"]["open"]:
                set_fcurve(o, "rotation_euler", 2, keys, -s * np.radians(R.LEAF_SWING) * opened, interp=interp)
    return R.card(name, O, roles)
