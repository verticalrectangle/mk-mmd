"""paper_great_wave: a great wave of cut paper in the manner of the old woodcuts, layered flats that rise out of the sea
and curl over (the drawings, the motion and the card are mkmmd/core/paper_great_wave.py, the meshes
paper_great_wave_parts.py beside it).

    [[prop]]
    name = "great"
    card = "library:paper_great_wave"
    at = [-60.0, 4.0, 0.0]
    slots = { rise = [[23.27, -4.0], [27.6, 0.0]], curl = [[27.6, -170.0], [28.4, -20.0], [28.73, -20.0],
              [29.06, 140.0]], step = 12, step_from = 23.2666 }

The wave stands facing -Y in its x-z plane, `width` wide (11 m), its crest `height` over the water (4.6 m) at its peak
`peak` x the width right of its middle (0.18). Its crest line climbs from the left edge to the peak as a line on a
chart climbs (straight steps up with a few dips: the card's `wave.chart`), then hooks over to the right into a lip
with the hollow under it and runs down the wave's face to the water. On the body: four bands echoing the crest line
and two following the hollow (`band`, `band2`), a fringe of foam claws along the crest's upper part and the lip
(`claw`; `fringe`, 0.1 to 1, thins the crest's band and fingers so the lip's claws are what reads), foam drops
flung over the lip. The curl is a second sheet `lip_width` wide (7 m) and `reach` long (8 m)
hinged along X just under the peak, its far edge clawed on both faces, its front `body` and its back the hollow's
`inside`: `curl` (keys [[t, degrees], ...], eased between, held outside; -170 by default: folded back down behind the
body, out of sight) turns it about the hinge, 0 standing straight up out of the crest, positive over toward the front
(-Y): long enough to come down over a camera in front of the wave; folded back further than -100 it is put away
(hidden: the body's low right side would show it). With `reach2` (0: none) the lip's far edge is straight and a
second panel, its tip, `reach2` long and clawed, is hinged on it: `curl2` (keys, degrees, 0 by default) folds the tip
on the lip the same way, so the curl can come down over a camera as a ceiling overhead and a curtain falling in front
of it (one flat panel through a lens leaves half the picture open). `rise` (keys [[t, z], ...]) lifts the whole wave
out of the water (its foot reaches 1.5 m under it). Motion is held on `step` poses a second from `step_from`.
Roles: mkmmd.core.paper_great_wave.ROLES.

Objects `<name>_wave` (an empty, the risen wave), under it `<name>_body` (the body, its bands, claws and drops) and
`<name>_lip` (the curl, its origin on the hinge) with `<name>_tip` under it (with `reach2`). `lean` (keys
[[t, degrees]]) leans the whole wave about X at its foot toward the front (-Y); `facing` -1 draws it curling toward
-X (mirrored). The curl's panels are one flat colour each side (`lip` front, `inside` back: give them a key colour
and footage burns through what comes over the lens) between white claws (`claw`); materials `<name>_<role>`. Flat card: tagged `mk_form_exempt`."""
import bpy
import numpy as np

from ....core import paper_great_wave as GW
from ....core import paper_theatre as PT
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import paper_theatre_parts as P
from . import paper_great_wave_parts as GWP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "flat card: a paper wave (its flats, bands, claws and drops)"


@register("paper_great_wave")
def paper_great_wave(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = GW.options(slots)
    roles = SK.roles(slots, GW.ROLES, "paper_great_wave")
    col = {k: SK.rgb(v, slots, f"paper_great_wave: {k}") for k, v in roles.items()}
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    if O["step"] > fps:
        raise ValueError(f"paper_great_wave: step = {O['step']:g} poses a second is more than the scene's {fps:g} "
                         "frames")
    mats = {k: MT.paper(f"{name}_{k}", col[k], tuple(min(1.0, 1.1 * v + 0.03) for v in col[k])) for k in GW.MATS}

    def mat_of(i):
        return mats[GW.MATS[i]]

    ob = GW.objects(name)
    SH.purge(ob["wave"])
    wave = bpy.data.objects.new(ob["wave"], None)
    wave.empty_display_size = 0.5
    coll.objects.link(wave)
    wave.parent = root
    seed = P.seed_of("paper_great_wave", O["seed"])
    body = SH.mesh_object(ob["body"], GWP.facing(GWP.body(O, seed), O["facing"]), coll, wave, mat_of)
    SH.exempt(body, FLAT)
    hx, hz = GW.lip_hinge(O)
    hx *= O["facing"]
    lip = SH.mesh_object(ob["lip"], GWP.facing(GWP.lip(O, seed + 100, 0), O["facing"]), coll, wave, mat_of,
                         loc=(hx, GW.CARD, hz))
    lip.rotation_mode = "XYZ"
    SH.exempt(lip, FLAT)
    tip = None
    if O["reach2"] > 0.0:
        tip = SH.mesh_object(ob["tip"], GWP.facing(GWP.lip(O, seed + 200, 1), O["facing"]), coll, lip, mat_of,
                             loc=(0.0, 0.0, O["reach"]))
        tip.rotation_mode = "XYZ"
        SH.exempt(tip, FLAT)
    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    m = GW.motion(O, np.asarray(times))
    wave.rotation_mode = "XYZ"
    set_fcurve(wave, "location", 2, keys, m["rise"], interp=interp)
    set_fcurve(wave, "rotation_euler", 0, keys, m["lean"], interp=interp)
    set_fcurve(lip, "rotation_euler", 0, keys, m["curl"], interp=interp)
    set_fcurve(lip, "hide_render", 0, keys, m["away"], interp="CONSTANT")
    if tip is not None:
        set_fcurve(tip, "rotation_euler", 0, keys, m["curl2"], interp=interp)
        set_fcurve(tip, "hide_render", 0, keys, m["away"], interp="CONSTANT")
    return GW.card(name, O, roles)
