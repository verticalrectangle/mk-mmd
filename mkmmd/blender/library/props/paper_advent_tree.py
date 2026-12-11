"""paper_advent_tree: a tree-shaped advent calendar of cut paper, six doors that burst open on their times with a figure
behind each, a garland whose bulbs light one by one, fairy lights, and a gold star a hand sets on the tip; opt-in, the
night round it (the drawings, the motion and the card are mkmmd/core/paper_advent_tree.py, the meshes
paper_advent_tree_parts.py beside it).

    [[prop]]
    name = "tree"
    card = "library:paper_advent_tree"
    slots = { doors = [{ eyes = 1.33, open = 0.0 }, { eyes = 1.3, open = 1.1833 }, {}, {}, {}, {}],
              bulbs = [[4.2166, "love"], [4.7333, "pine"]], lights = 1.1833, star = { t = 26.1833 },
              night = true, step = 12, step_from = 0.0 }

The tree stands facing -Y, its foot's middle at the root on the ground, the bottom tier's card front at y = 0: three
tiers (`height` 3.8 m to the tip, `width` 2.4 m at the foot), each `depth` (0.72, at least 0.3) further back. `doors`:
six tables, top, middle left, middle right, bottom left, bottom middle, bottom right as seen from the front: `eyes`
(how high the eyes of who stands behind it are over her feet, 1.33 m: her shelf is set so they are 3 cm under the
window's middle; a window too low for them is refused), `open` (clip second; absent: shut), `ease` (0: it bursts open,
a step before `open` and nine tenths open ON it, past and back on its hinge; seconds: it eases open over them),
`strain` (seconds it rattles in its latch before), `swing` (100 degrees), `hinge` ("L"/"R", the outer side),
`picture` (bell, holly, heart, star, bauble, flake), `at` ([x, z] its window's middle), `size` ([w, h], 0.44 x 0.46).
The garland's bulbs (21 with the default windows: every place along it not over a window) top first: `bulbs`
[[t, colour], ...] (each lights ON its time and stays lit), `lights` (a clip second, or [bottom, middle, top]: the fairy lights along
the tiers' edges come on, a tier at a time), `light_colors`, `flicker` ([from, to]: the lit bulbs' glows flicker), `flash` ([{t, rows, hold = 0.3333}]: the bulbs of those garland
rows, 0 top .. 3 under the bottom windows, flash lit for `hold` s from the step that holds `t`; default none), `star` (a clip second or {t, drop =
0.5, fall = 1.5}: carried down `fall` m over `drop` s onto the socket ON `t`), `star_size` (0.6), `night` (true or
{width, height, back, front, stars, flakes, moon, seed}). Motion is held on `step` poses a second from `step_from`.
Roles: mkmmd.core.paper_advent_tree.ROLES (`door` on the top, middle right, bottom middle and right doors, `door2` on
the left column's).

Objects `<name>_tiers` (the card, its snow, the frames, the trunk, the bank, the socket), `<name>_walls` (the
windows' back walls), `<name>_lids` (their lids), `<name>_shelves` (none when every figure stands on the ground),
`<name>_door_<door>` (on its hinge), `<name>_garland` (the cord, the bulbs not lit), `<name>_bulb<k>` and
`<name>_glow<k>` (lit), `<name>_lights0` .. `2` (each tier's fairy lights lit), `<name>_star`; with `night` `<name>_night` and `<name>_flake<k>` with
`<name>_thread_flake<k>`. Materials `<name>_<role>`, `<name>_lit<j>` and `<name>_glow<j>` per lit colour. Flat card:
tagged `mk_form_exempt`."""
import bpy
import numpy as np

from ....core import paper_advent_tree as T
from ....core import paper_theatre as PT
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import paper_theatre_parts as P
from . import paper_advent_tree_parts as TP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "flat card: a paper advent tree (card tiers, glued paper, hanging snowflakes)"


def _mat(name, col):
    return MT.paper(name, col, tuple(min(1.0, 1.1 * v + 0.03) for v in col))


def _mix_glow(spec):
    return f"{spec}:surface:0.5" if ":" not in spec else spec


@register("paper_advent_tree")
def paper_advent_tree(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = T.options(slots)
    roles = SK.roles(slots, T.ROLES, "paper_advent_tree")
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    if O["step"] > fps:
        raise ValueError(f"paper_advent_tree: step = {O['step']:g} poses a second is more than the scene's {fps:g} "
                         "frames")
    mats = {k: _mat(f"{name}_{k}", SK.rgb(v, slots, f"paper_advent_tree: {k}")) for k, v in roles.items()}
    lit_specs = []
    for _t, c in O["bulbs"]:
        if c is not None and c not in lit_specs:
            lit_specs.append(c)
    for c in O["light_colors"]:
        if c not in lit_specs:
            lit_specs.append(c)
    base = len(T.MATS)
    lit = [_mat(f"{name}_lit{j}", SK.rgb(c, slots, f"paper_advent_tree: bulb colour {c!r}"))
           for j, c in enumerate(lit_specs)]
    glow = [_mat(f"{name}_glow{j}", SK.rgb(_mix_glow(c), slots, f"paper_advent_tree: glow of {c!r}"))
            for j, c in enumerate(lit_specs)]
    every = [mats[k] for k in T.MATS] + lit + glow

    def mat_of(i):
        return every[i]

    def lit_i(c):
        return base + lit_specs.index(c)

    def glow_i(c):
        return base + len(lit_specs) + lit_specs.index(c)

    ob = T.objects(name, O)
    seed = P.seed_of("paper_advent_tree", O["seed"])

    def obj(key, mesh, parent=root, loc=(0.0, 0.0, 0.0)):
        o = SH.mesh_object(ob[key], mesh, coll, parent, mat_of, loc=loc)
        o.rotation_mode = "XYZ"
        SH.exempt(o, FLAT)
        return o

    obj("tiers", TP.tiers(O, seed))
    obj("walls", TP.walls(O, seed + 1000))
    obj("lids", TP.lids(O))
    shelves = TP.shelves(O, seed + 1100)
    if shelves is not None:
        obj("shelves", shelves)
    obj("garland", TP.garland_off(O, seed + 2000))
    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    times = np.asarray(times)
    for k, d in enumerate(O["doors"]):
        front = T.MI["door2"] if k in (1, 3) else T.MI["door"]
        door = obj(f"door_{d['name']}", TP.door(d, seed + 3000 + 10 * k, front),
                   loc=(TP.hinge_x(d), TP.door_y(O, d), 0.0))
        sign = -1.0 if d["hinge"] == "L" else 1.0
        set_fcurve(door, "rotation_euler", 2, keys, sign * T.door_angle(d, times, k, O["step"]), interp=interp)
    for k, (t_on, c) in enumerate(O["bulbs"]):
        flash = T.flashed(O, k, times)
        if c is None and not flash.any():
            continue
        c = c or O["light_colors"][k % len(O["light_colors"])]
        glass, halo = TP.bulb_lit(O, k, lit_i(c), glow_i(c), seed + 4000 + 2 * k)
        on = np.maximum(T.lit(t_on, times, O["step"]), flash)
        b = obj(f"bulb{k}", glass)
        g = obj(f"glow{k}", halo)
        set_fcurve(b, "hide_render", 0, keys, 1.0 - on, interp="CONSTANT")
        set_fcurve(g, "hide_render", 0, keys, np.maximum(1.0 - on, T.flicker(O, k, times)), interp="CONSTANT")
    for k in range(3):
        lights = obj(f"lights{k}", TP.lights_lit(O, [lit_i(c) for c in O["light_colors"]], seed + 5000, k))
        on = T.lit(None if O["lights"] is None else O["lights"][k], times, O["step"])
        set_fcurve(lights, "hide_render", 0, keys, 1.0 - on, interp="CONSTANT")
    rest = T.star_rest(O)
    star = obj("star", TP.star(O, seed + 6000), loc=rest)
    z, hidden, turn = T.star_motion(O, times)
    set_fcurve(star, "location", 2, keys, rest[2] + z, interp=interp)
    set_fcurve(star, "rotation_euler", 1, keys, turn, interp=interp)
    set_fcurve(star, "hide_render", 0, keys, hidden, interp="CONSTANT")
    if O["night"] is not None:
        obj("night", TP.night(O, seed + 7000))
        for k, f in enumerate(T.night_layout(O)["flakes"]):
            fl = obj(f"flake{k}", TP.flake(f, seed + 8000 + k), loc=(f[0], f[1], f[2]))
            obj(f"thread_flake{k}", TP.flake_thread(f), parent=fl)
            bob, tw = T.flake_motion(f, times)
            set_fcurve(fl, "location", 2, keys, f[2] + bob, interp=interp)
            set_fcurve(fl, "rotation_euler", 2, keys, tw, interp=interp)
    return T.card(name, O, roles)
