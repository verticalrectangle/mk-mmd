"""paper_street: a neighbourhood of small cut-paper houses on a dark ground, telephone poles, wires strung between them
in sagging spans, windows that light in a colour on keys and lights that run along the wires (the options, the layout
and the motion are mkmmd/core/paper_street.py).

    [[prop]]
    name = "street"
    card = "library:paper_street"
    slots = { houses = [{ at = [0, 0], lit = [[30.0, "iris"]] }, { at = [6, 1], yaw = -10, lit = [[30.5, "pine"]] }],
              poles = [[3, -1.5]], wires = [["house:0", "pole:0", "house:1"]],
              runs = [{ wire = 0, keys = [[30.0, 0.0], [30.5, 1.0]] }], step = 12, step_from = 0.0 }

The root is the ground's middle (z = 0). `ground` ([40, 40] m, or false) is a flat card of the dark `land`. `houses`:
[{at [x, y], yaw (degrees: 0 faces -Y), size [width, depth, eave height] ([2.4, 2.2, 2.0] m), roof (1.1 m: the ridge
above the eave), window [x from the front's middle, z of its middle] ([0, 1.25]), pane [w, h] ([0.5, 0.55]), lit
[[t, colour], ...]: from the step that holds t the window shows the colour (a palette slot, "a:b:0.3" or a hex; "" is
dark again)}]: each a closed box of card with a gable roof, the window a hole in its front with a dark pane behind it.
`backdrop` ([y, width, height] or nothing) is a flat card in the key colour facing -Y `y` metres back, from 1 m under
the ground (key footage into `<name>_backdrop`). `slide` ({from, to, speed [vx, vy]}): everything but the backdrop
slides along the ground at `speed` m/s from the step that holds `from` to `to`'s, on the step grid (scenery going by a
figure who runs on the spot under a still lens). `poles`: [[x, y] or {at, height}] (`pole_height` 3.2 m), each with a crossbar across its first wire. `wires`: [[stop,
...] or {stops, sag}]: a stop is "pole:<k>" (its crossbar), "house:<k>" (its front under the eave above the window) or
[x, y, z]; each span dips `sag` (0.05) of its length at its middle; `wire_radius` (0.012 m). `runs`: [{wire, keys [[t,
share 0..1 of the wire's length], ...], size}]: a light (`light_size` 0.22 m) along the wire, its share eased linearly
between keys, shown from its first key's step to its last's. Everything that moves is held on `step` (12) poses a
second from `step_from` (0). Objects: `<name>_ground`, `<name>_backdrop`, `<name>_poles`, `<name>_house<k>` (origin at its front's
middle, turned by its yaw), `<name>_house<k>_lit<j>` (the window's j-th colour, shown while it holds), `<name>_wire<k>`,
`<name>_run<k>`. Anchors: `house<k>` (where a wire meets it), `window<k>`, `pole<k>`.
"""
import math

import bpy
import numpy as np

from ....core import paper_street as ST
from ....core import paper_theatre as PT
from ....core import shell as S
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import paper_theatre_parts as P
from . import paper_room_parts as RP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "flat card: a paper neighbourhood (card houses, poles and wires)"


def _mat(name, col):
    return MT.paper(name, col, tuple(min(1.0, 1.1 * v + 0.03) for v in col))


def _house(h, k, seed):
    """A house in its own frame: front at y 0..CARD facing -Y, x across from its middle, z up; the window a hole."""
    w, d, e = h["size"]
    r, C = h["roof"], ST.CARD
    wall, roof = ("wall", "roof") if k % 2 == 0 else ("wall2", "roof2")
    gable = np.array([[-0.5 * w, 0.0], [0.5 * w, 0.0], [0.5 * w, e], [0.0, e + r], [-0.5 * w, e]])
    (wx, wz), (pw, ph) = h["window"], h["pane"]
    hole = RP._rect(wx - 0.5 * pw, wz - 0.5 * ph, wx + 0.5 * pw, wz + 0.5 * ph)
    out = [RP._holed(gable, [hole], 0.0, C, ST.MI[wall], seed),
           RP._slab(gable, d - C, d, ST.MI[wall], seed + 1),
           S.rounded_box((C, d - 2.0 * C, e), (0.5 * w - 0.5 * C, 0.5 * d, 0.5 * e), r=0.004, mat=ST.MI["side"]),
           S.rounded_box((C, d - 2.0 * C, e), (-0.5 * w + 0.5 * C, 0.5 * d, 0.5 * e), r=0.004, mat=ST.MI["side"]),
           RP._slab(RP._rect(wx - 0.5 * pw - 0.05, wz - 0.5 * ph - 0.05, wx + 0.5 * pw + 0.05, wz + 0.5 * ph + 0.05),
                    C + 0.04, C + 0.055, ST.MI["pane"], seed + 2, spacing=0.2)]
    f = 0.035                                             # the window's frame and its cross, glued on the front
    for j, q in enumerate([RP._rect(wx - 0.5 * pw - f, wz - 0.5 * ph - f, wx + 0.5 * pw + f, wz - 0.5 * ph),
                           RP._rect(wx - 0.5 * pw - f, wz + 0.5 * ph, wx + 0.5 * pw + f, wz + 0.5 * ph + f),
                           RP._rect(wx - 0.5 * pw - f, wz - 0.5 * ph, wx - 0.5 * pw, wz + 0.5 * ph),
                           RP._rect(wx + 0.5 * pw, wz - 0.5 * ph, wx + 0.5 * pw + f, wz + 0.5 * ph),
                           RP._rect(wx - 0.4 * f, wz - 0.5 * ph, wx + 0.4 * f, wz + 0.5 * ph)]):
        out.append(RP._panel(q, -0.004 - RP.PAPER, ST.MI["frame"], seed + 10 + j))
    a = math.degrees(math.atan2(r, 0.5 * w))
    L = math.hypot(0.5 * w, r) + 0.14
    for sd in (1.0, -1.0):                                # the two slopes, a little over the walls all round
        n = np.array([sd * math.sin(math.radians(a)), 0.0, math.cos(math.radians(a))])
        c = np.array([sd * (0.25 * w + 0.035), 0.5 * d, e + 0.5 * r - 0.035 * math.tan(math.radians(a))]) + 0.5 * C * n
        out.append(S.rounded_box((L, d + 0.24, C), r=0.004, mat=ST.MI[roof]).rot(ry=sd * a).moved(tuple(c)))
    return S.merge(out)


def _lit(h, seed):
    (wx, wz), (pw, ph) = h["window"], h["pane"]
    return RP._slab(RP._rect(wx - 0.5 * pw - 0.04, wz - 0.5 * ph - 0.04, wx + 0.5 * pw + 0.04, wz + 0.5 * ph + 0.04),
                    ST.CARD + 0.012, ST.CARD + 0.025, 0, seed, spacing=0.2)


def _poles(O):
    out = []
    for k, p in enumerate(O["poles"]):
        x, y = p["at"]
        hgt = p["height"]
        ang = 0.0                                         # its crossbar across the first wire through it
        for w in O["wires"]:
            tops = [np.asarray(s) for s in w["stops"]]
            here = [i for i, s in enumerate(tops) if np.allclose(s, ST.pole_top(p))]
            if here:
                i = here[0]
                nb = tops[i + 1] if i + 1 < len(tops) else tops[i - 1]
                ang = math.degrees(math.atan2(nb[1] - y, nb[0] - x)) + 90.0
                break
        out.append(S.rounded_box((0.13, 0.13, hgt), (x, y, 0.5 * hgt), r=0.01, mat=ST.MI["pole"]))
        out.append(S.rounded_box((0.95, 0.08, 0.08), (0.0, 0.0, 0.0), r=0.008, mat=ST.MI["pole"])
                   .rot(rz=ang).moved((x, y, hgt - 0.18 + 0.05)))
    return S.merge(out) if out else None


@register("paper_street")
def paper_street(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = ST.options(slots)
    roles = SK.roles(slots, ST.ROLES, "paper_street")
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    if O["step"] > fps:
        raise ValueError(f"paper_street: step = {O['step']:g} poses a second is more than the scene's {fps:g} frames")
    lits = []                                             # every window colour, in order of first use
    for h in O["houses"]:
        lits += [c for c in ST.colours(h) if c not in lits]
    mats = [_mat(f"{name}_{k}", SK.rgb(roles[k], slots, f"paper_street: {k}")) for k in ST.MATS]
    mats += [_mat(f"{name}_lit{j}", SK.rgb(c, slots, f"paper_street: a window's colour {c!r}"))
             for j, c in enumerate(lits)]
    ob = ST.objects(name, O)
    seed = P.seed_of("paper_street", O["seed"])

    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    times = np.asarray(times)
    slide = ST.slide_offset(O, times)

    def obj(key, mesh, mat_of=lambda i: mats[i], loc=(0.0, 0.0, 0.0), yaw=0.0, slides=True):
        o = SH.mesh_object(ob[key], mesh, coll, root, mat_of, loc=loc)
        o.rotation_mode = "XYZ"
        o.rotation_euler = (0.0, 0.0, math.radians(yaw))
        SH.exempt(o, FLAT)
        if slides and O["slide"] is not None:             # the street slides along under a still lens
            for c in range(2):
                set_fcurve(o, "location", c, keys, loc[c] + slide[:, c], interp=interp)
        return o
    if O["ground"] is not None:
        gw, gd = O["ground"]
        obj("ground", S.rounded_box((gw, gd, 0.02), (0.0, 0.0, -0.01), r=0.004, mat=ST.MI["land"]))
    if O["backdrop"] is not None:                         # scenery far off: it never shades the street
        y, bw, bh = O["backdrop"]
        obj("backdrop", S.quad_in_plane((0.0, y, 0.5 * bh - 1.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (bw, bh),
                                        mat=ST.MI["key"]), slides=False).display.show_shadows = False
    for k, h in enumerate(O["houses"]):
        at = (h["at"][0], h["at"][1], 0.0)
        obj(f"house{k}", _house(h, k, seed + 100 * k), loc=at, yaw=h["yaw"])
        state = ST.lit_state(O, h, times)
        for j, c in enumerate(ST.colours(h)):
            mi = len(ST.MATS) + lits.index(c)
            o = obj(f"house{k}_lit{j}", _lit(h, seed + 100 * k + 50 + j), mat_of=lambda i, mi=mi: mats[mi], loc=at,
                    yaw=h["yaw"])
            set_fcurve(o, "hide_render", 0, keys, (state != j).astype(float), interp="CONSTANT")
    poles = _poles(O)
    if poles is not None:
        obj("poles", poles)
    for k, w in enumerate(O["wires"]):
        obj(f"wire{k}", S.tube(ST.wire_path(w)[0], O["wire_radius"], sides=6, mat=ST.MI["wire"]))
    for k, r in enumerate(O["runs"]):
        s = r["size"]
        o = obj(f"run{k}", S.rounded_box((s, s, s), r=0.45 * s, k=2, mat=ST.MI["light"]), slides=False)
        pts, shown = ST.run_motion(O, r, times)
        for c in range(3):
            set_fcurve(o, "location", c, keys, pts[:, c], interp=interp)
        set_fcurve(o, "hide_render", 0, keys, (~shown).astype(float), interp="CONSTANT")
    return ST.card(name, O, roles)
