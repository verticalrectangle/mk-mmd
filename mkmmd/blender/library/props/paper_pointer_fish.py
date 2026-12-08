"""paper_pointer_fish: a school of flying fish cut from paper in the outline of a mouse pointer, leaping out of the
water one at a time (the outline, the leaps and the card are mkmmd/core/paper_pointer_fish.py).

    [[prop]]
    name = "fish"
    card = "library:paper_pointer_fish"
    at = [-60.0, 0.0, 0.0]
    slots = { leaps = [24.72, 25.08, 25.45], spots = [[-1.0, -0.5], [0.2, -0.8]], step = 12, step_from = 23.2666 }

`count` fish (6), each an arrow pointer of white card (`body`) on a darker card cut a little larger (`rim`: its
outline) with an `eye`, `size` metres nose to tail (0.26), flying nose first in the x-z plane seen from -Y. A fish waits
`under` metres under the water (0.45) at its spot (`spots`, [[x, y], ...] in the prop's frame, dealt in turn; default
a row in front of the origin); `leaps` (clip seconds, rising) are dealt to the fish in turn: ON its time the fish breaks
the water and flies an arc `run` metres along X (`dir` 1: toward +X, -1 toward -X) and `height` high, nose along its
path, back under in `time` seconds (0.55). Held on `step` poses a second from `step_from`. Objects `<name>_fish<k>`,
materials `<name>_<role>`. Flat card: tagged `mk_form_exempt`."""
import bpy
import numpy as np

from ....core import paper_pointer_fish as PF
from ....core import paper_theatre as PT
from ....core import shell as S
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import paper_theatre_parts as P
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "flat card: a paper fish cut as a pointer"
SNIP = (0.015, 0.0003, 0.002)


def fish_mesh(size, seed):
    """One fish in its own frame (nose at the origin to +X, in the x-z plane): the rim card behind, the white card, an
    eye on both faces."""
    out = PF.outline(size)
    c = out.mean(0)
    d = out - c
    rim = c + d * (1.0 + 2.0 * PF.RIM * size / np.linalg.norm(d, axis=1).max())
    t = PF.CARD

    def plate(P2, y_front, mat, k):
        m = S.rounded_panel(P.cut(P2, seed + k, SNIP), t, r_edge=0.3 * t, n=2, r_back=0.3 * t, mat=PF.MI[mat])
        return m.rot(rx=90.0).moved((0.0, y_front + t, 0.0))

    a = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ex, er = -PF.EYE[0] * size, PF.EYE[1] * size
    eye = np.column_stack([ex + er * np.cos(a), -0.12 * size + er * np.sin(a)])
    parts = [plate(rim, 0.0, "rim", 0), plate(out, -t - 0.001, "body", 1), plate(out, t + 0.001, "body", 2),
             plate(eye, -2 * t - 0.002, "eye", 3), plate(eye, 2 * t + 0.002, "eye", 4)]
    return S.merge(parts)


@register("paper_pointer_fish")
def paper_pointer_fish(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PF.options(slots)
    roles = SK.roles(slots, PF.ROLES, "paper_pointer_fish")
    col = {k: SK.rgb(v, slots, f"paper_pointer_fish: {k}") for k, v in roles.items()}
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    mats = {k: MT.paper(f"{name}_{k}", col[k], tuple(min(1.0, 1.1 * v + 0.03) for v in col[k])) for k in PF.MATS}

    def mat_of(i):
        return mats[PF.MATS[i]]

    ob = PF.objects(name, O)
    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    seed = P.seed_of("paper_pointer_fish")
    for k in range(O["count"]):
        sx, sy = O["spots"][k % len(O["spots"])]
        mesh = fish_mesh(O["size"], seed + 10 * k)
        if O["dir"] < 0:
            mesh = mesh.mirrored_x().flip()
        o = SH.mesh_object(ob[f"fish{k + 1}"], mesh, coll, root, mat_of, loc=(sx, sy, -O["under"]))
        o.rotation_mode = "XYZ"
        SH.exempt(o, FLAT)
        x, z, pitch = PF.motion(O, k, np.asarray(times))
        set_fcurve(o, "location", 0, keys, x, interp=interp)
        set_fcurve(o, "location", 2, keys, z, interp=interp)
        set_fcurve(o, "rotation_euler", 1, keys, -O["dir"] * pitch, interp=interp)
    return PF.card(name, O, roles)
