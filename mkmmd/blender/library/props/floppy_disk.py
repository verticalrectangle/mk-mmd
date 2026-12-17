"""floppy_disk and disk_box: a 3.5-inch floppy disk whose metal shutter slides open on a key, its label carrying a small
drawn doodle; and a shoebox of them standing in a row, its lid lifting on a key, one disk named (in the disk's
colours) that can be drawn up and taken out (the layout, the doodle and the motion are mkmmd/core/floppy_disk.py, the
meshes floppy_disk_parts.py beside it).

    [[prop]]
    name = "disk"
    card = "library:floppy_disk"
    slots = { shutter = [[20.3, 20.6]], step = 12, step_from = 18.25 }

    [[prop]]
    name = "diskbox"
    card = "library:disk_box"
    slots = { lid = [[15.0, 0.0], [15.08, 1.0]], rise = [[15.5, 0.0], [15.6, 0.05]], gone = 15.7, step = 12 }

The disk: origin its middle, flat, label up (+Z), the shutter's edge toward +Y. The box: origin the middle of its
underside, front toward -Y. Options and anchors: docs/design.md, the library table."""
import bpy
import numpy as np

from ....core import floppy_disk as F
from ....core import paper_theatre as PT
from ....core import shell as S
from ...keys import set_fcurve
from .. import shell as SH
from . import desktop_computer as DC
from . import desktop_computer_parts as CPP
from . import floppy_disk_parts as FP
from . import register
from . import showkit as SK


def _clock(O):
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    return keys, np.asarray(times), interp


@register("floppy_disk")
def floppy_disk(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = F.options(slots)
    roles = SK.roles(slots, F.ROLES, "floppy_disk")
    mats = DC.materials(name, roles, slots, "floppy_disk")
    mi = F.MI

    def obj(nm, mesh):
        return SH.mesh_object(f"{name}_{nm}", mesh, coll, root, lambda i: mats[i])

    obj("body", FP.body(mi))
    obj("label", FP.label(mi, O["doodle"]))
    o = obj("shutter", FP.shutter(mi))
    if O["shutter"]:
        keys, times, _ = _clock(O)
        set_fcurve(o, "location", 0, keys, -F.SHUTTER_OPEN * F.opened(O, times), interp="CONSTANT")
    return F.card(name, O, roles)


@register("disk_box")
def disk_box(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = F.box_options(slots)
    plain = {k: v for k, v in F.BOX_ROLES.items() if k != "disks"}
    roles = SK.roles(slots, plain, "disk_box")
    row = list(slots.get("disks", F.BOX_ROLES["disks"]))
    allr = dict(roles)
    for i in range(len(F.BOX_ROLES["disks"])):
        allr[f"disks{i}"] = row[i % len(row)]
    mats = DC.materials(name, {k: allr[k] for k in F.BOX_MATS}, slots, "disk_box")
    MI = F.BOX_MI

    def obj(nm, mesh, loc=(0.0, 0.0, 0.0)):
        o = SH.mesh_object(f"{name}_{nm}", mesh, coll, root, lambda i: mats[i], loc=tuple(float(v) for v in loc))
        o.rotation_mode = "XYZ"
        return o

    L, W, H = F.BOX
    bow = lambda P, b: CPP.bowed(CPP.bowed(P[:, ::-1], 0.0, b)[:, ::-1], 0.0, b)   # card bows out on all four sides
    wall = S.rounded_frame(bow(S.rrect(L, W, 0.004, 3), 0.003), bow(S.rrect(L - 2 * F.BOX_WALL, W - 2 * F.BOX_WALL,
                                                                          0.002, 3), 0.003), H,
                           r_out=0.0015, r_in=0.001, n=2, floor=H - F.BOX_WALL, mat=MI["box"])
    floor = S.rounded_panel(S.rrect(L - 2 * F.BOX_WALL - 0.001, W - 2 * F.BOX_WALL - 0.001, 0.002, 3), 0.0006,
                            r_edge=0.0002, n=1, mat=MI["inside"]).moved((0.0, 0.0, F.BOX_WALL))
    obj("box", S.merge([wall, floor]))
    ll, lw, lh = F.LID
    lid = S.rounded_frame(bow(S.rrect(ll, lw, 0.005, 3), 0.003), bow(S.rrect(ll - 0.004, lw - 0.004, 0.003, 3), 0.003),
                          lh, r_out=0.002, r_in=0.001, n=2, floor=lh - 0.002, mat=MI["cover"]).rot(rx=180.0)  # a tray over
    top = H + 0.002
    o = obj("lid", lid.moved((0.0, 0.0, lh)), loc=(0.0, 0.0, top - lh))
    keys, times, interp = _clock(O)
    if O["lid"]:
        v = F.lid_up(O, times)
        dx, dy, dz, tip = F.LID_UP
        for i, dv in enumerate((dx, dy, dz)):
            if dv:
                set_fcurve(o, "location", i, keys, [0.0, 0.0, top - lh][i] + dv * v, interp=interp)
        set_fcurve(o, "rotation_euler", 0, keys, np.radians(tip) * v, interp=interp)
    mi_row = {"label": MI["label"], "metal": MI["metal"], "ink": MI["ink"], "hub": MI["hub"],
              "media": MI["media"]}
    disks = []
    for i in range(O["count"]):
        if i == O["pick"]:
            continue
        mi = dict(mi_row, body=MI[f"disks{i % len(F.BOX_ROLES['disks'])}"])
        R, t = F.disk_at(i, O["count"])
        disks.append(FP.whole(mi, doodle=False).apply(R, t))
    if disks:
        obj("disks", S.merge(disks))
    if O["pick"] is not False:                       # the named disk: materials of its own (`<name>_pick_<role>`), so
        R, t = F.disk_at(O["pick"], O["count"])       # a look or a plate can take it alone
        own = DC.materials(f"{name}_pick", {k: allr[k] for k in F.MATS}, slots, "disk_box")
        o = SH.mesh_object(f"{name}_pick", FP.whole(F.MI, doodle=True).apply(R, np.zeros(3)), coll, root,
                           lambda i: own[i], loc=tuple(float(v) for v in t))
        if O["rise"]:
            set_fcurve(o, "location", 2, keys, t[2] + F.risen(O, times), interp=interp)
        if O["gone"] is not False:
            set_fcurve(o, "hide_render", 0, keys, F.taken(O, times), interp="CONSTANT")
    return F.box_card(name, O, roles)
