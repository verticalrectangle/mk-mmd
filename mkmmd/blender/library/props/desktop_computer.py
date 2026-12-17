"""desktop_computer: a beige desktop computer of about 1994: a 14-inch picture tube monitor on a tilt-and-swivel foot
(its curved glass its own object, in a key colour a clip is keyed into), a flat desktop case with a 3.5-inch drive (a
light that blinks on keys, an eject button), a power button that goes in on a key, vents and a telephone socket at the
back, and a 101-key keyboard of blank caps on a coiled cable whose keys go down on keys (the layout and the motion are
mkmmd/core/desktop_computer.py, the meshes desktop_computer_parts.py beside it).

    [[prop]]
    name = "pc"
    card = "library:desktop_computer"
    at = [-1.0, 0.2, 0.72]                      # the case's underside on the desk
    yaw = -90
    slots = { on = 21.75, power = [21.0], insert = [20.2, 20.6], drive = [[20.6, 20.7], [21.1, 21.2]],
              press = [[22.5, "ctrl_l"]], hold = { up = [[22.1, 23.4]] }, step = 12, step_from = 18.25 }

Origin the middle of the case's underside, front toward -Y. Options and anchors: docs/design.md, the library table;
roles mkmmd.core.desktop_computer.ROLES (`screen` the key colour)."""
import bpy
import numpy as np

from ....core import desktop_computer as C
from ....core import paper_theatre as PT
from ...keys import set_fcurve
from .. import shell as SH
from . import desktop_computer_parts as CP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK


def materials(name, roles, slots, what):
    out = []
    for k in roles:
        col = SK.rgb(roles[k], slots, f"{what}: {k}")
        out.append(MT.paper(f"{name}_{k}", col, tuple(min(1.0, 1.1 * v + 0.03) for v in col)))
    return out


def toggle(obj_on, obj_off, keys, on):
    """Two objects that take turns by `on` (1: the first shows), held on the keys' frames."""
    set_fcurve(obj_on, "hide_render", 0, keys, 1.0 - on, interp="CONSTANT")
    set_fcurve(obj_off, "hide_render", 0, keys, on, interp="CONSTANT")


@register("desktop_computer")
def desktop_computer(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = C.options(slots)
    roles = SK.roles(slots, C.ROLES, "desktop_computer")
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    mats = materials(name, C.material_roles(roles), slots, "desktop_computer")

    def obj(nm, mesh, loc=(0.0, 0.0, 0.0)):
        o = SH.mesh_object(f"{name}_{nm}", mesh, coll, root, lambda i: mats[i], loc=tuple(float(v) for v in loc))
        o.rotation_mode = "XYZ"
        return o

    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    times = np.asarray(times)
    obj("case", CP.case())
    obj("monitor", CP.monitor(O))
    on = C.screen_on(O, times)
    toggle(obj("screen", CP.screen(O, "screen")), obj("glass", CP.screen(O, "glass")), keys, on)
    obj("keyboard", CP.keyboard(O))
    obj("keys", CP.keys(O))
    obj("cable", CP.cable(O))
    for nm, (mesh, rest, up) in CP.keys(O, live=True).items():
        o = obj(f"key_{nm}", mesh, loc=rest)
        d = C.down(O, nm, times)
        if d.any():
            for i in range(3):
                set_fcurve(o, "location", i, keys, rest[i] - C.TRAVEL * d * up[i], interp="CONSTANT")
    px, pz = C.POWER
    o = obj("power", CP.power_button(), loc=(px, C.FRONT - 0.0004, pz))
    if O["power"]:
        set_fcurve(o, "location", 1, keys, C.FRONT - 0.0004 + C.POWER_TRAVEL * C.power_in(O, times), interp="CONSTANT")
    ex, ez, _, _ = C.EJECT
    o = obj("eject", CP.eject_button(), loc=(ex, C.FRONT, ez))
    if O["insert"] is not False:
        set_fcurve(o, "location", 1, keys, C.FRONT - C.EJECT_OUT * C.eject_out(O, times), interp="CONSTANT")
        depth, there = C.disk_in(O, times)
        sx, sz = C.SLOT[0], C.SLOT[1]
        o = obj("disk", CP.drive_disk(), loc=(sx, C.FRONT + C.DISK_HOME, sz))
        set_fcurve(o, "location", 1, keys, C.FRONT + depth, interp="CONSTANT")
        set_fcurve(o, "hide_render", 0, keys, 1.0 - there, interp="CONSTANT")
    R, t = C.monitor_xf(O)
    lights = {"power": ((C.POWER_LIGHT[0], C.FRONT - 0.0002, C.POWER_LIGHT[1]), (0.0055, 0.003), "light", on),
              "drive": ((C.DRIVE_LIGHT[0], C.FRONT - 0.0002, C.DRIVE_LIGHT[1]), (0.0055, 0.003), "drive_light",
                        C.drive_lit(O, times)),
              "monitor": (tuple(R @ np.array([C.MON_LIGHT[0], C.BEZEL[2] - 0.0006, C.MON_LIGHT[1]]) + t),
                          (0.005, 0.0028), "light", on)}
    for k, (loc, (w, h), role, lit) in lights.items():
        lit_o = obj(f"{k}_light", CP.light(w, h, role), loc=loc)
        off_o = obj(f"{k}_light_off", CP.light(w, h, "light_off"), loc=(loc[0], loc[1] + 0.0002, loc[2]))
        if k == "monitor":
            lit_o.rotation_euler = off_o.rotation_euler = (-np.radians(O["tilt"]), 0.0, np.radians(O["swivel"]))
        toggle(lit_o, off_o, keys, lit)
    return C.card(name, O, roles)
