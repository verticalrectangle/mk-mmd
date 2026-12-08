"""paper_pointer, paper_stamp, paper_party_hat, paper_doll_chain and paper_stick_mask: the paper office's props, of
card and paper as the paper theatre is (the pieces, the motion and the cards are mkmmd/core/paper_office.py;
docs/design.md: Props), sized round a figure 1.5 m tall.

    [[prop]]
    name = "pointer"
    card = "library:paper_pointer"
    attach = "<cast>:wrist.R"                    # in a hand (use.grip `handle`); its tip: "pointer:tip"
    slots = { tip = "star" }

    [[prop]]
    name = "stamp"
    card = "library:paper_stamp"                 # its face: "stamp:face"

    [[prop]]
    name = "hat"
    card = "library:paper_party_hat"
    attach = "<cast>:head"

    [[prop]]
    name = "dolls"
    card = "library:paper_doll_chain"
    at = [0.0, 0.1, 0.0]
    slots = { picture = "pictures/her_arms_out.png", count = 4, open = [[7.0436, 0], [8.1652, 4]], hop = [8.39],
              hats = 23.025, step = 12 }

    [[prop]]
    name = "mask"
    card = "library:paper_stick_mask"            # key its root (location, rotation_euler) to work it
    slots = { picture = "pictures/face.png", height = 0.3, stick = 0.9 }

The pointer: `<name>_stick` (turned wood, its cap and its tape), `<name>_tip` (the paper star or hand), the empty
`<name>_tip_point`. The stamp: `<name>_stamp` (block, neck, knob, rubber) and `<name>_relief` (the hanamaru in relief on
its face). The hat: `<name>_hat`. The chain: the empty `<name>_body` (the hop: its location z and scale z) and under it
per side and place `<name>_R<p>` / `<name>_L<p>` (a doll: its origin the hand it hangs on, turned about z as it
unfolds, keyed on the `step` grid), its hat `<name>_R<p>_hat` (hidden until `hats`), the empties `<name>_hand_R`,
`<name>_hand_L` on the end dolls' free hands. The stick mask: `<name>_card` (the printed card) and `<name>_stick` (the
dowel). Card and paper are flat on purpose (`mk_form_exempt`) but the turned pieces (the sticks, the stamp, the hat's
cone)."""
import os
from pathlib import Path

import bpy
import numpy as np

from ....core import paper_office as PO
from ....core import paper_theatre as PT
from ....core import paper_theatre_stage as PS
from ....core import shell as S
from ...keys import set_fcurve
from .. import shell as SH
from ..sets import paper_theatre_parts as PTP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "card and paper: the paper office"


def _mats(name, roles, slots, kind):
    mats = {}
    for role, spec in roles.items():
        c = SK.rgb(spec, slots, f"{kind}: {role}")
        mats[role] = MT.paper(f"{name}_{role}", c, tuple(min(1.0, 1.1 * v + 0.02) for v in c))
    return mats


def _object(name, meshes, coll, parent, mats, order, loc=(0.0, 0.0, 0.0)):
    o = SH.mesh_object(name, S.merge(meshes), coll, parent, lambda i: mats[order[i]], loc=loc)
    o.rotation_mode = "XYZ"
    return o


def _empty(name, coll, parent, loc=(0.0, 0.0, 0.0), size=0.03):
    SH.purge(name)
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = size
    coll.objects.link(o)
    o.parent = parent
    o.location = loc
    o.rotation_mode = "XYZ"
    return o


@register("paper_pointer")
def paper_pointer(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PO.pointer_options(slots)
    roles = SK.roles(slots, PO.POINTER_ROLES, "paper_pointer")
    mats = _mats(name, roles, slots, "paper_pointer")
    meshes, tip = PO.pointer_meshes(O)
    _object(f"{name}_stick", meshes["stick"], coll, root, mats, PO.POINTER_MATS)
    SH.exempt(_object(f"{name}_tip", meshes["tip"], coll, root, mats, PO.POINTER_MATS), FLAT)
    point = _empty(f"{name}_tip_point", coll, root, tip)
    return PO.pointer_card(name, O, roles, point.name)


@register("paper_stamp")
def paper_stamp(name, coll, root, slots=None):
    slots = dict(slots or {})
    roles = SK.roles(slots, PO.STAMP_ROLES, "paper_stamp")
    mats = _mats(name, roles, slots, "paper_stamp")
    meshes, _zc = PO.stamp_meshes()
    relief = PO.STAMP_MATS.index("relief")
    body = [m for m in meshes if not (len(m.Qm) and int(m.Qm[0]) == relief)]
    rel = [m for m in meshes if len(m.Qm) and int(m.Qm[0]) == relief]
    _object(f"{name}_stamp", body, coll, root, mats, PO.STAMP_MATS)
    SH.exempt(_object(f"{name}_relief", rel, coll, root, mats, PO.STAMP_MATS), "a stamp's relief: lines on its face")
    return PO.stamp_card(name, roles)


@register("paper_party_hat")
def paper_party_hat(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PO.hat_options(slots)
    roles = SK.roles(slots, PO.HAT_ROLES, "paper_party_hat")
    mats = _mats(name, roles, slots, "paper_party_hat")
    hat = _object(f"{name}_hat", PO.hat_meshes(O["size"], O["elastic"]), coll, root, mats, PO.HAT_MATS)
    if O["on"] is not None:
        sc = bpy.context.scene
        f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
        keys, times, _interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
        _key_shown(hat, keys, PO.hat_shown(O, times))
    return PO.hat_card(name, O, roles)


def _picture(path, kind="paper_doll_chain"):
    """The picture file as (h, w, 4) floats, row 0 its top."""
    from ...runtime import CTX
    project = (CTX.get("project") or {}).get("root")
    p = Path(path).expanduser()
    p = p if p.is_absolute() else Path(project or os.getcwd()) / p
    if not p.is_file():
        raise PO.OfficeError(f"{kind}: picture {p} does not exist")
    img = bpy.data.images.load(str(p), check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1]


@register("paper_star_sticker")
def paper_star_sticker(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PO.star_options(slots)
    roles = SK.roles(slots, PO.STAR_ROLES, "paper_star_sticker")
    mats = _mats(name, roles, slots, "paper_star_sticker")
    meshes = PO.star_meshes(O)
    o = SH.exempt(_object(f"{name}_star", meshes["star"] + meshes["rim"], coll, root, mats, tuple(PO.STAR_ROLES)),
                  "a paper sticker: flat by nature")
    if O["on"] is not None:
        sc = bpy.context.scene
        f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
        keys, times, _interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
        _key_shown(o, keys, PO.hat_shown(O, times))
    return PO.star_card(name, O, roles)


@register("paper_doll_chain")
def paper_doll_chain(name, coll, root, slots=None):
    from ..sets.paper_theatre import _print
    slots = dict(slots or {})
    O = PO.chain_options(slots)
    if O["picture"] is None:
        raise PO.OfficeError("paper_doll_chain: give `picture` (a figure front on, arms out, RGBA, feet on its bottom "
                             "edge)")
    roles = SK.roles(slots, PO.CHAIN_ROLES, "paper_doll_chain")
    mats = _mats(name, roles, slots, "paper_doll_chain")
    rgba = _picture(O["picture"])
    alpha = rgba[..., 3]
    mpp, axis, hands, head = PO.figure(alpha, O["height"])
    outline = PS.card_outline(alpha, alpha[:, ::-1], mpp, axis)
    paper = tuple(float(v) for v in SK.SS.resolve_colour(roles["card_edge"], SK.palette(slots, False)))
    art = _print(f"{name}_print", PS.on_card(rgba, paper))
    shape = rgba.shape[:2]
    sc = bpy.context.scene
    f0, fps = float(sc.get("mk_frame0", sc.frame_start)), sc.render.fps / sc.render.fps_base
    if O["step"] > fps:
        raise PO.OfficeError(f"paper_doll_chain: step = {O['step']:g} poses a second is more than the scene's {fps:g}")
    keys, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, O["step"], O["step_from"])
    body = _empty(f"{name}_body", coll, root, size=0.1)
    zs, sq = PO.hop(O, times)
    set_fcurve(body, "location", 2, keys, zs, interp=interp)
    set_fcurve(body, "scale", 2, keys, sq, interp=interp)
    angles = PO.hinge_angles(O, times)
    hats = PO.hats_on(O, times)
    dolls = PO.doll_shown(O, times)
    hat_mats = {"cone": 1, "stripe": 2, "pompom": 3}
    hat_size = O["height"] * PO.HAT_SHARE / PO.HAT["height"]
    hat_mesh = S.merge(PO.hat_meshes(hat_size, 0.0, hat_mats))
    order = [art, mats["cone"], mats["stripe"], mats["pompom"], mats["card_edge"]]
    (xl0, zl), (xr0, zr) = hands
    z_hand = 0.5 * (zl + zr)
    ends, made = [], []
    for side, tag in ((1, "R"), (-1, "L")):
        parent, at = body, (side * 0.5 * O["middle"], 0.0, z_hand)
        for p in range(1, O["count"] + 1):
            mirror = PO.mirrored(p)
            sgn = -1.0 if mirror else 1.0
            xl, xr = (-xr0, -xl0) if mirror else (xl0, xr0)
            shift = -xl if side > 0 else -xr                # its origin the hand it hangs on
            plate = PT._plate("card_edge", PT.ccw(outline * (sgn, 1.0)), -0.5 * PO.CARD, PO.CARD, PT.SNIP_FINE)

            def uv(V, sgn=sgn):
                return PS.card_uv(V * (sgn, 1.0, 1.0), mpp, axis, shape)
            m = PTP.card_mesh(plate, PTP.seed_of(O["seed"], name, tag, p), uv, uv)
            V = m.V + (shift, 0.0, -z_hand)
            mesh = S.Mesh(V, m.Q, m.T, np.where(m.Qm == 2, 4, 0), np.where(m.Tm == 2, 4, 0), UV=m.UV)
            nm = f"{name}_{tag}{p}"
            o = SH.exempt(SH.mesh_object(nm, mesh, coll, parent, lambda i: order[i], loc=at), FLAT)
            o.rotation_mode = "XYZ"
            set_fcurve(o, "rotation_euler", 2, keys, side * angles[p - 1], interp=interp)
            _key_shown(o, keys, dolls[p - 1])
            hx, hz = head
            hx = sgn * hx + shift
            hat = SH.exempt(SH.mesh_object(f"{nm}_hat", hat_mesh, coll, o, lambda i: order[i],
                                           loc=(hx, -0.004, hz - z_hand - 0.012 * O["height"])),
                            "a doll's paper hat")
            hat.rotation_mode = "XYZ"
            _key_shown(hat, keys, hats & dolls[p - 1])
            made.append(nm)
            parent, at = o, (side * (xr - xl), PO.FOLD_GAP, 0.0)
        ends.append(_empty(f"{name}_hand_{tag}", coll, parent, at).name)
    return PO.chain_card(name, O, roles, hands, z_hand, ends, {"body": body.name, "dolls": made})


@register("paper_stick_mask")
def paper_stick_mask(name, coll, root, slots=None):
    from ..sets.paper_theatre import _print
    slots = dict(slots or {})
    O = PO.mask_options(slots)
    roles = SK.roles(slots, PO.MASK_ROLES, "paper_stick_mask")
    mats = _mats(name, roles, slots, "paper_stick_mask")
    rgba, pad = PO.mask_picture(_picture(O["picture"], "paper_stick_mask"))
    alpha = rgba[..., 3]
    mpp, axis, lift = PO.mask_frame(rgba.shape, pad, O["height"])
    outline = PS.card_outline(alpha, alpha[:, ::-1], mpp, axis)
    paper = tuple(float(v) for v in SK.SS.resolve_colour(roles["card_edge"], SK.palette(slots, False)))
    art = _print(f"{name}_print", PS.on_card(rgba, paper))
    plate = PT._plate("card_edge", PT.ccw(outline), -0.5 * PO.CARD, PO.CARD, PT.SNIP_FINE)

    def uv(V):
        return PS.card_uv(V, mpp, axis, rgba.shape[:2])
    m = PTP.card_mesh(plate, PTP.seed_of(O["seed"], name, "mask"), uv, uv)
    mesh = S.Mesh(m.V + (0.0, 0.0, lift), m.Q, m.T, np.where(m.Qm == 2, 1, 0), np.where(m.Tm == 2, 1, 0), UV=m.UV)
    order = [art, mats["card_edge"], mats["wood"]]
    SH.exempt(SH.mesh_object(f"{name}_card", mesh, coll, root, lambda i: order[i]), FLAT)
    _object(f"{name}_stick", PO.stick_meshes(O, 0), coll, root, mats, ("wood",))
    width = float(np.ptp(outline[:, 0]))
    return PO.mask_card(name, O, roles, width)


def _key_shown(o, keys, shown):
    """hide_render and hide_viewport keyed CONSTANT where `shown` (per key) changes, and on the first key."""
    shown = np.asarray(shown, bool)
    ch = np.concatenate([[True], shown[1:] != shown[:-1]])
    for attr in ("hide_render", "hide_viewport"):
        setattr(o, attr, not bool(shown[0]))
        set_fcurve(o, attr, 0, np.asarray(keys, float)[ch], (~shown[ch]).astype(float), interp="CONSTANT")
