"""paper_theatre: a toy theatre of construction paper and card, life-size round a figure 1.5 m tall (docs/design.md: Sets).

    [[set]]
    name = "theatre"
    kind = "paper_theatre"
    at = [60.0, 0.0, 0.0]
    arrive = 13.64              # the proscenium, the curtains and the hanging pieces drop in (absent: there all along)
    step = 12                   # the set's own motion held 12 times a second, as stop-motion

The layout, the motion and the card are mkmmd.core.paper_theatre (numpy, tested), the meshes paper_theatre_parts. Frame:
she stands at the origin facing -Y on the stage floor, whose top is z = 0.

Objects (`<name>_<part>`): `floor` (corrugated card under its paper, the flutes on its cut front edge, pencil lines),
`base` (the stage's front under it), `sky` (the backdrop bent round the stage, its stands and pencil lines), `sun` (the
face, pinned by a brass split pin), `sun_rays` (turning on the pin), `hills_back`, `hills_front`, `grass`, `grass_back`,
`flies` (the battens and their tape); `frame` (an empty: the carrier that drops in), under it `proscenium` (with the
valance) and `curtain_L` / `curtain_R` (their origin on their top's middle); per hanging piece (`cloud1`..`cloud3`,
`star1`..`star5`, `moon`) the pivot `<piece>_hang` (an empty on its batten), the piece `<piece>` and `<piece>_thread`.
Motion is keyed on them (LINEAR every frame, or CONSTANT steps with `step`); the proscenium's and the curtains' flex are
shape keys `flex`. Materials `<name>_<role>`, one per colour role of mkmmd.core.paper_theatre.ROLES.

The pond and its machinery (mkmmd.core.paper_theatre_pond: `pond`, `panorama`, `rise`, `night`, `moon`, `loose`, `sun`,
`day`) add `wave1`..`wave5`, the wings `wing_R1` .. `wing_L2`, the `lane` (an empty) with `pad<i>`, `leaf<i>`,
`reeds<i>` and `lily<i>` under it, `tab`, `crank` (under the frame) with `crank_knob`, the day halves `day_L` / `day_R`,
the spools, `starlight`, `stroke<i>`; what changes shape (a half sliding round the backdrop's bends, a lily opening, a
stroke drawn) is a flipbook: a shape key `f<k>` per held pose, one at 1 at a time.

The café (mkmmd.core.paper_theatre_cafe: `cafe`) has no hills, grass, sun or hanging pieces: `wall`, `skyline`,
`border` (the sky over the room), `clear`, `bunting`, `plant`, its own `flies`, `sky_rip` (the window sky's old taped
rip), the lamps `lamp1` / `lamp2` (hung as the pieces are: `<lamp>_hang`, `<lamp>`, `<lamp>_thread`), `patch` (the
taped rip over the hole), `flaps` (the hole's flaps and rim, a flipbook of how open it is) and `slap` (the strip of
tape, its origin its middle).
With its stage (mkmmd.core.paper_theatre_stage: `cafe.stage`) the café has, besides the border, `clear`, `bunting`,
`plant`, `flies` and the hole's pieces: the riser `base`, `wall`, the rose window `rose` and its `panes`, `mic_mark`,
`house_floor`, `table1`..`table4` (with their chairs), `street` and `street_city` and the side and front walls (turned
by their part's `yaw`), `house_flies`, `patch_tape` (the rip's tape apart), the lamps `lamp1`..`lamp3` and the stars
`star1`..`star6` hung as the pieces are, and the crowd: `crowd<i>` (body and stick, turned to face the stage) with
`crowd<i>_head` on its neck's hinge, and `card<i>`, a card cut round the figure of its front picture, its two pictures
printed on its faces (packed images on the base colour, so the bake carries them and a cel tone draws them).
Dressed as a coffee house (mkmmd.core.paper_theatre_coffee: `cafe.coffee`) the café has instead `boards`,
`brick_wall`, `window`, `pane`, `beam`, `chalkboard`, `shelf`, `table` and the audience's `table1`.., the bulbs
`bulb1`.. and the `plant` hung as the pieces are, the hole's pieces (always hidden), and per doll `doll<i>` with its
arms `doll<i>_arm_L` / `_R` (turned about y on its shoulders, their length seen from the front their scale z) and in
each fist its penlight `doll<i>_light_L` / `_R` (hidden while it is off).

The farm (mkmmd.core.paper_theatre_farm: `farm`) has no grass, hills, clouds or plain sun: `lawn_bits`, the rows
`grass1`..`grass4` (a shape key `flex` each: they sway), `hills1`..`hills3`, `barn` with the window's slip `window`,
`silo`, `pump` with its `wheel`, `tree`, `fence`, the `sun` on its stick with `sun_rays` and `tab`, its own `flies`,
the stars and the moon hung as the pieces are, and with `slider` the bracket `slider` and its `slider_knob` (keyed
on every frame, LINEAR, off the set's steps: a hand drags it)."""
import bpy
import numpy as np

from ....core import paper_theatre as PT
from ....core import paper_theatre_cafe as PC
from ....core import paper_theatre_farm as PF
from ....core import paper_theatre_office as PO
from ....core import paper_theatre_pond as PP
from ....core import shell as S
from ....core import shotstyle as SS
from ... import keys as K
from .. import shell as SH
from ..props import parent_cutout_mats as MT
from . import nightkit as NK
from . import paper_theatre_parts as P
from . import register

FLAT = "flat paper and card: a toy theatre"


def _lin(rgb):
    return tuple(SS.srgb_to_linear(float(c)) for c in rgb)


def _materials(name, colours):
    """mat_of(index) for the shell toolkit: the role's material, made on first use."""
    made = {}

    def mat_of(i):
        role = PT.MATS[i]
        if role not in made:
            c = _lin(colours[role])
            nm = f"{name}_{role}"
            if role == "brad":
                m = MT.brass(nm, c)
            elif role in ("thread", "pencil"):
                m, nb = NK.new_material(nm)
                nb.output(nb.principled((*c, 1.0), rough=0.75 if role == "thread" else 0.45,
                                        spec=0.3 if role == "thread" else 0.45))
                m.diffuse_color = (*c, 1.0)
            elif role == "tape":
                m = MT.paper(nm, c, tuple(min(1.0, 1.05 * v) for v in c), rough=0.6, mottle=0.03, fleck=0.02, grain=0.05)
            else:
                m = MT.paper(nm, c, tuple(min(1.0, 1.12 * v + 0.02) for v in c))
            made[role] = m
        return made[role]
    return mat_of


def _empty(name, coll, parent, loc):
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old)
    o = bpy.data.objects.new(name, None)
    o.empty_display_size = 0.15
    coll.objects.link(o)
    o.parent = parent
    o.location = loc
    o.rotation_mode = "XYZ"
    return o


def _flex(o, offsets):
    """A shape key `flex` on the object: its vertices moved by `offsets` at value 1 (keyed between -1 and 1)."""
    o.shape_key_add(name="Basis", from_mix=False)
    k = o.shape_key_add(name="flex", from_mix=False)
    k.slider_min, k.slider_max = -1.0, 1.0
    co = np.empty(len(o.data.vertices) * 3, np.float32)
    o.data.vertices.foreach_get("co", co)
    k.data.foreach_set("co", (co.reshape(-1, 3) + np.asarray(offsets, np.float32)).ravel())
    return k


def _key_hidden(o, frames, hidden, viewport=True):
    """hide_render (and hide_viewport) keyed CONSTANT where `hidden` changes (and on the first frame). A flipbook keys
    hide_render alone: an object off in the viewport is not evaluated, and the bake checks its shape there."""
    hidden = np.asarray(hidden, bool)
    at = np.concatenate([[0], np.flatnonzero(hidden[1:] != hidden[:-1]) + 1])
    for attr in ("hide_render", "hide_viewport") if viewport else ("hide_render",):
        setattr(o, attr, bool(hidden[0]))
        K.set_fcurve(o, attr, 0, np.asarray(frames, float)[at], hidden[at].astype(float), interp="CONSTANT")


def _flipbook(o, shapes, index, frames, interp):
    """A flipbook on the mesh object `o`, whose mesh is `shapes[index[0]]`: a shape key `f<k>` for every other shape (n,
    3 positions in its own frame), each at 1 on the keys `index` shows it and 0 elsewhere (only where it changes, and
    beside a change when LINEAR, so the blend runs from one key to the next)."""
    basis = int(index[0])
    o.shape_key_add(name="Basis", from_mix=False)
    frames = np.asarray(frames, float)
    for k, V in enumerate(shapes):
        if k == basis:
            continue
        kb = o.shape_key_add(name=f"f{k}", from_mix=False)
        kb.slider_min, kb.slider_max = 0.0, 1.0
        kb.data.foreach_set("co", np.asarray(V, np.float32).ravel())
        v = (np.asarray(index) == k).astype(float)
        ch = np.concatenate([[True], v[1:] != v[:-1]])
        if interp != "CONSTANT":
            ch = ch | np.concatenate([v[:-1] != v[1:], [True]])
        K.set_fcurve(o.data.shape_keys, f'key_blocks["f{k}"].value', 0, frames[ch], v[ch], interp=interp)


@register("paper_theatre")
def paper_theatre(name, coll, root, spec, palette):
    """spec: the [[set]] table (mkmmd.core.paper_theatre.DEFAULTS: arrive, stagger, step, step_from, sun_rpm, swing,
    twist, seed, colors, width, height, depth, the pond's pond, panorama, rise, night, moon, loose, sun, day, house,
    the café's cafe and the farm's farm); an unknown key is an error that lists the known ones."""
    opts = PT.options(spec)
    colours = PT.colours(opts, palette)
    lay, extra = PT.scene(opts)
    cafe = extra if opts["cafe"] is not None else None
    farm = extra if opts["farm"] is not None else None
    office = extra if opts["office"] is not None else None
    pond = None if (cafe is not None or farm is not None or office is not None) else extra
    sc = bpy.context.scene
    f0 = float(sc.get("mk_frame0", sc.frame_start))
    fps = sc.render.fps / sc.render.fps_base
    frames, times, interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps, opts["step"], opts["step_from"])
    times = PT.held(opts, times)                         # a `still` window holds every channel on its first pose
    if cafe is not None:
        made = PC.objects(name, lay, cafe)
    elif farm is not None:
        made = PF.objects(name, lay, farm)
    elif office is not None:
        made = PO.objects(name, lay, office)
    else:
        made = PT.objects(name, lay) if pond is None else PP.objects(name, lay, pond)
    for nm in made:                                       # a rebuild in the session
        SH.purge(nm)
    mat_of = _materials(name, colours)
    seed = opts["seed"]
    obs = {}
    for part in lay.statics:
        o = SH.mesh_object(f"{name}_{part.name}", P.part_mesh(part, seed), coll, root, mat_of, loc=part.at,
                           rot=(0.0, 0.0, part.special.get("yaw", 0.0)))
        o.rotation_mode = "XYZ"
        obs[part.name] = SH.exempt(o, FLAT)
    pro, at = lay.frame
    carrier = _empty(f"{name}_frame", coll, root, at)
    obs["frame"] = carrier
    mesh, flex = P.proscenium_mesh(pro, seed, float(pro.special["flex_height"]))
    o = SH.exempt(SH.mesh_object(f"{name}_proscenium", mesh, coll, carrier, mat_of), FLAT)
    _flex(o, flex)
    obs["proscenium"] = o
    for c in lay.curtains:
        mesh, flex = P.curtain_mesh(c, P.seed_of(seed, c.name))
        o = SH.exempt(SH.mesh_object(f"{name}_{c.name}", mesh, coll, carrier, mat_of, loc=c.hinge), FLAT)
        o.rotation_mode = "XYZ"
        _flex(o, flex)
        obs[c.name] = o
    for h in lay.hangs:
        piv = _empty(f"{name}_{h.name}_hang", coll, root, h.anchor)
        piece = SH.exempt(SH.mesh_object(f"{name}_{h.name}", P.part_mesh(h.part, seed), coll, piv, mat_of,
                                         loc=(0.0, 0.0, -h.length)), FLAT)
        piece.rotation_mode = "XYZ"
        th = SH.mesh_object(f"{name}_{h.name}_thread", P.thread(), coll, piv, mat_of)
        th.scale = (1.0, 1.0, h.length)
        obs.update({f"{h.name}_hang": piv, h.name: piece, f"{h.name}_thread": th})

    if cafe is not None:
        channels, hidden, flips = PC.motion(opts, lay, cafe, times)
        shapes = _cafe(name, coll, root, cafe, seed, mat_of, obs, flips, colours)
    elif farm is not None:
        channels, hidden, flips = PF.motion(opts, lay, farm, times)
        shapes = _farm(opts, farm, obs, sc, f0, fps)
    elif office is not None:
        channels, hidden, flips = PO.motion(opts, lay, office, times)
        shapes = _office(name, coll, root, office, opts, seed, mat_of, obs, flips, colours)
    elif pond is None:
        channels, hidden = PT.motion(opts, lay, times)
        flips, shapes = {}, {}
    else:
        channels, hidden, flips = PP.motion(opts, lay, pond, times)
        shapes = _pond(name, coll, root, carrier, pond, seed, mat_of, obs, flips)
    for ch in channels:
        o = obs[ch.object]
        if ch.path.startswith("shape:"):
            K.set_fcurve(o.data.shape_keys, f'key_blocks["{ch.path[6:]}"].value', 0, frames, ch.values, interp=interp)
        else:
            K.set_fcurve(o, ch.path, ch.index, frames, ch.values, interp=interp)
    for nm, hid in hidden.items():
        _key_hidden(obs[nm], frames, hid, viewport=nm not in flips)
    if pond is not None and opts["house"] is not None:
        _house(opts, pond, obs, frames, hidden, flips, f0, fps, sc.frame_start)
    for nm, (states, index) in flips.items():
        if len(states) > 1:
            _flipbook(obs[nm], [shapes[nm](s) for s in states], index, frames, interp)
    card = PT.card(name, opts, lay, extra)
    ride = opts["pond"]["ride"] if pond is not None and opts["pond"] is not None else None
    if ride:                                              # the main pad bobs with what she lies on, within the water's
        when = opts["pond"]["ride_when"]                  # give (its top at z = 0 on the lane): the props stage ties it
        card["ride"] = [{"object": f"{name}_pad1", "target": ride, "axes": "z", "frames": [float(f) for f in frames],
                         "influence": [1.0 if when is None or any(a <= t < b for a, b in when) else 0.0 for t in times],
                         "limit": {"z": [-PP.RIDE_GIVE, PP.RIDE_GIVE]}}]       # once that exists (docs/design.md: Sets)
    return card


def _house(opts, pond, obs, frames, hidden, flips, f0, fps, start):
    """With `house`: everything but the water and what floats on it is hidden outside the house's windows, switching on
    the cut frames themselves; the cover water shows only then. Each object's own hiding (on the set's steps) holds
    while the house is there."""
    ks, gone = PP.house_keys(opts, f0, fps, start)
    keep = PP.keeps(pond)
    frames = np.asarray(frames, float)
    for nm, o in obs.items():
        if o.type != "MESH" or (nm in keep and nm != "cover"):
            continue
        own = np.asarray(hidden.get(nm, np.zeros(len(frames), bool)), bool)
        keys = np.unique(np.concatenate([frames, ks]))
        i = np.clip(np.searchsorted(frames, keys, side="right") - 1, 0, None)
        g = gone[np.clip(np.searchsorted(ks, keys, side="right") - 1, 0, None)]
        _key_hidden(o, keys, ~g if nm == "cover" else (own[i] | g), viewport=nm not in flips)


def _cafe(name, coll, root, cafe, seed, mat_of, obs, flips, colours):
    """The café's moving objects (mkmmd.core.paper_theatre_cafe) into `obs`: the patch over the hole (and with a stage
    its tape apart), the hole's flaps and rim (a flipbook made in the shape its first key shows), the strip of tape
    (its origin its middle, lying on the border) and with a stage its crowd (`_stage`); returns {flipbook object:
    shape(state) -> its positions}."""
    from mathutils import Matrix
    obs["patch"] = SH.exempt(SH.mesh_object(f"{name}_patch", P.part_mesh(cafe.patch, seed), coll, root, mat_of), FLAT)
    if cafe.patch_tape is not None:
        obs["patch_tape"] = SH.exempt(SH.mesh_object(f"{name}_patch_tape", P.part_mesh(cafe.patch_tape, seed), coll,
                                                     root, mat_of), "masking tape: flat by nature")
    mesh, positions = P.flaps_mesh(cafe, seed)
    states, index = flips["flaps"]
    shut = S.Mesh(positions(states[int(index[0])]), mesh.Q, mesh.T, mesh.Qm, mesh.Tm)
    obs["flaps"] = SH.exempt(SH.mesh_object(f"{name}_flaps", shut, coll, root, mat_of), FLAT)
    o = SH.exempt(SH.mesh_object(f"{name}_slap", P.part_mesh(cafe.slap, seed), coll, root, mat_of,
                                 loc=cafe.slap_rest), "masking tape: flat by nature")
    o.rotation_mode = "XYZ"
    o.rotation_euler = Matrix([list(r) for r in cafe.slap_R]).to_euler("XYZ")
    obs["slap"] = o
    if cafe.stage is not None:
        _stage(name, coll, root, cafe.stage, seed, mat_of, obs, colours["card_edge"])
    if cafe.coffee is not None:
        _coffee(name, coll, root, cafe.coffee, seed, mat_of, obs)
    return {"flaps": positions}


def _coffee(name, coll, root, coffee, seed, mat_of, obs):
    """The coffee house's audience (mkmmd.core.paper_theatre_coffee) into `obs`: each doll an object on its seat line,
    its arms objects on its shoulders (turned about y, their length seen from the front their scale z), the penlight in
    each fist an object under its arm (its origin at the fist)."""
    for d in coffee.dolls:
        o = SH.exempt(SH.mesh_object(f"{name}_{d.name}", P.part_mesh(d.body, seed), coll, root, mat_of, loc=d.at), FLAT)
        o.rotation_mode = "XYZ"
        obs[d.name] = o
        for side in ("L", "R"):
            arm = SH.exempt(SH.mesh_object(f"{name}_{d.name}_arm_{side}", P.part_mesh(d.arms[side], seed), coll, o,
                                           mat_of, loc=d.shoulders[side]), FLAT)
            arm.rotation_mode = "XYZ"
            obs[f"{d.name}_arm_{side}"] = arm
            if side in d.lights:                          # the light in the doll's inner hand
                obs[f"{d.name}_light_{side}"] = SH.exempt(SH.mesh_object(
                    f"{name}_{d.name}_light_{side}", P.part_mesh(d.lights[side], seed), coll, arm, mat_of,
                    loc=d.fist), FLAT)


def _stage(name, coll, root, stage, seed, mat_of, obs, paper):
    """The café stage's crowd (mkmmd.core.paper_theatre_stage) into `obs`: each figure an object on its seat line
    turned to face the stage (its bob and lean are keyed on it), a patron's head an object on its neck's hinge under
    it; a picture card cut round its pictures' figure (`paper`: the card's colour, display RGB)."""
    from ...runtime import CTX
    project = (CTX.get("project") or {}).get("root")
    for f in stage.figures:
        if f.kind == "patron":
            o = SH.exempt(SH.mesh_object(f"{name}_{f.name}", P.part_mesh(f.part, seed), coll, root, mat_of, loc=f.at,
                                         rot=(0.0, 0.0, 180.0)), FLAT)
            o.rotation_mode = "XYZ"
            h = SH.exempt(SH.mesh_object(f"{name}_{f.name}_head", P.part_mesh(f.head, seed), coll, o, mat_of,
                                         loc=f.neck), FLAT)
            h.rotation_mode = "XYZ"
            obs[f.name], obs[f.name + "_head"] = o, h
            continue
        mesh, mats = _picture_card(name, f, seed, project, mat_of, paper)
        own = len(PT.MATS)                                 # the card's three materials after the roles'
        mesh = S.merge([S.Mesh(mesh.V, mesh.Q, mesh.T, mesh.Qm + own, mesh.Tm + own, UV=mesh.UV),
                        P.part_mesh(f.part, seed)])
        o = SH.exempt(SH.mesh_object(f"{name}_{f.name}", mesh, coll, root,
                                     lambda i: mats[i - own] if i >= own else mat_of(i), loc=f.at,
                                     rot=(0.0, 0.0, 180.0)), FLAT)
        o.rotation_mode = "XYZ"
        obs[f.name] = o


def _picture_card(name, f, seed, project, mat_of, paper):
    """A card that shows a picture (a figure of the crowd): `f.picture` (front, back, info, seat, strict; paths
    project-relative, absolute or ~/...): two pictures of one size, the figure cut out and her seat on the bottom edge;
    the info json's `metres_per_px` and `axis_column` scale the card and stand her axis on the stick (without it: the
    card `f.height` m tall, her axis the figure's middle). The card is cut round the front's figure and the back's
    mirrored, grown by a rim of white card; each picture printed on its face over the card's paper, the back's flipped
    left to right (seen from behind as drawn); its cut edge the set's `card_edge`. (Mesh with materials 0 front, 1
    back, 2 edge; [the three materials])."""
    import json
    import os
    from pathlib import Path

    from ....core import paper_theatre_stage as PS

    def where(p):
        p = Path(p).expanduser()
        return p if p.is_absolute() else Path(project or os.getcwd()) / p
    front_p, back_p, info_p, _seat, strict = f.picture
    pics = []
    for p in (where(front_p), where(back_p)):
        if not p.is_file():
            raise PT.TheatreError(f"paper_theatre {name!r}: cafe.stage.cards: {p} does not exist")
        img = bpy.data.images.load(str(p), check_existing=False)
        w, h = img.size
        if min(w, h) < 2:
            raise PT.TheatreError(f"paper_theatre {name!r}: cafe.stage.cards: Blender cannot read {p}")
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        pics.append(px.reshape(h, w, 4)[::-1])            # row 0 its top
    front, back = pics
    info = None if info_p is None else where(info_p)
    if info is not None and info.is_file():
        d = json.loads(info.read_text(encoding="utf-8"))
        try:
            mpp, axis = float(d["metres_per_px"]), float(d["axis_column"])
        except (KeyError, TypeError, ValueError):
            raise PT.TheatreError(f"paper_theatre {name!r}: cafe.stage.cards: {info} has no metres_per_px and "
                                  f"axis_column") from None
    elif info is not None and strict:
        raise PT.TheatreError(f"paper_theatre {name!r}: cafe.stage.cards: {info} does not exist")
    else:
        mpp, axis = PS.card_scale(front[..., 3], f.height)
    outline = PS.card_outline(front[..., 3], back[..., 3], mpp, axis)
    plate = PT._plate("card_edge", outline, -0.0015, 0.003, PT.SNIP_FINE)
    mesh = P.card_mesh(plate, P.seed_of(seed, f.name), lambda V: PS.card_uv(V, mpp, axis, front.shape[:2]),
                       lambda V: PS.card_uv(V, mpp, axis, back.shape[:2], back=True))
    mats = [_print(f"{name}_{f.name}_front", PS.on_card(front, paper)),
            _print(f"{name}_{f.name}_back", PS.on_card(back, paper)), mat_of(PT.MATS.index("card_edge"))]
    return mesh, mats


def _print(name, rgba):
    """A picture printed on card: the image (rows from the top, sRGB) packed, on the Principled BSDF's base colour
    straight from it (so the bake carries it as the glb's base texture and a cel tone draws its own colours)."""
    old = bpy.data.images.get(name)
    if old is not None:
        bpy.data.images.remove(old)
    h, w = rgba.shape[:2]
    img = bpy.data.images.new(name, w, h, alpha=True)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(np.ascontiguousarray(rgba[::-1], np.float32).ravel())
    img.pack()
    m, nb = NK.new_material(name)
    uv = nb.node("ShaderNodeUVMap", uv_map="UVMap")
    tex = nb.node("ShaderNodeTexImage", {"Vector": uv.outputs[0]}, image=img, interpolation="Linear",
                  extension="EXTEND")
    nb.output(nb.principled(tex.outputs["Color"], rough=0.8, spec=0.25))
    m.node_tree.nodes.active = tex
    c = np.asarray(rgba)[..., :3].reshape(-1, 3).mean(0)
    m.diffuse_color = (*(float(SS.srgb_to_linear(float(v))) for v in c), 1.0)
    return m


def _office(name, coll, root, office, opts, seed, mat_of, obs, flips, colours):
    """The office's moving objects (mkmmd.core.paper_theatre_office) into `obs`: the flip chart's sheets and the list's
    check marks (flipbooks of the sheet's poses, turned with the easel), the stamped papers on the pile (each its
    hanamaru under it, hidden until its stamp), the chart's line (a flipbook of how much is drawn) and the picture
    printed in its frame; returns {flipbook object: shape(state) -> its positions}."""
    from ....core import paper_theatre_stage as PS
    shapes = {}
    ex, ey, yaw, _lean = PO.EASEL
    for s in office.sheets + office.ticks:
        states, index = flips.get(s.name, ([0], np.zeros(1, int)))
        mesh = S.Mesh(PO.sheet_positions(s, states[int(index[0])]), s.mesh.Q, s.mesh.T, s.mesh.Qm, s.mesh.Tm)
        o = SH.exempt(SH.mesh_object(f"{name}_{s.name}", mesh, coll, root, mat_of, loc=(ex, ey, 0.0),
                                     rot=(0.0, 0.0, yaw)), FLAT)
        o.rotation_mode = "XYZ"
        obs[s.name] = o
        shapes[s.name] = lambda pose, s=s: PO.sheet_positions(s, pose)
    for k, p in enumerate(office.papers):
        o = SH.exempt(SH.mesh_object(f"{name}_{p.name}", p.mesh, coll, root, mat_of, loc=p.rest), FLAT)
        o.rotation_mode = "XYZ"
        obs[p.name] = o
        obs[f"mark{k + 1}"] = SH.exempt(SH.mesh_object(f"{name}_mark{k + 1}", p.mark, coll, o, mat_of),
                                        "red pen on paper: flat by nature")
    keys = opts["office"]["line"]
    if keys is not None:
        states, index = flips["line"]
        o = SH.exempt(SH.mesh_object(f"{name}_line", PO.line_mesh(keys, states[int(index[0])]), coll, root, mat_of),
                      "red pen on paper: flat by nature")
        obs["line"] = o
        shapes["line"] = lambda p: PO.line_mesh(keys, p).V
    if office.picture is not None:
        import os
        from pathlib import Path

        from ...runtime import CTX
        project = (CTX.get("project") or {}).get("root")
        path = Path(opts["office"]["picture"]).expanduser()
        path = path if path.is_absolute() else Path(project or os.getcwd()) / path
        if not path.is_file():
            raise PT.TheatreError(f"paper_theatre {name!r}: office.picture: {path} does not exist")
        img = bpy.data.images.load(str(path), check_existing=False)
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        bpy.data.images.remove(img)
        rgba = px.reshape(h, w, 4)[::-1]
        plate = office.picture
        x0, z0 = plate.outline.min(0)
        x1, z1 = plate.outline.max(0)

        def uv(V):
            return np.stack([np.clip((V[:, 0] - x0) / (x1 - x0), 0, 1), np.clip((V[:, 2] - z0) / (z1 - z0), 0, 1)], 1)
        mesh = P.card_mesh(plate, P.seed_of(seed, "picture"), uv, uv)
        art = _print(f"{name}_picture", PS.on_card(rgba, colours["pic"]))
        own = len(PT.MATS)
        mesh = S.Mesh(mesh.V, mesh.Q, mesh.T, mesh.Qm + own, mesh.Tm + own, UV=mesh.UV)
        mats = [art, art, mat_of(PT.MATS.index("frame"))]
        obs["picture"] = SH.exempt(SH.mesh_object(f"{name}_picture", mesh, coll, root, lambda i: mats[i - own]), FLAT)
    for k, p in PO.easel_marks().items():                 # use points that go with the flip chart
        obs[f"easel_{k}"] = _empty(f"{name}_easel_{k}", coll, obs["easel"], tuple(float(v) for v in p))
    sc = bpy.context.scene
    places = PO.easel_frames(opts["office"], float(sc.get("mk_frame0", sc.frame_start)),
                             sc.render.fps / sc.render.fps_base)
    if len(places) > 1:                                   # cheated between shots: it jumps ON each key's own frame
        at = {float(sc.frame_start): places[0][1:]}
        for p in places[1:]:
            at[max(float(p[0]), float(sc.frame_start))] = p[1:]
        frames = sorted(at)
        places = [(f,) + tuple(at[f]) for f in frames]
        for o in [obs["easel"]] + [obs[s.name] for s in office.sheets + office.ticks]:
            o.rotation_mode = "XYZ"
            for i, j in ((0, 1), (1, 2), (2, 4)):
                K.set_fcurve(o, "location", i, frames, [p[j] for p in places], interp="CONSTANT")
            K.set_fcurve(o, "rotation_euler", 2, frames, [float(np.radians(p[3])) for p in places],
                         interp="CONSTANT")
    return shapes


def _farm(opts, farm, obs, sc, f0, fps):
    """The farm's own keys (mkmmd.core.paper_theatre_farm): a shape key `flex` on each row of grass (its sway, keyed
    with the set's motion), and the slider's knob keyed on every frame, LINEAR (a hand drags it, off the set's
    steps). No flipbooks."""
    for r in farm.rows:
        o = obs[r.name]
        co = np.empty(len(o.data.vertices) * 3, np.float32)
        o.data.vertices.foreach_get("co", co)
        _flex(o, PF.sway_offsets(r, co.reshape(-1, 3)))
    frames, times, _interp = PT.key_times(sc.frame_start, sc.frame_end, f0, fps)
    for ch in PF.slider_channels(opts, farm, times):
        K.set_fcurve(obs[ch.object], ch.path, ch.index, frames, ch.values, interp="LINEAR")
    return {}


def _pond(name, coll, root, carrier, pond, seed, mat_of, obs, flips):
    """The pond's objects (mkmmd.core.paper_theatre_pond) into `obs`; returns {flipbook object: shape(state) -> its
    positions}. A flipbook object's mesh is made in the shape its first key shows (the flipbook's basis)."""
    def mesh_ob(nm, mesh, parent, loc=(0.0, 0.0, 0.0)):
        o = SH.exempt(SH.mesh_object(f"{name}_{nm}", mesh, coll, parent, mat_of, loc=loc), FLAT)
        o.rotation_mode = "XYZ"
        obs[nm] = o
        return o

    def flip_ob(nm, mesh, shape, parent, loc):
        states, index = flips[nm]
        mesh_ob(nm, S.Mesh(shape(states[int(index[0])]), mesh.Q, mesh.T, mesh.Qm, mesh.Tm), parent, loc)
        shapes[nm] = shape
    shapes = {}
    for r in pond.rows:
        mesh_ob(r.name, P.part_mesh(r.part, seed), root, (0.0, 0.0, pond.lift))
    for w in pond.wings:
        mesh_ob(w.name, P.part_mesh(w, seed), root, (0.0, 0.0, pond.lift))
    if pond.lane:
        lane = _empty(f"{name}_lane", coll, root, (0.0, 0.0, 0.0))
        obs["lane"] = lane
        for p in pond.lane:
            loc = (p.x, p.y, 0.0) if p.kind == "pad" else (p.x, 0.0, pond.lift)
            mesh_ob(p.name, P.part_mesh(p.part, seed), lane, loc)
        for li in pond.lilies:
            mesh, positions = P.lily_mesh(li, seed)
            flip_ob(li.name, mesh, positions, lane, (li.x, li.y, li.z))
    if pond.tab is not None:
        mesh_ob("tab", P.part_mesh(pond.tab, seed), root, pond.tab_at)
    if pond.crank is not None:
        crank = mesh_ob("crank", P.part_mesh(pond.crank, seed), carrier, pond.crank_at)
        mesh_ob("crank_knob", P.part_mesh(pond.knob, seed), crank, pond.knob.at)
        for half in pond.halves:
            unrolled = P.half_mesh(half, seed)
            flip_ob(half.name, unrolled, lambda d, V=unrolled.V: PP.wind(V, d, pond.sky), root, (0.0, 0.0, pond.lift))
    for s in pond.strokes:
        mesh, positions = P.stroke_mesh(s, pond.sky)
        flip_ob(s.name, mesh, positions, root, (0.0, 0.0, pond.lift))
    for rp in pond.ripples:                               # on the water round the main pad, riding the lane
        mesh, positions = P.ripple_mesh(rp, PP.RIPPLE[3])
        flip_ob(rp.name, mesh, positions, obs["lane"], (PP.PAD_X, 0.0, -PP.W0 + 0.0004))
    return shapes
