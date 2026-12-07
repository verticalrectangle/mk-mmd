"""The quad insert, bpy-free and numpy-free (docs/design.md: Transitions and inserts): `[[insert]] shape = "quad"`, a window
pinned to four points of the scene (an opening in a thing of the host shot: a toy theatre's, a doorway, a picture frame),
projected through the host shot's camera on every frame, showing another shot of the cut in perspective, under what of
the host stands in front of it, with a hairline of shadow inside its top and left edges. `out = "dive"` pushes the host's
camera into the opening until the other shot is the whole frame, on the window's last frame, where the cut goes to it;
`in = "dive"` pulls it back out from there. This module checks it, names the plates and points it reads, adds the plate
shot of the widened view (`add_wide_shots`, run as the project is read), keys the dive into the host's camera (`dive`,
from mkmmd/blender/build/shots.py) and works each frame's op out for mkr-post (`op`: mkr/mkr-post/src/fx/quad.rs draws).

    corners                     four points: the opening's top left, top right, bottom right, bottom left as the host's
                                camera sees it, a flat convex quad (its plane faces that camera); each a world point
                                [x, y, z] or {prop, point}: a point in a prop's own frame (a card's anchor), placed as
                                the [[prop]] places its root (`at`, `yaw` / `rot`, `scale`), so the opening moves with it
    shot                        the shot it shows: any [[shot]] (in the cut, or plate = true) but the host
    front                       object patterns of the host standing in front of the opening: their coverage through the
                                host's camera (the figure layer i<j>f) lies over the picture (default none)
    shadow                      {width, dark, color}: the hairline inside the top and left edges, px at 1080 on the short
                                side (default 3), its darkness at the edge 0..1 (0.35), toward `color` (default `text`);
                                false: none
    out, in                     "dive": the host's camera pushes in through the window's last `dive.dur` seconds (out) or
                                pulls back from its first (in); "cut" (default): it does not move for the insert
    dive                        {dur, ease}: seconds (default the whole window) and ease (out: "in", in: "out")

The picture. The opening is seldom the frame's shape (a stage's opening is wide, the frame may be tall), so it shows the
shot's camera widened to the opening's aspect: the same height of view and more width (or the same width and more height
for an opening taller than the frame). `add_wide_shots` adds that camera as the plate shot `<shot>__wide` (`wide_name`):
the shot's own spec with its focal length divided by `s` = the opening's aspect over the frame's (lens, keys, a solved
`frame`'s fill, its lens shift likewise), so its middle 1/s is exactly the shot's own frame. mkr-post samples the wide
plate, and the shot's own plate (the narrow one) inside the middle where the wide one would be magnified (only the dive's
frames demand it): on the fill pose the window's picture is the shot's own frame pixel for pixel.

The fill pose: on the opening's axis (through its centre, square to its plane), looking at its centre, its top edge up,
at the distance where the narrow middle (the opening's height for a wide opening) is the frame's height through the host's
lens on that frame. The dive moves the camera from its own pose to it: the offset from the opening's centre turns toward
the axis and shrinks geometrically (the opening grows at an even rate in the eased time), the aim slides to the centre,
the roll to the opening's; the lens is the host's own."""
import math

from . import tween as TW

KEYS = {"from", "to", "shot", "shape", "corners", "front", "shadow", "out", "in", "dive", "inset"}
SHADOW = {"width": 3.0, "dark": 0.35}       # px at 1080 on the short side; darkness at the edge (colour: the darkest)
MOVES = ("cut", "dive")
WIDE = "__wide"                             # the widened view's plate shot is the shot's name and this
NARROW_FULL = 0.75                          # the wide plate magnified past 1/this: the narrow plate wholly (shader)
SHADOW_FADE = (0.55, 0.9)                   # the opening's height over the frame's: the hairline fades out across
SENSOR = 36.0                               # mm on the image's long side (every camera's sensor fit)


def _error(msg):
    from . import transition as TR      # transition imports this module; its helpers are all there by the time it runs
    return TR.TransitionError(msg)


def _vec(v, what):
    if not (isinstance(v, (list, tuple)) and len(v) == 3):
        raise _error(f"{what} = {v!r}: expected [x, y, z]")
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        raise _error(f"{what} = {v!r}: expected numbers") from None


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def mul(a, k):
    return [a[0] * k, a[1] * k, a[2] * k]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    if n < 1e-12:
        raise _error("corners: the quad has no area or crosses itself")
    return mul(a, 1.0 / n)


def frame_of(c):
    """The opening's frame from its corners: {centre, right, up, normal (toward the viewer), width, height} (metres; the
    width and height the means of opposite sides)."""
    tl, tr, br, bl = c
    centre = mul(add(add(tl, tr), add(br, bl)), 0.25)
    right = unit(sub(add(tr, br), add(tl, bl)))
    up = sub(add(tl, tr), add(bl, br))
    up = unit(sub(up, mul(right, dot(up, right))))
    normal = cross(right, up)                 # right x up: out of the front, toward whoever sees it the right way round
    width = 0.5 * (norm(sub(tr, tl)) + norm(sub(br, bl)))
    height = 0.5 * (norm(sub(tl, bl)) + norm(sub(tr, br)))
    return {"centre": centre, "right": right, "up": up, "normal": normal, "width": width, "height": height}


def _corner(v, what):
    """A corner as given: a world point [x, y, z], or {prop, point}: a point in a prop's own frame."""
    if isinstance(v, dict):
        if set(v) != {"prop", "point"} or not isinstance(v["prop"], str):
            raise _error(f"{what} = {v!r}: expected [x, y, z] or {{prop, point}}")
        return {"prop": v["prop"], "point": _vec(v["point"], f"{what}.point")}
    return _vec(v, what)


def _rotation(prop):
    """The 3 x 3 rotation of a [[prop]]'s root: `rot` (degrees, Euler XYZ as Blender's) or `yaw` (about Z)."""
    rx, ry, rz = (math.radians(float(a)) for a in prop["rot"]) if prop.get("rot") is not None else \
        (0.0, 0.0, math.radians(float(prop.get("yaw", 0.0))))
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return [[cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz],          # Rz @ Ry @ Rx
            [cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz],
            [-sy, sx * cy, cx * cy]]


PLACED = ("place", "parent", "wear", "attach", "anchor_to", "mount")   # a root not where at / rot / scale put it


def world_corners(corners, data, what="corners"):
    """The four corners as world points: a prop's point through its root as mk.toml places it (`at`, `yaw` or `rot`,
    `scale`), so a move of the prop moves the opening with it."""
    props = {p.get("name"): p for p in (data or {}).get("prop") or [] if isinstance(p, dict)}
    out = []
    for i, c in enumerate(corners):
        if not isinstance(c, dict):
            out.append(list(c))
            continue
        p = props.get(c["prop"])
        if p is None:
            raise _error(f"{what}[{i}]: no [[prop]] named {c['prop']!r}")
        moved = [k for k in PLACED if p.get(k) is not None]
        if moved or not isinstance(p.get("at", [0, 0, 0]), (list, tuple)):
            raise _error(f"{what}[{i}]: prop {c['prop']!r} is placed by {moved[0] if moved else 'a path'}, not by `at`, "
                         f"`yaw` / `rot` and `scale`: give the corners as world points")
        at, k, r = [float(x) for x in p.get("at", (0, 0, 0))], float(p.get("scale", 1.0)), _rotation(p)
        q = c["point"]
        out.append([at[j] + k * (r[j][0] * q[0] + r[j][1] * q[1] + r[j][2] * q[2]) for j in range(3)])
    return out


def place(ins, data, what):
    """The insert's corners as world points (world_corners; what was given kept as `anchors`), checked: a flat convex
    quad wound top left, top right, bottom right, bottom left as its viewer sees it."""
    ins["anchors"] = ins["corners"]
    ins["corners"] = c = world_corners(ins["corners"], data, f"{what}: corners")
    fr = frame_of(c)
    if fr["width"] <= 1e-4 or fr["height"] <= 1e-4:
        raise _error(f"{what}: corners: the quad has no area")
    off = max(abs(dot(sub(p, fr["centre"]), fr["normal"])) for p in c)
    if off > 0.01 * max(fr["width"], fr["height"]):
        raise _error(f"{what}: corners: not flat ({off:.4f} m off the quad's plane)")
    for i in range(4):
        a, b, d = c[i], c[(i + 1) % 4], c[(i + 2) % 4]
        if dot(cross(sub(b, a), sub(d, b)), fr["normal"]) >= 0:
            raise _error(f"{what}: corners: expected a convex quad in the order top left, top right, bottom right, "
                         f"bottom left as its viewer sees it")


def normalize(spec, palette, what):
    """One `[[insert]] shape = "quad"` with its defaults, colours resolved."""
    from . import transition as TR
    TR._unknown(spec, KEYS, what)
    for k in ("from", "to", "shot", "corners"):
        if k not in spec:
            raise _error(f"{what}: needs `{k}`")
    out = {"from": float(spec["from"]), "to": float(spec["to"]), "shot": str(spec["shot"]), "shape": "quad"}
    if out["to"] <= out["from"]:
        raise _error(f"{what}: `to` must come after `from`")
    c = spec["corners"]
    if not (isinstance(c, (list, tuple)) and len(c) == 4):
        raise _error(f"{what}: corners = {c!r}: expected four points (top left, top right, bottom right, bottom left)")
    out["corners"] = [_corner(p, f"{what}: corners[{i}]") for i, p in enumerate(c)]
    front = spec.get("front", [])
    if isinstance(front, str):
        front = [front]
    if not (isinstance(front, list) and all(isinstance(p, str) and p for p in front)):
        raise _error(f"{what}: front = {front!r}: expected object patterns")
    out["front"] = list(front)
    out["inset"] = float(spec.get("inset", 0.0))
    if not 0.0 <= out["inset"] < 0.5:
        raise _error(f"{what}: inset = {out['inset']}: a share of the opening's height in [0, 0.5)")
    sh = spec.get("shadow", {})
    if sh is False:
        out["shadow"] = None
    else:
        if not isinstance(sh, dict):
            raise _error(f"{what}: shadow = {sh!r}: expected {{width, dark, color}} or false")
        TR._unknown(sh, {"width", "dark", "color"}, f"{what}: shadow")
        width, dark = float(sh.get("width", SHADOW["width"])), float(sh.get("dark", SHADOW["dark"]))
        if width <= 0 or not 0 <= dark <= 1:
            raise _error(f"{what}: shadow: width must be positive and dark in 0..1")
        out["shadow"] = {"width": width, "dark": dark,
                         "color": TR._colour(sh.get("color", "text"), palette, f"{what}: shadow.color")}
    for k in ("in", "out"):
        out[k] = spec.get(k, "cut")
        if out[k] not in MOVES:
            raise _error(f"{what}: {k} = {out[k]!r}, expected one of {MOVES}")
    if out["in"] == "dive" and out["out"] == "dive":
        raise _error(f"{what}: in = 'dive' and out = 'dive' together: one window dives one way")
    dv = spec.get("dive", {})
    if not isinstance(dv, dict):
        raise _error(f"{what}: dive = {dv!r}: expected {{dur, ease}}")
    TR._unknown(dv, {"dur", "ease"}, f"{what}: dive")
    if dv and "dive" not in (out["in"], out["out"]):
        raise _error(f"{what}: `dive` without in = 'dive' or out = 'dive'")
    out["dive"] = {"dur": float(dv["dur"]) if "dur" in dv else out["to"] - out["from"],
                   "ease": dv.get("ease", "out" if out["in"] == "dive" else "in")}
    if out["dive"]["ease"] not in TW.EASES:
        raise _error(f"{what}: dive.ease = {out['dive']['ease']!r}, expected one of {TW.EASES}")
    if out["dive"]["dur"] <= 0:
        raise _error(f"{what}: dive.dur must be positive")
    return out


def frames(ins, what, f0, f1, fps, cuts, host):
    """{n_dive}: the dive's frames, checked against the window and the cut: out = "dive" goes into the shot that starts
    at `to`, in = "dive" comes out of the shot that ends at `from` (the host's own start)."""
    if "dive" not in (ins["in"], ins["out"]):
        return {"n_dive": 0}
    n = int(round(ins["dive"]["dur"] * fps))
    if n < 2 or n > f1 - f0:
        raise _error(f"{what}: dive.dur = {ins['dive']['dur']} s is {n} frames: at least 2 and no more than the window's "
                     f"{f1 - f0}")
    if ins["out"] == "dive":
        starts = [c for c in cuts if c["from"] == f1]
        if not starts or starts[0]["name"] != ins["shot"]:
            got = repr(starts[0]["name"]) if starts else "no shot starts there"
            raise _error(f"{what}: out = 'dive' ends on the shot that starts at `to` ({got}), so `shot` must be that "
                         f"shot, not {ins['shot']!r}")
    else:
        if f0 != host["from"]:
            raise _error(f"{what}: in = 'dive' pulls back from the cut: `from` must be the host shot's own start")
    return {"n_dive": n}


def wide_name(shot):
    """The plate shot of `shot`'s view widened to a quad's opening."""
    return f"{shot}{WIDE}"


def layout(corners, inset, size):
    """Where the shot's own frame lies in the opening, in its (u, v) (0..1 from its top left), for a `size` (w x h)
    output: {"c": [u, v] its middle, "h": [u, v] its half extents, "s": how much wider a view than the frame's the
    widened plate is}. The frame is the largest of the output's shape in the part of the opening below `inset` (a share
    of its height: what a valance hangs over), in that part's middle; the widened view is centred on it and reaches the
    opening's farthest edge on each axis."""
    fr = frame_of(corners)
    a, f = fr["width"] / fr["height"], size[0] / size[1]
    hv = (1.0 - inset) / 2.0                                  # the clear part's half height, in v
    hu = hv * f / a                                           # a frame that tall, in u
    if hu > 0.5:                                              # an opening narrower than the frame: as wide as it
        hu, hv = 0.5, 0.5 * a / f
    cu, cv = 0.5, inset + (1.0 - inset) / 2.0
    s = max(0.5 / hu, max(cv, 1.0 - cv) / hv)
    return {"c": [cu, cv], "h": [hu, hv], "s": s}


def layout_of(ins, size):
    return layout(ins["corners"], ins["inset"], size)


def _scaled_lens(sp, s):
    """A shot spec's camera with its focal length divided by `s` (lens, keys' lens, a solved frame's fill, shifts)."""
    out = dict(sp)
    out["lens"] = float(sp.get("lens", 35.0)) / s
    if isinstance(sp.get("keys"), list):
        out["keys"] = [dict(k, **({"lens": float(k["lens"]) / s} if "lens" in k else {}),
                            **({"shift": [float(x) / s for x in k["shift"]]} if "shift" in k else {}))
                       for k in sp["keys"]]
    if isinstance(sp.get("frame"), dict) and "subject" in sp["frame"]:
        out["frame"] = dict(sp["frame"], fill=float(sp["frame"].get("fill", 0.45)) / s)
    if sp.get("shift") is not None:
        out["shift"] = [float(x) / s for x in sp["shift"]]
    return out


def add_wide_shots(data):
    """Each quad insert's widened view as a plate shot (`wide_name`), added to `data["shot"]` in place, once per shot and
    widening; a shot that cannot be widened so (a fisheye, a framing solved by moving the camera) is left for the plan to
    refuse. Outputs of another shape widen by their own factor: the plate shot's `aspect.<output>` holds each one's lens."""
    inserts = data.get("insert")
    shots = data.get("shot")
    if not isinstance(inserts, list) or not isinstance(shots, list):
        return
    by_name = {s.get("name"): s for s in shots if isinstance(s, dict)}
    outs = [(o.get("name"), tuple(o.get("size", ()))) for o in data.get("output", []) if isinstance(o, dict)]
    if not outs:
        sc = data.get("scene") or {}
        outs = [("main", tuple(sc.get("resolution", (1920, 1080))))]
    for ins in inserts:
        if not isinstance(ins, dict) or ins.get("shape") != "quad":
            continue
        sp = by_name.get(ins.get("shot"))
        if sp is None or wide_name(sp["name"]) in by_name:
            continue
        try:
            c = world_corners([_corner(p, "corners") for p in ins.get("corners", [])], data)
            fr = frame_of(c)
        except Exception:               # noqa: BLE001 - the plan names what is wrong with the insert
            continue
        if len(c) != 4 or fr["height"] <= 0 or sp.get("fisheye"):
            continue
        if isinstance(sp.get("frame"), dict) and sp["frame"].get("solve", "lens") != "lens":
            continue
        sizes = [size for _, size in outs if len(size) == 2]
        if not needs_wide(c, float(ins.get("inset", 0.0)), sizes, ins, data.get("fx")):
            continue
        wide = {k: v for k, v in sp.items() if k not in ("aspect", "name", "plate")}
        wide.update(name=wide_name(sp["name"]), plate=True)
        aspects = {}
        for name, size in outs:
            if len(size) != 2:
                continue
            s = layout(c, float(ins.get("inset", 0.0)), size)["s"]
            over = dict((sp.get("aspect") or {}).get(name) or {})
            merged = dict(sp)
            for k, v in over.items():
                merged[k] = dict(merged[k], **v) if isinstance(v, dict) and isinstance(merged.get(k), dict) else v
            scaled = _scaled_lens(merged, s)
            aspects[name] = {k: scaled[k] for k in ("lens", "keys", "frame", "shift") if k in scaled}
            aspects[name].update({k: v for k, v in over.items() if k not in aspects[name]})
        if aspects:
            wide["aspect"] = aspects
        shots.append(wide)
        by_name[wide["name"]] = wide


def needs_wide(corners, inset, sizes, ins, fxs):
    """Whether a quad insert (`ins` as written: its `shot`, `from`, `to`) shows a widened view anywhere: the shot's own
    frame is smaller than the opening in some output (`sizes`), and some of its window has no frame effect on the shot's
    plate (`fxs`, the [[fx]] tables as written: with effects the shot's own plate is the whole picture)."""
    if all(layout(corners, inset, size)["s"] <= 1.0 + 1e-3 for size in sizes):
        return False
    spans = sorted((float(fx.get("from", 0.0)), float(fx.get("to", 0.0))) for fx in fxs or []
                   if isinstance(fx, dict) and ins.get("shot") in ([fx["shots"]] if isinstance(fx.get("shots"), str)
                                                                  else fx.get("shots") or []))
    t, end = float(ins.get("from", 0.0)), float(ins.get("to", 0.0))
    for a, b in spans:                                        # covered from its start to its end by the effects' spans
        if a > t:
            break
        t = max(t, b)
    return t < end


def check_wide(ins, by_name, what, data):
    """The plan's word on a quad insert's widened view: `ins["wide"]`, whether it shows one (needs_wide); then its plate
    shot is there (add_wide_shots made it)."""
    sizes = [tuple(o.get("size", ())) for o in data.get("output", []) if isinstance(o, dict)]
    ins["wide"] = needs_wide(ins["corners"], ins["inset"], [z for z in sizes if len(z) == 2] or [(1920, 1080)],
                             ins, data.get("fx"))
    if ins["wide"] and ins["shot"] in by_name and wide_name(ins["shot"]) not in by_name:
        sp = by_name[ins["shot"]]
        why = ("it is a fisheye" if sp.get("fisheye") else
               "its framing is solved by moving the camera" if isinstance(sp.get("frame"), dict) else
               "the project was not read through mkmmd.project")
        raise _error(f"{what}: shot {ins['shot']!r} cannot be widened to the opening ({why}): give the quad a shot "
                     f"whose lens can be widened")


# ================================================================================================= layers
def point_keys(ins):
    """The point layer keys of its four corners."""
    return [f"i{ins['index']}c{k}" for k in range(4)]


def front_key(ins):
    return f"i{ins['index']}f"


def dive_frames(ins):
    """The frames the host's camera dives on (range; empty without a dive)."""
    n = ins.get("n_dive", 0)
    if not n:
        return range(0)
    return range(ins["f1"] - n, ins["f1"]) if ins["out"] == "dive" else range(ins["f0"], ins["f0"] + n)


def items(ins, f, pl=None):
    """The layer items frame `f` of its window needs (plates through mkmmd.core.transition.demands' `plate`): the
    corners and the coverage in front through the host, and what the frame effects on the shot's plate read through
    the shot's own camera (plate_items)."""
    out = [{"kind": "point", "key": key, "expr": f"Vector(({p[0]!r}, {p[1]!r}, {p[2]!r}))", "shot": ins["host"]}
           for key, p in zip(point_keys(ins), ins["corners"])]
    if ins["front"]:
        out.append({"kind": "figure", "key": front_key(ins), "objects": list(ins["front"]), "shot": ins["host"]})
    for fx in plate_fx(pl, ins["shot"], f):
        out += plate_items(fx, ins["shot"])
    return out


def plates(ins, f, pl=None):
    """The shots whose plates frame `f` reads: the shot's own alone where it is the whole picture (frame effects are
    drawn on it, its edges carrying on over the rest of the opening; or the opening is its frame's shape: no widened
    view); else the widened view, and the shot's own on the dive's frames."""
    if not ins.get("wide", True) or plate_fx(pl, ins["shot"], f):
        return [ins["shot"]]
    return [wide_name(ins["shot"])] + ([ins["shot"]] if f in dive_frames(ins) else [])


# ================================================================================================= frame effects on plates
def on_plate_key(key, shot):
    """A layer key of a frame effect as it is read for `shot`'s plate (through that shot's camera)."""
    return f"{key}@{shot}"


def fx_shots(fxs, cuts, names):
    """Each `[[fx]]` entry with `shots` (the shots it draws on: their frames in the cut and their plates in a quad insert)
    checked, its span over the cut narrowed to the run of the cut those shots hold in it (`f0`, `f1`) and its whole
    window kept for the plates (`plate_f0`, `plate_f1`): a plate shows its shot at the frame's own clip time, so the
    entry's times and keys are the same on both. In place."""
    for fx in fxs:
        if fx.get("shots") is None:
            continue
        what = f"fx {fx['index']} ({fx['kind']})"
        sh = fx["shots"]
        sh = [sh] if isinstance(sh, str) else sh
        if not (isinstance(sh, list) and sh and all(isinstance(x, str) for x in sh)):
            raise _error(f"{what}: shots = {fx['shots']!r}: expected shot names")
        bad = [x for x in sh if x not in names]
        if bad:
            raise _error(f"{what}: shots: no [[shot]] named {bad[0]!r}")
        fx["shots"] = sh
        fx["plate_f0"], fx["plate_f1"] = fx["f0"], fx["f1"]
        mine = [f for f in range(fx["f0"], fx["f1"]) if _cut_at(cuts, f) in sh]
        if mine and len(mine) != mine[-1] + 1 - mine[0]:
            raise _error(f"{what}: shots {sh}: between `from` and `to` the cut leaves them and comes back: one entry a run")
        fx["f0"], fx["f1"] = (mine[0], mine[-1] + 1) if mine else (fx["f0"], fx["f0"])


def _cut_at(cuts, f):
    from . import transition as TR
    return TR.cut_shot(cuts, f)


def plate_fx(pl, shot, f):
    """The frame effects drawn on `shot`'s plate at frame `f`, in table order."""
    return [fx for fx in (pl or {}).get("fx") or []
            if fx.get("shots") and shot in fx["shots"] and fx["plate_f0"] <= f < fx["plate_f1"]]


def plate_items(fx, shot):
    """The layers frame effect `fx` reads for `shot`'s plate, through that shot's camera, under their keys there."""
    from . import framefx as FX
    out = [{"kind": "point", "key": on_plate_key(key, shot), "expr": expr, "shot": shot} for key, expr in FX.points(fx)]
    figs = [fx] if FX.uses_figure(fx) else []
    if fx["kind"] in FX.SV.KINDS and FX.SV.spot_figure(fx) is not None:
        figs.append(FX.SV.spot_figure(fx))
    out += [{"kind": "figure", "key": on_plate_key(FX.figure_key(e), shot), "objects": e["objects"], "shot": shot}
            for e in figs]
    return out


def stamp(plan):
    """What the dives of a plan's quad inserts key into their hosts' cameras, for the build's stamp (empty: none)."""
    return [[ins["host"], ins["corners"], ins["in"], ins["out"], ins["dive"], ins["f0"], ins["f1"], ins["n_dive"]]
            for ins in (plan or {}).get("inserts") or [] if ins.get("shape") == "quad" and ins.get("n_dive")]


# ================================================================================================= the dive
def _half_tan(lens, size):
    """(tan of half the horizontal view, of half the vertical) for focal length `lens` in a `size` picture."""
    w, h = size
    long_half = SENSOR / 2 / lens
    return (long_half, long_half * h / w) if w >= h else (long_half * w / h, long_half)


def fill_pose(ins, size, lens):
    """(position, aim, roll in degrees) of the host's camera where the shot's own frame in the opening (layout) is the
    frame (`size`): on the axis through its middle, square to the opening, its top edge up."""
    fr = frame_of(ins["corners"])
    lay = layout_of(ins, size)
    (cu, cv), hv = lay["c"], lay["h"][1]
    tl, tr, br, bl = ins["corners"]
    top, bottom = add(tl, mul(sub(tr, tl), cu)), add(bl, mul(sub(br, bl), cu))
    centre = add(top, mul(sub(bottom, top), cv))              # (cu, cv) on the quad
    d = hv * fr["height"] / _half_tan(lens, size)[1]
    return add(centre, mul(fr["normal"], d)), centre, roll_to(fr)


def roll_to(fr):
    """The roll (degrees, the shots' `roll`) that turns a camera looking along -normal from the world's up to the
    opening's up."""
    z = [0.0, 0.0, 1.0]
    n = fr["normal"]
    up0 = sub(z, mul(n, dot(z, n)))
    if norm(up0) < 1e-6:                       # looking straight down or up: the tracked up is the world's +Y
        up0 = sub([0.0, 1.0, 0.0], mul(n, n[1]))
    up0 = unit(up0)
    return math.degrees(math.atan2(dot(cross(up0, fr["up"]), n), dot(up0, fr["up"])))


def _slerp(a, b, u):
    """Unit vectors a -> b by `u` along the great circle."""
    c = max(-1.0, min(1.0, dot(a, b)))
    th = math.acos(c)
    if th < 1e-6:
        return unit(add(mul(a, 1 - u), mul(b, u)))
    s = math.sin(th)
    return add(mul(a, math.sin((1 - u) * th) / s), mul(b, math.sin(u * th) / s))


def dive_weight(ins, frame):
    """How far the camera is from its own pose toward the fill pose on `frame`: 1 on the dive's fill end (an out dive's
    last frame, an in dive's first), eased, 0 off the dive."""
    fs = dive_frames(ins)
    if frame not in fs:
        return 0.0
    n = len(fs)
    i = frame - fs.start
    u = (i + 1) / n if ins["out"] == "dive" else (n - i) / n
    if ins["out"] == "dive":
        return TW.ease(u, ins["dive"]["ease"])
    return 1.0 - TW.ease(1.0 - u, ins["dive"]["ease"])   # the pull back: the same curve played backwards


def dive(plan, shot, size, frames, pos, aim, lens, rolls):
    """The host's camera of `shot` (one output, `size`) with its quad inserts' dives keyed in: `pos`, `aim` (sequences of
    [x, y, z] on `frames`), `lens` and `rolls` (degrees) as the camera builder has them; returns (pos, aim, rolls) as
    lists, changed only on dive frames."""
    pos, aim, rolls = [list(map(float, p)) for p in pos], [list(map(float, a)) for a in aim], [float(r) for r in rolls]
    for ins in (plan or {}).get("inserts") or []:
        if ins.get("shape") != "quad" or ins["host"] != shot or not ins.get("n_dive"):
            continue
        for i, f in enumerate(frames):
            w = dive_weight(ins, int(f))
            if w <= 0.0:
                continue
            p1, a1, r1 = fill_pose(ins, size, float(lens[i]))
            v0, v1 = sub(pos[i], a1), sub(p1, a1)
            l0, l1 = norm(v0), norm(v1)
            if l0 < 1e-6:
                raise _error(f"insert {ins['index']}: the host's camera stands in the opening's centre on frame {f}")
            v = mul(_slerp(unit(v0), unit(v1), w), l0 ** (1 - w) * l1 ** w)
            pos[i] = add(a1, v)
            aim[i] = add(mul(aim[i], 1 - w), mul(a1, w))
            rolls[i] = rolls[i] * (1 - w) + r1 * w
    return pos, aim, rolls


# ================================================================================================= a frame's op
def homography(quad):
    """The 3 x 3 (row-major, 9 floats) taking pixel coordinates (x, y, 1) to the opening's (u, v, 1) up to scale: (0, 0)
    at its top left, (1, 0) top right, (1, 1) bottom right, (0, 1) bottom left; `quad` the four corners in px."""
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    dx1, dx2, dx3 = x1 - x2, x3 - x2, x0 - x1 + x2 - x3
    dy1, dy2, dy3 = y1 - y2, y3 - y2, y0 - y1 + y2 - y3
    den = dx1 * dy2 - dx2 * dy1
    if abs(den) < 1e-12:
        raise _error("the opening is seen edge on")
    g = (dx3 * dy2 - dx2 * dy3) / den
    h = (dx1 * dy3 - dx3 * dy1) / den
    a, b, c = x1 - x0 + g * x1, x3 - x0 + h * x3, x0
    d, e, f = y1 - y0 + g * y1, y3 - y0 + h * y3, y0
    m = [[a, b, c], [d, e, f], [g, h, 1.0]]                    # (u, v, 1) -> (x, y, 1)
    inv = _inverse3(m)
    k = max(abs(x) for row in inv for x in row)
    return [x / k for row in inv for x in row]


def _inverse3(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    A, B, C = e * i - f * h, -(d * i - f * g), d * h - e * g
    det = a * A + b * B + c * C
    if abs(det) < 1e-18:
        raise _error("the opening's projection is degenerate")
    return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
            [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
            [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]]


def edges(quad):
    """Each side's line (a, b, c), a x + b y + c the signed distance in px, positive inside: top, right, bottom, left."""
    area = sum(quad[k][0] * quad[(k + 1) % 4][1] - quad[(k + 1) % 4][0] * quad[k][1] for k in range(4))
    sign = 1.0 if area > 0 else -1.0             # y down: a clockwise quad on screen has positive area
    out = []
    for k in range(4):
        (xa, ya), (xb, yb) = quad[k], quad[(k + 1) % 4]
        nx, ny = -(yb - ya), xb - xa                # left of a -> b in y-down px is (dy, -dx): flipped by the winding
        ln = math.hypot(nx, ny)
        nx, ny = sign * nx / ln, sign * ny / ln
        out.append([nx, ny, -(nx * xa + ny * ya)])
    return out


def op(ins, frame, points, size, paths, edge=False, plate_ops=()):
    """mkr-post's op for frame `frame` of quad insert `ins` in a `size` output: `points` the corners' (x, y, depth) in
    pixel coordinates (pixel centres on integers), `paths` {"wide", "narrow" (or None), "front" (or None)} the files.
    `edge`: the shot's own plate alone, its edges carried on over the rest of the opening (frame effects are drawn on
    it: `plate_ops`, mkr-post ops drawn on that plate before the insert samples it)."""
    if any(p[2] <= 0 for p in points):
        raise _error(f"insert {ins['index']} (quad): a corner of the opening is behind the host's camera on frame {frame}")
    quad = [(p[0] + 0.5, p[1] + 0.5) for p in points]     # px with pixel centres on halves, as the shader's
    lay = layout_of(ins, size)
    tall = 0.5 * (math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1])
                  + math.hypot(quad[2][0] - quad[1][0], quad[2][1] - quad[1][1])) / size[1]
    sh = ins["shadow"]
    lo, hi = SHADOW_FADE
    fade = 1.0 - TW.ease((tall * 2 * lay["h"][1] - lo) / (hi - lo), "inout") if sh else 0.0
    colour = sh["color"] if sh else [0.0, 0.0, 0.0]
    return {"op": "quad", "wide": None if edge else str(paths["wide"]),
            "narrow": str(paths["narrow"]) if paths.get("narrow") else None,
            "front": str(paths["front"]) if paths.get("front") else None, "edge": bool(edge),
            "narrow_ops": list(plate_ops), "h": homography(quad), "edges": edges(quad),
            "centre": lay["c"], "half": lay["h"], "s": lay["s"],
            "shadow": [sh["width"] * min(size) / 1080.0 if sh else 0.0, (sh["dark"] if sh else 0.0) * fade],
            "color": [float(x) for x in colour[:3]], "narrow_full": NARROW_FULL}
