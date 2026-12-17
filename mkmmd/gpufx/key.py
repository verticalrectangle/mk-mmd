"""key on the GPU (mkr-post fx/key.rs): the key's tolerance on the frame and on each frame of its `burn` trail (the same
FrameFx.key_tolerance the CPU path uses: its keys, a `follow` stem's loudness, a pump on the hits), the centre its
`spread` opens from (mkr-post takes the spread off each pixel's tolerance, as KeyFx.key_spread does), the planes' splits,
the constants of the distance and the lay as mkmmd.colorkey works them in float32, and what shows through: a flat
colour, the cut's frame `delay` before (a PNG mkr-post reads), the picture itself where the cut has no such frame, a
clip's frame decoded and fitted here as the footage kind's is (mkmmd.gpufx.footage.hand), a clip seen through the key's
view and graded in true colour (mkmmd.gpufx.sky.layer: a sky's clip layer), the picture of the sky it names
(mkmmd.gpufx.sky.picture), or the shot it names as `plate` on this frame (a PNG: its plate, or the cut's frame). mkr-post
draws the distance, the mattes (kept for the trail as bytes, as the CPU path keeps them), the lay, the mask and the mix,
and with a `drift` moves each plane of that by its own offset (mkmmd.core.colorkey.drift_at; mkr-post alone draws it).

A grown key (mkmmd.core.colorkey.grown: KeyFx._key_grown draws it on the CPU) goes as KeyFx.key_mattes and key_ember
work it out: the block it reads the key in, the numbers of its tolerance on the frame and on each trail frame (`_grid`:
its front, a ring round its centre, a line in from an edge or a wedge toward a target, as front_past places it; its
noise's lattice, drawn here from the noise's seed as noise_field draws it, which mkr-post resizes as cv2.resize does
through IPP), and its ember's constants; mkr-post works out every block's tolerance, the distance as a keyer reads
4:2:0 video (distance420), the mattes and the ember. Blocks round a figure its ground mask keeps go with the constants
of KeyFx.key_round and own_distance (`_round`): mkr-post reads each pixel there alone, its figure's nearest body pixel
found by an exact nearest-seed transform where the CPU takes OpenCV's labelled chamfer distance. One mkr-post does not
draw (mkmmd.core.colorkey.unported: a mend, a view without its grade or a grade without a view, colours that move under
a burn's trail, blocks round a figure its ground mask keeps on a burn's trail frames; a sky mkmmd.gpufx.sky leaves to
the CPU), or with blocks or an ember wider than it reads (CELLS, REACH), is left to the CPU, whole. A picked colour is
each frame's KeyFx.key_color (read once off the picture as it reached the key, on the CPU as the CPU path reads it)."""
import hashlib
import math
import os
from pathlib import Path

import numpy as np

from .. import colorkey as CKF
from .. import framefx as FF
from ..core import colorkey as CK
from ..core import cutout as CO
from ..core import framefx as FX
from ..core import sky as SY
from . import sky as GS
from .numbers import f32, f32s

SPACES = {"rgb": 0, "chroma": 1, "luma": 2}                 # the codes fx_key.wgsl measures the distance by
EDGES = {e: i for i, e in enumerate(CK.EDGES)}             # fx_key.wgsl's edge codes
CELLS = 128                     # px: the largest block mkr-post reads a key in (a row of it summed as numpy sums it)
REACH = 256                     # cells: the farthest an ember's distance and its share reach on mkr-post


def _tolerance(ffx, fx, g):
    """The tolerance a key keys frame `g` at before its spread: (float32 of KeyFx.key_tolerance, the spread's centre px
    there), as KeyFx.key_spread reads them (the centre on the span's first frame before the span; none for a grown
    key, whose front `_grid` gives)."""
    centre = [0.0, 0.0]
    if fx["spread"] and not CK.grown(fx):
        (cx, cy), _ = ffx._at(fx, max(g, fx["f0"]))
        centre = [f32(cx), f32(cy)]
    return f32(ffx.key_tolerance(fx, g)), centre


def _front(ffx, fx, g, lead=False):
    """A grown key's front on frame `g` as KeyFx.key_past places it (its reach there; its centre and target read on the
    span's first frame before the span), the float32 constants front_past works with: a ring, a line in from an edge,
    or a wedge (with `lead`, its tip alone); or an outline front: the figure's layer on `g` and its reach (times a
    drift's level there), which mkr-post measures each pixel's distance from the figure by."""
    w, h = ffx.size
    t = ffx._t(g)
    reach = CK.reach_at(fx, t)
    inv = f32(1.0 / h)
    if fx["outline"] is not None:
        if fx["drift"] is not None:
            reach *= CK.drift_level(fx, t, g - ffx.frame0, ffx.fps)
        key = FX.figure_key(CK.outline_figure(fx))
        return {"kind": "outline", "figure": str(ffx.paths.figure(key, g)), "inv": inv,
                "reach": f32(reach)}
    if fx["edge"] is not None:
        base = {"top": 0.5, "bottom": h - 0.5, "left": 0.5, "right": w - 0.5}[fx["edge"]]
        return {"kind": "edge", "edge": EDGES[fx["edge"]], "base": f32(base), "inv": inv, "reach": f32(reach)}
    gg = max(g, fx["f0"])
    (cx, cy), _ = ffx._at(fx, gg)
    if fx["target"] is None:
        return {"kind": "ring", "centre": [f32(cx), f32(cy)], "inv": inv, "reach": f32(reach)}
    if fx["target"]["mode"] == "frame":
        tx, ty = fx["target"]["at"][0] * w - 0.5, fx["target"]["at"][1] * h - 0.5
    else:
        (tx, ty), _ = ffx._point_of(f"x{fx['index']}a", gg)
    vx, vy = tx - cx, ty - cy
    L = max(math.hypot(vx, vy), 1.0)
    half = math.radians(fx["angle"] / 2.0)
    return {"kind": "wedge", "centre": [f32(cx), f32(cy)], "inv": inv, "tip": f32(reach * L), "lead": bool(lead),
            "u": [f32(vx / L), f32(vy / L)], "cs": [f32(math.cos(half)), f32(math.sin(half))]}


def _lattice(ffx, seed, shape):
    """The noise's lattice (noise_field's draw for `seed`, `shape` (ny, nx)) on disk for mkr-post, in the scratch
    folder, written once by whichever process asks first (named by what it is: kept for the frames it is redrawn on)."""
    name = hashlib.sha1(repr((tuple(seed), tuple(shape))).encode()).hexdigest()[:24]
    p = Path(ffx.paths.scratch) / f"keynoise-{name}.f32"
    if not p.exists():
        tmp = p.with_name(f"{p.name}.{os.getpid()}")
        np.random.default_rng(seed).uniform(-1.0, 1.0, shape).astype(np.float32).tofile(tmp)
        os.replace(tmp, p)
    return str(p)


def _grid(ffx, fx, g, b):
    """The numbers of a grown key's tolerance on frame `g` (KeyFx.key_mattes, blocks of `b` px): float32 of
    key_tolerance, its front, and its noise (the lattice of that frame's drawing, its size and the size cv2.resize
    makes of it in noise_field, the amount)."""
    out = {"tol": f32(ffx.key_tolerance(fx, g)), "front": None, "noise": None}
    if fx["spread"] > 0.0:
        out["front"] = _front(ffx, fx, g)
    n = fx["noise"]
    if n is not None:
        w, h = ffx.size
        gh, gw = -(-h // b), -(-w // b)
        cell = max(float(n["size"] * ffx.px / b), 1.0)
        ny, nx = int(gh / cell) + 3, int(gw / cell) + 3
        seed = [n["seed"], CK.noise_step(fx, ffx._t(g)), fx["index"]]
        out["noise"] = {"lattice": _lattice(ffx, seed, (ny, nx)), "size": [nx, ny],
                        "big": [int(math.ceil(nx * cell)), int(math.ceil(ny * cell))], "amount": f32(n["amount"])}
    return out


def _too_wide(ffx, fx, b):
    """Whether a grown key's ember on blocks of `b` px reaches farther than mkr-post reads (REACH)."""
    reach = ffx.size[1] * fx["ember"]["width"] / b
    return math.ceil(reach + 0.5) + 1 > REACH or 2 * max(int(round(reach)), 1) + 1 > 2 * REACH + 1


def cpu_frames(ffx, fx):
    """[(first, past)] frames on which key `fx` is always left to the CPU (mkmmd.postgpu.cpu_alone): its whole span when
    it uses what mkr-post does not draw (CK.unported) or blocks or an ember wider than it reads (CELLS, REACH), and
    where it shows a sky, the frames that sky is (mkmmd.gpufx.sky.cpu_frames)."""
    whole = [(fx["f0"], fx["f1"])]
    b = ffx.key_cell(fx) if CK.grown(fx) else 1
    if CK.unported(fx) or b > CELLS or (CK.grown(fx) and fx["ember"] is not None and _too_wide(ffx, fx, b)):
        return whole
    if fx["source"] != "sky":
        return []
    e = SY.named(ffx.fxs, fx["sky"])
    if e is None or e["kind"] not in SY.KINDS:
        return whole
    return [(max(a, fx["f0"]), min(z, fx["f1"])) for a, z in GS.cpu_frames(ffx, e) if max(a, fx["f0"]) < min(z, fx["f1"])]


def _ember(ffx, fx, frame, b):
    """A grown key's ember on `frame` as KeyFx.key_ember and ember_of work it out on blocks of `b` px: its reach in
    cells, the box its share is blurred over, the Gaussian of its light (None: none), its colours and constants, and
    the leading edge of its front (a wedge's tip); None when mkr-post does not reach that far (REACH)."""
    if _too_wide(ffx, fx, b):
        return None
    em = fx["ember"]
    h = ffx.size[1]
    reach = h * em["width"] / b
    box = 2 * max(int(round(reach)), 1) + 1
    sigma = CKF.GLOW * em["width"] * h / b
    lead = None
    if fx["spread"] > 0.0:
        lead = _front(ffx, fx, frame) if fx["target"] is None else _front(ffx, fx, frame, lead=True)
    return {"reach": reach, "inv": f32(1.0 / reach), "short": f32(1.0 / em["reach"]), "width": f32(1.0 / em["width"]),
            "box": box, "sigma": sigma if sigma > 0.3 else None, "colors": [f32s(c) for c in em["colors"]],
            "glow": f32(em["glow"]), "speck": f32(CKF.EMBER_SPECK),
            "whole": f32(1.0 / (CKF.EMBER_WHOLE - CKF.EMBER_SPECK)), "lead": lead}


def _round(ffx, fx, colour):
    """The constants of the blocks round the figure a key's ground mask keeps (KeyFx.key_round, mkmmd.colorkey.drawn
    and own_distance on a frame of the output's size): the body's erosion and the guard (px), the shadow sweep's shifts
    as drawn makes them, the drawn region's and the paper's dilations (px), float32 of 1 - the shadow's alpha and of
    1 / (c . c), and the coverages past which the figure is drawn and from which it is its body."""
    w, h = ffx.size
    px = ffx.px
    r = max(int(round((2.0 * CO.CUTOUT["lift"] + CO.CUTOUT["rough"]) * px)), 1) + 1
    dx, dy = (o * h for o in CO.SHADOW["offset"])
    n = int(math.ceil(max(abs(dx), abs(dy))))
    sweep = [[sx, sy] for sx, sy in ((int(round(dx * j / n)), int(round(dy * j / n))) for j in range(1, n + 1))
             if abs(sx) < w and abs(sy) < h]
    col = np.asarray(colour, np.float32)
    paper = int(math.ceil((abs(CO.SHADOW["offset"][0]) + abs(CO.SHADOW["offset"][1])) * h
                          + 3.0 * CO.SHADOW["blur"] * (min(w, h) / 1080.0)))
    return {"body": r, "guard": f32(2.0 * r + CKF.MEND * px), "sweep": sweep,
            "drawn": max(int(round((2.0 * CO.CUTOUT["lift"] + CO.CUTOUT["rough"] + CKF.MEND) * px)), 1),
            "paper": paper, "lo": f32(1.0 - CO.SHADOW["alpha"]), "cc": f32(1.0 / max(float(col @ col), 1e-6)),
            "cut": f32(0.02), "half": f32(0.5)}


def _drift(ffx, fx, frame):
    """A drifting key's planes on `frame` (mkmmd.core.colorkey.drift_at, px) and its trail's copies: the planes' offsets
    `every` x j frames before, each weighed `fade` ** j (the brightest kept)."""
    h, k0 = ffx.size[1], frame - ffx.frame0
    out = {"offsets": [f32s(o) for o in CK.drift_at(fx, ffx._t(frame), k0, h, ffx.fps)], "trail": []}
    tr = fx["drift"]["trail"]
    for j in range(1, tr["count"] + 1) if tr is not None else ():
        g = frame - j * tr["every"]
        out["trail"].append({"offsets": [f32s(o) for o in CK.drift_at(fx, ffx._t(g), g - ffx.frame0, h, ffx.fps)],
                             "weight": f32(tr["fade"] ** j)})
    return out


def ops(ffx, fx, frame):
    paths = ffx.paths
    if paths is None or paths.scratch is None or CK.unported(fx):
        return None
    grown = CK.grown(fx)
    if grown and fx["grow"] > 0:
        raise ValueError(f"fx {fx['index']} (key): `grow` widens a plain key's matte; a grown key ({', '.join(CK.GROWN)}, "
                         f"a block, moving colours) has its own front")
    b = ffx.key_cell(fx) if grown else 1
    if b > CELLS:
        return None
    t = ffx._t(frame)
    if FX.strength(fx, t) <= 0.0:
        return []
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    tol, centre = _tolerance(ffx, fx, frame)
    if fx["outline"] is not None and not paths.fits(paths.figure(FX.figure_key(CK.outline_figure(fx)), frame)):
        return None
    mask = None
    if fx["mask"] is not None:
        fig = paths.figure(FX.figure_key(fx), frame)
        if not paths.fits(fig):
            return None
        mask = {"figure": str(fig), "inside": fx["mask"] == "figure"}
    trail = []
    for j in range(1, fx["burn"] + 1):                      # the cut's frames before, keyed at their own tolerance
        g = frame - j
        p = paths.frame(g) if g >= ffx.frame0 else None
        if p is None:
            continue
        if not paths.fits(p):
            return None
        tg, cg = _tolerance(ffx, fx, g)
        trail.append({"path": str(p), "tol": tg, "centre": cg, "factor": f32(fx["fade"] ** j / 255.0),
                      "grid": _grid(ffx, fx, g, b) if grown else None})
    back, clip = {"source": "picture"}, None
    if fx["source"] == "back":
        back = {"source": "colour", "color": f32s(fx["back"])}
    elif fx["source"] == "delay":
        p = paths.frame(max(frame - fx["delay"], ffx.frame0))
        if p is not None:
            if not paths.fits(p):
                return None
            back = {"source": "png", "path": str(p)}
    elif fx["source"] == "plate":                           # another shot on this frame (its plate, or the cut's frame)
        p = paths.plate(fx["plate"], frame)
        if not paths.fits(p):
            return None
        back = {"source": "png", "path": str(p)}
    elif fx["source"] == "sky":                             # the sky's picture, as the sky draws it (mkmmd.gpufx.sky)
        e = SY.named(ffx.fxs, fx["sky"])
        pic = None if e is None or e["kind"] not in SY.KINDS else GS.picture(ffx, e, frame)
        if pic is None:
            return None
        back = {"source": "sky", "picture": pic}
    else:
        if ffx._footage_of is None:
            return None
        c = FF.clip_of(fx, ffx._footage_of)
        i = c.index((frame - fx["f0"]) / ffx.fps, fx["in"], fx["rate"], fx["loop"])
        if fx["on"] is not None:                            # laid on its object in perspective: a sky's clip layer
            back = {"source": "layer", "layer": GS.layer(ffx, c, i, None, fx["grade"], 0.0, frame,
                                                         nearest=fx["sample"] == "nearest",
                                                         quad=GS.on_map(ffx, fx, frame, c.size))}
        elif fx["view"] is not None:                        # through its view, graded: a sky's clip layer
            back = {"source": "layer", "layer": GS.layer(ffx, c, i, fx["view"], fx["grade"], 0.0, frame,
                                                         nearest=fx["sample"] == "nearest")}
        else:
            clip = {"name": fx["clip"], "index": int(i), "fit": "cover", "focus": [float(v) for v in fx["focus"]],
                    "mirror": bool(fx["mirror"]), "nearest": fx["sample"] == "nearest"}
            back = {"source": "clip"}
    col = np.asarray(ffx.key_color(fx, frame), np.float32)  # its colour, or its keys' there (a pick read once)
    yc = np.float32(col @ CKF.LUMA)
    kb, kr = np.float32((col[2] - yc) / CKF.CB), np.float32((col[0] - yc) / CKF.CR)
    ref = [f32(yc), f32(kb), f32(kr), f32(1.0 / CKF.CB), f32(1.0 / CKF.CR)]
    spill = fx["spill"]
    op = {"op": "key", "space": SPACES[fx["space"]], "color": f32s(col), "ref": ref, "tol": tol, "centre": centre,
          "split": f32s(fx["split"]), "soft": f32(fx["soft"]), "spread": f32(fx["spread"] / ffx.size[1]),
          "inv": f32(1.0 / fx["soft"]) if fx["soft"] > 0 else None, "bands": int(fx["bands"]),
          "bscale": f32(1.0 / fx["bands"]) if fx["bands"] else 0.0, "gain": f32s(fx["gain"]), "back": back,
          "clip": clip, "trail": trail,
          "spill": None if spill is None else {"color": f32s(spill["color"]), "amount": f32(spill["amount"]),
                                               "edge": f32(fx["soft"] + spill["reach"]),
                                               "inv": f32(1.0 / spill["reach"])},
          "mask": mask, "s": [f32(s), f32(1.0 - s)], "grown": None,
          "drift": None if fx["drift"] is None else _drift(ffx, fx, frame),
          "grow": f32(fx["grow"] * min(ffx.size) / 1080.0)}
    if grown:
        ember = None
        if fx["ember"] is not None:
            ember = _ember(ffx, fx, frame, b)
            if ember is None:
                return None
        op["grown"] = {"cell": b, "grid": _grid(ffx, fx, frame, b), "spread": f32(fx["spread"]), "ember": ember,
                       "third": f32(1.0 / 3.0), "luma": f32s(CKF.LUMA), "green": f32(1.0 / CKF.LUMA[1]),
                       "round": (_round(ffx, fx, col) if b > 1 and fx["mask"] == "ground"
                                 and fx["space"] != "luma" else None)}
    return [op]
