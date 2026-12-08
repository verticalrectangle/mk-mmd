"""Construction-paper cut-outs, numpy only (docs/design.md: Looks, vector: `cutout`): the vector look's flat colours cut
out of coloured paper and laid in layers like a paper puppet. compose_vector (mkmmd.core.shotstyle) hands over the flat
drawing it painted (no lines: the pieces' edges and shadows draw them), the line group of every pixel (a piece of paper
per group: the face, each hair part, the blazer...) and the depth, inside Blender and in mk's own renderer alike.

Every piece is cut with slightly rough scissors (its edge wanders a pixel or two, cut again `fps` times a second: a
stop-motion boil), coloured paper with a mottle and fibres of its own, grown a little and set off its place by up to
`lift` px (a puppet's pieces never sit exactly on each other), and laid far to near, each casting a soft shadow on the
pieces under it. The whole figure stands on a white paper rim and casts a drop shadow on the background's paper."""
import math

import numpy as np

from . import crayon as CR

RIM = {"color": "#FFFFFF", "width": 10.0}                                 # px at 1080: the white paper round the figure
SHADOW = {"color": "#000000", "offset": [0.005, 0.008], "blur": 5.0, "alpha": 0.35}
CUTOUT = {"rim": RIM, "shadow": SHADOW, "rough": 1.6, "grain": 0.6, "lift": 3.0, "fps": 8.0, "seed": 1, "tuck": False}
TUCK = 0.01            # `tuck = true`: metres a surface is nearer than a piece there before the piece tucks under it
PIECE_SHADOW = 0.45     # a piece's shadow on the pieces under it: this share of the figure's offset and blur, alpha 0.8
ROUGH_CELLS = ((7.0, 0.7), (1.8, 0.3))   # (cell px at 1080, weight) of a scissor cut's wander


class CutoutError(ValueError):
    """A bad `cutout` table."""


def _num(v, what, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        raise CutoutError(f"cutout: {what} = {v!r} is not a number")
    v = float(v)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise CutoutError(f"cutout: {what} = {v:g} is out of range ({lo if lo is not None else '-inf'} .. "
                          f"{hi if hi is not None else 'inf'})")
    return v


def normalize(v, colour):
    """`cutout = true | {rim, shadow, rough, grain, lift, fps, seed, tuck}` with CUTOUT's defaults, its colours turned
    into [r, g, b] by `colour(value, what)`; None without one. `rim = false` and `shadow = false` leave them out; `tuck`
    (`true`: TUCK metres, or the metres) is there only when given."""
    if v is None or v is False:
        return None
    v = {} if v is True else v
    if not isinstance(v, dict):
        raise CutoutError(f"cutout = {v!r}: expected true or a table {{{', '.join(CUTOUT)}}}")
    unknown = sorted(set(v) - set(CUTOUT))
    if unknown:
        raise CutoutError(f"cutout: unknown keys {unknown} (known: {', '.join(CUTOUT)})")
    out = {"rough": _num(v.get("rough", CUTOUT["rough"]), "rough", 0.0, 40.0),
           "grain": _num(v.get("grain", CUTOUT["grain"]), "grain", 0.0, 1.0),
           "lift": _num(v.get("lift", CUTOUT["lift"]), "lift", 0.0, 40.0),
           "fps": _num(v.get("fps", CUTOUT["fps"]), "fps", 0.0, 120.0)}
    seed = v.get("seed", CUTOUT["seed"])
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise CutoutError(f"cutout: seed = {seed!r}: a whole number, 0 or more")
    out["seed"] = seed
    tuck = v.get("tuck", False)
    if tuck is not False:
        out["tuck"] = TUCK if tuck is True else _num(tuck, "tuck", 0.0, 1.0)
    rim = v.get("rim", True)
    if rim is False:
        out["rim"] = None
    else:
        rim = {} if rim is True else rim
        if not isinstance(rim, dict) or set(rim) - set(RIM):
            raise CutoutError(f"cutout: rim = {rim!r}: expected false or {{color, width}} (px at 1080)")
        out["rim"] = {"color": colour(rim.get("color", RIM["color"]), "cutout rim color"),
                      "width": _num(rim.get("width", RIM["width"]), "rim width", 0.0, 200.0)}
    sh = v.get("shadow", True)
    if sh is False:
        out["shadow"] = None
    else:
        sh = {} if sh is True else sh
        if not isinstance(sh, dict) or set(sh) - set(SHADOW):
            raise CutoutError(f"cutout: shadow = {sh!r}: expected false or {{color, offset, blur, alpha}}")
        off = sh.get("offset", SHADOW["offset"])
        if not isinstance(off, (list, tuple)) or len(off) != 2:
            raise CutoutError(f"cutout: shadow offset = {off!r}: expected [dx, dy] in frame heights")
        out["shadow"] = {"color": colour(sh.get("color", SHADOW["color"]), "cutout shadow color"),
                         "offset": [_num(off[0], "shadow offset"), _num(off[1], "shadow offset")],
                         "blur": _num(sh.get("blur", SHADOW["blur"]), "shadow blur", 0.0, 200.0),
                         "alpha": _num(sh.get("alpha", SHADOW["alpha"]), "shadow alpha", 0.0, 1.0)}
    return out


def boil_step(spec, t):
    """Which cut of the scissors a frame at clip second `t` shows: a new one `fps` times a second (0: one cut)."""
    if t is None or spec["fps"] <= 0:
        return 0
    return int(math.floor(float(t) * spec["fps"] + 1e-6))


def _warped(a, dy, dx):
    """`a` ((h, w) or (h, w, c)) as a wandering pair of scissors cut it: every pixel takes the value `dy`, `dx` away."""
    h, w = a.shape[:2]
    yy = np.clip(np.rint(np.arange(h, dtype=np.float32)[:, None] + dy), 0, h - 1).astype(np.intp)
    xx = np.clip(np.rint(np.arange(w, dtype=np.float32)[None, :] + dx), 0, w - 1).astype(np.intp)
    return a[yy, xx]


def _shifted(a, dx, dy):
    """`a` ((h, w) or (h, w, c)) moved by whole pixels (dx right, dy down), its edges held: what comes in from outside
    repeats the line on the border, so a piece the frame cuts goes on past the frame. A window's side inside the frame
    has nothing on its border (`compose`'s margins reach past every lift and shadow), so only the frame's sides hold."""
    h, w = a.shape[:2]
    yy = np.clip(np.arange(h) - int(dy), 0, h - 1)
    xx = np.clip(np.arange(w) - int(dx), 0, w - 1)
    return a[yy[:, None], xx[None, :]]


def _spread(colour, mask, inside, r):
    """`colour` (h, w, 3) carried from the pixels of `inside` out over the rest of `mask` up to `r` px: a piece grown past
    its cut keeps its own colours at the margin. Each step, left, right, down, up in turn, every pixel still without a
    colour takes its neighbour's that has one. The pixels to fill are a thin ring round the piece: only they are looked
    at (whole planes shifted and stacked for every step were two thirds of a final frame's compose)."""
    out = colour.copy()
    have = inside.copy()
    h, w = have.shape
    ys, xs = np.nonzero(mask & ~have)                        # the ring: all that is ever filled
    for _ in range(int(math.ceil(r))):
        if not len(ys):
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sy, sx = ys - dy, xs - dx                        # the neighbour a pixel takes from
            ok = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
            ok[ok] = have[sy[ok], sx[ok]]
            if ok.any():
                out[ys[ok], xs[ok]] = out[sy[ok], sx[ok]]    # from pixels that have theirs: never one taken in this step
                have[ys[ok], xs[ok]] = True
                ys, xs = ys[~ok], xs[~ok]
    return out


def _box(cover, margin):
    ys, xs = np.nonzero(cover)
    h, w = cover.shape
    return (max(int(ys.min()) - margin, 0), min(int(ys.max()) + margin + 1, h),
            max(int(xs.min()) - margin, 0), min(int(xs.max()) + margin + 1, w))


def compose(flat, pieces, depth, background, spec, t, dilate, nearer=None):
    """The cut-out picture, float32 (H, W, 3), from the vector look's flat drawing `flat` (H, W, 3: every pixel its
    fill's colour, no lines), its pieces (H, W int: the line group of every pixel, 0 the background), the depth (H, W
    metres) and the background colour, at the clip second `t` (the scissors' boil). `dilate(mask, r)` grows a mask by
    a disc (shotstyle.dilate_round). The pieces are laid far to near by the median depth of each one's pixels, less its
    `nearer` (per piece number, metres: shotstyle.vector_table's), so two pieces whose depths cross keep one order.
    With `tuck` (metres) each piece carries its depth (less its `nearer`) out over its growth with its colours; its
    growth and shadow tuck under any other piece's surface nearer than that (less that piece's `nearer`) by more than
    `tuck`, and once all are laid each piece's growth and shadow are laid again where a piece laid after it covered them
    and lies farther there: a thigh does not grow over the hem in front of it, and the hem shades the thigh."""
    H, W = pieces.shape
    px = min(H, W) / 1080.0
    step = boil_step(spec, t)
    grain = np.float32(spec["grain"])
    sheet = CR.fibres((H, W), px, spec["seed"] * 7919 + 1, spec["grain"])
    out = np.asarray(background, np.float32)[None, None, :] * sheet[..., None]
    cover = pieces > 0
    if not cover.any():
        return out.astype(np.float32)
    rim = spec["rim"]["width"] * px if spec["rim"] else 0.0
    sh = spec["shadow"]
    reach = (abs(sh["offset"][0]) + abs(sh["offset"][1])) * H + 3.0 * sh["blur"] * px if sh else 0.0
    y0, y1, x0, x1 = _box(cover, int(math.ceil(rim + 2.0 * spec["rough"] * px + 2.0 * spec["lift"] * px + reach)) + 4)
    P0, F0, Z0 = pieces[y0:y1, x0:x1], flat[y0:y1, x0:x1], depth[y0:y1, x0:x1]
    h, w = P0.shape
    rng = np.random.default_rng([spec["seed"], step, 4242])
    rough = np.float32(spec["rough"] * px)
    dy = sum(np.float32(k) * CR.noise(rng, (h, w), c * px) for c, k in ROUGH_CELLS) * rough
    dx = sum(np.float32(k) * CR.noise(rng, (h, w), c * px) for c, k in ROUGH_CELLS) * rough
    P, F = _warped(P0, dy, dx), _warped(F0, dy, dx)
    tuck = spec.get("tuck")
    if tuck is not None:
        bias = np.zeros(int(P.max()) + 1, np.float32) if nearer is None else np.asarray(nearer, np.float32)
        S = _warped(np.asarray(Z0, np.float32), dy, dx) - bias[P]         # the surface under each pixel, as laid
        tol = np.float32(tuck)
    pad = 64
    tex = CR.fibres((h + 2 * pad, w + 2 * pad), px, spec["seed"] * 104729 + 3, 1.0)
    pic = out[y0:y1, x0:x1].copy()

    def shadow(m, scale, alpha, zc=None):
        """The soft shadow `m` casts, set off by the shadow's offset times `scale`: its alpha and, with `zc` (the depth
        `m` carries), the depth of what casts it (`zc` averaged as the shadow is blurred)."""
        off = sh["offset"]
        sx, sy, r = round(off[0] * H * scale), round(off[1] * H * scale), 0.5 * sh["blur"] * px * scale
        s = CR.blur(_shifted(m.astype(np.float32), sx, sy), r)
        cast = None
        if zc is not None:
            cast = CR.blur(_shifted(np.where(m, zc, np.float32(0.0)), sx, sy), r)
            cast = np.divide(cast, s, out=np.zeros_like(s), where=s > 0)
        return np.float32(alpha) * s, cast

    def shadowed(sub, a):
        """`sub` under a shadow of alpha `a`."""
        a = a[..., None]
        return sub * (1.0 - a) + np.asarray(sh["color"], np.float32) * a

    def paper(j, a0, a1, b0, b1):
        """The paper of piece `j` over rows a0..a1 and columns b0..b1 of the box: a sheet of its own."""
        r = np.random.default_rng([spec["seed"], int(j), 99])
        oy, ox = int(r.integers(0, 2 * pad)), int(r.integers(0, 2 * pad))
        return (np.float32(1.0) + grain * (tex[oy + a0:oy + a1, ox + b0:ox + b1] - np.float32(1.0)))[..., None]
    if spec["rim"] or sh:
        figure = dilate(P > 0, rim) if rim > 0.5 else P > 0
        if sh:
            pic = shadowed(pic, shadow(figure, 1.0, sh["alpha"])[0])
        if spec["rim"]:
            pic[figure] = (np.asarray(spec["rim"]["color"], np.float32) * paper(0, 0, h, 0, w))[figure]
    ids = [int(g) for g in np.unique(P0) if g > 0]
    far = {g: float(np.median(Z0[P0 == g])) - (float(nearer[g]) if nearer is not None else 0.0) for g in ids}
    lift = spec["lift"] * px
    margin = int(math.ceil(2.0 * lift + (PIECE_SHADOW * (reach + 2.0 * sh["blur"] * px) if sh else 0.0))) + 2

    def cut(g):
        """Piece `g` cut, grown, its colours (and with `tuck` its depth) carried out and lifted, in its window: (window,
        mask, colours, carried depth, the surface's depth, which pixels are another piece's), None when the scissors
        cut it away."""
        ys, xs = np.nonzero(P == g)
        if not len(ys):
            return None
        a0, a1 = max(int(ys.min()) - margin, 0), min(int(ys.max()) + margin + 1, h)
        b0, b1 = max(int(xs.min()) - margin, 0), min(int(xs.max()) + margin + 1, w)
        m, colour = P[a0:a1, b0:b1] == g, F[a0:a1, b0:b1]
        zc = surf = other = None
        if tuck is not None:
            surf, other = S[a0:a1, b0:b1], (P[a0:a1, b0:b1] != g) & (P[a0:a1, b0:b1] > 0)
            zc = np.where(m, surf, np.float32(0.0))                    # 0 where the spread does not reach: no tuck
        if lift >= 0.5:
            r = np.random.default_rng([spec["seed"], g, 31])
            turn = r.uniform(0.0, 2.0 * math.pi)
            ox, oy = int(round(lift * math.cos(turn))), int(round(lift * math.sin(turn)))
            grown = dilate(m, lift)
            if tuck is None:
                colour = _spread(colour, grown, m, lift)
            else:
                both = _spread(np.concatenate([colour, zc[..., None]], -1), grown, m, lift)
                colour, zc = both[..., :3], _shifted(both[..., 3], ox, oy)
            m = _shifted(grown, ox, oy)
            colour = np.stack([_shifted(colour[..., c], ox, oy) for c in range(3)], -1)
        return (a0, a1, b0, b1), m, colour, zc, surf, other
    order = sorted(ids, key=lambda g: (-far[g], g))
    if tuck is not None:
        top = np.zeros((h, w), np.int64)              # 1 + the place in the order of the piece whose colour lies there
        ztop = np.zeros((h, w), np.float32)           # and the depth that colour carries
    for k, g in enumerate(order):
        c = cut(g)
        if c is None:
            continue
        (a0, a1, b0, b1), m, colour, zc, surf, other = c
        lay = m if tuck is None else m & ~(other & (surf < zc - tol))
        sub = pic[a0:a1, b0:b1]
        if sh:
            a, cast = shadow(m, PIECE_SHADOW, 0.8 * sh["alpha"], zc)
            if tuck is not None:
                a = np.where(other & (surf < cast - tol), np.float32(0.0), a)
            sub = shadowed(sub, a)
        sub[lay] = (colour * paper(g, a0, a1, b0, b1))[lay]
        pic[a0:a1, b0:b1] = sub
        if tuck is not None:
            top[a0:a1, b0:b1][lay] = k + 1
            ztop[a0:a1, b0:b1][lay] = zc[lay]
    if tuck is not None:
        # in local order: each piece's growth and shadow again, over the finished stack, where a piece laid after it
        # covered them and lies farther there than the depth they carry (a hem's shadow on the thigh laid after it)
        for k, g in enumerate(order):
            c = cut(g)
            if c is None:
                continue
            (a0, a1, b0, b1), m, colour, zc, surf, other = c
            later, z = top[a0:a1, b0:b1] > k + 1, ztop[a0:a1, b0:b1]
            sub = pic[a0:a1, b0:b1]
            if sh:
                a, cast = shadow(m, PIECE_SHADOW, 0.8 * sh["alpha"], zc)
                sub = shadowed(sub, np.where(later & (z > cast + tol), a, np.float32(0.0)))
            lay = m & (P[a0:a1, b0:b1] != g) & later & (z > zc + tol) & (zc > 0)
            sub[lay] = (colour * paper(g, a0, a1, b0, b1))[lay]
            pic[a0:a1, b0:b1] = sub
            z[lay] = zc[lay]
    out[y0:y1, x0:x1] = pic
    return out.astype(np.float32)
