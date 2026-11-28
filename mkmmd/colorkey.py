"""Colour keys pushed too far on the finished pictures (docs/design.md: Frame effects, Keys pushed too far): the picture
work of the `key` kind that mkmmd.core.colorkey checks and times. Images are float RGB in display space (0..1),
(h, w, 3). The key is worked out per pixel: how far its colour lies from the key colour (`distance`; read as 4:2:0
video in blocks, `read420`), a matte for each of the red, green and blue planes at its own tolerance, crushed into steps
(`matte`; the tolerance lowered past the key's front, `front_past`, and shaken by its `noise_field`), the mattes of the
frames before kept as a fading trail (FrameFx), what shows through laid in plane by plane (`lay`) and the ember burning
round the hole (`ember_of`)."""
import math
from collections import OrderedDict

import cv2
import numpy as np

from .core import colorkey as CK
from .core import cutout as CO
from .core import framefx as FX
from .core import sky as SY
from .core import table as TB

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)       # BT.709
CB, CR = 1.8556, 1.5748                                       # BT.709's Cb and Cr scales
TRAIL = 16                      # trail mattes kept (uint8, 6 MB a frame at 1080p): a burn's frames, for every key
PICKS = 64                      # picked colours kept
MEND = 2.0                      # px at 1080: how far past its figure's edge a mended picture is filled in
EMBER_SPECK = 0.08              # an ember burns round a hole that is this share of the cells round it, or more ...
EMBER_WHOLE = 0.25              # ... fully from this share on (the edge of an opening is about a half): no ember round specks
GLOW = 0.35                     # an ember's light spills round it over a Gaussian of this many of its widths


def _ff():
    from . import framefx as FF          # framefx imports this module for KeyFx: its helpers are there by now
    return FF


def distance(img, color, space):
    """(h, w) float32: how far each pixel's colour lies from `color`: in RGB (the Euclidean distance over sqrt 3, 0..1),
    in the chroma plane alone (BT.709 Cb Cr: brightness left out, a chroma keyer's) or in brightness alone (BT.709
    luma)."""
    img = np.asarray(img, np.float32)
    c = np.asarray(color, np.float32)
    if space == "rgb":
        d = img - c
        return np.sqrt(np.einsum("hwc,hwc->hw", d, d) * np.float32(1.0 / 3.0))
    y = img @ LUMA
    yc = np.float32(c @ LUMA)
    if space == "luma":
        return np.abs(y - yc)
    cb = (img[..., 2] - y) * np.float32(1.0 / CB) - np.float32((c[2] - yc) / CB)
    cr = (img[..., 0] - y) * np.float32(1.0 / CR) - np.float32((c[0] - yc) / CR)
    return np.sqrt(cb * cb + cr * cr)


def matte(d, tol, soft, split, bands):
    """(h, w, 3) float32: how much of each plane is keyed out, 1 within `tol` (a number, or (h, w): each pixel's own)
    + its `split` of the key colour, falling to 0 over `soft` further (a hard step without it), crushed into `bands`
    equal steps (0: smooth)."""
    t = np.asarray(tol, np.float32)[..., None] + np.asarray(split, np.float32)
    d = np.asarray(d, np.float32)[..., None]
    if soft > 0:
        a = np.clip((t + np.float32(soft) - d) * np.float32(1.0 / soft), 0.0, 1.0)
    else:
        a = (d <= t).astype(np.float32)
    if bands:
        a = np.round(a * np.float32(bands)) * np.float32(1.0 / bands)
    return a.astype(np.float32)


def lay(img, back, a, gain, spill=None, d=None, tol=0.0, soft=0.0, work=None):
    """`img` with what shows through (`back`: (h, w, 3), or a colour) laid in by each plane's matte `a`, its planes
    pushed by `gain` first; with a `spill` ({color, amount, reach}) what is left near the key colour (`d`, the
    distance, under `tol` (a number or each pixel's) + `soft` + reach) stained toward its colour; all of it only where
    `work` ((h, w) 0..1, a mask) says. Clipped to 0..1."""
    img = np.asarray(img, np.float32)
    b = np.asarray(back, np.float32) * np.asarray(gain, np.float32)
    out = img + (b - img) * a
    if spill is not None:
        s = np.clip((np.asarray(tol, np.float32) + np.float32(soft + spill["reach"]) - d) *
                    np.float32(1.0 / spill["reach"]), 0.0, 1.0)
        s *= np.float32(spill["amount"]) * (1.0 - a.max(axis=-1))
        out += (np.asarray(spill["color"], np.float32) - out) * s[..., None]
    if work is not None:
        out = img + (out - img) * np.asarray(work, np.float32)[..., None]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def block_mean(a, b):
    """The mean of `a` ((h, w) or (h, w, c)) over its b x b blocks from the top left, (ceil(h / b), ceil(w / b)[, c])
    float32 (the blocks cut short by the edge padded with it)."""
    h, w = a.shape[:2]
    gh, gw = -(-h // b), -(-w // b)
    p = np.pad(np.asarray(a, np.float32), [(0, gh * b - h), (0, gw * b - w)] + [(0, 0)] * (a.ndim - 2), mode="edge")
    return p.reshape(gh, b, gw, b, *a.shape[2:]).mean(axis=(1, 3), dtype=np.float32)


def block_up(g, b, h, w):
    """A grid of b x b blocks (block_mean's) back to (h, w): each block's value on all its pixels."""
    return np.repeat(np.repeat(g, b, axis=0), b, axis=1)[:h, :w]


def read420(img, b):
    """`img` as a keyer reads 4:2:0 video pushed coarse: each pixel's own luma (BT.709) and the chroma of its b x b
    block."""
    img = np.asarray(img, np.float32)
    y = img @ LUMA
    c = block_up(block_mean(np.stack([img[..., 0] - y, img[..., 2] - y], -1), b), b, *img.shape[:2])
    r, bl = y + c[..., 0], y + c[..., 1]
    g = (y - LUMA[0] * r - LUMA[2] * bl) * np.float32(1.0 / LUMA[1])
    return np.stack([r, g, bl], -1)


def distance420(img, color, space, b):
    """`distance` of `img` read as 4:2:0 video in b x b blocks (read420): a chroma key comes in whole blocks, a key on
    all of the colour in blocks roughened by each pixel's luma, a luma key as it was."""
    if space == "luma" or b <= 1:
        return distance(img, color, space)
    if space == "rgb":
        return distance(read420(img, b), color, space)
    h, w = img.shape[:2]
    return block_up(distance(block_mean(img, b), color, space), b, h, w)


def front_past(xs, ys, size, reach, centre=None, target=None, half=0.0, edge=None, lead=False):
    """(len(ys), len(xs)) float32: the frame heights each point (`xs`, `ys` px) lies past a key's front, negative inside
    it: a ring `reach` frame heights round `centre` (px), a line `reach` in from an `edge` of a frame of `size`, or a
    wedge `half` radians either side of the way from `centre` to `target` (px), its tip `reach` of the way there (past
    its sides as far as past its tip). With `lead`, past its leading edge alone: a wedge's tip, an arc round its centre
    (beside the wedge and behind its tip a point lies inside it), a ring's or a line's front as it is."""
    W, H = size
    xs = np.asarray(xs, np.float32)[None, :]
    ys = np.asarray(ys, np.float32)[:, None]
    if edge is not None:
        r = {"top": ys + 0.5, "bottom": H - 0.5 - ys, "left": xs + 0.5, "right": W - 0.5 - xs}[edge]
        out = r * np.float32(1.0 / H) - np.float32(reach)
    else:
        dx, dy = xs - np.float32(centre[0]), ys - np.float32(centre[1])
        r = np.sqrt(dx * dx + dy * dy)
        if target is None:
            out = r * np.float32(1.0 / H) - np.float32(reach)
        else:
            vx, vy = target[0] - centre[0], target[1] - centre[1]
            L = max(math.hypot(vx, vy), 1.0)
            if lead:
                out = (r - np.float32(reach * L)) * np.float32(1.0 / H)
            else:
                ux, uy = np.float32(vx / L), np.float32(vy / L)
                along, across = dx * ux + dy * uy, np.abs(dy * ux - dx * uy)
                ca, sa = np.float32(math.cos(half)), np.float32(math.sin(half))
                side = np.where(along * ca + across * sa < 0.0, r, across * ca - along * sa)   # behind it: to its apex
                out = np.maximum(r - np.float32(reach * L), side) * np.float32(1.0 / H)
    return np.ascontiguousarray(np.broadcast_to(out, (ys.shape[0], xs.shape[1])), np.float32)


def noise_field(gh, gw, cell, seed):
    """(gh, gw) float32, about -1..1: smooth value noise, a value drawn every `cell` px (seeded), cubic between."""
    cell = max(float(cell), 1.0)
    ny, nx = int(gh / cell) + 3, int(gw / cell) + 3
    g = np.random.default_rng(seed).uniform(-1.0, 1.0, (ny, nx)).astype(np.float32)
    big = cv2.resize(g, (int(math.ceil(nx * cell)), int(math.ceil(ny * cell))), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(big[:gh, :gw])


def ember_of(hole, short, lead, em, cell, H, where=None):
    """(alpha, colour) of an ember on a grid of `cell` px cells of a frame `H` px tall, or None without a hole: each cell
    out of the `hole` (bool) burns as it lies near the hole (to em `width` frame heights, the em `colors` running out from
    it), as little as it is `short` of keying (to em `reach`, a colour distance), as much as the hole round it is a hole
    and not a speck (its share of the cells within `width`, of those the key works on where `where` (0..1) says: none
    under EMBER_SPECK, all from EMBER_WHOLE: a real picture keys in specks all over, and only an opening burns; a thread
    taken out is all of its own line) and, with a front, as little as it lies inside the front's leading edge (`lead`,
    frame heights past it: none `width` inside it; None without a front)."""
    if not hole.any():
        return None
    reach = H * em["width"] / cell                                    # the ember's width in cells
    dist = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, 5)
    u = np.clip((dist - np.float32(0.5)) * np.float32(1.0 / reach), 0.0, 1.0)
    alpha = (1.0 - u) * np.clip(1.0 - short * np.float32(1.0 / em["reach"]), 0.0, 1.0)
    k = 2 * max(int(round(reach)), 1) + 1
    if where is None:
        share = cv2.blur(hole.astype(np.float32), (k, k), borderType=cv2.BORDER_REPLICATE)
    else:
        w = np.asarray(where, np.float32)
        share = (cv2.blur(hole * w, (k, k), borderType=cv2.BORDER_REPLICATE) /
                 np.maximum(cv2.blur(w, (k, k), borderType=cv2.BORDER_REPLICATE), np.float32(1e-6)))
    alpha *= np.clip((share - np.float32(EMBER_SPECK)) * np.float32(1.0 / (EMBER_WHOLE - EMBER_SPECK)), 0.0, 1.0)
    if lead is not None:
        alpha *= np.clip(1.0 + lead * np.float32(1.0 / em["width"]), 0.0, 1.0)
    alpha[hole] = 0.0
    cols = np.asarray(em["colors"], np.float32)
    at = np.linspace(0.0, 1.0, len(cols))
    colour = np.stack([np.interp(u, at, cols[:, k]) for k in range(3)], -1).astype(np.float32)
    return alpha.astype(np.float32), colour


# ================================================================================================= over a cut
class KeyFx:
    """The keys' part of mkmmd.framefx.FrameFx (a mixin: it uses FrameFx's size, px, fps, frame0, fxs, _t, _get, _at,
    _point_of, _hit_times, _masked, _mix, _stem_of and _footage_of, and SkyFx's sky_picture). A key that uses what
    mkr-post does not draw (mkmmd.core.colorkey.grown) is drawn by `_key_grown`."""

    def _key_init(self):
        self._key_levels = {}             # (index, stem, timeline, smooth, range) -> the stem's loudness per frame
        self._key_trail = OrderedDict()   # (index, frame, how it keys) -> a cut frame's mattes, uint8, for its trail
        self._key_picks = OrderedDict()   # (index, colour key) -> the colour picked from the picture
        self._key_skies = {fx["sky"] for fx in self.fxs if fx["kind"] in CK.KINDS and fx.get("sky")}   # drawn by keys

    def key_trail(self, fx, g):
        """The mattes of the cut's frame `g` keyed as `fx` keys at `g`'s own tolerance (uint8, 0..255; None where the
        cut has no frame), kept for the frames after it whose `burn` reads them: a trail never depends on the order the
        frames come in."""
        memo = (fx["index"], g, tuple(self.key_color(fx, g)), fx["space"], fx["soft"], tuple(fx["split"]), fx["bands"],
                fx["spread"])
        if memo in self._key_trail:
            self._key_trail.move_to_end(memo)
            return self._key_trail[memo]
        pic = self._get(g) if g >= self.frame0 else None
        if pic is None:
            m = None
        elif CK.grown(fx):
            m = np.round(self.key_mattes(fx, g, pic, self.key_color(fx, g))[0] * 255.0).astype(np.uint8)
        else:
            m = np.round(matte(distance(pic, fx["color"], fx["space"]), self.key_tolerance(fx, g) -
                               self.key_spread(fx, g), fx["soft"], fx["split"], fx["bands"]) * 255.0).astype(np.uint8)
        self._key_trail[memo] = m
        while len(self._key_trail) > TRAIL:
            self._key_trail.popitem(last=False)
        return m

    def key_color(self, fx, frame, img=None):
        """A key's colour on `frame` (`img`: the picture as it reached the key there, None on a frame of its trail): its
        `color`, or its keys' there (mkmmd.core.colorkey.color_at), a pick read from the picture once."""
        if fx["colors"] is None:
            return fx["color"]
        return CK.color_at(fx, self._t(frame), lambda j: self.key_pick(fx, j, frame, img))

    def key_pick(self, fx, j, frame=None, img=None):
        """The colour of colour key `j` of a key: its own, or the median of the `size` px (at 1080) patch under its
        `pick` point on the picture of its second `at` as it reached the key (`img` when that is `frame`'s; else the
        cut's frame with the effects before the key applied again: PictureFx._reached), the same in any order."""
        k = fx["colors"][j]
        if k["pick"] is None:
            return k["color"]
        memo = (fx["index"], j, k["at"], k["size"], str(k["pick"]))
        if memo in self._key_picks:
            self._key_picks.move_to_end(memo)
            return self._key_picks[memo]
        g = FX.frame_of(k["at"], self.fps, self.frame0)
        pic = self._reached(fx, g, frame if img is not None else None, img)
        if pic is None:
            raise FileNotFoundError(f"fx {fx['index']} (key): the cut's frame {g} (clip second {k['at']:g}) a colour is "
                                    f"picked from is missing")
        w, h = self.size
        if k["pick"]["mode"] == "frame":
            x, y = k["pick"]["at"][0] * w - 0.5, k["pick"]["at"][1] * h - 0.5
        else:
            (x, y), _ = self._point_of(f"x{fx['index']}p{j}", g)
        r = max(int(round(k["size"] * self.px / 2.0)), 0)
        xi, yi = min(max(int(round(x)), 0), w - 1), min(max(int(round(y)), 0), h - 1)
        patch = np.asarray(pic, np.float32)[max(yi - r, 0):yi + r + 1, max(xi - r, 0):xi + r + 1].reshape(-1, 3)
        c = [float(v) for v in np.median(patch, axis=0)]
        self._seen.get(fx["index"], {}).pop(g, None)          # the colour is kept: not the picture it was read off
        self._key_picks[memo] = c
        while len(self._key_picks) > PICKS:
            self._key_picks.popitem(last=False)
        return c

    def key_level(self, fx, frame):
        """0..1, the loudness of a key's `follow` stem on `frame` (mkmmd.core.colorkey.levels over its span; a frame
        before the span reads its first)."""
        f = fx["follow"]
        memo = (fx["index"], f["stem"], f["timeline"], f["smooth"], f["range"])
        if memo not in self._key_levels:
            if self._stem_of is None:
                raise FileNotFoundError(f"fx {fx['index']} (key): no audio to follow")
            x, sr, pre = self._stem_of(f["timeline"], f["stem"])
            self._key_levels[memo] = CK.levels(x, sr, pre, self._t(fx["f0"]), self._t(fx["f1"]), self.fps,
                                               f["smooth"], f["range"])
        lv = self._key_levels[memo]
        return float(lv[min(max(frame - fx["f0"], 0), len(lv) - 1)])

    def key_tolerance(self, fx, frame):
        """A key's tolerance on `frame`: its keys, its `follow` stem's loudness and its pump on the hits."""
        level = self.key_level(fx, frame) if fx["follow"] is not None else 0.0
        times = self._hit_times(fx) if fx["pump"] else ()
        return CK.tolerance(fx, self._t(frame), level, times)

    def key_spread(self, fx, frame):
        """(h, w) float32, the tolerance a key with a `spread` loses at each pixel on `frame`: `spread` for each frame
        height of its distance from the `center` there (read on the span's first frame before the span); 0 without."""
        if not fx["spread"]:
            return 0.0
        (cx, cy), _ = self._at(fx, max(frame, fx["f0"]))
        w, h = self.size
        ys = (np.arange(h, dtype=np.float32) - np.float32(cy))[:, None]
        xs = (np.arange(w, dtype=np.float32) - np.float32(cx))[None, :]
        return np.sqrt(xs * xs + ys * ys) * np.float32(fx["spread"] / h)

    def key_back(self, fx, frame, img):
        """What shows through a key on `frame`: its clip's picture there (fitted to cover the frame, or seen through its
        `view`; with a `grade`, read in true colour and graded), its flat colour, the cut's frame `delay` frames before
        (the clip's first frame stands in before the clip), the picture of the sky it names, or the picture mended
        across its figure (`mend`: what lies under a wire, filled in from round it by OpenCV's Telea inpainting)."""
        if fx["source"] == "back":
            return np.asarray(fx["back"], np.float32)
        if fx["source"] == "delay":
            pic = self._get(max(frame - fx["delay"], self.frame0))
            return img if pic is None else pic
        if fx["source"] == "sky":
            e = SY.named(self.fxs, fx["sky"])
            if e is None or e["kind"] not in SY.KINDS:
                raise FX.FxError(f"fx {fx['index']} (key): sky {fx['sky']!r}: no `kind = \"sky\"` entry of that name")
            return self.sky_picture(e, frame)
        if fx["source"] == "mend":
            under = (self.key_under(fx, frame) > 0.0).astype(np.uint8)
            pic = cv2.inpaint((np.clip(img, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), under,
                              3.0 * max(MEND * self.px, 1.0), cv2.INPAINT_TELEA)
            return pic.astype(np.float32) * np.float32(1.0 / 255.0)
        if self._footage_of is None:
            raise FileNotFoundError(f"fx {fx['index']} (key): no footage to read")
        clip = _ff().clip_of(fx, self._footage_of)
        u = (frame - fx["f0"]) / self.fps
        if fx["view"] is None and fx["grade"] is None:
            return clip.picture(u, self.size, fx["in"], fx["rate"], fx["loop"], "cover", fx["focus"], fx["mirror"])
        from . import table as TBF
        true = fx["grade"] is not None
        if fx["view"] is None:
            pic = clip.picture(u, self.size, fx["in"], fx["rate"], fx["loop"], "cover", fx["focus"], fx["mirror"],
                               true=true)
        else:
            rgb = clip.frame(clip.index(u, fx["in"], fx["rate"], fx["loop"]), true=true)
            D = TB.view_map(fx["view"], self._t(frame), self.size, clip.size, 0.5 / self.fps)
            pic = TBF.carried_rgb(rgb, D, self.size, clip.size, 0.0)
        return TBF.trued(pic, fx["grade"]) if true else pic

    def key_matte(self, fx, frame, img):
        """((h, w, 3) mattes, (h, w) distance, tolerance) of a key on `frame`: the picture's own matte, and with a
        `burn` the mattes of the cut's frames before it (keyed at their own tolerance) kept as a trail, frame j back
        weighing `fade` ** j, the strongest counting."""
        tol = self.key_tolerance(fx, frame) - self.key_spread(fx, frame)
        d = distance(img, fx["color"], fx["space"])
        a = matte(d, tol, fx["soft"], fx["split"], fx["bands"])
        self._key_burn(fx, frame, a)
        return a, d, tol

    def _key_burn(self, fx, frame, a):
        """`a` (in place) with the trail of a key's `burn`."""
        for j in range(1, fx["burn"] + 1):
            m = self.key_trail(fx, frame - j)
            if m is not None:
                np.maximum(a, m.astype(np.float32) * np.float32(fx["fade"] ** j / 255.0), out=a)

    def _key(self, fx, frame, img):
        if FX.strength(fx, self._t(frame)) <= 0.0:
            return img
        if CK.grown(fx):
            return self._key_grown(fx, frame, img)
        a, d, tol = self.key_matte(fx, frame, img)
        out = lay(img, self.key_back(fx, frame, img), a, fx["gain"], fx["spill"], d, tol, fx["soft"],
                  self._masked(fx, frame))
        return self._mix(fx, frame, img, out)

    # ---------------------------------------------------------------- what mkr-post does not draw
    def key_cell(self, fx):
        """The px of a key's blocks (its `block`, at 1080), 1 without."""
        return max(int(round(fx["block"] * self.px)), 1) if fx["block"] > 0.0 else 1

    def key_past(self, fx, frame, b, lead=False):
        """(ceil(h / b), ceil(w / b)) float32: the frame heights the middle of each b x b block lies past a key's front on
        `frame` (its centre, target and reach there; the points read on the span's first frame before the span); with
        `lead`, past its leading edge alone (a wedge's tip: front_past)."""
        w, h = self.size
        xs = np.arange(0, w, b, dtype=np.float32) + np.float32((b - 1) / 2.0)
        ys = np.arange(0, h, b, dtype=np.float32) + np.float32((b - 1) / 2.0)
        reach = CK.reach_at(fx, self._t(frame))
        if fx["edge"] is not None:
            return front_past(xs, ys, self.size, reach, edge=fx["edge"])
        g = max(frame, fx["f0"])
        centre, _ = self._at(fx, g)
        target = None
        if fx["target"] is not None:
            if fx["target"]["mode"] == "frame":
                target = (fx["target"]["at"][0] * w - 0.5, fx["target"]["at"][1] * h - 0.5)
            else:
                target, _ = self._point_of(f"x{fx['index']}a", g)
        return front_past(xs, ys, self.size, reach, centre, target, math.radians(fx["angle"] / 2.0), lead=lead)

    def key_mattes(self, fx, frame, pic, colour):
        """((h, w, 3) mattes, (h, w) distance, (h, w) tolerance, the blocks' frame heights past the front or None) of a
        grown key on `frame` keying `colour` (its colour there) out of `pic`, read in blocks, at its tolerance lowered by
        its `spread` past its front and shaken by its `noise`, block by block."""
        w, h = self.size
        b = self.key_cell(fx)
        d = distance420(pic, colour, fx["space"], b)
        tol, past = self.key_tolerance(fx, frame), None
        if fx["spread"] > 0.0 or fx["noise"] is not None:
            T = np.full((-(-h // b), -(-w // b)), tol, np.float32)
            if fx["spread"] > 0.0:
                past = self.key_past(fx, frame, b)
                T -= np.float32(fx["spread"]) * np.maximum(past, 0.0)
            n = fx["noise"]
            if n is not None:
                seed = [n["seed"], CK.noise_step(fx, self._t(frame)), fx["index"]]
                T += np.float32(n["amount"]) * noise_field(T.shape[0], T.shape[1], n["size"] * self.px / b, seed)
            tol = block_up(T, b, h, w) if b > 1 else T
        else:
            tol = np.full((h, w), tol, np.float32)
        return matte(d, tol, fx["soft"], fx["split"], fx["bands"]), d, tol, past

    def key_ember(self, fx, frame, out, a, d, tol, past, work=None):
        """`out` with a key's `ember` burning round its hole (`a`'s mattes past a half) on `frame`, block by block: the
        pixels of about the key colour (short of its tolerance before the front lowers it by at most the ember's
        `reach`) within its `width` of an opening (not round specks: of the pixels it works on, `work`, (h, w) 0..1 or
        None), and not long inside the front's leading edge (a wedge's tip, not its sides), laid over the picture by its
        alpha, its light spilling close round it (`glow`, screened, over GLOW of its width): a thin burning edge running
        ahead of the hole."""
        em = fx["ember"]
        w, h = self.size
        b = self.key_cell(fx)
        hole = a.max(axis=-1)
        if b > 1:
            hole, d, tol = block_mean(hole, b), block_mean(d, b), block_mean(tol, b)
            if work is not None:
                work = block_mean(np.asarray(work, np.float32), b)
        short = d - tol - np.float32(fx["soft"])
        lead = None
        if past is not None:
            short -= np.float32(fx["spread"]) * np.maximum(past, 0.0)
            lead = past if fx["target"] is None else self.key_past(fx, frame, b, lead=True)
        got = ember_of(hole >= 0.5, short, lead, em, b, h, work)
        if got is None:
            return out
        alpha, colour = got
        light = colour * alpha[..., None]
        sigma = GLOW * em["width"] * h / b
        glow = cv2.GaussianBlur(light, (0, 0), sigma) if sigma > 0.3 else light
        if b > 1:
            alpha, colour = block_up(alpha, b, h, w), block_up(colour, b, h, w)
            glow = cv2.resize(glow, (glow.shape[1] * b, glow.shape[0] * b), interpolation=cv2.INTER_LINEAR)[:h, :w]
        out = out + (colour - out) * alpha[..., None]
        g = np.clip(glow * np.float32(em["glow"]), 0.0, 1.0)
        return np.clip(1.0 - (1.0 - out) * (1.0 - g), 0.0, 1.0).astype(np.float32)

    def key_under(self, fx, frame):
        """(h, w) float32 0..1: where a `mend` works: all of its figure (a thread a pixel wide covers a pixel by half or
        less) as the cut-out look draws it (mkmmd.core.cutout: each piece lifted off the one under it and cut by
        wandering scissors, and its shadow cast that look's offset away: a figure layer is the objects' own coverage,
        and on a thread the line one sees is mostly its shadow), MEND px (at 1080) round that, its edge softened over a
        pixel."""
        w, h = self.size
        m = (self._figure(fx, frame) > 0.02).astype(np.uint8)
        dx, dy = (o * h for o in CO.SHADOW["offset"])
        n = int(math.ceil(max(abs(dx), abs(dy))))
        swept = m.copy()
        for k in range(1, n + 1):                       # the figure swept out to its shadow, a px a step
            M = np.float32([[1.0, 0.0, dx * k / n], [0.0, 1.0, dy * k / n]])
            np.maximum(swept, cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST), out=swept)
        r = max(int(round((MEND + CO.CUTOUT["lift"] + CO.CUTOUT["rough"]) * self.px)), 1)
        m = cv2.dilate(swept, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        return np.clip(cv2.GaussianBlur(m.astype(np.float32), (3, 3), 0.0) * 2.0, 0.0, 1.0)

    def _key_grown(self, fx, frame, img):
        a, d, tol, past = self.key_mattes(fx, frame, img, self.key_color(fx, frame, img))
        self._key_burn(fx, frame, a)
        back = self.key_back(fx, frame, img)
        work = self.key_under(fx, frame) if fx["source"] == "mend" else self._masked(fx, frame)
        if fx["ember"] is None:
            out = lay(img, back, a, fx["gain"], fx["spill"], d, tol, fx["soft"], work)
        else:
            out = self.key_ember(fx, frame, lay(img, back, a, fx["gain"], fx["spill"], d, tol, fx["soft"]), a, d, tol,
                                 past, work)
            if work is not None:
                out = (img + (out - img) * np.asarray(work, np.float32)[..., None]).astype(np.float32)
        return self._mix(fx, frame, img, out)
