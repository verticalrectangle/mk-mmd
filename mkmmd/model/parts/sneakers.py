"""High-top sneakers (part `sneakers`, numpy only): a canvas upper closed over the instep and up past the ankle, a
padded rolled collar, a platform rubber sole, and a painted face: cream rubber foxing round the bottom and a big toe
cap, speckled, laces across the front, a stripe on each side running back from the cap and up the heel, fading between
two colours, tread marks round the sole.

The shoe is the Mary-Jane's machinery in outfit_legs fitted to the foot (Foot, build_upper, build_collar, build_sole) with
a sneaker's settings: no throat opening, the top line high round the ankle, no strap. Its canvas keeps `min_gap` off the
skin and `under_gap` over every garment built before it on the foot, at its vertices and across its quads (a sock: its
own offset and smoothing stand it further off the toes than the skin, and a canvas cleared of the skin alone let it
through the toe box). Its face is one texture in the upper's own grid coordinates: u round the foot from the heel (u =
0.5 at the toe), v from the welt (0) to the top line (1), so the cap, laces and stripes stay where they belong on any
foot; with `paint` the same texture is painted from the shoe's shape instead (`paint_face`).

Spec `[sneakers]`: `shoe` (outfit_legs DEFAULTS["shoe"] keys, merged over SHOE below), `under_gap` 0.0015 (metres x S),
`last` (`enabled` false: the canvas offset from the foot's own skin, as the Mary-Jane's; true: drawn over a designed
last, `last_upper`, all lengths metres x S: a toe box `h` over the foot's floor back to the vamp, which starts `vamp.at`
of the shoe's length from its front and rises at `vamp.angle` degrees to the ankle joint's height; the plan outline the
foot's below the ankle joint, `ease` off and `room` more before the toes over the last `room_len`; the edge rounded over
`round`, growing by `grow` times the height the top stands over the toe box; the top smoothed over `smooth`; the shaft
is drawn straight up to the collar (`straight`: in front, up to the azimuth `az[0]` degrees from the toe, from `front`
over the toe box's top, so the vamp climbs in one line from just behind the cap; behind, from `az[1]` on, from the
welt; between them from between), so it narrows from the foot to the collar as a padded high-top does instead of
hugging the leg), the grid face: `foxing` (v), `cap` (v at the toe,
degrees round), `speckles` (count, seed), `laces` (count, v range, half_deg, width), `stripe` (front / back: [degrees
from the toe, v] of its middle line at each end, width in v, taper), `tread` (v range of the ticks on the sole, `width`
a tick's share of its `pitch` in metres, `line` the share of the sole's wall drawn in ink along its top: low, narrow
ticks from v 0 are lugs cut into its bottom edge), and `paint` (`enabled` false; true paints the face from the shoe's
shape, in its side view: s the share of the shoe's length back from its front, h the share of its height from the welt
to the collar; `cap` [s at the welt, h at the front], the semi-axes of the ellipse the toe cap's back edge follows;
`stripe` a band along a quadratic curve from `start` (near the top of the heel) by `via` to `end` (by the sole, behind
the cap), [s, h] each, `width` [at its start, at its end] metres x S, drawn where the shoe faces sideways (the lateral
part of its normal above `side`), stripe_back at its start to stripe_front at its end; `panel` the rubber between the
stripe, the sole and the heel, perforated with dots `dots` [u, v] apart in the texture, `dot` their radius as a share of
that, kept `margin` texels off its edges; `laces` `count` level strokes up the front between `z` [lo, hi] (shares of
the height from the toe box's top to the collar), each a light bar `bar` tall and `half` long either side of the
middle (metres x S) between two fine ink lines; `ink` the width of every drawn line, metres x S), `badge` (`enabled`
false; true: one round patch in colour `badge` laid `lift` (metres x S) over the canvas, a mesh and a material of its
own (スニーカー印) so a look outlines it and gives it its own tone, its middle `at` [degrees from the toe, v] of the
upper's grid and its half sizes `r` [degrees, v] (give both so it is round on the foot: a degree is the girth there /
360, a unit of v the height from the welt to the top line); on the tongue it sits at degree 0 above the laces), `pieces`
(`enabled` false; true: what a drawing outlines becomes geometry and materials of its own, so a look that draws by
material, a pencil above all, draws a sneaker: the rubber toe cap and foxing of the face laid over the canvas, its
edge the painted one (スニーカー先), the padded
collar (スニーカー襟), `laces.count` crossed laces over the tongue laid `laces.lift` (metres x S) over the canvas between
`laces.v` [lo, hi], each rung an X `laces.half_deg` degrees either side of the front and `laces.width` (v) wide
(スニーカー紐), and the sole's wall split at `tread` (a share of its height) into its upper band and a tread band under
it (スニーカー溝): a line along the sole's side), `shade` (the toon
shade multipliers of the `upper` [0.84, 0.80, 0.90] and the `sole` [0.84, 0.82, 0.80]: lighter keeps a pale shoe pale
in its shade); `[colors.sneakers]` upper, cap, sole, lace, speckle, stripe_front, stripe_back, panel, dot, tread, badge, ink
(the outlines of the rubber, the stripes and the laces, and the sole's top edge). Materials スニーカー (upper and
collar, painted) and スニーカー底 (sole)."""
import numpy as np

from .. import spec as SP
from ..build import builder
from ..part import Part
from . import outfit as OU
from . import outfit_fit as FT
from . import outfit_geo as G
from . import outfit_legs as LG
from . import outfit_wear as WR

SHOE = {"collar": {"az": [0.0, 45.0, 90.0, 135.0, 180.0], "h": [0.044, 0.042, 0.040, 0.037, 0.040]},
        "collar_flare": 0.0035, "collar_r": 0.0045, "throat": {"w_start": 0.0, "w_end": 0.0},
        "ease": 0.0042, "min_gap": 0.0034}
DEFAULTS = {"shoe": {}, "under_gap": 0.0015,
            "last": {"enabled": False, "h": 0.064, "round": 0.032, "grow": 1.0, "room": 0.002, "room_len": 0.040,
                     "smooth": 0.008, "vamp": {"at": 0.31, "angle": 26.0},
                     "straight": {"az": [50.0, 110.0], "front": 0.008}},
            "foxing": 0.16, "cap": {"v": 0.46, "deg": 68.0},
            "speckles": {"count": 70, "seed": 7},
            "laces": {"count": 4, "v": [0.50, 0.92], "half_deg": 14.0, "width": 0.016},
            "stripe": {"front": [52.0, 0.20], "back": [172.0, 0.86], "width": 0.16, "taper": 0.35},
            "tread": {"v": [0.0, 0.45], "width": 0.24, "pitch": 0.012, "line": 0.07},
            "shade": {"upper": [0.84, 0.80, 0.90], "sole": [0.84, 0.82, 0.80]},
            "badge": {"enabled": False, "at": [0.0, 0.86], "r": [12.0, 0.06], "lift": 0.0006},
            "pieces": {"enabled": False, "tread": 0.45,
                       "laces": {"count": 5, "v": [0.40, 0.80], "half_deg": 15.0, "width": 0.035, "lift": 0.0022}},
            "paint": {"enabled": False, "cap": [0.44, 0.47],
                      "stripe": {"start": [0.97, 0.75], "via": [0.72, 0.10], "end": [0.45, 0.02],
                                 "width": [0.039, 0.010]},
                      "side": 0.35, "panel": {"dots": [0.012, 0.030], "dot": 0.16, "margin": 4},
                      "laces": {"count": 4, "z": [0.22, 0.88], "half": 0.017, "bar": 0.0045}, "ink": 0.0008}}
COLORS = {"upper": "#efdeeb", "cap": "#f6f6e8", "sole": "#f6f6e8", "lace": "#faf8f2", "speckle": "#6a645d",
          "stripe_front": "#93b1f2", "stripe_back": "#c98af0", "panel": "#f6f6e8", "dot": "#8a8290",
          "tread": "#4f4a44", "badge": "#e8742c", "ink": "#3b3540"}
MAT_UPPER = "スニーカー"
MAT_SOLE = "スニーカー底"
MAT_BADGE = "スニーカー印"
MAT_PIECES = ("スニーカー先", "スニーカー襟", "スニーカー紐", "スニーカー溝")     # rubber, collar, laces, tread


def mat_names(c):
    """The part's material names in order for the spec `c`: upper and sole, the badge's, the pieces'."""
    return ([MAT_UPPER, MAT_SOLE] + ([MAT_BADGE] if c["badge"]["enabled"] else [])
            + (list(MAT_PIECES) if c["pieces"]["enabled"] else []))
PAINT_SIZE = (2048, 512)


def face_texture(col, c, size=(1024, 256)):
    """The upper's face (h, w, 4) uint8 in its grid coordinates: x = u (0 the heel, 0.5 the toe, 1 the heel again),
    y = 1 - v (row 0 is the top line). A cream rubber foxing round the bottom (`foxing`, v) and a toe cap over the front
    (`cap`: v at the toe, degrees round), small speckles on the rubber, laces across the front, and on each side a
    stripe running from low at the front (its colour stripe_front) back and up the heel (stripe_back); every piece's
    edge (the rubber's, the stripe's, each lace's) drawn in ink, as the drawing outlines them."""
    W, H = size
    u = (np.arange(W) + 0.5) / W
    v = 1.0 - (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(u, v)
    deg = (U - 0.5) * 360.0                                         # degrees from the toe, + towards her outer side
    img = np.broadcast_to(col["upper"], (H, W, 3)).copy()
    st = c["stripe"]
    (d0, v0), (d1, v1) = st["front"], st["back"]
    a = np.abs(deg)
    t = np.clip((a - d0) / (d1 - d0), 0.0, 1.0)
    mid = v0 + (v1 - v0) * t ** 1.6                                 # flat along the side, sweeping up the heel
    half = 0.5 * st["width"] * (1.0 - st["taper"] * (1.0 - t))
    inside = (a >= d0) & (a <= d1) & (np.abs(V - mid) <= half)
    grad = col["stripe_front"][None, None, :] * (1 - t[..., None]) + col["stripe_back"][None, None, :] * t[..., None]
    img = np.where(inside[..., None], grad, img)
    cp = c["cap"]
    cap_h = cp["v"] * np.sqrt(np.clip(1.0 - (deg / cp["deg"]) ** 2, 0.0, 1.0))
    rubber = (V <= np.maximum(cap_h, c["foxing"]))
    img = np.where(rubber[..., None], col["cap"], img)
    ink = (WR.ink_edges(inside) & ~rubber) | WR.ink_edges(rubber)
    sp = c["speckles"]
    rng = np.random.default_rng(int(sp["seed"]))
    for _ in range(int(sp["count"])):
        dk = rng.uniform(-180.0, 180.0)
        lim = max(cp["v"] * np.sqrt(max(1.0 - (dk / cp["deg"]) ** 2, 0.0)), c["foxing"])
        vk = rng.uniform(0.25, 0.85) * lim
        r = np.hypot((deg - dk) / 0.6, (V - vk) / 0.006)
        img = np.where((r < 1.0)[..., None], col["speckle"], img)
    lc = c["laces"]
    for k in range(int(lc["count"])):
        vk = lc["v"][0] + (lc["v"][1] - lc["v"][0]) * (k + 0.5) / lc["count"]
        bar = (np.abs(deg) <= lc["half_deg"]) & (np.abs(V - vk - 0.012 * np.sin(deg / lc["half_deg"] * 1.6)) <= 0.5 * lc["width"])
        img = np.where(bar[..., None], col["lace"], img)
        ink = (ink & ~bar) | WR.ink_edges(bar)
    return WR._rgba(np.where(ink[..., None], col["ink"], img))


def badge_patch(P, N, uu, bd, S, n=8):
    """The badge: a round patch over the upper's grid P (J, K1, 3) with its normals N, laid `lift` x S off it along them;
    its middle `at` [degrees from the toe, v] and half sizes `r` [degrees, v]; the grid's column u are `uu` (J + 1,),
    its rows v evenly 0 (the welt) to 1 (the top line). A square grid mapped onto the disc: quads only."""
    s = np.linspace(-1.0, 1.0, n + 1)
    X, Y = np.meshgrid(s, s, indexing="ij")
    dx, dy = X * np.sqrt(1.0 - 0.5 * Y * Y), Y * np.sqrt(1.0 - 0.5 * X * X)
    return surface_patch(P, N, uu, bd["at"][0] + bd["r"][0] * dx, bd["at"][1] + bd["r"][1] * dy, bd["lift"] * S, 2,
                         "badge")


def surface_patch(P, N, uu, deg, v, lift, mat, tag):
    """Quads over the upper's grid P (J, K1, 3) (normals N, column u `uu`) at the grid points (deg, v) (two arrays of
    one shape (a, b): degrees from the toe, v from the welt), laid `lift` metres off it along its normals."""
    J, K1 = P.shape[:2]
    u = (0.5 + np.asarray(deg, float) / 360.0) % 1.0
    v = np.clip(np.asarray(v, float), 0.0, 1.0)
    jf = np.interp(u, uu, np.arange(J + 1, dtype=float))
    kf = v * (K1 - 1)
    j0 = np.floor(jf).astype(int) % J
    k0 = np.minimum(np.floor(kf).astype(int), K1 - 2)
    a, b = (jf - np.floor(jf))[..., None], (kf - k0)[..., None]
    j1 = (j0 + 1) % J

    def lerp(A):
        return ((1 - a) * (1 - b) * A[j0, k0] + a * (1 - b) * A[j1, k0] + (1 - a) * b * A[j0, k0 + 1]
                + a * b * A[j1, k0 + 1])
    nrm = lerp(N)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-9)
    V = (lerp(P) + nrm * lift).reshape(-1, 3)
    a, b = u.shape
    quads = [(i * b + k, i * b + k + 1, (i + 1) * b + k + 1, (i + 1) * b + k) for i in range(a - 1) for k in range(b - 1)]
    p = G.Patch(V, quads, np.full((4 * len(quads), 2), 0.5), None, mat, tag)
    return G.orient_outward(p, V - nrm.reshape(-1, 3))


def lace_patches(P, N, uu, lc, S, mat):
    """The crossed laces: per rung two diagonal strips over the front (the second a hair higher where they cross)."""
    lo, hi = lc["v"]
    n = int(lc["count"])
    dv = 0.35 * (hi - lo) / max(n, 1)
    s = np.linspace(0.0, 1.0, 9)[:, None]
    t = np.array([-1.0, 1.0])[None, :]
    out = []
    for k in range(n):
        vk = lo + (hi - lo) * (k + 0.5) / n
        for i, sg in enumerate((1.0, -1.0)):
            deg = sg * lc["half_deg"] * (2.0 * s - 1.0) + 0.0 * t
            v = vk - dv + 2.0 * dv * s + 0.5 * lc["width"] * t
            out.append(surface_patch(P, N, uu, deg, v, lc["lift"] * S * (1.0 + 0.6 * i), mat, "lace"))
    return out


def split_patch(p, keep, mat, tag):
    """The faces of patch `p` where `keep` (one bool per face) as a patch of material `mat` (the vertices all kept)."""
    keep = np.asarray(keep, bool)
    sizes = [len(f) for f in p.f]
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    rows = [r for f, st, k in zip(p.f, starts, keep) if k for r in range(st, st + len(f))]
    return G.Patch(p.v, [f for f, k in zip(p.f, keep) if k], None if p.uv is None else np.asarray(p.uv)[rows], None,
                   mat, tag)


def sole_texture(col, c, size=(256, 64)):
    """The sole wall's face: cream rubber with tread ticks (`tread`: v range, `width` share of a tick's period) and an
    ink line along its top (`line`, a share of its height), where it meets the upper (x = u in ticks, y = 1 - v)."""
    W, H = size
    u = (np.arange(W) + 0.5) / W
    v = 1.0 - (np.arange(H) + 0.5) / H
    U, V = np.meshgrid(u, v)
    tr = c["tread"]
    tick = (np.abs(U - 0.5) < 0.5 * tr["width"]) & (V >= tr["v"][0] + 0.08) & (V <= tr["v"][1])
    img = np.where(tick[..., None], col["tread"], col["sole"])
    return WR._rgba(np.where((V >= 1.0 - tr["line"])[..., None], col["ink"], img))


def _grid_uv(theta, K1):
    """Per-column u (from the heel, the seam there) and the column order that makes it increase."""
    u = ((np.asarray(theta, float) + np.pi) % (2 * np.pi)) / (2 * np.pi)
    order = np.argsort(u)
    return u, order


def _under(under, F, z_top):
    """The surface (outfit_legs.Surface, in the foot's left-like space) of the garments `under` (a Skin) on this foot
    below z_top, None when there are none."""
    if under is None:
        return None
    cen = under.verts[under.tris].mean(1)
    sk = under.where(None, tri_mask=(cen[:, 0] * F.sg > 0.0) & (cen[:, 2] < z_top))
    if not len(sk.tris):
        return None
    return LG.Surface(LG.mirror_skin(sk) if F.side == "R" else sk)


def _over(F, srf_u, pts):
    """(n,) how far the points stand over the garment under them, measured as the skin measures: their signed distance
    to the skin less that of the garment's closest point (a garment is an open, offset sheet: its own side is no
    guide), and the skin's (signed distance, closest triangle, barycentric) at the points."""
    ds, _, tri, bary = F.srf.closest(pts)
    qk = srf_u.closest(pts)[1]
    return ds - F.srf.closest(qk)[0], ds, tri, bary


def clear_points(F, srf_u, pts, gap, iters=4):
    """The points moved out along the skin's normal until each stands `gap` over the garment under it (`_over`)."""
    pts = np.array(pts, float)
    for _ in range(iters):
        over, _, tri, bary = _over(F, srf_u, pts)
        need = gap - over
        bad = need > 1e-6
        if not bad.any():
            break
        pts[bad] += F.srf.normal_at(tri[bad], bary[bad]) * need[bad, None]
    return pts


def clear_under(F, srf_u, P, gap, iters=4):
    """The grid P (J, K1, 3), closed in j, moved out along the skin's normal until its vertices and its quads' centres
    and edge middles stand `gap` over the garment under it (`_over`): a garment's bump between two rows comes through a
    canvas cleared at its vertices alone. Each vertex goes out by the most any sample it carries needs."""
    J, K1 = P.shape[:2]
    idx = np.arange(J * K1).reshape(J, K1)
    nxt = np.roll(idx, -1, 0)
    a, b, c, d = idx[:, :-1].ravel(), idx[:, 1:].ravel(), nxt[:, 1:].ravel(), nxt[:, :-1].ravel()
    owners = [[idx.ravel()], [a, b, c, d], [a, d], [b, c], [a, b], [d, c]]
    P = P.reshape(-1, 3).copy()
    for _ in range(iters):
        samples = [P, 0.25 * (P[a] + P[b] + P[c] + P[d]), 0.5 * (P[a] + P[d]), 0.5 * (P[b] + P[c]),
                   0.5 * (P[a] + P[b]), 0.5 * (P[d] + P[c])]
        over = _over(F, srf_u, np.concatenate(samples))[0]
        need = np.zeros(len(P))
        s0 = 0
        for smp, own in zip(samples, owners):
            nk = gap - over[s0:s0 + len(smp)]
            s0 += len(smp)
            for o in own:
                np.maximum.at(need, o, nk)
        bad = need > 1e-6
        if not bad.any():
            break
        _, _, tri, bary = F.srf.closest(P[bad])
        P[bad] += F.srf.normal_at(tri, bary) * need[bad, None]
    return P.reshape(J, K1, 3)


def _inside_poly(pts, poly):
    """(n,) bool: the plan points pts (n, 2) inside the closed polygon poly (k, 2) (even-odd rule)."""
    a, b = poly, np.roll(poly, -1, 0)
    x, y = pts[:, :1], pts[:, 1:]
    span = (a[None, :, 1] > y) != (b[None, :, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xc = a[None, :, 0] + (y - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / (b[None, :, 1] - a[None, :, 1])
    return (np.count_nonzero(span & (x < xc), axis=1) % 2) == 1


def _dist_poly(pts, poly):
    """(n,) distance of the plan points pts (n, 2) to the edges of the closed polygon poly (k, 2)."""
    a, e = poly, np.roll(poly, -1, 0) - poly
    l2 = np.maximum((e * e).sum(1), 1e-18)
    t = np.clip(((pts[:, None, :] - a[None]) * e[None]).sum(2) / l2[None], 0.0, 1.0)
    q = a[None] + t[..., None] * e[None]
    return np.sqrt(((pts[:, None, :] - q) ** 2).sum(2)).min(1)


def straighten(P2, z_h):
    """A meridian polyline P2 (n, 2) of (distance from the ankle axis, z), from the welt up, with its part from height
    z_h up replaced by its outer envelope (the least concave r(z) over it): hollows such as the one above the heel are
    spanned by straight lines, as a padded shaft spans them."""
    i0 = int(np.searchsorted(np.maximum.accumulate(P2[:, 1]), z_h))
    if i0 >= len(P2) - 2:
        return P2
    if i0 > 0:                                                       # start exactly at z_h
        f = (z_h - P2[i0 - 1, 1]) / max(P2[i0, 1] - P2[i0 - 1, 1], 1e-12)
        start = P2[i0 - 1] + f * (P2[i0] - P2[i0 - 1])
        part = np.vstack([start, P2[i0:]])
    else:
        part = P2.copy()
    o = np.lexsort((part[:, 0], part[:, 1]))
    hull = []
    for p in part[o][:, ::-1]:                                       # (z, r), the upper hull from low z to high z
        while len(hull) >= 2 and ((hull[-1][0] - hull[-2][0]) * (p[1] - hull[-2][1])
                                  - (hull[-1][1] - hull[-2][1]) * (p[0] - hull[-2][0])) >= 0.0:
            hull.pop()
        hull.append(p)
    hz, hr = np.array(hull).T
    part[:, 0] = np.maximum(part[:, 0], np.interp(part[:, 1], hz, hr))
    return np.vstack([P2[:i0], part]) if i0 > 0 else part


def last_upper(F, shoe, lc):
    """The upper drawn over a designed last instead of offset from the foot's own skin (`[sneakers] last`, the module
    docstring): its top along the foot is the toe box's to the vamp, rising at the vamp's angle behind it to the ankle
    joint's height, never under the skin; across, it is rounded at the plan outline's edge, the more the higher it
    stands; the leg above it is its skin eased, and the shaft is drawn straight from the foot up to the collar. The grid
    is laid like outfit_legs.build_upper's (columns at equal steps round the welt outline, rows from the welt to the top
    line at equal steps along each, the collar's height by azimuth) and kept `min_gap` off the skin. Returns
    build_upper's dict (P, raw, theta, z_p, n) and the heights of the welt and the toe box's top (z_w, z_cap)."""
    S = F.S
    M, K = int(shoe["columns"]), int(shoe["rows"])
    ease = shoe["ease"] * S
    z_w = F.floor + shoe["welt_h"] * S
    z_a = float(F.ankle[2])
    z_p = F.floor + shoe["pivot"] * (z_a - F.floor)
    z_cap = F.floor + lc["h"] * S
    V = F.skin.verts[np.unique(F.skin.tris)]
    foot = V[V[:, 2] < z_a]
    fwd = G.unit(np.array([F.toe_end[0] - F.c_a[0], F.toe_end[1] - F.c_a[1]]))
    # the plan outline: the foot's hull, eased, with room before the toes
    out = LG._resample_closed(LG.hull2d(foot[:, :2]), 4 * M)
    tan = np.roll(out, -1, 0) - np.roll(out, 1, 0)
    n2 = G.unit(np.stack([tan[:, 1], -tan[:, 0]], 1))
    if np.sum((n2 * (out - out.mean(0))).sum(1)) < 0:
        n2 = -n2
    xo = (out - F.c_a) @ fwd
    front = G.smoothstep(np.clip((xo - (xo.max() - lc["room_len"] * S)) / (lc["room_len"] * S), 0.0, 1.0))
    out = LG.smooth_rows(out + n2 * (ease + lc["room"] * S * front)[:, None], 4)
    xo = (out - F.c_a) @ fwd
    x_front, x_back = float(xo.max()), float(xo.min())
    # the top along the foot: the toe box, the vamp rising behind it, the skin eased under both, the ankle's height
    step = 0.002
    x0 = x_back - step
    nb = int(np.ceil((x_front - x0) / step)) + 2
    xb = x0 + step * np.arange(nb)
    x_v = x_front - lc["vamp"]["at"] * (x_front - x_back)
    top = np.full(nb, -np.inf)
    xs = (foot[:, :2] - F.c_a) @ fwd
    np.maximum.at(top, np.clip(((xs - x0) / step).astype(int), 0, nb - 1), foot[:, 2] + ease)
    design = z_cap + np.clip(x_v - xb, 0.0, None) * np.tan(np.radians(lc["vamp"]["angle"]))
    top = np.minimum(np.maximum(top, design), z_a)
    box = max(int(round(lc["smooth"] * S / step)), 1) | 1
    top = np.convolve(np.pad(top, box // 2, mode="edge"), np.ones(box) / box, mode="valid")
    # the last as a height field over the plan (1 mm), rounded at its edge
    lo, hi = out.min(0) - 0.002, out.max(0) + 0.002
    gx, gy = np.arange(lo[0], hi[0], 0.001), np.arange(lo[1], hi[1], 0.001)
    XY = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    ins = np.zeros(len(XY), bool)
    dd = np.zeros(len(XY))
    for s in range(0, len(XY), 4096):
        ins[s:s + 4096] = _inside_poly(XY[s:s + 4096], out)
    dd[ins] = np.concatenate([_dist_poly(XY[ins][s:s + 2048], out) for s in range(0, int(ins.sum()), 2048)])
    tx = np.interp((XY - F.c_a) @ fwd, xb, top)
    rr = lc["round"] * S + lc["grow"] * np.clip(tx - z_cap, 0.0, None)
    rho = np.sqrt(np.clip(1.0 - (1.0 - np.minimum(dd / rr, 1.0)) ** 2, 0.0, 1.0))
    ZG = np.where(ins, z_w + (tx - z_w) * rho, -np.inf).reshape(len(gx), len(gy))
    # rays from the ankle axis at the pivot: the last's surface, or the skin eased, whichever is further out
    pts = LG._resample_closed(out, M)
    d = pts - F.c_a
    theta = np.sort(np.mod(np.arctan2(d[:, 0], -d[:, 1]), LG.TAU))
    phi = np.radians(np.arange(-70.0, 82.0, 0.5))
    ts = np.arange(0.0, 0.30, 0.0005)
    knots = np.array(shoe["collar"]["az"], float)
    hs = np.array(shoe["collar"]["h"], float) * S
    (st0, st1), z_f = lc["straight"]["az"], z_cap + lc["straight"]["front"] * S
    grid = np.zeros((M, K + 1, 3))
    for j, th in enumerate(theta):
        dr = np.array([np.sin(th), -np.cos(th)])
        R = ts[None, :] * np.cos(phi)[:, None]
        Z = z_p + ts[None, :] * np.sin(phi)[:, None]
        X = F.c_a[0] + R * dr[0]
        Y = F.c_a[1] + R * dr[1]
        ix = np.clip(np.rint((X - gx[0]) / 0.001).astype(int), 0, len(gx) - 1)
        iy = np.clip(np.rint((Y - gy[0]) / 0.001).astype(int), 0, len(gy) - 1)
        inside = (Z >= z_w) & (Z <= ZG[ix, iy])
        first_out = np.argmin(inside, axis=1)
        t_last = np.where(inside.all(1), ts[-1], ts[np.maximum(first_out - 1, 0)] * (first_out > 0))
        mer = LG.meridian(F, th, z_p, m=720, close=shoe["close"] * S / 0.05)
        if mer is not None:
            ph_s = np.arctan2(mer[:, 1] - z_p, mer[:, 0])
            r_s = np.hypot(mer[:, 0], mer[:, 1] - z_p)
            o = np.argsort(ph_s)
            r_skin = np.interp(phi, ph_s[o], r_s[o], left=0.0, right=0.0) + ease
            t_last = np.maximum(t_last, r_skin)
        t_last = LG.smooth_rows_open(t_last[:, None], 3)[:, 0]
        r_, z_ = t_last * np.cos(phi), z_p + t_last * np.sin(phi)          # from the bottom (phi rising) up
        low = z_ <= z_w + 0.002 * S                                   # the footprint: the widest point on the welt plane
        if not low.any():
            raise ValueError(f"sneakers: the last does not reach its welt at azimuth {np.degrees(th):.0f}")
        b = int(np.argmax(np.where(low, r_, -np.inf)))
        z_[b] = z_w
        tz = z_a + float(LG._interp_periodic_abs(th, knots, hs))
        e = LG._first_cross(z_[b:], tz, False)
        if e is None or e <= 0:
            raise ValueError("sneakers: the last has no section from the welt to the top line at azimuth "
                             f"{np.degrees(th):.0f}")
        e = b + e
        idx = np.arange(len(z_))
        pl = np.stack([r_, z_], 1)
        f_ = np.concatenate([[b], idx[(idx > b) & (idx < e)], [e]])
        P2 = np.stack([np.interp(f_, idx, pl[:, 0]), np.interp(f_, idx, pl[:, 1])], 1)
        az = abs((np.degrees(th) + 180.0) % 360.0 - 180.0)
        P2 = straighten(P2, z_f + (z_w - z_f) * float(G.smoothstep(np.clip((az - st0) / (st1 - st0), 0.0, 1.0))))
        s_all = LG._poly_len(P2)
        ss = np.linspace(0.0, s_all[-1], K + 1)
        rr_, zz = np.interp(ss, s_all, P2[:, 0]), np.interp(ss, s_all, P2[:, 1])
        grid[j, :, 0] = F.c_a[0] + rr_ * dr[0]
        grid[j, :, 1] = F.c_a[1] + rr_ * dr[1]
        grid[j, :, 2] = zz
    raw = LG.smooth_grid(grid, 2, 0.5)
    raw[:, 0, 2] = z_w
    dmin = shoe["min_gap"] * S
    P, _ = LG.push_out(F.srf, raw.reshape(-1, 3), dmin, iters=4)
    P = LG.clear_quads(F.srf, P.reshape(grid.shape), dmin * 0.85, iters=6)
    centre = np.array([F.c_a[0], F.c_a[1], z_p])
    n = LG.grid_normals(LG.smooth_grid(P, int(shoe["normal_smooth"]), 0.5), centre)
    return {"P": P, "raw": raw, "theta": theta, "z_p": z_p, "n": n, "z_w": z_w, "z_cap": z_cap}


def texel_points(P, uu, size):
    """(H, W, 3) the point of the grid P (J, K1, 3, columns in the order of uu) under the centre of every texel of a
    face texture in its coordinates (row 0 the top line): `uu` (J + 1,) the columns' u, the first one repeated + 1."""
    W, H = size
    J, K1 = P.shape[:2]
    u = (np.arange(W) + 0.5) / W
    u = np.where(u < uu[0], u + 1.0, u)
    v = 1.0 - (np.arange(H) + 0.5) / H
    j = np.clip(np.searchsorted(uu, u, side="right") - 1, 0, J - 1)
    a = ((u - uu[j]) / np.maximum(uu[j + 1] - uu[j], 1e-12))[None, :, None]
    Pe = np.concatenate([P, P[:1]], 0)
    f = v * (K1 - 1)
    k = np.clip(np.floor(f).astype(int), 0, K1 - 2)
    b = (f - k)[:, None, None]
    jj, kk = j[None, :], k[:, None]
    return ((1 - a) * (1 - b) * Pe[jj, kk] + a * (1 - b) * Pe[jj + 1, kk] + (1 - a) * b * Pe[jj, kk + 1]
            + a * b * Pe[jj + 1, kk + 1])


def _side_view(F, P, X, z_w):
    """Side-view coordinates of the points X (..., 3) on the shoe whose grid is P (left-like space): metres back from
    the shoe's front along the foot and over the welt, with the shoe's length and its height to the collar; the lateral
    unit vector and the forward one (plan)."""
    fwd = G.unit(np.array([F.toe_end[0] - F.c_a[0], F.toe_end[1] - F.c_a[1]]))
    lat = np.array([-fwd[1], fwd[0]])
    xw = (P[:, 0, :2] - F.c_a) @ fwd
    x_front = float(xw.max())
    length = x_front - float(xw.min())
    height = float(P[:, -1, 2].mean()) - z_w
    return x_front - (X[..., :2] - F.c_a) @ fwd, X[..., 2] - z_w, length, height, lat, fwd


def paint_face(col, pc, F, P, N, uu, z_w, z_cap, size=PAINT_SIZE):
    """The upper's face (h, w, 4) uint8 in its grid coordinates, painted from the shoe's shape (`[sneakers] paint`, the
    module docstring): every texel takes the colour of its point on the left shoe (P, N its grid and normals, columns
    in the order of uu) in the shoe's side view, so the cap's edge is one curve on the shoe and the stripe a band of a
    width in metres, whatever the grid's columns and rows do (both shoes are mirror images and share it)."""
    S = F.S
    X = texel_points(P, uu, size)
    Nn = G.unit(texel_points(N, uu, size))
    xs, zr, length, height, lat, fwd = _side_view(F, P, X, z_w)
    H, W = xs.shape
    ink_w = 0.5 * pc["ink"] * S
    img = np.broadcast_to(col["upper"], (H, W, 3)).copy()
    # the toe cap: in front of an ellipse in the side view
    a_, b_ = pc["cap"][0] * length, pc["cap"][1] * height
    e = (xs / a_) ** 2 + (zr / b_) ** 2 - 1.0
    cap = e < 0.0
    ink = np.abs(e) / np.maximum(np.hypot(2.0 * xs / a_ ** 2, 2.0 * zr / b_ ** 2), 1e-9) < ink_w
    # the stripe: a band along a quadratic curve in the side view, on the sides
    sp = pc["stripe"]
    c3 = np.array([sp["start"], sp["via"], sp["end"]], float) * [length, height]
    t = np.linspace(0.0, 1.0, 129)
    C = ((1 - t) ** 2)[:, None] * c3[0] + (2 * (1 - t) * t)[:, None] * c3[1] + (t ** 2)[:, None] * c3[2]
    D = (2 * (1 - t))[:, None] * (c3[1] - c3[0]) + (2 * t)[:, None] * (c3[2] - c3[1])
    q = np.stack([xs, zr], -1).reshape(-1, 2)
    near = np.concatenate([np.argmin(((q[s:s + 16384, None, :] - C[None]) ** 2).sum(2), 1)
                           for s in range(0, len(q), 16384)])
    off = q - C[near]
    dist = np.hypot(off[:, 0], off[:, 1]).reshape(H, W)
    behind = (D[near, 0] * off[:, 1] - D[near, 1] * off[:, 0] > 0.0).reshape(H, W)
    tt = t[near].reshape(H, W)
    hw = 0.5 * S * (sp["width"][0] + (sp["width"][1] - sp["width"][0]) * tt)
    side = np.abs(Nn[..., :2] @ lat) > pc["side"]
    over = zr > 0.0
    stripe = (dist < hw) & side & ~cap & over
    grad = col["stripe_back"] * (1.0 - tt[..., None]) + col["stripe_front"] * tt[..., None]
    ink |= side & ~cap & over & (np.abs(dist - hw) < ink_w)
    # the perforated panel between the stripe, the sole and the heel
    pn = pc["panel"]
    panel = behind & ~stripe & ~cap & over & (zr <= c3[0, 1])
    m = int(pn["margin"])
    inner = panel.copy()
    for dy in range(-m, m + 1):
        for dx in (-m, 0, m):
            inner &= np.roll(panel, dx, 1) & np.pad(panel, ((max(dy, 0), max(-dy, 0)), (0, 0)))[
                max(-dy, 0):H + max(-dy, 0)]
    uu_, vv_ = (np.arange(W) + 0.5) / W, 1.0 - (np.arange(H) + 0.5) / H
    U, Vv = np.meshgrid(uu_, vv_)
    du, dv = pn["dots"]
    row = np.round(Vv / dv)
    ju = np.round(U / du - 0.5 * (row % 2)) + 0.5 * (row % 2)
    dots = inner & (np.hypot((U / du - ju), (Vv / dv - row)) < pn["dot"])
    ink |= WR.ink_edges(panel) & ~stripe & ~cap
    img = np.where(panel[..., None], col["panel"], img)
    img = np.where(dots[..., None], col["dot"], img)
    img = np.where(stripe[..., None], grad, img)
    img = np.where(cap[..., None], col["cap"], img)
    # the laces: level strokes up the front, centred on the tongue (the front-most point of the shoe at each height),
    # each a light bar between two fine lines
    lc = pc["laces"]
    z_top = z_w + height
    zx = X[..., 2].ravel()
    xf = (X[..., :2] - F.c_a).reshape(-1, 2) @ fwd
    yl = (X[..., :2] - F.c_a).reshape(-1, 2) @ lat
    step = 0.001
    zb = np.floor((zx - z_w) / step).astype(int)
    o = np.lexsort((xf, zb))
    last = np.flatnonzero(np.r_[zb[o][1:] != zb[o][:-1], True])     # the front-most texel of every millimetre of height
    zc = z_w + (zb[o][last] + 0.5) * step
    y_c, x_c = np.interp(zx, zc, yl[o][last]), np.interp(zx, zc, xf[o][last])
    half = lc["half"] * S
    front = ((np.abs(yl - y_c) <= half) & (xf >= x_c - half)).reshape(H, W) & ~cap
    lo, hi = lc["z"]
    for zk in z_cap + (z_top - z_cap) * np.linspace(lo, hi, int(lc["count"])):
        dz = np.abs(X[..., 2] - zk)
        img = np.where((front & (dz <= 0.5 * lc["bar"] * S))[..., None], col["lace"], img)
        ink |= front & (dz > 0.5 * lc["bar"] * S) & (dz <= 0.5 * lc["bar"] * S + 2.0 * ink_w)
    return WR._rgba(np.where(ink[..., None], col["ink"], img))


def sneakers(fit, cfg, soup, under=None, grids=None, mi=None):
    """Both shoes into `soup` (material 0 the upper and collar, 1 the sole); `under` (an outfit_fit Skin or None): the
    garments built before them, which the canvas clears too; `grids` (a dict or None) gets each side's upper as
    (Foot, grid, normals, uu, z_w, z_cap) in the face's column order. Returns info per side and the closest distance of
    the canvas to the skin and to those garments."""
    c = SP.merge(DEFAULTS, cfg)
    mi = mi or {n: i for i, n in enumerate(mat_names(c))}
    pc = c["pieces"]
    shoe = SP.merge(SP.merge(LG.DEFAULTS["shoe"], SHOE), c["shoe"])
    res = {}
    for side in ("L", "R"):
        F = LG.Foot(fit, side)
        U = last_upper(F, shoe, c["last"]) if c["last"]["enabled"] else LG.build_upper(F, shoe)
        S = F.S
        z_top = float(U["P"][..., 2].max()) + 0.02 * S
        srf_u = _under(under, F, z_top)
        if srf_u is not None:
            U["P"] = clear_under(F, srf_u, U["P"], c["under_gap"] * S)
        u, order = _grid_uv(U["theta"], U["P"].shape[1])
        for key in ("P", "n"):
            U[key] = U[key][order]
        U["theta"] = U["theta"][order]
        P = U["P"]
        K1 = P.shape[1]
        uu = np.concatenate([u[order], [u[order][0] + 1.0]])
        vv = np.broadcast_to(np.linspace(0.0, 1.0, K1)[None, :], P.shape[:2])
        if grids is not None:
            grids[side] = (F, P.copy(), U["n"].copy(), uu, U.get("z_w", float(P[:, 0, 2].mean())),
                           U.get("z_cap", float(P[:, 0, 2].mean())))
        badge = badge_patch(P, U["n"], uu, c["badge"], F.S) if c["badge"]["enabled"] else None
        if badge is not None:
            badge.mat = mi[MAT_BADGE]
        laces = lace_patches(P, U["n"], uu, pc["laces"], F.S, mi[MAT_PIECES[2]]) if pc["enabled"] else []
        upper = LG.grid_patch(P, uu, vv, 0, "upper")
        upper = G.orient_outward(upper, np.repeat(np.array([F.c_a[0], F.c_a[1], U["z_p"]])[None], len(upper.v), 0))
        uppers = [upper]
        if pc["enabled"]:                     # the rubber toe cap and foxing (where the face paints them), laid over
            cp = c["cap"]
            deg = np.linspace(-180.0, 180.0, 145)[:, None] * np.ones((1, 5))
            top = np.maximum(cp["v"] * np.sqrt(np.clip(1.0 - (deg / cp["deg"]) ** 2, 0.0, 1.0)), c["foxing"])
            v = top * np.linspace(0.0, 1.0, 5)[None, :]
            uppers.append(surface_patch(P, U["n"], uu, deg, v, 0.0015 * S, mi[MAT_PIECES[0]], "rubber"))
        collar = LG.build_collar(F, shoe, U)
        if srf_u is not None:
            collar.v = clear_points(F, srf_u, collar.v, c["under_gap"] * S)
        collar.uv = np.column_stack([np.full(len(collar.uv), 0.25), np.full(len(collar.uv), 0.99)])   # plain canvas
        sole = LG.build_sole(F, shoe, U)
        wall = sole["patches"][0]
        z = np.array([wall.v[i][2] for f in wall.f for i in f])
        u_w = np.array([uv[0] for uv in wall.uv]) * (0.10 / c["tread"]["pitch"])                # a tick per pitch
        wall.uv = np.column_stack([u_w, (z - z.min()) / max(np.ptp(z), 1e-6)])
        for p in sole["patches"][1:]:
            p.uv = np.column_stack([np.full(len(p.uv), 0.05), np.full(len(p.uv), 0.95)])         # plain rubber
        soles = [(p, 1) for p in sole["patches"]]
        if pc["enabled"]:                     # the wall's tread band under a line along its side
            sizes = [len(f) for f in wall.f]
            st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
            vf = np.array([wall.uv[a:a + n_, 1].mean() for a, n_ in zip(st, sizes)])
            low = vf < pc["tread"]
            soles = ([(split_patch(wall, ~low, 1, "sole"), 1), (split_patch(wall, low, mi[MAT_PIECES[3]], "tread"),
                                                                  mi[MAT_PIECES[3]])]
                     + [(p, 1) for p in sole["patches"][1:]])
        donors = LG.foot_donors(F)
        bone = f"{F.name}足首"
        canvas = np.concatenate([upper.v, collar.v])
        d, _, _, _ = F.srf.closest(canvas)
        d_u = float(_over(F, srf_u, canvas)[0].min()) if srf_u is not None else None
        parts = [(p, p.mat) for p in uppers] + [(collar, mi[MAT_PIECES[1]] if pc["enabled"] else 0)] + soles
        parts += [(badge, mi[MAT_BADGE])] if badge is not None else []
        parts += [(p, p.mat) for p in laces]
        for p, m in parts:
            F.patch_world(p)
            p.w = fit.weights_for(p.v, donors, default=bone)
            soup.add(p, m)
        res[side] = {"min_dist": float(d.min()), "under_dist": d_u, "collar_z": float(P[:, -1, 2].max()),
                     "sole_height": sole["height"], "sole_min_z": sole["min_z"]}
    res["min_dist"] = min(res[s]["min_dist"] for s in ("L", "R"))
    got = [res[s]["under_dist"] for s in ("L", "R") if res[s]["under_dist"] is not None]
    res["under_dist"] = min(got) if got else None
    return res


def garments_under(ctx):
    """The garments built before the shoes (every part but the body and the head) as one outfit_fit Skin, None if none."""
    meshes = [m for name, p in ctx.parts.items() if name not in ("body", "head", "sneakers") for m in p.meshes
              if len(m.verts) and len(m.faces)]
    return FT.Skin.from_meshes(meshes, "under") if meshes else None


@builder("sneakers", needs=("body",))
def build(ctx):
    cfg = SP.merge(DEFAULTS, ctx.cfg)
    fit = OU.make_fit(ctx)
    col = WR.colours(ctx, "sneakers", COLORS)
    badge = cfg["badge"]["enabled"]
    names = mat_names(cfg)
    soup = G.Soup("sneakers", names)
    grids = {}
    info = sneakers(fit, cfg, soup, garments_under(ctx), grids, {n: i for i, n in enumerate(names)})
    if cfg["paint"]["enabled"]:
        F, P, N, uu, z_w, z_cap = grids["L"]
        face = paint_face(col, cfg["paint"], F, P, N, uu, z_w, z_cap)
    else:
        face = face_texture(col, cfg)
    sh = cfg["shade"]
    mats = [WR.material(ctx, MAT_UPPER, "upper", col["upper"], face, shadow=tuple(sh["upper"]), double_sided=True),
            WR.material(ctx, MAT_SOLE, "sole", col["sole"], sole_texture(col, cfg), shadow=tuple(sh["sole"]))]
    if badge:
        flat = WR._rgba(np.broadcast_to(np.asarray(col["badge"], float), (8, 8, 3)))
        mats.append(WR.material(ctx, MAT_BADGE, "badge", col["badge"], flat, shadow=tuple(sh["upper"])))
    if cfg["pieces"]["enabled"]:
        for name, en, key, shade in zip(MAT_PIECES, ("rubber", "collar", "laces", "tread"), ("cap", "upper", "lace", "tread"),
                                        (sh["upper"], sh["upper"], sh["upper"], sh["sole"])):
            flat = WR._rgba(np.broadcast_to(np.asarray(col[key], float), (8, 8, 3)))
            mats.append(WR.material(ctx, name, en, col[key], flat, shadow=tuple(shade)))
    under = f", {info['under_dist'] * 1000:.1f} mm off what is under it" if info["under_dist"] is not None else ""
    ctx.log(f"collars at {info['L']['collar_z']:.3f} m, soles {info['L']['sole_height'] * 1000:.0f} mm, canvas at least "
            f"{info['min_dist'] * 1000:.1f} mm off the skin{under}")
    return Part("sneakers", meshes=[soup.mesh()], materials=mats, info=info)
