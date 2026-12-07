"""Meshes of the café table's paper toys (`library:paper_toy_theatre`, `paper_speech_balloon`, `paper_coffee_cup`;
their numbers, motion and cards are mkmmd/core/paper_toy.py, paper_balloon.py and paper_cup.py): numpy only, no bpy, so
tests import it. A helper module: it registers no builder.

Every flat piece is card or paper cut with the paper theatre's scissors at the toy's scale (paper_theatre_parts.cut:
straight snips that turn a few degrees) and made a closed plate with rolled edges; the theatre's opening is cut true
(a straight-edged rectangle with square corners), so a picture fits it exactly."""
import math

import numpy as np

from ....core import paper_balloon as PB
from ....core import paper_cup as PU
from ....core import paper_theatre as PT
from ....core import paper_token as PK
from ....core import paper_toy as PY
from ....core import shell as S
from ..sets import paper_theatre_parts as PTP
from . import electric_guitar_geo as GEO

TOY_SNIP = (0.02, 0.0004, 0.003)       # scissors at the toy's scale: snip, wobble, step
TINY_SNIP = (0.006, 0.0002, 0.001)     # a drop, a star

R_Z90 = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))      # a plate's face to +X
R_ZM90 = ((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0))     # to -X
R_Z180 = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))    # to +Y
R_XM90 = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))     # to +Z
R_X90 = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))      # to -Z


def rect(x0, z0, x1, z1, step=0.004):
    """The rectangle's outline, its edges cut into pieces of `step` (its corners kept)."""
    return PT.densify(np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], float), step)


def plate(outline, y, thick, mat, seed, cut=TOY_SNIP, holes=(), true_holes=(), front=None, spacing=None, back_mat=None):
    """A flat piece in the x-z plane, its face toward -y at y (or at `front(x, z)`), `thick` deep: the outline and
    `holes` cut by scissors (`cut` None: as drawn), `true_holes` as drawn; edges rolled. Material `mat`, its back face
    (toward +y) `back_mat` when given."""
    ring = PTP.cut(outline, seed, cut)
    hs = [PTP.cut(h, seed + 1 + k, cut, hole=True) for k, h in enumerate(holes)]
    hs += [GEO.ccw(np.asarray(h, float)) for h in true_holes]
    r = min(PTP.R_EDGE, 0.35 * thick)
    size = ring.max(0) - ring.min(0)
    step = cut[2] if cut else 0.003
    if spacing is None:
        spacing = float(np.clip(0.2 * size.min(), max(1.6 * step, 0.0015), 0.012))

    def top(x, z):
        return (np.full(np.shape(x), y) if front is None else front(x, z))

    def back(x, z):
        return top(x, z) + thick
    if hs:
        m = PTP.holed_slab(ring, hs, top, back, r, spacing, mat)
    else:
        m = GEO.slab(ring, top, back, r=r, n=2, wall=1, spacing=spacing, mat=mat)
    if back_mat is not None and len(m.T):
        P = m.V[m.T]
        n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        m.Tm = np.where(n[:, 1] > 0.5 * np.linalg.norm(n, axis=1), back_mat, m.Tm).astype(m.Tm.dtype)
    return m


def _turned(m, R, t=(0.0, 0.0, 0.0)):
    m = m.apply(np.asarray(R, float), t)
    return m if m.volume() > 0 else m.flip()


# ===================================================================================================================
# the theatre
# ===================================================================================================================
def _lay(lay):
    return PY.layout(PY.THEATRE) if lay is None else lay


def front_outline(lay=None):
    """The proscenium's outline (x, z): the front of the box and the low gable over the roof."""
    lay = _lay(lay)
    hw, h = lay["width"] / 2, PY.SIZE[2]
    a, rise = lay["pediment"]
    return PT.densify(np.array([[-hw, 0.0], [hw, 0.0], [hw, h], [a, h], [0.0, h + rise], [-a, h], [-hw, h]]), 0.003)


def opening(lay=None):
    """The opening cut in the front (x, z): a true rectangle."""
    ow, oh, oz = _lay(lay)["hole"]
    return rect(-ow / 2, oz - oh / 2, ow / 2, oz + oh / 2)


def box_meshes(seed, lay=None):
    """The front (with its opening, material `front`), the sides, the roof (with its slot), the back and the base
    (material `box`), every inside face `inside` (the box is empty and light), in the theatre's frame."""
    lay = _lay(lay)
    M = {r: i for i, r in enumerate(PY.MATS)}
    hw, d, h = lay["width"] / 2, PY.SIZE[1], PY.SIZE[2]
    t, y0, ins = PY.CARD_T, PY.FRONT_Y, M["inside"]
    front = plate(front_outline(lay), y0, t, M["front"], PTP.seed_of(seed, "front"), true_holes=[opening(lay)],
                  spacing=0.009, back_mat=ins)
    yb, yt = y0 + t, y0 + d                                  # behind the front .. the back's face
    side = rect(yb, 0.0, yt, h - t)
    walls = [_turned(plate(side * (1.0, 1.0), -hw, t, M["box"], PTP.seed_of(seed, "side_R"), back_mat=ins), R_Z90),
             _turned(plate(side * (-1.0, 1.0), -hw, t, M["box"], PTP.seed_of(seed, "side_L"), back_mat=ins), R_ZM90)]
    back = rect(-hw + t, 0.0, hw - t, h - t)
    walls.append(_turned(plate(back, -yt, t, M["box"], PTP.seed_of(seed, "back"), back_mat=ins), R_Z180))
    sl, s0, s1 = PY.SLOT
    roof = rect(-hw, yb, hw, yt)
    slot = rect(PY.REST[0] - sl, s0, PY.REST[0] + sl, s1, 0.003)
    walls.append(_turned(plate(roof, -h, t, M["box"], PTP.seed_of(seed, "roof"), holes=[slot], spacing=0.008,
                               back_mat=ins), R_XM90))
    base = rect(-hw + t, -yt, hw - t, -yb)
    walls.append(_turned(plate(base, 0.0, t, M["box"], PTP.seed_of(seed, "base"), spacing=0.01, back_mat=ins), R_X90))
    return S.merge([front] + walls)


def decor_meshes(seed, lay=None):
    """The pieces glued on the front: the gilt band round the opening, a panel on each pillar (where there is room),
    the medallion on the header under the gable with its star."""
    lay = _lay(lay)
    M = {r: i for i, r in enumerate(PY.MATS)}
    ow, oh, oz = lay["hole"]
    g0, g1 = PY.TRIM
    y = PY.FRONT_Y
    lay_t = PY.PAPER_T * 0.6
    out = [plate(rect(-ow / 2 - g1, oz - oh / 2 - g1, ow / 2 + g1, oz + oh / 2 + g1), y - lay_t, lay_t, M["trim"],
                 PTP.seed_of(seed, "trim"), holes=[rect(-ow / 2 - g0, oz - oh / 2 - g0, ow / 2 + g0, oz + oh / 2 + g0)],
                 spacing=0.006)]
    hw = lay["width"] / 2
    x0, x1 = ow / 2 + g1 + 0.006, hw - 0.008
    if x1 - x0 >= 0.012:
        for s in (-1.0, 1.0):
            panel = S.rrect(x1 - x0, oh, 0.006, 3) + (s * 0.5 * (x0 + x1), oz)
            out.append(plate(panel, y - lay_t, lay_t, M["panel"], PTP.seed_of(seed, "panel", s)))
    r, zc = lay["medal"]
    out.append(plate(S.ellipse(r, r, 48) + (0.0, zc), y - lay_t, lay_t, M["medal"], PTP.seed_of(seed, "medal")))
    star = PT.star_outline(lay["star"], PT._rng(seed, "toy star")) + (0.0, zc)
    out.append(plate(star, y - 2 * lay_t, lay_t, M["star"], PTP.seed_of(seed, "star"), cut=TINY_SNIP))
    return S.merge(out)


def valance_meshes(seed, lay=None):
    """The scalloped valance behind the front, hanging into the opening's top (in front of the picture's top edge),
    the gilt fringe showing under each scallop, a gilt drop at each cusp."""
    lay = _lay(lay)
    M = {r: i for i, r in enumerate(PY.MATS)}
    ow, oh, oz = lay["hole"]
    low, cusp, n = lay["valance"]
    top = oz + oh / 2
    x0, x1 = -ow / 2 - 0.015, ow / 2 + 0.015
    sw = (x1 - x0) / n
    zc = top - cusp
    y = PY.FRONT_Y + PY.CARD_T + 0.0005

    def outline(b):
        a = np.linspace(math.pi, 2.0 * math.pi, 13)
        pts = [np.stack([x0 + sw * (i + 0.5) + 0.5 * sw * np.cos(a), zc + b * np.sin(a)], 1)[(1 if i else 0):]
               for i in range(n)]                       # each cusp once
        return np.vstack([[[x0, top + 0.03]], np.vstack(pts), [[x1, top + 0.03]]])
    out = [plate(outline(low - cusp), y, PY.PAPER_T, M["valance"], PTP.seed_of(seed, "valance")),
           plate(outline(low - cusp + PY.FRINGE), y + PY.PAPER_T + 0.0003, PY.PAPER_T, M["fringe"],
                 PTP.seed_of(seed, "fringe"))]
    tw, th, tz = PY.TASSEL
    for i in range(1, n):
        x = x0 + sw * i
        drop = S.ellipse(tw, th, 20) + (x, zc - tz)
        out.append(plate(drop, y - 0.0008, 0.0006, M["fringe"], PTP.seed_of(seed, "tassel", i), cut=TINY_SNIP))
    return S.merge(out)


def curtain_mesh(side, seed, lay=None):
    """One curtain (side -1 at -X, +1 at +X) drawn back: an accordion-folded sheet hung behind the valance, its inner
    edge swagged in under the valance's ends and tied back at the pillar (a booth's: straight down the clear opening's
    side), the skirt standing on the stage's floor; a gilt band round it at the tie."""
    lay = _lay(lay)
    M = {r: i for i, r in enumerate(PY.MATS)}
    x_top, x_tie, z_tie, outer, pleats, gather, swag = lay["curtain"]
    ow, oh, oz = lay["hole"]
    z0, z1 = oz - oh / 2, oz + oh / 2 + 0.015
    if swag:
        p0, c1 = np.array([x_top, z1]), np.array([x_top * 1.02, z_tie + 0.6 * (z1 - z_tie)])
        p1, p2 = np.array([x_tie, z_tie]), np.array([x_tie - 0.005, z0])
        c2 = np.array([x_tie + 0.003, 0.5 * (z_tie + z0)])
        s = np.linspace(0.0, 1.0, 24)[:, None]
        upper = (1 - s) ** 2 * p1 + 2 * (1 - s) * s * c1 + s ** 2 * p0
        lower = (1 - s) ** 2 * p2 + 2 * (1 - s) * s * c2 + s ** 2 * p1
        inner = np.vstack([lower, upper[1:]])
    else:
        inner = np.stack([np.full(24, x_tie), np.linspace(z0, z1, 24)], 1)
    paper = float(np.abs(inner[:, 0] - outer).max()) * gather
    c = PT.Curtain("curtain", side, (0.0, 0.0, 0.0), side * outer, inner[:, 1], side * inner[:, 0], z_tie, pleats,
                   paper, None)
    z = np.linspace(z0, z1, 32)
    u = np.linspace(0.0, 1.0, 4 * pleats + 1)
    U, Z = np.meshgrid(u, z)
    rng = np.random.default_rng(seed)
    Z[0] = z0 + 0.002 * np.abs(np.sin(math.pi * pleats * u)) + rng.uniform(0.0, 0.0006, len(u))
    X, Y = PT.pleat(c, U, Z)
    yc, t = PY.FRONT_Y + PY.CARD_T + 0.0072, PY.PAPER_T
    nr, nu = U.shape
    F = np.stack([X, yc + Y - 0.5 * t, Z], -1).reshape(-1, 3)
    B = np.stack([X, yc + Y + 0.5 * t, Z], -1).reshape(-1, 3)
    V = np.concatenate([F, B])
    off = nr * nu
    idF = np.arange(off).reshape(nr, nu)
    i, j = np.meshgrid(np.arange(nr - 1), np.arange(nu - 1), indexing="ij")
    qf = np.stack([idF[i, j], idF[i, j + 1], idF[i + 1, j + 1], idF[i + 1, j]], -1).reshape(-1, 4)
    loop = ([idF[0, jj] for jj in range(nu)] + [idF[ii, nu - 1] for ii in range(1, nr)]
            + [idF[nr - 1, jj] for jj in range(nu - 2, -1, -1)] + [idF[ii, 0] for ii in range(nr - 2, 0, -1)])
    a = np.array(loop)
    b = np.roll(a, -1)
    sheet = S.Mesh(V, np.concatenate([qf, qf[:, ::-1] + off, np.stack([b, a, a + off, b + off], 1)]),
                   mat=M["curtain"])
    sheet = sheet if sheet.volume() > 0 else sheet.flip()
    xi = side * float(np.interp(z_tie, c.inner_z, np.abs(c.inner_x)))
    _x, ys = PT.pleat(c, np.linspace(0.0, 1.0, 4 * pleats + 1), np.full(4 * pleats + 1, z_tie))
    cx, aw, ad = 0.5 * (xi + side * outer), 0.5 * abs(xi - side * outer) + 0.0015, float(np.abs(ys).max()) + 0.0015
    th = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    path = np.stack([cx + aw * np.cos(th), yc + ad * np.sin(th), np.full(len(th), z_tie)], 1)
    band = S.sweep(path, np.array([[-0.0007, -0.003], [0.0, -0.003], [0.0, 0.003], [-0.0007, 0.003]]), closed=True,
                   mat=M["fringe"]).weld()
    band = band if band.volume() > 0 else band.flip()
    return S.merge([sheet, band])


# ===================================================================================================================
# the cross, its threads
# ===================================================================================================================
def cross_mesh():
    """The control: the stirrer along Y lying under, the one across (the hand bar) over it, tied where they cross, a
    thread knotted under each end; its origin the middle of the lower stirrer's underside."""
    M = {r: i for i, r in enumerate(PY.MATS)}
    L, w, t = PY.STIRRER
    lower = S.rounded_panel(S.stadium(w, L, 6), t, r_edge=0.0005, mat=M["wood"])
    upper = S.rounded_panel(S.stadium(L, w, 6), t, r_edge=0.0005, mat=M["wood"]).moved((0.0, 0.0, t))
    r = 0.00045
    parts = [lower, upper]
    for dvec in ((1.0, 1.0), (1.0, -1.0)):                 # the lashing: two loops round both sticks
        dv = np.array([dvec[0], dvec[1], 0.0]) / math.sqrt(2.0)
        phi = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        pts = np.outer(0.8 * w * np.cos(phi), dv) + np.outer(1.1 * t + r, (0.0, 0.0, 1.0)) * np.sin(phi)[:, None]
        parts.append(S.tube(pts + (0.0, 0.0, t), r, sides=5, closed=True, mat=M["thread"]))
    for kx, ky in PY.THREADS.values():
        along_y = kx == 0.0
        zc = 0.5 * t if along_y else 1.5 * t
        phi = np.linspace(0.0, 2.0 * math.pi, 14, endpoint=False)
        a, b = (w / 2 + r) * np.cos(phi), (t / 2 + r) * np.sin(phi)
        ring = (np.stack([a + kx, np.full(14, ky), zc + b], 1) if along_y
                else np.stack([np.full(14, kx), a + ky, zc + b], 1))
        parts.append(S.tube(ring, r, sides=5, closed=True, mat=M["thread"]))
        parts.append(S.tube(np.array([[kx, ky, zc], [kx, ky, -0.0015]]), 1.7 * r, sides=6, mat=M["thread"]))
    return S.merge([m if m.volume() > 0 else m.flip() for m in parts])


def thread_mesh(radius, mat):
    """A thread a metre long from the origin straight down (its object is scaled along Z to the thread's length)."""
    return S.tube(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0]]), radius, sides=6, mat=mat)


# ===================================================================================================================
# the balloon
# ===================================================================================================================
def balloon_field(o, grow=0.0):
    """The balloon's shape as a field (x, z): its oval and its tail."""
    w, h = o["size"], PB.height(o)
    d = np.array(o["tail"], float)
    d /= np.linalg.norm(d)
    rx, rz = 0.5 * w, 0.5 * h
    r = 1.0 / math.hypot(d[0] / rx, d[1] / rz)               # the oval's radius toward the tail
    n = np.array([-d[1], d[0]])
    tip = d * (r + 0.42 * h)
    base = [d * 0.55 * r + n * 0.16 * w, d * 0.55 * r - n * 0.05 * w]
    tri = PT.shape(np.array([base[0], tip + n * 0.02 * w, base[1]]))
    return PT.grow(PT.union(PT.oval(0.0, 0.0, rx, rz), tri), grow)


def balloon_meshes(o, seed):
    """{"face": the pale paper (its face toward -Y), "card": the card behind it, cut RIM wider}."""
    M = {r: i for i, r in enumerate(PB.MATS)}
    w = o["size"]
    lo, hi = (-1.2 * w, -1.2 * w), (1.2 * w, 1.2 * w)
    px = w / 220.0
    face = PT.drawn(balloon_field(o), lo, hi, px, w / 60.0)
    card = PT.drawn(balloon_field(o, PB.RIM), lo, hi, px, w / 60.0)
    return S.merge([plate(face, -PB.PAPER, PB.PAPER, M["face"], PTP.seed_of(seed, "face")),
                    plate(card, 0.0, PB.CARD, M["card"], PTP.seed_of(seed, "card"))])


def scribble_path(o, k):
    """Drawing k of the scribble (x, z): one line of overlapping loops wandering across the middle of the balloon (the
    cartoonist's muttering), its centre drifting side to side while the pen circles round it, so it never makes a
    letter, a digit or a lone ring."""
    w, h = o["size"], PB.height(o)
    rng = PT._rng(o["seed"], "scribble", k)
    n = 360
    t = np.linspace(0.0, 1.0, n)
    loops = rng.uniform(7.0, 10.0)
    spin = 1.0 if rng.random() < 0.5 else -1.0
    rate = 1.0 + 0.35 * np.sin(2 * math.pi * (rng.uniform(1.0, 2.5) * t + rng.random()))
    th = spin * 2 * math.pi * loops * np.cumsum(rate) / rate.sum() + rng.random() * 6.3
    way = 1.0 if rng.random() < 0.5 else -1.0
    cx = way * (t - 0.5) * 0.46 * w + 0.03 * w * np.sin(2 * math.pi * (rng.uniform(1.5, 3.0) * t + rng.random()))
    cz = 0.08 * h * np.sin(2 * math.pi * (rng.uniform(0.8, 1.8) * t + rng.random()))
    r = 0.11 * w * (1.0 + 0.3 * np.sin(2 * math.pi * (rng.uniform(2.0, 4.0) * t + rng.random())))
    return np.stack([cx + r * np.cos(th), cz + 1.3 * (r * h / w) * np.sin(th)], 1)


def scribble_mesh(o, k, mat):
    """Drawing k of the scribble as a strip of ink on the balloon's face."""
    P = scribble_path(o, k)
    path = np.stack([P[:, 0], np.full(len(P), -PB.PAPER - 0.0003), P[:, 1]], 1)
    return S.ribbon(path, 0.03 * o["size"], (0.0, -1.0, 0.0), thick=0.0002, mat=mat)


# ===================================================================================================================
# the cup
# ===================================================================================================================
def cup_radius(z):
    r0, r1, h, _t = PU.CUP
    return r0 + (r1 - r0) * np.asarray(z, float) / h


def cup_meshes():
    """{"cup": the paper cup with its rim rolled, the kraft band, the stripe, the coffee and its curl of cream} in the
    cup's frame, the origin on the table under its middle."""
    M = {r: i for i, r in enumerate(PU.MATS)}
    r0, r1, h, t = PU.CUP
    lip = PU.LIP
    zf = 0.006
    body = S.lathe([(0.0, 0.0), (r0 - 0.0015, 0.0), (r0, 0.0015), (float(cup_radius(h - 2 * lip)), h - 2 * lip),
                    (r1 + lip * 0.9, h - lip * 0.9), (r1 + lip * 0.3, h), (r1 - lip * 0.6, h - lip * 0.6),
                    (float(cup_radius(h - 2 * lip)) - t, h - 2 * lip), (r0 - t, zf + t), (0.0, zf + t)],
                   seg=64, mat=M["cup"])

    def band(z0, z1, thick, mat):
        a, b = float(cup_radius(z0)) + 0.0002, float(cup_radius(z1)) + 0.0002
        return S.lathe([(a, z0), (a + thick, z0), (b + thick, z1), (b, z1), (a, z0)], seg=64, mat=mat)
    sleeve = band(PU.SLEEVE[0], PU.SLEEVE[1], PU.SLEEVE[2], M["sleeve"])
    zs, hs = PU.STRIPE
    stripe = band(zs - hs / 2, zs + hs / 2, 0.0006, M["stripe"])
    rc = float(cup_radius(PU.COFFEE)) - t - 0.0004
    coffee = S.lathe([(0.0, PU.COFFEE - 0.003), (rc, PU.COFFEE - 0.003), (rc, PU.COFFEE), (0.0, PU.COFFEE)], seg=64,
                     mat=M["coffee"])
    phi = np.linspace(0.0, 3.2 * math.pi, 60)
    rad = 0.004 + 0.016 * phi / phi[-1]
    curl = np.stack([rad * np.cos(phi), rad * np.sin(phi), np.full(len(phi), PU.COFFEE)], 1)
    cream = S.ribbon(curl, 0.0026, (0.0, 0.0, 1.0), lift=0.0002, thick=0.0002, mat=M["cream"])
    parts = [body, sleeve, stripe, coffee, cream]
    return S.merge([m if m.volume() >= 0 else m.flip() for m in parts])


def drop_mesh(mat, seed):
    """A drop of coffee cut out of paper: a teardrop, its point up, its middle at the origin, its face toward -Y."""
    a = PU.DROP
    tau = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    P = np.stack([0.75 * a * np.sin(tau) * np.abs(np.sin(tau / 2.0)) ** 1.3, a * np.cos(tau)], 1)
    return plate(P, -0.0006, 0.0012, mat, seed, cut=TINY_SNIP, spacing=0.002)


# ===================================================================================================================
# a token
# ===================================================================================================================
def token_meshes(o, seed):
    """The token in its frame: its paper (material 0, face toward -Y) on its pale rim card (material 1), cut by
    scissors, both curled a little across (the middle nearer the lens)."""
    P = PK.outline(o)
    w = float(np.ptp(P[:, 0]))
    lo, hi = P.min(0) - 0.01, P.max(0) + 0.01
    rim = PT.drawn(PT.grow(PT.shape(P), PK.RIM), lo, hi, w / 200.0, w / 70.0)

    def curl(y0):
        return lambda x, z: y0 - o["curl"] * (1.0 - np.minimum((2.0 * np.asarray(x) / (w + 2 * PK.RIM)) ** 2, 1.0))
    return S.merge([plate(P, 0.0, PK.PAPER, 0, PTP.seed_of(seed, "token"), cut=TINY_SNIP, front=curl(-PK.PAPER),
                          spacing=0.002),
                    plate(rim, 0.0, PK.CARD, 1, PTP.seed_of(seed, "token rim"), cut=TINY_SNIP, front=curl(0.0),
                          spacing=0.002)])
