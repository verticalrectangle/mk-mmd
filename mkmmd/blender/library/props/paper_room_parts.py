"""Meshes of the paper room (`card = "library:paper_room"`; the layout, the drawings, the motion and the card are
mkmmd.core.paper_room): numpy only, no bpy, so tests import it. A helper module: it registers no builder.

A wall panel is built in its canonical frame: x along it from its middle, z up from its lower edge, its inside face at
y = 0 and its outside at y = CARD (outward +Y); what hangs on it is glued on in front of the inside face (y < 0). Card
plates are electric_guitar_geo.slab or the theatre's holed_slab cut by the paper theatre's scissors; small pieces of
paper are shell.rounded_panel plates turned up into the x-z plane (as the advent tree's). Material indices are
mkmmd.core.paper_room.MI."""
import numpy as np

from ....core import paper_room as R
from ....core import shell as S
from ..sets import paper_theatre_parts as P
from . import electric_guitar_geo as GEO

SNIP = (0.1, 0.002, 0.015)
SNIP_FINE = (0.04, 0.001, 0.006)
PAPER = R.PAPER
CARD = R.CARD
R_EDGE = 0.002
LAYER = PAPER + 0.0006                  # one glued paper's step in front of the one under it


def _mi(m):
    return R.MI[m] if isinstance(m, str) else m


def _flat(y):
    return lambda x, z: np.full(np.shape(x), float(y))


def _slab(outline, y0, y1, mat, seed, back=None, spacing=0.12, snip=SNIP):
    """A plate of card in the x-z plane, faces at y0 (front, `mat`) and y1 (`back`), its cut edge `edge`."""
    r = min(R_EDGE, 0.35 * (y1 - y0))
    return GEO.slab(P.cut(outline, seed, snip), _flat(y0), _flat(y1), r=r, n=2, wall=1, spacing=spacing, mat=_mi(mat),
                    mat_wall=R.MI["edge"], mat_back=_mi(back if back is not None else mat))


def _panel(outline, y_front, mat, seed, snip=SNIP_FINE):
    """A thin plate of paper in the x-z plane (star-shaped from its middle), its front face at y = y_front."""
    m = S.rounded_panel(P.cut(outline, seed, snip), PAPER, r_edge=0.4 * PAPER, n=2, r_back=0.4 * PAPER, mat=_mi(mat))
    return m.rot(rx=90.0).moved((0.0, y_front + PAPER, 0.0))


def _holed(outline, holes, y0, y1, mat, seed, spacing=0.1):
    ring = P.cut(outline, seed, SNIP)
    hs = [P.cut(h, seed + 1 + k, SNIP, hole=True) for k, h in enumerate(holes)]
    return P.holed_slab(ring, hs, _flat(y0), _flat(y1), min(R_EDGE, 0.35 * (y1 - y0)), spacing, _mi(mat))


def _rect(x0, z0, x1, z1):
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], float)


def _turn(poly, deg, about=(0.0, 0.0)):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    q = np.asarray(poly, float) - about
    return np.column_stack([c * q[:, 0] - s * q[:, 1], s * q[:, 0] + c * q[:, 1]]) + about


# ===================================================================================================================
# what hangs on a panel
# ===================================================================================================================
def _picture(kind, x, z, w, h, y, seed, tilt=0.0):
    parts = [_panel(_turn(poly, tilt) + (x, z), y - j * LAYER, role, seed + j)
             for j, (poly, role) in enumerate(R.picture(kind, w, h, seed))]
    return parts, y - len(parts) * LAYER


def _poster(x, z, w, y, seed):
    h = 1.35 * w
    kind = R.PICTURES[seed % len(R.PICTURES)]
    tilt = ((seed >> 4) % 5 - 2) * 0.6
    parts, yf = _picture(kind, x, z, w, h, y, seed, tilt)
    for sx in (-1.0, 1.0):                             # two bits of tape over its top corners
        c = _turn(np.array([[sx * 0.5 * w, 0.5 * h]]), tilt)[0] + (x, z)
        parts.append(_panel(_turn(_rect(-0.035, -0.012, 0.035, 0.012), sx * 35.0) + c, yf - LAYER, "tape", seed + 50))
    return parts


def _photo(x, z, y, seed, tilt):
    w, h = 0.11, 0.14
    parts = [_panel(_turn(_rect(-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h), tilt) + (x, z), y, "photo", seed)]
    for j, (poly, role) in enumerate(R.picture("hills" if seed % 2 else "pines", 0.088, 0.1, seed + 1)[1:]):
        q = _turn(poly + (0.0, 0.012), tilt) + (x, z)
        parts.append(_panel(q, y - (j + 1) * LAYER, "photo2" if j == 0 else role, seed + 2 + j))
    return parts


def _photos(x, z, w, y, seed):
    out = []
    rng = np.random.default_rng(seed)
    for k in range(3):
        px = x + (k - 1) * 0.36 * w
        pz = z + (0.04 if k == 1 else -0.03) + 0.02 * rng.standard_normal()
        out += _photo(px, pz, y - k * 4 * LAYER, seed + 10 * k, float(rng.uniform(-9.0, 9.0)))
    return out


def _hoop(x, z, w, y, seed):
    r = 0.5 * w
    out = [S.tube(np.array([[x + r * np.cos(a), y - 0.006, z + r * np.sin(a)]
                            for a in np.linspace(0.0, 2.0 * np.pi, 49)]), 0.007, sides=8, closed=False, mat=R.MI["hoop"]),
           _panel(R.disc(x, z, 0.97 * r, 40), y, "cloth", seed),
           S.rounded_box((0.03, 0.014, 0.03), (x, y - 0.006, z + r + 0.012), r=0.004, mat=R.MI["hoop"])]
    for k in range(6):                                 # a stitched flower: five petals round a middle
        a = 2.0 * np.pi * k / 5.0 + 0.3
        if k < 5:
            out.append(_panel(R.disc(x + 0.3 * r * np.cos(a), z + 0.06 * r + 0.3 * r * np.sin(a), 0.2 * r, 16),
                              y - LAYER, "floss", seed + 1 + k))
    out.append(_panel(R.disc(x, z + 0.06 * r, 0.14 * r, 16), y - 2 * LAYER, "floss2", seed + 9))
    out.append(_panel(_rect(x - 0.012 * w, z - 0.55 * r, x + 0.012 * w, z - 0.1 * r), y - LAYER, "paper3", seed + 10))
    return out


def _shelf(x, z, w, y, seed):
    rng = np.random.default_rng(seed)
    d = 0.17
    out = [S.rounded_box((w, d, 0.024), (x, y - 0.5 * d, z), r=0.004, mat=R.MI["shelf"])]
    for sx in (-0.36, 0.36):
        out.append(S.rounded_box((0.02, 0.1, 0.09), (x + sx * w, y - 0.05, z - 0.057), r=0.003, mat=R.MI["shelf"]))
    bx = x - 0.42 * w
    k = 0
    while bx < x + 0.25 * w:
        bw = float(rng.uniform(0.022, 0.04))
        bh = float(rng.uniform(0.15, 0.22))
        bd = float(rng.uniform(0.11, 0.14))
        out.append(S.rounded_box((bw, bd, bh), (bx + 0.5 * bw, y - 0.01 - 0.5 * bd, z + 0.012 + 0.5 * bh), r=0.003,
                                 mat=R.MI["book" if k % 2 == 0 else "book2"]))
        bx += bw + 0.003
        k += 1
    out.append(S.rounded_box((0.075, 0.075, 0.07), (x + 0.36 * w, y - 0.07, z + 0.047), r=0.008, mat=R.MI["paper5"]))
    return out


def _lights(x, z, w, y, seed):
    rng = np.random.default_rng(seed)
    nails = [x - 0.5 * w, x - 0.17 * w, x + 0.17 * w, x + 0.5 * w]
    out = [S.rounded_box((0.012, 0.016, 0.012), (nx, y - 0.008, z), r=0.003, mat=R.MI["nail"]) for nx in nails]
    pts = []
    for a, b in zip(nails[:-1], nails[1:]):
        for t in np.linspace(0.0, 1.0, 9)[:-1]:
            pts.append([a + t * (b - a), y - 0.012, z - 0.09 * 4.0 * t * (1.0 - t)])
    pts.append([nails[-1], y - 0.012, z])
    pts = np.array(pts)
    out.append(S.tube(pts, 0.0018, sides=6, mat=R.MI["wire"]))
    for j in range(2, len(pts) - 1, 2):
        px, _py, pz = pts[j]
        out.append(S.rounded_box((0.016, 0.016, 0.026), (px, y - 0.014, pz - 0.018 - 0.004 * rng.random()), r=0.007,
                                 mat=R.MI["bulb"]))
    return out


def dressing(O, p, seed):
    out = []
    y = -0.012
    for kind, x, z, size, s in R.items(O, p):
        if kind == "poster":
            out += _poster(x, z, size, y, seed + s % 9973)
        elif kind == "photo":
            out += _photo(x, z, y, seed + s % 9973, ((s >> 3) % 9 - 4) * 1.5)
        elif kind == "photos":
            out += _photos(x, z, size, y, seed + s % 9973)
        elif kind == "hoop":
            out += _hoop(x, z, size, y, seed + s % 9973)
        elif kind == "shelf":
            out += _shelf(x, z, size, -0.002, seed + s % 9973)
        else:
            out += _lights(x, z, size, -0.003, seed + s % 9973)
    return out


def glow(O, p, seed):
    """The lamp's amber pool glued on panel `p`: three discs clipped to it, the middle one in front."""
    out = []
    w, H = p["width"], O["height"]
    for cx, cz, r, ring in R.glow_discs(O, p):
        q = R.clip_box(R.disc(cx, cz, r, 40), -0.5 * w + 0.004, 0.5 * w - 0.004, 0.004, H - 0.004)
        if q is not None:
            out.append(_panel(q, -0.001 - (3 - ring) * LAYER, ("pool", "pool2", "pool3")[ring], seed + ring))
    return out


# ===================================================================================================================
# panels, flaps, floor
# ===================================================================================================================
def panel(O, p, seed):
    """Wall panel `p` with what hangs on it, in its canonical frame."""
    face = "card" if (p["k"] + (p["wall"] in ("left", "right"))) % 2 == 0 else "card2"
    out = []
    if p["window"]:
        (x0, z0), (x1, z1) = R.window_opening(O, p)
        w = p["width"]
        out.append(_holed(_rect(-0.5 * w, 0.0, 0.5 * w, O["height"]), [_rect(x0, z0, x1, z1)], 0.0, CARD, face, seed))
        f = 0.035                                         # the frame, a cross of glazing bars, the sill, the blind
        out.append(_holed(_rect(x0 - f, z0 - f, x1 + f, z1 + f), [_rect(x0, z0, x1, z1)], -0.008, -0.0005, "frame",
                          seed + 1, 0.03))
        xm, zm = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
        out.append(S.rounded_box((0.016, 0.02, z1 - z0), (xm, 0.004, zm), r=0.003, mat=R.MI["frame"]))
        out.append(S.rounded_box((x1 - x0, 0.02, 0.016), (xm, 0.004, zm + 0.08), r=0.003, mat=R.MI["frame"]))
        out.append(S.rounded_box((x1 - x0 + 0.14, 0.1, 0.025), (xm, -0.045, z0 - 0.0125), r=0.004, mat=R.MI["sill"]))
        b = O["window"]["blind"]
        if b > 0.0:
            zb = z1 - b * (z1 - z0)
            out.append(S.rounded_box((x1 - x0 + 0.02, 0.006, z1 - zb + 0.01), (xm, -0.012, 0.5 * (zb + z1 + 0.01)),
                                     r=0.002, mat=R.MI["blind"]))
            out.append(S.tube(np.array([[x0 + 0.02, -0.016, zb], [x1 - 0.02, -0.016, zb]]), 0.006, sides=8,
                              mat=R.MI["frame"]))
    elif R.door_on(O, p) is not None:
        d = R.door_on(O, p)
        out.append(_slab(R.door_outline(O, p, d), 0.0, CARD, face, seed, back="outer"))
        (x0, _z0), (x1, z1) = R.door_opening(d)
        f = 0.04                                          # its trim inside: two jambs and the head
        for j, q in enumerate([_rect(x0 - f, 0.0, x0, z1), _rect(x1, 0.0, x1 + f, z1), _rect(x0 - f, z1, x1 + f, z1 + f)]):
            out.append(_panel(q, -0.0005 - PAPER, "frame", seed + 3 + j))
    else:
        out.append(_slab(R.peep_outline(O, p), 0.0, CARD, face, seed, back="outer"))
        if p["wall"] == "front" and O["peep"] is not None:
            pw, ph = O["peep"]["size"]
            z0, z1 = O["peep"]["z"] - 0.5 * ph, O["peep"]["z"] + 0.5 * ph
            e = 0.5 * p["width"] * (1.0 if p["k"] == 0 else -1.0)
            i = e - (1.0 if p["k"] == 0 else -1.0) * 0.5 * pw
            f = O["peep"]["frame"]
            lo, hi = (min(e, i), max(e, i))
            out_y = CARD + 0.0005
            rings = O["peep"]["rings"]
            if rings is not None:                         # the lamp's light spilled on the outside, hugging the window
                w = p["width"]
                a0, a1 = min(i, 2.0 * e - i) - f, max(i, 2.0 * e - i) + f       # the whole window with its frame
                for j, (reach, role) in enumerate(((rings[1], "halo2"), (rings[0], "halo"))):
                    for k, q in enumerate(R.bands(a0, z0 - f, a1, z1 + f, reach)):
                        q = R.clip_box(q, -0.5 * w + 0.003, 0.5 * w - 0.003, 0.003, O["height"] - 0.003)
                        if q is not None:
                            out.append(_panel(q, out_y + j * LAYER, role, seed + 20 + 4 * j + k))
                out_y += 2 * LAYER
            for yy in (-0.0005 - PAPER, out_y):           # its frame inside and out (the half-window on this panel)
                xo = lo - f if p["k"] == 0 else lo
                xi = hi if p["k"] == 0 else hi + f
                pieces = [_rect(xo, z0 - f, xi, z0), _rect(xo, z1, xi, z1 + f),
                          _rect(lo - f, z0, lo, z1) if p["k"] == 0 else _rect(hi, z0, hi + f, z1)]
                for j, q in enumerate(pieces):
                    out.append(_panel(q, yy, "frame", seed + 3 + j))
    if not p["window"] and R.door_on(O, p) is None and (O["glow"] is None or O["glow"]["on"] is None):
        out += glow(O, p, seed + 100)          # with `glow.on` the pool is its own object (pool), shown from then
    out += dressing(O, p, seed + 200)
    return S.merge(out)


def flap(O, f, seed):
    """A ceiling flap in the room's axes about its hinge (origin): it reaches in from the hinge, inside face down."""
    L, span = O["depth"], f["span"]
    m = _slab(_rect(-0.5 * L, 0.0, 0.5 * L, span), 0.0, CARD, "flap", seed, back="outer", spacing=0.15)
    if f["side"] > 0:
        M = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    else:
        M = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return m.apply(M)


def floor(O, seed):
    """The floor: a card plate, its top at z = 0, and board strips glued on it."""
    W, y0, y1 = O["width"], O["front"], R.back_y(O)
    m = 0.04
    parts = [_slab(_rect(-0.5 * W - m, y0 - m, 0.5 * W + m, y1 + m), 0.0, 0.04, "floor", seed, spacing=0.2)]
    n = int(W / 0.16)
    for k in range(1, n):
        x = -0.5 * W + k * W / n
        parts.append(_panel(_rect(x - 0.004, y0 - m + 0.02, x + 0.004, y1 + m - 0.02), -PAPER - 0.0004, "floor2",
                            seed + k))
    return S.merge(parts).rot(rx=-90.0)


def pool(O, p, seed):
    """The lamp's pool on panel `p` as its own mesh (`glow.on`): the panel's child, in its canonical frame."""
    return S.merge(glow(O, p, seed + 100))


def pool_top(O, k, seed):
    """The lamp's pool on top `k` (glow.tops): its rings as level paper plates just over the top, the middle one up."""
    z = O["glow"]["tops"][k][4]
    out = []
    for q, ring in R.top_discs(O, k):
        m = S.rounded_panel(P.cut(q, seed + ring, SNIP_FINE), PAPER, r_edge=0.4 * PAPER, n=2, r_back=0.4 * PAPER,
                            mat=_mi(("pool", "pool2", "pool3")[ring]))
        out.append(m.moved((0.0, 0.0, z + 0.002 + (3 - ring) * LAYER)))
    return S.merge(out)


def sky_box(O, side):
    """`side`'s face of the box round sky.box's `at`: `half` out, 2 half wide and 1.5 half tall about at's height (a
    90-degree 4:3 picture seen from `at`), facing it, in the key colour."""
    b = O["sky"]["box"]
    (x, y, z), h = b["at"], b["half"]
    c, n = {"left": ((x + h, y, z), (-1.0, 0.0, 0.0)), "right": ((x - h, y, z), (1.0, 0.0, 0.0)),
            "back": ((x, y + h, z), (0.0, -1.0, 0.0))}[side]
    w, t = 2.0 * h, 1.5 * h
    a = np.cross((0.0, 0.0, 1.0), n)                      # along the face
    out = [S.quad_in_plane(c, n, (0.0, 0.0, 1.0), (w, t), mat=R.MI["key"])]
    b = BOX_BORDER                                          # a night border a hair before it: the cut-out look lifts
    for du, dz, sw, sh in ((0.0, 0.5 * (t - b), w, b), (0.0, -0.5 * (t - b), w, b),   # a piece off its coverage, and a
                           (0.5 * (w - b), 0.0, b, t), (-0.5 * (w - b), 0.0, b, t)):  # key-green rim would stay unkeyed
        q = np.asarray(c) + du * a + dz * np.array([0.0, 0.0, 1.0]) + 0.002 * np.asarray(n)
        out.append(S.quad_in_plane(tuple(q), n, (0.0, 0.0, 1.0), (sw, sh), mat=R.MI["night"]))
    return S.merge(out)


BOX_BORDER = 0.08                                           # metres of night round each box face


def skirt(O):
    """With sky.box: a night card hanging under the floor's front edge, a panel's height and more deep, so a panel
    sinking below the floor is never seen under it from the front."""
    W, H = O["width"], O["height"]
    return S.quad_in_plane((0.0, O["front"] - 0.005, -0.5 * (H + 0.3)), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0),
                           (W + 0.02, H + 0.3), mat=R.MI["night"])


def sky(O, side, night=False):
    """A backdrop card round the box, facing it; `night`: the plum card half a metre before it that holds the dark
    until its wall opens."""
    s = O["sky"]
    W, H, y0, y1 = O["width"], O["height"], O["front"], R.back_y(O)
    d, top, below = s["distance"] - (0.5 if night else 0.0), s["height"] - (0.5 if night else 0.0), s["below"]
    ym, span_y, span_x = 0.5 * (y0 + y1), (y1 - y0) + 2.0 * d, W + 2.0 * d
    zc, hz = 0.5 * (top - below), top + below
    mat = R.MI["night" if side == "front" or night else "key"]
    if side == "left":
        return S.quad_in_plane((0.5 * W + d, ym, zc), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (span_y, hz), mat=mat)
    if side == "right":
        return S.quad_in_plane((-0.5 * W - d, ym, zc), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (span_y, hz), mat=mat)
    if side == "back":
        return S.quad_in_plane((0.0, y1 + d, zc), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (span_x, hz), mat=mat)
    if side == "front":
        return S.quad_in_plane((0.0, y0 - d, zc), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (span_x, hz), mat=mat)
    return S.quad_in_plane((0.0, ym, top), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (span_x, span_y), mat=mat)


def house(O, seed):
    """The far house: a cut-paper gable house front facing -Y with a chimney and a little roof, its window a hole
    (the lit window is its own object, `house_window`)."""
    h = O["house"]
    x, y = h["at"]
    H = h["height"]
    w = 0.8 * H
    eave = 0.62 * H
    wx, wz, ww, wh = x, h["window"], 0.16 * H, 0.2 * H
    body = np.array([[x - 0.5 * w, 0.0], [x + 0.5 * w, 0.0], [x + 0.5 * w, eave], [x, H], [x - 0.5 * w, eave]])
    parts = [_holed(body, [_rect(wx - 0.5 * ww, wz - 0.5 * wh, wx + 0.5 * ww, wz + 0.5 * wh)], y, y + 0.04, "house_wall",
                    seed, 0.3)]
    r = 0.08 * H
    roof_l = np.array([[x - 0.5 * w - r, eave - 1.6 * r], [x, H - 0.4 * r], [x, H + 0.6 * r], [x - 0.5 * w - r, eave - 0.6 * r]])
    parts.append(_panel(roof_l, y - 0.004, "roof", seed + 1))
    parts.append(_panel((roof_l * (-1.0, 1.0) + (2.0 * x, 0.0))[::-1], y - 0.004, "roof", seed + 2))
    parts.append(_slab(_rect(x + 0.18 * w, eave + 0.1 * H, x + 0.3 * w, H + 0.05 * H), y + 0.01, y + 0.03, "roof",
                       seed + 3, spacing=0.3))
    if h["rings"] is not None:                    # the light spilled round its window, as round the room's
        x0, x1, z0, z1 = wx - 0.5 * ww, wx + 0.5 * ww, wz - 0.5 * wh, wz + 0.5 * wh
        for j, (reach, role) in enumerate(((h["rings"][1], "halo2"), (h["rings"][0], "halo"))):
            for k, q in enumerate(R.bands(x0, z0, x1, z1, reach)):
                q = R.clip_convex(q, body)
                if q is not None:
                    parts.append(_panel(q, y - 0.0026 - j * LAYER, role, seed + 10 + 4 * j + k))
    return S.merge(parts)


def house_window(O, seed):
    """The light inside the far house's window: a lit card set back behind the opening (nothing crosses it)."""
    h = O["house"]
    x, y = h["at"]
    H = h["height"]
    ww, wh = 0.16 * H, 0.2 * H
    return _slab(_rect(x - 0.5 * ww - 0.05, h["window"] - 0.5 * wh - 0.05, x + 0.5 * ww + 0.05,
                       h["window"] + 0.5 * wh + 0.05), y + 0.25, y + 0.27, "lit", seed, spacing=0.2)


def door_leaf(d, seed):
    """Door `d`'s leaf about its hinge (origin, on the floor at the opening's edge, in its panel's canonical frame):
    a plate of card in the opening reaching from the hinge across it, two cut-paper insets and a knob each side.
    Material indices `leaf` and `knob` follow MATS (len(MATS) and the next)."""
    md, mk = len(R.MATS), len(R.MATS) + 1
    w, h = d["width"] - 0.01, d["height"] - 0.005
    s = -1.0 if d["hinge"] == "right" else 1.0            # the way the leaf reaches from its hinge
    a, b = sorted((0.0, s * w))
    out = [_slab(_rect(a, 0.005, b, h), 0.002, CARD - 0.002, md, seed, spacing=0.15)]
    m = 0.12 * w
    for j, (z0, z1) in enumerate(((0.12 * h, 0.45 * h), (0.55 * h, 0.9 * h))):
        for k, yy in enumerate((-PAPER - 0.0005, CARD + 0.0005)):
            out.append(_panel(_rect(a + m, z0, b - m, z1), yy, "frame", seed + 1 + 2 * j + k))
    kx = s * (w - 0.08)
    for yy in (-0.03, CARD + 0.03):
        out.append(S.rounded_box((0.05, 0.05, 0.05), (kx, yy, 0.95), r=0.02, k=2, mat=mk))
    return S.merge(out)


def house_leaf(O, side, seed):
    """One casement leaf about its hinge (origin): `side` "L" hangs on the window's left edge and reaches right, "R"
    the other; a frame of `roof` card round a lit pane, laid over the opening's half in front of the house."""
    h = O["house"]
    H = h["height"]
    ww, wh = 0.16 * H, 0.2 * H
    s = 1.0 if side == "L" else -1.0
    a, b = sorted((0.0, s * 0.5 * ww))
    z0, z1 = h["window"] - 0.5 * wh, h["window"] + 0.5 * wh
    m = 0.022 * H
    frame = _holed(_rect(a, z0, b, z1), [_rect(a + m, z0 + m, b - m, z1 - m)], -0.025, -0.005, "roof", seed, 0.1)
    pane = _slab(_rect(a + m - 0.005, z0 + m - 0.005, b - m + 0.005, z1 - m + 0.005), -0.016, -0.012, "lit", seed + 1,
                 spacing=0.1)
    return S.merge([frame, pane])
