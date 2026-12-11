"""Meshes of the paper advent tree (`card = "library:paper_advent_tree"`; the drawings, the motion and the card are
mkmmd.core.paper_advent_tree): numpy only, no bpy, so tests import it. A helper module: it registers no builder.

Card plates (the tiers with their windows cut out, the trunk, the night's backdrop, its drifts and its ground) are
electric_guitar_geo.slab or the theatre's holed_slab, cut by the paper theatre's scissors; small pieces of paper glued
on (the snow, the frames, the pictures, the bulbs, the stars, the snowflakes) are shell.rounded_panel plates turned up
into the x-z plane, each in front of what it is glued on. Material indices are mkmmd.core.paper_advent_tree.MI; a lit
colour's index is given by the caller (the builder makes one material per lit colour)."""
import math

import numpy as np

from ....core import paper_advent_tree as T
from ....core import shell as S
from ..sets import paper_theatre_parts as P
from . import electric_guitar_geo as GEO

SNIP = (0.1, 0.002, 0.015)
SNIP_FINE = (0.04, 0.001, 0.006)
PAPER = T.PAPER
R_TEETH = 0.001                         # the tiers' rolled edge (sharp bough teeth)
R_EDGE = 0.002                          # the largest rolled edge


def _flat(y):
    return lambda x, z: np.full(np.shape(x), float(y))


def _slab(outline, y0, y1, mat, seed, back=None, spacing=0.12, snip=SNIP, r=None):
    """A plate cut out of card or paper in the x-z plane, faces at y0 (front) and y1, its edges rolled `r` (a third of
    its thickness, at most `R_EDGE`: a bigger roll folds the rim over itself in the scissors' snips)."""
    r = min(R_EDGE, 0.35 * (y1 - y0)) if r is None else r
    return GEO.slab(P.cut(outline, seed, snip), _flat(y0), _flat(y1), r=r, n=2, wall=1,
                    spacing=spacing, mat=T.MI[mat] if isinstance(mat, str) else mat, mat_wall=T.MI["edge"],
                    mat_back=T.MI[back if back is not None else mat] if isinstance(mat, str) else mat)


def _panel(outline, y_front, mat, seed, snip=SNIP_FINE):
    """A thin plate of paper in the x-z plane (star-shaped from its middle), its front face at y = y_front."""
    m = S.rounded_panel(P.cut(outline, seed, snip), PAPER, r_edge=0.4 * PAPER, n=2, r_back=0.4 * PAPER,
                        mat=T.MI[mat] if isinstance(mat, str) else mat)
    return m.rot(rx=90.0).moved((0.0, y_front + PAPER, 0.0))


def _holed(outline, holes, y0, y1, mat, seed, spacing, r=None):
    ring = P.cut(outline, seed, SNIP)
    hs = [P.cut(h, seed + 1 + k, SNIP, hole=True) for k, h in enumerate(holes)]
    return P.holed_slab(ring, hs, _flat(y0), _flat(y1), min(R_EDGE, 0.35 * (y1 - y0)) if r is None else r, spacing,
                        T.MI[mat])


def _circle(x, z, r, n=16):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.column_stack([x + r * np.cos(a), z + r * np.sin(a)])


def tiers(O, seed):
    """The tree's card: three tiers with their windows cut out, the snow along their top edges, the windows' frames,
    the trunk, the snow bank and the star's socket."""
    lay = T.tiers(O)
    parts = []
    for k, t in enumerate(lay):
        holes = [T.opening_outline(d) for d in O["doors"] if d["tier"] == k]
        y = t["y"]
        out = T.tier_outline(O, k)
        if holes:
            parts.append(_holed(out, holes, y, y + T.CARD, "tree", seed + 10 * k, 0.05, r=R_TEETH))
        else:
            parts.append(_slab(out, y, y + T.CARD, "tree", seed + 10 * k, spacing=0.05, r=R_TEETH))
        parts.append(_slab(T.snow_cap(O, k, seed + 10 * k + 3), y - PAPER - 0.001, y - 0.001, "snow", seed + 10 * k + 4,
                           spacing=0.04, r=0.0005))
    for j, d in enumerate(O["doors"]):
        y = lay[d["tier"]]["y"]
        parts.append(_holed(T.opening_outline(d, 0.05), [T.opening_outline(d)], y - PAPER - 0.0005, y - 0.0005,
                            "frame", seed + 100 + j, 0.02))
    b0 = lay[0]["base"]
    parts.append(_slab(np.array([[-0.2, -0.05], [0.2, -0.05], [0.17, b0 + 0.2], [-0.17, b0 + 0.2]]), 0.014, 0.03,
                       "trunk", seed + 200))
    bank = T.bank(O)
    parts.append(_slab(bank * (1.04, 1.0) + (0.0, 0.05), -0.12, -0.108, "snow_shade", seed + 201, spacing=0.06, r=0.002))
    parts.append(_slab(bank, -0.15, -0.138, "snow", seed + 202, spacing=0.06, r=0.002))
    H, y2 = O["height"], lay[2]["y"]
    parts.append(_panel(np.array([[-0.04, H - 0.1], [0.04, H - 0.1], [0.08, H + 0.04], [-0.08, H + 0.04]]),
                        y2 - PAPER - 0.002, "socket", seed + 203))
    return S.merge(parts)


def walls(O, seed):
    """Behind each window its lit back wall (it hides what stands further back: seen through the window, only the
    figure in it and the wall)."""
    parts = []
    for j, (d, (top, half, cx, ty)) in enumerate(zip(O["doors"], _boxes(O))):
        bottom = d["at"][1] - 0.5 * d["size"][1] - 0.18
        back = T.opening_outline({"at": (cx, 0.5 * (top + bottom)), "size": (2.0 * half, top - bottom)})
        parts.append(_slab(back, ty + T.BACK, ty + T.BACK + T.CARD, "inside", seed + j, spacing=0.06))
    return S.merge(parts)


def lids(O):
    """Over each window's box its lid: lit paper under it (seen through the window), the tree's card over it (seen
    over the tier in front from above)."""
    parts = []
    for top, half, cx, ty in _boxes(O):
        lid = np.array([[cx - half, ty + T.CARD + 0.003], [cx + half, ty + T.CARD + 0.003], [cx + half, ty + T.BACK],
                        [cx - half, ty + T.BACK]])
        for z0, role in ((top - 0.0125, "inside"), (top - 0.002, "tree2")):
            parts.append(S.rounded_panel(lid, 0.01, r_edge=0.002, n=2, mat=T.MI[role]).moved((0.0, 0.0, z0)))
    return S.merge(parts)


def _boxes(O):
    """Each window's box: (its top, its half width, its middle x, its tier's y)."""
    lay = T.tiers(O)
    out = []
    for d in O["doors"]:
        (cx, cz), (w, h) = d["at"], d["size"]
        top = min(cz + 0.5 * h + 0.18, lay[d["tier"]]["top"] - 0.01)      # never over its tier's edges
        half = min(0.5 * w + 0.18, max(0.5 * w + 0.04, float(T.half_at(lay[d["tier"]], top)) - 0.03 - abs(cx)))
        out.append((top, half, cx, lay[d["tier"]]["y"]))
    return out


def shelves(O, seed):
    """A shelf for each figure's feet (none on the ground)."""
    parts = []
    lay = T.tiers(O)
    for j, d in enumerate(O["doors"]):
        ty = lay[d["tier"]]["y"]
        x, _y, z = T.stand(O, d)
        if z > 0.005:
            y0, y1 = ty + T.SHELF_DEPTH[0], ty + T.SHELF_DEPTH[1]
            m = S.rounded_panel(np.array([[x - 0.3, y0], [x + 0.3, y0], [x + 0.3, y1], [x - 0.3, y1]]), 0.025,
                                r_edge=0.004, n=2, mat=T.MI["shelf"])
            parts.append(m.moved((0.0, 0.0, z - 0.025)))
    if not parts:
        return None
    return S.merge(parts)


def door(d, seed, mat_front):
    """Door d in its hinge's frame (the hinge along z at x = 0, y = 0; z as the tree's): a card a little larger than its
    window, its front `mat_front`, its back `door_back`, its cut-paper picture glued on its front."""
    (cx, cz), (w, h) = d["at"], d["size"]
    hx = hinge_x(d)
    out = T.opening_outline(d, 0.015) - (hx, 0.0)
    parts = [_slab(out, -0.006, 0.0, mat_front, seed, back="door_back", spacing=0.04)]
    for k, (role, pic) in enumerate(T.picture(d["picture"], cx - hx, cz, 0.6 * min(w, h))):
        y = -0.006 - PAPER * (1 + k // 2) - 0.0003
        if d["picture"] in ("star", "flake"):                 # thin points: a panel filled from its middle
            parts.append(_panel(pic, y, role, seed + 1 + k))
        else:
            parts.append(_slab(pic, y, y + PAPER, role, seed + 1 + k, spacing=0.02, snip=SNIP_FINE, r=0.0005))
    return S.merge(parts)


def hinge_x(d):
    (cx, _cz), (w, _h) = d["at"], d["size"]
    return cx - 0.5 * w - 0.015 if d["hinge"] == "L" else cx + 0.5 * w + 0.015


def door_y(O, d):
    return T.tiers(O)[d["tier"]]["y"] - PAPER - 0.0015


BULB_R, BULB_L = 0.045, 0.12


def bulb_outline(x, z):
    """A fairy bulb hanging from the cord at (x, z): a drop of glass pointing down under its cap."""
    a = np.linspace(0.0, np.pi, 12)
    top = np.column_stack([x + BULB_R * np.cos(a), z - 0.035 + 0.3 * BULB_R * np.sin(a)])
    u = np.linspace(0.0, 1.0, 10)[1:-1]
    side = np.column_stack([x - BULB_R * np.sin(np.pi * (0.5 + 0.5 * u)) ** 0.7, z - 0.035 - (BULB_L - 0.035) * u])
    return np.vstack([top, side, [[x, z - BULB_L]], (side * (-1, 1) + (2 * x, 0))[::-1]])


def bulb_y(O, x, z):
    return T.front_y(O, x, z) - 0.004


def garland_off(O, seed):
    """The garland: its cord, every bulb's cap and its glass not lit, and the fairy lights not lit."""
    swags, pts = T.garland(O)
    parts = []
    for _ti, cord in swags:
        P3 = np.column_stack([cord[:, 0], [T.front_y(O, x, z) for x, z in cord], cord[:, 1]])
        m = P.band(P3, (0.0, -1.0, 0.0), 0.012, PAPER, "pencil", lift=0.0)
        m.Qm[:] = T.MI["cord"]
        m.Tm[:] = T.MI["cord"]
        parts.append(m)
    for k, (x, z) in enumerate(pts):
        y = bulb_y(O, x, z)
        parts.append(_panel(bulb_outline(x, z), y, "bulb_off", seed + k))
        cap = np.array([[x - 0.022, z - 0.04], [x + 0.022, z - 0.04], [x + 0.02, z + 0.012], [x - 0.02, z + 0.012]])
        parts.append(_panel(cap, y - PAPER - 0.0005, "cap", seed + 500 + k))
    for k, (x, z) in enumerate(T.light_points(O)):
        parts.append(_panel(_circle(x, z, 0.03, 12), T.front_y(O, x, z) - 0.002, "bulb_off", seed + 900 + k))
    return S.merge(parts)


def bulb_lit(O, k, mat_lit, mat_glow, seed):
    """Bulb k lit: its glass in `mat_lit` just in front of the unlit one, and its glow (a disc of lighter paper behind
    it), as two meshes."""
    _swags, pts = T.garland(O)
    x, z = pts[k]
    y = bulb_y(O, x, z)
    glass = _panel(bulb_outline(x, z) * (1.0, 1.0), y - 0.0008, mat_lit, seed)
    glow = _panel(_circle(x, z - 0.075, 0.065, 20), y + PAPER + 0.0004, mat_glow, seed + 1)
    return glass, glow


def lights_lit(O, mats, seed, tier):
    """Tier `tier`'s fairy lights lit, each in its colour (`mats` cycles along all of them)."""
    first = 2 * sum(T.LIGHTS_PER_SIDE[:tier])
    pts = T.light_points(O)[first:first + 2 * T.LIGHTS_PER_SIDE[tier]]
    return S.merge([_panel(_circle(x, z, 0.033, 12), T.front_y(O, x, z) - 0.0028, mats[(first + k) % len(mats)],
                           seed + first + k) for k, (x, z) in enumerate(pts)])


def star(O, seed):
    """The star in its own frame (its middle at the origin): a gold five-pointed star of card and a paler one glued on,
    on a pale card cut a rim wider round it."""
    r = 0.5 * O["star_size"]
    return S.merge([_slab(T.star_outline(1.0 * r + 0.035, 0.5), 0.004, 0.008, "rim", seed + 2, spacing=0.03,
                          snip=SNIP_FINE, r=0.0015),_slab(T.star_outline(r), -0.004, 0.004, "gilt", seed, spacing=0.03, snip=SNIP_FINE,
                          r=0.0015),
                    _panel(T.star_outline(0.55 * r), -0.004 - PAPER - 0.0003, "gilt2", seed + 1)])


def night(O, seed):
    """The night: the plum backdrop with its paper stars and moon, the drifts, the snow ground."""
    N = T.night_layout(O)
    x0, x1, z0, z1, yb = N["sky"]
    parts = [_slab(np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]), yb, yb + T.CARD, "sky", seed, spacing=0.6)]
    for k, (x, z, r, rot, role) in enumerate(N["stars"]):
        parts.append(_panel(T.star_outline(r, 0.42, 5, 90.0 + rot) + (x, z), yb - PAPER - 0.0005, role, seed + 10 + k))
    mx, mz, mr = N["moon"]
    parts.append(_slab(_circle(mx, mz, mr, 40), yb - PAPER - 0.0005, yb - 0.0005, "moon", seed + 5, spacing=0.05,
                       snip=SNIP_FINE, r=0.0005))
    for k, (role, y, out) in enumerate(N["drifts"]):
        parts.append(_slab(out, y, y + T.CARD, role, seed + 600 + k, spacing=0.2))
    gx0, gx1, gy0, gy1 = N["ground"]
    g = GEO.slab(np.array([[gx0, gy0], [gx1, gy0], [gx1, gy1], [gx0, gy1]]), _flat(0.0), _flat(0.012), r=0.004, n=2,
                 wall=1, spacing=0.8, mat=T.MI["ground"], mat_wall=T.MI["edge"], mat_back=T.MI["ground"])
    parts.append(g.rot(rx=-90.0))
    return S.merge(parts)


def flake(f, seed):
    """A hanging snowflake in its own frame (its middle at the origin)."""
    _x, _y, _z, r, rot, role, *_ = f
    return _panel(T.flake_outline(r, rot), -0.5 * PAPER, role, seed)


def flake_thread(f, radius=0.0012):
    """A snowflake's thread from its top up past the night's top (in the flake's frame)."""
    _x, _y, z, r, *_rest = f
    top = f[6]
    return S.tube(np.array([[0.0, 0.0, 0.8 * r], [0.0, 0.0, top - z]]), radius, sides=6, mat=T.MI["thread"])
