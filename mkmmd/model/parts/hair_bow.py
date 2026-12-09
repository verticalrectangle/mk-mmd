"""A ribbon bow tied on the side of the head (part `hair_bow`, numpy only): a knot, two puffy loops and two long tails
with V-cut ends that hang on chains and flutter.

The bow sits on the hair's outer surface where a ray from the head's centre at (`at`: azimuth from the front towards her
left, polar angle from the top, degrees) leaves the hair; it faces out of the head. Its pieces are the braid bows'
(hair_braids_bow: knot_block, wing_block, tail_block) at the size given here. The tails hang from the knot: each step
heads down (and `splay` apart, `out` away from the head) and is pushed `margin` off whatever is built before the bow (the
body, the garments, the hair), then a soft wave (`sway`, `turns`) runs along it; each tail is a chain of `bones` bones
(リボン横A1.., リボン横B1.., kind "ribbon": light, loose, the ribbon group) hanging from the head bone. Knot and loops are
rigid on the head.

`loops = "ring"` makes the loops open rings of ribbon instead (`ring_block`): one standing up and out of the knot, one
hanging out and down, `span` long and `loop_h` either side of their middles (the lower `ring.ratio` of that), in a plane
turned `ring.face` degrees from facing her front toward facing out of her side, so you see through them. With
`tails.leave` (degrees below level) the tails stream instead of falling straight: they leave the knot that steeply,
`tails.part` degrees apart round the vertical, heading `tails.aim` degrees from straight out of her head toward her
front, and bend down to `tails.settle` degrees below level at their ends, a soft curve away from her head.

Spec `[hair_bow]` (metres; DEFAULTS below) and `[colors.hair_bow]` ribbon. Material 横リボン."""
import numpy as np

from .. import spec as SP
from ..build import builder
from ..part import Part
from . import hair_braids_tex as TX
from . import outfit_fit as OF
from . import outfit_wear as WR
from .hair_braids_bow import knot_block, tail_block, wing_block
from .hair_braids_plait import Block
from .hair_fit import dirs
from .hair_geo import MeshAccum, arclen, resample, smooth_polyline, unit
from .hair_rig import Rig

DEFAULTS = {"at": [-74.0, 50.0], "lift": 0.002, "span": 0.052, "loop_h": 0.030, "puff": 0.014, "curl": 0.18, "roll": -12.0,
            "knot": [0.010, 0.009, 0.008], "loops": "wing",
            "shade": [0.70, 0.62, 0.78], "specular": [0.18, 0.16, 0.20], "shininess": 18.0, "painted": False,
            "ring": {"width": 0.020, "thick": 0.0018, "face": 30.0, "up": 30.0, "down": 50.0, "tilt": 80.0, "pinch": 0.0,
                     "ratio": 0.85},
            "tails": {"length": 0.32, "width": 0.019, "thick": 0.0018, "notch": 0.016, "bones": 6, "radius": 0.006,
                      "splay": 0.22, "out": 0.03, "margin": 0.010, "step": 0.008, "sway": 0.018, "turns": 2.2,
                      "ratio": 0.80, "turn": 0.0, "leave": None, "settle": 75.0, "part": 30.0, "aim": 0.0,
                      "flat": False}}
LOOPS = ("wing", "ring")
COLORS = {"ribbon": "#76497b"}
MAT = "横リボン"


def _surface_point(skin, centre, d):
    """Where the ray from `centre` along unit `d` last leaves `skin` (the hair), or None."""
    up = np.array([0.0, 0.0, 1.0])
    v = unit(up - np.dot(up, d) * d) if abs(np.dot(up, d)) < 0.99 else unit(np.cross(d, [1.0, 0.0, 0.0]))
    r = skin.outline(centre, d, v, 64, "far", rmin=0.02, rmax=0.40, despike=0)
    return None if r is None else centre + d * float(r[0])


def hang(obstacles, hull, start, heading, out, length, step, margin, iters=3):
    """A ribbon's centreline from `start`: each step goes along `heading` (a direction, or a function of the metres gone
    giving one) plus `out(p)` (a pull away from the head), is moved out of the hair by `hull(p)` and pushed `margin` off
    the `obstacles` (outfit_fit.Skin: the body and the garments) the shortest way out. Returns (n, 3) points, `length`
    long."""
    pts = [hull(np.asarray(start, float))]
    h = None if callable(heading) else unit(np.asarray(heading, float))
    s = 0.0
    while s < length:
        p = hull(pts[-1] + step * unit((heading(s) if h is None else h) + out(pts[-1])))
        for _ in range(iters):
            d, q, tri, bary = obstacles.closest(p[None])
            if d[0] >= margin:
                break
            way = unit(p - q[0]) * np.sign(d[0]) if abs(d[0]) > 1e-5 else obstacles.outward(tri, bary)[0]
            p = p + way * (margin - d[0])
        s += float(np.linalg.norm(p - pts[-1]))
        pts.append(p)
    return np.array(pts)


def hair_hull(hair_skin, centre, margin):
    """p -> p moved `margin` past the hair's outer outline: along the ray from the head's `centre` for points above it,
    horizontally from the vertical axis through it below (the hair hangs: there it is a column round that axis)."""
    up = np.array([0.0, 0.0, 1.0])

    def push(p):
        o = np.array(centre, float)
        o[2] = min(o[2], p[2])                                    # below the centre: level, from the axis
        d = p - o
        r = float(np.linalg.norm(d))
        if r < 1e-6:
            return p
        u = d / r
        v = unit(up - np.dot(up, u) * u) if abs(np.dot(up, u)) < 0.99 else unit(np.cross(u, [1.0, 0.0, 0.0]))
        rr = hair_skin.outline(o, u, v, 16, "far", rmin=0.01, rmax=0.40, despike=0)
        if rr is None or r >= rr[0] + margin:
            return p
        return o + u * (rr[0] + margin)
    return push


def band_block(P, F, W, width, thick, closed=False, notch=0.0, w_end=1.0, kind="tail"):
    """A flat ribbon along the centreline `P` (n, 3): its front looks along `F` (n, 3; unit, across the path), its width
    runs along `W` (n, 3; unit, across F and the path), `width` wide (`w_end` of that at its end) and `thick` thick.
    Its front, its back, its two edges and its ends share no vertex, so each is shaded flat as a ribbon is (the lens of
    `tail_block` shades round, as a strap or a wire); three points across each face, so the end row of an open band has
    a middle that `notch` pulls back (its V cut). `closed`: a ring, no ends."""
    P, F, W = (np.asarray(x, float) for x in (P, F, W))
    n = len(P)
    s = np.arange(n) / n if closed else np.linspace(0.0, 1.0, n)
    half = 0.5 * width * (1.0 + (w_end - 1.0) * s)[:, None]
    d = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else unit(np.gradient(P, axis=0))
    pull = np.zeros((n, 1))
    if not closed:
        pull[-1] = notch

    def rows(side):                                     # (n, 3, 3): left, middle, right of each row on one face
        o = side * 0.5 * thick * F
        return np.stack([P - half * W + o, P + o - pull * d, P + half * W + o], 1)
    front, back = rows(1.0), rows(-1.0)
    verts, faces, uv = [], [], []

    def sheet(grid, us, vs, want):
        """Quads over `grid` (rows, cols, 3), wound so they look along `want` (n, 3) at their rows."""
        r, c = grid.shape[:2]
        base = sum(len(v) for v in verts)
        verts.append(grid.reshape(-1, 3))
        uv.append(np.stack([np.repeat(us, c), np.tile(vs, r)], -1))
        quads = [[base + i * c + j, base + i * c + j + 1, base + (i + 1) % r * c + j + 1, base + (i + 1) % r * c + j]
                 for i in range(r if closed and r == n else r - 1) for j in range(c - 1)]
        if quads:
            q = np.concatenate(verts)[quads[0]]
            if np.dot(np.cross(q[1] - q[0], q[3] - q[0]), want) < 0.0:
                quads = [f[::-1] for f in quads]
        faces.extend(quads)
    sheet(front, s, np.array([0.0, 0.5, 1.0]), F[0])
    sheet(back, s, np.array([0.0, 0.5, 1.0]), -F[0])
    sheet(np.stack([front[:, 0], back[:, 0]], 1), s, np.array([0.0, 0.0]), -W[0])
    sheet(np.stack([front[:, 2], back[:, 2]], 1), s, np.array([1.0, 1.0]), W[0])
    if not closed:                                      # the two ends, front to back; a V-cut end in its two halves
        for k, way in ((0, -d[0]), (n - 1, d[-1])):
            for cols in ((0, 1), (1, 2)):
                cap = np.stack([front[k][list(cols)], back[k][list(cols)]], 0)     # (front, back) x (2 across)
                sheet(cap, np.array([s[k], s[k]]), 0.5 * np.array(cols, float), way)
    V = np.concatenate(verts)
    UV = np.concatenate(uv)
    return Block(kind, V, faces, TX.ribbon_uv(UV[:, 0], UV[:, 1]))


def ring_block(O, a, b, L, H, width, thick, tilt, pinch=0.0, push=None, n=48):
    """An open loop of ribbon from the knot at `O`: a ring `L` long along `a` and `H` either side of its middle along
    `b`, drawn in to the knot by `pinch` (0: a plain ellipse through it); the ribbon `width` wide and `thick` thick, its
    width turned `tilt` degrees from the ring's axis (a x b) toward its middle (0 a band, as a finger ring's; 90 flat, as
    a washer's), so a ring seen along its axis shows the flat ribbon round an open middle. `push(p)` moves each point of
    its middle line out of what it must not dip into. A closed `band_block`."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    m = unit(np.cross(a, b))
    k = ((1.0 - np.cos(t)) / 2.0) ** (0.5 * pinch)
    P = O + np.outer(0.5 * L * (1.0 - np.cos(t)), a) + np.outer(H * np.sin(t) * k, b)
    if push is not None:
        P = np.array([push(p) for p in P])
    d = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0))
    rad = P - (O + 0.5 * L * a)
    rad = unit(rad - np.outer(rad @ m, m))
    tl = np.radians(tilt)
    wd = np.cos(tl) * m + np.sin(tl) * rad
    wd = unit(wd - np.einsum("ij,ij->i", wd, d)[:, None] * d)
    return band_block(P, unit(np.cross(d, wd)), wd, width, thick, closed=True, kind="wing")


def bow(ctx_parts, head_centre, cfg, acc, rig, anchor_body=None):
    """The bow into the MeshAccum `acc` (material 0) and its tails' chains into `rig`. `ctx_parts`: the parts built so
    far (the hair to tie it on: the tails hang outside its outline, `hair_hull`; and everything but the head, which
    they stay off). Returns info."""
    c = SP.merge(DEFAULTS, cfg)
    hair = [m for name, p in ctx_parts.items() if name == "hair" for m in p.meshes if len(m.verts)]
    rest = [m for name, p in ctx_parts.items() if name not in ("hair", "head") for m in p.meshes if len(m.verts)]
    if not hair:
        raise ValueError("hair_bow: no hair part to tie the bow on (list it after the hair in [model] parts)")
    hair_skin = OF.Skin.from_meshes(hair, "hair")
    obstacles = OF.Skin.from_meshes(rest, "body")
    th, ph = np.radians(c["at"][0]), np.radians(c["at"][1])
    d = unit(dirs(th, ph))
    hit = _surface_point(hair_skin, head_centre, d)
    if hit is None:
        raise ValueError(f"hair_bow: the ray at {c['at']} misses the hair")
    n = d
    t = unit(np.array([0.0, 0.0, -1.0]) - np.dot([0.0, 0.0, -1.0], n) * n)
    w = unit(np.cross(t, n))
    r = np.radians(c["roll"])
    t, w = unit(np.cos(r) * t + np.sin(r) * w), unit(-np.sin(r) * t + np.cos(r) * w)
    kt, kw, kd = c["knot"]
    C = hit + n * (kd + c["lift"])
    blocks = [knot_block(C, t, n, kt, kw, kd)]
    if c["loops"] not in LOOPS:
        raise ValueError(f"[hair_bow] loops = {c['loops']!r}: one of {', '.join(LOOPS)}")
    up = np.array([0.0, 0.0, 1.0])
    e_out = unit(np.array([n[0], n[1], 0.0]))                  # level, out of her head at the bow
    front = unit(dirs(0.0, np.pi / 2))
    e_fwd = unit(front - np.dot(front, e_out) * e_out)          # level, toward her front
    rings = []
    if c["loops"] == "ring":
        rc = c["ring"]
        fa = np.radians(rc["face"])
        m = unit(np.cos(fa) * e_fwd + np.sin(fa) * e_out)       # the rings' axis
        e_h = e_out - np.dot(e_out, m) * m                      # in their plane, level, the most out of her head
        e_h = unit(e_h) if np.linalg.norm(e_h) > 1e-3 else -e_fwd
        lean = hair_hull(hair_skin, head_centre, 0.5 * rc["width"] + 0.002)
        for k, (ang, size) in enumerate(((rc["up"], 1.0), (rc["down"], rc["ratio"]))):
            g = np.radians(ang)                                 # from straight up (down) toward out of her head
            a = unit((1.0 if k == 0 else -1.0) * np.cos(g) * up + np.sin(g) * e_h)
            b = unit(np.cross(m, a))
            L, H = c["span"] * size, c["loop_h"] * size
            blocks.append(ring_block(C, a, b, L, H, rc["width"], rc["thick"], rc["tilt"], rc["pinch"], push=lean))
            rings.append({"middle": C + 0.5 * L * a, "axis": m, "radius": min(0.5 * L, H)})
    else:
        for sgn in (1.0, -1.0):
            blocks.append(wing_block(C + sgn * w * kw * 0.5, sgn * w, t, n, c["span"], c["loop_h"], c["puff"],
                                     curl=c["curl"]))
    for b in blocks:
        acc.add(b.verts, b.faces, b.uv, 0, weights={"頭": np.ones(len(b.verts))})
    tc = c["tails"]
    info = {"centre": C, "tails": {}, **({"rings": rings} if rings else {})}
    hull = hair_hull(hair_skin, head_centre, tc["margin"])

    def out(p):
        return tc["out"] * unit(np.array([p[0] - head_centre[0], p[1] - head_centre[1], 0.0]))
    w_h = unit(np.array([w[0], w[1], 0.0]))                    # across the bow, level: the tails splay along it
    for k, (sgn, tag) in enumerate(((1.0, "A"), (-1.0, "B"))):
        L = tc["length"] * (1.0 if k == 0 else tc["ratio"])
        start = C - t * kt * 0.6 + sgn * w * kw * 0.3
        if tc["leave"] is None:
            heading = unit(np.array([0.0, 0.0, -1.0]) + sgn * tc["splay"] * w_h)
        else:                                       # streaming: out of her head and down in a soft curve, apart
            al = np.radians(tc["aim"] + sgn * 0.5 * tc["part"])
            way = unit(np.cos(al) * e_out + np.sin(al) * e_fwd)
            e0, e1 = np.radians(tc["leave"]), np.radians(tc["settle"])

            def heading(s, way=way, e0=e0, e1=e1, L=L):
                e = e0 + (e1 - e0) * min(s / L, 1.0) ** 0.6
                return np.cos(e) * way - np.sin(e) * up
        P = hang(obstacles, hull, start, heading, out, L, tc["step"], tc["margin"])
        s = arclen(P)
        u = s / max(s[-1], 1e-9)
        P = P + (sgn * w_h)[None, :] * (tc["sway"] * np.sin(tc["turns"] * np.pi * u) * u)[:, None]
        P = smooth_polyline(resample(P, max(int(s[-1] / 0.006), 8)), 2)
        sp = arclen(P)                         # the V-cut pulls the end row's middle back by `notch`: no other row may
        P = P[(sp <= sp[-1] - 1.6 * tc["notch"]) | (sp == sp[-1])]       # lie within that, or the ribbon folds over
        nb = int(tc["bones"])
        pts = resample(P, nb + 1)
        ch = rig.chain(f"リボン横{tag}", pts, "頭", kind="ribbon", radius=tc["radius"], anchor_body=anchor_body,
                       name_en=f"side_ribbon_{tag}")
        face = unit(np.array([n[0], n[1], 0.0]) + 0.3 * sgn * w)
        if tc["turn"]:                         # turned `turn` degrees about the vertical toward her front: broad to the
            a = np.radians(tc["turn"])         # front instead of edge on
            face = unit(np.cos(a) * face + np.sin(a) * unit(front - np.dot(front, face) * face))
        if tc["flat"]:                         # a flat band of ribbon, shaded flat (band_block), not a round strap
            dd = unit(np.gradient(P, axis=0))
            F = unit(face[None] - (dd @ face)[:, None] * dd)
            tb = band_block(P, F, unit(np.cross(dd, F)), tc["width"], tc["thick"], notch=tc["notch"], w_end=1.15)
        else:
            tb = tail_block(P, face, tc["width"], tc["thick"], tc["notch"], w_end=1.15, edge=0.4)
        acc.add(tb.verts, tb.faces, tb.uv, 0, weights=ch.weights(tb.verts))
        clear = float(obstacles.closest(P[3:])[0].min()) if len(P) > 3 else 0.0
        info["tails"][tag] = {"length": float(arclen(P)[-1]), "lowest_z": float(P[:, 2].min()), "clear": clear}
    return info


@builder("hair_bow", needs=("body", "head", "hair"))
def build(ctx):
    cfg = SP.merge(DEFAULTS, ctx.cfg)
    col = WR.colours(ctx, "hair_bow", COLORS)
    head = ctx.need("head")
    centre = np.asarray(head.info.get("head_center"), float)
    acc = MeshAccum("hair_bow", [MAT])
    rig = Rig()
    hb = ctx.find_body("頭")
    info = bow(ctx.parts, centre, cfg, acc, rig, hb.name if hb is not None else None)
    rgb = np.asarray(col["ribbon"], float)             # `painted`: its colour in a small texture, so a dark ribbon stays
    tex = None                                          # dark under the studio's light (a flat colour washes out light)
    if cfg["painted"]:
        tex = np.concatenate([np.broadcast_to(np.rint(np.clip(rgb, 0.0, 1.0) * 255.0), (8, 8, 3)),
                              np.full((8, 8, 1), 255.0)], -1).astype(np.uint8)
    mat = WR.material(ctx, MAT, "ribbon", col["ribbon"], tex, shadow=tuple(cfg["shade"]), specular=tuple(cfg["specular"]),
                      shininess=float(cfg["shininess"]), edge_size=0.6)
    ctx.log(f"bow at {np.round(info['centre'], 3).tolist()}, tails {info['tails']['A']['length']:.2f} m / "
            f"{info['tails']['B']['length']:.2f} m, down to {min(t['lowest_z'] for t in info['tails'].values()):.3f} m")
    return Part("hair_bow", meshes=[acc.to_mesh()], materials=[mat], bones=rig.bones, bodies=rig.bodies, joints=rig.joints,
                frames={"リボン": [b.name for b in rig.bones]}, info={"tails": info["tails"]})
