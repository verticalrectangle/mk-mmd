"""Meshes of the card toy car and its dial gauge (`library:paper_car`, `library:paper_gauge`; the layout, outlines and
motion are mkmmd.core.paper_car and mkmmd.core.paper_gauge): numpy only, no bpy, so tests import it. A helper module:
it registers no builder.

Every piece is cut with the paper theatre's scissors (paper_theatre_parts.cut) and made a closed card plate with
rolled edges (electric_guitar_geo.slab; a plate with holes by paper_theatre_parts.holed_slab): the car's side panels,
its bonnet and rear deck are its side profile cut from card and extruded across it (a toy of card blocks), the seats
and bumpers rounded boxes, the wheels card discs stuck on its sides; the gauge's face, rim, ticks, zone, picture and
needle are layers of paper on one another."""
import math

import numpy as np

from ....core import paper_car as PC
from ....core import paper_gauge as PG
from ....core import paper_road as PR
from ....core import shell as S
from ..sets import paper_theatre_parts as P
from . import electric_guitar_geo as GEO

SNIP_CAR = (0.10, 0.002, 0.012)          # scissors at a car's size: snip, wobble, step
SNIP_SMALL = (0.04, 0.001, 0.006)
SWAP_XY = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
BLOCK_R = 0.03                           # the rolled ends of a block of card extruded across the car (the open bonnet)
M = PC.MI


def _flat(y):
    return lambda x, z: np.full(np.shape(x), float(y))


def plate(outline, y0, y1, mat, edge=None, back=None, spacing=0.03, r=None):
    """A card plate in the x-z plane from y0 (its face, looking at -y) to y1."""
    r = 0.35 * (y1 - y0) if r is None else r
    return GEO.slab(outline, _flat(y0), _flat(y1), r=r, n=2, wall=1, spacing=spacing, mat=mat,
                    mat_wall=mat if edge is None else edge, mat_back=mat if back is None else back)


def side_plate(outline_yz, x0, x1, mat, edge=None, back=None, spacing=0.05, r=None):
    """A plate drawn as (y, z) and extruded across x from x0 (its face, looking at -x) to x1."""
    return plate(outline_yz, x0, x1, mat, edge, back, spacing, r).apply(SWAP_XY)


def disc(r, thick, mat, n=40, seed=None):
    a = 2 * np.pi * np.arange(n) / n
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    if seed is not None:
        ring = P.cut(ring, seed, (0.3 * r, 0.004 * r, 0.06 * r))
    return S.rounded_panel(ring, thick, r_edge=0.3 * thick, n=2, r_back=0.3 * thick, mat=mat)


# ------------------------------------------------------------------------------------------------------- the car

def shell(O):
    """The body: everything but the wheels, the steering wheel, the blast and the puffs (the prop's frame)."""
    seed = P.seed_of("paper_car", O["seed"])
    hw = PC.WIDTH / 2
    t = PC.SIDE_T
    side = P.cut(PC.side_profile(O), seed, SNIP_CAR)
    # the open car's bonnet carries the dash: its ends rolled as card (a roll of a third of the car's width would
    # round the dash's top edge down toward the sides, and fold the overhang over the footwell into flaps)
    bonnet_r = BLOCK_R if O["kind"] == "open" else None
    parts = [side_plate(side, hw - t, hw, M["inside"], M["body"], M["body"]),
             side_plate(side, -hw, -hw + t, M["body"], M["body"], M["inside"]),
             side_plate(P.cut(PC.bonnet_profile(O), seed + 1, SNIP_CAR), -hw + t, hw - t, M["body"], r=bonnet_r),
             side_plate(P.cut(PC.deck_profile(), seed + 2, SNIP_CAR), -hw + t, hw - t, M["body"])]
    stripe = P.cut(S.rrect(2.3, 0.05, 0.02), seed + 3, SNIP_SMALL) + np.array([0.0, 0.43])
    parts += [side_plate(stripe, hw, hw + 0.004, M["stripe"]), side_plate(stripe, -hw - 0.004, -hw, M["stripe"])]
    parts.append(S.rounded_box((PC.WIDTH - 2 * t, PC.TAIL_Y - PC.COWL_Y, 0.02),
                               center=(0.0, 0.5 * (PC.TAIL_Y + PC.COWL_Y), PC.Z_FLOOR + 0.01), r=0.006, mat=M["inside"]))
    h = PC.LENGTH / 2
    for y in (-h - 0.03, h + 0.03):
        parts.append(S.rounded_box((PC.WIDTH + 0.06, 0.07, 0.09), center=(0.0, y, 0.30), r=0.03, mat=M["trim"]))
    grille = P.cut(S.rrect(0.46, 0.12, 0.04), seed + 4, SNIP_SMALL) + np.array([0.0, 0.39])
    parts.append(plate(grille, -h - 0.008, -h + 0.002, M["trim"]))
    for k, x in enumerate((-0.40, 0.40)):
        lamp = disc(0.075, 0.03, M["lamp"], seed=seed + 5 + k)
        parts.append(S.place(lamp, (x, -h + 0.10, 0.66), (0.0, -1.0, 0.0)))
    ex = np.array(PC.EXHAUST)                       # an upright stack from the rear deck, its mouth at EXHAUST
    parts.append(S.tube(np.array([(ex[0], ex[1], 0.45), ex]), 0.035, sides=12, mat=M["trim"]))
    for k, (line, x0, x1) in enumerate(PC.bonnet_lines(O)):      # a crease and vents of darker card
        parts.append(side_plate(P.cut(line, seed + 20 + k, SNIP_SMALL), x0, x1, M["dash"]))
    if O["kind"] == "open":
        parts += _cockpit(O, seed)
    else:
        parts += _cabin(seed)
    return S.merge(parts)


def _cockpit(O, seed):
    t = PC.SIDE_T
    s = PC.SEAT
    c = O["cockpit"]
    out = []
    lo, hi = (0.30 if c["dash_y"] <= PC.COWL_Y else c["cowl"] - PC.UNDER + 0.02), c["cowl"] - 0.04
    dash = P.cut(S.rrect(PC.WIDTH - 2 * t - 0.02, hi - lo, 0.05), seed + 10, SNIP_SMALL) + np.array([0.0, 0.5 * (lo + hi)])
    out.append(plate(dash, c["dash_y"] - 0.001, c["dash_y"] + 0.006, M["dash"]))     # its back looks at the driver
    if c["dash_y"] > PC.COWL_Y:      # a dash that reaches back over the footwell: a dashboard of darker card on its top
        z = lambda y: 0.66 + (y + 0.80) / (c["dash_y"] + 0.80) * (c["cowl"] - 0.66)               # noqa: E731
        a, b = np.array([0.0, PC.COWL_Y, z(PC.COWL_Y)]), np.array([0.0, c["dash_y"], c["cowl"]])
        d = b - a
        nrm = np.array([0.0, -d[2], d[1]]) / np.linalg.norm(d)
        board = P.cut(S.rrect(PC.WIDTH - 2 * t - 0.04, np.linalg.norm(d) - 0.01, 0.03), seed + 11, SNIP_SMALL)
        out.append(S.place(S.rounded_panel(board, 0.006, r_edge=0.002, n=2, mat=M["dash"]), 0.5 * (a + b) + 0.001 * nrm,
                           nrm, up=d))
    for sx in (1.0, -1.0):
        x = sx * PC.SEAT_X
        out.append(S.rounded_box((s["w"], s["d"], 0.12), center=(x, s["y"], s["top"] - 0.06), r=0.04, mat=M["seat"]))
        back = S.rounded_box((s["w"], 0.08, s["back_h"]), center=(0.0, 0.0, 0.5 * s["back_h"]), r=0.035, mat=M["seat"])
        out.append(back.rot(rx=-s["recline"]).moved((x, s["back_y"], s["top"] - 0.04)))
    A, C = PC.steer_axis(O)
    end = C - A * ((C[1] - c["dash_y"]) / A[1])
    out.append(S.tube(np.array([C - 0.02 * A, end]), 0.018, sides=10, mat=M["steering"]))
    return out


def _cabin(seed):
    c = PC.CABIN
    hw = PC.WIDTH / 2 - c["inset"]
    out = [side_plate(P.cut(PC.cabin_profile(), seed + 20, SNIP_CAR), -hw, hw, M["body"])]
    win = P.cut(PC.window_profile(), seed + 21, SNIP_SMALL)
    out += [side_plate(win, hw, hw + 0.004, M["glass"]), side_plate(win, -hw - 0.004, -hw, M["glass"])]
    for k, (a, b) in enumerate(((c["front"], c["front"] + 0.26), (c["rear"], c["rear"] - 0.12))):
        p0, p1 = np.array([0.0, a, c["base"]]), np.array([0.0, b, c["top"]])
        mid, d = 0.5 * (p0 + p1), p1 - p0
        n = np.array([0.0, -d[2], d[1]]) * (1 if k == 0 else -1)
        n = n / np.linalg.norm(n)
        pane = S.rounded_panel(P.cut(S.rrect(2 * hw - 0.16, 0.7 * np.linalg.norm(d), 0.04), seed + 22 + k,
                                     SNIP_SMALL), 0.006, r_edge=0.002, n=2, mat=M["glass"])
        out.append(S.place(pane, mid + 0.004 * n, n, up=d))
    return out


def wheels():
    """The four wheels: a tyre disc, a hub disc and a fastener's head, stuck on the sides."""
    w = PC.WHEEL
    out = []
    hw = PC.WIDTH / 2
    for k, (sx, y) in enumerate(((1, -w["y"]), (1, w["y"]), (-1, -w["y"]), (-1, w["y"]))):
        seed = P.seed_of("paper_car_wheel", k)
        n = (float(sx), 0.0, 0.0)
        out.append(S.place(disc(w["r"], w["t"], M["tyre"], seed=seed), (sx * hw, y, w["r"]), n))
        out.append(S.place(disc(w["hub"], 0.012, M["hub"], seed=seed + 1), (sx * (hw + w["t"]), y, w["r"]), n))
        out.append(S.place(disc(0.035, 0.014, M["brad"], n=20), (sx * (hw + w["t"] + 0.012), y, w["r"]), n))
    return S.merge(out)


def steering_wheel(O):
    """The wheel in its own frame: the rim round the origin in the x-y plane (its axis +z), a hub and three spokes."""
    r, tu = O["cockpit"]["wheel_r"], PC.STEER["tube"]
    rim = S.tube(S.torus_path(r, n=40, plane="xy"), tu, sides=10, closed=True, caps=(False, False), mat=M["steering"])
    hub = S.place(disc(0.035, 0.02, M["steering"], n=24), (0.0, 0.0, -0.01), (0.0, 0.0, 1.0))
    spokes = [S.tube(np.array([[0.0, 0.0, 0.0], [r * math.cos(a), r * math.sin(a), 0.0]]), 0.009, sides=8,
                     mat=M["steering"]) for a in np.radians([-90.0, 30.0, 150.0])]
    return S.merge([rim, hub] + spokes)


def honk():
    """The blast in its own frame (x-z plane, looking at -y): a jagged star and a smaller one on it."""
    h = PC.HONK
    outer = P.cut(PC.star(h["points"], h["outer"], h["inner"], seed=3), 7, SNIP_SMALL)
    core = P.cut(PC.star(h["points"] - 3, 0.55 * h["outer"], 0.55 * h["inner"], seed=4), 8, SNIP_SMALL)
    return S.merge([plate(outer, 0.0, 0.006, M["blast"]), plate(core, -0.004, 0.001, M["blast_core"])])


def puff(k):
    return plate(P.cut(PC.cloud(PC.PUFF["size"], seed=11 + k), 30 + k, SNIP_SMALL), 0.0, 0.005, M["smoke"])


# ------------------------------------------------------------------------------------------------------- the gauge

def gauge_face(O):
    """Everything of the gauge but its needle, the pivot at the origin, the face looking at -y."""
    G = PG.MI
    sz = O["size"]
    t = 0.03 * sz
    seed = P.seed_of("paper_gauge")
    snip = (0.12 * sz, 0.002 * sz, 0.03 * sz)
    parts = [plate(P.cut(PG.face(O), seed, snip), 0.0, t, G["face"], spacing=0.1 * sz)]
    outer, hole = PG.ring(O)
    parts.append(P.holed_slab(P.cut(outer, seed + 1, snip), [P.cut(hole, seed + 2, snip, hole=True)], _flat(-0.5 * t),
                              _flat(0.3 * t), 0.15 * t, 0.1 * sz, G["rim"]))
    parts.append(plate(PG.zone(O), -0.25 * t, 0.05 * t, G["zone"], spacing=0.05 * sz, r=0.05 * t))
    parts += [plate(b, -0.3 * t, 0.05 * t, G["tick"], spacing=0.05 * sz, r=0.05 * t) for b in PG.ticks(O)]
    body, window, hose = PG.pump(O)
    parts.append(P.holed_slab(body, [window], _flat(-0.3 * t), _flat(0.05 * t), 0.05 * t, 0.05 * sz, G["picture"]))
    parts.append(plate(hose, -0.3 * t, 0.05 * t, G["picture"], spacing=0.05 * sz, r=0.05 * t))
    (px, pz), pr = PG.pin(O)
    pin = S.lathe(np.array([(0.0, 0.0), (pr, 0.0), (pr, 0.9 * t), (0.6 * pr, 1.2 * t), (0.0, 1.2 * t)]), seg=16,
                  mat=G["pin"]).rot(rx=90.0)
    parts.append(pin.moved((px, -0.1 * t, pz)))
    return S.merge(parts)


def gauge_needle(O):
    """The needle pointing straight up from the pivot (its object turns about y), with the fastener's head on it."""
    G = PG.MI
    sz = O["size"]
    t = 0.03 * sz
    nd = plate(PG.needle_outline(O), -2.0 * t, -1.4 * t, G["needle"], spacing=0.05 * sz, r=0.1 * t)
    head = S.lathe(np.array([(0.0, 0.0), (0.07 * sz, 0.0), (0.06 * sz, 0.4 * t), (0.0, 0.7 * t)]), seg=20,
                   mat=G["brad"]).rot(rx=90.0).moved((0.0, -2.0 * t, 0.0))
    return S.merge([nd, head])


# ------------------------------------------------------------------------------------------------------- the road

ROAD_MATS = tuple(PR.ROLES) + tuple(PC.MATS)          # the road's own, then a car's (its body takes a paint per car)
ROAD_MI = {k: i for i, k in enumerate(ROAD_MATS)}


def road(O):
    hw, L = PR.half_width(O), O["end"] - O["start"]
    mid = 0.5 * (O["end"] + O["start"])
    parts = [S.rounded_box((2 * hw, L, 0.012), center=(0.0, mid, 0.006), r=0.004, mat=ROAD_MI["road"])]
    for sx in (-1.0, 1.0):
        parts.append(S.rounded_box((0.10, L, 0.05), center=(sx * (hw + 0.05), mid, 0.025), r=0.012, mat=ROAD_MI["kerb"]))
        parts.append(S.rounded_box((O["verge"], L, 0.01), center=(sx * (hw + 0.1 + 0.5 * O["verge"]), mid, 0.005),
                                   r=0.004, mat=ROAD_MI["grass"]))
    for x, y0, y1 in PR.dashes(O):
        parts.append(S.rounded_box((0.09, y1 - y0, 0.004), center=(x, 0.5 * (y0 + y1), 0.013), r=0.0015,
                                   mat=ROAD_MI["line"]))
    return S.merge(parts)


def horizon(O, seed):
    W, H, y = O["width"], O["horizon"], O["end"]
    snip = (0.6, 0.01, 0.08)
    tall = O["sky_top"] + 0.5                         # from half a metre under the floor to its top edge
    sky = plate(P.cut(S.rrect(W, tall, 0.2) + [0.0, 0.5 * tall - 0.5], seed, snip), y + 1.5, y + 1.53, ROAD_MI["sky"],
                   spacing=0.5)
    back = plate(P.cut(PR.hills(W, 0.32 * H, seed + 1), seed + 2, snip), y + 0.6, y + 0.63, ROAD_MI["hill_back"],
                    spacing=0.5)
    front = plate(P.cut(PR.hills(W, 0.18 * H, seed + 3, bumps=7), seed + 4, snip), y, y + 0.03, ROAD_MI["hill_front"],
                     spacing=0.5)
    return S.merge([sky, back, front])


def backcloth(O, seed):
    W, H, y = O["width"], O["horizon"], O["end"]
    return plate(S.rrect(0.98 * W, 0.9 * H, 0.05) + [0.0, 0.45 * H - 0.4], y + 1.0, y + 1.02, ROAD_MI["backcloth"],
                    spacing=0.5)


def scenery(O, seed):
    snip = (0.12, 0.003, 0.02)
    parts = []
    for k, (kind, x, y, s) in enumerate(PR.scenery(O)):
        sd = seed + 100 + 3 * k
        if kind == "tree":
            crown, trunk = PR.tree(s)
            parts.append(plate(P.cut(trunk, sd, snip), 0.006, 0.02, ROAD_MI["trunk"], spacing=0.2).moved((x, y, 0.0)))
            parts.append(plate(P.cut(crown, sd + 1, snip), -0.01, 0.006, ROAD_MI["tree"], spacing=0.2)
                         .moved((x, y, 0.0)))
        elif kind == "pole":
            parts.append(plate(P.cut(PR.pole(s), sd, snip), 0.0, 0.02, ROAD_MI["pole"], spacing=0.2).moved((x, y, 0.0)))
        else:
            parts.append(plate(P.cut(PR.bush(s), sd, snip), 0.0, 0.02, ROAD_MI["bush"], spacing=0.2).moved((x, y, 0.0)))
        # the stick it stands on, behind it
        parts.append(S.rounded_box((0.025, 0.025, 0.5), center=(x, y + 0.04, 0.25), r=0.006, mat=ROAD_MI["stick"]))
    return S.merge(parts)


def queue(O):
    """Every car of the queue (paper_car's saloon on its wheels) at its place, one mesh; a car's body takes a paint
    of PR.PAINTS in turn."""
    if not O["cars"]:
        return None
    base = S.merge([shell(PC.options({"kind": "saloon"})), wheels()])
    remap = np.array([ROAD_MI[m] if m != "body" else -1 for m in PC.MATS])
    out = []
    for k, (x, y) in enumerate(O["cars"]):
        m = base.moved((x, y, 0.0))
        paint = ROAD_MI[PR.PAINTS[(k * 3 + O["seed"]) % len(PR.PAINTS)]]
        for arr in (m.Qm, m.Tm):
            r = remap[arr]
            arr[:] = np.where(r < 0, paint, r)
        out.append(m)
    return S.merge(out)
