"""The paper theatre café's stage and house (`[[set]] kind = "paper_theatre"`, key `cafe.stage`; docs/design.md: Sets),
numpy only: the option, the drawing of every piece, where everything stands, how the crowd and the paper stars move,
and what it adds to the card. paper_theatre_cafe hands a café with `stage` over to `scene_of` and `motion` here; a café
without it never comes here and is built as it always was.

The café grown into a café with a stage and a house (the set's frame as the theatre's: the performer stands at the
origin facing -Y on the stage floor, whose top is z = 0; the house is in front of the proscenium, toward -Y):

  * the stage: the theatre's floor on a riser, its front and sides the proscenium's card down to the house's floor
    (HOUSE_Z); a spike mark of tape on the floor where the mic stands (`mic`, before her to her right); the café's
    back wall plain over its dado, with a round rose window in it centred behind her head as a camera close in front
    of her face sees it (ROSE: a disc of black card in the look's ink, `tracery`, its openings cut out round a cross
    that is its mullion; tissue panes behind them, `pane` and `pane2`, dark at night, all one object
    `<name>_panes` so a key or a mask takes them and footage shows through), bunting across the wall's top, the
    potted plant, one pendant lamp near the middle (STAGE_LAMP);
  * the paper sky over the stage: the café's border, plum night paper here, plain (no pencil, no small rips, so a key
    takes it whole), its old taped rip (the patch over the café's hole, `cafe.hole` and `cafe.slap` as before) over
    her and a little left of centre seen from the house (STAGE_HOLE), the rip's tape an object and a material of
    its own (`<name>_patch_tape`, `rip_tape`); paper stars hung from it on threads round her, outside the keep-out of
    her strings (STARS), jerked ON each of `stars`: a jump up their threads, a kick on the swing, a twist, settling;
  * the house: its floor (HOUSE_Z), four small tables with two chairs each facing the stage (TABLES, CHAIRS: the
    café's chair and a table of its paper, `house`, `house2`), a clearing round the table of the one whole figure
    (`table`: that table and its chair are props, library:paper_cafe_table and library:paper_cafe_chair); on the
    chairs a crowd of flat cut-out people on lolly sticks (`stick`) through slits in the seats: plain paper patrons
    (a body, a head on a hinge at the neck, eight hair styles, `crowd` .. `crowd_pop`) and cards that show a picture
    front and back (`cards`: two pictures with the figure cut out and her seat on the bottom edge, and their scale and
    her axis from a json; the card is cut round the front's figure and the back's mirrored, a white rim round them),
    each bobbing on the set's steps a little out of step (`bob`), each patron tipping its head up and
    each card leaning back ON `look_up`;
  * the room's street wall behind the house, facing the stage (STREET_Y): a shop window onto a low paper skyline and
    the night (`street_city`), a door with a porthole, the chalkboard, the shelf of cups, two pendant lamps hung in
    front of it from a batten of their own.

Every piece is a paper of its family (FAMILIES: the stage's wall, the sky, the house, the crowd, the street wall), a
family's papers within a key's reach of each other and apart from the others', so a colour key takes one family and
leaves the rest. What moves is held on the set's `step` grid; what lands on a moment is there on the step held on its
frame (paper_theatre_pond.land)."""
import functools
import math
from collections import namedtuple

import numpy as np

from . import paper_cafe as CF
from . import paper_theatre as PT
from . import paper_theatre_pond as PP

# --- where everything stands (the set's frame, metres)
HOUSE_Z = -0.35                 # the house's floor: the stage is a riser this high
HOUSE_T = 0.03                  # its card
HOUSE_X = 2.6                   # the house's half width: its floor and the street wall
STREET_Y = -5.2                 # the street wall's face, looking into the room toward the stage
STREET_TOP = 3.6                # its height over the house's floor
SHOP = (-1.5, 0.3, 0.62, 2.0)   # its shop window (x0, x1, sill, top) in the wall's own frame (x seen from the stage)
DOOR = (0.78, 1.44, 2.08)       # its door: x0, x1, top
CITY_BACK = 0.55                # the skyline's flat stands this far behind the street wall
ROSE = (1.34, 0.5)              # the rose window's middle height on the wall and its radius: behind her head as a
#                                 camera at her eyes 1.3 m in front of her sees it, a halo round her head and ears
ROSE_RING = 0.035               # the tracery's rim of card round the openings
ROSE_BAR = 0.026                # half the width of the cross's arms
STAGE_HOLE = (-0.2, 0.15)       # the old rip over the stage (x, y): over her, a little left of centre from the house
STAGE_LAMP = (-0.3, 0.72, 0.6, "shade")   # x, y, thread length, the shade's role: near the middle, behind her
MIC = (-0.36, -0.3)             # where the mic stands: before her, to her right
STARS = (("star1", -0.62, -0.72, 2.45, 0.1), ("star2", 0.7, -0.66, 2.2, 0.085), ("star3", -0.78, 0.66, 2.45, 0.08),
         ("star4", 0.6, 0.78, 2.3, 0.09), ("star5", 0.3, 0.84, 2.5, 0.07), ("star6", -1.05, 0.2, 2.7, 0.075))
#                                 name, x, y, the thread's end z, the star's radius: outside her strings' keep-out,
#                                 inside the opening seen from the house, none behind her face seen from close in front
TABLES = ((-0.95, -1.75), (1.32, -1.95), (-0.62, -3.25), (1.2, -3.45))
CHAIRS = ((-0.24, -0.42), (0.24, -0.44))    # a table's chairs from its middle, facing the stage
TABLE_R = 0.2                   # a house table's top
CLEAR = 0.7                     # no table or seat nearer the whole figure's table than this
CARD_SEATS = (5, 6, 1, 2, 0, 3, 4, 7)   # the seats the picture cards take, in order: beside her, then the front
SEAT_UP = 0.004                 # a figure's seat line over the chair's seat
NECK = 0.46                     # a patron's neck (the head's hinge) over the seat line, at scale 1
CARD_RIM = 0.006               # the white card left round a picture's figure when it is cut out
STICK = (0.018, 0.0025, 0.24, 0.04)     # a lolly stick: its width, thickness, how far up the card's back, how far down
#                                         into its slit in the floor
STREET_LAMPS = ((-0.95, 0.55, "shade"), (0.95, 0.65, "shade2"))   # x, thread length, the shade's role
LAMP_Y = STREET_Y + 0.45        # their batten's y and height
LAMP_BATTEN = HOUSE_Z + 3.3
LOOK = (34.0, 6.0, 13.0, 0.12, 0.12)    # degrees a patron's head tips back, a patron leans back, a card leans back;
#                                         s the tip takes; up to how many s a figure is after the first
SHAKE = (7.0, 0.025, 25.0, 1.4)         # a star's kick (degrees of swing), its jump up the thread (m), its twist
#                                         (degrees), s it takes to settle
HAIRS = ("bob", "buns", "cat", "bunny", "beret", "pigtails", "tophat", "long")
FAMILIES = {"stage_wall": ("wall", "wall_low"), "sky": ("sky", "flap", "street_night"),
            "house": ("house_floor", "house", "house2", "stick"),
            "crowd": ("crowd", "crowd2", "crowd_face", "crowd_ink", "crowd_pop"),
            "street": ("street", "street_low", "street_trim")}

STAGE = {"table": (0.35, -2.4), "cards": (), "card_height": 0.8, "bob": True, "look_up": None, "stars": None,
         "mic": MIC}
BOB = {"every": 0.5, "at": 0.0, "height": 0.022, "spread": 0.06}

Figure = namedtuple("Figure", "name kind at part head neck picture height offset lift delay")
# a figure of the crowd: kind "patron" (part its body and stick, head its head on the hinge `neck` in the body's frame)
# or "card" (part its stick: the card is cut in Blender from `picture`, (front, back, info) paths, `height` m tall when
# no info gives its scale), `at` its seat line's middle (its object's origin; the object turned to face the stage), the
# bob's offset (s) and height factor, the look-up's delay (s)
Stage = namedtuple("Stage", "figures tables hole mic table")

LYING = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))    # a plate lying flat, its face up
R180 = ((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0))


def _err(msg):
    return PT.TheatreError(f"paper_theatre: {msg}")


def _xy(v, what):
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        raise _err(f"{what} = {v!r}: [x, y]")
    return tuple(PT._number(c, what) for c in v)


CARD_KEYS = ("front", "back", "info", "seat")


def _card(c):
    """A card of `cards` as (front, back, info, seat, strict): a stem S gives S_front.png, S_back.png and S.json, used
    if it is there (not strict); a table gives its own, and an `info` it names must be there (strict)."""
    if isinstance(c, str) and c.strip():
        s = c.strip()
        return (f"{s}_front.png", f"{s}_back.png", f"{s}.json", None, False)
    if not isinstance(c, dict):
        raise _err(f"cafe.stage.cards: {c!r}: a path stem or a table {{front, back, info, seat}}")
    bad = sorted(set(c) - set(CARD_KEYS))
    if bad:
        raise _err(f"cafe.stage.cards: unknown keys {bad} (known: {list(CARD_KEYS)})")
    paths = [c.get(k) for k in ("front", "back", "info")]
    if not all(isinstance(p, str) and p.strip() for p in paths[:2]) or \
            not (paths[2] is None or isinstance(paths[2], str) and paths[2].strip()):
        raise _err(f"cafe.stage.cards: {c!r}: `front` and `back` (and `info`) are paths")
    seat = c.get("seat")
    if seat is not None and (isinstance(seat, bool) or not isinstance(seat, int) or not 0 <= seat < len(CARD_SEATS)):
        raise _err(f"cafe.stage.cards: seat = {seat!r}: one of the house's seats, 0 .. {len(CARD_SEATS) - 1}")
    return (paths[0].strip(), paths[1].strip(), None if paths[2] is None else paths[2].strip(), seat, True)


def check(v):
    """`cafe.stage`: true or a table {table, cards, card_height, bob, look_up, stars, mic} (None or false: no stage).
    table: [x, y] of the whole figure's table (a prop); cards: a card each, a path stem S (S_front.png, S_back.png and,
    if it is there, S.json) or a table {front, back, info, seat} (info: a json with `metres_per_px` and `axis_column`;
    seat: which of the house's seats, else they fill CARD_SEATS in order); card_height: m from a card's bottom edge to
    its top when no info gives its scale; bob: true, false or {every, at, height, spread}; look_up: a clip second or
    [[up, down], ...] (down may be past the clip); stars: clip seconds the paper stars are jerked ON; mic: [x, y]."""
    if v is None or v is False:
        return None
    if v is True:
        v = {}
    if not isinstance(v, dict):
        raise _err(f"cafe.stage = {v!r}: true or a table of {sorted(STAGE)}")
    bad = sorted(set(v) - set(STAGE))
    if bad:
        raise _err(f"cafe.stage: unknown keys {bad} (known: {sorted(STAGE)})")
    o = dict(STAGE, **v)
    o["table"] = _xy(o["table"], "cafe.stage.table")
    o["mic"] = _xy(o["mic"], "cafe.stage.mic")
    cards = o["cards"]
    if isinstance(cards, (str, dict)) or not isinstance(cards, (list, tuple)):
        raise _err(f"cafe.stage.cards = {cards!r}: a list of path stems or tables {{front, back, info, seat}}")
    o["cards"] = tuple(_card(c) for c in cards)
    if len(o["cards"]) > len(CARD_SEATS):
        raise _err(f"cafe.stage.cards: {len(o['cards'])} cards, the house has {len(CARD_SEATS)} seats")
    seats_ = [c[3] for c in o["cards"] if c[3] is not None]
    if len(set(seats_)) < len(seats_):
        raise _err(f"cafe.stage.cards: two cards on one seat ({sorted(seats_)})")
    o["card_height"] = PT._number(o["card_height"], "cafe.stage.card_height", 0.3, 1.5)
    b = o["bob"]
    if b is True:
        b = {}
    if b is None or b is False:
        o["bob"] = None
    elif isinstance(b, dict):
        bad = sorted(set(b) - set(BOB))
        if bad:
            raise _err(f"cafe.stage.bob: unknown keys {bad} (known: {sorted(BOB)})")
        b = dict(BOB, **b)
        o["bob"] = {"every": PT._number(b["every"], "cafe.stage.bob.every", 0.1, 10.0),
                    "at": PT._number(b["at"], "cafe.stage.bob.at"),
                    "height": PT._number(b["height"], "cafe.stage.bob.height", 0.0, 0.1),
                    "spread": PT._number(b["spread"], "cafe.stage.bob.spread", 0.0, 1.0)}
    else:
        raise _err(f"cafe.stage.bob = {b!r}: true, false or a table of {sorted(BOB)}")
    lu = o["look_up"]
    if lu is not None:
        if isinstance(lu, (int, float)) and not isinstance(lu, bool):
            lu = [[lu, math.inf]]
        if not isinstance(lu, (list, tuple)) or not lu or \
                not all(isinstance(w, (list, tuple)) and len(w) == 2 for w in lu):
            raise _err(f"cafe.stage.look_up = {o['look_up']!r}: a clip second or [[up, down], ...]")
        ws = [(PT._number(a, "cafe.stage.look_up"), math.inf if b == math.inf else PT._number(b, "cafe.stage.look_up"))
              for a, b in lu]
        if any(b <= a for a, b in ws) or any(c[0] <= p[1] for p, c in zip(ws, ws[1:])):
            raise _err(f"cafe.stage.look_up = {o['look_up']!r}: each window's down after its up, the windows rising")
        o["look_up"] = tuple(ws)
    st = o["stars"]
    if st is not None:
        if isinstance(st, (int, float)) and not isinstance(st, bool):
            st = [st]
        if not isinstance(st, (list, tuple)):
            raise _err(f"cafe.stage.stars = {st!r}: clip seconds")
        o["stars"] = tuple(sorted(PT._number(x, "cafe.stage.stars") for x in st))
    return o


def layout_key(stage):
    """What of `cafe.stage` the layout depends on (hashable, for the cache), or None without a stage."""
    if stage is None:
        return None
    return (stage["table"], stage["mic"], stage["cards"], stage["card_height"])


# ===================================================================================================================
# drawings (each in its own frame, metres)
# ===================================================================================================================
def _flat(role, field, lo, hi, px, y, thick=PT.PAPER * 0.6, cut=PT.SNIP_FINE, step=0.004, frame=None):
    return PT._plate(role, PT.drawn(field, lo, hi, px, step), y, thick, cut, frame=frame)


def rose_openings():
    """The rose window's openings about its middle (x, z): [(pane role, field, (lo, hi))]: the oculus in four quarters
    round the cross, eight petals between the cross's arms (straight along the arms, so the cross reads), four roundels
    out between the petals."""
    R, b = ROSE[1], ROSE_BAR
    out = []
    r0 = 0.2 * R
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            q = PT.box(min(sx * b, sx * (r0 + 0.01)), min(sz * b, sz * (r0 + 0.01)),
                       max(sx * b, sx * (r0 + 0.01)), max(sz * b, sz * (r0 + 0.01)))
            out.append(("pane", PT.inter(PT.disc(0.0, 0.0, r0), q), ((-r0, -r0), (r0, r0))))
    inner = R - 0.045
    for k in range(8):
        a = math.radians(22.5 + 45.0 * k)
        cx, cz = 0.6 * R * math.cos(a), 0.6 * R * math.sin(a)
        sx, sz = math.copysign(1.0, cx), math.copysign(1.0, cz)
        q = PT.box(min(sx * b, sx * R), min(sz * b, sz * R), max(sx * b, sx * R), max(sz * b, sz * R))
        petal = PT.inter(PT.oval(cx, cz, 0.27 * R, 0.15 * R, math.degrees(a)), q, PT.disc(0.0, 0.0, inner))
        out.append(("pane" if k % 2 else "pane2", petal, ((cx - 0.3 * R, cz - 0.3 * R), (cx + 0.3 * R, cz + 0.3 * R))))
    for k in range(4):
        a = math.radians(45.0 + 90.0 * k)
        cx, cz = 0.875 * R * math.cos(a), 0.875 * R * math.sin(a)
        box = ((cx - 0.08 * R, cz - 0.08 * R), (cx + 0.08 * R, cz + 0.08 * R))
        out.append(("pane2", PT.disc(cx, cz, 0.07 * R), box))
    return out


@functools.lru_cache(maxsize=2)
def rose_parts():
    """The rose window on the café's wall: its tracery (a disc of card, the openings cut out of it, its face 9 mm in
    front of the wall) and its panes (tissue a hair behind the tracery, each opening's own grown 12 mm under it, in
    front of the wall's face). (tracery Part, panes Part)."""
    from . import paper_theatre_cafe as PC
    zc, R = ROSE
    y = PC.WALL_Y
    holes, panes = [], []
    for role, f, (lo, hi) in rose_openings():
        P = PT.drawn(f, lo, hi, 0.0015, 0.003)
        holes.append(P + (0.0, zc))
        G = PT.drawn(PT.grow(f, 0.012), (lo[0] - 0.02, lo[1] - 0.02), (hi[0] + 0.02, hi[1] + 0.02), 0.002, 0.005)
        panes.append(PT._plate(role, G + (0.0, zc), y - 0.004, 0.0012, None))
    a = np.linspace(0.0, 2.0 * math.pi, 240, endpoint=False)
    disc = np.stack([(R + ROSE_RING) * np.cos(a), zc + (R + ROSE_RING) * np.sin(a)], 1)
    tracery = PT._plate("tracery", disc, y - 0.009, 0.004, PT.SNIP, holes=tuple(holes))._replace(spacing=0.01)
    return PT.Part("rose", [tracery], [], [], {}), PT.Part("panes", panes, [], [], {})


def _hair(kind, r):
    """A patron's hair (and hat) as one field about the head's frame (the neck's hinge at the origin, the head's middle
    at (0, 0.125)), and the face's fringe line (the face shows below it)."""
    c = 0.125
    head = PT.disc(0.0, c, r + 0.012)
    if kind == "bob":
        return PT.union(PT.disc(0.0, c + 0.004, r + 0.022), PT.box(-r - 0.022, 0.035, r + 0.022, c)), c + 0.035
    if kind == "buns":
        return PT.union(head, PT.disc(-0.085, c + 0.1, 0.048), PT.disc(0.085, c + 0.1, 0.048)), c + 0.04
    if kind == "cat":
        ears = [PT.shape(np.array([[s * 0.118, c + 0.035], [s * 0.03, c + 0.098], [s * 0.1, c + 0.18]]))
                for s in (-1.0, 1.0)]
        return PT.union(head, *ears), c + 0.04
    if kind == "bunny":
        return PT.union(head, PT.oval(-0.045, c + 0.2, 0.03, 0.105, -8.0), PT.oval(0.045, c + 0.2, 0.03, 0.105, 8.0)), \
            c + 0.04
    if kind == "beret":
        return PT.union(head, PT.oval(0.015, c + 0.1, 0.13, 0.042, -8.0)), c + 0.03
    if kind == "pigtails":
        return PT.union(head, PT.oval(-0.14, c - 0.055, 0.042, 0.085, 15.0),
                        PT.oval(0.14, c - 0.055, 0.042, 0.085, -15.0)), c + 0.04
    if kind == "tophat":
        return PT.union(head, PT.box(-0.075, c + 0.075, 0.075, c + 0.235), PT.box(-0.125, c + 0.075, 0.125, c + 0.1)), \
            c + 0.05
    long = PT.union(PT.disc(0.0, c, r + 0.02), PT.box(-0.13, -0.11, 0.13, c), PT.oval(0.0, -0.11, 0.13, 0.03))
    return long, c + 0.035


def patron_parts(name, kind, scale, swap, rng):
    """A plain paper patron, seated, facing -y in its own frame (the seat line's middle at the origin): (body Part:
    its body, hands and bow and its lolly stick behind; head Part: hair, face, eyes, mouth, cheeks, hat; the neck's
    hinge in the body's frame). One family of papers: body and hair `crowd` / `crowd2` (swapped on every other
    patron), the face and hands `crowd_face`, eyes and mouth `crowd_ink`, cheeks, bows and hats `crowd_pop`."""
    s = float(scale)
    body_role, hair_role = ("crowd2", "crowd") if swap else ("crowd", "crowd2")
    w = 0.175
    body = PT.union(PT.shape(np.array([[-0.15, 0.0], [0.15, 0.0], [w, 0.33], [-w, 0.33]])),
                    PT.oval(0.0, 0.33, w + 0.006, 0.07), PT.box(-0.032, 0.3, 0.032, NECK + 0.03),
                    PT.oval(-(w - 0.012), 0.19, 0.045, 0.15, 6.0), PT.oval(w - 0.012, 0.19, 0.045, 0.15, -6.0))
    lo, hi = (-0.26, -0.02), (0.26, NECK + 0.06)
    sc = lambda P: P * s       # noqa: E731
    plates = [PT._plate(body_role, sc(PT.drawn(body, lo, hi, 0.004, 0.006)), 0.0, 0.003, PT.SNIP)]
    y1 = -0.0006 - PT.PAPER * 0.6
    for sx in (-1.0, 1.0):                                 # mittens in the lap
        f = PT.oval(sx * 0.075, 0.075, 0.042, 0.03, sx * 10.0)
        plates.append(PT._plate("crowd_face", sc(PT.drawn(f, (sx * 0.075 - 0.06, 0.03), (sx * 0.075 + 0.06, 0.12),
                                                           0.0015, 0.003)), y1, PT.PAPER * 0.6, PT.SNIP_FINE))
    if kind in ("bob", "buns", "pigtails", "long"):        # a bow at the collar
        z = 0.385
        bow = PT.union(PT.shape(np.array([[0.0, z], [-0.062, z + 0.032], [-0.062, z - 0.032]])),
                       PT.shape(np.array([[0.0, z], [0.062, z - 0.032], [0.062, z + 0.032]])), PT.disc(0.0, z, 0.014))
        plates.append(PT._plate("crowd_pop", sc(PT.drawn(bow, (-0.08, z - 0.05), (0.08, z + 0.05), 0.0015, 0.003)), y1,
                                PT.PAPER * 0.6, PT.SNIP_FINE))
    plates.append(_stick())                               # the stick, glued on behind, down through the seat's slit
    head_plates = []
    r = 0.11
    hair, fringe = _hair(kind, r)
    hlo, hhi = (-0.2, -0.16), (0.2, 0.42)
    head_plates.append(PT._plate(hair_role, sc(PT.drawn(hair, hlo, hhi, 0.003, 0.005)), 0.0, 0.003, PT.SNIP))
    face = PT.inter(PT.disc(0.0, 0.12, r - 0.008), PT.below(fringe))
    yf = -0.0006 - PT.PAPER * 0.6
    head_plates.append(PT._plate("crowd_face", sc(PT.drawn(face, (-0.13, -0.01), (0.13, 0.25), 0.002, 0.004)), yf,
                                 PT.PAPER * 0.6, PT.SNIP_FINE))
    yi = yf - 0.0006 - 0.0016
    happy = kind in ("cat", "bunny")
    for sx in (-1.0, 1.0):
        x = sx * 0.038
        if happy:                                          # closed, smiling eyes
            f = PT.inter(PT.minus(PT.disc(x, 0.098, 0.021), PT.disc(x, 0.091, 0.021)), PT.above(0.103))
        else:
            f = PT.oval(x, 0.108, 0.0105, 0.016)
        head_plates.append(PT._plate("crowd_ink", sc(PT.drawn(f, (x - 0.03, 0.07), (x + 0.03, 0.14), 0.0008, 0.0015)),
                                     yi, 0.0016, None))
        f = PT.oval(sx * 0.066, 0.076, 0.018, 0.011)
        head_plates.append(PT._plate("crowd_pop", sc(PT.drawn(f, (sx * 0.066 - 0.03, 0.05), (sx * 0.066 + 0.03, 0.1),
                                                              0.001, 0.002)), yi, 0.0016, None))
    mouth = PT.inter(PT.minus(PT.disc(0.0, 0.082, 0.02), PT.disc(0.0, 0.089, 0.02)), PT.below(0.076))
    head_plates.append(PT._plate("crowd_ink", sc(PT.drawn(mouth, (-0.03, 0.05), (0.03, 0.09), 0.0008, 0.0015)), yi,
                                 0.0016, None))
    if kind == "beret":                                   # the beret and its stalk in the pop paper, over the hair
        f = PT.union(PT.oval(0.015, 0.225, 0.13, 0.042, -8.0), PT.disc(0.03, 0.272, 0.013))
        head_plates.append(PT._plate("crowd_pop", sc(PT.drawn(f, (-0.13, 0.17), (0.16, 0.3), 0.002, 0.004)), yf,
                                     PT.PAPER * 0.6, PT.SNIP_FINE))
    if kind == "tophat":                                  # its band
        f = PT.box(-0.075, 0.226, 0.075, 0.252)
        head_plates.append(PT._plate("crowd_pop", sc(PT.drawn(f, (-0.09, 0.21), (0.09, 0.27), 0.002, 0.004)), yf,
                                     PT.PAPER * 0.6, PT.SNIP_FINE))
    neck = (0.0, -0.0062, NECK * s)
    return (PT.Part(name, plates, [], [], {}), PT.Part(name + "_head", head_plates, [], [], {}), neck)


def _stick():
    """A lolly stick glued on behind a figure's card (its seat line at z = 0), its round ends from up the card's back
    down through the seat's slit into the floor's (STICK)."""
    sw, st, up, down = STICK
    r, zb = 0.5 * sw, -(CF.SEAT_Z + SEAT_UP + down)
    a, b = np.linspace(math.pi, 2.0 * math.pi, 9), np.linspace(0.0, math.pi, 9)
    P = np.vstack([np.stack([r * np.cos(a), zb + r + r * np.sin(a)], 1),
                   np.stack([r * np.cos(b), up - r + r * np.sin(b)], 1)])
    return PT._plate("stick", PT.ccw(PT.densify(P, 0.03)), 0.0033, st, None)


def stick_part(name):
    """A picture card's lolly stick (its card is cut in Blender): the stick alone in the card's frame."""
    return PT.Part(name, [_stick()], [], [], {})


def alpha_box(alpha):
    """(c0, c1, r0, r1): the columns and rows of a picture's figure (its alpha over a half), row 0 its top."""
    on = np.asarray(alpha, float) > 0.5
    rows, cols = np.flatnonzero(on.any(1)), np.flatnonzero(on.any(0))
    if not len(rows):
        raise _err("cafe.stage.cards: a picture has no figure in it (its alpha is clear everywhere)")
    return int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1


def card_scale(alpha, height):
    """(metres a pixel, her axis's column) of a picture that comes without a json: `height` m from its bottom edge
    (her seat) to its figure's top, her axis the middle of its figure's columns."""
    c0, c1, r0, _r1 = alpha_box(alpha)
    return height / (np.shape(alpha)[0] - r0), 0.5 * (c0 + c1)


def _grow(m, k):
    """The mask m grown by k pixels all round (an octagon: steps across and diagonal in turn), nothing wrapping."""
    m = np.asarray(m, bool).copy()
    for i in range(k):
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        if i % 2:
            n[1:, 1:] |= m[:-1, :-1]
            n[1:, :-1] |= m[:-1, 1:]
            n[:-1, 1:] |= m[1:, :-1]
            n[:-1, :-1] |= m[1:, 1:]
        m = n
    return m


def card_outline(front, back, mpp, axis, rim=CARD_RIM, px=0.004):
    """A picture card's outline (n, 2) in metres, counter-clockwise, x = 0 on her axis and z = 0 on the bottom edge (her
    seat): round the front picture's figure and the back's mirrored (`front`, `back` their alphas (h, w), row 0 the
    top, of one size; `mpp` metres a pixel, `axis` the column of her vertical axis), grown by `rim` of white card all
    round but along the bottom edge."""
    F, B = np.asarray(front, float), np.asarray(back, float)
    if F.shape != B.shape:
        raise _err(f"cafe.stage.cards: the front picture is {F.shape[1]} x {F.shape[0]} px, the back "
                   f"{B.shape[1]} x {B.shape[0]}: they are cut as one card")
    h, w = F.shape
    k = int(math.ceil(rim / mpp))
    m = _grow(np.pad((F > 0.5) | (B[:, ::-1] > 0.5), k), k)
    m[h + k:] = False                                      # nothing under her seat
    xs = np.arange(-(axis + k) * mpp - 3 * px, (w + k - axis) * mpp + 3 * px, px)
    zs = np.arange(-3 * px, (h + k) * mpp + 3 * px, px)
    X, Z = np.meshgrid(xs, zs)
    G = _bilinear(m.astype(float), h + k - Z / mpp - 0.5, axis + k + X / mpp - 0.5) - 0.5
    loops = PT.contours(G, xs, zs)
    if not loops:
        raise _err("cafe.stage.cards: a picture's figure came out empty")
    return PT.resample(PT.ccw(max(loops, key=lambda L: abs(PT.polygon_area(L)))), 0.006)


def _bilinear(A, row, col):
    """A (h, w) sampled at fractional (row, col), 0 outside."""
    h, w = A.shape
    P = np.pad(A, 1)
    r, c = np.clip(row + 1.0, 0.0, h + 0.999), np.clip(col + 1.0, 0.0, w + 0.999)
    i, j = np.floor(r).astype(int), np.floor(c).astype(int)
    fr, fc = r - i, c - j
    i1, j1 = np.minimum(i + 1, h + 1), np.minimum(j + 1, w + 1)
    return (P[i, j] * (1 - fr) * (1 - fc) + P[i1, j] * fr * (1 - fc) + P[i, j1] * (1 - fr) * fc + P[i1, j1] * fr * fc)


def card_uv(V, mpp, axis, shape, back=False):
    """uv (n, 2) of a card's points V (n, 3) in its frame (x across from her axis, z up from the bottom edge) on its
    picture of `shape` (h, w); the back's picture flipped left to right (seen from behind, as it was drawn)."""
    h, w = shape
    V = np.asarray(V, float)
    u = np.clip((axis + V[:, 0] / mpp) / w, 0.0, 1.0)
    return np.stack([1.0 - u if back else u, np.clip(V[:, 2] / (mpp * h), 0.0, 1.0)], 1)


def on_card(rgba, paper):
    """A picture printed on white card: its colours laid over `paper` (display-space RGB, the card's) by its alpha,
    opaque, so the card's rim round the figure is the card's own paper."""
    P = np.asarray(rgba, float)
    a = P[..., 3:4]
    out = np.ones(P.shape)
    out[..., :3] = P[..., :3] * a + np.asarray(paper, float)[:3] * (1.0 - a)
    return out


# ===================================================================================================================
# the layout
# ===================================================================================================================
def _panel(a, b, z0, z1, outward, role, y=-0.002, thick=0.012):
    """A panel of card standing on the segment a..b (x, y) from z0 to z1, its face toward `outward` (a plate's frame
    that is a proper turn)."""
    a, b, o = (np.asarray(v, float) for v in (a, b, outward))
    if (b - a)[0] * -o[1] - (b - a)[1] * -o[0] < 0.0:
        a, b = b, a
    e = (b - a) / np.linalg.norm(b - a)
    R = ((e[0], -o[0], 0.0), (e[1], -o[1], 0.0), (0.0, 0.0, 1.0))
    L = float(np.linalg.norm(b - a))
    P = PT.densify(np.array([[0.0, z0], [L, z0], [L, z1], [0.0, z1]]), 0.2)
    return PT._plate(role, P, y, thick, PT.SNIP_BIG, frame=(R, (float(a[0]), float(a[1]), 0.0)))


def _riser(lay):
    """The stage's riser: the base's front (the proscenium's card with its scalloped pelmet and gilt dots) down to the
    house's floor, and the floor's sides walled down to it."""
    hw = 0.5 * lay.width
    ff = hw + PT.PILLAR + 0.07
    fy0 = PT.FLOOR_FRONT
    fx, _fx, _y0, fy1 = lay.floor
    fx = -fx
    front = np.array([[-ff, HOUSE_Z], [ff, HOUSE_Z], [ff, -PT.FLOOR_T], [-ff, -PT.FLOOR_T]])
    n_sc = int(round(2.0 * ff / 0.26))
    sw = 2.0 * ff / n_sc
    cx = -ff + sw * (np.arange(n_sc) + 0.5)
    pelmet = PT.union(PT.box(-ff + 0.02, -0.15, ff - 0.02, -PT.FLOOR_T - 0.012),
                      *[PT.oval(x, -0.15, 0.5 * sw + 0.002, 0.075) for x in cx])
    lo, hi = (-ff - 0.05, -0.3), (ff + 0.05, 0.0)
    plates = [PT._plate("proscenium", PT.densify(front, 0.2), fy0, 0.02, PT.SNIP_BIG),
              PT._plate("trim", PT.drawn(pelmet, lo, hi, 0.004, 0.008), fy0 - 0.0035, 0.003, PT.SNIP)]
    plates += [PT._plate("gilt", PT.drawn(PT.disc(x, -0.165, 0.022), (x - 0.04, -0.2), (x + 0.04, -0.13), 0.0012,
                                          0.003), fy0 - 0.0035 - 0.0003 - 0.0025, 0.0025, PT.SNIP_FINE) for x in cx]
    for s in (-1.0, 1.0):
        pts = [(s * ff, fy0), (s * fx, PT.SKY_FRONT), (s * fx, fy1)]
        for p, q in zip(pts, pts[1:]):
            d = np.subtract(q, p)
            o = np.array([d[1], -d[0]]) * s
            o = o if o[0] * s > 0 else -o
            plates.append(_panel(p, q, HOUSE_Z, -PT.FLOOR_T, o / np.linalg.norm(o), "proscenium"))
    return PT.Part("base", plates, [], [], {})


def _stage_wall(seed):
    """The café's back wall on the stage: its card, the dado and its rail, the stands behind it (the rose window is a
    piece of its own in front of it)."""
    from . import paper_theatre_cafe as PC
    y, W, top = PC.WALL_Y, PC.WALL_X, PC.WALL_TOP
    dado, rail = PC.DADO
    plates = [PT._plate("wall", PT.densify(np.array([[-W, 0.0], [W, 0.0], [W, top], [-W, top]]), 0.25), y, PC.WALL_T,
                        PT.SNIP_BIG)._replace(spacing=0.08),
              PT._plate("wall_low", PT.densify(np.array([[-W, 0.0], [W, 0.0], [W, dado], [-W, dado]]), 0.2),
                        y - PT.PAPER - 0.001, PT.PAPER, PT.SNIP),
              PT._plate("trim", PT.densify(np.array([[-W, dado - 0.5 * rail], [W, dado - 0.5 * rail],
                                                     [W, dado + 0.5 * rail], [-W, dado + 0.5 * rail]]), 0.2),
                        y - 2 * PT.PAPER - 0.002, PT.PAPER, PT.SNIP)]
    for x in (-1.4, -0.95, 0.95, 1.4):
        plates.append(PT._stand(x, y + PC.WALL_T, 0.55 * top, 0.5))
    return PT.Part("wall", plates, [], [], {})


def _mic_mark(mic):
    """A spike mark on the stage floor where the mic stands: two strips of tape crossed."""
    plates = []
    for k, turn in enumerate((35.0, -35.0)):
        b = math.radians(turn)
        Rm = np.array([[math.cos(b), -math.sin(b)], [math.sin(b), math.cos(b)]])
        P = PT.tape_outline(0.024, 0.13, np.random.default_rng(11 + k)) @ Rm.T
        plates.append(PT._plate("tape", P, -0.0004 - PT.TAPE[2] - 0.0002 * k, PT.TAPE[2], None,
                                frame=(LYING, (float(mic[0]), float(mic[1]), 0.0))))
    return PT.Part("mic_mark", plates, [], [], {})


def _house_floor():
    P = PT.densify(np.array([[-HOUSE_X, STREET_Y], [HOUSE_X, STREET_Y], [HOUSE_X, PT.FLOOR_FRONT + 0.06],
                             [-HOUSE_X, PT.FLOOR_FRONT + 0.06]]), 0.4)
    return PT.Part("house_floor", [PT._plate("house_floor", P, 0.0, HOUSE_T, (0.16, 0.0012, 0.03),
                                             frame=(LYING, (0.0, 0.0, HOUSE_Z)), edge="cardboard")
                                   ._replace(spacing=0.15)], [], [], {})


@functools.lru_cache(maxsize=1)
def _chair_meshes():
    """The café's chair (paper_cafe.chair_pieces) in the house's papers, turned to face the stage (+Y)."""
    to = {"wood": "house2", "cane": "house", "cane_line": "house2", "brad": "brad"}
    idx = np.array([PT.MATS.index(to[r]) for r in CF.CHAIR_MATS])
    P = CF.chair_pieces()
    out = []
    for m in P["body"] + P["seat"]:
        m = m.apply(R180)
        m.Qm[:] = idx[m.Qm]
        m.Tm[:] = idx[m.Tm]
        out.append(m)
    return out


def _table(k, x, y, chairs, rng):
    """A small round table of the house's paper (a disc of card on two crossed slotted silhouettes), a paper cup on it,
    and its chairs facing the stage: a Part on the house's floor."""
    a = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    top = PT._plate("house", np.stack([TABLE_R * np.cos(a), TABLE_R * np.sin(a)], 1), 0.0, 0.012, PT.SNIP,
                    frame=(LYING, (0.0, 0.0, CF.TOP_Z)), edge="house2")
    P = CF.pedestal_outline()
    plates = [top]
    for turn in (20.0, 110.0):
        b = math.radians(turn)
        R = ((math.cos(b), -math.sin(b), 0.0), (math.sin(b), math.cos(b), 0.0), (0.0, 0.0, 1.0))
        plates.append(PT._plate("house2", P, -0.006, 0.012, PT.SNIP, frame=(R, (0.0, 0.0, 0.0))))
    from . import paper_theatre_cafe as PC
    w, h = float(rng.uniform(0.055, 0.07)), float(rng.uniform(0.055, 0.075))
    cup, handle = PC.mug_drawing(w, h, saucer=bool(k % 2))
    dx = float(rng.uniform(-0.08, 0.08))
    role = ("cup", "cup2", "cup3")[k % 3]
    plates.append(PT._plate(role, handle + (dx, CF.TOP_Z + 0.002), 0.0015, PT.PAPER * 0.6, PT.SNIP_FINE))
    plates.append(PT._plate(role, cup + (dx, CF.TOP_Z + 0.002), 0.0, PT.PAPER * 0.6, PT.SNIP_FINE))
    meshes = []
    for cx, cy in chairs:
        meshes += [m.moved((cx, cy, 0.0)) for m in _chair_meshes()]
    return PT.Part(f"table{k + 1}", plates, [], [], {"meshes": meshes}, (float(x), float(y), HOUSE_Z))


def _street(seed):
    """The room's street wall, in its own frame (its face at y = 0 toward -y, x as seen from the stage; the object
    stands at STREET_Y turned to face the stage): its card with the shop window cut in it, the dado and its rail, the
    window's frame, mullions and sill, the door with its porthole and knob, the chalkboard with its doodle on a nail,
    the shelf of cups on its brackets, the stands behind."""
    from . import paper_theatre_cafe as PC
    rng = PT._rng(seed, "street")
    W, top = HOUSE_X, STREET_TOP
    x0, x1, z0, z1 = SHOP
    win = PT.densify(np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]]), 0.05)
    plates = [PT._plate("street", PT.densify(np.array([[-W, 0.0], [W, 0.0], [W, top], [-W, top]]), 0.3), 0.0, 0.02,
                        PT.SNIP_BIG, holes=(win,))._replace(spacing=0.08)]
    plates.append(PT._plate("street_low", PT.densify(np.array([[-W, 0.0], [x0 - 0.12, 0.0], [x0 - 0.12, 0.48],
                                                               [-W, 0.48]]), 0.2), -PT.PAPER - 0.001, PT.PAPER,
                            PT.SNIP))
    plates.append(PT._plate("street_low", PT.densify(np.array([[x1 + 0.12, 0.0], [DOOR[0] - 0.08, 0.0],
                                                               [DOOR[0] - 0.08, 0.48], [x1 + 0.12, 0.48]]), 0.2),
                            -PT.PAPER - 0.001, PT.PAPER, PT.SNIP))
    plates.append(PT._plate("street_low", PT.densify(np.array([[DOOR[1] + 0.08, 0.0], [W, 0.0], [W, 0.48],
                                                               [DOOR[1] + 0.08, 0.48]]), 0.2), -PT.PAPER - 0.001,
                            PT.PAPER, PT.SNIP))
    plates.append(PT._plate("street_low", PT.densify(np.array([[x0 - 0.12, 0.0], [x1 + 0.12, 0.0],
                                                               [x1 + 0.12, z0 - 0.01], [x0 - 0.12, z0 - 0.01]]), 0.2),
                            -PT.PAPER - 0.001, PT.PAPER, PT.SNIP))
    frame = PT.minus(PT.box(x0 - 0.06, z0 - 0.03, x1 + 0.06, z1 + 0.06), PT.box(x0, z0 - 0.1, x1, z1))
    plates.append(PT._plate("street_trim", PT.drawn(frame, (x0 - 0.1, z0 - 0.1), (x1 + 0.1, z1 + 0.1), 0.004, 0.01),
                            -0.009, 0.008, PT.SNIP))
    xm, zh = 0.5 * (x0 + x1), z0 + 0.66 * (z1 - z0)
    cross = PT.union(PT.box(xm - 0.017, z0 - 0.005, xm + 0.017, z1 + 0.005), PT.box(x0 - 0.005, zh - 0.017, x1 + 0.005,
                                                                                   zh + 0.017))
    plates.append(PT._plate("street_trim", PT.drawn(cross, (x0 - 0.05, z0 - 0.05), (x1 + 0.05, z1 + 0.05), 0.003,
                                                    0.01), -0.006, 0.004, PT.SNIP))
    plates.append(PT._plate("street_trim", PT.densify(np.array([[x0 - 0.1, -0.09], [x1 + 0.1, -0.09],
                                                                [x1 + 0.1, 0.002], [x0 - 0.1, 0.002]]), 0.1), 0.0,
                            0.014, PT.SNIP, frame=(LYING, (0.0, 0.0, z0))))
    d0, d1, dt = DOOR
    port = (0.5 * (d0 + d1), 1.58, 0.11)
    a = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    hole = np.stack([port[0] + port[2] * np.cos(a), port[1] + port[2] * np.sin(a)], 1)
    plates.append(PT._plate("street_trim", PT.densify(np.array([[d0, 0.0], [d1, 0.0], [d1, dt], [d0, dt]]), 0.1),
                            -0.007, 0.006, PT.SNIP, holes=(hole,)))
    plates.append(PT._plate("street_night", np.stack([port[0] + (port[2] + 0.02) * np.cos(a),
                                                      port[1] + (port[2] + 0.02) * np.sin(a)], 1), -0.0035, 0.002,
                            None))
    jamb = PT.minus(PT.box(d0 - 0.05, -0.05, d1 + 0.05, dt + 0.05), PT.box(d0 - 0.002, -0.1, d1 + 0.002, dt + 0.002))
    plates.append(PT._plate("street_low", PT.drawn(jamb, (d0 - 0.1, -0.06), (d1 + 0.1, dt + 0.1), 0.004, 0.01), -0.004,
                            0.004, PT.SNIP))
    brads = [(d1 - 0.08, 1.0, -0.016, 0.0)]
    # the chalkboard on the right, its doodle, the string to its nail
    bx0, bx1, bz0, bz1 = 1.68, 2.24, 1.08, 1.64
    yb = -0.012
    plates.append(PT._plate("board", PT.densify(np.array([[bx0 + 0.02, bz0 + 0.02], [bx1 - 0.02, bz0 + 0.02],
                                                          [bx1 - 0.02, bz1 - 0.02], [bx0 + 0.02, bz1 - 0.02]]), 0.05),
                            yb, 0.006, PT.SNIP))
    bw = 0.035
    outer = PT.densify(np.array([[bx0, bz0], [bx1, bz0], [bx1, bz1], [bx0, bz1]]), 0.05)
    inner = PT.densify(np.array([[bx0 + bw, bz0 + bw], [bx1 - bw, bz0 + bw], [bx1 - bw, bz1 - bw],
                                 [bx0 + bw, bz1 - bw]]), 0.04)
    plates.append(PT._plate("cardboard", outer, yb - 0.01, 0.01, PT.SNIP, holes=(inner,)))
    strips = PC._doodle(0.5 * (bx0 + bx1), 0.5 * (bz0 + bz1), yb, rng)
    nail = (0.5 * (bx0 + bx1), bz1 + 0.12)
    tubes = [((bx0 + 0.05, yb - 0.006, bz1), (nail[0], -0.008, nail[1]), PT.THREAD_R, "thread"),
             ((bx1 - 0.05, yb - 0.006, bz1), (nail[0], -0.008, nail[1]), PT.THREAD_R, "thread")]
    brads.append((nail[0], nail[1], -0.012, 0.02))
    # the shelf on the left, its brackets and its cups
    sx0, sx1, zs, depth = -2.36, -1.78, 1.42, 0.09
    plates.append(PT._plate("cardboard", PT.densify(np.array([[sx0, -depth], [sx1, -depth], [sx1, 0.0], [sx0, 0.0]]),
                                                    0.1), 0.0, 0.012, PT.SNIP, frame=(LYING, (0.0, 0.0, zs))))
    side = ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    for xb in (sx0 + 0.07, sx1 - 0.07):
        tri = PT.ccw(PT.densify(np.array([[-0.075, zs - 0.012], [0.0, zs - 0.012], [0.0, zs - 0.11]]), 0.01))
        plates.append(PT._plate("cardboard", tri, -0.004, 0.008, None, frame=(side, (xb, 0.0, 0.0))))
    for k, (dx, w, h, saucer) in enumerate(((0.06, 0.06, 0.07, False), (0.17, 0.07, 0.055, True),
                                            (0.29, 0.055, 0.075, False), (0.4, 0.05, 0.06, True),
                                            (0.5, 0.06, 0.065, False))):
        P, handle = PC.mug_drawing(w, h, saucer)
        yc = -0.05 - 0.004 * (k % 2)
        role = ("cup", "cup2", "cup3")[k % 3]
        plates.append(PT._plate(role, handle + (sx0 + dx, zs + 0.012), yc + 0.0015, PT.PAPER * 0.6, PT.SNIP_FINE))
        plates.append(PT._plate(role, P + (sx0 + dx, zs + 0.012), yc, PT.PAPER * 0.6, PT.SNIP_FINE))
    for x in (-2.0, -0.6, 0.6, 2.0):
        plates.append(PT._stand(x, 0.02, 0.5 * top, 0.5))
    return PT.Part("street", plates, tubes, brads, {"strips": strips, "yaw": 180.0}, (0.0, STREET_Y, HOUSE_Z))


def _street_city(seed):
    """What the shop window looks out on, in the street wall's frame (CITY_BACK behind it): the night's plum paper and
    a low paper skyline on a flat (the café's blocks, its lattice tower and stepped spire, smaller)."""
    from . import paper_theatre_cafe as PC
    x0, x1, z0, z1 = SHOP
    xm, k, base = 0.5 * (x0 + x1), 0.85, 0.5
    night = PT.densify(np.array([[x0 - 0.5, z0 - 0.35], [x1 + 0.5, z0 - 0.35], [x1 + 0.5, z1 + 0.5],
                                 [x0 - 0.5, z1 + 0.5]]), 0.2)
    plates = [PT._plate("street_night", night, 0.3, 0.008, None)]
    for i, (bx0, bx1, h, role, roof, grid) in enumerate(PC.BLOCKS):
        holes = tuple(H * k + (xm, base) for H in PC.block_windows(bx0, bx1, h, grid))
        plates.append(PT._plate(role, PC.block_drawing(bx0, bx1, h, roof) * k + (xm, base), 0.003 * (i % 2), PT.PAPER,
                                PT.SNIP_FINE, holes=holes)._replace(spacing=0.012 if holes else None))
    P, holes = PC.tower_drawing(0.9)
    x = xm + k * dict(PC.LANDMARKS)["tower"]
    plates.append(PT._plate("tower", P * k + (x, base), -0.004, PT.PAPER, None,
                            holes=tuple(hh * k + (x, base) for hh in holes))._replace(spacing=0.008))
    P, _piers = PC.spire_drawing()
    x = xm + k * dict(PC.LANDMARKS)["spire"]
    plates.append(PT._plate("spire", P * (1.05 * k, 1.08 * k) + (x, base), -0.004, PT.PAPER, PT.SNIP_FINE))
    for sx in (-0.6, 0.6):
        plates.append(PT._stand(xm + sx, 0.3 + 0.008, 0.6, 0.25))
    return PT.Part("street_city", plates, [], [], {"yaw": 180.0}, (0.0, STREET_Y - CITY_BACK, HOUSE_Z))


def _side_wall(side):
    """A side wall of the house (`side` -1 at -x, +1 at +x), facing into the room from the stage's front to the street
    wall: the street wall's paper over its dado and rail. Its own frame as the street wall's, turned to face in."""
    L = PT.FLOOR_FRONT - STREET_Y
    plates = [PT._plate("street", PT.densify(np.array([[0.0, 0.0], [L, 0.0], [L, STREET_TOP], [0.0, STREET_TOP]]), 0.3),
                        0.0, 0.02, PT.SNIP_BIG)._replace(spacing=0.1),
              PT._plate("street_low", PT.densify(np.array([[0.0, 0.0], [L, 0.0], [L, 0.48], [0.0, 0.48]]), 0.2),
                        -PT.PAPER - 0.001, PT.PAPER, PT.SNIP),
              PT._plate("street_trim", PT.densify(np.array([[0.0, 0.465], [L, 0.465], [L, 0.495], [0.0, 0.495]]), 0.2),
                        -2 * PT.PAPER - 0.002, PT.PAPER, PT.SNIP)]
    at = (side * HOUSE_X, PT.FLOOR_FRONT if side > 0 else STREET_Y, HOUSE_Z)
    return PT.Part("house_wall_R" if side > 0 else "house_wall_L", plates, [], [], {"yaw": -90.0 * side}, at)


def _front_wall(side, width):
    """The house's front wall on one side of the proscenium (`side` -1 or +1), from just inside the pillar's outer edge
    to the side wall, a hair in front of the proscenium's face, facing the house: the street wall's paper over its dado
    and rail."""
    x0 = 0.5 * width + PT.PILLAR - 0.03
    L = HOUSE_X - x0
    plates = [PT._plate("street", PT.densify(np.array([[0.0, 0.0], [L, 0.0], [L, STREET_TOP], [0.0, STREET_TOP]]), 0.3),
                        0.0, 0.02, PT.SNIP_BIG)._replace(spacing=0.1),
              PT._plate("street_low", PT.densify(np.array([[0.0, 0.0], [L, 0.0], [L, 0.48], [0.0, 0.48]]), 0.2),
                        -PT.PAPER - 0.001, PT.PAPER, PT.SNIP),
              PT._plate("street_trim", PT.densify(np.array([[0.0, 0.465], [L, 0.465], [L, 0.495], [0.0, 0.495]]), 0.2),
                        -2 * PT.PAPER - 0.002, PT.PAPER, PT.SNIP)]
    at = (x0 if side > 0 else -HOUSE_X, PT.YP - 0.035, HOUSE_Z)
    return PT.Part("house_front_R" if side > 0 else "house_front_L", plates, [], [], {}, at)


def _house_flies():
    """The batten the street lamps hang from, on two threads up out of the picture, tape where their threads are."""
    tubes = [((-2.2, LAMP_Y, LAMP_BATTEN), (2.2, LAMP_Y, LAMP_BATTEN), PT.BATTEN_R, "cardboard")]
    for x in (-2.0, 2.0):
        tubes.append(((x, LAMP_Y, LAMP_BATTEN), (x, LAMP_Y, LAMP_BATTEN + 1.5), PT.THREAD_R, "thread"))
    for x, _length, _role in STREET_LAMPS:
        tubes.append(((x - 0.018, LAMP_Y, LAMP_BATTEN), (x + 0.018, LAMP_Y, LAMP_BATTEN), PT.BATTEN_R + 0.0015, "tape"))
    return PT.Part("house_flies", [], tubes, [], {})


def _lamp(k, name, anchor, length, role, seed):
    from . import paper_theatre_cafe as PC
    rng = PT._rng(seed, "stage lamp", name)
    r1, h = PC.SHADE[1], PC.SHADE[2]
    size = (2.0 * r1, h + PC.BULB_R)
    period = 2.0 * math.pi * math.sqrt((length + 0.5 * size[1]) / PT.G)
    return PT.Hang(name, "lamp", -1, tuple(float(c) for c in anchor), float(length), size,
                   PT.Part(name, [], [], [], {"lamp": role}), float(period), float(rng.uniform(0, 2 * math.pi)),
                   float(rng.uniform(*PT.TWIST_PERIOD)), float(rng.uniform(0, 2 * math.pi)), PC.LAMP_SWING, k)


def hangs(seed):
    """The stage's lamp and the paper stars hung from the border, the street lamps from their batten: Hangs."""
    from . import paper_theatre_cafe as PC
    out = []
    x, y, length, role = STAGE_LAMP
    out.append(_lamp(0, "lamp1", PC.border_point(*PC.border_uv(x, y), 0.001), length, role, seed))
    for k, (x, length, role) in enumerate(STREET_LAMPS):
        out.append(_lamp(k + 1, f"lamp{k + 2}", (x, LAMP_Y, LAMP_BATTEN), length, role, seed))
    for k, (name, x, y, end, size) in enumerate(STARS):
        r = PT._rng(seed, "hang", name)
        plates, (pw, ph) = PT._hang_part(name, "star", size, r)
        anchor = PC.border_point(*PC.border_uv(x, y), 0.001)
        length = float(anchor[2]) - end
        period = 2.0 * math.pi * math.sqrt((length + 0.5 * ph) / PT.G)
        out.append(PT.Hang(name, "star", 0, tuple(float(c) for c in anchor), length, (pw, ph),
                           PT.Part(name, plates, [], [], {}), float(period), float(r.uniform(0, 2 * math.pi)),
                           float(r.uniform(*PT.TWIST_PERIOD)), float(r.uniform(0, 2 * math.pi)),
                           float(r.uniform(0.8, 1.2)), k + 3))
    return out


def seats(table):
    """[(x, y, table index)] of the house's chairs (each facing the stage), less those in the clearing round `table`."""
    tx, ty = table
    out = []
    for k, (x, y) in enumerate(TABLES):
        if math.hypot(x - tx, y - ty) < CLEAR:
            continue
        for cx, cy in CHAIRS:
            if math.hypot(x + cx - tx, y + cy - ty) >= CLEAR:
                out.append((x + cx, y + cy, k))
    return out


def figures(seed, table, cards, card_height):
    """The crowd: a figure on each seat, the picture cards on their own `seat` or on CARD_SEATS in order, plain patrons
    on the rest (their hair styles dealt by the seed)."""
    ss = seats(table)
    card_at = {}
    for c in cards:
        if c[3] is not None:
            if c[3] >= len(ss):
                raise _err(f"cafe.stage.cards: seat {c[3]}: the house has {len(ss)} seats round that table")
            card_at[c[3]] = c
    order = [i for i in CARD_SEATS if i < len(ss) and i not in card_at] + \
        [i for i in range(len(ss)) if i not in CARD_SEATS and i not in card_at]
    free = [c for c in cards if c[3] is None]
    if len(free) > len(order):
        raise _err(f"cafe.stage.cards: {len(cards)} cards, the house has {len(ss)} seats round that table")
    for c, i in zip(free, order):
        card_at[i] = c
    rng = PT._rng(seed, "crowd")
    hairs = [HAIRS[i] for i in rng.permutation(len(HAIRS))]
    out = []
    n_patron = 0
    for i, (x, y, _k) in enumerate(ss):
        r = PT._rng(seed, "figure", i)
        at = (float(x), float(y) + 0.03, HOUSE_Z + CF.SEAT_Z + SEAT_UP)
        offset, lift, delay = float(r.uniform(-1.0, 1.0)), float(r.uniform(0.7, 1.2)), float(r.uniform(0.0, 1.0))
        if i in card_at:
            name = f"card{len([f for f in out if f.kind == 'card']) + 1}"
            out.append(Figure(name, "card", at, stick_part(name), None, None, card_at[i], float(card_height), offset,
                              lift, delay))
            continue
        name = f"crowd{n_patron + 1}"
        kind = hairs[n_patron % len(hairs)]
        body, head, neck = patron_parts(name, kind, float(r.uniform(0.92, 1.05)), n_patron % 2 == 1, r)
        out.append(Figure(name, "patron", at, body, head, neck, None, None, offset, lift, delay))
        n_patron += 1
    return out


def scene_of(base, seed, key):
    """(statics, hangs, Stage) of a café with `stage` (`key`: layout_key's): the floor, the riser and the backdrop of
    the theatre, the stage's wall, its rose window and panes, the bunting, the plant, the border (plain, its rip at
    STAGE_HOLE, tabs of tape where the threads meet it), the clear sky's card over the rip, the border's batten, the
    mic's mark; the house's floor, its tables and chairs, the street wall and what its window looks out on, the street
    lamps' batten."""
    from . import paper_theatre_cafe as PC
    table, mic, cards, card_height = key
    statics = []
    for p in base.statics:
        if p.name == "sky":
            p = p._replace(special=dict(p.special, pencil_sky=dict(p.special["pencil_sky"], circles=[])))
        if p.name in ("floor", "sky"):
            statics.append(p)
    tabs = [STAGE_LAMP[:2]] + [(x, y) for _n, x, y, _e, _s in STARS]
    rose, panes = rose_parts()
    statics += [_riser(base), _stage_wall(seed), rose, panes, PC._bunting(seed), PC._plant(seed),
                PC._border(seed, STAGE_HOLE, tabs, plain=True), PC._clear(seed, STAGE_HOLE), PC._flies(base.height),
                _mic_mark(mic), _house_floor()]
    ss = seats(table)
    for k, (x, y) in enumerate(TABLES):
        if math.hypot(x - table[0], y - table[1]) < CLEAR:
            continue
        chairs = [(sx - x, sy - y) for sx, sy, kk in ss if kk == k]
        statics.append(_table(k, x, y, chairs, PT._rng(seed, "table", k)))
    statics += [_street(seed), _street_city(seed), _side_wall(-1.0), _side_wall(1.0), _front_wall(-1.0, base.width),
                _front_wall(1.0, base.width), _house_flies()]
    figs = figures(seed, table, cards, card_height)
    return statics, hangs(seed), Stage(figs, [p.name for p in statics if p.name.startswith("table")], STAGE_HOLE, mic,
                                       table)


# ===================================================================================================================
# motion (clip seconds t, arrays)
# ===================================================================================================================
def tip(opts, t, delay):
    """How far up a figure's head is (0 down, 1 up; past 1 a little as it springs) at t: up ON each window's `up` (a
    figure `delay` s after the first), back down ON its `down`, each tip LOOK[3] s long, ending on its moment."""
    t = np.asarray(t, float)
    out = np.zeros(t.shape)
    for a, b in opts["cafe"]["stage"]["look_up"] or ():
        for when, sign in ((a, 1.0), (b, -1.0)):
            if not math.isfinite(when):
                continue
            t1 = PP.land(opts, when + delay)
            u = np.clip((t - (t1 - LOOK[3])) / LOOK[3], 0.0, 1.0)
            out += sign * (PT.smoothstep(u) + PT.settle(t, t1, 0.18, 2.2, 0.8))
    return out


def bob(opts, f, t):
    """A figure's height over its seat at t: a hop every `bob.every` s, down ON `bob.at` + k `every` (this figure
    `offset` x `spread` s off it), `height` x its lift at the top."""
    b = opts["cafe"]["stage"]["bob"]
    t = np.asarray(t, float)
    if b is None or b["height"] <= 0.0:
        return np.zeros(t.shape)
    u = ((t - b["at"] - f.offset * b["spread"]) / b["every"]) % 1.0
    return b["height"] * f.lift * 4.0 * u * (1.0 - u)


def shake(opts, h, t):
    """A paper star's jerks at t (radians of side swing, radians of twist, m up its thread), each ON a `stars` time:
    the border jerked, the star jumping and swinging and twisting, settling in SHAKE[3] s."""
    t = np.asarray(t, float)
    side, tw, up = np.zeros(t.shape), np.zeros(t.shape), np.zeros(t.shape)
    for k, when in enumerate(opts["cafe"]["stage"]["stars"] or ()):
        t1 = PP.land(opts, when)
        r = PT._rng(opts["seed"], "shake", h.name, k)
        s1, s2 = float(r.choice([-1.0, 1.0])), float(r.choice([-1.0, 1.0]))
        side += PT.settle(t, t1, s1 * math.radians(SHAKE[0]) * float(r.uniform(0.7, 1.0)), 1.0 / h.period, SHAKE[3],
                          0.5 * math.pi)
        tw += PT.settle(t, t1, s2 * math.radians(SHAKE[2]) * float(r.uniform(0.6, 1.0)), float(r.uniform(1.2, 1.8)),
                        SHAKE[3], 0.5 * math.pi)
        up += PT.settle(t, t1, SHAKE[1] * float(r.uniform(0.8, 1.0)), 4.5, 0.5, 0.5 * math.pi)
    return side, tw, up


def motion(opts, lay, stage, t, ch, hidden):
    """The stage's keys added to the café's channels `ch` (paper_theatre.Channel, the set's steps): the stars' jerks on
    their pivots, pieces and threads; each figure's height (its bob), its lean and a patron's head."""
    t = np.asarray(t, float)
    if opts["cafe"]["stage"]["stars"]:
        at = {(c.object, c.path, c.index): k for k, c in enumerate(ch)}
        for h in lay.hangs:
            if h.kind != "star":
                continue
            side, tw, up = shake(opts, h, t)
            for key, add in (((h.name + "_hang", "rotation_euler", 1), side), ((h.name, "rotation_euler", 2), tw),
                             ((h.name, "location", 2), up), ((h.name + "_thread", "scale", 2), -up)):
                k = at[key]
                ch[k] = ch[k]._replace(values=ch[k].values + add)
    for f in stage.figures:
        ch.append(PT.Channel(f.name, "location", 2, f.at[2] + bob(opts, f, t)))
        up = tip(opts, t, f.delay * LOOK[4])
        if f.kind == "patron":
            ch.append(PT.Channel(f.name, "rotation_euler", 0, -math.radians(LOOK[1]) * up))
            ch.append(PT.Channel(f.name + "_head", "rotation_euler", 0, -math.radians(LOOK[0]) * up))
        else:
            ch.append(PT.Channel(f.name, "rotation_euler", 0, -math.radians(LOOK[2]) * up))
    return ch, hidden


# ===================================================================================================================
# the card
# ===================================================================================================================
def objects(name, stage):
    out = [f"{name}_patch_tape"]
    for f in stage.figures:
        out.append(f"{name}_{f.name}")
        if f.kind == "patron":
            out.append(f"{name}_{f.name}_head")
    return out


def card_extra(name, opts, stage):
    """What the stage adds to the card: use.look `mic` (its place on the floor), `table` (the middle of the whole
    figure's table top: the props stand there), `house` (the house's middle at a seated head's height), `street` (the
    street window's middle), `figure<i>`... (each figure's seat, riding its object); and the `theatre.cafe.stage`
    entry (the house's floor, the street wall, the rose window, the families of papers with their objects, the
    figures, their times)."""
    from . import paper_theatre_cafe as PC
    x0, x1, z0, z1 = SHOP
    look = [{"name": "mic", "point": [round(stage.mic[0], 4), round(stage.mic[1], 4), 0.0]},
            {"name": "table", "point": [round(stage.table[0], 4), round(stage.table[1], 4),
                                        round(HOUSE_Z + CF.TOP_Z, 4)]},
            {"name": "house", "point": [0.0, -3.0, round(HOUSE_Z + 0.9, 4)]},
            {"name": "street", "point": [round(-0.5 * (x0 + x1), 4), STREET_Y, round(HOUSE_Z + 0.5 * (z0 + z1), 4)]}]
    for f in stage.figures:
        look.append({"name": f.name, "point": [round(v, 4) for v in f.at], "object": f"{name}_{f.name}"})
    st = opts["cafe"]["stage"]
    objs = {"stage_wall": [f"{name}_wall"], "sky": [f"{name}_border", f"{name}_patch"],
            "rose": [f"{name}_rose", f"{name}_panes"], "rip": [f"{name}_patch", f"{name}_patch_tape"],
            "house": [f"{name}_house_floor"] + [f"{name}_{t}" for t in stage.tables],
            "crowd": [f"{name}_{f.name}" for f in stage.figures] +
                     [f"{name}_{f.name}_head" for f in stage.figures if f.kind == "patron"],
            "street": [f"{name}_street", f"{name}_street_city", f"{name}_house_wall_L", f"{name}_house_wall_R",
                       f"{name}_house_front_L", f"{name}_house_front_R"]}
    info = {"house_z": HOUSE_Z, "street_y": STREET_Y, "wall": PC.WALL_Y,
            "rose": {"middle": [0.0, PC.WALL_Y, ROSE[0]], "radius": ROSE[1]},
            "families": {k: list(v) for k, v in FAMILIES.items()}, "objects": objs,
            "table": list(stage.table), "mic": list(stage.mic),
            "figures": [{"name": f.name, "kind": f.kind, "at": [round(v, 4) for v in f.at],
                         "picture": None if f.picture is None else list(f.picture[:3])}
                        for f in stage.figures],
            "bob": st["bob"], "look_up": None if st["look_up"] is None else
            [[a, None if not math.isfinite(b) else b] for a, b in st["look_up"]],
            "stars": None if st["stars"] is None else list(st["stars"])}
    return look, info
