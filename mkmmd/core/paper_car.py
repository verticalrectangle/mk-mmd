"""A toy car cut from card for the paper theatre (the library prop `paper_car`, docs/design.md: the library table),
bpy-free: the options, the layout, the outlines as drawn (mkmmd/blender/library/props/paper_car_parts.py cuts them and
makes the card), the motion of its paper pieces on the theatre's step grid, and the card with its anchors.

The car is sized round a small seated figure (1.2 to 1.5 m, short arms): 2.6 m long, 1.3 m wide, its front -Y, its
origin on the floor under its middle, the driver on +X. Two kinds: an open two-seater (`kind = "open"`: a cockpit with
two seats, a dash and a steering wheel a seated figure holds) or a closed saloon (`"saloon"`: a cabin with windows on
the same chassis, nobody inside: the cars of a queue). Nothing rolls: a car of a queue stands. What moves is paper
moved by hand, held `step` poses a second: the body shivers while the engine idles, jumps on a cough (a puff of paper
smoke from its exhaust stack), the steering wheel turns, a blast of paper pops off the bonnet on a honk."""
import math

import numpy as np

LENGTH, WIDTH = 2.6, 1.3
SIDE_T = 0.012                  # the side panels' card
WHEEL = {"r": 0.30, "y": 0.85, "t": 0.05, "hub": 0.17}      # radius, centres at +-y, the tyre's thickness, the hub disc
Z_FLOOR = 0.24                  # the underside of the body and the cockpit's floor
DOOR_Z = 0.62                   # the doors' tops: a seated figure's lap below them
COWL_Z = 0.70                   # the dash's top edge (the bonnet rises to it)
COWL_Y, TAIL_Y = -0.30, 0.62    # the firewall (the bonnet's back) and the rear deck's front: the cockpit between them
UNDER = 0.22                    # how far a dash that reaches back over the footwell (`cowl_depth`) hangs from its top
SEAT_X = 0.30                   # the driver +X, the passenger -X
SEAT = {"y": 0.33, "top": 0.42, "w": 0.40, "d": 0.38, "back_y": 0.56, "back_h": 0.42, "recline": 8.0}
STEER = {"y": 0.16, "z": 0.66, "r": 0.11, "tube": 0.015, "rake": 40.0}   # the wheel's centre, radius, its axis' rise
EXHAUST = (-0.48, LENGTH / 2 - 0.16, 1.02)    # the top of an upright stack at the tail's left corner
HONK_AT = (0.0, -0.98, 0.74)    # the blast's middle over the bonnet (`honk_at` moves it)
CABIN = {"front": -0.40, "rear": 0.62, "base": 0.55, "top": 0.98, "inset": 0.05}
KINDS = ("open", "saloon")

MATS = ("body", "stripe", "inside", "seat", "dash", "steering", "tyre", "hub", "trim", "lamp", "glass", "brad",
        "blast", "blast_core", "smoke")
MI = {k: i for i, k in enumerate(MATS)}
ROLES = {"body": "love", "stripe": "surface", "inside": "love:text:0.35", "seat": "gold:overlay:0.45",
         "dash": "love:text:0.2", "steering": "text:surface:0.35", "tyre": "text:surface:0.3", "hub": "overlay",
         "trim": "overlay:text:0.12", "lamp": "gold", "glass": "foam:surface:0.45", "brad": "gold",
         "blast": "gold", "blast_core": "surface", "smoke": "overlay:surface:0.35"}
WHAT = {"body": "the body's card", "stripe": "the stripe along its sides", "inside": "the cockpit's floor and walls",
        "seat": "the seats", "dash": "the dash's face", "steering": "the steering wheel and its column",
        "tyre": "the tyres", "hub": "the hub discs", "trim": "bumpers, grille and exhaust", "lamp": "the headlamps",
        "glass": "the saloon's windows", "brad": "the paper fasteners on the hubs", "blast": "the honk's blast",
        "blast_core": "the middle of the blast", "smoke": "the puffs of smoke"}

HONK = {"len": 0.5, "outer": 0.2, "inner": 0.11, "points": 11, "tilt": 20.0}
PUFF = {"life": 0.9, "rise": 0.35, "back": 0.45, "size": 0.2, "pop": 0.35, "grow": 2.2, "yaw": 40.0}   # yaw: they face the front-right quarter
COUGH = {"jump": 0.035, "pitch": 2.5, "len": 0.25}
# `cough_kick`: each cough a jump up ON its step, settling the next, still the third, the same each time; its puff pops
# out ON the step and rises clear of the stack before a cough a quarter second later pops its own
KICK = {"jump": 0.05, "pitch": 3.0, "len": 0.17}
PUFF_KICK = {"life": 0.8, "rise": 1.0, "back": 0.6, "pop": 0.8, "grow": 1.25}
EARLY = 0.5 / 60.0               # a hair before the step held on a moment's frame (as paper_toy's grid)


class CarError(ValueError):
    pass


def _times(v, key):
    if v is None:
        return []
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        v = [v]
    if not isinstance(v, (list, tuple)) or not all(isinstance(t, (int, float)) and not isinstance(t, bool) for t in v):
        raise CarError(f"paper_car: {key} is a clip second or a list of them (got {v!r})")
    return sorted(float(t) for t in v)


def keys(v, key, lo=-math.inf, hi=math.inf):
    """`[[t, value], ...]` sorted by time, values in lo..hi; None -> []."""
    if v is None:
        return []
    ok = isinstance(v, (list, tuple)) and all(isinstance(k, (list, tuple)) and len(k) == 2 for k in v)
    if ok:
        out = [(float(t), float(x)) for t, x in v]
        ok = all(lo <= x <= hi for _, x in out) and all(b[0] > a[0] for a, b in zip(out, out[1:]))
    if not ok:
        raise CarError(f"paper_car: {key} is [[t, value], ...] in time order, values {lo:g} .. {hi:g} (got {v!r})")
    return out


def windows(v, key):
    if v is None:
        return []
    ok = isinstance(v, (list, tuple)) and all(isinstance(w, (list, tuple)) and len(w) == 2 and w[1] > w[0] for w in v)
    if not ok:
        raise CarError(f"paper_car: {key} is [[from, to], ...] (got {v!r})")
    return [(float(a), float(b)) for a, b in v]


OPTION_KEYS = ("kind", "honk", "honk_at", "honk_size", "cough", "idle", "steer", "shiver", "step", "step_from", "on", "seed",
               "cowl", "cowl_depth", "door", "wheel", "wheel_r", "rake", "bonnet_lines", "cough_kick")


def _num(s, key, default, lo, hi):
    v = s.get(key, default)
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not lo <= v <= hi:
        raise CarError(f"paper_car: {key} is {lo:g} .. {hi:g} (got {v!r})")
    return float(v)


def _cockpit(s):
    """The open car's cockpit: the dash's top edge `cowl` (z), how far the dash reaches back from the firewall over
    the footwell `cowl_depth` (its face at COWL_Y + depth, hanging UNDER from its top), the doors' tops `door` (z),
    the steering wheel's centre `wheel` ([y, z]), its radius `wheel_r` and its axis' rise `rake` (degrees). A high
    cowl hides a seated figure's lap from a camera above her hips; a wider wheel then puts her hands higher and
    further apart, over the dash and clear of her face."""
    cowl = _num(s, "cowl", COWL_Z, 0.5, 1.2)
    depth = _num(s, "cowl_depth", 0.0, 0.0, 0.4)
    door = _num(s, "door", DOOR_Z, Z_FLOOR + 0.1, cowl)
    wheel = s.get("wheel", [STEER["y"], STEER["z"]])
    if not (isinstance(wheel, (list, tuple)) and len(wheel) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in wheel)):
        raise CarError(f"paper_car: wheel is [y, z], the steering wheel's centre in the car's frame (got {wheel!r})")
    if not COWL_Y + depth < wheel[0] < TAIL_Y:
        raise CarError(f"paper_car: wheel's y is between the dash's face ({COWL_Y + depth:g}) and the deck ({TAIL_Y:g})")
    return {"cowl": cowl, "dash_y": COWL_Y + depth, "door": door, "wheel": (float(wheel[0]), float(wheel[1])),
            "wheel_r": _num(s, "wheel_r", STEER["r"], 0.06, 0.25), "rake": _num(s, "rake", STEER["rake"], 0.0, 90.0)}


def options(slots):
    """The prop's options from its `slots`, checked."""
    s = dict(slots or {})
    kind = s.get("kind", "open")
    if kind not in KINDS:
        raise CarError(f"paper_car: kind is one of {', '.join(KINDS)} (got {kind!r})")
    step = s.get("step", 12)
    if not isinstance(step, (int, float)) or isinstance(step, bool) or step < 0:
        raise CarError(f"paper_car: step is poses a second, 0 or more (got {step!r})")
    shiver = s.get("shiver", 0.004)
    if not isinstance(shiver, (int, float)) or isinstance(shiver, bool) or not 0 <= shiver <= 0.05:
        raise CarError(f"paper_car: shiver is metres, 0 .. 0.05 (got {shiver!r})")
    honk_at = s.get("honk_at", HONK_AT)
    if not (isinstance(honk_at, (list, tuple)) and len(honk_at) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in honk_at)):
        raise CarError(f"paper_car: honk_at is [x, y, z] in the car's frame (got {honk_at!r})")
    honk_size = s.get("honk_size", 1.0)
    if not isinstance(honk_size, (int, float)) or isinstance(honk_size, bool) or not 0.1 <= honk_size <= 3.0:
        raise CarError(f"paper_car: honk_size is 0.1 .. 3 (got {honk_size!r})")
    lines, kick = s.get("bonnet_lines", False), s.get("cough_kick", False)
    if not isinstance(lines, bool) or not isinstance(kick, bool):
        raise CarError(f"paper_car: bonnet_lines and cough_kick are true or false (got {lines!r}, {kick!r})")
    return {"kind": kind, "bonnet_lines": lines, "cough_kick": kick, "honk": _times(s.get("honk"), "honk"), "honk_at": tuple(float(v) for v in honk_at),
            "honk_size": float(honk_size), "cough": _times(s.get("cough"), "cough"),
            "idle": windows(s.get("idle"), "idle"), "steer": keys(s.get("steer"), "steer", -180.0, 180.0),
            "shiver": float(shiver), "step": float(step), "step_from": float(s.get("step_from", 0.0)),
            "on": _times(s.get("on"), "on"), "seed": int(s.get("seed", 1)), "cockpit": _cockpit(s)}


# ------------------------------------------------------------------------------------------------------- outlines
# Outlines are drawn as (y, z): the side profile, front at -y.

def side_profile(O):
    """The side panel's outline: nose, bonnet up to the cowl, the cockpit's dip to the door's top, the rear deck, the
    tail. The saloon's sides are the same (its cabin stands on them)."""
    h, c = LENGTH / 2, O["cockpit"]
    pts = [(-h, Z_FLOOR), (h, Z_FLOOR), (h, 0.48), (h - 0.12, 0.60), (TAIL_Y, 0.64), (TAIL_Y - 0.07, c["door"]),
           (c["dash_y"] + 0.07, c["door"]), (c["dash_y"], c["cowl"]), (-0.80, 0.66), (-h + 0.08, 0.58), (-h, 0.44)]
    return np.array(pts, float)


def bonnet_profile(O):
    """The front block, nose to the dash's face (the cockpit's front wall); a dash that reaches back over the footwell
    (`cowl_depth`) hangs UNDER from its top, the feet under it."""
    h, c = LENGTH / 2, O["cockpit"]
    back = [(COWL_Y, c["cowl"])]
    if c["dash_y"] > COWL_Y:
        back = [(COWL_Y, c["cowl"] - UNDER), (c["dash_y"], c["cowl"] - UNDER), (c["dash_y"], c["cowl"])]
    return np.array([(-h, Z_FLOOR), (COWL_Y, Z_FLOOR)] + back + [(-0.80, 0.66), (-h + 0.08, 0.58), (-h, 0.44)])


def bonnet_top(O, y):
    """The bonnet's top (z) at y, on its slope from (-0.80, 0.66) up to the dash's top edge."""
    c = O["cockpit"]
    return 0.66 + (y + 0.80) / (c["dash_y"] + 0.80) * (c["cowl"] - 0.66)


VENT_X, VENT_LEN = 0.36, 0.22        # the vent slits: either side of the crease, from just in front of the firewall


def bonnet_lines(O):
    """`bonnet_lines`: a centre crease from the firewall down the slope to the nose's brow and two vent slits either
    side of it just in front of the firewall (the part of the bonnet a camera on the cockpit sees), on the bonnet's top
    (a dash reaching back over the footwell has its own card): [(outline (y, z), x0, x1)], strips of card 4 mm proud
    of the top, drawn as (y, z) and cut across x."""
    if not O["bonnet_lines"]:
        return []

    def strip(y0, y1):
        ys = np.linspace(y0, y1, 6)
        return np.array([(y, bonnet_top(O, y) - 0.003) for y in ys[::-1]] + [(y, bonnet_top(O, y) + 0.004) for y in ys])

    y0 = COWL_Y - 0.01
    return [(strip(-0.78, y0), -0.006, 0.006)] + [(strip(y0 - VENT_LEN, y0), x - 0.011, x + 0.011)
                                                  for x in (-VENT_X, VENT_X)]


def deck_profile():
    """The rear block, from behind the seats to the tail."""
    h = LENGTH / 2
    return np.array([(TAIL_Y, Z_FLOOR), (h, Z_FLOOR), (h, 0.48), (h - 0.12, 0.60), (TAIL_Y, 0.64)])


def cabin_profile():
    c = CABIN
    return np.array([(c["front"], c["base"]), (c["rear"], c["base"]), (c["rear"] - 0.12, c["top"]),
                     (c["front"] + 0.26, c["top"])])


def window_profile():
    """The saloon's side window, inside the cabin's outline."""
    c = CABIN
    return np.array([(c["front"] + 0.12, c["base"] + 0.10), (c["rear"] - 0.10, c["base"] + 0.10),
                     (c["rear"] - 0.19, c["top"] - 0.07), (c["front"] + 0.30, c["top"] - 0.07)])


def star(points, outer, inner, seed=0, jag=0.25):
    """A jagged blast (x, z), counter-clockwise: `points` spikes of uneven length."""
    rng = np.random.default_rng(seed)
    n = 2 * points
    a = np.pi / 2 + 2 * np.pi * np.arange(n) / n + rng.uniform(-0.12, 0.12, n) * np.pi / points
    r = np.where(np.arange(n) % 2 == 0, outer * (1.0 - jag * rng.uniform(0, 1, n)), inner * rng.uniform(0.9, 1.05, n))
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def cloud(size, seed=0, lobes=5, n=72):
    """A puff of cut-paper smoke (x, z): the outline of `lobes` round lobes about a middle, star-shaped from it."""
    rng = np.random.default_rng(seed)
    ang = 2 * np.pi * np.arange(lobes) / lobes + rng.uniform(-0.3, 0.3, lobes)
    d = size * rng.uniform(0.22, 0.32, lobes)
    rr = size * rng.uniform(0.28, 0.38, lobes)
    C = np.stack([d * np.cos(ang), d * np.sin(ang)], 1)
    a = 2 * np.pi * np.arange(n) / n
    u = np.stack([np.cos(a), np.sin(a)], 1)
    # the farthest exit of each ray from the origin through every lobe circle
    b = u @ C.T                                         # (n, lobes)
    disc = b * b - (C * C).sum(1)[None, :] + rr[None, :] ** 2
    t = np.where(disc > 0, b + np.sqrt(np.maximum(disc, 0.0)), 0.0)
    return u * t.max(1)[:, None]


# ------------------------------------------------------------------------------------------------------- the wheel

def steer_axis(O):
    """The steering wheel's axis (toward the driver and up) and its centre."""
    c = O["cockpit"]
    a = math.radians(c["rake"])
    return np.array([0.0, math.cos(a), math.sin(a)]), np.array([SEAT_X, c["wheel"][0], c["wheel"][1]])


# ------------------------------------------------------------------------------------------------------- motion

def _ease(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def eased(keys_, t, default=0.0):
    """The value of `[[t, v], ...]` at the times t, eased from key to key, held before the first and after the last."""
    t = np.asarray(t, float)
    if not keys_:
        return np.full(t.shape, float(default))
    K = np.array(keys_, float)
    out = np.full(t.shape, K[0, 1])
    for (t0, v0), (t1, v1) in zip(K[:-1], K[1:]):
        m = (t >= t0) & (t < t1)
        out[m] = v0 + (v1 - v0) * _ease((t[m] - t0) / (t1 - t0))
    out[t >= K[-1, 0]] = K[-1, 1]
    return out


def body_motion(O, t, arrive=None):
    """The body's offset on the times t (the step each shows): (dz, pitch degrees). It shivers on every other step
    while an `idle` window runs (up and down by `shiver`) and jumps on each cough (`COUGH`: up, nose down, back),
    from the step held on the cough; with `cough_kick` (`KICK`) up and pitched ON that step, settling on the next,
    still by the third, the same each time (two coughs a quarter second apart are two jumps). `arrive(t)` is when what
    is there ON t must be there (the grid's)."""
    t = np.asarray(t, float)
    arrive = arrive or (lambda x: x - EARLY)
    dz = np.zeros(t.shape)
    pitch = np.zeros(t.shape)
    for a, b in O["idle"]:
        m = (t >= arrive(a)) & (t < arrive(b))
        k = np.round((t - a) * max(O["step"], 1.0)).astype(int)
        dz[m] += np.where(k[m] % 2 == 0, O["shiver"], -0.5 * O["shiver"])
    for i, c in enumerate(O["cough"]):
        if O["cough_kick"]:
            u = (t - arrive(c)) / KICK["len"]
            m = (u >= 0) & (u < 1)
            w = (1.0 - np.clip(u, 0, 1)) ** 2
            dz[m] += KICK["jump"] * w[m]
            pitch[m] += KICK["pitch"] * w[m]
            continue
        u = (t - arrive(c)) / COUGH["len"]
        m = (u >= 0) & (u < 1)
        w = np.sin(np.pi * np.clip(u, 0, 1)) * (1.0 - 0.3 * u)
        dz[m] += COUGH["jump"] * w[m]
        pitch[m] += COUGH["pitch"] * (1 if i % 2 == 0 else -1) * np.sin(2 * np.pi * u[m])
    return dz, pitch


def honk_scale(O, t, arrive=None):
    """The blast's scale on the times t: 0 hidden; from the step held on a honk it pops to 1.15 and settles at 1,
    trembling, gone after `HONK['len']`."""
    t = np.asarray(t, float)
    arrive = arrive or (lambda x: x - EARLY)
    s = np.zeros(t.shape)
    for h in O["honk"]:
        u = t - arrive(h)
        m = (u >= 0) & (u < HONK["len"])
        k = np.round(u * max(O["step"], 1.0)).astype(int)
        s[m] = np.where(k[m] == 0, 1.15, np.where(k[m] % 2 == 1, 0.96, 1.04))
    return s


def puff_motion(O, k, t, arrive=None):
    """Puff k (of the k-th cough): (offset (n, 3) from the exhaust, scale (n,)); scale 0 before and after its life.
    It leaves the exhaust on the cough's step, grows, drifts back and up and shrinks away; with `cough_kick`
    (`PUFF_KICK`) it pops out ON the step, rises off the stack quickly (clear of it a quarter second later, when a
    second cough's puff pops), drifts back, grows a little and shrinks away."""
    t = np.asarray(t, float)
    arrive = arrive or (lambda x: x - EARLY)
    c = O["cough"][k]
    q = PUFF_KICK if O["cough_kick"] else PUFF
    u = (t - arrive(c)) / q["life"]
    m = (u >= 0) & (u < 1)
    off = np.zeros((len(t), 3))
    uu = np.clip(u, 0, 1)
    off[:, 1] = q["back"] * (1 - (1 - uu) ** 2)
    off[:, 2] = q["rise"] * (np.sqrt(uu) if O["cough_kick"] else uu)
    off[:, 0] = 0.05 * np.sin(3 * uu + k)
    s = np.where(m, (q["pop"] + (q["grow"] - q["pop"]) * np.sqrt(uu)) * np.where(uu > 0.7, (1 - uu) / 0.3, 1.0), 0.0)
    return off, s


# ------------------------------------------------------------------------------------------------------- the card

def objects(name, O):
    ob = {"body": f"{name}_body", "shell": f"{name}_shell", "wheels": f"{name}_wheels"}
    if O["kind"] == "open":
        ob.update({"column": f"{name}_column", "wheel": f"{name}_wheel"})
    ob["honk"] = f"{name}_honk"
    for k in range(len(O["cough"])):
        ob[f"puff{k}"] = f"{name}_puff{k}"
    return ob


def card(name, O, roles):
    r5 = lambda v: [round(float(x), 5) for x in v]                                             # noqa: E731
    ob = objects(name, O)
    c = O["cockpit"]
    use = {"anchor": [{"name": "exhaust", "point": r5(EXHAUST)}, {"name": "honk", "point": r5(O["honk_at"])},
                      {"name": "dash", "point": r5((SEAT_X, c["dash_y"], c["cowl"]))},
                      {"name": "dash_top_L", "point": r5((SEAT_X + 0.22, c["dash_y"] + 0.02, c["cowl"]))}],
           "look": [{"name": "road", "point": [0.0, -12.0, 1.0]},
                    {"name": "dash", "point": r5((SEAT_X, c["dash_y"], c["cowl"] - 0.02))}]}
    top = CABIN["top"] if O["kind"] == "saloon" else c["cowl"]
    if O["kind"] == "open":
        A, C = steer_axis(O)
        hip = (SEAT_X, SEAT["y"] + 0.03, SEAT["top"] + 0.07)
        use["sit"] = [{"name": side, "hip": r5((sx * SEAT_X, hip[1], hip[2])), "facing": [0, -1, 0],
                       "seat_z": SEAT["top"], "floor_z": Z_FLOOR + 0.02, "pelvis_deg": 8.0,
                       "back_deg": SEAT["recline"]} for side, sx in (("driver", 1), ("passenger", -1))]
        use["feet"] = [{"name": side, "L": [sx * SEAT_X + 0.09, -0.12, None], "R": [sx * SEAT_X - 0.09, -0.12, None],
                        "floor_z": Z_FLOOR + 0.02} for side, sx in (("driver", 1), ("passenger", -1))]
        use["grip"] = [{"name": "wheel", "type": "ring", "center": r5(C), "axis": r5(A), "radius": c["wheel_r"],
                        "tube": STEER["tube"], "object": ob["wheel"]}]
    return {"size": [WIDTH + 2 * WHEEL["t"], LENGTH + 0.2, top], "origin": "floor_center", "front": "-Y",
            "slots": dict(roles), "use": use,
            "car": {"kind": O["kind"], "length": LENGTH, "width": WIDTH, "roof": top, "objects": ob,
                    "honk": O["honk"], "cough": O["cough"]}}
