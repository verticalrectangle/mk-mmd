"""Strings that ring (docs/design.md: Playing a worn guitar, Strings that ring): the perform stage keys the strings of a worn
guitar-like prop as its pick hand plays them. The maths is mkmmd.core.strings (numpy, tested); this is the Blender side.

Each string the card names (`use.grip` neck `strings[i].object`, its own mesh with a ring of vertices at every wire and press
point, as the library props build them) gets shape keys for what it does in the clip: `press_<fret>` (held down behind that
wire: straight from the nut to the finger, along the crown, up to the saddle) and `ring_<fret>` (vibrating from that wire,
or the nut for 0, to the saddle: a spindle of the string's swing, its key value the amplitude over REF), keyed on the
frames they move (LINEAR), and the custom properties its material reads: `mk_amp` (m, the blur's half-width at the
antinode), `mk_u0` (where the vibrating length starts, 0 at the nut, 1 at the saddle), `mk_phase` (the shimmer) and the
constant `mk_r` (its radius); the vertex attribute `mk_u` holds every vertex's place along it. The strings' materials get a
coverage mix (`ring_material`): a still string is opaque; a ringing one is a translucent band, its middle as covered as a
string swept over its blur is there (2 r / (pi a), a = its amplitude at that place), denser toward its edges where the string
turns (a rim on the facing ratio |N.I|), with a faint shimmer along it, drawn blended (sorted, no dither grain). Flat looks
(silhouette, vector, mk's renderer) and pixel maps see the spindle as geometry, opaque."""
import numpy as np

from ...core import exact as EX
from ...core import fretting as FR
from ...core import strings as CS
from ...scn import current
from .. import keys as K
from . import BuildError

REF = 0.004                       # m: the amplitude a `ring_<fret>` key's value 1 shows (its slider goes to SLIDER)
SLIDER = 4.0
NODE = "mk_ring"                  # name prefix of the nodes `ring_material` adds (and the mark that it did)
RIM = (0.30, 0.92)               # 1 - |N.I| from which the band's edges get denser, and where they are densest
RIM_GAIN = 0.85                  # ... how much of the way to opaque they get there


def _string_objects(prop, neck, where):
    """{string number: object} of the card's neck strings that name an object of the scene."""
    n = len(neck["strings"])
    out = {}
    for i, st in enumerate(neck["strings"]):
        name = st.get("object")
        if not name:
            continue
        ob = current().objects.get(name)
        if ob is None or ob.type != "MESH":
            raise BuildError(f"{where}: the card's string {n - i} names {name!r}, which is not a mesh of the scene")
        out[n - i] = ob
    return out


def _centres(neck, entry):
    """{string: its place on the strum axis (m from the strum centre along `across`) at the strum centre}."""
    a, c = (np.asarray(entry[k], float) for k in ("along", "across"))
    a, c = a / EX.norm(a), c / EX.norm(c)
    centre = np.asarray(entry["center"], float)
    s_c = float(EX.dot(centre, a))
    return {s: float(EX.dot(FR.string_point(neck, s, s_c) - centre, c)) for s in range(1, len(neck["strings"]) + 1)}


def _fretting(m, prop):
    """(states, press) of the cast member's fretting hand on `prop`'s neck (the pose stage's `m.necks`), or ([], PRESS)."""
    for info in m.necks.values():
        if info.get("prop") == prop.name:
            return list(info["states"]), float(info.get("press", FR.PRESS))
    return [], FR.PRESS


def _slurred(m, prop):
    """The placed line of the cast member's fretting hand on `prop`'s neck (its slurred notes ring: mkmmd.core.strings
    slur_hits), or []."""
    for info in m.necks.values():
        if info.get("prop") == prop.name:
            return list(info.get("placed") or [])
    return []


def _keyed(values):
    """Indices of the frames a curve needs keys on (LINEAR): every frame it is not 0 and the 0 just before and after each
    such run (the first and the last frame always, so the curve is pinned)."""
    v = np.asarray(values, float)
    on = v != 0.0
    near = on | np.r_[on[1:], False] | np.r_[False, on[:-1]]
    near[0] = near[-1] = True
    return np.where(near)[0]


def _key(writes, id_data, path, frames, values, interp="LINEAR"):
    """Add the `sc.key_many` write of a string's curve (keys only where `_keyed` needs them) to `writes`; their count."""
    idx = _keyed(values)
    writes.append((id_data, path, 0, np.asarray(frames, float)[idx], np.asarray(values, float)[idx],
                   {"interp": interp}))
    return len(idx)


def play(ctx, name, m, side, prop, strokes, keep, sigma, entry, neck):
    """Key the strings of `prop` that the pick hand `side` of cast member `name` plays with `strokes` (its strum plan:
    mkmmd.core.strum.plan, `keep` the path numbers, `sigma` half the strings' width, `entry` the strum point, `neck` the
    card's neck entry): the presses of its fretting hand (the pose stage's neck states), each string's hits and rings
    (mkmmd.core.strings), the shape keys and properties above on every frame of the build. Returns the report's numbers
    (None when the strum spec says `ring = false` or the card names no string object)."""
    where = f"perform.{name}.strum ({side})"
    if not strokes or neck is None:
        return None
    try:
        params = CS.ring_params(next((s for s in _specs(ctx, name) if s.get("hand", "R") == side), {}), neck.get("scale", 0.65))
    except CS.StringsError as e:
        raise BuildError(f"{where}: {e}") from None
    if params is None:
        return None
    objs = _string_objects(prop, neck, where)
    if not objs:
        ctx.log("WARNING", f"{where}: the card of {prop.name!r} names no string objects (neck strings[].object): no string rings")
        return None
    n = len(neck["strings"])
    states, press = _fretting(m, prop)
    try:
        pressed = CS.presses(states, n) if states else []
        picking = any(s.string is not None for s in strokes)
        strummed = any(s.string is None for s in strokes)
        line = _slurred(m, prop)
        hit = sorted(CS.hits(strokes, _centres(neck, entry), sigma, keep, CS.sounding(states, n) if strummed else None)
                     + CS.slur_hits(line))
        rung = CS.rings(pressed, hit, mono=picking,
                        chords=CS.chord_spans(strokes, keep) + CS.held_spans(line) if picking else ())
    except (CS.StringsError, FR.FrettingError) as e:
        raise BuildError(f"{where}: {e}") from None
    frames = np.asarray(ctx.frames)
    ts = np.array([ctx.time(f) for f in frames])
    shown = CS.frames(rung, pressed, ts, params, lambda s, f: CS.fret_u(neck, s, f), n)
    sc = ctx.sc
    ext = sc.ext("perform")
    root_inv = np.array(sc.world(prop.root).inverted())
    report, nkeys = {}, 0
    for s, ob in sorted(objs.items()):
        writes = []
        M = EX.mm(root_inv, np.array(sc.world(ob)))                  # the string's own space -> the prop's frame (rigid)
        R, o = M[:3, :3], M[:3, 3]
        g = sc.geometry(ob)
        V = g.vertices.astype(float)
        basis = (next(iter(g.shape_keys.values())) if g.shape_keys else g.vertices).astype(float)   # the reference key
        P = EX.mm(V.reshape(-1, 3), R.T) + o
        Rinv = EX.inv3(R)
        u = CS.u_of(neck, s, P)
        sc.attribute(ob, "mk_u", u)
        ob["mk_r"] = float(FR.string_entry(neck, s).get("radius", 0.0006))
        d = shown[s]
        for fret, v in sorted(d["press"].items()):
            sc.shape_key(ob, f"press_{fret}", basis + EX.mm(CS.press_offsets(neck, s, P, fret, press), Rinv.T), SLIDER)
            nkeys += _key(writes, ob.data.shape_keys, f'key_blocks["press_{fret}"].value', frames, v)
        for fret in sorted(set(int(f) for f in d["fret"][d["amp"] > 0])):
            sc.shape_key(ob, f"ring_{fret}", basis + EX.mm(CS.ring_offsets(neck, s, P, CS.fret_u(neck, s, fret), REF),
                                                           Rinv.T),
                         SLIDER)
            v = np.where((d["fret"] == fret) & (d["amp"] > 0), d["amp"] / REF, 0.0)
            nkeys += _key(writes, ob.data.shape_keys, f'key_blocks["ring_{fret}"].value', frames, v)
        for key, v, interp in (("mk_amp", d["amp"], "LINEAR"), ("mk_u0", np.where(d["amp"] > 0, d["u0"], 0.0), "CONSTANT"),
                               ("mk_phase", np.where(d["amp"] > 0, d["phase"], 0.0), "CONSTANT")):
            ob[key] = 0.0
            nkeys += _key(writes, ob, f'["{key}"]', frames, v, interp)
        sc.key_many(writes)                                          # the string's curves in one write
        for mat in {sl.material for sl in ob.material_slots if sl.material is not None}:
            ext.ring_material(sc, mat, NODE, RIM, RIM_GAIN)
        mine = [r for r in rung if r[2] == s]
        if mine or d["press"]:
            report[s] = {"rings": len(mine), "frets": sorted({r[3] for r in mine}), "held": sorted(d["press"])}
    return {"played": report, "hits": len(hit), "keys": nkeys, "amp_mm": round(params["amp"] * 1e3, 2)}


def _specs(ctx, name):
    spec = (ctx.section("perform", name) or {}).get("strum")
    return [spec] if isinstance(spec, dict) else list(spec or [])
