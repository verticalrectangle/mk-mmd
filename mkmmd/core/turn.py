"""The turn: one look's lines turning into another look, bpy-free (docs/design.md: Frame effects, The turn):
`[[fx]] kind = "turn"` checked and timed. mkr-post draws it (fx/turn.rs; mkmmd.gpufx.turn plans each frame): there is
no CPU path, `mk post` on the GPU only.

Its span is drawn twice: the cut's frames as they reach the effect (a [[medium]] window's look over the span: the
pencil) and, beside them, the shot in the cut through its own camera in its OWN look, the window left out (a `bare`
layer with nothing hidden, `own`: mkmmd.core.transition.demands). The picture's lines (its dark, unsaturated pixels:
`ink`) wake in the order `wake` gives, each pixel at the first time a source reaches it: a source spreads from a point
(`at`: frame fractions, a world point or a `mk q` expression seen through the camera of the shot in the cut on every
frame, so the turn goes on across cuts in each shot's own camera) from second `t` at `speed` a second, as far as `reach`
(metres for a point of the scene, seen at its depth, so a close shot turns at the pace of a wide one; frame heights for a
point of the frame), and with `dir` (degrees, clockwise from the frame's right; keys [[t, deg], ...]) only within
`spread` degrees of that direction as it is then (a sweep that follows a look). A woken line takes the other look's
paper beside it, the brightest and most coloured a few px to either side (never ink); then the woken lines grow thick
(`swell` frame heights a second since a line woke, and with `close` at
least `fill` frame heights times the share of its time to the close to the power `ease`: lines that stay thin for long
and close fast at the end; with `scale`, a world point, both in metres seen at its depth on each frame, so a close shot
and a wide one of the same thing show it as far turned), what a thickened line covers showing the other look, so the fronts run alongside the lines
and the shapes close from their edges to their middles; from `close` (clip seconds) the whole frame does. The front between the two is a drawn edge (`edge`: colour, width, grain, rag), never a soft mix.

With `strokes` (true or {pitch, length, far, time, grain}) a wide gap of page (half as wide as `far` px at 1080 or more:
a wall, a floor, a sky, where no line is near) is coloured in as a kid colours a drawing: back-and-forth strokes
`pitch` px apart and about `length` px long, of the other look's colour, each area leaning its own way (the strokes'
angle from the area's own colour, so neighbours differ), laid in groups as the share of `time` seconds (a source's
`colour`, 0: its areas take no strokes) since the pixel woke grows, each a hair short of the next so the page shows as
thin slivers until the close; the paper's tooth (`grain`) shows in them, their edge is pressed a little darker, and
they boil on the steps. `show = [{on = "<object>", from, grow}]`: from clip second `from` what lies on the object's
face (its bounding box's broad face, as a key's `on` takes it) is the other look whole, `grow` px at 1080 past its
edges (a screen's glass that lights).

Time moves on a step grid (`rate` steps a second from the clip's first frame) and, with `pushes` (clip seconds), only
in pushes: from the step that holds a push the turn's clock runs up from the last push to it over `push` steps and then
holds. Every frame is worked out from its own picture and clock: nothing is carried from frame to frame."""
import math

KINDS = ("turn",)
KEYS = {"turn": {"wake", "ink", "swell", "fill", "ease", "scale", "rate", "pushes", "push", "edge", "seed", "close",
                 "slivers", "strokes", "show"}}
DEFAULTS = {"turn": {"ink": [0.3, 0.72], "swell": 0.08, "fill": 0.5, "ease": 2.0, "scale": None, "rate": 12.0,
                     "pushes": None, "push": 2, "edge": None, "seed": 1, "close": None, "slivers": False,
                     "strokes": None, "show": None}}
STROKES = {"pitch": 9.0, "length": 140.0, "far": 24.0, "time": 1.0, "grain": 0.35}   # px at 1080; seconds; a share
SHOW = {"grow": 4.0}                                                                   # px at 1080
EDGE = {"color": "#3a383d", "width": 4.0, "grain": 0.45, "rag": 4.0}
WAKE = {"speed": 0.5, "reach": None, "dir": None, "spread": 360.0, "swell": None, "fill": None,   # swell, fill: the
        "colour": None, "during": None}
#                                                                         entry's unless the source says
SOURCES = 32                    # the most wake sources (mkr-post fx/turn.rs)
ANGLES = 4096                   # the most direction steps over all of an entry's sweeps


def _fx():
    from . import framefx as FX         # framefx imports this module: its helpers are there by the time this runs
    return FX


def normalize(spec, out, palette, what):
    """A turn entry's own keys checked and filled in, in place (`out` has the kind's defaults under `spec`)."""
    FX = _fx()
    ink = out["ink"]
    if not (isinstance(ink, (list, tuple)) and len(ink) == 2):
        raise FX.FxError(f"{what}: ink = {ink!r}: expected [dark, light] (luma: a pixel darker than `dark` is all line, "
                         f"one lighter than `light` none)")
    out["ink"] = [FX._num(ink[0], f"{what} ink", 0.0, 1.0), FX._num(ink[1], f"{what} ink", 0.0, 1.0)]
    if out["ink"][1] <= out["ink"][0]:
        raise FX.FxError(f"{what}: ink = {out['ink']}: the light end must be above the dark one")
    out["swell"] = FX._num(out["swell"], f"{what} swell", 0.0, 10.0)
    out["fill"] = FX._num(out["fill"], f"{what} fill", 0.0, 4.0)
    out["ease"] = FX._num(out["ease"], f"{what} ease", 0.1, 8.0)
    if out["scale"] is not None:                 # swell and fill in metres, seen at this point's depth on each frame
        at = _point(out["scale"], f"{what} scale")
        if at["mode"] != "point":
            raise FX.FxError(f"{what}: scale = {out['scale']!r}: a world point [x, y, z] or {{point = \"<mk q "
                             f"expression>\"}} (swell and fill are metres at its depth)")
        out["scale"] = at
    out["rate"] = FX._num(out["rate"], f"{what} rate", 1.0, 120.0)
    out["push"] = FX._num(out["push"], f"{what} push", 1, 60, integer=True)
    out["seed"] = FX._num(out["seed"], f"{what} seed", 0, 2 ** 31 - 1, integer=True)
    if out["close"] is not None:
        out["close"] = FX._num(out["close"], f"{what} close")
    if not isinstance(out["slivers"], bool):
        raise FX.FxError(f"{what}: slivers = {out['slivers']!r}: true or false")
    if out["slivers"] and out["close"] is None:
        raise FX.FxError(f"{what}: slivers = true closes the page's gaps by the `close`: give the close")
    if out["pushes"] is not None:
        p = out["pushes"]
        if not (isinstance(p, (list, tuple)) and p):
            raise FX.FxError(f"{what}: pushes = {p!r}: expected [t, ...] (clip seconds)")
        out["pushes"] = sorted(FX._num(x, f"{what} pushes") for x in p)
    e = out["edge"]
    if e is not None and not isinstance(e, dict):
        raise FX.FxError(f"{what}: edge = {e!r}: expected {{color, width, grain, rag}}")
    e = {**EDGE, **(e or {})}
    extra = sorted(set(e) - set(EDGE))
    if extra:
        raise FX.FxError(f"{what} edge: unknown {extra} (known: {sorted(EDGE)})")
    out["edge"] = {"color": FX._colour(e["color"], palette, f"{what} edge color"),
                   "width": FX._num(e["width"], f"{what} edge width", 0.0, 64.0),
                   "grain": FX._num(e["grain"], f"{what} edge grain", 0.0, 1.0),
                   "rag": FX._num(e["rag"], f"{what} edge rag", 0.0, 64.0)}
    w = out.get("wake")
    if not (isinstance(w, (list, tuple)) and w):
        raise FX.FxError(f"{what}: give `wake`, the sources the lines wake from: [{{at, t, speed, reach, dir, "
                         f"spread}}, ...]")
    if len(w) > SOURCES:
        raise FX.FxError(f"{what}: {len(w)} wake sources (at most {SOURCES})")
    st = out["strokes"]
    if st is True:
        st = {}
    if st is not None and st is not False:
        if not isinstance(st, dict):
            raise FX.FxError(f"{what}: strokes = {st!r}: true or {{{', '.join(STROKES)}}}")
        extra = sorted(set(st) - set(STROKES))
        if extra:
            raise FX.FxError(f"{what} strokes: unknown {extra} (known: {', '.join(STROKES)})")
        st = {**STROKES, **st}
        out["strokes"] = {"pitch": FX._num(st["pitch"], f"{what} strokes pitch", 2.0, 200.0),
                          "length": FX._num(st["length"], f"{what} strokes length", 4.0, 4000.0),
                          "far": FX._num(st["far"], f"{what} strokes far", 0.0, 2000.0),
                          "time": FX._num(st["time"], f"{what} strokes time", 0.0, 600.0),
                          "grain": FX._num(st["grain"], f"{what} strokes grain", 0.0, 1.0)}
    else:
        out["strokes"] = None
    out["show"] = _show(out["show"], what)
    out["wake"] = [_source(s, out, f"{what} wake {j}") for j, s in enumerate(w)]
    n = sum(len(_angles(out, s)) for s in out["wake"] if s["dir"] is not None)
    if n > ANGLES:
        raise FX.FxError(f"{what}: its sweeps take {n} steps of direction (at most {ANGLES}): fewer or shorter sweeps")


def _show(v, what):
    """`show`: None, or [{on, from, grow}]: the objects whose face is the other look whole from clip second `from`."""
    FX = _fx()
    from . import onquad as OQ
    if v is None:
        return None
    if not (isinstance(v, (list, tuple)) and v):
        raise FX.FxError(f"{what}: show = {v!r}: expected [{{on = \"<object>\", from, grow}}, ...]")
    out = []
    for j, r in enumerate(v):
        w = f"{what} show {j}"
        if not isinstance(r, dict) or "on" not in r or "from" not in r:
            raise FX.FxError(f"{w} = {r!r}: expected {{on = \"<object>\", from = <clip second>, grow = <px>}}")
        extra = sorted(set(r) - {"on", "from", "grow"})
        if extra:
            raise FX.FxError(f"{w}: unknown {extra} (known: on, from, grow)")
        on = OQ.normalize(r["on"], w)
        out.append({"on": on, "from": FX._num(r["from"], f"{w} from"),
                    "grow": FX._num(r.get("grow", SHOW["grow"]), f"{w} grow", 0.0, 256.0)})
    if len(out) > SOURCES:
        raise FX.FxError(f"{what}: {len(out)} regions in `show` (at most {SOURCES})")
    return out


def show_keys(fx, j):
    """The point layer keys of region j's box (its corners and a point a metre above the first)."""
    from . import onquad as OQ
    return [f"x{fx['index']}r{j}q{k}" for k in range(OQ.CORNERS + 1)]


def _point(at, what):
    """A place: a world point ([x, y, z], an expression, {point = ...}) or a point of the frame (FX._center)."""
    FX = _fx()
    if isinstance(at, str):
        return {"mode": "point", "expr": at}
    if isinstance(at, (list, tuple)) and len(at) == 3:
        return {"mode": "point", "expr": "Vector((%r, %r, %r))" % tuple(FX._num(v, what) for v in at)}
    return FX._center(at, what)


def _source(s, fx, what):
    FX = _fx()
    if not isinstance(s, dict):
        raise FX.FxError(f"{what} = {s!r}: expected {{at, t, speed, reach, dir, spread, swell, fill}}")
    extra = sorted(set(s) - set(WAKE) - {"at", "t"})
    if extra:
        raise FX.FxError(f"{what}: unknown {extra} (known: at, t, {', '.join(WAKE)})")
    for k in ("at", "t"):
        if k not in s:
            raise FX.FxError(f"{what}: `{k}` is required")
    out = {**WAKE, **s}
    out["at"] = _point(s["at"], f"{what} at")
    out["t"] = FX._num(s["t"], f"{what} t")
    out["speed"] = FX._num(out["speed"], f"{what} speed", 1e-4, 100.0)
    if out["reach"] is not None:
        out["reach"] = FX._num(out["reach"], f"{what} reach", 0.0, 100.0)
    out["spread"] = FX._num(out["spread"], f"{what} spread", 0.0, 360.0)
    out["swell"] = fx["swell"] if out["swell"] is None else FX._num(out["swell"], f"{what} swell", 0.0, 10.0)
    out["fill"] = fx["fill"] if out["fill"] is None else FX._num(out["fill"], f"{what} fill", 0.0, 4.0)
    if out["colour"] is not None and fx["strokes"] is None:
        raise FX.FxError(f"{what}: colour = {out['colour']!r} is the strokes' time: give the effect `strokes`")
    st = fx["strokes"]
    out["colour"] = (0.0 if st is None else st["time"]) if out["colour"] is None \
        else FX._num(out["colour"], f"{what} colour", 0.0, 600.0)
    if out["dir"] is not None:
        out["dir"] = FX._keys(out["dir"], f"{what} dir")
    d = out["during"]
    if d is not None:
        if not (isinstance(d, (list, tuple)) and d and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in d)):
            raise FX.FxError(f"{what}: during = {d!r}: expected [[from, to], ...] (clip seconds the source acts in)")
        out["during"] = [[FX._num(a, f"{what} during"), FX._num(b, f"{what} during")] for a, b in d]
    return out


def acts(src, t):
    """Whether wake source `src` acts at clip second `t` (its `during` spans, from inclusive, to exclusive)."""
    return src["during"] is None or any(a <= t < b for a, b in src["during"])


def points(fx):
    """[(key, expression)]: the wake sources' points projected through the camera of the shot in the cut on every
    frame of the span (x<i>w<j>), each `show` object's box corners (x<i>r<j>q0 .. q8), and the scale's (x<i>s)."""
    from . import onquad as OQ
    out = [(f"x{fx['index']}w{j}", s["at"]["expr"]) for j, s in enumerate(fx["wake"]) if s["at"]["mode"] == "point"]
    for j, r in enumerate(fx.get("show") or []):
        out += list(zip(show_keys(fx, j), OQ.box_points(r["on"]["object"])))
    return out + ([] if fx["scale"] is None else [(f"x{fx['index']}s", fx["scale"]["expr"])])


def layer_key(fx):
    """The key of the other look's layer (bare/<key>/): the shot in the cut in its own look, nothing hidden."""
    return f"x{fx['index']}"


def step_time(fx, t):
    """Clip second `t` on the step grid: the start of the step that holds it (a second truncated to four decimals, as
    a frame's is written, is the step it truncates)."""
    r = fx["rate"]
    return math.floor(t * r + 2e-3) / r


def clock(fx, t):
    """The turn's clock at clip second `t` (seconds, the sources' time): the step that holds `t`, or with `pushes` the
    clock run up to each push over `push` steps from the step that holds it, held between them (before the first push
    the effect's own start)."""
    s = step_time(fx, t)
    if fx["pushes"] is None:
        return s
    r, prev = fx["rate"], fx["from"]
    for p in fx["pushes"]:
        q = step_time(fx, p)
        if s < q:
            return prev
        n = round((s - q) * r)                   # steps since the push's own
        if n + 1 < fx["push"]:
            return prev + (q - prev) * (n + 1) / fx["push"]
        prev = q
    return prev


def closed(fx, t):
    """Whether the whole frame shows the other look at clip second `t` (from the step that holds `close`)."""
    return fx["close"] is not None and step_time(fx, t) >= step_time(fx, fx["close"])


def _angles(fx, s):
    """A sweep's direction (degrees) on each step from its `t` to the effect's end."""
    FX = _fx()
    r = fx["rate"]
    n = max(1, int(math.ceil((fx["to"] - s["t"]) * r)) + 1)
    return [FX.strength({"strength": s["dir"]}, s["t"] + i / r) for i in range(n)]


def angles(fx):
    """[(first index, count)] per source into the flat table of all sweeps' directions (radians), and the table."""
    spans, flat = [], []
    for s in fx["wake"]:
        if s["dir"] is None:
            spans.append((0, 0))
            continue
        a = _angles(fx, s)
        spans.append((len(flat), len(a)))
        flat += [math.radians(v) for v in a]
    return spans, flat
