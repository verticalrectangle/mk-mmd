r"""text: kinetic type on surfaces, rendered by EEVEE with no Python at render time (docs/design.md: Text).

Every [[text]] becomes one object: a geometry-nodes modifier (String to Curves -> Fill Curve) under the owner of its
surface, with a palette-coloured emissive material. What changes over time is keyed on node inputs (a number, the
typewriter's ramp, a blink gain), never driven by handlers, so `mk render` needs nothing but the saved .blend. Fonts
are packed into the .blend.

[[text]] keys (times in clip seconds; lengths in metres)
  name = "gantry_left"      object name (required, unique); [[key]] can target it (hide_render, location, ...)
  on = "road:gantry1_panel1"   a card surface, `<set or prop>:<surface>` (use.surface: centre, normal, up, size); the
                            surface name may be left out when the owner has exactly one
  mount = "car", at = [x, y, z], facing = [x, y, z], up = [0, 0, 1], box = [w, h]
                            free placement instead of `on`: panel centre `at` in the mount's frame (a set, prop or
                            object name; default the world), the direction the text faces, the direction of its top
                            edge, and the panel size to fit and align in (without a box, text is placed around `at`).
                            `box` also narrows a surface's panel
  text = "LINE ONE\nLINE TWO"   the string (a list of lines also works)
  value = {keys = [[t, v], ...], format = "{:.0f} MPH", interp = "BEZIER"}   a number keyed over time instead of
                            `text`; format: literal text around one {:[0][width][.decimals][f|d]} field
  font = "overpass_bold"    asset registry slug (kind font) or a font file; default Blender's built-in font
  size = 0.18               cap height; fit = 0.85  the ink of the widest string the text will ever show fills at
                            most this share of the panel (also the margin text aligns in; default 0.9). Give one
                            (size alone does not shrink to fit; both: size is the largest cap height fit allows)
  align = "left" | "center" | "right", valign = "top" | "middle" | "bottom"   (align may carry both words)
  offset = [u, v]           shift along the panel's right and up axes
  color = "text"            palette slot or #hex (slot:slot:t mixes two); glow = 1.0  emission strength;
                            lit = 1.0  how much of the scene's light the letters also reflect (0: flat ink)
  depth = 0.0               extrusion toward the viewer; lift = 0.002  distance in front of the surface
  tracking = 1.0            character spacing; word_spacing = 1.0  gap between words; leading = 1.5  line pitch / cap
                            height
  reveal = {from = t, to = t}   typewriter: first character at `from`, last at `to` (spaces cost no time)
  blink = {period = 1.0, duty = 0.5, low = 0.0, phase = 0.0, from, to}   emission gain steps on and off
  flicker = {amount = 0.5, rate = 12.0, dips = 0.25, seed = 1, from, to}  failing-tube dips in the emission gain
  fade = [[t, gain], ...]   keyed multiplier on the emission (a dash waking up, a sign switching on); linear, or
                            {keys, interp}
  ghost = true | 0.10 | {strength, text, color}   unlit segments behind the lit ones (display fonts): every letter and
                            digit of the widest string as an 8, a faint hint: `strength` is their brightness as a share
                            of the lit ones as displayed (default 0.10), colour the text's pulled halfway to muted
  halo = true | {strength, size}   a slight glow bleeding past the lit edges (additive copies of the lit shapes around
                            them): `strength` the share of the lit emission it adds (0.3), `size` how far it reaches,
                            in cap heights (0.04)
  haze = false | {distance, cap}   aerial perspective; text on a highway set fades into the road's haze by default
  back = true               the text on the back of the surface (the outer side of a pane): the frame turns about `up`
                            so it still reads correctly from behind
  kinetic = {...}           keyed motion of one text (arrival, letter spread, weight, drip, recolour, when it is on
                            screen), built from keys by `lyrics` below or written by hand; core/typefx.py lists the keys
  lyrics = {timeline = "audio/timeline.json", line = 3, words = [1, 4], style = "pop", from = t, to = t, ...}
                            one text per sung word, read from the timeline (never printed anywhere), each with its own
                            `kinetic` keys; the entry's placement and look keys go to every word: build/wordtype.py
  calls = {words = ["ハイ！", "オイ！"], lane = "kick", style = "slam", hold = 1.2, ...}   words of the entry's own
                            (shouts, fan calls: never the song's), one text per hit of `times` or a lane of the [audio]
                            hits file, round-robin, with the lyric machinery's arrival, layout, recycle and cycled looks:
                            build/calltype.py
  blocks = {hits = {lane = "kick", move = "jump"}, ...}   the text (or, with lyrics style "blocks", the sung words) as 3D
                            toy alphabet blocks, one object per letter: build/blocktype.py
  backing = {color = "rose", pattern = "stripe", ...}   a strip of tape behind the text (core/typefx.py): it is the
                            text's ink box plus a margin, moves with the word and fades with its opacity
  outline = {color = "text", width = 0.05, alpha = 0.5}   a soft ring of another colour behind the letters (width in em)
                            so they read on any background; it moves and fades with the word
  ink = {...}               handwriting on a surface: build/ink.py
  screen = true | {anchor = "top", side = "left", margin = 0.04, height = 0.25, width = 1.0}   type of the PICTURE, not of the
                            scene: laid over the finished frame of whichever shot is cutting (a second pass of
                            mkmmd/blender/styles.py, kept as `screen/<frame>.png` for `mk post`), measured in frame
                            heights from the picture's centre (x right, y up; `size`, `box`, `at`, `offset` too), so it
                            is placed once for every shot and both outputs; the band is the margin-inset frame (anchor: a
                            strip of `height` at the top, bottom or middle; side: against the left or right margin,
                            `width` the share of the room). Needs no surface
  knockout = true           screen type reversed out of a silhouette shot (the figure's ink on the colour, the colour on
                            the figure; with no strip or ring); in any other shot it is ordinary screen type
  negative = true           screen type as a photographic negative: the picture under its glyphs is inverted (out = bg * (1 - a)
                            + (1 - bg) * a, `a` the glyph's antialiased coverage), the colour of the text unused. Its
                            coverage is a layer of its own (`negative/<frame>.png`), laid by `mk post` after the ordinary
                            screen type, so the two coexist; overlapping negative type is one coverage (inverted once).
                            Needs `screen`; refused with `knockout`, `backing` or `outline` (core/screentype.negative_spec)
  aspect.<output> = {...}   an output's own version of the entry: its keys laid over the entry's (tables merge, anything
                            else is replaced). An entry with `screen` or `aspect` is built once per output (objects end
                            `@<output>` when the project has several, rendered for that output only)
  extends = "name", abstract = true   an entry that is the named entry with its own keys laid over it; an `abstract` entry
                            is only a base and is never built (a look that eight lyric lines share is written once)
The text frame is the card's: x right (up x normal), y up, z out of the surface; screen type's is the picture's."""
import hashlib
import json
import os

from ...core import crafttype as CRT
from ...core import palette as PAL
from ...core import screentype as SR
from ...core import typefx as FX
from ...core import typeset as T
from .. import keys as K
from . import BuildError

EXT = "mkmmd.blender.scn_ext_type"      # the makers of the type parts (Blender's modelling: fonts, trees, materials)

KNOWN = {"name", "on", "mount", "at", "facing", "up", "box", "text", "value", "font", "size", "fit", "align", "valign",
         "offset", "color", "glow", "lit", "depth", "lift", "tracking", "word_spacing", "leading", "reveal", "blink",
         "flicker", "fade", "ghost", "halo", "haze", "back", "kinetic", "lyric", "backing", "outline", "screen", "knockout",
         "negative",
         "blocks", "_aspect", "_multi", "_shot", "_path"}
MAX_NAME = 50                  # bytes of a text's name in UTF-8 (a kana takes 3): Blender keeps 63 and `mk_text_` takes 8
LIFT = 0.002                    # m in front of the surface
FONT_EXT = (".ttf", ".otf", ".ttc", ".pfb", ".pfm")


# ------------------------------------------------------------------------------------------------------ inputs
def _registry(ctx):
    root = os.path.expanduser(ctx.assets or "~/mk-assets")
    path = os.path.join(root, "registry.json")
    if not os.path.exists(path):
        return root, {}
    with open(path, encoding="utf-8") as fh:
        return root, {e["slug"]: e for e in json.load(fh)}


def font_path(ctx, ref):
    """The font file of a registry slug or a file (`ref` not empty)."""
    ref = str(ref)
    if any(c in ref for c in "/\\~") or os.path.splitext(ref)[1].lower() in FONT_EXT:
        path = ctx.path(ref)
    else:
        root, reg = _registry(ctx)
        e = reg.get(ref)
        if e is None or e.get("kind") != "font":
            fonts = sorted(s for s, x in reg.items() if x.get("kind") == "font")
            raise BuildError(f"font {ref!r}: not a font file and not a font in the asset registry (have {fonts})")
        path = e["path"] if os.path.isabs(e["path"]) else os.path.join(root, e["path"])
    if not os.path.exists(path):
        raise BuildError(f"font {ref!r}: {path} does not exist")
    return path


def _font_files(ctx, *refs):
    """The font files `refs` name (a part's `files`); one that does not resolve is the maker's error to raise."""
    out = []
    for r in refs:
        if r:
            try:
                out.append(font_path(ctx, r))
            except BuildError:
                pass
    return out


def key_name(table):
    """A part's name made of its table (a string that may be a sung word never names a file)."""
    return hashlib.sha1(json.dumps(table, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]


def hexof(palette, c):
    """Slot name or '#rrggbb' -> '#rrggbb'; 'slot:slot:t' mixes two slots (t = share of the second)."""
    if isinstance(c, str) and c.count(":") == 2:
        a, b, t = c.split(":")
        return PAL.mix(PAL.resolve(a, palette), PAL.resolve(b, palette), float(t))
    return PAL.resolve(c, palette)


def rgb(palette, c):
    """Linear RGB tuple of a slot or hex."""
    return tuple(x * 1.0 for x in PAL.linear(hexof(palette, c)))

def _mount(ctx, name):
    if not name:
        return None
    if name in ctx.props:
        return ctx.props[name].root
    if name in ctx.sets:
        return ctx.sets[name].root
    ob = ctx.sc.objects.get(name)
    if ob is None:
        raise BuildError(f"mount {name!r}: no prop, set or object of that name")
    return ob


def _output_size(ctx, output):
    """(w, h) pixels of a project output."""
    for o in ctx.project.get("outputs") or []:
        if o["name"] == output:
            return int(o["size"][0]), int(o["size"][1])
    sc = ctx.sc.scene
    return int(sc.render.resolution_x), int(sc.render.resolution_y)


def _place(ctx, spec):
    """Where the text goes: parent object, its parent-inverse (None = identity), the frame (4x4, in the parent's frame
    or the world), the panel (w, h) or None, the owner (kind, name) and a label. Screen type has no parent: it stands on the
    plane z = 0 of the world, one unit per frame height (docs/design.md: Text, Screen type)."""
    name = spec["name"]
    screen = SR.screen_spec(spec)
    if screen is not None:
        clash = [k for k in ("on", "mount", "facing", "up") if spec.get(k) is not None]
        if clash:
            raise BuildError(f"text {name!r}: screen text is placed in frame heights (`at`, `box`, `screen = {{anchor, "
                             f"margin, height}}`); drop {clash}")
        output = spec.get("_aspect")
        if output is None:
            raise BuildError(f"text {name!r}: screen text is built per output (the text stage sets that up)")
        at, box = SR.panel(screen, _output_size(ctx, output), spec.get("at"), spec.get("box"))
        F = T.surface_matrix((at[0], at[1], 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), float(spec.get("lift", 0.0)))
        return None, None, F, tuple(box), ("screen", output), f"screen@{output}"
    lift = float(spec.get("lift", LIFT))
    if spec.get("on"):
        ref = str(spec["on"])
        owner, _, sname = ref.partition(":")
        if owner in ctx.props:
            kind, o = "prop", ctx.props[owner]
        elif owner in ctx.sets:
            kind, o = "set", ctx.sets[owner]
        else:
            raise BuildError(f"text {name!r}: on {ref!r}: no prop or set {owner!r} (props {sorted(ctx.props)}, sets "
                             f"{sorted(ctx.sets)})")
        surfaces = o.card.get("use", {}).get("surface", [])
        names = [s["name"] for s in surfaces]
        if sname:
            s = next((s for s in surfaces if s["name"] == sname), None)
            if s is None:
                raise BuildError(f"text {name!r}: {kind} {owner!r} has no surface {sname!r} (has {names})")
        elif len(surfaces) == 1:
            s = surfaces[0]
        else:
            raise BuildError(f"text {name!r}: on {ref!r}: {kind} {owner!r} has " +
                             (f"{len(surfaces)} surfaces, name one ({names})" if surfaces else "no surfaces"))
        normal = [-float(v) for v in s["normal"]] if spec.get("back") else s["normal"]      # back: the other side
        F = T.surface_matrix(s["center"], normal, s.get("up", (0.0, 0.0, 1.0)), lift)
        panel = tuple(float(v) for v in (spec.get("box") or s["size"]))
        parent, inverse = o.root, None
        carrier = ctx.sc.objects.get(s["object"]) if s.get("object") else None
        if carrier is not None and carrier.parent == o.root:     # the surface rides an object of its own
            parent = carrier
            inverse = (carrier.matrix_parent_inverse @ carrier.matrix_basis).inverted()
        return parent, inverse, F, panel, (kind, owner), f"{owner}:{s['name']}"
    if spec.get("facing") is None:
        raise BuildError(f"text {name!r}: give `on` (a card surface) or `facing` (free placement with `at`)")
    F = T.surface_matrix(spec.get("at", (0.0, 0.0, 0.0)), spec["facing"], spec.get("up", (0.0, 0.0, 1.0)), lift)
    panel = tuple(float(v) for v in spec["box"]) if spec.get("box") else None
    mount = spec.get("mount")
    kind = "prop" if mount in ctx.props else "set" if mount in ctx.sets else "object"
    return _mount(ctx, mount), None, F, panel, (kind, mount), f"{mount or 'world'}@{list(spec.get('at', (0, 0, 0)))}"


def _content(ctx, spec):
    """(strings the text can show, number info or None). Number info: {nf, keys, interp}."""
    name = spec["name"]
    if ("text" in spec) == ("value" in spec):
        raise BuildError(f"text {name!r}: give exactly one of `text` and `value`")
    if "text" in spec:
        t = spec["text"]
        t = "\n".join(str(x) for x in t) if isinstance(t, list) else str(t)
        if not t.strip():
            raise BuildError(f"text {name!r}: the text is empty")
        return [t], None
    v = spec["value"]
    if not isinstance(v, dict) or not v.get("keys"):
        raise BuildError(f"text {name!r}: value needs keys = [[t, v], ...]")
    keys = sorted((float(t), float(x)) for t, x in v["keys"])
    nf = T.parse_format(v.get("format", "{:.0f}"))
    vals = [x for _, x in keys]
    interp = v.get("interp", "BEZIER")
    if interp not in K.INTERP:
        raise BuildError(f"text {name!r}: value interp {interp!r} must be one of {sorted(K.INTERP)}")
    return T.candidate_strings(min(vals), max(vals), nf), {"nf": nf, "keys": keys, "interp": interp}


def _one(ctx, coll, spec, cache):
    name = spec.get("name")
    if not name:
        raise BuildError("[[text]] needs a name")
    unknown = sorted(set(spec) - KNOWN)
    if unknown:
        raise BuildError(f"text {name!r}: unknown keys {unknown} (known: {sorted(KNOWN)})")
    SR.negative_spec(spec)                          # a TextError for a misuse: the stage names the text
    nbytes = len(name.encode("utf-8"))          # Blender cuts a name at 63 bytes: two texts would end up sharing one
    if nbytes > MAX_NAME:
        raise BuildError(f"text {name!r}: the name takes {nbytes} bytes (UTF-8: a kana or kanji takes 3), over {MAX_NAME} "
                         "(Blender keeps 63 of an object's and its node group adds a prefix); a lyric word's is "
                         "<name>_l<line>w<word>[_<shot>][@<output>], a call's <name>_c<hit>[@<output>]")
    if ctx.sc.objects.get(name) is not None:
        raise BuildError(f"text {name!r}: an object of that name exists already")
    FX.kinetic_spec(spec)                           # checked here, in the order a build always checked them
    FX.backing_spec(spec)
    FX.outline_spec(spec)
    parent, inverse, F, panel, owner, label = _place(ctx, spec)
    place = ([[float(v) for v in r] for r in F], list(panel) if panel else None, list(owner), label, parent is not None)
    haze_set = (next((s for s in ctx.data.get("set", []) if s.get("name") == owner[1]), None)
                if owner[0] == "set" else None)
    ob, info, _states = ctx.sc.part("text", name, f"{EXT}:make_text", ctx.sc, ctx, coll, spec, place,
                           table={"spec": spec, "place": place, "haze": haze_set},
                           files=ctx.files(spec, *_font_files(ctx, spec.get("font"))), palette=ctx.palette,
                           makers=[f"{EXT}:make_text", _capture(spec)])
    if parent is not None:                          # the part is made where it stands in its owner: the owner carries it
        ob.parent = parent
        if inverse is not None:
            ob.matrix_parent_inverse = inverse
    ctx.texts = getattr(ctx, "texts", {})
    ctx.texts[name] = ob
    return info


def _measure_fn(ctx, coll, cache, spec):
    """callable(string[, font[, tracking]]) -> {w, y0, y1, cap}: the ink box of a string at em size 1 in the font (the entry's,
    or the registry slug / file `font`) and tracking (the entry's, or `tracking`), word spacing and leading of `spec`
    (centred), for the lyrics stage's layouts: each a data part (scn_ext_type.measure). Nothing about the string reaches
    an error message."""
    words = float(spec.get("word_spacing", 1.0))
    leading = float(spec.get("leading", 1.5))

    def measure(s, font=None, tracking=None):
        ref = spec.get("font") if font is None else font
        tr = float(spec.get("tracking", 1.0)) if tracking is None else float(tracking)
        table = {"font": ref, "tracking": tr, "words": words, "leading": leading, "s": s}
        b = ctx.sc.part("measure", key_name(table), f"{EXT}:measure", ctx.sc, ctx, coll, ref, tr, words, leading, s,
                        table=table, files=_font_files(ctx, ref), makers=[f"{EXT}:measure"])
        if b is None:
            raise T.TextError("the font draws nothing for one of the words")
        return b

    return measure

def _capture(spec):
    """The maker's capture of a kinetic word (scn_ext_type.make_text names it): a screen word's prototypes and per-island
    matrices (screentype_capture), a world word's by-frame object-space mesh (worldtype_capture)."""
    return ("mkmmd.blender.screentype_capture:capture" if SR.screen_spec(spec) is not None
            else "mkmmd.blender.worldtype_capture:capture")


def native_refuses(ctx):
    """Why the native build cannot build this project's text (from the tables alone), or None: a text with both `value`
    and `reveal` (their states are captured apart, not as a product), and a screen word that the native screen type
    refuses (`mkmmd.native.screentype.refuses`: drip, an orbit tracking an object, bend with tracking / wobble /
    weight), each look a word of the entry can take (`_looks`).
    Drip is refused on any text (its letters fall by Blender's Random Value numbers). A bad table is the stage's own
    error, not a refusal."""
    from ...native import screentype as ST
    try:
        for s in SR.resolve_entries(ctx.data.get("text", [])):
            for _asp, v in SR.per_output(s, _outputs(ctx)):
                name = v.get("name", "?")
                if v.get("value") is not None and v.get("reveal") is not None:
                    return f"text {name!r}: value and reveal together (their states are captured apart, not as a product)"
                screen = SR.screen_spec(v) is not None
                for kin, outline, reveal in _looks(v):
                    why = ST.refuses(kin, outline, reveal) if screen else ST.refuses({"drip": kin.get("drip")})
                    if why:
                        return f"text {name!r}: {why}"
    except ValueError:                                # TextError, LyricsError, WobbleError: the stage reports them
        return None
    return None


def _looks(v):
    """[(kin, outline, reveal)]: what `screentype.refuses` reads of each look a kinetic word of the entry `v` can take,
    from its tables (lyrics and calls: as core.wordtype._expand gives its words: the entry's look, the `punch` and
    `write` tables' looks; Tracking with a spread, as every call's; Weight from a weight table; the ring layout's
    tracked centre and bend; Reveal for the `type` style); a plain text's own `kinetic` (Weight and Tracking when their
    keys vary). [] for a text that is not kinetic."""
    from ...core import calltype as CT
    from ...core import typering as TR
    lyrics, calls = v.get("lyrics"), v.get("calls")
    if lyrics is None and calls is None:
        kin = FX.kinetic_spec(v)
        outline = FX.outline_spec(v)
        if kin is None:
            if outline is None and FX.backing_spec(v) is None:
                return []
            kin = {}
        kin = {k: x for k, x in kin.items() if k not in ("weight", "tracking") or len({y for _, y in x}) > 1}
        return [(kin, outline is not None, v.get("reveal") is not None)]
    if not isinstance(lyrics if lyrics is not None else calls, dict):
        return []
    lyr = lyrics if lyrics is not None else {k: calls[k] for k in CT.LOOK if k in calls}
    lay = lyr.get("layout", "same")
    lay = lay if isinstance(lay, dict) else {"kind": lay}
    ring = lay.get("kind") == "ring"
    spread = lyr.get("spread", True)                   # core.wordtype: Tracking keys 1 + k * spread (0.07..0.34 em)
    k = 0.0 if spread is False else float((spread if isinstance(spread, dict) else {}).get("scale", 1.0))
    tracking = k * 0.34 > 1e-9                         # at or under _is_const's 1e-9 at the largest spread: constant
    styles = lyr.get("style")
    typed = "type" in (styles if isinstance(styles, (list, tuple)) else [styles])
    base = {"drip": lyr.get("leave") == "drip",
            "orbit": {"track": ring and TR.is_target(lay.get("center"))},
            "bend": ring and lay.get("bend", True)}
    out = []
    for look in [None] + [lyr.get(k) for k in ("punch", "write") if isinstance(lyr.get(k), dict)]:
        mine = lambda key: look is not None and key in look        # noqa: E731
        outline = None if v.get("knockout") else (look["outline"] if mine("outline") else v.get("outline"))
        kin = dict(base, wobble=(look["wobble"] if mine("wobble") else lyr.get("wobble")) not in (None, False))
        if (look.get("weight") if look is not None else None) is not None or lyr.get("weight") is not None:
            kin["weight"] = True
        if tracking:
            kin["tracking"] = True
        reveal = typed or (look is not None and ("type" == look.get("style") or bool(look.get("reveal"))))
        out.append((kin, FX.outline_spec({"outline": outline}) is not None, reveal))
    return out


def _outputs(ctx):
    return [o["name"] for o in (ctx.project.get("outputs") or [])] or ["main"]


def _fly(ctx, ob, path):
    """Key a text object's location along `path` [[t, [x, y, z]], ...] (clip seconds, world points; LINEAR, held
    outside): a lyric bullet coming in, passing its mark on its onset and going on."""
    from .. import keys as K
    if ob.parent is not None:
        raise BuildError(f"text {ob.name!r}: a flying word has no mount")
    frames = [ctx.frame(float(t)) for t, _ in path]
    for i in range(3):
        K.key_prop(ob, "location", frames, [float(p[i]) for _, p in path], index=i, interp="LINEAR")


def run(ctx):
    try:                                                  # `extends` / `abstract`: a look shared by several entries
        specs = SR.resolve_entries(ctx.data.get("text", []))
    except T.TextError as e:
        raise BuildError(str(e)) from None
    for s in specs:
        if s.get("under") is not None and not CRT.is_craft(s):
            raise BuildError(f"text {s.get('name', '?')!r}: under = true is for craft type (`craft = {{kind = ...}}`), "
                             "which mk post draws; type built here is laid over the frame effects")
    specs = [s for s in specs if not CRT.is_craft(s)]   # craft type is drawn by mk post (mkmmd/crafttype.py)
    if not specs:
        return {}
    coll = ctx.sc.make("collection", "Text")
    cache = {"fonts": {}, "measure": {}, "kmats": {}, "cover": {}}
    ctx.type_cache = cache                          # what the type parts' makers share in this build (scn_ext_type)
    outputs = _outputs(ctx)
    out = {}
    try:
        for spec in specs:
            if spec.get("ink") is not None:               # handwriting ink on a surface: build/ink.py
                from . import ink as INK
                out[spec.get("name", "ink")] = INK.build(ctx, coll, spec)
                ctx.log("ink", spec.get("name", "ink"), out[spec.get("name", "ink")].get("strokes"))
                continue
            try:                                          # `screen` / `aspect.<output>`: one set of objects per output
                variants = SR.per_output(spec, outputs)
            except T.TextError as e:
                raise BuildError(f"text {spec.get('name', '?')!r}: {e}") from None
            for asp, vspec in variants:
                suffix = f"@{asp}" if asp is not None and len(outputs) > 1 else ""
                if asp is not None:
                    vspec = {**vspec, "_aspect": asp, "_multi": len(outputs) > 1}
                from . import blocktype as BTB          # toy alphabet blocks, one object per letter: build/blocktype.py
                if BTB.is_blocks(vspec):
                    out[f"{vspec['name']}{suffix}"] = BTB.build(ctx, coll, vspec, suffix, cache)
                    continue
                if vspec.get("lyrics") is not None:       # lyric type: one text per word, built from the timeline
                    from . import wordtype as LYB
                    report = {}
                    try:
                        subs = LYB.expand(ctx, vspec, _measure_fn(ctx, coll, cache, vspec), report)
                    except T.TextError as e:
                        raise BuildError(f"text {vspec.get('name', '?')!r}: {e}") from None
                    out[f"{vspec['name']}{suffix}"] = {"lyrics": report}
                elif vspec.get("calls") is not None:      # calls: words of the entry's own, one text per hit
                    from . import calltype as CLB
                    report = {}
                    try:
                        subs = CLB.expand(ctx, vspec, _measure_fn(ctx, coll, cache, vspec), report)
                    except T.TextError as e:
                        raise BuildError(f"text {vspec.get('name', '?')!r}: {e}") from None
                    out[f"{vspec['name']}{suffix}"] = {"calls": report}
                else:
                    subs = [vspec]
                for sub in subs:
                    if suffix:
                        sub = {**sub, "name": f"{sub.get('name', '?')}{suffix}"}
                    name = sub.get("name", "?")
                    try:
                        out[name] = _one(ctx, coll, sub, cache)
                        if sub.get("_path"):                  # a lyric bullet: the panel flies past its mark
                            _fly(ctx, ctx.sc.objects[name], sub["_path"])
                    except T.TextError as e:
                        raise BuildError(f"text {name!r}: {e}") from None
                    except BuildError as e:
                        if not str(e).startswith("text "):
                            raise BuildError(f"text {name!r}: {e}") from None
                        raise
                ctx.log("text", f"{vspec.get('name', '?')}{suffix}",
                        f"{len(subs)} object(s)" if len(subs) != 1 else out[subs[0]["name"] + suffix]["on"])
    finally:
        for m in cache["measure"].values():         # the makers' throwaway measuring objects (Blender's build only)
            m.close()
        del ctx.type_cache
    ctx.sc.update()
    return out
