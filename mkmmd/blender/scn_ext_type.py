"""Group 5's extension of Blender's backend (type: build/text.py, build/blocktype.py, build/ink.py): the modelling
those stages do with Blender's own tools, moved here as it was (docs/native_build.md, "Layer 3"). Every function is
a part maker, Blender only: modelling, becomes a part. A stage names it as "mkmmd.blender.scn_ext_type:<function>" in
`sc.part(...)`, which runs it in Blender's build (as before the port, to the byte) and, natively, when its part is
missing or stale (the part maker: one Blender); the native backend reads the part and never calls it (no twin).

  make_text(sc, ctx, coll, spec, place)       PART "text": one text object of a [[text]] (a lyric word, a call):
                                              its font, the measured layout, its materials, its geometry-nodes tree
                                              `mk_text_<name>` with the keys on its Value nodes and its materials'
                                              Gain / Fade, the object on an empty mesh with the NODES modifier and
                                              its custom properties; UNPARENTED (`place`: F, panel, owner, label,
                                              parented): the stage parents it. Returns (object, report).
  measure(sc, ctx, coll, font, tracking, words, leading, s)
                                              DATA PART "measure": the ink box of string `s` at em size 1 laid out as
                                              a text object would ({w, y0, y1, cap}; None: the font draws nothing)
  glyph(sc, ctx, coll, font, c)               DATA PART "glyph": character `c`'s filled outline at em size 1 in
                                              `font` ((V2 [n, 2], CCW triangles [t, 3]) or None)
  block_material(sc, ctx, hexcol, role, glow, lit)   PART "material": a block colour's self-shaded material
  ink_material(sc, ctx, name, rgb, dry, glossy)      PART "material": handwriting ink's material

What the geometry of a text object does between frames (for the bake): static text is one mesh; `value` one mesh per
string the keys reach; `reveal` one per prefix; kinetic words (lyrics, calls, outline, backing) move every frame
(docs: byframe). Blocks and ink are plain meshes the stages make natively.

In Blender's build the stage's per-build cache (`ctx.type_cache`: fonts, measurers, glyph readers, shared kinetic
materials) is shared by every maker, as before the port; a maker run alone (the part maker's fresh context) makes its
own and closes its throwaway objects when it is done."""
import math

import numpy as np

from ..core import glyphs as GL
from ..core import palette as PAL
from ..core import screentype as SR
from ..core import typefx as FX
from ..core import typeset as T
from ..core import wordtype as LY
from ..scn import current
from ..scn.xf import Matrix
from . import keys as K
from .build import BuildError
from .build.ink import CLOCK
from .build import text as TX
from .build import textring as RG
from .library.sets import highway as HIGHWAY
from .library.sets import nightkit as NK

GHOST_BACK = 0.0006             # m the unlit segments sit behind the lit ones
GHOST_STRENGTH = 0.10           # brightness of the unlit segments as displayed, as a share of the lit ones
HALO_BACK = 0.0003              # m the halo sits behind the lit shapes (in front of the unlit segments)
HALO_STRENGTH, HALO_SIZE = 0.3, 0.04
HALO_RINGS = ((12, 1 / 3), (16, 2 / 3), (20, 1.0))     # (copies, radius share) of the rings around the glyph
HALO_COPIES = sum(n for n, _ in HALO_RINGS)
ALIGN_X = {"left": "LEFT", "center": "CENTER", "right": "RIGHT"}
LIGHT = (-0.3, 0.75, 0.55)            # the self-shading's light, in camera space: over the viewer's left shoulder
SHADE = (0.55, 1.12)                  # what a face lit from behind and one facing the light show of their colour
GLOSS = (0.22, 28.0)                  # the paint's highlight: strength, sharpness
ROUGH = {"wood": 0.6, "paint": 0.3, "ink": 0.3, "picture": 0.4}
DEEPER = 0.82                   # fresh ink is this share of the dry colour
ROUGH_WET, ROUGH_DRY = 0.08, 0.62
COAT_ROUGH = 0.05


# ------------------------------------------------------------------------------------------------------ nodes
class _G:
    """Tiny helper over a geometry node tree: nodes in a row, inputs set or linked."""

    def __init__(self, nt):
        self.nt = nt
        self.x = 0

    def node(self, kind, name=None, **props):
        n = self.nt.nodes.new(kind)
        n.location = (self.x, 0)
        self.x += 220
        if name:
            n.name = n.label = name
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if _is_socket(v):
            self.nt.links.new(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=None):
        n = self.node("ShaderNodeMath", operation=op)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        return n.outputs[0]


def _is_socket(v):
    """A node socket (a link to make), not a value to set."""
    return hasattr(v, "is_output")


def _new_tree(name):
    nt = current().make("node_group", name, tree_type="GeometryNodeTree")
    nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    return nt


def _string_to_curves(g, font, align_x, tracking, word_spacing):
    n = g.node("GeometryNodeStringToCurves", align_x=align_x, align_y="TOP_BASELINE", overflow="OVERFLOW")
    if font is not None:
        n.font = font
    n.inputs["Character Spacing"].default_value = tracking
    n.inputs["Word Spacing"].default_value = word_spacing
    return n


def _filled(g, curves):
    """Curve instances -> one filled mesh in the text plane."""
    real = g.node("GeometryNodeRealizeInstances")
    g.put(real.inputs["Geometry"], curves)
    fill = g.node("GeometryNodeFillCurve")
    g.put(fill.inputs["Curve"], real.outputs[0])
    return fill.outputs[0]


class _Measure:
    """A throwaway geometry-nodes object that lays strings out exactly as the text object will (same node, font,
    alignment and spacing) and reports the ink box of each, so fit and alignment are exact for any font. `cover` is the
    font's own code points (mkmmd.core.glyphs; None: not known): Blender draws what a font lacks in a fallback face."""

    def __init__(self, coll, font, align_x, tracking, word_spacing, tag, cover=None):
        self.cover = cover
        self.nt = _new_tree(f"mk_text_measure_{tag}")
        self.s_id = self.nt.interface.new_socket("String", in_out="INPUT", socket_type="NodeSocketString").identifier
        self.l_id = self.nt.interface.new_socket("Line Spacing", in_out="INPUT",
                                                 socket_type="NodeSocketFloat").identifier
        g = _G(self.nt)
        gin = g.node("NodeGroupInput")
        stc = _string_to_curves(g, font, align_x, tracking, word_spacing)
        stc.inputs["Size"].default_value = 1.0
        g.put(stc.inputs["String"], gin.outputs["String"])
        g.put(stc.inputs["Line Spacing"], gin.outputs["Line Spacing"])
        out = g.node("NodeGroupOutput")
        g.put(out.inputs[0], _filled(g, stc.outputs["Curve Instances"]))
        self.ob = current().make("mesh", f"mk_text_measure_{tag}", coll, data=None)
        self.mod = self.ob.modifiers.new("Measure", "NODES")
        self.mod.node_group = self.nt
        self._cache = {}
        self.cap = None

    def ink(self, s, line_spacing):
        """(x0, y0, x1, y1) of the ink of `s` at em size 1, or None when it draws nothing."""
        key = (s, round(line_spacing, 6))
        if key in self._cache:
            return self._cache[key]
        self.mod[self.s_id] = s
        self.mod[self.l_id] = float(line_spacing)
        co = current().mesh(self.ob, tag=True).vertices
        res = None
        if len(co):
            res = (float(co[:, 0].min()), float(co[:, 1].min()), float(co[:, 0].max()), float(co[:, 1].max()))
        self._cache[key] = res
        return res

    def cap_ratio(self):
        """Cap height per em: the height of a flat-topped capital the font has itself (E, then H; a kana or kanji face
        without them, ロ then 口: mkmmd.core.glyphs.CAP_REFS), never one Blender's fallback face draws for it."""
        if self.cap is None:
            for ch in GL.cap_refs(self.cover):
                b = self.ink(ch, 1.0)
                if b:
                    self.cap = b[3] - b[1]
                    break
            else:
                raise T.TextError(f"the font has none of {' '.join(GL.CAP_REFS)} to take a cap height from")
        return self.cap

    def close(self):
        sc = current()
        sc.remove(self.ob)
        sc.remove(self.nt)


def _haze(ctx, spec, owner):
    """{distance, cap, rgb} or None: `haze = false` none; a table (distance, cap) as given; absent: the set's own haze
    for text on a highway set, nothing for other owners."""
    h = spec.get("haze")
    if h is False:
        return None
    if h is None:
        s = next((s for s in ctx.data.get("set", []) if s.get("name") == owner[1]), None) if owner[0] == "set" else None
        if s is None or s.get("kind") != "highway":
            return None
        h = s.get("haze") or {}
    base = {**HIGHWAY.HAZE, **(h if isinstance(h, dict) else {})}
    return {"distance": float(base["distance"]), "cap": float(base["cap"]),
            "rgb": NK.rgb(ctx.palette, NK.haze_hex(ctx.palette))}


# ------------------------------------------------------------------------------------------------------ material
def _material(name, rgb, glow, haze, gains=("Gain",), lit=1.0):
    """Principled + emission, strength = glow x one keyable Value node per name in `gains` (Gain: blink and flicker,
    Fade: a ramp), faded into the haze with distance."""
    m = current().make("node_material", name)
    nb = NK.NB(m.node_tree)
    strength = float(glow)
    for gname in gains:
        v = nb.node("ShaderNodeValue")
        v.name = v.label = gname
        v.outputs[0].default_value = 1.0
        strength = nb.math("MULTIPLY", v.outputs[0], strength)
    sh = nb.principled(tuple(c * lit for c in rgb), rough=0.55, spec=0.3 * lit, emission=rgb, strength=strength)
    if haze:
        sh = NK.haze(nb, sh, haze["rgb"], haze["distance"], haze["cap"])
    nb.output(sh)
    return m


def _additive(name, rgb, glow, gains=()):
    """Light added on top of whatever is behind (nothing is hidden, nothing written to depth): the unlit segments of a
    display. Strength = glow x one keyable Value node per name in `gains`."""
    m = current().make("node_material", name, blended=True)
    nb = NK.NB(m.node_tree)
    m.use_backface_culling = False
    strength = float(glow)
    for gname in gains:
        v = nb.node("ShaderNodeValue")
        v.name = v.label = gname
        v.outputs[0].default_value = 1.0
        strength = nb.math("MULTIPLY", v.outputs[0], strength)
    nb.output(nb.add_shader(nb.transparent(), nb.emission(rgb, strength)))
    return m


def _kinetic_material(cache, rgb, glow, to_rgb, haze, lit=1.0, alpha=1.0):
    """The material of kinetic words, shared by every word with the same look: Principled + emission whose alpha is the
    geometry attribute `mk_alpha` (the node tree stores the keyed opacity and the drip's fade there, so the keys stay
    on the objects and the shader is compiled once) and, with `to_rgb`, whose colour mixes toward it by `mk_tint`.
    Alpha is hashed (DITHERED), not blended: no sorting against the glass."""
    key = (tuple(round(v, 5) for v in rgb), round(float(glow), 5), round(float(lit), 5), round(float(alpha), 5),
           None if to_rgb is None else tuple(round(v, 5) for v in to_rgb),
           None if not haze else (haze["distance"], haze["cap"]))
    m = cache["kmats"].get(key)
    if m is not None:
        return m
    m = current().make("node_material", f"mk_text_kinetic_{len(cache['kmats'])}")
    nb = NK.NB(m.node_tree)
    m.surface_render_method = "DITHERED"
    col = rgb
    if to_rgb is not None:
        col = nb.mixc(nb.attr("mk_tint", "Fac"), rgb + (1.0,), to_rgb + (1.0,))
    base = nb.mixc(lit, (0.0, 0.0, 0.0, 1.0), col) if lit < 1.0 else col
    a = nb.attr("mk_alpha", "Fac")
    if alpha < 1.0:
        a = nb.math("MULTIPLY", a, float(alpha))
    sh = nb.principled(base, rough=0.55, spec=0.3 * lit, emission=col, strength=float(glow), alpha=a)
    if haze:
        sh = NK.haze(nb, sh, haze["rgb"], haze["distance"], haze["cap"])
    nb.output(sh)
    cache["kmats"][key] = m
    return m


# ------------------------------------------------------------------------------------------------------ geometry
def _reveal(g, curves):
    """The typewriter: delete the character instances past the count the keyed `Reveal` ramp has typed."""
    ds = g.node("GeometryNodeAttributeDomainSize", component="INSTANCES")
    g.put(ds.inputs["Geometry"], curves)
    n_chars = ds.outputs["Instance Count"]
    ramp = g.node("ShaderNodeValue", name="Reveal")
    ramp.outputs[0].default_value = -1.0
    r = ramp.outputs[0]
    shown = g.math("ADD", g.math("FLOOR", g.math("ADD", g.math("MULTIPLY", r, g.math("SUBTRACT", n_chars, 1.0)),
                                                   1e-5)), 1.0)
    count = g.math("MULTIPLY", shown, g.math("GREATER_THAN", r, -1e-6))
    idx = g.node("GeometryNodeInputIndex")
    gone = g.math("GREATER_THAN", idx.outputs[0], g.math("SUBTRACT", count, 0.5))
    dele = g.node("GeometryNodeDeleteGeometry", domain="INSTANCE")
    g.put(dele.inputs["Geometry"], curves)
    g.put(dele.inputs["Selection"], gone)
    return dele.outputs[0]


def _text_mesh(g, P, string, reveal):
    """String -> instances (-> typewriter) -> filled mesh (-> extruded): the mesh socket, in the text plane."""
    stc = _string_to_curves(g, P["font"], P["align_x"], P["tracking"], P["words"])
    stc.inputs["Size"].default_value = P["em"]
    stc.inputs["Line Spacing"].default_value = P["ls"]
    g.put(stc.inputs["String"], string)
    curves = stc.outputs["Curve Instances"]
    if reveal:
        curves = _reveal(g, curves)
    return _extruded(g, P, _filled(g, curves))


def _extruded(g, P, mesh):
    """The flat mesh extruded `depth` toward the viewer (as it is when the text is flat)."""
    if P["depth"] <= 0:
        return mesh
    ext = g.node("GeometryNodeExtrudeMesh", mode="FACES")
    g.put(ext.inputs["Mesh"], mesh)
    ext.inputs["Offset Scale"].default_value = P["depth"]
    return ext.outputs["Mesh"]


def _placed(g, P, mesh, mat, dz, motion=None):
    """The mesh moved to its place in the panel (and `dz` along the normal), moved on by `motion` (kinetic text: a
    function geometry -> geometry), with its material."""
    tr = g.node("GeometryNodeTransform")
    g.put(tr.inputs["Geometry"], mesh)
    tr.inputs["Translation"].default_value = (P["tx"], P["ty"], dz)
    geo = tr.outputs[0]
    if motion is not None:
        geo = motion(geo)
    sm = g.node("GeometryNodeSetMaterial")
    g.put(sm.inputs["Geometry"], geo)
    sm.inputs["Material"].default_value = mat
    return sm.outputs[0]


def _halo(g, P, mesh, mat):
    """A soft glow: the lit mesh repeated around three rings (HALO_RINGS) with additive material, so
    the light bleeds past the edges by up to P["halo_r"] metres, brightest next to the glyph."""
    rings = []
    for (n, k), turn in zip(HALO_RINGS, (0.0, 0.13, 0.31)):
        circle = g.node("GeometryNodeMeshCircle")
        circle.inputs["Vertices"].default_value = n
        circle.inputs["Radius"].default_value = k * P["halo_r"]
        spin = g.node("GeometryNodeTransform")                 # turn each ring so the copies do not line up
        g.put(spin.inputs["Geometry"], circle.outputs["Mesh"])
        spin.inputs["Rotation"].default_value = (0.0, 0.0, turn)
        pts = g.node("GeometryNodeMeshToPoints", mode="VERTICES")
        g.put(pts.inputs["Mesh"], spin.outputs[0])
        rings.append(pts.outputs["Points"])
    join = g.node("GeometryNodeJoinGeometry")
    for r in rings:
        g.put(join.inputs["Geometry"], r)
    inst = g.node("GeometryNodeInstanceOnPoints")
    g.put(inst.inputs["Points"], join.outputs[0])
    g.put(inst.inputs["Instance"], mesh)
    real = g.node("GeometryNodeRealizeInstances")
    g.put(real.inputs["Geometry"], inst.outputs["Instances"])
    return _placed(g, P, real.outputs[0], mat, -HALO_BACK)


def _tree(name, P, content, mats):
    """The text's node group. content: the static string or the number info; mats: {"lit", "ghost", "halo"} (the last
    two may be missing)."""
    nt = _new_tree(name)
    g = _G(nt)
    if isinstance(content, str):
        string = content
    else:
        nf = content["nf"]
        val = g.node("ShaderNodeValue", name="Value")
        val.outputs[0].default_value = content["keys"][0][1]
        vs = g.node("FunctionNodeValueToString")
        vs.inputs["Decimals"].default_value = nf.decimals
        g.put(vs.inputs["Value"], val.outputs[0])
        parts = []
        if nf.prefix:
            pre = g.node("FunctionNodeInputString", string=nf.prefix)
            parts.append(pre.outputs[0])
        if nf.width:
            ln = g.node("FunctionNodeStringLength")
            g.put(ln.inputs[0], vs.outputs[0])
            pad = g.node("FunctionNodeInputString", string=nf.fill * nf.width)
            sl = g.node("FunctionNodeSliceString")
            g.put(sl.inputs["String"], pad.outputs[0])
            g.put(sl.inputs["Position"], ln.outputs[0])
            sl.inputs["Length"].default_value = nf.width
            parts.append(sl.outputs[0])
        parts.append(vs.outputs[0])
        if nf.suffix:
            suf = g.node("FunctionNodeInputString", string=nf.suffix)
            parts.append(suf.outputs[0])
        if len(parts) == 1:
            string = parts[0]
        else:
            join = g.node("GeometryNodeStringJoin")
            for p in reversed(parts):                  # a multi-input socket reads its links last to first
                g.put(join.inputs["Strings"], p)
            string = join.outputs[0]
    mesh = _text_mesh(g, P, string, P["reveal"])
    geos = [_placed(g, P, mesh, mats["lit"], 0.0)]
    if "ghost" in mats:
        geos.append(_placed(g, P, _text_mesh(g, P, P["ghost_text"], False), mats["ghost"], -GHOST_BACK))
    if "halo" in mats:
        geos.append(_halo(g, P, mesh, mats["halo"]))
    geo = geos[0]
    if len(geos) > 1:
        j = g.node("GeometryNodeJoinGeometry")
        for x in geos:
            g.put(j.inputs["Geometry"], x)
        geo = j.outputs[0]
    out = g.node("NodeGroupOutput")
    g.put(out.inputs[0], geo)
    return nt


def _key(id_data, path, keys, ctx, interp):
    try:
        id_data.path_resolve(path)
    except ValueError as e:
        raise BuildError(f"cannot key {path!r} on {id_data.name!r}: {e}")
    K.set_fcurve(id_data, path, 0, [ctx.frame(t) for t, _ in keys], [v for _, v in keys], interp=interp)


# ------------------------------------------------------------------------------------------------------ kinetic
# `kinetic = {...}` is validated by mkmmd/core/typefx.py (its header lists the keys); here its keys become Value nodes.
NODE_NAMES = {"scale": "Pop", "sx": "SquashX", "sy": "SquashY", "dx": "Dx", "dy": "Dy", "dxp": "DxPanel",
              "dyp": "DyPanel", "rot": "Rot", "tracking": "Tracking", "weight": "Weight", "opacity": "Opacity",
              "tint": "Tint", "yaw": "Yaw", "pitch": "Pitch"}
WEIGHT_COPIES = 12              # copies on the ring a keyed weight grows the filled letters with
OUTLINE_DISC = 32               # sides of the discs that round an outline's corners: round to 0.5 % of its width
OUTLINE_TURN = 360.0 / OUTLINE_DISC     # degrees a rim turns at a vertex past which the outline puts a disc there (a
#                                         smaller turn is rounded as closely by the band along the rim)
OUTLINE_WELD = 1e-5             # em: an outline's bands and discs are welded to the letters' vertices they start from


def _val(g, name, v):
    """A keyable Value node (its output socket)."""
    n = g.node("ShaderNodeValue", name=name)
    n.outputs[0].default_value = float(v)
    return n.outputs[0]


def _xyz(g, x, y, z):
    n = g.node("ShaderNodeCombineXYZ")
    for i, v in enumerate((x, y, z)):
        g.put(n.inputs[i], v)
    return n.outputs[0]


def _smooth(g, x, lo, hi):
    """smoothstep(lo, hi, x) for constants lo < hi (Map Range, smoothstep interpolation)."""
    n = g.node("ShaderNodeMapRange", data_type="FLOAT", interpolation_type="SMOOTHSTEP", clamp=True)
    g.put(n.inputs["Value"], x)
    n.inputs["From Min"].default_value = lo
    n.inputs["From Max"].default_value = hi
    return n.outputs["Result"]


def _tilted(g, geo, yaw, pitch, dist):
    """`geo` (about the word's pivot) turned in depth, `yaw` degrees its right side away and `pitch` its top away (Value
    sockets or None), and seen in perspective from `dist` m in front of it: every point moved to where an eye there sees
    it on the tilted plane, flat in the text's plane again (its own z kept)."""
    pos = g.node("GeometryNodeInputPosition").outputs[0]
    rot = g.node("ShaderNodeVectorRotate", rotation_type="EULER_XYZ")
    g.put(rot.inputs["Vector"], pos)
    g.put(rot.inputs["Rotation"], _xyz(g, g.math("RADIANS", g.math("MULTIPLY", pitch, -1.0)) if pitch else 0.0,
                                      g.math("RADIANS", yaw) if yaw else 0.0, 0.0))
    turned, own = g.node("ShaderNodeSeparateXYZ"), g.node("ShaderNodeSeparateXYZ")
    g.put(turned.inputs[0], rot.outputs[0])
    g.put(own.inputs[0], pos)
    k = g.math("DIVIDE", dist, g.math("MAXIMUM", g.math("SUBTRACT", dist, turned.outputs[2]), 0.1 * dist))
    sp = g.node("GeometryNodeSetPosition")
    g.put(sp.inputs["Geometry"], geo)
    g.put(sp.inputs["Position"], _xyz(g, g.math("MULTIPLY", turned.outputs[0], k),
                                      g.math("MULTIPLY", turned.outputs[1], k), own.outputs[2]))
    return sp.outputs[0]


def _motion(g, P, kin):
    """geometry -> geometry: the word's keyed transform about its pivot (scale and squash, rotation, a tilt in depth
    seen in perspective, offsets), then its turn round a ring (`orbit`, build/textring.py), or None when nothing about it
    moves. The Value nodes are made once, here."""
    ch = {c: _val(g, NODE_NAMES[c], kin[c][0][1]) for c in FX.MOTION if c in kin}
    turn = RG.orbit_value(g, kin) if kin.get("orbit") else None
    if not ch and turn is None:
        return None
    em, (px, py) = P["em"], P["pivot"]
    pw, ph = P["panel"] or (0.0, 0.0)
    if ("dxp" in ch or "dyp" in ch) and not P["panel"]:
        raise BuildError("kinetic dxp / dyp are shares of the panel: give the text a surface or a `box`")

    def total(base, *terms):
        out = base
        for key, k in terms:
            if key in ch:
                out = g.math("ADD", out, g.math("MULTIPLY", ch[key], k))
        return out

    pop = ch.get("scale", 1.0)
    sx = g.math("MULTIPLY", pop, ch["sx"]) if "sx" in ch else pop
    sy = g.math("MULTIPLY", pop, ch["sy"]) if "sy" in ch else pop
    rot = g.math("RADIANS", ch["rot"]) if "rot" in ch else 0.0
    shift = (total(px, ("dx", em), ("dxp", pw)), total(py, ("dy", em), ("dyp", ph)))

    def apply(geo):
        if ch:
            a = g.node("GeometryNodeTransform")
            g.put(a.inputs["Geometry"], geo)
            a.inputs["Translation"].default_value = (-px, -py, 0.0)
            b = g.node("GeometryNodeTransform")
            g.put(b.inputs["Geometry"], a.outputs[0])
            g.put(b.inputs["Rotation"], _xyz(g, 0.0, 0.0, rot))
            g.put(b.inputs["Scale"], _xyz(g, sx, sy, pop))
            geo = b.outputs[0]
            if "yaw" in ch or "pitch" in ch:
                geo = _tilted(g, geo, ch.get("yaw"), ch.get("pitch"), kin.get("persp", FX.PERSP) * em)
            c = g.node("GeometryNodeTransform")
            g.put(c.inputs["Geometry"], geo)
            g.put(c.inputs["Translation"], _xyz(g, shift[0], shift[1], 0.0))
            geo = c.outputs[0]
        return RG.orbit(g, P, geo, turn) if turn is not None else geo

    return apply


def _letters(g, P, inst, kin):
    """Per-letter work on the filled character instances: the wobble with the voice (build/textring.py), the drip exit
    (stretch about each letter's top, fall, sideways wobble, fade) and the attributes the material reads, `mk_alpha`
    (keyed opacity x the drip's fade) and `mk_tint`."""
    em = P["em"]
    fade = 1.0
    if kin.get("wobble"):
        inst = RG.wobble(g, P, inst)
    d = kin.get("drip")
    if d:
        t = _val(g, "Drip", -1.0)                                  # seconds since the exit started; keyed
        idx = g.node("GeometryNodeInputIndex").outputs[0]
        rnd = g.node("FunctionNodeRandomValue", data_type="FLOAT")
        rnd.inputs[2].default_value, rnd.inputs[3].default_value = 0.0, 1.0       # float Min, Max
        g.put(rnd.inputs["ID"], idx)
        rnd.inputs["Seed"].default_value = d["seed"]
        r = rnd.outputs[1]
        stat = g.node("GeometryNodeAttributeStatistic", data_type="FLOAT", domain="INSTANCE")
        g.put(stat.inputs["Geometry"], inst)
        g.put(stat.inputs["Attribute"], r)
        span = g.math("MAXIMUM", g.math("SUBTRACT", stat.outputs["Max"], stat.outputs["Min"]), 1e-6)
        delay = g.math("MULTIPLY", g.math("DIVIDE", g.math("SUBTRACT", r, stat.outputs["Min"]), span), LY.DRIP_SPREAD)
        u = g.math("MAXIMUM", g.math("SUBTRACT", t, delay), 0.0)
        s = g.math("SUBTRACT", 1.0, g.math("EXPONENT", g.math("DIVIDE", g.math("MULTIPLY", u, -1.0), LY.DRIP_TAU)))
        sy = g.math("ADD", 1.0, g.math("MULTIPLY", s, d["stretch"]))
        sx = g.math("DIVIDE", 1.0, g.math("SQRT", sy))
        fall = g.math("MULTIPLY", g.math("MULTIPLY", g.math("MULTIPLY", u, u), 0.5 * d["g"] / LY.DRIP_FALL), em)
        wob = g.math("MULTIPLY", g.math("MULTIPLY", g.math("SINE", g.math("ADD", g.math("MULTIPLY", u, 9.0), idx)), s),
                     0.03 * em)
        sc = g.node("GeometryNodeScaleInstances")
        g.put(sc.inputs["Instances"], inst)
        g.put(sc.inputs["Scale"], _xyz(g, sx, sy, 1.0))
        g.put(sc.inputs["Center"], g.piv)
        sc.inputs["Local Space"].default_value = True
        tr = g.node("GeometryNodeTranslateInstances")
        g.put(tr.inputs["Instances"], sc.outputs[0])
        g.put(tr.inputs["Translation"], _xyz(g, wob, g.math("MULTIPLY", fall, -1.0), 0.0))
        tr.inputs["Local Space"].default_value = False
        inst = tr.outputs[0]
        fade = g.math("SUBTRACT", 1.0, _smooth(g, u, 0.14 * d["life"], d["life"]))
    g.opacity = _val(g, NODE_NAMES["opacity"], kin["opacity"][0][1]) if "opacity" in kin else 1.0
    alpha = g.math("MULTIPLY", g.opacity, fade) if "opacity" in kin else fade
    names = [("mk_alpha", alpha)] + ([("mk_tint", _val(g, NODE_NAMES["tint"], kin["tint"]["keys"][0][1]))]
                                     if "tint" in kin else [])
    for key, value in names:
        st = g.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="INSTANCE")
        g.put(st.inputs["Geometry"], inst)
        st.inputs["Name"].default_value = key
        g.put(st.inputs["Value"], value)
        inst = st.outputs[0]
    return inst


def _grown(g, P, mesh, weight):
    """The mesh grown by the keyed radius `weight` (em): copies of it on a ring of that radius and in the middle, so
    the strokes get thicker the way a bolder master's would (counters close a little, corners round)."""
    circle = g.node("GeometryNodeMeshCircle", fill_type="TRIANGLE_FAN")
    circle.inputs["Vertices"].default_value = WEIGHT_COPIES
    g.put(circle.inputs["Radius"], g.math("MULTIPLY", weight, P["em"]))
    pts = g.node("GeometryNodeMeshToPoints", mode="VERTICES")
    g.put(pts.inputs["Mesh"], circle.outputs["Mesh"])
    inst = g.node("GeometryNodeInstanceOnPoints")
    g.put(inst.inputs["Points"], pts.outputs["Points"])
    g.put(inst.inputs["Instance"], mesh)
    real = g.node("GeometryNodeRealizeInstances")
    g.put(real.inputs["Geometry"], inst.outputs["Instances"])
    return real.outputs[0]


def _outline(g, P, mesh, reach):
    """The filled shapes `mesh` grown by `reach` em (a number or a socket) with round joins: exactly the ground a round
    pen of radius `reach` covers when drawn along every rim (the shapes' sum with a disc), so every hole keeps its own rim
    and a thin stroke (a dakuten, a hairline) a whole ring. It is the shapes; a straight band `reach` either side of
    every rim edge, each edge's own, so the band holds its full width to both ends of the edge; a band along every rim
    loop, its profile on the bisector of each turn, which closes the wedge between two edge bands where the rim turns a
    little; and a disc on every vertex where the rim turns more than OUTLINE_TURN degrees or a loop ends. Round to 0.5 %
    of `reach`. Every band's middle and every disc's centre lie on the rim's vertices, where they are welded on, so a
    letter's outline is one piece with it (the bake keeps a word as pieces each moving its own way: build/bake_lit.py)
    and carries its attributes (`mk_alpha`)."""
    keyed = _is_socket(reach)
    r = g.math("MULTIPLY", reach, P["em"]) if keyed else float(reach) * P["em"]
    line = g.node("GeometryNodeCurvePrimitiveLine")                 # the bands' profile: across the rim, in the plane
    g.put(line.inputs["Start"], _xyz(g, g.math("MULTIPLY", r, -1.0) if keyed else -r, 0.0, 0.0))
    g.put(line.inputs["End"], _xyz(g, r, 0.0, 0.0))
    profile = g.node("GeometryNodeResampleCurve", mode="COUNT")     # a point on the rim itself, to weld on
    g.put(profile.inputs["Curve"], line.outputs["Curve"])
    profile.inputs["Count"].default_value = 3
    rim = g.math("LESS_THAN", g.node("GeometryNodeInputMeshEdgeNeighbors").outputs["Face Count"], 1.5)
    each = g.node("GeometryNodeDuplicateElements", domain="EDGE")  # every rim edge on its own: a curve of two points
    g.put(each.inputs["Geometry"], mesh)
    g.put(each.inputs["Selection"], rim)
    parts, loops = [mesh], None
    for src, sel in ((each.outputs["Geometry"], None), (mesh, rim)):
        crv = g.node("GeometryNodeMeshToCurve")
        g.put(crv.inputs["Mesh"], src)
        if sel is not None:
            g.put(crv.inputs["Selection"], sel)
        nrm = g.node("GeometryNodeSetCurveNormal", mode="Z_UP")    # normals in the text plane: the profile lies flat
        g.put(nrm.inputs["Curve"], crv.outputs["Curve"])
        band = g.node("GeometryNodeCurveToMesh")
        g.put(band.inputs["Curve"], nrm.outputs["Curve"])
        g.put(band.inputs["Profile Curve"], profile.outputs[0])
        parts.append(band.outputs["Mesh"])
        loops = nrm.outputs["Curve"]
    pos = g.node("GeometryNodeInputPosition").outputs[0]
    steps, gentle = [], 1.0                                         # each loop point's unit steps in and out
    for off in (-1, 1):
        o = g.node("GeometryNodeOffsetPointInCurve")
        o.inputs["Offset"].default_value = off
        s = g.node("GeometryNodeSampleIndex", data_type="FLOAT_VECTOR", domain="POINT")
        g.put(s.inputs["Geometry"], loops)
        g.put(s.inputs["Value"], pos)
        g.put(s.inputs["Index"], o.outputs["Point Index"])
        d = g.node("ShaderNodeVectorMath", operation="SUBTRACT")
        g.put(d.inputs[0], pos if off < 0 else s.outputs[0])
        g.put(d.inputs[1], s.outputs[0] if off < 0 else pos)
        u = g.node("ShaderNodeVectorMath", operation="NORMALIZE")
        g.put(u.inputs[0], d.outputs[0])
        steps.append(u.outputs[0])
        gentle = g.math("MULTIPLY", gentle, o.outputs["Is Valid Offset"])     # a loop that ends has a corner there
    cos = g.node("ShaderNodeVectorMath", operation="DOT_PRODUCT")
    g.put(cos.inputs[0], steps[0])
    g.put(cos.inputs[1], steps[1])
    turn = math.cos(math.radians(OUTLINE_TURN))
    gentle = g.math("MULTIPLY", gentle, g.math("GREATER_THAN", cos.outputs["Value"], turn))
    circle = g.node("GeometryNodeMeshCircle", fill_type="TRIANGLE_FAN")
    circle.inputs["Vertices"].default_value = OUTLINE_DISC
    g.put(circle.inputs["Radius"], r)
    inst = g.node("GeometryNodeInstanceOnPoints")
    g.put(inst.inputs["Points"], loops)
    g.put(inst.inputs["Selection"], g.math("LESS_THAN", gentle, 0.5))
    g.put(inst.inputs["Instance"], circle.outputs["Mesh"])
    real = g.node("GeometryNodeRealizeInstances")
    g.put(real.inputs["Geometry"], inst.outputs["Instances"])
    join = g.node("GeometryNodeJoinGeometry")
    for p in parts + [real.outputs[0]]:
        g.put(join.inputs["Geometry"], p)
    weld = g.node("GeometryNodeMergeByDistance", mode="ALL")
    g.put(weld.inputs["Geometry"], join.outputs[0])
    weld.inputs["Distance"].default_value = OUTLINE_WELD * P["em"]
    flat = g.node("GeometryNodeSetShadeSmooth")
    g.put(flat.inputs["Geometry"], weld.outputs[0])
    flat.inputs["Shade Smooth"].default_value = False
    return flat.outputs[0]


# ------------------------------------------------------------------------------------------------------ backing
TAPE_COLS, TAPE_ROWS = 14, 9                    # grid of the strip: the zigzag of the torn ends lives on its end columns


def _tape_material(name, b, rgb, pat_rgb, w, h):
    """Paper in `rgb` with a stripe / dot / check pattern in `pat_rgb` from the strip's own UV (so the pattern is fixed to
    the paper however the word moves), lit by the scene plus a little emission so it never goes dark; alpha is the word's
    `mk_alpha`."""
    m = current().make("node_material", name)
    nb = NK.NB(m.node_tree)
    m.surface_render_method = "DITHERED"
    col = rgb + (1.0,)
    if b["pattern"] != "plain":
        uv = nb.node("ShaderNodeUVMap", uv_map="UVMap").outputs[0]
        ux, uy, _ = nb.sep(uv)
        X, Y = nb.math("MULTIPLY", ux, w), nb.math("MULTIPLY", uy, h)
        pitch, duty = FX.TAPE_SCALE[b["pattern"]]
        pitch *= b["scale"]
        soft = 0.05                                 # edge softness in pattern units: no moire from hard thresholds
        if b["pattern"] == "stripe":
            t = nb.math("FRACT", nb.math("DIVIDE", nb.math("ADD", X, Y), pitch))
            mask = nb.remap(t, duty + soft, duty - soft)
        elif b["pattern"] == "check":
            wave = nb.math("MULTIPLY", nb.math("SINE", nb.math("MULTIPLY", nb.math("DIVIDE", X, pitch), math.pi)),
                           nb.math("SINE", nb.math("MULTIPLY", nb.math("DIVIDE", Y, pitch), math.pi)))
            mask = nb.math("ADD", 0.5, nb.math("MULTIPLY", nb.math("TANH", nb.math("MULTIPLY", wave, 6.0)), 0.5))
        else:
            cx = nb.math("DIVIDE", X, pitch)
            colx = nb.math("FLOOR", nb.math("ADD", cx, 0.5))
            gx = nb.math("SUBTRACT", cx, colx)
            cy = nb.math("ADD", nb.math("DIVIDE", Y, pitch), nb.math("MULTIPLY", nb.math("MODULO", colx, 2.0), 0.5))
            gy = nb.math("SUBTRACT", cy, nb.math("FLOOR", nb.math("ADD", cy, 0.5)))
            d = nb.math("SQRT", nb.math("ADD", nb.math("MULTIPLY", gx, gx), nb.math("MULTIPLY", gy, gy)))
            mask = nb.remap(d, duty + soft, duty - soft)
        col = nb.mixc(nb.math("MULTIPLY", mask, 0.9), rgb + (1.0,), pat_rgb + (1.0,))
    sh = nb.principled(col, rough=0.75, spec=0.15, emission=col, strength=b["glow"], alpha=nb.attr("mk_alpha", "Fac"))
    nb.output(sh)
    return m


def _tape_mesh(g, P, b):
    """The strip: a grid centred on the word's ink box, the two short ends torn (every other vertex of the end columns
    pulled in by a random share of `torn` x the height) and leaning `slant` degrees (sheared: a parallelogram), `UVMap`
    stored for the pattern, `mk_alpha` = the word's opacity."""
    w, h = b["size"]
    cx, cy = b["centre"]
    grid = g.node("GeometryNodeMeshGrid")
    grid.inputs["Size X"].default_value, grid.inputs["Size Y"].default_value = w, h
    grid.inputs["Vertices X"].default_value, grid.inputs["Vertices Y"].default_value = TAPE_COLS, TAPE_ROWS
    uv = g.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT2", domain="CORNER")
    g.put(uv.inputs["Geometry"], grid.outputs["Mesh"])
    uv.inputs["Name"].default_value = "UVMap"
    g.put(uv.inputs["Value"], grid.outputs["UV Map"])
    pos = g.node("GeometryNodeInputPosition").outputs[0]
    sep = g.node("ShaderNodeSeparateXYZ")
    g.put(sep.inputs[0], pos)
    x, y = sep.outputs[0], sep.outputs[1]
    row = g.math("ROUND", g.math("MULTIPLY", g.math("ADD", g.math("DIVIDE", y, h), 0.5), TAPE_ROWS - 1))
    odd = g.math("MODULO", row, 2.0)
    end = g.math("GREATER_THAN", g.math("ABSOLUTE", x), 0.5 * w - 1e-6)
    left = g.math("LESS_THAN", x, 0.0)
    rnd = g.node("FunctionNodeRandomValue", data_type="FLOAT")
    rnd.inputs[2].default_value, rnd.inputs[3].default_value = 0.4, 1.0
    g.put(rnd.inputs["ID"], g.math("ADD", row, g.math("MULTIPLY", left, 100.0)))
    rnd.inputs["Seed"].default_value = b["seed"]
    # left end: odd teeth pulled in; right end: even teeth (the two ends never mirror each other)
    tooth = g.math("ADD", g.math("MULTIPLY", left, odd), g.math("MULTIPLY", g.math("SUBTRACT", 1.0, left),
                                                               g.math("SUBTRACT", 1.0, odd)))
    pull = g.math("MULTIPLY", g.math("MULTIPLY", g.math("MULTIPLY", end, tooth), rnd.outputs[1]), b["torn"] * h)
    dx = g.math("MULTIPLY", pull, g.math("SUBTRACT", 1.0, g.math("MULTIPLY", left, 2.0)))   # +x on the left, -x right
    if b.get("slant"):
        dx = g.math("ADD", dx, g.math("MULTIPLY", y, math.tan(math.radians(b["slant"]))))  # the top to the right
    off = g.node("ShaderNodeCombineXYZ")
    g.put(off.inputs[0], dx)
    sp = g.node("GeometryNodeSetPosition")
    g.put(sp.inputs["Geometry"], uv.outputs[0])
    g.put(sp.inputs["Offset"], off.outputs[0])
    mv = g.node("GeometryNodeTransform")
    g.put(mv.inputs["Geometry"], sp.outputs[0])
    mv.inputs["Translation"].default_value = (cx, cy, 0.0)
    st = g.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    g.put(st.inputs["Geometry"], mv.outputs[0])
    st.inputs["Name"].default_value = "mk_alpha"
    g.put(st.inputs["Value"], getattr(g, "opacity", 1.0))
    return st.outputs[0]


def _tree_kinetic(name, P, string, mat):
    """The node group of a kinetic word: String to Curves (tracking keyed) -> typewriter -> Fill Curve on the character
    instances -> per-letter wobble and drip and the attributes the material reads -> Realize -> bent round a ring ->
    weight -> extrude -> placed -> keyed transform about the pivot -> turned round the ring -> only while `Show` says so."""
    kin = P["kin"]
    nt = _new_tree(name)
    g = _G(nt)
    stc = _string_to_curves(g, P["font"], P["align_x"], P["tracking"], P["words"])
    stc.inputs["Size"].default_value = P["em"]
    stc.inputs["Line Spacing"].default_value = P["ls"]
    g.put(stc.inputs["String"], string)
    if "tracking" in kin:
        g.put(stc.inputs["Character Spacing"], _val(g, NODE_NAMES["tracking"], kin["tracking"][0][1] * P["tracking"]))
    if "drip" in kin:
        stc.pivot_mode = "TOP_CENTER"                             # each letter stretches from the middle of its top
        g.piv = stc.outputs["Pivot Point"]
    elif "wobble" in kin:
        stc.pivot_mode = "MIDPOINT"                               # each letter turns about its own middle
        g.piv = stc.outputs["Pivot Point"]
    curves = stc.outputs["Curve Instances"]
    if P["reveal"]:
        curves = _reveal(g, curves)
    fill = g.node("GeometryNodeFillCurve")
    g.put(fill.inputs["Curve"], curves)
    inst = _letters(g, P, fill.outputs[0], kin)
    real = g.node("GeometryNodeRealizeInstances")
    g.put(real.inputs["Geometry"], inst)
    mesh = real.outputs[0]
    if "bend" in kin:
        mesh = RG.bend(g, P, mesh)
    flat, weight = mesh, None                                     # the letters as drawn: the outline grows round them
    if "weight" in kin:
        weight = _val(g, NODE_NAMES["weight"], kin["weight"][0][1])
        mesh = _grown(g, P, mesh, weight)
    mesh = _extruded(g, P, mesh)
    motion = _motion(g, P, kin)
    geo = _placed(g, P, mesh, mat, 0.0, motion)
    if P.get("outline"):
        o = P["outline"]
        reach = o["width"] if weight is None else g.math("ADD", weight, o["width"])   # round the letters as bold
        ring = _extruded(g, P, _outline(g, P, flat, reach))
        join = g.node("GeometryNodeJoinGeometry")
        g.put(join.inputs["Geometry"], geo)
        g.put(join.inputs["Geometry"], _placed(g, P, ring, o["material"], -o["dz"], motion))
        geo = join.outputs[0]
    if P.get("backing"):
        b = P["backing"]
        tape = _tape_mesh(g, P, b)
        if "bend" in kin:
            tape = RG.bend(g, P, tape)
        join = g.node("GeometryNodeJoinGeometry")
        g.put(join.inputs["Geometry"], geo)
        g.put(join.inputs["Geometry"], _placed(g, P, tape, b["material"], -b["dz"], motion))
        geo = join.outputs[0]
    if "show" in kin:
        sw = g.node("GeometryNodeSwitch", input_type="GEOMETRY")
        g.put(sw.inputs[0], g.math("GREATER_THAN", _val(g, "Show", 0.0), 0.5))
        g.put(sw.inputs[2], geo)                                  # inputs: Switch, False (empty), True
        geo = sw.outputs[0]
    out = g.node("NodeGroupOutput")
    g.put(out.inputs[0], geo)
    return nt


def _key_node(ctx, nt, node, keys, interp="LINEAR", scale=1.0):
    """Keys on a Value node's output: frames rounded to 1e-4 (a CONSTANT key must sit on its frame, not 1e-13 after
    it); a list whose values are all one number just sets the node's default."""
    pts = {}
    for t, v in keys:
        pts[round(ctx.frame(t), 4)] = float(v) * scale
    frames = sorted(pts)
    vals = [pts[f] for f in frames]
    n = nt.nodes[node]
    if len(set(round(v, 9) for v in vals)) == 1:
        n.outputs[0].default_value = vals[0]
        return
    K.set_fcurve(nt, f'nodes["{node}"].outputs[0].default_value', 0, frames, vals, interp=interp)


def _key_kinetic(ctx, nt, kin, P):
    """Key every channel of a kinetic word onto its Value nodes; returns how many keys were written."""
    n_keys = 0
    for ch in FX.KEYED:
        if ch in kin:
            _key_node(ctx, nt, NODE_NAMES[ch], kin[ch], scale=P["tracking"] if ch == "tracking" else 1.0)
            n_keys += len(kin[ch])
    if "tint" in kin:
        _key_node(ctx, nt, NODE_NAMES["tint"], kin["tint"]["keys"])
        n_keys += len(kin["tint"]["keys"])
    if "show" in kin:
        on = kin["show"][0]
        keys = [(on - 1.0 / ctx.fps, 0.0), (on, 1.0)] + ([(kin["show"][1], 0.0)] if len(kin["show"]) > 1 else [])
        _key_node(ctx, nt, "Show", keys, "CONSTANT")
        n_keys += len(keys)
    d = kin.get("drip")
    if d:
        end = d["t"] + d["life"] + LY.DRIP_SPREAD + 0.1
        _key_node(ctx, nt, "Drip", [(d["t"] - 1.0 / ctx.fps, -1.0 / ctx.fps), (end, end - d["t"])])
        n_keys += 2
    return n_keys + RG.key(ctx, nt, kin, _key_node)


# ------------------------------------------------------------------------------------------------------ stage
def _ghost(spec, strings):
    """(settings, string of unlit segments) or (None, None): `ghost = true | 0.10` or {strength, text, color}."""
    g = spec.get("ghost")
    if g is None or g is False or (not isinstance(g, (dict, bool)) and float(g) == 0.0):
        return None, None
    g = dict(g) if isinstance(g, dict) else {} if isinstance(g, bool) else {"strength": float(g)}
    return g, g.get("text") or T.ghost_string(max(strings, key=lambda s: (len(s), s)))


def _fade(spec):
    """(keys [(t, gain)], interp) of `fade = [[t, gain], ...]` or {keys, interp}, or (None, None)."""
    f = spec.get("fade")
    if f is None:
        return None, None
    keys, interp = (f.get("keys"), f.get("interp", "LINEAR")) if isinstance(f, dict) else (f, "LINEAR")
    if not keys:
        raise BuildError(f"text {spec['name']!r}: fade needs keys = [[t, gain], ...]")
    if interp not in K.INTERP:
        raise BuildError(f"text {spec['name']!r}: fade interp {interp!r} must be one of {sorted(K.INTERP)}")
    return sorted((float(t), float(g)) for t, g in keys), interp


def _halo_spec(spec):
    """{strength, size} of `halo = true | {strength, size}`, or None."""
    h = spec.get("halo")
    if h is None or h is False:
        return None
    h = dict(h) if isinstance(h, dict) else {}
    return {"strength": float(h.get("strength", HALO_STRENGTH)), "size": float(h.get("size", HALO_SIZE))}


def _measurer(coll, cache, font, font_label, align, tracking, words):
    """The shared _Measure of a font / alignment / spacing combination."""
    tag = f"{font_label}|{align}|{tracking:g}|{words:g}"
    if tag not in cache["measure"]:
        cache["measure"][tag] = _Measure(coll, font, ALIGN_X[align], tracking, words, str(len(cache["measure"])),
                                         (cache.get("cover") or {}).get(font_label))
    return cache["measure"][tag]


# ------------------------------------------------------------------------------------------------------ glyphs
class _Glyphs:
    """Each character's filled outline in a font at em size 1 (String to Curves -> Realize -> Fill Curve), read off a
    throwaway geometry-nodes object: (V2, CCW triangles) or None when the font draws nothing for it."""

    def __init__(self, coll, font, tag):
        self.nt = current().make("node_group", f"mk_block_glyph_{tag}", tree_type="GeometryNodeTree")
        nt = self.nt
        nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        self.sid = nt.interface.new_socket("String", in_out="INPUT", socket_type="NodeSocketString").identifier
        gin = nt.nodes.new("NodeGroupInput")
        stc = nt.nodes.new("GeometryNodeStringToCurves")
        stc.align_x, stc.align_y = "LEFT", "TOP_BASELINE"
        if font is not None:
            stc.font = font
        stc.inputs["Size"].default_value = 1.0
        nt.links.new(gin.outputs["String"], stc.inputs["String"])
        real = nt.nodes.new("GeometryNodeRealizeInstances")
        nt.links.new(stc.outputs["Curve Instances"], real.inputs["Geometry"])
        fill = nt.nodes.new("GeometryNodeFillCurve")
        fill.mode = "TRIANGLES"
        nt.links.new(real.outputs[0], fill.inputs["Curve"])
        out = nt.nodes.new("NodeGroupOutput")
        nt.links.new(fill.outputs[0], out.inputs[0])
        self.ob = current().make("mesh", f"mk_block_glyph_{tag}", coll, data=None)
        self.mod = self.ob.modifiers.new("Glyph", "NODES")
        self.mod.node_group = nt
        self._cache = {}
        self._cap = None

    def get(self, c):
        if c in self._cache:
            return self._cache[c]
        self.mod[self.sid] = c
        got = current().mesh(self.ob, tag=True)
        res = None
        if len(got.triangles):
            V2 = got.vertices[:, :2].astype(float)
            T3 = got.triangles.copy()
            a, b = V2[T3[:, 1]] - V2[T3[:, 0]], V2[T3[:, 2]] - V2[T3[:, 0]]
            cw = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0
            T3[cw] = T3[cw][:, ::-1]                       # every triangle counter-clockwise, facing out of the face
            res = (V2, T3)
        self._cache[c] = res
        return res

    def draws(self, c):
        return self.get(c) is not None

    def cap(self):
        """The height of a capital per em (E, else H): what a block's letter is sized by."""
        if self._cap is None:
            for c in ("E", "H"):
                g = self.get(c)
                if g is not None:
                    self._cap = float(g[0][:, 1].max() - g[0][:, 1].min())
                    break
            else:
                raise T.TextError("the font has neither E nor H to take a cap height from")
        return self._cap

    def close(self):
        sc = current()
        sc.remove(self.ob)
        sc.remove(self.nt)


# ------------------------------------------------------------------------------------------------------ materials
def block_material(sc, ctx, hexcol, role, glow, lit):
    """PART "material": the material of one block colour (`hexcol`, its `role`): the colour shaded from the camera's
    side (a fixed light in camera space, a gloss highlight) as emission times `glow`, plus `lit` of a Principled
    surface lit by the scene. Blender's unique name `mk_block_<role>_<hex>` (two of one colour with another glow or lit
    are `.001` ...)."""
    m = current().make("node_material", f"mk_block_{role}_{hexcol.lstrip('#')}", replace=False)
    nt = m.node_tree
    rgb = PAL.linear(hexcol)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    vt = nt.nodes.new("ShaderNodeVectorTransform")
    vt.vector_type, vt.convert_from, vt.convert_to = "NORMAL", "WORLD", "CAMERA"
    nt.links.new(geo.outputs["Normal"], vt.inputs[0])
    light = np.asarray(LIGHT, float) / np.linalg.norm(LIGHT)
    half = light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    nt.links.new(vt.outputs[0], dot.inputs[0])
    dot.inputs[1].default_value = tuple(light)
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value, ramp.inputs["From Max"].default_value = -1.0, 1.0
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = SHADE
    nt.links.new(dot.outputs["Value"], ramp.inputs["Value"])
    hdot = nt.nodes.new("ShaderNodeVectorMath")
    hdot.operation = "DOT_PRODUCT"
    nt.links.new(vt.outputs[0], hdot.inputs[0])
    hdot.inputs[1].default_value = tuple(half)
    clamp = nt.nodes.new("ShaderNodeMath")
    clamp.operation = "MAXIMUM"
    nt.links.new(hdot.outputs["Value"], clamp.inputs[0])
    clamp.inputs[1].default_value = 0.0
    power = nt.nodes.new("ShaderNodeMath")
    power.operation = "POWER"
    nt.links.new(clamp.outputs[0], power.inputs[0])
    power.inputs[1].default_value = GLOSS[1]
    gloss = nt.nodes.new("ShaderNodeMath")
    gloss.operation = "MULTIPLY"
    nt.links.new(power.outputs[0], gloss.inputs[0])
    gloss.inputs[1].default_value = GLOSS[0] if role != "wood" else 0.5 * GLOSS[0]
    shaded = nt.nodes.new("ShaderNodeVectorMath")
    shaded.operation = "SCALE"
    shaded.inputs[0].default_value = rgb
    nt.links.new(ramp.outputs["Result"], shaded.inputs["Scale"])
    shine = nt.nodes.new("ShaderNodeCombineXYZ")
    for i in range(3):
        nt.links.new(gloss.outputs[0], shine.inputs[i])
    colour = nt.nodes.new("ShaderNodeVectorMath")
    colour.operation = "ADD"
    nt.links.new(shaded.outputs["Vector"], colour.inputs[0])
    nt.links.new(shine.outputs[0], colour.inputs[1])
    em = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(colour.outputs["Vector"], em.inputs["Color"])
    em.inputs["Strength"].default_value = float(glow)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    shader = em.outputs[0]
    if lit > 0:
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = ROUGH[role]
        lit_out = bsdf.outputs[0]
        if lit < 1:
            dark = nt.nodes.new("ShaderNodeEmission")
            dark.inputs["Strength"].default_value = 0.0
            mix = nt.nodes.new("ShaderNodeMixShader")
            mix.inputs["Fac"].default_value = float(lit)
            nt.links.new(dark.outputs[0], mix.inputs[1])
            nt.links.new(bsdf.outputs[0], mix.inputs[2])
            lit_out = mix.outputs[0]
        add = nt.nodes.new("ShaderNodeAddShader")
        nt.links.new(shader, add.inputs[0])
        nt.links.new(lit_out, add.inputs[1])
        shader = add.outputs[0]
    nt.links.new(shader, out.inputs["Surface"])
    m.diffuse_color = (*rgb, 1.0)
    return m


def ink_material(sc, ctx, name, rgb, dry, glossy):
    """PART "material": handwriting ink's material `name`. Principled ink, alpha 1 once the clock has passed the
    fragment's `tw`. Glossy: fresh ink (wet 1 falling to 0 over `dry` seconds) is deeper, shines (coat, low roughness)
    and dries matte."""
    """Principled ink, alpha 1 once the clock has passed the fragment's `tw`. Glossy: fresh ink (wet 1 falling to 0
    over `dry` seconds) is deeper, shines (coat, low roughness) and dries matte."""
    m = current().make("node_material", name)
    nb = NK.NB(m.node_tree)
    m.surface_render_method = "DITHERED"
    tw = nb.attr("tw", "Fac")
    clock = nb.attr(CLOCK, "Fac", "OBJECT")
    shown = nb.math("GREATER_THAN", clock, tw)
    if glossy:
        wet = nb.remap(nb.math("SUBTRACT", clock, tw), 0.0, dry, 1.0, 0.0)
        col = nb.mixc(wet, (*rgb, 1.0), (*(c * DEEPER for c in rgb), 1.0))
        sh = nb.principled(col, rough=nb.remap(wet, 0.0, 1.0, ROUGH_DRY, ROUGH_WET), coat=wet, coat_rough=COAT_ROUGH,
                           alpha=shown)
    else:
        sh = nb.principled((*rgb, 1.0), rough=ROUGH_DRY, alpha=shown)
    nb.output(sh)
    return m


# ------------------------------------------------------------------------------------------------------ the makers
def _type_cache(ctx):
    """(the per-build cache, whether it is this maker's own): Blender's build shares `ctx.type_cache` between makers."""
    c = getattr(ctx, "type_cache", None)
    if c is not None:
        return c, False
    return new_cache(), True


def new_cache():
    return {"fonts": {}, "measure": {}, "kmats": {}, "cover": {}}


def close_cache(cache):
    """Remove the throwaway measuring objects of `cache`."""
    for m in cache["measure"].values():
        m.close()
    cache["measure"].clear()


def _font(ctx, ref, cache):
    """(VectorFont or None for the built-in font, label) for a registry slug or a file (build/text.py `font_path`);
    fonts are packed. The code points the file draws itself go to `cache["cover"][label]` (None: not known, as for the
    built-in font)."""
    if not ref:
        return None, "builtin"
    ref = str(ref)
    if ref in cache["fonts"]:
        return cache["fonts"][ref], ref
    path = TX.font_path(ctx, ref)
    vf = ctx.sc.make("font", None, path=path)
    try:                                        # what it draws itself: Blender quietly draws the rest in a fallback face
        cover = GL.codepoints(path)
    except GL.FontError as e:
        ctx.log(f"WARNING font {ref}: {e}; the characters it lacks are not checked")
        cover = None
    cache.setdefault("cover", {})[ref] = cover
    cache["fonts"][ref] = vf
    return vf, ref


def measure(sc, ctx, coll, font, tracking, words, leading, s):
    """DATA PART "measure": {w, y0, y1, cap} of the ink of string `s` at em size 1 in `font` (a registry slug, a file or
    None), centred, with `tracking`, word spacing `words` and line spacing `leading` cap heights; None when the font
    draws nothing for it."""
    cache, own = _type_cache(ctx)
    try:
        vf, label = _font(ctx, font, cache)
        meas = _measurer(coll, cache, vf, label, "center", tracking, words)
        cap = meas.cap_ratio()
        b = meas.ink(s, leading * cap)
        return None if b is None else {"w": b[2] - b[0], "y0": b[1], "y1": b[3], "cap": cap}
    finally:
        if own:
            close_cache(cache)


def glyph(sc, ctx, coll, font, c):
    """DATA PART "glyph": character `c`'s filled outline at em size 1 in `font` (String to Curves -> Realize -> Fill
    Curve): (V2 [n, 2] float, CCW triangles [t, 3] int32), or None when the font draws nothing for it."""
    cache, own = _type_cache(ctx)
    try:
        vf, label = _font(ctx, font, cache)
        key = ("blocks", label)
        if key not in cache["measure"]:
            cache["measure"][key] = _Glyphs(coll, vf, f"{len(cache['measure'])}")
        g = cache["measure"][key].get(c)
        return None if g is None else (g[0].tolist(), g[1].tolist())     # plain data: a part's `returns`
    finally:
        if own:
            close_cache(cache)


def make_text(sc, ctx, coll, spec, place):
    """PART "text": the text object of `spec` (one text: a word of lyrics, a call, a sign), unparented. `place`: (F the
    frame 4x4 in its parent's frame or the world, panel (w, h) or None, owner (kind, name), label, parented). Returns
    (object, report, {"mk_states": [...]}): the states its geometry takes between keys (`_states`), which the part
    maker captures as meshes of their own (mkmmd/blender/part_dump.py); Blender's build drops them."""
    cache, own = _type_cache(ctx)
    try:
        return _text(ctx, coll, spec, place, cache)
    finally:
        if own:
            close_cache(cache)


def _text(ctx, coll, spec, place, cache):
    name = spec["name"]
    negative = SR.negative_spec(spec)
    kin = FX.kinetic_spec(spec)
    backing = FX.backing_spec(spec)
    if backing and SR.screen_spec(spec) is not None:
        if "glow" not in (spec["backing"] if isinstance(spec["backing"], dict) else {}):
            backing["glow"] = 1.0                   # the screen layer has no lights: the paper is its own emission
    outline = FX.outline_spec(spec)
    if (backing or outline) and kin is None:      # a strip or ring behind a plain text: the kinetic tree builds it too
        kin = FX.kinetic_spec({**spec, "kinetic": {}})
    lyric = spec.get("lyric")
    F, panel, owner, label, parented = place
    panel = tuple(panel) if panel is not None else None
    owner = tuple(owner)
    strings, number = TX._content(ctx, spec)
    reveal = spec.get("reveal")
    if reveal is not None and not (isinstance(reveal, dict) and "from" in reveal and "to" in reveal):
        raise BuildError(f"text {name!r}: reveal needs {{from = t, to = t}} (clip seconds)")
    glow = float(spec.get("glow", 1.0))
    if ("blink" in spec or "flicker" in spec or "fade" in spec) and glow <= 0:
        raise BuildError(f"text {name!r}: blink, flicker and fade modulate the glow; set glow > 0")
    font, font_label = _font(ctx, spec.get("font"), cache)
    align, valign = T.parse_align(spec.get("align"), spec.get("valign"))
    tracking, words = float(spec.get("tracking", 1.0)), float(spec.get("word_spacing", 1.0))
    meas = _measurer(coll, cache, font, font_label, align, tracking, words)
    cap_ratio = meas.cap_ratio()
    ls = float(spec.get("leading", 1.5)) * cap_ratio
    lacks = GL.missing(meas.cover, "".join(strings))  # drawn in Blender's fallback face: another weight, another style
    if lacks:
        what = (f"{len(lacks)} character(s) of the word ({lyric[0]}, {lyric[1]})" if lyric is not None
                else ", ".join(f"{c} (U+{ord(c):04X})" for c in lacks))
        ctx.log(f"WARNING text {name}: the font {font_label} has no glyph for {what}; Blender draws it in a fallback face")

    # layout: the ink of everything the text can show (and of its ghost segments) decides size and place
    ghost, ghost_text = _ghost(spec, strings)
    boxes = [b for b in (meas.ink(s, ls) for s in strings + ([ghost_text] if ghost_text else [])) if b]
    if not boxes:
        shown = f"the word ({lyric[0]}, {lyric[1]})" if lyric is not None else repr(strings[0])
        raise BuildError(f"text {name!r}: the font draws nothing for {shown}")
    ref0 = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    ref = ref0
    if kin and kin.get("headroom"):          # the letters spread: the fit leaves room for the widest the word gets
        h = 1.0 + kin["headroom"]
        ref = (ref0[0] * h, ref0[1], ref0[2] * h, ref0[3])
    lay = T.plan_layout(ref, cap_ratio, panel=panel, size=spec.get("size"), fit=spec.get("fit"), align=align,
                        valign=valign, offset=spec.get("offset", (0.0, 0.0)))
    warn = None
    if not lay.fits:
        warn = f"ink {lay.ink[0]:.3f} x {lay.ink[1]:.3f} m is larger than the {panel[0]:.3f} x {panel[1]:.3f} m panel"
        ctx.log(f"WARNING text {name}: {warn}")

    # look
    try:
        rgb = NK.rgb(ctx.palette, spec.get("color", "text"))
        grgb = None
        if ghost is not None:
            lit = NK.hexof(ctx.palette, spec.get("color", "text"))
            grgb = NK.rgb(ctx.palette, ghost["color"] if "color" in ghost
                          else T.ghost_colour(lit, ctx.palette["muted"]))
        to_rgb = NK.rgb(ctx.palette, kin["tint"]["color"]) if kin and "tint" in kin else None
        if backing:
            backing["rgb"] = NK.rgb(ctx.palette, backing["color"])
            backing["pattern_rgb"] = NK.rgb(ctx.palette, backing["pattern_color"])
        if outline:
            outline["rgb"] = NK.rgb(ctx.palette, outline["color"])
    except KeyError as e:
        raise BuildError(f"text {name!r}: {e.args[0]}")
    haze = _haze(ctx, spec, owner)
    fade, fade_interp = _fade(spec)
    gains = ("Gain", "Fade") if fade else ("Gain",)
    lit = float(spec.get("lit", 1.0))
    if not 0.0 <= lit <= 1.0:
        raise BuildError(f"text {name!r}: lit is a share of the scene's light, 0..1")
    if kin is not None:
        mats = {"lit": _kinetic_material(cache, rgb, glow, to_rgb, haze, lit)}
    else:
        mats = {"lit": _material(f"{name}_text", rgb, glow, haze, gains, lit)}
    if ghost is not None:
        g_glow = glow * T.display_share(ghost.get("strength", GHOST_STRENGTH))
        mats["ghost"] = _additive(f"{name}_ghost", grgb, g_glow, ("Fade",) if fade else ())
    halo = _halo_spec(spec)
    if halo is not None:
        mats["halo"] = _additive(f"{name}_halo", rgb, glow * halo["strength"] / HALO_COPIES, gains)

    # object: a modifier on an empty mesh (the stage parents it to its owner)
    P = {"font": font, "align_x": ALIGN_X[align], "tracking": tracking, "words": words, "em": lay.em, "ls": ls,
         "tx": lay.tx, "ty": lay.ty, "depth": float(spec.get("depth", 0.0)), "reveal": bool(reveal),
         "ghost_text": ghost_text, "halo_r": (halo["size"] * lay.cap) if halo else 0.0}
    if kin is not None:
        cx, cy = lay.tx + 0.5 * (ref0[0] + ref0[2]) * lay.em, lay.ty
        cy += {"center": 0.5 * (ref0[1] + ref0[3]), "bottom": ref0[1], "top": ref0[3]}[kin.get("pivot", "center")] * lay.em
        P.update(kin=kin, pivot=(cx, cy), panel=panel)
        if outline:
            outline["material"] = _kinetic_material(cache, outline["rgb"], 1.0, None, haze, 0.0, outline["alpha"])
            P["outline"] = outline
        if backing:
            ink_w = (ref0[2] - ref0[0]) * (1.0 + 0.8 * (kin.get("headroom") or 0.0))
            w, h = FX.tape_size(backing, ink_w, ref0[3] - ref0[1], lay.em)
            backing.update(size=(w, h), centre=(0.5 * (ref0[0] + ref0[2]) * lay.em, 0.5 * (ref0[1] + ref0[3]) * lay.em))
            backing["material"] = _tape_material(f"{name}_tape", backing, backing["rgb"], backing["pattern_rgb"], w, h)
            P["backing"] = backing
        nt = _tree_kinetic(f"mk_text_{name}", P, strings[0], mats["lit"])
    else:
        nt = _tree(f"mk_text_{name}", P, strings[0] if number is None else number, mats)
    ob = ctx.sc.make("mesh", name, coll, None, data=None)
    ob.modifiers.new("Text", "NODES").node_group = nt
    M = Matrix([list(map(float, r)) for r in F])
    if not parented:
        ctx.sc.place(ob, M)
    else:
        ob.matrix_basis = M
    ob.visible_shadow = P["depth"] > 0
    if SR.screen_spec(spec) is not None:           # type of the picture: drawn by the screen layer, never by a scene render
        ob["mk_screen"] = 1
        ob.hide_render = ob.hide_viewport = True
        show = (kin or {}).get("show")             # the frames it is on screen: the layer skips the pass without it
        if show:
            ob["mk_show"] = [int(round(ctx.frame(show[0]))),
                             int(round(ctx.frame(show[1]))) if len(show) > 1 else 1_000_000]
    if lyric is not None:                  # which sung word this is, as numbers (the text itself lives in the nodes)
        ob["mk_lyric"] = [int(lyric[0]), int(lyric[1])]
    if spec.get("_aspect") is not None and spec.get("_multi"):     # rendered in that output only (scene.bind_aspect)
        ob["mk_aspect"] = str(spec["_aspect"])
    if spec.get("knockout"):                       # reversed over silhouette shots whatever their `knockout` table says
        ob["mk_knockout"] = 1
    if negative:                                   # coverage into the negative layer, which inverts the picture (mk post)
        ob["mk_negative"] = 1
    if spec.get("_shot") is not None:
        ob["mk_shot"] = str(spec["_shot"])

    # time: keys on node inputs (a number, the typewriter ramp, the emission gain, kinetic channels), nothing else moves
    n_keys = 0
    if number is not None:
        _key(nt, 'nodes["Value"].outputs[0].default_value', number["keys"], ctx, number["interp"])
    if reveal:
        _key(nt, 'nodes["Reveal"].outputs[0].default_value',
             T.reveal_keys(float(reveal["from"]), float(reveal["to"]), ctx.fps), ctx, "LINEAR")
    if kin is not None:
        n_keys = _key_kinetic(ctx, nt, kin, P)
    gain = None
    for kind, fn in (("blink", T.blink_keys), ("flicker", T.flicker_keys)):
        if kind in spec:
            keys = fn(spec[kind], ctx.time(ctx.start), ctx.time(ctx.end))
            gain = keys if gain is None else T.product_keys(gain, keys)
    if gain:
        _key(mats["lit"].node_tree, 'nodes["Gain"].outputs[0].default_value', gain, ctx, "CONSTANT")
        if "halo" in mats:
            _key(mats["halo"].node_tree, 'nodes["Gain"].outputs[0].default_value', gain, ctx, "CONSTANT")
    for m in mats.values():
        if fade:
            _key(m.node_tree, 'nodes["Fade"].outputs[0].default_value', fade, ctx, fade_interp)

    info = {"on": label, "font": font_label, "cap_mm": round(lay.cap * 1000, 2), "em_mm": round(lay.em * 1000, 2),
            "ink_m": [round(v, 4) for v in lay.ink], "panel_m": list(panel) if panel else None, "fits": lay.fits,
            "strings_measured": len(strings)}
    if lyric is None:                    # a word of lyrics never leaves its text in a report
        widest = max(strings, key=len).replace("\n", " / ")
        info["widest"] = widest if len(widest) <= 40 else widest[:37] + "..."
    else:
        info["lyric"] = list(lyric)
        info["chars"] = len(strings[0])
    if kin:
        info["kinetic_keys"] = n_keys
        if "show" in kin:
            info["frames"] = [int(round(ctx.frame(kin["show"][0]))),
                              int(round(ctx.frame(kin["show"][1]))) if len(kin["show"]) > 1 else None]
    if warn:
        info["warning"] = warn
    if lacks:
        info["missing_glyphs"] = len(lacks)
    if number is not None:
        info["value_keys"] = len(number["keys"])
    capture = {"mk_states": _states(ob.name, nt, strings[0], number, bool(reveal))}
    if kin is not None:                     # the maker runs the capture: a screen word's prototypes, a world word's mesh
        args = _kinetic(ob.name, nt, P, kin, M)
        if SR.screen_spec(spec) is not None:
            capture["mk_kinetic"] = {"mk_capture": "mkmmd.blender.screentype_capture:capture", "args": args}
        else:                               # the world capture reads no value ranges
            args.pop("ranges", None)
            capture["mk_kinetic"] = {"mk_capture": "mkmmd.blender.worldtype_capture:capture", "args": args}
    return ob, info, capture


# a kinetic word's Value nodes at rest: what the capture of its prototypes sets (Tracking stays as built)
NEUTRAL = {"Pop": 1.0, "SquashX": 1.0, "SquashY": 1.0, "Rot": 0.0, "Yaw": 0.0, "Pitch": 0.0, "Dx": 0.0, "Dy": 0.0,
           "DxPanel": 0.0, "DyPanel": 0.0, RG.ORBIT: 0.0, "Weight": 0.0, RG.WOB_AMP: 0.0, "Opacity": 1.0, "Tint": 0.0,
           "Show": 1.0, "Reveal": 1.0, "Drip": -1.0}


def _kinetic(obname, nt, P, kin, M):
    """What the part maker needs to capture a kinetic word's prototypes (the screen encoding, mkmmd/native/screentype.py):
    the object and its tree, the Value nodes' rest values and defaults, and the tree's constants (the text's own frame:
    `basis` is the object's matrix_basis; the stage parents it after), and `ranges`: [min, max] of the values each keyed
    Value node takes (as `_key_kinetic` keys them)."""
    values = {n.name: float(n.outputs[0].default_value) for n in nt.nodes if n.bl_idname == "ShaderNodeValue"}
    o, w, b, out = kin.get("orbit"), kin.get("wobble"), P.get("backing"), P.get("outline")
    keyed = {NODE_NAMES[ch]: [float(v) * (P["tracking"] if ch == "tracking" else 1.0) for _, v in kin[ch]]
             for ch in FX.KEYED if ch in kin}
    if "tint" in kin:
        keyed[NODE_NAMES["tint"]] = [float(v) for _, v in kin["tint"]["keys"]]
    if o:
        keyed[RG.ORBIT] = [float(v) for _, v in o["keys"]]
    if w:
        keyed[RG.WOB_AMP] = [float(v) for _, v in w["amp"]]
        keyed[RG.WOB_PHASE] = [float(v) for _, v in w["phase"]]
    ranges = {k: [min(v), max(v)] for k, v in keyed.items() if k in values and v}
    return {"object": obname, "tree": nt.name, "defaults": values, "ranges": ranges,
            "neutral": {k: v for k, v in NEUTRAL.items() if k in values},
            "constants": {"em": P["em"], "align_x": P["align_x"], "tx": P["tx"], "ty": P["ty"],
                          "tracking": P["tracking"], "pivot": list(P["pivot"]),
                          "panel": list(P["panel"]) if P["panel"] else None,
                          "persp": kin.get("persp", FX.PERSP) * P["em"],
                          "orbit": None if not o else {"center": list(o["center"]), "track": o.get("track")},
                          "wobble": None if not w else {k: w[k] for k in ("amount", "sway", "tilt", "wave")},
                          "bend": bool(kin.get("bend")), "drip": bool(kin.get("drip")), "weight": "weight" in kin,
                          "outline": None if not out else {"dz": out["dz"], "keyed": "weight" in kin},
                          "backing": None if not b else {"dz": b["dz"]},
                          "basis": [list(r) for r in M]}}


def _states(obname, nt, string, number, reveal):
    """The inputs that change a text's geometry between keys, each with one value inside each of its states: a `value`
    text's Value node by the string the formatted number shows (every one the sweep from the lowest key to the highest
    reaches), the typewriter's Reveal ramp by the characters shown (-1: none; (c - 1) / (L - 1): c of L)."""
    out = []
    if number is not None:
        nf, vals = number["nf"], [v for _, v in number["keys"]]
        lo, hi = float(min(vals)), float(max(vals))
        step = 10.0 ** -nf.decimals
        k0, k1 = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
        sweep = np.arange(k0, k1 + 1) * step if 0 <= k1 - k0 <= 4000 else np.linspace(lo, hi, 4001)
        values = {}
        for v in np.concatenate([[lo], sweep, [hi]]):
            values.setdefault(nf.format(float(v)), float(v))
        out.append({"object": obname, "node": [nt.name, "Value", "outputs", 0], "values": values})
    if reveal:
        L = len(string)
        out.append({"object": obname, "node": [nt.name, "Reveal", "outputs", 0],
                    "values": {str(c): (-1.0 if c == 0 else (c - 1) / max(L - 1, 1)) for c in range(L + 1)}})
    return out

