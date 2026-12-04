"""blocktype: type set in 3D toy alphabet blocks (docs/design.md: Text, Block type). Called by the text stage for a
[[text]] with `lyrics = {style = "blocks", ...}` (the sung words) or with `text` and `blocks = {...}` (a label).

mkmmd/core/blocktype.py decides the blocks (one per letter or digit), what their faces show, where they stand, how big they
are and how each moves; this module builds them:

  an empty `<name>` (`@<output>` for one output of several) where the text's panel is, turned by `blocks.view` and scaled by
       the block's edge, so the blocks below it live in edges; `[[key]]` can move the whole set by its name
  per block a mesh object `<name>_l<line>w<word>c<letter>` (a label's `<name>_c<k>`) under it, keyed: location, rotation
       (quaternion) and scale on the frames it moves (LINEAR, the straight runs dropped), its scale 0 before it drops in
       and after it is gone (CONSTANT steps), so a render needs no Python; it carries `mk_lyric = [line, word]` and
       `mk_block = letter`, and as screen type `mk_screen` and `mk_show` like any screen text
  one mesh per distinct block (a rounded cube with its glyphs, rim and pictures), the glyphs' filled outlines read off a
       throwaway String to Curves / Fill Curve object in the entry's font, so the letters become geometry and no string
       is left in the .blend
  palette materials shared by colour: the paint shades itself from the camera's side (a light over the viewer's left
       shoulder, in camera space) as emission times `glow`, so screen type, which is drawn with the lights off, still
       reads as solid blocks; in the scene `lit` adds the lit Principled surface on top

The timeline is read here and nowhere else; the letters never reach a log line, an error, a report or an object property."""
import numpy as np

from ...scn import current
from ...scn.xf import Matrix

from ...core import blocktype as BT
from ...core import exact
from ...core import lanes as LN
from ...core import screentype as SR
from ...core import typeset as T
from .. import keys as K
from . import BuildError
from . import text as TX

is_blocks = BT.is_blocks

GLOW = {True: 1.0, False: 0.3}        # default emission of the self-shaded paint, screen type / in the scene
LIT = {True: 0.0, False: 1.0}         # default share of the scene's light (screen type is drawn with the lights off)
MAX_OBJECT = 63                       # bytes Blender keeps of a name (UTF-8: a kana or kanji takes 3)


# ------------------------------------------------------------------------------------------------------ glyphs
class _Glyphs:
    """Each character's filled outline in a font at em size 1: (V2, CCW triangles) or None when the font draws nothing
    for it; a data part each (mkmmd.blender.scn_ext_type.glyph: Blender's String to Curves and Fill Curve)."""

    def __init__(self, ctx, coll, font):
        self.ctx, self.coll, self.font = ctx, coll, font
        self.files = TX._font_files(ctx, font)
        self._cache = {}
        self._cap = None

    def get(self, c):
        if c in self._cache:
            return self._cache[c]
        table = {"font": self.font, "c": c}
        g = self.ctx.sc.part("glyph", TX.key_name(table), f"{TX.EXT}:glyph", self.ctx.sc, self.ctx, self.coll, self.font,
                             c, table=table, files=self.files, makers=[f"{TX.EXT}:glyph"])
        res = None if g is None else (np.asarray(g[0], float), np.asarray(g[1], np.int32))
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

# ------------------------------------------------------------------------------------------------------ materials
def _material(ctx, cache, colour, role, glow, lit):
    """The shared material of one colour and role (a part: mkmmd.blender.scn_ext_type.block_material, the colour shaded
    from the camera's side as emission times `glow`, plus `lit` of a Principled surface lit by the scene)."""
    hexcol = TX.hexof(ctx.palette, colour)
    key = (hexcol, role, round(glow, 4), round(lit, 4))
    mats = cache.setdefault("block_mats", {})
    if key in mats:
        return mats[key]
    table = {"hex": hexcol, "role": role, "glow": glow, "lit": lit}
    mats[key] = ctx.sc.part("material", f"mk_block_{TX.key_name(table)}", f"{TX.EXT}:block_material", ctx.sc, ctx,
                            hexcol, role, glow, lit, table=table, makers=[f"{TX.EXT}:block_material"])
    return mats[key]

# ------------------------------------------------------------------------------------------------------ meshes
def _mesh(name, m, n_slots):
    """A Blender mesh of a block (mkmmd.core.blocktype.Mesh): its polygons, the normal of every corner, `n_slots`
    material slots that each object fills with its own colours."""
    me = current().make("mesh_data", name, vertices=m.V, loop_total=m.sizes, loops=m.loops, material_index=m.mats,
                        smooth=True, normals=m.normals)
    for _ in range(n_slots):
        me.materials.append(None)
    return me


# ------------------------------------------------------------------------------------------------------ keys
def _key(ob, path, index, frames, values, steps=()):
    """LINEAR keys on whole frames, the straight runs dropped (mkmmd.core.blocktype.thin), the keys at `steps` (indices
    into frames) CONSTANT."""
    frames, values = np.asarray(frames, float), np.asarray(values, float)
    keep = BT.thin(frames, values)
    keep = np.union1d(keep, np.asarray(steps, int)) if len(steps) else keep
    fc = K.set_fcurve(ob, path, index, frames[keep], values[keep], interp="LINEAR")
    for i in steps:
        fc.keyframe_points[int(np.searchsorted(keep, i))].interpolation = "CONSTANT"


def _key_block(ctx, ob, b):
    """A block's keys: location and rotation on its frames, its scale stepped from 0 to the first key and back to 0 on the
    frame it is gone from."""
    k = b.keys
    f = ctx.frame0 + k["frames"].astype(float)
    for i in range(3):
        _key(ob, "location", i, f, k["loc"][:, i])
    for i in range(4):
        _key(ob, "rotation_quaternion", i, f, k["quat"][:, i])
    fs = np.concatenate([[f[0] - 1.0], f, [ctx.frame0 + b.off]])
    n = len(fs)
    for i in range(3):
        vs = np.concatenate([[0.0], k["scale"][:, i], [0.0]])
        _key(ob, "scale", i, fs, vs, steps=(0, n - 2))


# ------------------------------------------------------------------------------------------------------ build
def _hits(ctx, name, opts):
    if not opts["hits"]:
        return None
    rel = (ctx.data.get("audio") or {}).get("hits")
    if not rel:
        raise BuildError(f"text {name!r}: blocks.hits reads the [audio] hits file and the project names none (`mk timeline "
                         f"hits` writes it)")
    try:
        return LN.load(ctx.path(rel))
    except LN.LaneError as e:
        raise BuildError(f"text {name!r}: blocks.hits: {e}") from None


def _glyphs(ctx, coll, cache, font):
    """The glyph reader of a font (a registry slug, a file or None), one a build."""
    readers = cache.setdefault("block_glyphs", {})
    if font not in readers:
        readers[font] = _Glyphs(ctx, coll, font)
    return readers[font]


def build(ctx, coll, spec, suffix, cache):
    """Build a [[text]] set in blocks (one output's version of it, `suffix` its `@<output>`); returns the stage report:
    the plan's summary in Blender frames, where it stands, the font, the edge and the words' frames, never their text."""
    name = spec.get("name", "?")
    try:
        screen = SR.screen_spec(spec) is not None
        if SR.negative_spec(spec):
            raise T.TextError("negative does not apply to blocks (toy blocks are painted solids: their coverage is a "
                              "shape, not type to invert); drop negative or blocks")
        opts = BT.options(spec, screen)
    except (BT.BlockError, T.TextError) as e:
        msg = str(e)
        raise BuildError(msg if msg.startswith("text ") else f"text {name!r}: {msg}") from None
    parent, inverse, F, panel, owner, label = TX._place(ctx, spec)
    top = bottom = None
    if screen:                                         # the picture's top and bottom edges in the panel frame
        top, bottom = 0.5 - float(F[1][3]), -0.5 - float(F[1][3])
    tl = None
    if spec.get("lyrics") is not None:
        from . import wordtype as LYB
        tl = LYB._timeline(ctx, spec)
    hits = _hits(ctx, name, opts)
    font = spec.get("font")
    font_label = str(font) if font else "builtin"
    glyphs = _glyphs(ctx, coll, cache, font)
    try:
        cap = glyphs.cap()
        plan = BT.plan(spec, fps=ctx.fps, frame0=ctx.frame0, tl=tl, panel=panel, top=top, bottom=bottom, hits=hits,
                       end=ctx.end - ctx.frame0 + 1, screen=screen, draws=glyphs.draws)
    except (BT.BlockError, T.TextError) as e:
        msg = str(e)
        raise BuildError(msg if msg.startswith("text ") else f"text {name!r}: {msg}") from None
    if not plan.blocks:
        raise BuildError(f"text {name!r}: no block is ever on screen (every word lands after the cut)")

    ename = f"{name}{suffix}"
    if ctx.sc.objects.get(ename) is not None:
        raise BuildError(f"text {name!r}: an object named {ename!r} exists already")
    root = ctx.sc.make("empty", ename, coll)
    root.empty_display_size = 0.5
    M = Matrix([list(map(float, r)) for r in exact.mm(np.asarray(F, float), plan.matrix)])
    if parent is None:
        ctx.sc.place(root, M)
    else:
        root.parent = parent
        if inverse is not None:
            root.matrix_parent_inverse = inverse
        root.matrix_basis = M
    multi = spec.get("_aspect") is not None and spec.get("_multi")
    if multi:
        root["mk_aspect"] = str(spec["_aspect"])

    glow = float(spec.get("glow", GLOW[screen]))
    lit = 0.0 if screen else float(spec.get("lit", LIT[screen]))
    if not 0.0 <= lit <= 1.0 or glow < 0:
        raise BuildError(f"text {name!r}: lit is a share of the scene's light, 0..1, and glow at least 0")
    meshes = cache.setdefault("block_meshes", {})
    words = {}
    for b in plan.blocks:
        oname = f"{name}_{b.tag}{suffix}"
        if len(oname.encode("utf-8")) > MAX_OBJECT:
            raise BuildError(f"text {name!r}: the block name {oname!r} takes {len(oname.encode('utf-8'))} bytes (UTF-8), "
                             f"over {MAX_OBJECT}: shorten the entry's name")
        if ctx.sc.objects.get(oname) is not None:
            raise BuildError(f"text {name!r}: an object named {oname!r} exists already")
        mkey = (font_label, b.mesh)
        if mkey not in meshes:
            m = BT.block_mesh(b.mesh, glyphs.get, cap)
            meshes[mkey] = _mesh(f"mk_block_{len(meshes)}", m, len(b.colors))
        ob = ctx.sc.make("mesh", oname, coll, root, data=meshes[mkey])
        ob.rotation_mode = "QUATERNION"
        try:
            for i, col in enumerate(b.colors):
                role = "wood" if i == BT.SLOT_WOOD else "ink" if i == BT.SLOT_INK else "paint" if i < BT.SLOT_INK \
                    else "picture"
                ob.material_slots[i].link = "OBJECT"
                ob.material_slots[i].material = _material(ctx, cache, col, role, glow, lit)
        except KeyError as e:
            raise BuildError(f"text {name!r}: blocks: {e.args[0]}") from None
        _key_block(ctx, ob, b)
        ob["mk_block"] = int(b.char)
        if b.lyric is not None:                        # which sung word, as numbers (its letter is geometry, nothing else)
            ob["mk_lyric"] = [int(b.lyric[0]), int(b.lyric[1])]
        if multi:
            ob["mk_aspect"] = str(spec["_aspect"])
        if screen:                                     # type of the picture: drawn by the screen layer, never by a scene render
            ob["mk_screen"] = 1
            ob.hide_render = ob.hide_viewport = True
            ob["mk_show"] = [ctx.frame0 + int(b.on), ctx.frame0 + int(b.off)]
        w = words.setdefault(b.lyric or ("label",), {"blocks": 0, "land": None, "frames": [None, None]})
        w["blocks"] += 1
        land = ctx.frame0 + int(b.land)
        w["land"] = land if w["land"] is None else min(w["land"], land)
        w["frames"][0] = ctx.frame0 + b.on if w["frames"][0] is None else min(w["frames"][0], ctx.frame0 + b.on)
        w["frames"][1] = ctx.frame0 + b.off if w["frames"][1] is None else max(w["frames"][1], ctx.frame0 + b.off)
    ctx.texts = getattr(ctx, "texts", {})
    ctx.texts[ename] = root
    s = dict(plan.summary)
    for key in ("first_frame", "last_frame", "cut_frame"):
        if s.get(key) is not None:
            s[key] += ctx.frame0
    s.update(on=label, font=font_label, edge=round(plan.edge, 6), panel=list(panel) if panel else None, object=ename,
             per_word=[{"lyric": list(k), **v} if k != ("label",) else v for k, v in words.items()])
    ctx.log("blocks", ename, f"{s['blocks']} block(s) of {s['words']} word(s), lands Blender frames {s['first_frame']}.."
            f"{s['last_frame']}" + (f", gone by {s['cut_frame']}" if s.get("cut_frame") is not None else "")
            + f", edge {plan.edge:.4g}" + (f", {sum(s['moves'].values())} move(s) on hits" if s["moves"] else "")
            + (f", {len(s['tumbles'])} tumble(s)" if s["tumbles"] else ""))
    return s
