"""shots: the cut. One camera per shot and output aspect, keyed per frame (no constraints), cut with timeline markers.

[[shot]] keys (times in clip seconds; targets as in mkmmd.blender.build.targets)
  name, from, to
  mount = "car"                  object the camera rides (prop or set name; default the world)
  at = [x, y, z] | target        camera position in the mount's frame (or world); a dict target ({path = "road:road",
                                 s = 640, offset = 7, z = 1.2} for a roadside camera, {prop = ...}) is resolved per frame
  look = target                  what the camera points at (default: straight ahead along the mount's -Y)
  lens = 35, roll = 0 (deg), lag = 0.0 (s, operator lag on the aim), shake = 0.0 (deg, handheld)
  keys = [{t, at, look, lens, roll, shift}]   moves inside the shot (eased)
  follow = {target, axes = "x", lag = 0.0, from}   the side-scroller lock: the camera's fixed position and aim point
                                 move with the target's world displacement since clip second `from` (default the
                                 shot's), along `axes` only, eased by `lag`; a pure translation, never with `mount`
  frame = {subject = [targets], fill = 0.45, solve = "lens" | "distance" | "dolly"}   automatic framing per aspect: the
                                 subject's height fills `fill` of the frame (lens, distance or, against a keyed lens,
                                 the distance on every frame: a dolly zoom)
  shift = [x, y]                 lens shift as fractions of the LARGER image side (Blender's shift_x / shift_y: the
                                 picture moves the other way), constant or keyed in `keys[].shift`. A 1:1 output that
                                 must be an exact crop of a 9:16 master keeps the master's camera with lens and dof
                                 fstop x 1920 / 1080 and shift = [0, (420 - top) / 1080] for a crop `top` px from the
                                 master's top (mkmmd.core.shotstyle.crop_camera)
  [shot.aspect.<output>]         per-output overrides of at / look / lens / roll / frame / follow / shift / fisheye / style
                                 / reflection
  fisheye = {fov = 180, projection = "equisolid" | "equidistant", fill = "frame" | "circle"}   a real fisheye (camera
                                 type PANO, drawn by Cycles alone), sized per output (mkmmd.core.fisheye): `frame` puts
                                 the image circle round the frame (its diagonal spans fov), `circle` the whole circle
                                 inside the short side; refuses lens, frame, shift and the looks (shotspec.NOT_FISHEYE)
  dof = {focus = target, fstop = 2.8, offset = 0}   offset: metres the focus plane sits nearer the camera than the target
                                 (a face's surface is 4-8 cm in front of its eye bones)
  style = "silhouette"           the flat look of a shot, composed at render time (`mk render`, `mk look`) by
                                 mkmmd.blender.styles; colors = {background, subject, accent}, hide / keep / accent =
                                 [object patterns], tint = [{object, prop, color, gain, glow}], knockout = {objects,
                                 color}, grow, samples (docs/design.md: Shots)
  style = "vector"               the flat-vector look: the project's [vector] table (tones, materials, lines, shadow,
                                 light) with the shot's own colors = {background, line, inner}, tones, materials (rules
                                 checked before the project's), lines, sketch (line art on paper), hide / keep
  reflection = {object = "<glass>", strength, dim, roughness, hide, only, bend, world, tint}   her image in a window
                                 pane: a plane light probe and a mirror layer on the glass object, made at render time
  plate = true                   not in the cut (no `from` / `to` needed): a shot that only a [[transition]] or [[insert]]
                                 takes frames from (docs/design.md: Transitions and inserts); a shot in the cut that
                                 such an effect takes frames from before its `from` is keyed over those frames too
[[ring]] = {at, center, dur, width, hold, ease, edge}: a disc or band sweeping out from a point of the frame or the scene,
flipping a vector shot to its look's `opposite` palette inside (mkmmd.core.rings); the stage keeps them in
scene["mk_rings"] with the clip's fps and frame0 and warns about one live over a shot without a vector look.
[[medium]] = {from, to, style, ...the look keys of a shot, aspect.<output>}: a window of clip seconds drawn in another
look whatever shot is in the cut (mkmmd.core.medium); the stage keeps them in scene["mk_medium"] as Blender frames.
The scene keeps the shot table in scene["mk_shots"] (JSON; per output aspect the normalised style and reflection, colours
resolved; `keyed`: the frames the cameras are keyed over; `plate`) so `mk look` and `mk render` bind the markers to each
aspect's cameras and switch the look per frame."""
import fnmatch
import json
import math
import zlib

import numpy as np

from ...core import cast as CN
from ...core import exact as EX
from ...core import fisheye as FE
from ...core import freeze as FZ
from ...core import medium as MD
from ...core import perform as PF
from ...core import rings as RG
from ...core import shotspec as SP
from ...core import shotstyle as SS
from ...core import quad as QD
from ...core import transition as TR
from .. import keys as K
from .. import scene as S
from .. import looks_build as LB
from ...scn import Request, Sample, xf
from . import BuildError, targets

SENSOR = 36.0


def _mount(ctx, name):
    if not name:
        return None
    if name in ctx.props:
        return ctx.props[name].root
    if name in getattr(ctx, "sets", {}):
        return ctx.sets[name].root
    ob = ctx.sc.objects.get(name)
    if ob is None:
        raise BuildError(f"shot mount {name!r}: no prop, set or object of that name")
    return ob


def _vfov_scale(size):
    """Half-height of the image plane in sensor units at lens 1 (AUTO sensor fit: 36 mm on the long side)."""
    w, h = size
    return (SENSOR / 2) * (h / max(w, h))


def _styles(ctx, spec, outs, name, later):
    """{aspect: {"silhouette" | "vector" | "reflection": normalised spec}} for the shot's render-time looks (the table
    that mkmmd.blender.styles reads; colours resolved against the project palette, a vector look with the project's
    [vector] table). The looks' object patterns and material rules go into `later`, checked on the finished scene."""
    styles = {}
    for out in outs:
        asp = out["name"]
        try:
            norm = SS.normalize(SP.merged(spec, (spec.get("aspect") or {}).get(asp)), ctx.palette, ctx.data.get("vector"))
        except SS.StyleError as e:
            raise BuildError(f"shot {name!r} ({asp}): {e}") from None
        if "reflection" in norm:
            glass = ctx.sc.objects.get(norm["reflection"]["object"])
            if glass is None or glass.type != "MESH":
                raise BuildError(f"shot {name!r} ({asp}): reflection object {norm['reflection']['object']!r} is not a "
                                 f"mesh in the scene (list them with `mk q BLEND --list objects`)")
        _later(later, f"shot {name!r}", norm)
        if norm:
            styles[asp] = norm
    return styles


def _owned(ctx):
    """{asset: the sorted names of the Blender materials on the meshes its cast members' armatures deform} (`_scope`):
    taken when the stage runs, and kept for a look made again on the built scene (`relook`)."""
    owned = {}
    for member in ctx.data.get("cast") or []:
        arm = ctx.sc.objects.get(CN.armature_name(member))
        if not member.get("asset") or arm is None:
            continue
        names = owned.setdefault(member["asset"], set())
        for ob in S.model_meshes(arm):
            names.update(s.material.name for s in ob.material_slots if s.material is not None)
    return {k: sorted(v) for k, v in owned.items()}


def _scope(ctx, looks):
    """Give the vector looks' rules that are for one model (`asset`) that model's materials (shotstyle.scope_materials),
    in place: `looks` holds {aspect: {kind: spec}} tables. Two models built on one body share their material names; a
    cast member's materials are the ones on the meshes its armature deforms, as the stage found them (`ctx.look_owned`)."""
    specs = [norm["vector"] for styles in looks for norm in styles.values() if norm and "vector" in norm]
    if not any("asset" in r for s in specs for r in s["materials"]):
        return
    for s in specs:
        SS.scope_materials(s, ctx.look_owned)


def _later(later, who, norm):
    """Queue a normalised look's object patterns and material rules for `_check_looks` (`who` names the shot or window
    in the WARNING; a rule of the project's [vector] table is named once, whoever uses it)."""
    for kind, look in norm.items():
        for key in ("hide", "keep", "accent", "only"):
            for pat in look.get(key, []):
                if ("pattern", who, kind, key, pat) not in later:
                    later.append(("pattern", who, kind, key, pat))
        for rule in look.get("materials", []) if kind == "vector" else []:
            where = rule["where"] if rule["where"].startswith("[vector]") else f"{who} {rule['where']}"
            if ("materials", where, rule["tone"], tuple(rule["match"])) not in later:
                later.append(("materials", where, rule["tone"], tuple(rule["match"])))


def _check_looks(ctx, later):
    """A look's pattern that matches no object, or a [vector] material rule that names no material, is a typo until proven
    otherwise: checked on the finished scene, so what the stages after shots make (the text stage's words) counts."""
    recs = LB.object_records(ctx.sc.scene)
    names = {SS.vector_name(m.name) for m in ctx.sc.materials}
    for item in later:
        if item[0] == "pattern":
            _, who, kind, key, pat = item
            if not SS.select(recs, [pat]):
                ctx.log(f"WARNING {who}: {kind} {key} pattern {pat!r} matches no object")
        else:
            _, where, tone, match = item
            if not any(fnmatch.fnmatchcase(n, p) for n in names for p in match):
                ctx.log(f"WARNING {where} (tone {tone!r}): match {list(match)} names no material in the scene")


def _fixed(v):
    """1 when a camera position or aim is a fixed point (a list: it moves with a follow), 0 for a target (it moves)."""
    return 1.0 if isinstance(v, (list, tuple)) else 0.0


class Missing(LookupError):
    """A camera made again (`replay`) reads a target or a mount on a frame the shots stage did not read it on."""


class Sampler:
    """What the cameras read of the scene: `at(f)` goes to frame f, then `point(ref)` is a target's world point there and
    `mount(name)` the matrix of what the camera rides. Live (the stage) it answers from the walk's Sample `got` (every
    frame of the scene, read in one `sample`) and keeps every reading it gave (`dump`); made from a dump it answers those
    readings, the same values to the bit, and reads nothing (`replay`: the stages after shots move what the cameras read,
    stepped holds the cast on twos, the sim keys the hair)."""

    def __init__(self, ctx, kept=None, got=None):
        self.ctx, self.f, self.live = ctx, None, kept is None
        kept = kept or {}
        self.points = {k: {int(f): v for f, v in d.items()} for k, d in (kept.get("points") or {}).items()}
        self.mounts = {k: {int(f): v for f, v in d.items()} for k, d in (kept.get("mounts") or {}).items()}
        self.refs = dict(kept.get("refs") or {})
        self.got = got
        self._rows = {int(f): i for i, f in enumerate(got.frames)} if got is not None else {}
        self._pts, self._mws = {}, {}          # the walk's [F, 3] points by target key, [F, 4, 4] mounts by name

    def at(self, f):
        self.f = int(f)

    def _sample(self, req, frames):
        return self.ctx.sc.sample(req, frames)

    def _point_live(self, key, ref):
        i = self._rows.get(self.f)
        if i is None:                                # a frame outside the walk's (a follow's `from`)
            req = targets.ask(self.ctx, ref, Request())
            return targets.points(self.ctx, ref, self._sample(req, [self.f]))[0]
        arr = self._pts.get(key)
        if arr is None:
            try:
                arr = targets.points(self.ctx, ref, self.got)
            except KeyError:                         # a target the walk did not ask for: read on the walk's frames
                req = targets.ask(self.ctx, ref, Request())
                arr = targets.points(self.ctx, ref, self._sample(req, self.got.frames))
            self._pts[key] = arr
        return arr[i]

    def _mount_live(self, name):
        ob = _mount(self.ctx, name)
        i = self._rows.get(self.f)
        if i is None:
            return self._sample(Request().world(ob), [self.f]).matrix_world(ob)[0]
        arr = self._mws.get(name)
        if arr is None:
            try:
                arr = self.got.matrix_world(ob)
            except KeyError:
                arr = self._sample(Request().world(ob), self.got.frames).matrix_world(ob)
            self._mws[name] = arr
        return arr[i]

    def point(self, ref):
        if SP.is_point(ref):
            return xf.Vector(ref)                    # as targets.point: a world point reads nothing
        key = SP.ref_key(ref)
        if self.live:
            p = xf.Vector(self._point_live(key, ref).tolist())
            self.refs.setdefault(key, ref)
            self.points.setdefault(key, {})[self.f] = tuple(p)
            return p
        try:
            return xf.Vector(self.points[key][self.f])
        except KeyError:
            raise Missing(f"target {key} on frame {self.f}") from None

    def mount(self, name):
        if not name:
            return xf.Matrix()
        if self.live:
            M = xf.Matrix(self._mount_live(name).tolist())
            self.mounts.setdefault(name, {})[self.f] = tuple(tuple(r) for r in M)
            return M
        try:
            return xf.Matrix(self.mounts[name][self.f])
        except KeyError:
            raise Missing(f"mount {name!r} on frame {self.f}") from None

    def fill(self, frames):
        """Read every target and mount kept on each frame of `frames` it was not read on, so that a camera whose frames
        move (a cut's time) finds them too. True when it read any (a walk frame by frame went to those frames, and back
        to the frame it was on)."""
        last, moved = self.f, False
        for f in frames:
            f = int(f)
            points = [k for k, d in self.points.items() if f not in d]
            mounts = [n for n, d in self.mounts.items() if f not in d]
            if not points and not mounts:
                continue
            moved = True
            self.at(f)
            for k in points:
                self.point(self.refs[k])
            for n in mounts:
                self.mount(n)
        self.f = last
        return moved

    def dump(self):
        """The readings as JSON (each value exactly: a float32 written as the double that holds it)."""
        return {"points": {k: {str(f): list(v) for f, v in sorted(d.items())} for k, d in self.points.items()},
                "mounts": {k: {str(f): [list(r) for r in v] for f, v in sorted(d.items())} for k, d in self.mounts.items()},
                "refs": self.refs}


def run(ctx):
    shots = ctx.data.get("shot", [])
    if not shots:
        return {}
    ctx.look_owned = _owned(ctx)                   # kept beside the build's stamp too (a look made again: `relook`)
    frames = np.arange(ctx.start, ctx.end + 1)
    req = _walk(ctx, shots)                        # the cameras sample their mounts and targets on every frame
    try:                                           # {shot: [first, last]} the cut takes from each, once for both
        needs = TR.needs(ctx.cut_plan())
    except TR.TransitionError:
        needs = None                               # `_run` raises it
    last = _last_read(ctx, shots, needs)           # the frame the cameras read last: the walk ends there, as it did
    walk = frames if last is None else np.append(frames[frames != last], last)
    got = ctx.sc.sample(req, walk, then="last") if req else Sample(walk, {}, {}, {}, {}, {})
    sampler = Sampler(ctx, got=got)
    report = _run(ctx, shots, sampler, needs=needs)
    moved = sampler.fill(frames)
    if sampler.f is not None and (moved or sampler.f != last or not req):
        # the old walk's last frame change came after the cameras were made: on the frame it read last, the cameras
        # evaluated beside what it read (they were made after its scope began), the markers binding the camera
        cam = ctx.sc.scene.camera
        fin = _walk(ctx, shots)
        for e in json.loads(ctx.sc.scene.get("mk_shots", "[]")):
            for c in e["cameras"].values():
                fin.world(c)
        ctx.sc.sample(fin, [sampler.f], then="last")
        if not moved:                              # none after the markers: the stage's camera stands
            ctx.sc.scene.camera = cam
    ctx.shot_samples = sampler                     # kept beside the build's stamp (build.camera_record)
    return report


class Refused(LookupError):
    """A look made again (`relook`) that the built scene cannot answer as a build would."""


def relook(ctx, owned):
    """On the built scene, every shot's and [[medium]] window's look made again from today's tables (`[vector]`, the
    shots' look keys, `[[medium]]`), every camera kept as it is: the shot table, the windows, the markers and the scene
    camera as the stage leaves them, the rings and freezes checked and written again as it writes them. `owned` is
    what the build's stage found of the cast's materials (`_owned`: the stages after it may add materials). Their
    patterns and rules are checked on this scene, the finished one, when `ctx.before_save` runs. Raises Refused for a
    reflection on an object no look of the built scene had (whether it was a mesh when the stage ran cannot be told
    here). Answers the stage's report."""
    sc = ctx.sc.scene
    old = json.loads(sc.get("mk_shots", "[]"))
    glass = {norm["reflection"]["object"] for e in old for norm in (e.get("styles") or {}).values()
             if "reflection" in norm}
    ctx.look_owned = owned
    report = _run(ctx, ctx.data.get("shot", []), None, only=set(), old=old, looks=True)
    for e in json.loads(sc["mk_shots"]):
        for norm in (e.get("styles") or {}).values():
            if "reflection" in norm and norm["reflection"]["object"] not in glass:
                raise Refused(f"shot {e['name']!r}: a reflection on {norm['reflection']['object']!r}, which no look "
                              f"of the built scene had")
    return report


def replay(ctx, names, kept):
    """On the built scene, make the cameras of the shots `names` again from what the build's shots stage read (`kept`:
    Sampler.dump), every other camera kept as it is; the markers, the shot table and the scene camera as the stage
    leaves them. Each look's table is the scene's (a camera change leaves the looks alone, and the stages after shots
    may have added materials its rules were scoped with). Raises Missing when a camera reads what was not kept.
    Answers the stage's report of the shots made again."""
    sc = ctx.sc.scene
    old = json.loads(sc.get("mk_shots", "[]"))
    coll = ctx.sc.make("collection", "Cameras")
    order = [o.name for o in coll.objects]
    for e in old:
        if e["name"] in names:
            for cam in e["cameras"].values():
                _remove_camera(ctx.sc, ctx.sc.objects.get(cam))
    report = _run(ctx, ctx.data.get("shot", []), Sampler(ctx, kept), only=set(names), old=old)
    for name in order:                             # the collection's order as the stage made it
        ob = ctx.sc.objects.get(name)
        if ob is not None:
            coll.objects.unlink(ob)
            coll.objects.link(ob)
    ctx.sc.update()                                # its list of objects without the ones taken away
    return {name: report[name] for name in names if name in report}


def _remove_camera(sc, ob):
    """A shot camera gone with its data and their actions, so one made again takes its names."""
    if ob is None:
        return
    cd = ob.data
    acts = [x.animation_data.action for x in (ob, cd) if x.animation_data and x.animation_data.action]
    sc.remove(ob)
    try:
        sc.remove(cd)
    except ReferenceError:                       # the native scene removes an object's data no other object uses
        pass
    for act in acts:                             # the camera's own (the native scene counts no action's users)
        if getattr(act, "users", 0) == 0:
            sc.remove(act)


def _walk(ctx, shots):
    """The Request of what the shots' cameras read on every frame: their mounts' world matrices and every target their
    positions, aims, follows, framing and focus name, in every output's version of each shot. A shot whose mount or
    target cannot be resolved asks nothing for it: it is refused with its error where it is made."""
    sc = ctx.sc.scene
    outs = ctx.project.get("outputs") or [{"name": "main", "size": [sc.render.resolution_x, sc.render.resolution_y]}]
    req = Request()
    for spec in shots:
        for out in outs:
            try:
                sp = SP.merged(spec, (spec.get("aspect") or {}).get(out["name"]))
                refs = SP.refs(sp)
                mount = _mount(ctx, sp.get("mount"))
            except (AttributeError, TypeError, SP.ShotError, BuildError):
                continue
            if mount is not None:
                req.world(mount)
            for ref in refs:
                for ob in targets.objects(ctx, ref):     # the walk evaluates what the old one did (a member's
                    req.world(ob)                        # armature beside its root), so the scene is left the same
                try:
                    targets.ask(ctx, ref, req)
                except BuildError:
                    pass
    return req


def _last_read(ctx, shots, needs):
    """The frame the cameras read last (`_run` making every camera: the last shot's last output's last reading, as
    `_camera` reads in order: its frames, a follow's `from` outside them, the framing's frames, the focus's frames),
    where a walk frame by frame left the scene; None when the stage refuses the table (it raises there; `needs` None:
    the cut's plan refused)."""
    if needs is None:
        return None
    sc = ctx.sc.scene
    outs = ctx.project.get("outputs") or [{"name": "main", "size": [sc.render.resolution_x, sc.render.resolution_y]}]
    last = None
    for spec in shots:
        need = needs.get(spec["name"])
        if spec.get("plate") and need is None:
            continue
        if "from" in spec:
            f_from, f_to = int(round(ctx.frame(float(spec["from"])))), int(round(ctx.frame(float(spec["to"]))))
        else:
            f_from, f_to = need
        lo, hi = (min(f_from, need[0]), max(f_to, need[1])) if need else (f_from, f_to)
        frames = np.arange(max(ctx.start, lo - 2), min(ctx.end, hi + 2) + 1)
        own = frames[(frames >= f_from - 2) & (frames <= f_to + 2)]
        for out in outs:
            sp = SP.merged(spec, (spec.get("aspect") or {}).get(out["name"]))
            try:
                fol = SP.follow_spec(sp, "")
            except SP.ShotError:
                return None
            if len(frames):
                last = int(frames[-1])
            if fol:
                f0 = int(round(ctx.frame(fol["from"]))) if fol["from"] is not None else f_from
                if not (len(frames) and frames[0] <= f0 <= frames[-1]):
                    last = f0
            if sp.get("frame") and len(own):
                last = int(own[:: max(1, len(own) // 12)][-1])
            if sp.get("dof") and len(frames):
                last = int(frames[-1])
    return last


def _run(ctx, shots, S, only=None, old=None, looks=False, needs=None):
    """The stage, reading the scene through the Sampler `S`. With `only` (shot names) and `old` (the scene's shot table):
    `replay`'s, the other shots' cameras and looks as `old` has them; with `looks` too (`relook`'s) every look, the
    windows', the rings' and the freezes' made again. `needs`: `TR.needs` of the cut's plan when made already."""
    try:
        plan = ctx.cut_plan()
    except TR.TransitionError as e:
        raise BuildError(str(e)) from None
    if needs is None:
        needs = TR.needs(plan)                   # {shot: [first, last]}: frames a transition or insert takes from a shot
    sc = ctx.sc.scene
    coll = ctx.sc.make("collection", "Cameras")
    outs = ctx.project.get("outputs") or [{"name": "main", "size": [sc.render.resolution_x, sc.render.resolution_y]}]
    for spec in shots:
        try:
            SP.check(spec, [o["name"] for o in outs])
        except SP.ShotError as e:
            raise BuildError(str(e)) from None
    table, report, later, fisheyes = [], {}, [], {}
    olds = {e["name"]: e for e in old or []}
    if only is None or looks:
        ctx.before_save.append(lambda: _check_looks(ctx, later))
    for m in list(sc.timeline_markers):
        ctx.sc.remove(m)
    for spec in shots:
        name = spec["name"]
        need, plate = needs.get(name), bool(spec.get("plate"))
        if plate and need is None:
            ctx.log(f"WARNING shot {name!r}: plate = true but no [[transition]], [[insert]] or [[fx]] collage takes "
                    f"frames from it; skipped")
            continue
        if "from" in spec:
            f_from, f_to = int(round(ctx.frame(float(spec["from"])))), int(round(ctx.frame(float(spec["to"]))))
        else:
            f_from, f_to = need                                      # a plate shot lives where it is wanted
        lo, hi = (min(f_from, need[0]), max(f_to, need[1])) if need else (f_from, f_to)
        if lo < ctx.start:
            raise BuildError(f"shot {name!r}: a transition or insert takes frames from it as early as {lo}, before the "
                             f"scene's first frame {ctx.start} (lower [scene] start)")
        frames = np.arange(max(ctx.start, lo - 2), min(ctx.end, hi + 2) + 1)    # its own frames and those it lends
        own = frames[(frames >= f_from - 2) & (frames <= f_to + 2)]
        cams, moves = {}, {}
        for out in outs:
            asp = out["name"]
            if only is not None and name not in only:                # kept as built
                cams[asp] = olds[name]["cameras"][asp]
                cd = ctx.sc.objects[cams[asp]].data
                fe = SP.fisheye_spec(SP.merged(spec, (spec.get("aspect") or {}).get(asp)), f"shot {name!r} ({asp})")
                if fe:
                    fisheyes[(name, asp)] = dict(fe, lens_mm=round(cd.fisheye_lens, 4))
                continue
            cams[asp], moved = _camera(ctx, spec, out, frames, own, f_from, S, coll, fisheyes)
            if moved:
                moves[asp] = moved
        styles = _styles(ctx, spec, outs, name, later) if only is None or looks else olds[name].get("styles") or {}
        entry = {"name": name, "from": f_from, "to": f_to, "cameras": cams, "keyed": [int(frames[0]), int(frames[-1])]}
        if plate:
            entry["plate"] = True                                    # not in the cut: no marker, rendered where wanted
        else:
            ctx.sc.make("marker", name, frame=f_from, camera=ctx.sc.objects[cams[outs[0]["name"]]])
        if styles:
            entry["styles"] = styles
        table.append(entry)
        report[name] = {"frames": [f_from, f_to], "keyed": entry["keyed"], "cameras": cams}
        if moves:
            report[name]["moves"] = moves                            # metres: the follow's farthest, the dolly's range
        if plate:
            report[name]["plate"] = True
        if styles:
            report[name]["styles"] = {asp: sorted(s) for asp, s in styles.items()}
        lenses = {asp: fisheyes[(name, asp)] for asp in cams if (name, asp) in fisheyes}
        if lenses:
            report[name]["fisheye"] = lenses                         # per output: fov, projection, fill, lens_mm
        ctx.log("shot", name, f_from, f_to, "(plate)" if plate else "")
    if only is None or looks:
        _scope(ctx, [e["styles"] for e in table if e.get("styles")])
    sc["mk_shots"] = json.dumps(table)
    first = min((e for e in table if not e.get("plate")) or table, key=lambda s: s["from"])
    sc.camera = ctx.sc.objects[first["cameras"][outs[0]["name"]]]
    if TR.has_effects(plan):
        report["_cut_effects"] = TR.summary(plan)
    try:
        media = MD.normalize(ctx.data.get("medium", []), [o["name"] for o in outs], ctx.palette, ctx.data.get("vector"),
                             ctx.fps, ctx.frame0, ctx.end)
    except MD.MediumError as e:
        raise BuildError(str(e)) from None
    for w in media:
        for norm in w["styles"].values():
            _later(later, f"medium {w['index']}", norm)
    _fisheye_media(table, media, fisheyes)
    if only is not None and not looks:           # the looks of the windows, their rings and the freezes are as built
        return report
    _scope(ctx, [w["styles"] for w in media])
    sc["mk_medium"] = json.dumps(media)                          # mk render / mk look draw these frames in their look
    if media:
        report["_medium"] = MD.summary(media)
    rings = _rings(ctx, table, outs, media)
    if rings:
        report["_rings"] = rings
    try:
        freezes = FZ.normalize(ctx.data.get("freeze", []), ctx.fps, ctx.frame0)
    except FZ.FreezeError as e:
        raise BuildError(str(e)) from None
    sc["mk_freeze"] = json.dumps(freezes)                        # mk render / mk look hold the world there
    if freezes:
        report["_freezes"] = freezes
    return report


def _camera(ctx, spec, out, frames, own, f_from, S, coll, fisheyes):
    """One output's camera of a shot, keyed on `frames` (`own`: the shot's own of them, for its framing) from what the
    Sampler `S` reads: (its name, its moves or None: the follow's farthest, the dolly's range)."""
    name, asp = spec["name"], out["name"]
    sp = SP.merged(spec, (spec.get("aspect") or {}).get(asp))
    if S.live:
        _mount(ctx, sp.get("mount"))                                 # an unknown name is refused before anything
    try:
        fol = SP.follow_spec(sp, f"shot {name!r} ({asp})")
        fe = SP.fisheye_spec(sp, f"shot {name!r} ({asp})")
    except SP.ShotError as e:
        raise BuildError(str(e)) from None
    fr = sp.get("frame")
    if fr and "subject" not in fr:
        raise BuildError(f"shot {name!r} ({asp}): `frame` needs a `subject` (a target or a list of targets)")
    subj = (fr["subject"] if isinstance(fr["subject"], list) else [fr["subject"]]) if fr else []
    dolly = bool(fr) and fr.get("solve", "lens") == "dolly"
    roll0 = float(sp.get("roll", 0.0))
    cam = ctx.sc.make("camera", f"{name}@{asp}", coll)
    cd = cam.data
    cd.sensor_fit, cd.sensor_width = "AUTO", SENSOR
    cd.clip_start, cd.clip_end = 0.02, 5000.0
    if fe:                                   # a panoramic camera: its lens puts the image circle where `fill` says
        for attr, value in FE.blender(fe, out["size"]).items():
            setattr(cd, attr, value)
        fisheyes[(name, asp)] = dict(fe, lens_mm=round(cd.fisheye_lens, 4))
    cam.rotation_mode = "QUATERNION"
    keys = sorted(sp.get("keys", []), key=lambda k: k["t"])
    base_shift = (0.0, 0.0)
    if sp.get("shift") is not None:
        base_shift = SS.shift_pair(sp["shift"], f"shot {name!r} ({asp}) shift")
    for k in keys:
        if "shift" in k:
            SS.shift_pair(k["shift"], f"shot {name!r} ({asp}) keys[].shift")
    # per frame: camera position (world), aim point (world), lens, roll, lens shift, mount matrix; for a follow the
    # target's point and the shares of the position and aim that are fixed points (they move with it); for a
    # dolly the subject's middle
    pos, aim, lens, rolls, mounts, shifts, w_at, w_look, held, middle = [], [], [], [], [], [], [], [], [], []
    for f in frames:
        S.at(f)
        t = ctx.time(f)
        at, look, ln, rl = sp.get("at", (0, 0, 0)), sp.get("look"), float(sp.get("lens", 35.0)), roll0
        sh = base_shift
        M = S.mount(sp.get("mount"))

        def place(a, M=M):                       # a list is in the mount's frame, a dict target is in the world
            return S.point(a) if isinstance(a, dict) else M @ xf.Vector(a)
        if keys:
            k1 = next((k for k in keys if k["t"] >= t), keys[-1])
            k0 = next((k for k in reversed(keys) if k["t"] <= t), keys[0])
            u = 0.0 if k1 is k0 else float(PF.smooth((t - k0["t"]) / max(k1["t"] - k0["t"], 1e-6)))
            p = place(k0.get("at", at)).lerp(place(k1.get("at", at)), u)
            ln = k0.get("lens", ln) * (1 - u) + k1.get("lens", ln) * u
            rl = float(k0.get("roll", roll0)) * (1 - u) + float(k1.get("roll", roll0)) * u
            look = k0.get("look", look) if u < 0.5 else k1.get("look", look)
            sh = tuple(np.asarray(k0.get("shift", base_shift), float) * (1 - u)
                       + np.asarray(k1.get("shift", base_shift), float) * u)
            wa = (1 - u) * _fixed(k0.get("at", at)) + u * _fixed(k1.get("at", at))
        else:
            p, wa = place(at), _fixed(at)
        if look is None:
            a, wl = p + (M.to_3x3() @ xf.Vector((0, -1, 0))) * 10.0, wa      # straight ahead of where it stands
        else:
            a, wl = S.point(look), _fixed(look)
        if fol:
            held.append(tuple(S.point(fol["target"])))
        if dolly:
            middle.append(tuple(np.mean([tuple(S.point(s)) for s in subj], axis=0)))
        pos.append(tuple(p))
        aim.append(tuple(a))
        lens.append(ln)
        rolls.append(rl)
        w_at.append(wa)
        w_look.append(wl)
        shifts.append(sh)
        mounts.append(M)
    pos, aim, lens = np.array(pos), np.array(aim), np.array(lens)
    if float(sp.get("lag", 0.0)) > 0:
        # operator lag is felt in the mount's frame: a camera in a car lags the subject, not the road
        local = np.array([tuple(Mi.inverted() @ xf.Vector(a)) for Mi, a in zip(mounts, aim)])
        local = PF.lowpass(local, float(sp["lag"]) * ctx.fps)
        aim = np.array([tuple(Mi @ xf.Vector(a)) for Mi, a in zip(mounts, local)])
    moved = {}
    if fol:                                  # after the aim's lag: a pure translation, so the camera never turns
        f0 = int(round(ctx.frame(fol["from"]))) if fol["from"] is not None else f_from
        hold = np.array(held)
        if frames[0] <= f0 <= frames[-1]:
            ref = hold[f0 - frames[0]]
        else:
            S.at(f0)
            ref = np.array(tuple(S.point(fol["target"])))
        shift = np.zeros_like(hold)
        for ax in fol["axes"]:
            shift[:, ax] = hold[:, ax] - ref[ax]
        if fol["lag"] > 0:
            shift = PF.lowpass(shift, fol["lag"] * ctx.fps)
        pos = pos + shift * np.array(w_at)[:, None]
        aim = aim + shift * np.array(w_look)[:, None]
        moved["follow_m"] = round(float(np.abs(shift).max()), 3)
    if fr:
        hs, tall = [], []
        for f in own[:: max(1, len(own) // 12)]:
            S.at(f)
            P = np.array([tuple(S.point(s)) for s in subj])
            k = int(np.argmin(np.abs(frames - f)))
            d = EX.norm(P.mean(0) - pos[k])
            ext = max(P[:, 2].max() - P[:, 2].min(), 0.25)        # at least a head's height
            hs.append((ext + 0.15) / d)                            # angular height (with headroom)
            tall.append(ext + 0.15)
        ang = float(np.median(hs))
        fill = float(fr.get("fill", 0.45))
        half = _vfov_scale(out["size"])
        solve = fr.get("solve", "lens")
        if solve == "lens":
            lens[:] = fill * 2 * half / ang
        elif solve == "distance":                                  # one dolly along the aim line
            want = fill * 2 * half / lens.mean()
            scale = ang / want
            pos = aim + (pos - aim) * scale
        else:                                                      # a dolly on every frame, against the keyed lens
            d = EX.norm(np.array(middle) - pos, axis=1)
            scale = (float(np.median(tall)) / d) / (fill * 2 * half / lens)
            pos = aim + (pos - aim) * scale[:, None]
            away = EX.norm(np.array(middle) - pos, axis=1)
            moved["dolly_m"] = [round(float(away.min()), 3), round(float(away.max()), 3)]
    pos, aim, rolls = _dive(ctx, name, out, frames, pos, aim, lens, rolls)
    shake = float(sp.get("shake", 0.0))
    rng = np.random.default_rng(zlib.crc32(f"{name}@{asp}".encode()))
    jit = PF.lowpass(rng.normal(0, 1, (len(frames), 3)), 6.0) * math.radians(shake) * 2.5 if shake else None
    if xf.NATIVE:                            # the same float32 bits over the frames at once (xf's array forms)
        F32, z = np.float32, np.zeros((len(frames), 3), np.float32)
        axis = lambda i: z + np.eye(3, dtype=F32)[i]                    # noqa: E731
        q = xf.quat_mul(xf.track_quat(np.asarray(aim, F32) - np.asarray(pos, F32), "-Z", "Y"),
                        xf.axis_angle_quat(axis(2), np.radians(np.asarray(rolls, float)).astype(F32)))
        if jit is not None:
            for i, a in ((0, jit[:, 0]), (1, jit[:, 1]), (2, jit[:, 2] * 0.5)):
                q = xf.quat_mul(q, xf.axis_angle_quat(axis(i), np.asarray(a, float).astype(F32)))
        quats = [tuple(r) for r in np.asarray(q, np.float64).tolist()]
    else:                                    # mathutils, a frame at a time
        quats = []
        for i in range(len(frames)):
            d = xf.Vector(aim[i]) - xf.Vector(pos[i])
            q = d.to_track_quat("-Z", "Y")
            q = q @ xf.Quaternion((0, 0, 1), math.radians(rolls[i]))
            if jit is not None:
                q = q @ xf.Quaternion((1, 0, 0), jit[i, 0]) @ xf.Quaternion((0, 1, 0), jit[i, 1]) @ \
                    xf.Quaternion((0, 0, 1), jit[i, 2] * 0.5)
            quats.append(tuple(q))
    K.key_vec(cam, "location", frames, pos, interp="LINEAR")
    K.key_vec(cam, "rotation_quaternion", frames, K.continuous(quats), interp="LINEAR")
    if not fe:                               # a fisheye's lens is its own (sized above), never keyed
        K.set_fcurve(cd, "lens", 0, frames, lens, interp="LINEAR")
    if any("shift" in k for k in keys):
        shifts = np.array(shifts)
        K.set_fcurve(cd, "shift_x", 0, frames, shifts[:, 0], interp="LINEAR")
        K.set_fcurve(cd, "shift_y", 0, frames, shifts[:, 1], interp="LINEAR")
    else:
        cd.shift_x, cd.shift_y = base_shift
    if sp.get("dof"):
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = float(sp["dof"].get("fstop", 2.8))
        off = float(sp["dof"].get("offset", 0.0))
        dist = []
        for i, f in enumerate(frames):
            S.at(f)
            dist.append(max((S.point(sp["dof"]["focus"]) - xf.Vector(pos[i])).length - off, 0.05))
        K.set_fcurve(cd, "dof.focus_distance", 0, frames, dist, interp="LINEAR")
    return cam.name, moved or None


def _dive(ctx, name, out, frames, pos, aim, lens, rolls):
    """(pos, aim, rolls) of shot `name`'s camera in output `out` with the dives of the quad inserts it hosts keyed in
    (mkmmd.core.quad.dive: pushed into the opening until the inserted shot is the frame, or pulled back from there)."""
    try:
        plan = ctx.cut_plan()
    except TR.TransitionError:                     # `run` reports it
        return pos, aim, rolls
    if not any(i.get("shape") == "quad" and i.get("n_dive") and i["host"] == name for i in plan["inserts"]):
        return pos, aim, rolls
    p, a, r = QD.dive(plan, name, tuple(out["size"]), [int(f) for f in frames], pos, aim, lens, rolls)
    return np.array(p), np.array(a), r


def _fisheye_media(table, media, fisheyes):
    """A [[medium]] window draws its look over whatever shot is in the cut (and over the plates it lends to a transition or
    insert), with Workbench and EEVEE: a window with a look for an output over a fisheye shot's frames in that output is
    an error (`fisheyes`: {(shot, output): spec})."""
    for w in media:
        for asp, look in w["styles"].items():
            if not look:
                continue
            seen = {}
            for f in range(w["from"], w["to"]):
                e = SS.shot_at(table, f)
                if e is not None and (e["name"], asp) in fisheyes:
                    seen.setdefault(e["name"], []).append(f)
            for e in table:
                if e.get("plate") and (e["name"], asp) in fisheyes and e["from"] < w["to"] and e["to"] >= w["from"]:
                    seen.setdefault(e["name"], []).append(max(e["from"], w["from"]))
            for name, fs in seen.items():
                raise BuildError(f"medium {w['index']}: its {asp} look covers frame {min(fs)} of shot {name!r}, a fisheye "
                                 f"in {asp}: a look is drawn with Workbench and EEVEE, which draw no fisheye (Cycles alone "
                                 f"does); move the window off the shot")


def _rings(ctx, table, outs, media=()):
    """[[ring]] normalised into scene["mk_rings"] with the clip's fps and frame0 (mkmmd.blender.styles draws them) and
    checked against the cut and the [[medium]] windows: a ring is drawn in vector looks only (a WARNING names any other
    shot or window it is live over), and their look needs an `opposite` palette for the inside of the ring (a sketch
    does not flip)."""
    try:
        rings = RG.normalize(ctx.data.get("ring", []), ctx.palette)
    except RG.RingError as e:
        raise BuildError(str(e)) from None
    ctx.sc.scene["mk_rings"] = json.dumps({"fps": ctx.fps, "frame0": ctx.frame0, "rings": rings})
    for r in rings:
        f0, f1 = ctx.frame0 + r["at"] * ctx.fps, ctx.frame0 + r["until"] * ctx.fps
        live = [(f"shot {e['name']!r}", e.get("styles") or {}) for e in table
                if not e.get("plate") and e["to"] > f0 and e["from"] < f1]
        live += [(f"medium {w['index']}", w["styles"]) for w in media if w["to"] > f0 and w["from"] < f1]
        for who, styles in live:
            for out in outs:
                look = styles.get(out["name"]) or {}
                if not look and who.startswith("medium"):
                    continue                                         # the shot's own look, checked above
                if "vector" not in look:
                    ctx.log(f"WARNING ring {r['index']} at {r['at']} s: {who} ({out['name']}) has no vector look, so the "
                            f"ring is not drawn there")
                elif look["vector"]["opposite"] is None and not look["vector"]["sketch"]:
                    raise BuildError(f"ring {r['index']} at {r['at']} s: {who} ({out['name']}) needs a [vector] opposite "
                                     f"palette for the inside of the ring")
    return {"rings": len(rings)} if rings else None
