"""motion: VMD motions on a character's NLA, optionally retimed to the song's beats and limited to some bones.

[[motion.<cast>]] keys
  vmd = path or registry slug (kind motion)
  start = 0.0          clip seconds where source frame `from` plays
  from, to             source frame range (default: the whole motion)
  scale = 1.0          time scale; or retime = "beats" with timeline = "audio/timeline.json" (the default): the motion's own beat
                       (core.vmd.beat_fit: `bpm` when given, else core.vmd.tempo_phase's) is scaled to the song's beat
                       period over `per_beat` (1; 2 puts the motion's beats on the song's 8ths) and its phase snapped to
                       the nearest song beat (or 8th ...) after `start`
  bones = "all" | "upper" | "lower" | "arms" | [groups, semantic or Blender names]   which bones the motion drives
                       ("arms": shoulders, arms, elbows, wrists and their twist bones, not the fingers)
  legs = "ik"          "ik": the member's leg IK holds the feet where the IK bones are (a motion with FK legs, a BVH
                       conversion's, then keeps them planted); "fk": the IK bones are keyed where the motion's own legs
                       put the ankles (follow_legs), so it steps, kicks, turns and jumps as it was made
  morphs = true        also play the VMD's facial keys
  blend_in, blend_out  seconds; influence ramps on the strip
  influence = 1.0      the share of the motion the strip plays (0..1, eased in and out over the blends): a torso strip
                       at 0.5 turns and leans the body half as far as the motion does
  mirror = false       true: the motion mirrored left for right (core.vmd.mirror), the other hand's gestures
  extend = "hold"      "hold": the strip's first and last poses stay before and after it; "forward": only its last pose
                       stays, after it (a dance paused between two strips, the later one picking up where it stopped);
                       "none": it acts on its own frames only
Each entry is a track of its own, a later entry's above an earlier one's (where both play, the later one wins).
Strips play in a track under the active action: pose / perform keys win where both key a bone, except on a member with a
hand a `free` move lets go, whose own keys compose with its strips (the action's blend type is Combine: a walk strip's
arm swing under the pose stage's forearm pre-bend, which goes with the IK). Once the strips are laid, the hands let go to
them are keyed again where the strips have them (mkmmd.blender.build.pose.free_hands)."""
import json
import os
import tempfile

from ...core import timeline as TL
from ...core import vmd as V
from ...scn import current
from .. import scene as S
from . import BuildError
from . import pose as POSE

UPPER = {"upper_body", "upper_body2", "upper_body3", "neck", "head", "eyes", "eye", "shoulder_p", "shoulder",
         "shoulder_c", "arm", "arm_twist", "elbow", "wrist_twist", "wrist", "thumb", "index", "middle", "ring",
         "little"}
LOWER = {"center", "groove", "waist", "lower_body", "leg", "knee", "ankle", "toe", "leg_ik", "toe_ik",
         "leg_ik_parent", "leg_d", "knee_d", "ankle_d", "toe_ex", "waist_cancel"}
ARMS = {"shoulder_p", "shoulder", "shoulder_c", "arm", "arm_twist", "elbow", "wrist_twist", "wrist"}   # not the fingers
GROUPS = {"upper": UPPER, "lower": LOWER, "arms": ARMS}
EXTEND = {"hold": "HOLD", "forward": "HOLD_FORWARD", "none": "NOTHING"}


def _vmd_path(ctx, ref):
    p = ctx.path(ref)
    if os.path.exists(p):
        return p
    reg = os.path.join(os.path.expanduser(ctx.assets or "~/mk-assets"), "registry.json")
    if os.path.exists(reg):
        with open(reg, encoding="utf-8") as fh:
            for e in json.load(fh):
                if e["slug"] == ref:
                    return e["path"]
    raise BuildError(f"motion {ref!r}: no such file or registry slug")


def nla_strip(id_data, action, start, scale=1.0, src_start=None, src_end=None, track="motion", blend_in=0.0,
              blend_out=0.0, extend="hold", influence=1.0):
    s = current().make("strip", f"{action.name}@{int(start)}", owner=id_data, action=action, start=int(round(start)),
                       track=track)
    if src_start is not None:
        s.action_frame_start = src_start
    if src_end is not None:
        s.action_frame_end = src_end
    s.scale = scale
    s.frame_start_ui = start                   # exact (fractional) start, duration kept
    s.use_auto_blend = False                   # before the blends: turning auto-blend off zeroes them (Blender 4.2)
    s.blend_in, s.blend_out = blend_in, blend_out
    s.blend_type = "REPLACE"
    s.extrapolation = EXTEND[extend]           # "hold": first and last poses before and after; "forward": the last after
    if influence < 1.0:                        # a share of the motion: the influence keyed, eased over the blends
        s.use_animated_influence = True        # (Blender then reads the curve, not the blends)
        a, b = s.frame_start, s.frame_end
        fv = sorted({a: 0.0 if blend_in else influence, a + blend_in: influence, b - blend_out: influence,
                     b: 0.0 if blend_out else influence}.items())
        fc = current().key(s, "influence", 0, [f for f, _v in fv], [v for _f, v in fv], interp="BEZIER")
        for k in fc.keyframe_points:           # the type the keys had when inserted one by one (Blender 4.2's
            k.type = "MOVING_HOLD"             # `keyframe_points.insert` default): the build's bytes as they were
    return s


def _mirrored(path):
    """A temporary copy of the VMD at `path` mirrored left for right (core.vmd.mirror); the caller removes it."""
    with open(path, "rb") as fh:
        data = V.mirror(fh.read())
    fd, out = tempfile.mkstemp(suffix=".vmd")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return out


def beat_fit(path, timeline, fps, start_t, src_from, bpm=None, per_beat=1.0):
    """(scale, start frame relative to clip 0, info) so the motion's beats land on the song's (core.vmd.beat_fit)."""
    try:
        return V.beat_fit(V.read(path), TL.beats(timeline)[0], fps, start_t, src_from, bpm=bpm, per_beat=per_beat)
    except ValueError as e:
        raise BuildError(f"retime=beats: {e}") from None


def run(ctx):
    out = {}
    for name, items in (ctx.data.get("motion") or {}).items():
        m = ctx.cast.get(name)
        if m is None:
            raise BuildError(f"[motion.{name}]: no cast member {name!r}")
        for i, it in enumerate(items if isinstance(items, list) else [items]):
            path = _vmd_path(ctx, it["vmd"])
            key = f"{name}_{i}_{os.path.splitext(os.path.basename(path))[0]}"[:50]
            src = _mirrored(path) if it.get("mirror") else path
            legs = it.get("legs", "ik")
            if legs not in ("ik", "fk"):
                raise BuildError(f"motion.{name}[{i}] legs = {legs!r}: \"ik\" or \"fk\"")
            try:                                   # the VMD made into actions (mmd_tools' import: Blender's, a part)
                acts = ctx.sc.part("motion", key, "mkmmd.blender.scn_ext_perform:motion_action", m, src, key, legs,
                                   it.get("bones", "all"),
                                   table={"vmd": it["vmd"], "mirror": bool(it.get("mirror")), "legs": legs,
                                          "bones": it.get("bones", "all")},
                                   files=[path] + ([m.pmx] if m.pmx else []),
                                   makers=["mkmmd.blender.scn_ext_perform:motion_action",
                                           "mkmmd.blender.build.motion:run"])
            finally:
                if src != path:
                    os.unlink(src)
            act, mact = acts["bone"], acts["morph"]
            if act is None:
                raise BuildError(f"motion {path}: no bone keys")
            src_from = float(it.get("from", acts["range"][0]))
            src_to = float(it.get("to", acts["range"][1]))
            info = {"vmd": os.path.basename(path), "source": [src_from, src_to]}
            if it.get("mirror"):
                info["mirror"] = True
            fit = {k: it[k] for k in ("bpm", "per_beat") if k in it}
            for k, v in fit.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
                    raise BuildError(f"motion.{name}[{i}] {k} = {v!r}: a positive number")
            if it.get("retime") == "beats":
                tl = ctx.timeline(it, f"motion.{name}[{i}] retime = \"beats\"")
                scale, start_rel, got = beat_fit(path, tl, ctx.fps, float(it.get("start", 0.0)), src_from,
                                                 bpm=fit.get("bpm"), per_beat=fit.get("per_beat", 1.0))
                start = ctx.frame0 + start_rel
                info.update(got)
            elif fit:
                raise BuildError(f"motion.{name}[{i}] {' and '.join(fit)}: they fit the motion to the song's beats, "
                                 f"with retime = \"beats\"")
            else:
                scale = float(it.get("scale", 1.0))
                start = ctx.frame(float(it.get("start", 0.0)))
            if legs == "fk":
                sides, drop, rests = acts["legs"]
                if not sides:
                    raise BuildError(f"motion.{name}[{i}] legs = \"fk\": {os.path.basename(path)} keys no leg rotation "
                                     f"(its legs are its IK bones' already)")
                info["legs"] = {"fk": sides, "lowered_m": round(drop, 3), "rests": rests}
            act_m = acts["masked"]
            extend = it.get("extend", "hold")
            if extend not in EXTEND:
                raise BuildError(f"motion.{name}[{i}] extend = {extend!r}: {' or '.join(EXTEND)}")
            share = it.get("influence", 1.0)
            if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0.0 < share <= 1.0:
                raise BuildError(f"motion.{name}[{i}] influence = {share!r}: the share of the motion it plays, above 0 "
                                 f"and at most 1")
            bi, bo = float(it.get("blend_in", 0.0)) * ctx.fps, float(it.get("blend_out", 0.0)) * ctx.fps
            s = nla_strip(m.arm, act_m, start, scale, src_from, src_to, track=f"motion{i}", blend_in=bi,
                          blend_out=bo, extend=extend, influence=float(share))
            info["strip"] = [round(s.frame_start, 2), round(s.frame_end, 2)]
            if share < 1.0:
                info["influence"] = float(share)
            if mact is not None and it.get("morphs", True):
                for mm in S.morph_holders(m.arm):
                    if mm.data.shape_keys:
                        nla_strip(mm.data.shape_keys, mact, start, scale, src_from, src_to, track=f"morph{i}",
                                  extend=extend)
                info["morphs"] = True
            out.setdefault(name, []).append(info)
            ctx.log("motion", name, json.dumps(info, ensure_ascii=False))
    handed = POSE.free_hands(ctx)                     # the hands let go to the strips, keyed where the strips have them
    if handed:
        out["free_hands"] = handed
    return out
