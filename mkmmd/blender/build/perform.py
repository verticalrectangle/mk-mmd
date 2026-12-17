"""perform: a character's life on top of its pose: gaze (eyes lead, head and neck follow), breathing, sway, idle nod,
beat bob, startles, blinks and lids, expressions, lip sync, twitches.

[perform.<cast>] keys (times in clip seconds; targets as in mkmmd.blender.build.targets)
  look = target                      idle gaze target (default: ahead at eye height)
  gaze = [{t, at, hold = 1.0, back = 0.4, rise = 0.3}]   look-at events
  glance = [{t, at, dur = 0.8, pitch = 2.75, rise = 0.12, fall = 0.25, blink = true}]   eye-only glances (the eyes
                                     lead to `at`, the head lifts `pitch` deg, the lids open, a blink follows); the
                                     head and neck do not turn
  head_share = 0.7                   share of a gaze turn taken by head + neck (the eyes do the rest, up to eye_max)
  head_limits = {yaw = 75, up = 35, down = 45}   the head + neck's range (deg): a target overhead or behind is met
                                     by the eyes, not by an impossible head turn
  neck_share = 0.35                  share of the head's turn carried by the neck
  eye_max = 24 (deg)
  breath = {per_min = 16.5, deg = 0.6}, sway = {deg = 0.37, period = 2.5}, nod = {deg = 0.48, period = 2.3}
  bob = {deg = 1.5, beats = [t...] | timeline = "audio/timeline.json" (the default), downbeat_accent = 1.6, from, to}
                                     or a list of such tables (a gentle bob in the verse, a deeper one in the chorus)
  startle = [t...]
  lean = [[t, deg], ...], turn = [[t, deg], ...], tilt = [[t, deg], ...]   extra upper-body lean forward / turn
                                     toward the model's left / sideways tilt toward its left over time, eased between
                                     keys and held before the first and after the last, on top of the pose's base (a
                                     reach that leans in and settles back, a head on a shoulder; hand targets still hold,
                                     except hands whose pose `ride` is a chest bone: they go with it)
  head_tilt = [[t, deg], ...]        the head rolls toward the model's left (on top of the gaze), keyed the same way
  head_turn = [[t, deg], ...]        the head turns toward the model's left (on top of the gaze): a look over the shoulder
  head_nod = [[t, deg], ...]         the head nods forward and down (on top of the gaze), keyed the same way: a headbang
  groove = {every = 2, shift = 0.03, dip = 0.018, light = 0.6, soft = 8, roll = 4, yaw = 3, still = 0.8, heel = 7,
            lean = 1, nod = 1.5, vary = 0.25, first = "L", seed, from, to, ease = 0.4, beats | timeline,
            downbeat_accent = 1.3}   or a list: she stands in time as a person does: her weight goes from foot to foot
                                     every `every` beats (a sprung change of leg: the hips over the standing leg, the
                                     pelvis tilted and turned, the chest leaning back so her head keeps still, the free
                                     heel off the floor) and her knees let her down onto each beat and bring her back up,
                                     in full where her weight lands and `light` of it on the other beats, never locked
                                     (`soft` degrees of bend at least: the hips come down for it)
                                     (mkmmd.core.perform.groove). Use it, not a `rock` and a `bounce` laid over each
                                     other: those are a pendulum and a pulse, and together they bob her like a buoy
  rock = {deg, period = 4.0, phase = 0.0, hips = 0.0, from, to, ease = 0.4}, head_rock = {...}   a periodic sideways lean of
                                     the upper body (like `tilt`) and roll of the head (like `head_tilt`) toward the model's
                                     left: deg * sin(2 pi t / period + phase) of clip time, ADDED to the keyed tilts; unlike
                                     them it goes on at any clip time. `hips` (m) shifts the hips toward the left with the
                                     same swing, the feet planted: the weight goes from foot to foot. `from`, `to` (clip
                                     seconds) keep it to a span, easing in over `ease` s before `from` and out after `to`; a
                                     list of tables is several sways, summed (a sway in each span where she stands idle)
  crouch = [[t, metres], ...]        the hips drop by that much, the feet planted (the knees bend: a landing, a squat), eased
                                     between keys like `rise`; for either, a list of such key lists is their sum (a move's
                                     hops added to the project's own: mkmmd.core.moves.join_legs)
  air = [{from, to, tuck = 0.24, back = 0.10, first = "L", share = 0.7, lag = 0.06, rise = 0.14, extend = 0.22, point = 30,
          kicks = true | {knee = 10, hip = 2, foot = 15, period = 3.0, every, beats, timeline, wander = 0.3, seed = 0,
          ease = 1.0}}]              the legs while the body is off the ground (a jump, a blast, a float; the root's height is
                                     keyed elsewhere): they tuck up and back, one after the other, the toes point, and they
                                     reach down again for the landing (mkmmd.core.perform.air_plan); `kicks` floats them
                                     between: small lazy kicks in turns, the knees bending and straightening, the feet
                                     pointing and flexing, every `period` s or on every `every`-th beat (air_kicks)
  step_turn = [{t, deg, dur, first, lift = 0.045, dip = 0.02, move = [x, y]}]   the body turns round on the spot like a
                                     person: the cast root's yaw (and its travel), the chest leading the hips, the feet
                                     stepping round one after the other, the hips sinking (mkmmd.core.perform.turn_plan)
  spin = [{from, to, deg, spot = true, windup = 20, overshoot = 8, twist = 35, neck = 70, whip = 0.3, foot, lift = 0.1}]
                                     the body spins like a dancer, not a figure on a turntable: a wind-up the other way,
                                     the chest leading and the hips trailing (the spine twists), the head spotting where
                                     she faced and whipping round ahead of the body, an overshoot settling back; in the
                                     air the legs go round with the hips, on the ground she turns on the toes of `foot`,
                                     the other foot lifted (mkmmd.core.perform.spin_curves, turn_plan)
  walk = {steps = [t, ...], hops = [{from, to, move = [x, y], height}], stride = 0.55, first = "L", lift = 0.07,
          dip = 0.015, slide = 0.0, roll = 0.15, hop = 0.0}   the body walks: a foot comes down on each step a stride
                                     past the other, the root travels with the body, the hips dip; over a hop both feet
                                     leave the ground, the root flies a parabola and the legs tuck (mkmmd.core.perform.
                                     walk_plan); slide 1 is a treadmill (a running man)
  tumble = [{from, to, deg, axis = "flip" | "cartwheel" | "twist"}]   the body turns about its hips in the air: heels over
                                     head, sideways, or about its long axis (turning over), each as the turns before it
                                     left her (mkmmd.core.perform.tumble_rotations)
  blink = {per_min = 15, seed = 0, dur = 0.157, extra = [[t, dur], ...]}; lids = 0.0 (base lowering 0..1) or keys
                                     [[t, value], ...]
  sing = {timeline = "audio/timeline.json" (the default), lines = [a, b], mouth = 0.8, lead = -0.03, voice = "en-gb"}
  expressions = [{morph = "smile_eyes" (semantic or the model's own name), keys = [[t, value], ...]}]
  twitch = [{bones = ["ear_root.L", ...] | family = "ears", t = 3.2, deg = 14, axis = [1, 0, 0], dur = 0.22}]
  strum = {hand = "R", prop = "guitar", rhythm = "onsets:other" | "beats:8" | "notes" | [t, ...], from = 0.96, to = 3.86,
           accent = "downbeats", depth = 0.003, span = 0.09, attack = 0.075, timeline = "audio/timeline.json", ...}   or a
                                     list of such tables: the pick hand (its grip is `grip = "guitar:strum"`) strokes
                                     across the strings on the rhythm, down strokes down, up strokes up, the pick meeting
                                     the first string at each strike time; "notes" picks the other hand's bass line (its
                                     `notes`), one string per note, alternating; it rests between windows
                                     (mkmmd.core.strum; docs/design.md: Perform)
  drum = {hand = "R", fingers = [...], deg = 25, lift = 0.16, roll = 0.02, beats | timeline, from, to}   the fingers tap on
                                     the beats from where their keys hold them (a grip's curl): lifted before, down on it
  squash = {lane = "sub" | hits = [t, ...], depth = 0.1, stretch = 0.05, attack = 0.04, rebound = 0.14, min_db, every, from,
            to}                      the whole body squashes on each hit and springs back up past its height, keeping its
                                     volume: the cast root scaled about her feet (mkmmd.core.perform.squash)
  mouth = [[t0, t1], ...]            spans where the expressions on the vowels win over `sing` (the moves stage writes them
                                     for a yawn, a chomp, a brush)
  marionette = {prop, from, drop, height, rock, tilt, turn, sway, raise, hops, knees, cuts, throw, ...}   she hangs on
                                     the threads of a library:marionette prop, moved from outside, late and loose; the
                                     cuts let her go (mkmmd.core.marionette, build/marionette.py; docs/design.md:
                                     Marionette)
A table that is empty does nothing (the log says so); a table named after no cast member or holding a key this stage does
not read is refused (mkmmd.core.tables).
Everything is composed in the armature's frame (correct for characters riding vehicles), keyed per frame (LINEAR)."""
import json
import math
import zlib

import numpy as np

from ...core import exact as EX
from ...core import families as FAM
from ...core import lanes as LN
from ...core import lipsync as LS
from ...core import legkeys as LK
from ...core import perform as PF
from ...core import stepped as STP
from ...core import timeline as TL
from ...scn import Request, _xf32, current, xf
from ...scn.xf import Matrix, Quaternion, Vector
from .. import keys as K
from .. import scene as S
from . import BuildError, targets
from . import marionette as MAR
from . import strings as STRINGS

SPINE = ("upper_body", "upper_body2", "neck", "head")
FACE = {"body", "blink", "lids", "expressions", "sing", "mouth", "twitch", "squash"}   # what `body = false` keeps


def _morph(m, name):
    return (m.rig or {}).get("morphs", {}).get(name, name)


def _qarr(q):
    return Quaternion((q[0], q[1], q[2], q[3]))


def _sample_pass(ctx, m, look_refs, frames):
    """The gaze's walk, one `sample` over `frames`: (the eye midpoint [F, 3], every target point [R, F, 3]), both in
    ARMATURE space, float32 (mathutils' arithmetic to the bit). Leaves the scene on the last frame (what the stage
    reads off handles after it reads there)."""
    arm = m.arm
    smap = S.semantic_map(arm)
    eyes_b = [smap[k] for k in ("eye.L", "eye.R") if k in smap] or [smap["head"]]
    req = Request().world(arm).bones(arm, eyes_b, head=True)
    if m.root is not None:
        req.world(m.root)
    for ref in look_refs:
        targets.ask(ctx, ref, req)
    got = ctx.sc.sample(req, frames, memo="perform.pass", then="last" if len(frames) else None)
    bs = got.bones(arm)
    E = np.zeros(3, np.float32) + bs.head[:, bs.index(eyes_b[0])]       # sum(heads, Vector()) / n, in float32
    for b in eyes_b[1:]:
        E = E + bs.head[:, bs.index(b)]
    E = E * np.float32(1.0 / len(eyes_b))
    inv = xf.inverted(np.asarray(got.matrix_world(arm), np.float32))      # Matrix.inverted() of every frame
    T = np.stack([xf.matvec(inv, targets.points(ctx, ref, got).astype(np.float32)) for ref in look_refs])
    return E, T


def _strum(ctx, name, m, specs):
    """[perform.<cast>] strum: key the strum hand of a guitar-like prop. With a pick (technique "pick", the guitar's default):
    its IK goal (relative to the grip the pose stage solved) so that the pick tip strokes across the strings: strokes from
    the timeline's onsets or the beat grid (mkmmd.core.strum.plan), or picking the notes of the other hand's bass line one
    string at a time (`rhythm = "notes"`: the fretting hand's `notes`, mkmmd.core.fretting.line), the pick tip's path over
    them (`path`), turned into goals that move the hand as a rigid body: the tip goes where the path says, part of the
    sideways travel (`share`) made by turning the hand about the wrist, about an axis along the strings. With the fingers
    (technique "fingers", the bass's default): rest strokes on the bass line from the stations the pose stage solved
    (`_pluck`). The technique is the first table's (else the card's strum entry's) for every table of a hand. Returns {side:
    numbers}."""
    from ...core import fretting as FR
    from ...core import strum as SM
    from .pose import picked_notes
    specs = [specs] if isinstance(specs, dict) else list(specs)
    sides = {}
    for sp in specs:
        sides.setdefault(sp.get("hand", "R"), []).append(sp)
    out = {}
    for side, entries in sides.items():
        where = f"perform.{name}.strum ({side})"
        first = entries[0]
        if side not in m.ik:
            raise BuildError(f"{where}: the pick hand needs `[pose.{name}.hands.{side}] grip = \"<prop>:strum\"` (no arm IK on that side)")
        tgt = m.ik[side][0]
        prop = ctx.props.get(first.get("prop"))
        if prop is None:
            raise BuildError(f"{where}: give `prop` = the name of the guitar the hand grips (props: {sorted(ctx.props)})")
        if tgt.parent is not prop.root:
            raise BuildError(f"{where}: the hand's goal must ride the prop {prop.name!r} (a grip on its strum zone does by default)")
        entry = prop.use("grip", first.get("grip", "strum"))
        try:
            tech = SM.technique(first, entry)
        except SM.StrumError as e:
            raise BuildError(f"{where}: {e}") from None
        entries = [dict(e, technique=tech) for e in entries]
        first = entries[0]
        a, c, n = (np.asarray(entry.get(k), float) for k in ("along", "across", "normal"))
        a, c, n = a / EX.norm(a), c / EX.norm(c), n / EX.norm(n)
        centre = np.asarray(entry["center"], float)
        neck = next((g for g in prop.card.get("use", {}).get("grip", []) if g.get("type") == "neck"), None)
        if "sigma" in first:
            sigma = float(first["sigma"])
        elif neck is not None:                                 # half the width of the strings at the strum centre
            lo, hi = (EX.dot(FR.string_point(neck, s, float(EX.dot(centre, a))), c) for s in (len(neck["strings"]), 1))
            sigma = abs(float(hi - lo)) / 2.0
        else:
            sigma = 0.0225
        tl = ctx.timeline(first, where)
        picked = picked_notes(ctx, name, side, prop, neck, entry, where) if any(SM.picking(e) for e in entries) else None
        try:
            strokes = sorted((s for e in entries for s in SM.plan(e, tl, ctx.duration, picked, first)), key=lambda s: s.t)
        except SM.StrumError as e:
            raise BuildError(f"{where}: {e}") from None
        keep = SM.params(first)
        if not strokes:
            ctx.log("WARNING", f"{where}: no strokes (rhythm and window select no strike time)")
            out[side] = {"strokes": 0}
            continue
        hand = (((ctx.data.get("pose") or {}).get(name) or {}).get("hands") or {}).get(side) or {}
        if hand.get("keys") and not SM.fingerstyle(first):   # the places the pick hand lets go to (pose stage)
            win = SM.window(strokes, **keep)
            for a, b in SM.clashes(SM.let_go(hand["keys"]), win):
                raise BuildError(f"{where}: the hand strums from {win[0]:.2f} to {win[1]:.2f} s (its approach and retreat "
                                 f"too) and is off the strings from {a:g} to {b:g} s ([pose.{name}.hands.{side}] keys): "
                                 f"end the strum before it lets go or bring it back first")
        if first.get("windmill") and not SM.fingerstyle(first):  # the strokes a windmill goes round instead of: not played
            for s in SM.windmilled(strokes, first["windmill"], float(first.get("windmill_dur", 0.5)))[1]:
                s.ghost, s.accent = True, False
        if SM.fingerstyle(first):
            out[side] = _pluck(ctx, m, side, strokes, keep, where)
        else:
            out[side] = _pick(ctx, m, side, prop, first, strokes, keep, sigma, entry, where)
        if picked is not None:
            ps = [s for s in strokes if s.string is not None]
            out[side]["picked"] = {"strokes": len(ps), "strings": sorted({s.string for s in ps})}
        if first.get("kick"):
            out[side]["kick"] = _neck_kick(ctx, prop, n, [s.t for s in strokes if s.accent], float(first["kick"]))
        rung = STRINGS.play(ctx, name, m, side, prop, strokes, keep, sigma, entry, neck)    # the strings it plays ring
        if rung:
            out[side]["strings"] = rung
        ctx.log("strum", name, side, json.dumps(out[side]))
    return out


def _mat(got, ob, i=0):
    """`ob`'s world matrix on row `i` of the Sample `got`, as an xf.Matrix (the same bits as the one read there)."""
    return Matrix(got.matrix_world(ob)[i].tolist())


def _bone(got, arm, bone, end="head", i=0):
    """A pose bone's `head` or `tail` (armature space) on row `i` of the Sample `got`, as an xf.Vector."""
    bs = got.bones(arm)
    return Vector(getattr(bs, end)[i, bs.index(bone)].tolist())


def _length(got, arm, bone, i=0):
    """The pose bone's `length` on row `i` of `got`: |tail - head| as Blender gives it (float32: each square rounded,
    summed in order, the root rounded)."""
    bs = got.bones(arm)
    d = bs.tail[i, bs.index(bone)] - bs.head[i, bs.index(bone)]
    sq = d * d
    return float(np.sqrt((sq[0] + sq[1]) + sq[2]))


def _in_prop(ctx, m, prop, bone):
    """Where a bone's head is in a prop's frame once the pose has settled (the frame the pose stage's keys ease in by)."""
    req = Request().world(prop.root).world(m.arm).bones(m.arm, [bone], head=True)
    got = ctx.sc.sample(req, [int(ctx.start + ctx.settle)])
    p = _mat(got, prop.root).inverted() @ (_mat(got, m.arm) @ _bone(got, m.arm, bone))
    return np.array(p)


def _pick(ctx, m, side, prop, first, strokes, keep, sigma, entry, where):
    """A pick hand's goal over its strokes (see `_strum`), keyed every frame (LINEAR) from the first approach to the last
    retreat. The tip is where the path has it; a strumming hand turns in the plane of the strum as a forearm swung from
    the elbow and a loose wrist turn it (mkmmd.core.strum.hand_turn), so it is the arm that strums and not a hand sliding
    along a rail. Returns the numbers of the report."""
    from ...core import strum as SM
    f1 = ctx.start + ctx.settle
    tgt = m.ik[side][0]
    a, c, n = (np.asarray(entry.get(k), float) for k in ("along", "across", "normal"))
    a, c, n = a / EX.norm(a), c / EX.norm(c), n / EX.norm(n)
    centre = np.asarray(entry["center"], float)
    win = SM.window(strokes, **keep)
    fr = np.arange(max(f1 + 1, math.floor(ctx.frame(win[0]))), min(ctx.end, math.ceil(ctx.frame(win[1]))) + 1)
    times = [ctx.time(f) for f in fr]
    P = SM.path(strokes, times, sigma, **keep)
    loc0 = np.array([ctx.sc.curve(tgt, "location", i, [f1])[0] for i in range(3)])
    q0 = Quaternion([ctx.sc.curve(tgt, "rotation_quaternion", i, [f1])[0] for i in range(4)])
    R0 = np.array(q0.to_matrix())
    smap = S.semantic_map(m.arm)
    pivot = loc0 - EX.mv(R0, np.array([0.0, m.arm.data.bones[smap[f"wrist.{side}"]].length, 0.0]))   # the wrist head:
    plane, turn, turned = None, np.zeros(len(fr)), {}                                           # acts on the tail
    if SM.picking(first):                                  # picking a line: the stroke is a turn of the hand about the wrist
        axis, kappa = SM.wrist_turn(pivot, centre, c)
        share = float(keep["share"]) if axis is not None else 0.0
    else:                                                  # a strum: a turn about the strings' direction, where it goes sideways
        share, kappa = SM.turn_share(keep["share"], pivot, centre, a, c)
        axis = a
        elbow = _in_prop(ctx, m, prop, smap[f"elbow.{side}"]) if f"elbow.{side}" in smap else None
        k_e, lever_e = SM.wrist_turn(elbow, centre, c) if elbow is not None else (None, 0.0)
        k_w, lever_w = SM.wrist_turn(pivot, centre, c)
        lo, hi = SM.TURN_SIDEWAYS                               # ... and in the strum's own plane: the forearm's swing

        def across(k, lever, joint):                            # from the elbow and the wrist's own part, each where its
            if k is None:                                       # lever lies across the stroke (a forearm that comes down
                return 0.0                                      # along it, a hand hanging from a wrist above the strings:
            return float(SM.smoothstep((lever / max(float(EX.norm(centre - joint)), 1e-6) - lo) / (hi - lo)))

        f_e, f_w = across(k_e, lever_e, elbow), across(k_w, lever_w, pivot)     # the whole arm carries the stroke then)
        if f_e > 0.0 or f_w > 0.0:
            plane = k_e if f_e > 0.0 else k_w
            T = SM.hand_turn(strokes, times, sigma, lever_e if f_e > 0.0 else 0.0, lever_w if f_w > 0.0 else 0.0, **keep)
            way = 1.0 if k_w is None or float(EX.dot(k_w, plane)) >= 0.0 else -1.0
            turn = np.clip(f_e * T["swing"] + way * f_w * T["wrist"], -0.6, 0.6)
        turned = {"swing_deg": round(float(np.degrees(np.abs(f_e * T["swing"]).max())), 1) if f_e > 0.0 else 0.0,
                  "wrist_deg": round(float(np.degrees(np.abs(f_w * T["wrist"]).max())), 1) if f_w > 0.0 else 0.0}
    U, H = np.asarray(P["u"], float), np.asarray(P["h"], float)
    th = np.clip(share * U / kappa, -0.6, 0.6) if share else np.zeros(len(U))
    Rt = xf.quat_to_mat3(_aa(axis if share else a, th)).astype(float)          # Quaternion(axis, th).to_matrix()
    if plane is not None:
        Rt = EX.mm(xf.quat_to_mat3(_aa(plane, turn)).astype(float), Rt)
    tip = (centre + U[:, None] * c) + H[:, None] * n       # where the path wants the pick tip
    move = tip - (pivot + EX.mv(Rt, centre - pivot))
    locs = (pivot + EX.mv(Rt, loc0 - pivot)) + move
    rots = xf.to_quaternion(EX.mm(Rt, R0).astype(np.float32)).astype(float)   # Matrix(Rt @ R0).to_quaternion()
    rots = K.continuous(rots)
    if float(EX.dot(rots[0], np.array(q0))) < 0:
        rots = -rots
    mills = []
    if first.get("windmill"):
        locs, rots, mills = _windmill(ctx, m, side, prop, n, fr, locs, rots, strokes,
                                      [float(t) for t in first["windmill"]], float(first.get("windmill_dur", 0.5)), where)
    K.key_vec(tgt, "location", fr, locs, interp="LINEAR", replace=False)
    K.key_vec(tgt, "rotation_quaternion", fr, rots, interp="LINEAR", replace=False)
    down = sum(1 for s in strokes if s.dir > 0)
    out = {"technique": "pick", "strokes": len(strokes), "down": down, "up": len(strokes) - down,
           "ghost": sum(1 for s in strokes if s.ghost),
           "frames": [int(fr[0]), int(fr[-1])], "sigma_mm": round(sigma * 1e3, 1), "turn_share": round(share, 2),
           "first": [round(s.t, 3) for s in strokes[:6]], "max_u_mm": round(float(np.abs(P["u"]).max()) * 1e3, 1), **turned}
    if mills:
        out["windmills"] = mills
    return out


def _pluck(ctx, m, side, strokes, keep, where):
    """Fingerstyle (technique "fingers"): key the plucking hand from the stations the pose stage solved (grip style pluck,
    `m.hands[side]["pluck"]`): its goal at the station of the string it plays and each finger's joints in its pose
    (mkmmd.core.strum.pluck_keys: hover, touch, cross at the stroke's time, rest), blended per frame (LINEAR keys) from the
    first move to the last; the thumb, ring and little fingers keep each station's. Returns the numbers of the report."""
    from ...core import strum as SM
    pl = (m.hands.get(side) or {}).get("pluck")
    if not pl:
        raise BuildError(f"{where}: technique \"fingers\": the pose stage solved no plucking stations for this hand (give it "
                         f"`[pose.<cast>.hands.{side}] grip = \"<prop>:strum\"`)")
    st = pl["stations"]
    missing = sorted({s.string for s in strokes} - set(st))
    if missing:
        raise BuildError(f"{where}: strings {missing} have no plucking station (the pose stage planned other notes)")
    keys = SM.pluck_keys(strokes, pl["travel"], **keep)
    lo, hi = SM.pluck_window(keys)
    f1 = ctx.start + ctx.settle
    fr = np.arange(max(f1 + 1, math.floor(ctx.frame(lo)) - 1), min(ctx.end, math.ceil(ctx.frame(hi)) + 1) + 1)
    ts = np.array([ctx.time(f) for f in fr])
    s0, s1, ws = SM.station_track(keys["station"], ts)
    tgt = m.ik[side][0]
    locs, rots = [], []
    for a, b, w in zip(s0, s1, ws):
        Ma, Mb = st[a]["local"], st[b]["local"]
        locs.append(tuple(Ma.translation.lerp(Mb.translation, float(w))))
        rots.append(tuple(Ma.to_quaternion().slerp(Mb.to_quaternion(), float(w))))
    K.key_vec(tgt, "location", fr, locs, interp="LINEAR", replace=False)
    K.key_vec(tgt, "rotation_quaternion", fr, K.continuous(rots), interp="LINEAR", replace=False)
    track = {f: SM.pose_track(keys[f], ts) for f in ("index", "middle")}
    curves = pl.get("curves") or {}
    for f, (p0, p1, w) in track.items():                      # the stroke at a steady fingertip speed through the string
        for i in range(len(fr)):
            us = ((curves.get(s0[i]) or {}).get(f) or {}).get(p0[i])
            if us and s0[i] == s1[i] and (p0[i], p1[i]) in (("hover", "cross"), ("cross", "rest")):
                w[i] = SM.retime(w[i], us)
    owner = {b: f for f in ("index", "middle") for b in st[s0[0]]["poses"][f"{f}.hover"]}
    for b in st[s0[0]]["bones"]:
        f = owner.get(b)

        def at(s, i, b=b, f=f):
            if f is None:
                return Quaternion(st[s]["bones"][b])
            p0, p1, w = track[f][0][i], track[f][1][i], float(track[f][2][i])
            return Quaternion(st[s]["poses"][f"{f}.{p0}"][b]).slerp(Quaternion(st[s]["poses"][f"{f}.{p1}"][b]), w)

        quats = [tuple(at(s0[i], i).slerp(at(s1[i], i), float(ws[i]))) for i in range(len(fr))]
        K.key_bone_quats(m.arm, b, fr, K.continuous(quats), interp="LINEAR", replace=False)
    return {"technique": "fingers", "strokes": len(strokes),
            "fingers": {f: sum(1 for s in strokes if s.finger == f) for f in ("index", "middle")},
            "stations": sorted(st), "frames": [int(fr[0]), int(fr[-1])], "first": [round(s.t, 3) for s in strokes[:6]]}


WINDMILL_REACH = 0.7    # a windmill's arm straightens this share of the way (to 0.97 of its length) as it goes over the top
WINDMILL_ELBOW = 0.06   # ... and its elbow is this share of the turn behind the hand there (a flung arm's elbow follows)


def _windmill(ctx, m, side, prop, normal, fr, locs, rots, strokes, times, dur, where):
    """A windmill: over the `dur` seconds before a down stroke (the one nearest each time in `times`) the pick hand swings a
    full circle. Its goal (position and orientation as at that strike) turns once about an axis through the shoulder along
    the guitar's face normal, reaching out over the top (WINDMILL_REACH of the way to a straight arm) and coming down
    onto the strings at the strike, which then plays as planned; the arm IK follows, and the elbow's pole goes round with
    the goal, so the whole arm turns from the shoulder and the hand keeps its turn on the forearm (a pole left where it
    stood asked the wrist for a roll no wrist has: its limit held the hand back, and flipped it for a few frames at the
    top). The circle eases in from wherever the strumming has the hand. `locs`, `rots` are the goals of the frames `fr`
    as they are keyed. Returns (locs, rots, [strike times])."""
    keep = ctx.sc.frame_current
    tgt, pole = m.ik[side]
    smap = S.semantic_map(m.arm)
    axis = Vector(normal).normalized()
    L, Q = np.array(locs, float), np.array(rots, float)
    ts = np.array([ctx.time(f) for f in fr])
    done, poles = [], {}
    for tw in times:
        downs = [s for s in strokes if s.dir > 0 and abs(s.t - tw) <= 0.12]
        if not downs:
            raise BuildError(f"{where}: windmill {tw}: no down stroke within 0.12 s of it (the strike it comes down on)")
        t_s = min(downs, key=lambda s: abs(s.t - tw)).t
        j = int(np.argmin(np.abs(ts - t_s)))
        p_s, q_s = L[j].copy(), Quaternion(Q[j])
        req = Request().world(m.arm).world(prop.root).world(tgt).world(pole).basis(tgt).basis(pole)
        names = [smap[f"{b}.{side}"] for b in ("arm", "elbow", "wrist")] + ([smap["head"]] if "head" in smap else [])
        req.bones(m.arm, names, head=True, tail=True)
        x = int(round(ctx.frame(t_s - 0.5 * dur)))               # her shoulder as she stands and leans while it goes round
        got = ctx.sc.sample(req, [x], then=x)                    # (the body is keyed before the strum); the goal's and
        Wa = _mat(got, m.arm)                                    # the pole's channels read there
        joints = [Wa @ _bone(got, m.arm, smap[f"{b}.{side}"]) for b in ("arm", "elbow", "wrist")]
        shoulder_w = joints[0]
        full = (joints[1] - joints[0]).length + (joints[2] - joints[1]).length + _length(got, m.arm, smap[f"wrist.{side}"])
        Mp = _mat(got, prop.root)
        Gp = _mat(got, tgt) @ Matrix(got.matrix_basis(tgt)[0].tolist()).inverted()   # what carries the goal: its keys are in this frame
        pole0 = pole.location.copy()
        Pp = _mat(got, pole) @ Matrix(got.matrix_basis(pole)[0].tolist()).inverted()  # ... and the pole
        normal_w = Mp.to_3x3().normalized() @ axis
        centre = np.array(Gp.inverted() @ shoulder_w)
        g_axis = (Gp.to_3x3().normalized().inverted() @ normal_w).normalized()
        up_l = np.array(Gp.to_3x3().normalized().inverted() @ Vector((0.0, 0.0, 1.0)))
        pole_c = Pp.inverted() @ shoulder_w
        pole_axis = (Pp.to_3x3().normalized().inverted() @ normal_w).normalized()
        r_s = max(float(EX.norm(p_s - centre)), 1e-6)
        out = max(WINDMILL_REACH * (0.97 * full / r_s - 1.0), 0.0)   # how much further out the hand is over the top
        skull, near = None, math.inf                             # the middle of her head, and how near her arm comes to it
        if "head" in smap:
            hb = smap["head"]
            skull = (np.array(Gp.inverted() @ (Wa @ (0.5 * (_bone(got, m.arm, hb) + _bone(got, m.arm, hb, "tail"))))),
                     0.5 * _length(got, m.arm, hb))

        def turned(th):
            R = Quaternion(g_axis, th)
            return centre + (1.0 + out * math.sin(0.5 * th) ** 2) * np.array(R @ Vector(p_s - centre)), R @ q_s

        sign = 1.0 if float(EX.dot(turned(-0.25)[0] - p_s, up_l)) > 0 else -1.0     # the hand comes down onto the strings
        t0 = t_s - dur
        for k in np.where((ts >= t0) & (ts <= ts[j]))[0]:
            r = min((ts[k] - t0) / dur, 1.0)
            th = -sign * 2.0 * math.pi * (1.0 - r ** 1.6)                # slow out of the strumming, fast down onto the strike
            p, q = turned(th)
            w = min(1.0, r / 0.15)
            w = w * w * (3.0 - 2.0 * w)
            L[k] = L[k] * (1.0 - w) + p * w
            Q[k] = np.array(Quaternion(Q[k]).slerp(q, w))
            if skull is not None:                               # her arm, as the line from her shoulder to her hand
                ab = L[k] - centre
                on = float(np.clip(EX.dot(skull[0] - centre, ab) / max(float(EX.dot(ab, ab)), 1e-12), 0.0, 1.0))
                near = min(near, float(EX.norm(centre + on * ab - skull[0])))
            trail = th * (1.0 + WINDMILL_ELBOW * math.sin(0.5 * th) ** 2)    # the elbow a little behind the hand over the top
            poles[int(fr[k])] = tuple(pole0.lerp(pole_c + Quaternion(pole_axis, trail) @ (pole0 - pole_c), w))
        clear = round(near * 100.0, 1) if skull is not None and math.isfinite(near) else None
        if clear is not None and near < 2.0 * skull[1]:
            ctx.log("WARNING", f"{where}: windmill {tw:g}: her arm passes {clear:g} cm from the middle of her head, across "
                               f"her face: the circle lies in the plane of the strings, in front of her, and on a small "
                               f"player or a guitar worn high that is where her head is. Look at it frame by frame, or "
                               f"leave it out")
        done.append({"t": round(float(t_s), 3), "head_cm": clear})
    ctx.sc.goto(keep)
    if poles:
        K.key_vec(pole, "location", sorted(poles), [poles[f] for f in sorted(poles)], interp="LINEAR", replace=False)
    return [tuple(v) for v in L], K.continuous([tuple(q) for q in Q]), done


def _neck_kick(ctx, prop, normal, times, deg):
    """The guitar's neck kicks up on the accented strokes: the prop's root turns `deg` about the face normal (through its
    origin) on each, easing back. The hands ride the prop, so they go with it."""
    root = prop.root
    if root.rotation_mode != "QUATERNION":
        q = Matrix(ctx.sc.sample(Request().basis(root), [ctx.sc.frame_current]).matrix_basis(root)[0].tolist()).to_quaternion()
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = q
    q_base = root.rotation_quaternion.copy()
    nl = Vector(normal).normalized()
    Rw = ctx.sc.world(root).to_3x3().normalized()
    rise = (Rw @ (Quaternion(nl, 0.1) @ Vector((0.0, 0.0, 1.0)))).z - (Rw @ Vector((0.0, 0.0, 1.0))).z
    sign = 1.0 if rise > 0 else -1.0                   # the neck (+z of the prop) goes up
    ts = np.array([ctx.time(f) for f in ctx.frames])
    pulse = PF.beat_pulse(ts, times, 0.04, 0.2)
    rots = [tuple(q_base @ Quaternion(nl, sign * math.radians(deg) * float(p))) for p in pulse]
    K.key_vec(root, "rotation_quaternion", ctx.frames, K.continuous(rots), interp="LINEAR")
    return {"accents": len(times), "deg": deg}


def _beat_marks(ctx, b, where):
    """(beat times, per-beat weights) of a table with `beats = [...]` (weights 1) or a `timeline` (default
    audio/timeline.json): its beats, the downbeats weighted `downbeat_accent` (1.6)."""
    if "beats" in b:
        return [float(x) for x in b["beats"]], None
    beats, downbeats = TL.beats(ctx.timeline(b, where))
    downs = set(round(x, 3) for x in downbeats)
    return beats, [float(b.get("downbeat_accent", 1.6)) if round(x, 3) in downs else 1.0 for x in beats]


def _window(ts, b, ease=0.15):
    """1 inside a table's `from`..`to` (clip seconds; open when missing), easing in and out over `ease` seconds."""
    lo, hi = float(b.get("from", -1e9)), float(b.get("to", 1e9))
    return PF.smooth((ts - lo) / ease + 1.0) * PF.smooth((hi - ts) / ease + 1.0)


def _beat_tables(spec, key, name):
    """[(table, where)] of a `bob` or `bounce`: one table or a list of them, each over its own `from`..`to` (summed)."""
    v = spec.get(key)
    out = []
    for i, b in enumerate(v if isinstance(v, list) else [v] if v else []):
        where = f"perform.{name}.{key}" + (f"[{i}]" if isinstance(v, list) else "")
        if not isinstance(b, dict):
            raise BuildError(f"{where} = {b!r}: expected a table")
        out.append((b, where))
    return out


ROCK_EASE = 0.4                                           # s: a rock's way in before its `from` and out after its `to`


def _rocks(spec, key, name):
    """[(table, window)] of a `rock` or `head_rock`: one table or a list of them (sways summed), each with its window
    over `from`..`to` (`_window`, eased over its `ease`) as a function of clip seconds."""
    v = spec.get(key)
    out = []
    for i, r in enumerate(v if isinstance(v, list) else [v] if v else []):
        where = f"perform.{name}.{key}" + (f"[{i}]" if isinstance(v, list) else "")
        if not isinstance(r, dict):
            raise BuildError(f"{where} = {r!r}: expected a table {{deg, period, phase, ...}}")
        ease = float(r.get("ease", ROCK_EASE))
        if ease <= 0.0:
            raise BuildError(f"{where}: ease = {ease}: the seconds it takes to come in and go out, more than 0")
        out.append((r, lambda ts, r=r, ease=ease: _window(ts, r, ease)))
    return out


def _spun(points, eyes, yaw, own):
    """Look points (F, 3), 1 m from the eyes (armature space), turned to a spin's: level, `yaw` (F,) rad from the
    armature's forward toward its left, taking over from the gaze by `own` (F,) 0..1."""
    d = points - eyes
    d = d / np.maximum(EX.norm(d, axis=1)[:, None], 1e-9)
    spin = np.stack([np.sin(yaw), -np.cos(yaw), np.zeros(len(yaw))], 1)
    d = d * (1.0 - own)[:, None] + spin * own[:, None]
    return eyes + d / np.maximum(EX.norm(d, axis=1)[:, None], 1e-9)


def _turn(ctx, name, m, spec, ts, frames):
    """step_turn and spin: the body turns round on the spot like a person, or spins like a dancer
    (mkmmd.core.perform.turn_plan): the cast root's yaw, and its travel for turns that `move` and spins on the ground
    (about the toes of a foot), are keyed here, before the gaze is sampled, so the head keeps to its targets through a
    turn and spots through a spin; the chest's lead, the head's and eyes' spin, the feet's steps and the hips' dip are
    keyed by the caller and `_body` from the plan this returns (None without turns), with report numbers. The point
    turned about is the root's origin. A spin is in the air where `air` spans or `rise` lift the body (PF.aloft)."""
    turns, spins = spec.get("step_turn"), spec.get("spin")
    if not turns and not spins:
        return None, {}
    where = f"perform.{name}"
    if turns and not isinstance(turns, list):
        raise BuildError(f"{where}.step_turn: a list of turns [{{t, deg, dur, first, lift, dip, move}}]")
    spins = spins if isinstance(spins, list) else [spins] if spins else []
    root, arm = m.root, m.arm
    if root is None or root == arm:
        raise BuildError(f"{where}: step_turn / spin: the member has no root object to turn")
    if root.rotation_mode not in ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"):
        raise BuildError(f"{where}: step_turn / spin: the root {root.name!r} turns in {root.rotation_mode}, not in Euler "
                         f"angles")
    smap = S.semantic_map(arm)
    W0 = ctx.sc.world(arm).to_3x3().normalized()                # the character's frame before the turns
    Wi = W0.inverted()
    centre = ctx.sc.world(arm).inverted() @ ctx.sc.world(root).translation
    base = m.base or {}
    feet0, toes0 = base.get("feet") or {}, base.get("toes") or {}
    feet, toes, axes = {}, {}, {}
    for s in ("L", "R"):
        ik = smap.get(f"leg_ik.{s}")
        if not ik:
            continue
        ankle = arm.data.bones[ik].head_local
        p = ankle + Wi @ Vector(feet0.get(s, Vector()))
        feet[s] = (p.x - centre.x, p.y - centre.y)
        toe = _ball(m, smap, s) or smap.get(f"toe_ik.{s}") or smap.get(f"toe.{s}")
        if toe:                                                  # the point a spin on this foot turns on: the ball of
            #                                                      the foot where its toes bend, else their tip
            d = arm.data.bones[toe].head_local - ankle
            if d.xy.length > 1e-6:
                axes[s] = Vector((-d.y, d.x, 0.0)).normalized()      # the foot's own across: its heel lifts about it
                xy = Matrix.Rotation(math.radians(float(toes0.get(s, 0.0))), 2) @ d.xy     # turned out as posed
                toes[s] = (xy.x, xy.y, -d.z)
    try:
        aloft = PF.aloft(ts, spec.get("air"), spec.get("rise")) if spins else None
        legs = None                                              # a spin on a foot keeps that leg as straight as it stands
        if spins and all(smap.get(f"{b}.{s}") for b in ("leg", "knee", "ankle") for s in ("L", "R")):
            legs = _legs(m, smap, W0, Vector(base.get("center", (0.0, 0.0, 0.0))),
                         {s: Vector(v) for s, v in feet0.items()}, f"{where}.spin")
        plan = PF.turn_plan(ts, turns or [], feet, spins, aloft, toes, legs)
    except ValueError as e:
        raise BuildError(f"{where}.{'spin' if str(e).startswith('spin') else 'step_turn'}: {e}") from None
    plan["toe_axis"] = axes
    P = ctx.sc.world(root.parent).to_3x3().normalized().inverted() if root.parent else Matrix.Identity(3)
    loc0 = Vector(root.location)
    locs = [loc0 + P @ (W0 @ Vector((float(x), float(y), 0.0))) for x, y in plan["shift"]]   # as the steps carry it
    moved = [i for i in range(3) if max(abs(v[i] - loc0[i]) for v in locs) > 1e-9]
    for path, i in [("rotation_euler", 2)] + [("location", i) for i in moved]:
        for k in ctx.data.get("key", []):
            if k.get("target") == root.name and k.get("prop") == path and int(k.get("index", 0)) == i:
                raise BuildError(f"{where}: a [[key]] also keys {root.name!r} {path}[{i}], which the turns key: keep one "
                                 f"of them")
        if ctx.sc.keys(root, path, i) is not None:
            raise BuildError(f"{where}: {root.name!r} {path}[{i}] is already keyed by an earlier stage")
    yaw0 = float(root.rotation_euler[2])
    K.key_prop(root, "rotation_euler", frames, [yaw0 + float(y) for y in plan["yaw"]], index=2, interp="LINEAR")
    for i in moved:
        K.key_prop(root, "location", frames, [v[i] for v in locs], index=i, interp="LINEAR")
    info, deg = {}, round(float(np.degrees(plan["yaw"][-1])), 1)
    if turns:
        lead = float(np.degrees(np.abs(plan["chest"][plan["own"] == 0]).max(initial=0.0)))
        info["step_turn"] = {"turns": len(turns), "deg": deg, "chest_lead_deg": round(lead, 1), "feet": sorted(feet),
                             "feet_gap_mm": round(plan["gap"] * 1000, 1) if math.isfinite(plan["gap"]) else None}
    if spins:
        info["spin"] = {"spins": plan["spins"], "deg": deg}
    return plan, info


def _walk(ctx, name, m, spec, ts, frames, turned=None):
    """walk and tumble: the cast root's travel (a walk's body, its hops' heights; mkmmd.core.perform.walk_plan) and its
    turns in the air about the hips (tumble_plan), keyed here, before the gaze is sampled. Returns the walk's plan for
    `_body` (its feet, lifts, dips and flights; None without a walk) and report numbers. A [[key]] on the root's
    location or rotation adds on top only when it is `relative`."""
    wk, tb = spec.get("walk"), spec.get("tumble")
    if not wk and not tb:
        return None, {}
    where = f"perform.{name}"
    if turned is not None:
        raise BuildError(f"{where}: walk / tumble and step_turn / spin all move the root, and a turn inside a walk is not "
                         f"supported: face the walk with [[cast]] yaw, or give step_turn / spin without a walk or tumble")
    root, arm = m.root, m.arm
    if root is None or root == arm:
        raise BuildError(f"{where}: walk / tumble: the member has no root object to move")
    if root.rotation_mode not in ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"):
        raise BuildError(f"{where}: walk / tumble: the root {root.name!r} turns in {root.rotation_mode}, not Euler angles")
    for k in ctx.data.get("key", []):
        if k.get("target") == root.name and k.get("prop") in ("location", "rotation_euler") and not k.get("relative"):
            raise BuildError(f"{where}: a [[key]] keys {root.name!r} {k['prop']} outright, which walk / tumble key: "
                             f"give it `relative = true` (offsets on top of the walk)")
    smap = S.semantic_map(arm)
    W0 = ctx.sc.world(arm).to_3x3().normalized()                # the character's frame at rest
    Wi = W0.inverted()
    centre = ctx.sc.world(arm).inverted() @ ctx.sc.world(root).translation
    n = len(ts)
    off = np.zeros((n, 3))                                       # the root's offset in the character's axes
    info, plan = {}, None
    if wk:
        if not isinstance(wk, dict):
            raise BuildError(f"{where}.walk: a table {{steps, hops, stride, ...}}")
        feet0 = (m.base or {}).get("feet") or {}
        feet = {}
        for s in ("L", "R"):
            ik = smap.get(f"leg_ik.{s}")
            if ik:
                p = arm.data.bones[ik].head_local + Wi @ Vector(feet0.get(s, Vector()))
                feet[s] = (p.x - centre.x, p.y - centre.y)
        try:
            plan = PF.walk_plan(ts, wk, feet)
        except ValueError as e:
            raise BuildError(f"{where}.walk: {e}") from None
        plan["feet0"] = feet
        off[:, :2] += plan["shift"]
        off[:, 2] += plan["height"]
        info["walk"] = {"steps": plan["steps"], "hops": plan["hops"], "feet": sorted(feet),
                        "metres": round(float(np.linalg.norm(plan["shift"][-1])), 3),
                        "hop_mm": round(float(plan["height"].max()) * 1000, 1)}
    rot = None
    if tb:
        try:
            turns = PF.tumble_plan(ts, tb if isinstance(tb, list) else [tb])
        except ValueError as e:
            raise BuildError(f"{where}.tumble: {e}") from None
        pivot = arm.data.bones[smap["center"]].head_local - centre    # the hips, relative to the root
        pivot = Vector((pivot.x, pivot.y, pivot.z))
        rot = [Matrix(R.tolist()) for R in PF.tumble_rotations(turns)]
        for i, R in enumerate(rot):
            off[i] += np.array(pivot - R @ pivot)                       # turned about the hips, not the feet
        info["tumble"] = {a: round(float(np.degrees(v[-1])), 1) for a, v in turns.items() if v.any()}
    P = ctx.sc.world(root.parent).to_3x3().normalized().inverted() if root.parent else Matrix.Identity(3)
    loc0 = Vector(root.location)
    locs = [loc0 + P @ (W0 @ Vector(tuple(o))) for o in off]
    for i in range(3):
        K.key_prop(root, "location", frames, [v[i] for v in locs], index=i, interp="LINEAR")
    if rot is not None:
        R0w = ctx.sc.world(root).to_3x3().normalized()                # the root's turn in the world at rest
        Pw = ctx.sc.world(root.parent).to_3x3().normalized() if root.parent else Matrix.Identity(3)
        eul, prev = [], root.rotation_euler.copy()
        for R in rot:
            Rw = W0 @ R @ Wi @ R0w                                       # the character's turn, in the world
            e = (Pw.inverted() @ Rw).to_euler(root.rotation_mode, prev)
            eul.append(e)
            prev = e
        for i in range(3):
            K.key_prop(root, "rotation_euler", frames, [e[i] for e in eul], index=i, interp="LINEAR")
    return plan, info


def _air_beats(ctx, sp, where):
    """An air span whose `kicks` land `every` n beats without beats of their own gets them from its timeline (`timeline`,
    default audio/timeline.json): every n-th beat counted from a downbeat (mkmmd.core.perform.kick_beats)."""
    kicks = sp.get("kicks") if isinstance(sp, dict) else None
    if not isinstance(kicks, dict) or not kicks.get("every") or "beats" in kicks:
        return sp
    beats, downbeats = TL.beats(ctx.timeline(kicks, f"{where}.kicks"))
    lands = PF.kick_beats(beats, downbeats, kicks["every"])
    return dict(sp, kicks=dict({k: v for k, v in kicks.items() if k not in ("every", "timeline")}, beats=lands))


def _legs(m, smap, W, centre0, feet0, where):
    """The legs air kicks bend (mkmmd.core.perform.air_kicks): {side: {"hip": the hip joint from the ankle at the base
    pose, in the armature's axes, "thigh", "shin": lengths}}, metres, from the rest skeleton and the pose stage's world
    offsets of the hips (`centre0`) and the feet (`feet0`)."""
    arm, Wi, out = m.arm, W.inverted(), {}
    for s in ("L", "R"):
        bones = [smap.get(f"{b}.{s}") for b in ("leg", "knee", "ankle")]
        if not all(bones):
            raise BuildError(f"{where}: kicks bend the legs, and the {s} leg has no hip, knee or ankle bone")
        Wa = current().world(arm)
        hip, knee, ankle = (Wa @ arm.data.bones[b].head_local for b in bones)
        out[s] = {"hip": tuple(Wi @ (hip + centre0 - ankle - feet0.get(s, Vector()))),
                  "thigh": (knee - hip).length, "shin": (ankle - knee).length}
    return out


def _groove(ctx, name, m, spec, ts):
    """A member's `groove` (a table or a list of tables, each over its own `from`..`to`: summed) as
    mkmmd.core.perform.groove's signals over `ts`, None without one. The beats are each table's `beats` or its
    timeline's (downbeats weighted `downbeat_accent`); `spine`, what the chest's lean back must carry to keep her head
    still, is the height of her head over her hips at rest."""
    v = spec.get("groove")
    tables = v if isinstance(v, list) else [v] if v else []
    if not tables:
        return None
    arm, smap = m.arm, S.semantic_map(m.arm)
    spine = 0.5
    if "head" in smap and "upper_body" in smap:
        spine = max(float(arm.data.bones[smap["head"]].head_local.z - arm.data.bones[smap["upper_body"]].head_local.z)
                    * float(ctx.sc.world(arm).to_scale().z), 0.1)
    total = None
    for i, t in enumerate(tables):
        where = f"perform.{name}.groove" + (f"[{i}]" if isinstance(v, list) else "")
        if not isinstance(t, dict):
            raise BuildError(f"{where} = {t!r}: expected a table")
        if t.get("first", "L") not in ("L", "R"):
            raise BuildError(f"{where}: first = \"L\" or \"R\" (the foot her weight goes to first), not {t['first']!r}")
        beats, acc = _beat_marks(ctx, dict(t, downbeat_accent=t.get("downbeat_accent", PF.GROOVE["downbeat_accent"])), where)
        g = PF.groove(ts, beats, acc, spine=spine, **{k: t[k] for k in PF.GROOVE_KEYS
                                                    if k in t and k not in ("timeline", "beats", "accent")})
        if total is None:
            total = g
        else:
            total = {k: ({s: total[k][s] + g[k][s] for s in g[k]} if isinstance(g[k], dict) else total[k] + g[k])
                     for k in g}
    return total


def _ball(m, smap, s):
    """The toes' joint of foot `s` where the toes have their own skin: the ball of the foot, what a heel lifts about
    while they stay flat on the floor. None for a foot in one piece (it rises on the tip of its toes)."""
    toe = smap.get(f"toe.{s}")
    sc = current()
    return toe if toe and any(toe in sc.geometry(ob, cache=True).group_names for ob in m.meshes) else None


def _soft_knees(m, smap, W, centre0, feet0, settle, offs, turns, feet, soft, wave, win):
    """While she grooves her knees are never locked: (how far her hips must come down for neither leg to be straighter
    than `soft` ((F,) rad of knee bend from the rest pose: mkmmd.core.perform.leg_reach), (F,) m >= 0, taken in by `win`
    (0..1); {side: (F,) rad}, the knees' bend with that and the beat's `wave` ((F,) m of dip) on top). `offs` (F, 3) are
    the hips' offsets and `feet` {side: (F, 3)} the ankles' (armature axes, m, on top of the pose stage's world offsets
    `centre0`, `feet0`, eased in by `settle`), `turns` the pelvis' turn per frame (armature axes) about its bone's head.
    A pelvis that tilts over a standing leg hangs from that hip: the leg is a strut, so the tilt lowers her (the free
    hip drops twice as far) instead of pushing the standing foot off the floor. (None, {}) for a skeleton without the
    bones."""
    arm, Wi = m.arm, W.inverted()
    names = {s: [smap.get(f"{b}.{s}") for b in ("leg", "knee", "ankle")] for s in feet}
    if "lower_body" not in smap or len(feet) < 2 or not all(all(v) for v in names.values()):
        return None, {}

    def at(bone):
        Wa = current().world(arm)
        return np.array(Wi @ (Wa @ arm.data.bones[bone].head_local - Wa.translation))

    pivot, st, c0 = at(smap["lower_body"]), np.asarray(settle, float)[:, None], np.array(Wi @ centre0)
    legs, over = {}, []
    for s, (hip_b, knee_b, ankle_b) in names.items():
        hip, ankle = at(hip_b), at(ankle_b)
        bends, reach = PF.leg_reach(hip, at(knee_b), ankle)
        hips = pivot + c0 * st + offs + xf.quat_vec(turns, np.broadcast_to(np.array(Vector(hip - pivot), np.float32),
                                                                           (len(turns), 3))).astype(float)
        v = hips - (ankle + np.array(Wi @ feet0.get(s, Vector())) * st + feet[s])
        far = np.interp(soft, bends, reach)                     # hip to ankle with the knee bent `soft`
        over.append(v[:, 2] - np.sqrt(np.maximum(far ** 2 - v[:, 0] ** 2 - v[:, 1] ** 2, 0.0)))
        legs[s] = (v, bends, reach)
    need = 0.001 * np.log1p(sum(np.exp(np.clip(o / 0.001, -60.0, 60.0)) for o in over)) * np.clip(win, 0.0, 1.0)
    bend = {}
    for s, (v, bends, reach) in legs.items():                    # a smooth max(0, the two legs') above, to the millimetre
        d = EX.norm(v - np.array([0.0, 0.0, 1.0]) * (need + wave)[:, None], axis=1)
        bend[s] = np.interp(d, reach[::-1], bends[::-1])
    return need, bend


def _aa(axis, angle):
    """Quaternion(axis, angle) of every angle (n,) about one axis -> (n, 4) float32."""
    angle = np.asarray(angle, float)
    return xf.axis_angle_quat(np.broadcast_to(np.array(axis, np.float32), angle.shape + (3,)), angle)


def _qmul(*qs):
    """q1 @ q2 @ ... (left to right) of (n, 4) arrays."""
    out = qs[0]
    for q in qs[1:]:
        out = xf.quat_mul(out, q)
    return out


def _toward(b, t):
    """Quaternion().slerp(b, t) of every factor t (n,) -> (n, 4)."""
    t = np.asarray(t, float)
    n = len(t)
    return xf.quat_slerp(np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (n, 1)),
                         np.broadcast_to(np.array(b, np.float32), (n, 4)), t)


def _body(ctx, name, m, spec, ts, frames, settle, turn=None, walk=None, groove=None, mario=None):
    """bounce, crouch, rise, kick, air, a step_turn's or spin's feet, a walk's feet and the rock's hips: the hips (the
    `center` bone) and the feet (the leg IK bones) move on top of the offsets the pose stage gave them (eased in over the
    settle like them). `bounce` dips the hips on the beats while the feet stay planted (the knees bend: a punk's pump);
    `crouch = [[t, metres], ...]` lowers them so (a landing, a squat); `rock.hips` shifts them toward the model's left
    with the rock's own swing (the weight goes from foot to foot); `rise = [[t, metres], ...]` lifts the whole body, feet
    too (she floats); `kick` flicks one foot up and back on the beats, `hold` of the way lifted between them; `air` tucks
    both legs while the body is off the ground and points the toes, and its `kicks` kick them lazily in turns while they
    float (mkmmd.core.perform.air_plan, through the legs `_legs` measures); `turn`, the plan of the step turns and spins
    (`_turn`), steps the feet round to the turned stance and sinks the hips while the root turns, and for a spin on the
    ground carries the hips over the foot turned on, lifts the other and raises the heel (the body with it) about the
    toes; `walk`, a walk's plan (`_walk`), steps the feet, dips the hips as each comes down and tucks the legs over its
    hops; `mario`, a marionette's body (mkmmd.core.marionette.body_plan: her weight on the threads, the hips swinging
    under the shoulders, the knees the leg bar lifts and the toes that hang down). Returns report numbers."""
    bn, rs, kk, cr, ai = spec.get("bounce"), spec.get("rise"), spec.get("kick"), spec.get("crouch"), spec.get("air")
    rocks = [(r, win) for r, win in _rocks(spec, "rock", name) if float(r.get("hips", 0.0))]
    if walk and walk.get("air"):
        ai = (list(ai) if isinstance(ai, list) else [ai] if ai else []) + [{"from": a, "to": b} for a, b in walk["air"]]
    lg = spec.get("legs")
    if not (bn or rs or kk or cr or rocks or ai or turn or (walk and walk.get("feet")) or groove or mario or lg):
        return {}
    arm = m.arm
    smap = S.semantic_map(arm)
    W = ctx.sc.world(arm).to_3x3().normalized()      # armature offsets to world ones: key_bone_locs turns them back
    up_w, left_w, back_w = (W @ Vector(v) for v in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    base = m.base or {}
    centre0 = Vector(base.get("center", (0.0, 0.0, 0.0)))
    feet0 = {s: Vector(v) for s, v in (base.get("feet") or {}).items()}
    toes0 = {s: math.radians(float(v)) for s, v in (base.get("toes") or {}).items()}
    n = len(ts)
    lift, dip, side, behind, info = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), {}
    for b, where in _beat_tables(spec, "bounce", name):
        beats, acc = _beat_marks(ctx, b, where)
        dip = dip + float(b.get("depth", 0.03)) * _window(ts, b) * PF.beat_pulse(
            ts, beats, float(b.get("attack", 0.05)), float(b.get("decay", 0.16)), acc)
    if bn:
        info["bounce_mm"] = round(float(dip.max()) * 1000, 1)
    if cr:
        down = PF.eased_keys(ts, cr)
        dip = dip + down
        info["crouch_mm"] = round(float(np.abs(down).max()) * 1000, 1)
    if turn:                                                     # a spin on a foot: the hips over it, then its toes
        dip, side, behind = dip + turn["dip"], side + turn["hips"][:, 0], turn["hips"][:, 1]
    if walk and walk.get("feet"):
        dip = dip + walk["dip"]
    for r, win in rocks:
        side = side + float(r["hips"]) * win(ts) * np.sin(2.0 * np.pi * ts / float(r.get("period", 4.0))
                                                          + float(r.get("phase", 0.0)))
    if rocks:
        info["hips_mm"] = round(max(abs(float(r["hips"])) for r, _win in rocks) * 1000, 1)
    if groove is not None:                                       # the weight from foot to foot (the knees: below)
        side = side + groove["side"]
        info["groove"] = {"shift_mm": round(float(np.abs(groove["side"]).max()) * 1000, 1),
                          "dip_mm": round(float(groove["dip"].max()) * 1000, 1),
                          "roll_deg": round(float(np.degrees(np.abs(groove["roll"]).max())), 1),
                          "heel_deg": round(float(np.degrees(max(groove["heel"][s].max() for s in ("L", "R")))), 1)}
    if walk and walk.get("feet") and np.abs(walk.get("sway", 0.0)).max() > 0:
        side = side + walk["sway"]                                   # the strut: over the foot that is down
        info["sway_mm"] = round(float(np.abs(walk["sway"]).max()) * 1000, 1)
    if rs:
        lift = PF.eased_keys(ts, rs)
        info["rise_mm"] = round(float(np.abs(lift).max()) * 1000, 1)
    legs = None
    if lg:                                                       # her own keyed feet, hips and pelvis (a dancer's legs)
        try:
            legs = LK.plan(ts, lg, f"perform.{name}.legs")
        except ValueError as e:
            raise BuildError(str(e)) from None
        side, behind, dip = side + legs["hips"][:, 0], behind + legs["hips"][:, 1], dip - legs["hips"][:, 2]
        info["legs"] = {s: round(float(np.linalg.norm(legs["feet"][s], axis=1).max()) * 1000, 1) for s in ("L", "R")}
    if mario is not None:                                        # hung on threads: lifted, swung, dropped into the knees
        lift, side, behind, dip = lift + mario["rise"], side + mario["side"], behind + mario["behind"], dip + mario["dip"]
    kick_side, kick, reach = None, None, np.zeros(3)
    if kk:
        kick_side = kk.get("foot", "L")
        if kick_side not in ("L", "R"):
            raise BuildError(f"perform.{name}.kick: foot = \"L\" or \"R\", not {kick_side!r}")
        beats, acc = _beat_marks(ctx, kk, f"perform.{name}.kick")
        hold = float(kk.get("hold", 0.0))
        pulse = np.minimum(PF.beat_pulse(ts, beats, float(kk.get("attack", 0.06)), float(kk.get("decay", 0.18)), acc), 1.5)
        kick = (hold + (1.0 - hold) * pulse) * _window(ts, kk)
        reach = np.array([0.0, float(kk.get("back", 0.08)), float(kk.get("height", 0.12))])
        info["kick"] = {"foot": kick_side, "peak_mm": round(float(kick.max()) * float(np.linalg.norm(reach)) * 1000, 1)}
    air_off, air_pitch = None, None
    if ai:
        where = f"perform.{name}.air"
        try:
            spans = [_air_beats(ctx, sp, where) for sp in (ai if isinstance(ai, list) else [ai])]
            kicking = any(isinstance(sp, dict) and PF.kicks_spec(sp.get("kicks")) is not None for sp in spans)
            air_off, air_pitch, kicks = PF.air_plan(ts, spans, _legs(m, smap, W, centre0, feet0, where) if kicking else None)
        except ValueError as e:
            raise BuildError(f"{where}: {e}") from None
        info["air"] = {s: {"tuck_mm": round(float(air_off[s][:, 2].max()) * 1000, 1),
                           "point_deg": round(float(np.degrees(air_pitch[s].max())), 1)} for s in ("L", "R")}
        if kicks:
            info["air"]["kicks"] = kicks
    feet, flat = {}, {}                                          # {side: (leg IK bone, offsets, yaw, heel)}: the feet's part
    for s in ("L", "R") if rs or kk or ai or turn or (walk and walk.get("feet")) or groove or mario or legs else ():
        ik = smap.get(f"leg_ik.{s}")
        if not ik:
            continue
        d = np.zeros((n, 3))                                     # armature-axis offsets on top of the base
        d[:, 2] += lift
        if s == kick_side:
            d += kick[:, None] * reach
        if air_off is not None:
            d += air_off[s]
        if mario is not None:
            d += mario["feet"][s]
        yaw_rel = np.zeros(n)
        if turn and s in turn["feet"]:
            P, y = turn["feet"][s] - turn["shift"], turn["yaw"]       # about the moving point turned about
            c, sn = np.cos(y), np.sin(y)
            d[:, 0] += c * P[:, 0] + sn * P[:, 1] - P[0, 0]       # the floor point turned into the hips' frame
            d[:, 1] += -sn * P[:, 0] + c * P[:, 1] - P[0, 1]
            d[:, 2] += turn["lift"][s]
            yaw_rel = turn["foot_yaw"][s] - y
        if walk and s in walk.get("feet", {}):                      # the walk's step, relative to the root it carries
            d[:, :2] += walk["feet"][s] - np.asarray(walk["feet0"][s], float)
            d[:, 2] += walk["lift"][s]
        heel = (turn["pitch"][s] if turn and s in turn["pitch"] else np.zeros(n)).copy()
        if legs is not None:                                     # a keyed foot off the floor goes with the hips (a leg
            d += legs["feet"][s]                                 # held out behind stays long as she sinks into her
            d += LK.ride_move(legs["feet"][s][:, 2], legs["point"][s], lift, side, behind, dip)   # standing knee);
            #                                                     one on the floor stays planted, none goes under it
        ball = _ball(m, smap, s)
        if groove is not None or legs is not None:               # the free heel comes up (a groove's, a dancer's rise):
            h = ((groove["heel"][s] if groove is not None else 0.0)     # the ankle rises and goes forward, the foot
                 + (legs["heel"][s] if legs is not None else 0.0))     # pitching about the toes' joint where the toes
            ank = smap.get(f"ankle.{s}")                         # have their own skin (they stay flat on the floor), else
            a0 = arm.data.bones[ank].head_local if ank else Vector((0.0, 0.0, 0.1))     # about their tip
            if ball:
                t0 = arm.data.bones[ball].head_local
                run, high = abs(float((t0 - a0).y)), max(float((a0 - t0).z), 0.0)
            else:
                tip = smap.get(f"toe_ik.{s}") or smap.get(f"toe.{s}")
                run = abs(float((arm.data.bones[tip].head_local - a0).y)) if tip else 0.1
                high = max(float(a0.z), 0.02)
            splay = toes0.get(s, 0.0)                            # along the foot, as the pose turned it out
            fwd = run * (np.cos(h) - 1.0) - high * np.sin(h)
            d[:, 2] += run * np.sin(h) + high * (np.cos(h) - 1.0)
            d[:, 0] += -math.sin(splay) * fwd
            d[:, 1] += math.cos(splay) * fwd
            heel += h
        if ball and heel.any():                                  # toes that bend stay flat on the floor under a heel
            flat[s] = (ball, heel)                               # that lifts (a groove's free foot, a spin's relevé)
        feet[s] = (ik, d, yaw_rel, heel)
    pelvis = None
    gait = walk is not None and (np.abs(walk["twist"]).max() > 0 or np.abs(walk["list"]).max() > 0)
    if groove is not None or gait or (legs is not None and np.abs(legs["pelvis"]).max() > 0):
        q0 = base.get("lower_body", Quaternion())               # the pelvis, on top of the pose's own turn: a groove's
        up_a, back_a = Vector((0.0, 0.0, 1.0)), Vector((0.0, 1.0, 0.0))     # standing hip up and free one forward; a
        yaw = (groove["yaw"] if groove is not None else 0.0) + (walk["twist"] if gait else 0.0) + np.zeros(n)   # walk's
        roll = (groove["roll"] if groove is not None else 0.0) + (walk["list"] if gait else 0.0) + np.zeros(n)  # hip
        pitch = np.zeros(n)                                     # forward with its foot, the free one low; keyed legs'
        if legs is not None:
            roll, yaw, pitch = roll + legs["pelvis"][:, 0], yaw + legs["pelvis"][:, 1], legs["pelvis"][:, 2]
        pelvis = _qmul(_aa(up_a, yaw), _aa(back_a, roll), _aa(Vector((1.0, 0.0, 0.0)), pitch), _toward(q0, settle))
    if groove is not None:
        need, bend = _soft_knees(m, smap, W, centre0, feet0, settle, np.stack([side, behind, lift - dip], 1), pelvis,
                                 {s: f[1] for s, f in feet.items()}, groove["soft"], groove["dip"], groove["win"])
        if need is not None:                                     # and her knees soft under it: the hips come down for that
            dip = dip + need
            on = groove["win"] > 0.99
            if on.any():
                both = np.degrees(np.concatenate([b[on] for b in bend.values()]))
                info["groove"].update(sink_mm=round(float(need.max()) * 1000, 1),
                                      knee_deg=[round(float(both.min()), 1), round(float(both.max()), 1)])
        dip = dip + groove["dip"]                                # the beat in the knees, under that
    f32 = np.float32
    st32 = np.asarray(settle, float).astype(f32)[:, None]
    centre = (((np.array(centre0, f32) * st32 + np.array(up_w, f32) * (lift - dip).astype(f32)[:, None])
               + np.array(left_w, f32) * side.astype(f32)[:, None]) + np.array(back_w, f32) * behind.astype(f32)[:, None])
    W32 = np.array(W, f32)
    K.key_bone_locs(arm, smap["center"], frames, centre, interp="LINEAR")
    if pelvis is not None and "lower_body" in smap:
        K.key_bone_arm(arm, smap["lower_body"], frames, pelvis, interp="LINEAR")
    reach = _legs(m, smap, W, centre0, feet0, f"perform.{name}.legs") if legs is not None else None
    hips_move = np.stack([side, behind, lift - dip], 1)
    for s, (ik, d, yaw_rel, heel) in feet.items():
        f0 = feet0.get(s, Vector())
        K.key_bone_locs(arm, ik, frames, np.array(f0, f32) * st32 + _xf32.matvec(W32, np.asarray(d, float).astype(f32)),
                        interp="LINEAR")
        pitch = air_pitch[s] if air_pitch is not None else np.zeros(n)
        if mario is not None:
            pitch = pitch + mario["point"][s]
        lat = Vector((1.0, 0.0, 0.0))
        across = turn["toe_axis"].get(s, lat) if turn else lat      # a spin's heel lifts about the foot's own across
        toes = toes0.get(s, 0.0) * np.asarray(settle, float)
        point = None
        if legs is not None and legs["point"][s].any():         # a keyed foot pointed along its leg: its toes turned
            ank, toe = smap.get(f"ankle.{s}"), smap.get(f"toe.{s}")      # from where the pose's yaw left them toward
            if ank and toe:                                      # the line from her hip joint to the ankle
                t0 = np.array(arm.data.bones[toe].head_local - arm.data.bones[ank].head_local, float)
                y = yaw_rel + toes
                cy, sy = np.cos(y), np.sin(y)
                toe_dir = np.stack([cy * t0[0] - sy * t0[1], sy * t0[0] + cy * t0[1], np.full(n, t0[2])], 1)
                leg = np.asarray(d, float) - np.asarray(reach[s]["hip"], float) - hips_move
                point = LK.aim(toe_dir, leg, legs["point"][s] / (0.5 * np.pi)).astype(np.float32)
        if (turn and s in turn["feet"]) or pitch.any() or heel.any() or point is not None:   # the foot's yaw and its
            up = Vector((0.0, 0.0, 1.0))                                                      # toes, on top of the pose's
            q = _qmul(_aa(up, yaw_rel + toes), _aa(lat, pitch), _aa(across, heel))
            K.key_bone_arm(arm, ik, frames, q if point is None else _qmul(point, q), interp="LINEAR")
        if s in flat:
            K.key_bone_arm(arm, flat[s][0], frames, _aa(across, -np.asarray(flat[s][1], float)), interp="LINEAR")
    if walk and any(np.abs(v).max() > 0 for v in walk.get("swing", {}).values()):
        info["arm_swing"] = _arm_swing(ctx, m, walk, frames)
    return info


def _arm_swing(ctx, m, walk, frames):
    """A walk's `arms`: each arm swings from its shoulder (mkmmd.core.perform.swing_arm: the hand on an arc, its elbow
    behind her, folding as the hand comes forward, the hand turning with the forearm) by the plan's `swing`, on top of
    where the pose stage keyed the hand's goal, in the frame the goal rides in as it stands at the settled pose (a goal
    riding the chest swings with it). Returns the sides swung. A side without arm IK is left alone, and so is a hand
    whose goal does not ride the member's own body (held at a place of the world: her shoulder leaves it as she walks);
    both are logged."""
    arm = m.arm
    A = ctx.sc.world(arm).to_3x3().normalized()
    fwd, left = A @ Vector((0.0, -1.0, 0.0)), A @ Vector((1.0, 0.0, 0.0))
    ts = np.asarray(frames, float) / ctx.fps
    n = len(frames)
    keep = ctx.sc.frame_current
    sides = []
    for s, off in walk["swing"].items():
        if s not in m.ik:
            ctx.log(f"perform {m.name}: walk arms: no arm IK on side {s} (give the hand a pose, e.g. a `rest` move)")
            continue
        if m.ik[s][0].parent is not arm:
            ctx.log(f"perform {m.name}: walk arms: the {s} hand's goal does not ride her body, it stays where it is held")
            continue
        sides.append((s, off))
    req = Request().world(arm)
    for s, _off in sides:
        req.world(m.ik[s][0]).world(m.ik[s][1]).basis(m.ik[s][0]).basis(m.ik[s][1])
        req.bones(arm, [S.resolve_bone(arm, f"arm.{s}")], head=True)
    f1 = int(ctx.start + ctx.settle)
    got = ctx.sc.sample(req, [f1], then=f1)          # the settled pose: the goals' and poles' channels are read there
    Wa = _mat(got, arm)
    swung = []

    def keyed(ob, path, still):
        """The object's keys of `path` on every frame (its value where it has none)."""
        out = np.empty((n, len(still)))
        for c in range(len(still)):
            v = ctx.sc.curve(ob, path, c, frames)
            out[:, c] = v if v is not None else still[c]
        return out

    for s, off in sides:
        goal, pole = m.ik[s]
        P = _mat(got, goal) @ Matrix(got.matrix_basis(goal)[0].tolist()).inverted()   # the frame the goal's keys are in
        Pi, k = P.inverted(), float(P.to_scale()[0])
        R = P.to_3x3().normalized().inverted()
        upper, fore, wrist = (S.resolve_bone(arm, f"{b}.{s}") for b in ("arm", "elbow", "wrist"))
        rest = [Wa @ arm.data.bones[b].head_local for b in (upper, fore, wrist)]
        shoulder = Pi @ (Wa @ _bone(got, arm, upper))
        hold = Vector(ctx.sc.objects[f"{m.name}_wrist.{s}"].location)   # the wrist's joint from the goal, in its axes
        loc, rot = keyed(goal, "location", goal.location), keyed(goal, "rotation_quaternion", goal.rotation_quaternion)
        rot /= EX.norm(rot, axis=1)[:, None]
        joint = np.array([loc[i] + np.array(Quaternion(rot[i]) @ hold) for i in range(n)])
        Q = _mat(got, pole) @ Matrix(got.matrix_basis(pole)[0].tolist()).inverted()   # the pole's keys, read in the goal's frame
        to_goal = Pi @ Q
        poles = np.array([to_goal @ Vector(p) for p in keyed(pole, "location", pole.location)])
        at, poles, turns = PF.swing_arm(ts, np.array(shoulder), joint, poles, np.asarray(off, float) / k,
                                        (rest[1] - rest[0]).length / k, (rest[2] - rest[1]).length / k,
                                        np.array(R @ fwd), np.array(R @ left), 1.0 if s == "L" else -1.0,
                                        walk["swinging"])
        turned = [Quaternion(turns[i]) @ Quaternion(rot[i]) for i in range(n)]
        K.key_vec(goal, "location", frames, [at[i] - np.array(q @ hold) for i, q in enumerate(turned)], interp="LINEAR")
        K.key_vec(goal, "rotation_quaternion", frames, K.continuous([tuple(q) for q in turned]), interp="LINEAR")
        if pole.parent is arm:                                      # it goes round the shoulder with the arm
            back = to_goal.inverted()
            K.key_vec(pole, "location", frames, [back @ Vector(p) for p in poles], interp="LINEAR")
        swung.append(s)
    ctx.sc.goto(keep)
    return swung


DRUM_FINGERS = ("little", "ring", "middle", "index")     # the order a tap ripples in
DRUM_MID = 0.35                                           # share of the lift the middle joint takes


def _drum(ctx, name, m, d, ts, frames):
    """drum: the fingers of one hand tap on the beats (a driver drumming on the wheel). Each finger lifts at its base
    joint by `deg` (the middle joint by DRUM_MID of it) about its own flexion axis, from where its keys hold it (a
    grip's solved curl), and falls back onto the beat (core.perform.tap); the little finger leads the index by `roll`
    seconds per finger. Keyed every frame from the first lift to `to` (LINEAR), the hand's other keys kept."""
    from ...core import bonemap
    from .pose import _world_head, palm_normal
    where = f"perform.{name}.drum"
    side = d.get("hand", "R")
    if side not in ("L", "R"):
        raise BuildError(f"{where}: hand = \"L\" or \"R\", not {side!r}")
    fingers = list(d.get("fingers", DRUM_FINGERS))
    bad = sorted(set(fingers) - set(DRUM_FINGERS))
    if bad:
        raise BuildError(f"{where}: fingers {bad}: unknown (have {list(DRUM_FINGERS)})")
    fingers = [f for f in DRUM_FINGERS if f in fingers]
    beats, acc = _beat_marks(ctx, d, where)
    lo, hi = float(d.get("from", ts[0])), float(d.get("to", ts[-1]))
    keep = [i for i, b in enumerate(beats) if lo <= b <= hi]
    if not keep:
        ctx.log("WARNING", f"{where}: no beat between {lo} and {hi} s: nothing is drummed")
        return {}
    beats, acc = [beats[i] for i in keep], (None if acc is None else [acc[i] for i in keep])
    lift, deg, roll = float(d.get("lift", 0.16)), float(d.get("deg", 25.0)), float(d.get("roll", 0.02))
    lead = lift + roll * (len(fingers) - 1)
    sel = np.where((ts >= beats[0] - lead - 0.05) & (ts <= max(hi, beats[-1]) + 0.05))[0]
    fr, tsel = [frames[i] for i in sel], ts[sel]
    arm = m.arm
    smap = S.semantic_map(arm)
    palm = palm_normal(arm, smap, side)
    for k, f in enumerate(fingers):
        bones = [smap[f"{s}.{side}"] for s in bonemap.FINGERS[f][:3] if f"{s}.{side}" in smap]
        if len(bones) < 2:
            continue
        axis = (_world_head(arm, bones[1]) - _world_head(arm, bones[0])).normalized().cross(palm).normalized()
        e = PF.tap(tsel, [b - roll * (len(fingers) - 1 - k) for b in beats], lift, acc)
        for j, b in enumerate(bones[:2]):
            B = K.rest_rot(arm, b)
            path = f'pose.bones["{b}"].rotation_quaternion'
            fcs = [ctx.sc.curve(arm, path, c, fr) for c in range(4)]
            rest = tuple(arm.pose.bones[b].rotation_quaternion)
            share = 1.0 if j == 0 else DRUM_MID
            quats = []
            for i, fno in enumerate(fr):
                base = Quaternion([fcs[c][i] if fcs[c] is not None else rest[c] for c in range(4)]).normalized()
                ext = (B.inverted() @ Quaternion(axis, -math.radians(deg * share * float(e[i]))).to_matrix()
                       @ B).to_quaternion()
                quats.append(tuple(ext @ base))
            K.key_bone_quats(arm, b, fr, quats, interp="LINEAR", replace=False)
    return {"hand": side, "fingers": fingers, "taps": len(beats), "deg": deg,
            "frames": [int(fr[0]), int(fr[-1])]}


MOUTH_EASE = 0.08                                         # s: a move's hold on the mouth comes in and goes over this


def _mouth_windows(spans, name):
    """[(t0, t1)] of `mouth = [[t0, t1], ...]`: the clip seconds where a move has the mouth (the moves stage writes them
    for a yawn, a chomp, a brush): the lip sync gives way there to the expressions on its vowels."""
    if not spans:
        return []
    if not isinstance(spans, list) or not all(isinstance(s, (list, tuple)) and len(s) == 2 for s in spans):
        raise BuildError(f"perform.{name}.mouth: [[t0, t1], ...] (clip seconds)")
    return [(float(a), float(b)) for a, b in spans]


def _mouth_blend(ctx, m, spec, mn, pts, windows, ts, frames):
    """(frames, values) of the vowel morph `mn`: its lip sync keys `pts` [(t, v)], giving way inside `windows` (eased
    over MOUTH_EASE) to what the member's expressions key on the same morph there (eased between their keys)."""
    w = np.zeros(len(ts))
    for a, b in windows:
        w = np.maximum(w, PF.smooth((ts - (a - MOUTH_EASE)) / MOUTH_EASE) * (1.0 - PF.smooth((ts - b) / MOUTH_EASE)))
    lt, lv = zip(*sorted(pts))
    lip = np.interp(ts, lt, lv, left=0.0, right=0.0)
    keys = sorted(k for ex in spec.get("expressions", []) if _morph(m, ex["morph"]) == mn for k in ex["keys"])
    own = PF.eased_keys(ts, keys) if keys else np.zeros(len(ts))
    return list(frames), list(lip * (1.0 - w) + own * w)


def _squash(ctx, name, m, sq, ts, frames):
    """squash: the whole body squashes and stretches on hits (mkmmd.core.perform.squash), keeping its volume: the cast
    root's scale keyed on every frame (LINEAR), its height by the curve and its width and depth by 1 / its square root,
    about the root's origin, which is where she stands (her feet's floor). The hits are `hits` (clip seconds) or a
    `lane` of the [audio] hits file (`min_db`, `every`), inside `from` .. `to`."""
    where = f"perform.{name}.squash"
    if not isinstance(sq, dict):
        raise BuildError(f"{where}: a table {{lane | hits, depth, stretch, attack, rebound, min_db, every, from, to}}")
    if ("lane" in sq) == ("hits" in sq):
        raise BuildError(f"{where}: give `lane` (a lane of the [audio] hits file) or `hits` (clip seconds), one of them")
    if "lane" in sq:
        hits_file = (ctx.data.get("audio") or {}).get("hits")
        if not hits_file:
            raise BuildError(f"{where}: `lane` reads the [audio] hits file (write it with `mk timeline hits`)")
        try:
            c = LN.choice(sq, where)
            hits = LN.pick(LN.load(ctx.path(hits_file)), c["lane"], c["min_db"], c["every"], c["t0"], c["t1"])
        except LN.LaneError as e:
            raise BuildError(f"{where}: {e}") from None
    else:
        hs = sq["hits"]
        if not isinstance(hs, list) or not all(isinstance(h, (int, float)) and not isinstance(h, bool) for h in hs):
            raise BuildError(f"{where}: hits is a list of clip seconds")
        lo, hi = float(sq.get("from", -math.inf)), float(sq.get("to", math.inf))
        hits = sorted(float(h) for h in hs if lo <= float(h) < hi)
    if not hits:
        raise BuildError(f"{where}: no hit to squash on (lane, from, to, min_db)")
    try:
        s = PF.squash(ts, hits, **{k: float(sq.get(k, v)) for k, v in PF.SQUASH.items()})
    except ValueError as e:
        raise BuildError(f"{where}: {e}") from None
    base, w = tuple(m.root.scale), 1.0 / np.sqrt(s)
    for i, f in enumerate((w, w, s)):
        K.key_prop(m.root, "scale", frames, base[i] * f, index=i, interp="LINEAR")
    return {"hits": len(hits), "squash": round(float(1.0 - s.min()), 3), "stretch": round(float(s.max() - 1.0), 3)}


def run(ctx):
    ctx.check_tables("perform")
    out = {}
    frames = ctx.frames
    ts = np.array([ctx.time(f) for f in frames])
    for name, m in ctx.cast.items():
        spec = ctx.section("perform", name)
        if not spec:
            if name in ctx.section("perform"):
                ctx.log("WARNING", f"perform.{name}: the table is empty, so nothing is performed (give it keys, or remove it)")
            continue
        arm = m.arm
        smap = S.semantic_map(arm)
        base = m.base.get("spine") or {}
        body = spec.get("body", True)                 # false: the face alone, the spine and head left to a motion
        if not isinstance(body, bool):
            raise BuildError(f"perform.{name}.body: true or false (false: the face alone, the body left to its motion)")
        mar = spec.get("marionette")              # a marionette of tails alone (no control, no `from`) keys none of her
        tails = not body and isinstance(mar, dict) and "from" not in mar        # body: it only ties threads to her
        moving = [] if body else sorted(set(spec) - FACE - ({"marionette"} if tails else set()))
        if moving:
            raise BuildError(f"perform.{name}: body = false leaves the spine, head and eyes to the member's motion: drop "
                             f"{', '.join(moving)} (the face's keys stay: {', '.join(sorted(FACE - {'body'}))})")
        plan, turn_info = _turn(ctx, name, m, spec, ts, frames)  # the root turns before the gaze is sampled
        wplan, walk_info = _walk(ctx, name, m, spec, ts, frames, plan)    # and walks, hops and tumbles
        mp = MAR.prepare(ctx, name, m, ts, frames) if body or tails else None   # on threads: the cross keyed before the gaze
        lat, back, up = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))     # armature axes (faces -Y)
        fwd = -back
        # ---- targets: idle look + gaze events (eye height, 3 m ahead by default)
        events = sorted(spec.get("gaze", []), key=lambda ev: ev["t"])
        glances = sorted(spec.get("glance", []), key=lambda g: g["t"])
        refs = [spec.get("look")] + [ev["at"] for ev in events] + [g["at"] for g in glances]
        idle_ahead = refs[0] is None
        refs = [r if r is not None else [0, 0, 0] for r in refs]
        E, T = _sample_pass(ctx, m, refs, frames)          # float32 [F, 3], [R, F, 3]
        if idle_ahead:
            T[0] = E + np.array(fwd * 3.0, np.float32)
        gz = PF.GazeEvents([(ev["t"], ev["t"] + ev.get("hold", 1.0), ev["t"] + ev.get("hold", 1.0) + ev.get("back", 0.4),
                             i + 1, ev.get("rise", 0.3)) for i, ev in enumerate(events)])
        W = gz.weights(ts) if events else np.zeros((0, len(ts)))
        W_eye = gz.weights(ts + 0.07) if events else W           # the eyes lead the head
        gl = [(g["t"], g.get("dur", 0.8), g.get("rise", 0.12), g.get("fall", 0.25)) for g in glances]
        G = PF.glance_weights(ts, gl) if gl else np.zeros((0, len(ts)))
        G_eye = PF.glance_weights(ts + 0.05, gl) if gl else G    # the eyes lead
        Tn = T.astype(float)                                     # (targets, F, 3)
        En = E.astype(float)
        Dirs = Tn - En[None]                                     # unit directions from the eyes: targets at any
        Dirs /= np.maximum(EX.norm(Dirs, axis=2)[..., None], 1e-9)   # distance blend evenly

        def blend(Wm, Wg=None):
            d = Dirs[0] * (1.0 - Wm.sum(0))[:, None]
            for i in range(Wm.shape[0]):
                d = d + Dirs[i + 1] * Wm[i][:, None]
            if Wg is not None and Wg.shape[0]:                   # a glance takes the eyes where no gaze event has them
                free = 1.0 - Wm.sum(0)
                for j in range(Wg.shape[0]):
                    w = (Wg[j] * free)[:, None]
                    d = d * (1.0 - w) + Dirs[len(events) + 1 + j] * w
            d /= np.maximum(EX.norm(d, axis=1)[:, None], 1e-9)
            return En + d                                        # a point 1 m along the blended direction

        look_eye = PF.lowpass(blend(W_eye, G_eye), 1.5)
        look_head = PF.lowpass(blend(W), 3.0) + PF.drift(len(ts), seed=zlib.crc32(name.encode()) % 1000) * 0.3
        own = plan["own"] if plan is not None else np.zeros(len(ts))     # a spin has the head: it spots, then whips round
        if own.any():
            look_head, look_eye = _spun(look_head, En, plan["look"], own), _spun(look_eye, En, plan["eye"], own)
        w_away = W.sum(0) if len(W) else np.zeros(len(ts))
        lift = np.zeros(len(ts))                                  # degrees the head lifts during glances
        if glances:
            lift = PF.lowpass((G * np.array([g.get("pitch", 2.75) for g in glances])[:, None]).sum(0)[:, None], 3.0)[:, 0]
        # ---- body life
        br = spec.get("breath", {})
        sw = spec.get("sway", {})
        nd = spec.get("nod", {})
        breath = PF.breathing(ts, br.get("per_min", 16.5), br.get("deg", 0.6))
        sway = PF.sway(ts, sw.get("period", 2.5), sw.get("deg", 0.37))
        nod = math.radians(nd.get("deg", 0.48)) * np.sin(2 * math.pi * ts / nd.get("period", 2.3)) * (1 - w_away)
        bob = np.zeros(len(ts))
        for b, where in _beat_tables(spec, "bob", name):
            beats, accent = _beat_marks(ctx, b, where)
            bob = bob + _window(ts, b) * PF.beat_bob(ts, beats, b.get("deg", 1.5), accent=accent)
        startle = PF.startles(ts, spec.get("startle", []))
        lean_x = np.radians(PF.eased_keys(ts, spec.get("lean", [])))
        turn_x = np.radians(PF.eased_keys(ts, spec.get("turn", [])))
        if plan is not None:
            turn_x = turn_x + plan["chest"]                        # the chest leads a step_turn or a spin
        tilt_x = np.radians(PF.eased_keys(ts, spec.get("tilt", [])))
        head_tilt_x = np.radians(PF.eased_keys(ts, spec.get("head_tilt", [])))
        head_pitch_x = np.radians(PF.eased_keys(ts, spec.get("head_nod", [])))
        head_yaw_x = np.radians(PF.eased_keys(ts, spec.get("head_turn", [])))
        if wplan is not None and "chest" in wplan:               # a walk: the chest against the pelvis
            turn_x, tilt_x = turn_x + wplan["chest"]["turn"], tilt_x + wplan["chest"]["tilt"]
        gv = _groove(ctx, name, m, spec, ts) if body else None   # the weight from foot to foot: the chest leans back
        if gv is not None:                                       # over the hips, the head rights itself and nods late
            tilt_x, turn_x, lean_x = tilt_x + gv["tilt"], turn_x + gv["turn"], lean_x + gv["lean"]
            head_tilt_x, head_pitch_x = head_tilt_x + gv["head_tilt"], head_pitch_x + gv["nod"]
        for key, table, win in [(k, r, w) for k in ("rock", "head_rock") for r, w in _rocks(spec, k, name)]:
            swing = PF.rock(ts, table.get("period", 4.0), table.get("deg", 0.0), table.get("phase", 0.0)) * win(ts)
            axis = table.get("axis", "side")
            if axis not in ("side", "front", "turn"):
                raise BuildError(f"perform.{name}.{key}: axis = \"side\", \"front\" or \"turn\", not {axis!r}")
            if key == "rock":
                if axis == "side":
                    tilt_x = tilt_x + swing
                elif axis == "front":
                    lean_x = lean_x + swing
                else:
                    turn_x = turn_x + swing
            elif axis == "side":
                head_tilt_x = head_tilt_x + swing
            elif axis == "front":
                head_pitch_x = head_pitch_x + swing
            else:
                head_yaw_x = head_yaw_x + swing
        if mp is not None:                                       # a marionette: moved from outside, late and loose
            mb = mp["body"]
            lean_x, tilt_x, turn_x = lean_x + mb["lean"], tilt_x + mb["tilt"], turn_x + mb["turn"]
            head_tilt_x, head_pitch_x = head_tilt_x + mb["head_tilt"], head_pitch_x + mb["head_nod"]
            head_yaw_x = head_yaw_x + mb["head_turn"]
        k_head = float(spec.get("head_share", 0.7))
        k_neck = float(spec.get("neck_share", 0.35))
        head_limits = spec.get("head_limits")
        eye_max = math.radians(float(spec.get("eye_max", 24)))
        settle = PF.smooth((frames - ctx.start) / max(ctx.settle, 1))
        has2 = "upper_body2" in smap
        F, f32 = len(frames), np.float32
        unit = np.tile(np.array([1.0, 0.0, 0.0, 0.0], f32), (F, 1))  # Quaternion()
        lat3, back3, up3, fwd3 = (np.array(v, f32) for v in (lat, back, up, fwd))

        def aa(axis, angle):                               # Quaternion(axis, angle) on every frame
            return xf.axis_angle_quat(np.broadcast_to(axis, (F, 3)), np.asarray(angle, float))

        def mul(*qs):                                      # q1 @ q2 @ ... (left to right)
            out = qs[0]
            for q in qs[1:]:
                out = xf.quat_mul(out, q)
            return out

        def toward(b, t):                                  # Quaternion().slerp(b, t)
            return xf.quat_slerp(unit, np.broadcast_to(np.asarray(b, f32), (F, 4)), np.asarray(t, float))

        s = np.asarray(settle, float)
        q1b = toward(base.get("upper_body", Quaternion()), s)
        q2b = toward(base.get("upper_body2", Quaternion()), s) if has2 else unit
        q3b = toward(base.get("neck", Quaternion()), s)
        q4b = toward(base.get("head", Quaternion()), s)
        q1 = mul(aa(up3, turn_x), aa(back3, tilt_x), aa(lat3, lean_x - startle), aa(up3, sway), q1b)
        q2 = mul(aa(lat3, breath), q2b)
        if not has2:                                       # breathing goes to the only chest bone
            q1, q2 = mul(q1, q2), unit
        D2 = mul(q1, q2)
        Dn_base = mul(D2, q3b)
        Dh_base = mul(Dn_base, q4b)
        eye32 = En.astype(f32)
        look = xf.normalized(np.asarray(look_head, float).astype(f32) - eye32)
        share = k_head + (1.0 - k_head) * np.asarray(own, float)   # a spin turns the head all the way to its spot
        ahead = xf.quat_vec(Dh_base, np.broadcast_to(fwd3, (F, 3)))
        aim_f = xf.normalized(ahead).astype(float)
        aim_u = xf.normalized(xf.quat_vec(Dh_base, np.broadcast_to(up3, (F, 3)))).astype(float)
        target = look.copy()
        look64 = look.astype(float)
        for i in np.flatnonzero(PF.look_may_clamp(aim_f, aim_u, look64, share, head_limits)):   # the head's range: the
            i = int(i)                                     # frames it may bite, each by core.perform's own rule
            aim = PF.clamp_look(tuple(aim_f[i]), tuple(aim_u[i]), tuple(look64[i]), float(share[i]), head_limits)
            if aim is not None:
                target[i] = np.asarray(aim, f32)
        R_full = xf.rotation_difference(ahead, target)
        pitch = aa(lat3, nod + bob + head_pitch_x - np.radians(lift))
        Dn = mul(toward(R_full, share * k_neck), Dn_base)
        Dh = mul(aa(up3, head_yaw_x), aa(back3, head_tilt_x), pitch, toward(R_full, share), Dh_base)
        R_eye = xf.rotation_difference(xf.quat_vec(Dh, np.broadcast_to(fwd3, (F, 3))),
                                       xf.normalized(np.asarray(look_eye, float).astype(f32) - eye32))
        ang = xf.quat_angle(R_eye).astype(float)            # R_eye.angle
        over = ang > eye_max
        if over.any():
            R_eye[over] = toward(R_eye, np.where(over, eye_max / np.where(over, ang, 1.0), 0.0))[over]
        qs = {"upper_body": q1, "upper_body2": q2, "neck": mul(xf.quat_inverted(D2), Dn),
              "head": mul(xf.quat_inverted(Dn), Dh), "eye": mul(xf.quat_inverted(Dh), mul(R_eye, Dh))}
        keys = {k: qs[k] for k in SPINE + ("eye",) if k in smap or k == "eye"}
        for k, q in (keys.items() if body else ()):
            bones = [smap[f"eye.{s}"] for s in ("L", "R") if f"eye.{s}" in smap] if k == "eye" else [smap[k]]
            Mq = xf.quat_to_mat3(q)                        # q.to_matrix()
            for b in bones:
                R = np.array(arm.data.bones[b].matrix_local.to_3x3().normalized(), f32)   # armature-space rest rotation
                Ri = np.array(Matrix(R.tolist()).inverted(), f32)
                loc = xf.to_quaternion(_xf32.matmul(_xf32.matmul(Ri, Mq), R)).astype(float)   # 3x3 products
                K.key_bone_quats(arm, b, frames, loc, interp="LINEAR")
        info = {"gaze_events": len(events), "glances": len(glances), "frames": len(frames), **turn_info, **walk_info}
        if body:
            info.update(_body(ctx, name, m, spec, ts, frames, settle, plan, wplan, gv, mp["body"] if mp else None))
        info["body"] = body
        # ---- face: blinks + lids
        bl = spec.get("blink", {})
        blink_m = _morph(m, "blink")
        dur = float(bl.get("dur", PF.BLINK_S))
        blinks = PF.blink_schedule(ts[0], ts[-1], bl.get("per_min", 15.0), seed=bl.get("seed", 0), dur=dur,
                                   extra=[tuple(x) for x in bl.get("extra", [])] +
                                   [(ev["t"] + 0.03, dur) for ev in events if ev.get("blink", True)] +
                                   [(g["t"] + 0.02, dur) for g in glances if g.get("blink", True)])
        try:
            floor = PF.lids_floor(ts, spec.get("lids", 0.0))
        except ValueError as e:
            raise BuildError(f"perform.{name}.lids: {e}") from None
        lids = floor * (1 - w_away) * (1 - np.minimum(G.sum(0), 1.0))
        vals = np.maximum(PF.blink_curve(ts, blinks), lids * settle)
        info["blinks"] = len(blinks)
        holders = S.morph_holders(m.arm)                  # the meshes, or the bound sliders' placeholder
        n_blink = K.key_morph(holders, blink_m, frames, vals, interp="LINEAR")
        info["blink_morph"] = blink_m if n_blink else None
        if not n_blink:
            ctx.log(f"perform {name}: no blink morph ({blink_m}) on the model")
        # ---- expressions
        for ex in spec.get("expressions", []):
            mn = _morph(m, ex["morph"])
            pts = sorted(ex["keys"])
            n = K.key_morph(holders, mn, [ctx.frame(t) for t, _ in pts], [v for _, v in pts])
            if not n:
                raise BuildError(f"perform.{name}: morph {ex['morph']!r} ({mn}) is not on the model")
        # ---- lip sync
        if spec.get("sing"):
            sg = spec["sing"]
            tl = ctx.timeline(sg, f"perform.{name}.sing")
            try:
                decl = LS.steps_of(sg.get("steps"))
                wins = None if decl is None else LS.step_windows(
                    decl, [w for w in STP.normalize(ctx.data.get("stepped", []), list(ctx.cast), ctx.fps, ctx.frame0,
                                                    ctx.end) if name in w["cast"]], ctx.fps, ctx.frame0)
                kf = LS.keyframes(tl, lines=sg.get("lines"), words=sg.get("words"), mouth=sg.get("mouth", 0.8),
                                  fps=ctx.fps, voice=sg.get("voice", "en-gb"), offset=sg.get("lead", -0.03),
                                  hold=LS.hold_of(sg.get("hold")), steps=wins, frame0=ctx.frame0,
                                  ends=sg.get("ends"), open_=LS.open_of(sg.get("open")))
            except ValueError as e:
                raise BuildError(f"perform.{name}.sing: {e}") from None
            done = []
            windows = _mouth_windows(spec.get("mouth"), name)
            for v, pts in kf.items():
                mn = _morph(m, v)
                if pts and windows:                       # a move has the mouth there (a yawn, a bite): it wins
                    fr, vals = _mouth_blend(ctx, m, spec, mn, pts, windows, ts, frames)
                    if K.key_morph(holders, mn, fr, vals, interp="LINEAR"):
                        done.append(mn)
                elif pts and K.key_morph(holders, mn, [ctx.frame(t) for t, _ in pts], [x for _, x in pts]):
                    done.append(mn)
            info["sing_morphs"] = len(done)
            info["sing_keys"] = sum(len(p) for p in kf.values())
        # ---- twitches (quick flicks of ears, tails...): bone-local rotations about an armature-space axis
        fams = None                                        # each bone's family, classified once a member
        for tw in spec.get("twitch", []):
            if tw.get("family"):
                if fams is None:
                    fams = {pb.name: FAM.classify(pb.name) for pb in arm.pose.bones}   # classify(name, name_j): the
                    fams.update({pb.name: FAM.classify(pb.name, S.name_j(pb)) for pb in arm.pose.bones  # Japanese name
                                 if fams[pb.name] == "other"})                                         # only after it
                bones = [pb.name for pb in arm.pose.bones if fams[pb.name] == tw["family"]
                         and (pb.parent is None or fams[pb.parent.name] != tw["family"])]
            else:
                bones = [S.resolve_bone(arm, b) for b in tw["bones"]]
            t0, dur, deg = float(tw["t"]), float(tw.get("dur", 0.22)), float(tw.get("deg", 14))
            axis = Vector(tw.get("axis", (1, 0, 0))).normalized()
            hold = float(tw.get("hold", 0.0))
            if hold > 0.0:                                 # held: out a tenth past, settled, held, home past rest
                fr = [ctx.frame(t0 - 0.02), ctx.frame(t0 + dur * 0.25), ctx.frame(t0 + dur * 0.4),
                      ctx.frame(t0 + dur * 0.4 + hold), ctx.frame(t0 + hold + dur * 0.8), ctx.frame(t0 + hold + dur)]
                amp = [0.0, 1.1, 1.0, 1.0, -0.15, 0.0]
            else:
                fr = [ctx.frame(t0 - 0.02), ctx.frame(t0 + dur * 0.25), ctx.frame(t0 + dur * 0.55), ctx.frame(t0 + dur)]
                amp = [0.0, 1.0, -0.25, 0.0]
            for b in bones:
                R = arm.data.bones[b].matrix_local.to_3x3().normalized()
                ax_l = (R.inverted() @ axis).normalized()
                K.key_bone_quats(arm, b, fr, [tuple(Quaternion(ax_l, math.radians(deg) * a)) for a in amp],
                                 interp="BEZIER", replace=False)
                m.twitched.add(b)                          # the sim keeps the flick on a bone it simulates
        if spec.get("strum"):
            info["strum"] = _strum(ctx, name, m, spec["strum"])
        if spec.get("drum"):
            info["drum"] = _drum(ctx, name, m, spec["drum"], ts, frames)
        if spec.get("sticks"):                                   # a drummer: the hands' goals and the kick foot
            from . import sticks as STICKS
            info["sticks"] = STICKS.play(ctx, name, m, spec["sticks"])
        if spec.get("squash"):
            info["squash"] = _squash(ctx, name, m, spec["squash"], ts, frames)
        if mp is not None:                                       # after the strum: the guitar, a cut hand, the hand bar
            info["marionette"] = dict(mp["body"]["report"], **MAR.hands(ctx, name, m, mp, ts, frames))
        out[name] = info
        ctx.log("perform", name, json.dumps(info, ensure_ascii=False))
    return out
