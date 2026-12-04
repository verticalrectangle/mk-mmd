"""sticks: a drummer plays a drum kit prop hit for hit (docs/design.md: Perform, Sticks; the maths is
mkmmd/core/sticks.py). `[perform.<cast>] sticks = {prop, hits, from, to, loop, hold, ...}` (or a list of such tables
sharing the first's prop, hits and numbers, each with its own window): both hands grip the kit's sticks
(`[pose.<cast>.hands.<side>] grip = "<kit>:stick_L"` / `"<kit>:stick_R"`), each stick is bound to its fist where the
pose's grip holds it, and the hands' IK goals are keyed every frame (LINEAR; a `[[stepped]]` window with `on` = the hit
times then draws each hit ON its frame) so the tip of each stick is ON its drum's struck point (the card's `use.anchor`
`snare`, `hat`, `cymbal`) at each hit, lifted before it and coming off after it; the kick's hits lift and drop the
foot on its pedal (the leg IK bone, on top of the pose's offset), and the other foot comes up with the hat's pedal
while the card's `open` windows hold the hat open."""
import math

import numpy as np

from ...core import exact as EX
from ...core import sticks as ST
from ...scn import Request, current, xf
from ...scn.xf import Matrix, Quaternion, Vector
from .. import keys as K
from .. import scene as S
from . import BuildError
from .pose import attach_to_bone


def _goal_rest(tgt, f1):
    sc = current()
    if sc.keys(tgt, "location", 0) is None:
        return np.array(tgt.location), np.array(tgt.rotation_quaternion.to_matrix())
    loc = np.array([sc.curve(tgt, "location", i, [f1])[0] for i in range(3)])
    q = Quaternion([sc.curve(tgt, "rotation_quaternion", i, [f1])[0] for i in range(4)])
    return loc, np.array(q.to_matrix())


def _bind(ctx, m, smap, side, obj, axis_local, length, prop, f1, inset, aim):
    """Put a stick through the fist that holds it on the settled frame and bone-parent it to the hand: its grip (the
    object's origin) inside the curl of the fingers, `inset` m from the middle of the line between the fingers' base
    and middle knuckles toward their curled ends (a finger's half-thickness and the stick's radius: the fingers close
    round it instead of through it), its axis out between thumb and index (from straight across the curled fingers,
    the little finger's side to the index's, turned `aim` degrees toward the fingers' way along the hand: a drummer's
    grip). Returns (grip, tip) in the kit's frame then: the stick's rest that the hand's goal path turns."""
    fingers = [f for f in ("index", "middle", "ring", "little") if f"{f}1.{side}" in smap and f"{f}2.{side}" in smap]
    if len(fingers) < 2 or "index" not in fingers:
        raise BuildError(f"the {side} hand has no finger joints to hold a stick (index1, index2 and another finger)")
    req = Request().world(m.arm).world(prop.root).bones(m.arm, None, head=True, matrix=True)
    got = ctx.sc.sample(req, [int(f1)])                  # the settled frame; the scene left where it was
    W = Matrix(got.matrix_world(m.arm)[0].tolist())
    bs = got.bones(m.arm)

    def head(sem):
        return np.array(W @ Vector(bs.head[0, bs.index(smap[sem])].tolist()))

    c1 = np.mean([head(f"{f}1.{side}") for f in fingers], axis=0)
    c2 = np.mean([head(f"{f}2.{side}") for f in fingers], axis=0)
    grip = 0.5 * (c1 + c2)
    across = head(f"index2.{side}") - head(f"{fingers[-1]}2.{side}")
    across = across / max(float(EX.norm(across)), 1e-9)
    way = c1 - head(f"wrist.{side}")                     # along the hand, square to `across`
    way = way - float(EX.dot(way, across)) * across
    way = way / max(float(EX.norm(way)), 1e-9)
    axis = math.cos(math.radians(aim)) * across + math.sin(math.radians(aim)) * way
    ends = [f for f in fingers if f"{f}3.{side}" in smap]
    if inset and ends:                  # toward the curled ends, square to the stick and to the first phalanges
        along = (c2 - c1) / max(float(EX.norm(c2 - c1)), 1e-9)
        v = np.mean([head(f"{f}3.{side}") for f in ends], axis=0) - grip
        v = v - float(EX.dot(v, axis)) * axis
        v = v - float(EX.dot(v, along)) * along
        if float(EX.norm(v)) > 1e-6:
            grip = grip + float(inset) * v / float(EX.norm(v))
    a_l = np.asarray(axis_local, float) / max(float(EX.norm(axis_local)), 1e-9)
    turn = Vector(tuple(a_l)).rotation_difference(Vector(tuple(axis))).to_matrix()
    M = Matrix.Translation(Vector(tuple(grip))) @ turn.to_4x4()
    hand = W @ Matrix(bs.matrix[0, bs.index(smap[f"wrist.{side}"])].tolist())
    kit_inv = Matrix(got.matrix_world(prop.root)[0].tolist()).inverted()
    g_k = np.array(kit_inv @ Vector(tuple(grip)))
    t_k = np.array(kit_inv @ Vector(tuple(grip + length * axis)))
    attach_to_bone(obj, m.arm, smap[f"wrist.{side}"], hand.inverted() @ M)
    return g_k, t_k


def _held(ctx, name, fr):
    """For each frame of `fr`, the index in `fr` of the frame whose pose it shows on the member's [[stepped]] windows
    (mkmmd.core.stepped.held: the last step at or before it; itself outside the windows)."""
    from ...core import stepped as STP
    try:
        wins = [w for w in STP.normalize(ctx.data.get("stepped", []), list(ctx.cast), ctx.fps, ctx.frame0, ctx.end)
                if name in w["cast"]] if ctx.data.get("stepped") else []
    except STP.StepError as e:
        raise BuildError(str(e)) from None
    first = int(fr[0])
    out = np.arange(len(fr))
    for w in wins:                      # STP.held over the window's frames: the last step at or before each
        sel = np.flatnonzero((fr >= w["from"]) & (fr < w["to"]))
        steps = np.sort(np.asarray(w["steps"]))
        out[sel] = np.maximum(first, steps[np.searchsorted(steps, fr[sel], "right") - 1]) - first
    return out


TRUE_PASSES = 10        # at most this many passes of `_true_tips` (a hand short of its roll follows a move about halfway)
TRUE_OK = 0.0005        # m: a strike whose tip is this close is left as it is


def _true_tips(prop, hands, fr, times, fps, targets, passes=TRUE_PASSES):
    """Move each strike's step so the stick's tip is ON its head as the arm really holds it: the hand stops short of its
    goal's roll where the forearm's twist limit holds it (pose.py: the arm rig), and the stick is bound to the hand as
    it stood on the settled frame, so the goal path's tip can miss by centimetres. Each pass evaluates the strike
    frames still missing by more than TRUE_OK, moves that step's goal by the miss (in the kit's frame) and keys the
    goals' locations again (moving the goal also changes how far the hand falls short of its roll, so a miss shrinks by
    about half a pass); a last pass measures (each pass one `sample` of the sticks on its strike frames). Returns
    {side: (the worst miss left (m), the largest move (m))}."""
    sc = current()
    kit = sc.world(prop.root)
    kit_r = kit.to_3x3().inverted()
    first = {h["side"]: h["locs"].copy() for h in hands}
    miss = {(h["side"], t): 1.0 for h in hands for t, _tg in h["strikes"]}
    req = Request()
    for h in hands:
        req.world(h["obj"])
    for k in range(passes + 1):
        moved = False
        due = []                                        # (hand, strike time, target, frame index) this pass measures
        for h in hands:
            for t, tg in h["strikes"]:
                j = int(np.argmin(np.abs(times - t)))
                if abs(times[j] - t) > 0.5 / fps:
                    miss.pop((h["side"], t), None)
                    continue
                if miss[(h["side"], t)] <= TRUE_OK and k < passes:
                    continue
                due.append((h, t, tg, j))
        if due:
            got = sc.sample(req, [int(fr[j]) for _h, _t, _tg, j in due])
            for i, (h, t, tg, j) in enumerate(due):
                err = kit @ Vector(tuple(targets[tg])) - Matrix(got.matrix_world(h["obj"])[i].tolist()) @ h["tip"]
                miss[(h["side"], t)] = float(err.length)
                if k < passes and err.length > TRUE_OK:
                    h["locs"][h["step"][j]] += np.array(kit_r @ err)
                    moved = True
        if not moved:
            break
        for h in hands:
            K.key_vec(h["tgt"], "location", fr, h["locs"][h["step"]], interp="CONSTANT", replace=False)
    sc.goto(sc.frame_current)                           # evaluated where it stands, with the keys made last
    return {h["side"]: (max([v for (s, _t), v in miss.items() if s == h["side"]], default=0.0),
                        float(np.max(np.linalg.norm(h["locs"] - first[h["side"]], axis=1)))) for h in hands}


def play(ctx, name, m, specs):
    """Key both hands' goals, the kick foot and the hat's foot from the hits and the kit's card; returns the report's
    numbers."""
    specs = [specs] if isinstance(specs, dict) else list(specs)
    where = f"perform.{name}.sticks"
    if not specs or not all(isinstance(s, dict) for s in specs):
        raise BuildError(f"{where}: a table {{prop, hits, from, to, ...}} or a list of them")
    first = specs[0]
    try:
        p = ST.params(first)
        for sp in specs[1:]:
            ST.params(sp)
        wins = ST.windows(specs)
        src = first.get("hits")
        hits = ST.read_hits(ctx.path(src) if isinstance(src, str) else src)
    except (ST.SticksError, OSError, ValueError, KeyError) as e:
        raise BuildError(f"{where}: {e}") from None
    prop = ctx.props.get(first.get("prop"))
    if prop is None:
        raise BuildError(f"{where}: give `prop` = the name of the drum kit (props: {sorted(ctx.props)})")
    hits = [(ctx.time(round(ctx.frame(t))), lane) for t, lane in ST.looped(hits, first.get("loop"))]   # ON a frame
    holds = [(float(a), float(b)) for a, b in first.get("hold", [])]
    plan = ST.assign(hits, wins, float(p["fill"]))
    names = dict(ST.GRIPS, **(first.get("grips") or {}))
    tnames = dict({k: k for k in ("snare", "hat", "hat_open", "cymbal")}, **(first.get("targets") or {}))
    targets = {}
    for tg, anchor in tnames.items():
        try:
            targets[tg] = list(prop.use("anchor", anchor)["point"])
        except BuildError:
            if any(s[1] == tg for side in ("L", "R") for s in plan[side]):
                raise BuildError(f"{where}: the kit {prop.name!r} has no use.anchor {anchor!r} to strike ({tg})") from None
    f1 = ctx.start + ctx.settle
    a0 = min(a for a, _b in wins) - 0.8
    b0 = max(b for _a, b in wins) + 0.8
    fr = np.arange(max(f1 + 1, math.floor(ctx.frame(a0))), min(ctx.end, math.ceil(ctx.frame(b0))) + 1)
    times = np.array([ctx.time(f) for f in fr])
    smap = S.semantic_map(m.arm)
    out = {"hits": len(hits), "dropped": len(plan["dropped"]), "frames": [int(fr[0]), int(fr[-1])] if len(fr) else []}
    hands = []
    for side in ("L", "R"):
        if side not in m.ik:
            raise BuildError(f"{where}: the {side} hand needs `[pose.{name}.hands.{side}]` (`at` before her, a "
                             f"curled hand: the stick is put through its fingers)")
        tgt = m.ik[side][0]
        if tgt.parent is not prop.root:
            raise BuildError(f"{where}: the {side} hand's goal must ride the kit {prop.name!r} (seat her on it: "
                             f"`sit = \"{prop.name}:seat\"`)")
        try:
            g = prop.use("grip", names[side])
        except BuildError:
            raise BuildError(f"{where}: the kit {prop.name!r} has no use.grip {names[side]!r} (a stick)") from None
        if "tip" not in g or "object" not in g:
            raise BuildError(f"{where}: the kit's grip {names[side]!r} needs `tip` and `object` (the stick)")
        obj = ctx.sc.objects.get(g["object"])
        if obj is None:
            raise BuildError(f"{where}: no stick object {g['object']!r}")
        axis_w = ctx.sc.world(prop.root).to_3x3() @ Vector(tuple(np.subtract(g["tip"], g["center"])))
        length = float(axis_w.length)
        axis_local = ctx.sc.world(obj).to_3x3().normalized().inverted() @ axis_w.normalized()
        try:
            grip, tip = _bind(ctx, m, smap, side, obj, tuple(axis_local), length, prop, f1, float(p["inset"]),
                              float(p["aim"]))
        except BuildError as e:
            raise BuildError(f"{where}: {e}") from None
        loc0, R0 = _goal_rest(tgt, f1)
        strikes = plan[side]
        locs, rots, _tips = ST.goal_path(times, strikes, holds, wins, grip, tip, loc0, R0, targets, p, plan["fills"])
        quats = K.continuous(xf.to_quaternion(np.asarray(rots, np.float32)).astype(float))   # Matrix.to_quaternion()
        q0 = np.array(Matrix(R0.tolist()).to_quaternion())
        if len(quats) and float(EX.dot(quats[0], q0)) < 0:
            quats = -quats
        if len(fr):                     # the goals ride the kit, outside her root: the stepped stage cannot hold them,
            step = _held(ctx, name, fr)  # so they are keyed on her steps here (CONSTANT: each frame its step's pose)
            K.key_vec(tgt, "location", fr, locs[step], interp="CONSTANT", replace=False)
            K.key_vec(tgt, "rotation_quaternion", fr, quats[step], interp="CONSTANT", replace=False)
            hands.append({"side": side, "tgt": tgt, "obj": obj, "tip": Vector(tuple(np.asarray(axis_local) * length)),
                          "locs": locs, "step": step, "strikes": strikes})
        on = [j for j, x in enumerate(times) if any(abs(x - s[0]) < 0.5 / ctx.fps for s in strikes)]
        out[side] = {"strikes": len(strikes), "targets": sorted({s[1] for s in strikes}), "on_frames": len(on)}
    for side, (miss, moved) in _true_tips(prop, hands, fr, times, ctx.fps, targets).items():
        out[side].update({"tip_miss_mm": round(miss * 1000, 1), "tip_moved_mm": round(moved * 1000, 1)})
    foot = p["foot"]
    W = ctx.sc.world(m.arm).to_3x3().normalized()
    up = np.array(W @ Vector((0.0, 0.0, 1.0)))
    ik = smap.get(f"leg_ik.{foot}")
    if plan["kick"] and ik and len(fr):
        base = np.array((m.base or {}).get("feet", {}).get(foot, (0.0, 0.0, 0.0)), float)
        lift = ST.foot_lift(times, plan["kick"], holds, float(p["kick"]), float(p["long"]))
        K.key_bone_locs(m.arm, ik, fr, [tuple(base + up * h) for h in lift], interp="LINEAR", replace=False)
        out["kick"] = {"foot": foot, "kicks": len(plan["kick"]), "lift_mm": round(float(lift.max()) * 1000, 1)}
    other = "L" if foot == "R" else "R"                 # the hat's foot: up with its pedal while the hat is open
    opens = [(float(a), float(b)) for a, b in (prop.card.get("open") or [])]
    ik = smap.get(f"leg_ik.{other}")
    if opens and ik and len(fr) and float(p["hat"]) > 0.0:
        base = np.array((m.base or {}).get("feet", {}).get(other, (0.0, 0.0, 0.0)), float)
        lift = ST.hat_lift(times, opens, float(p["hat"]))
        K.key_bone_locs(m.arm, ik, fr, [tuple(base + up * h) for h in lift], interp="LINEAR", replace=False)
        out["hat"] = {"foot": other, "opens": len(opens), "lift_mm": round(float(lift.max()) * 1000, 1)}
    return out
