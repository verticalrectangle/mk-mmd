"""marionette: a cast member on the threads of a `library:marionette` prop (docs/design.md: Marionettes;
mkmmd.core.marionette has the maths).

The perform stage calls `prepare` before it samples the gaze (so she can look up at the cross) and `hands` after the
strum: `prepare` reads her settled pose, puts the cross over her head and the leg bar in front of her and keys them,
ties the threads' ends to her bones (the `<prop>_end_<part>` empties, bone-parented where the thread meets her) and
returns her channels for perform to add to its own; `hands` turns the worn guitar with the hand bar, swings a hand whose
thread is cut on its arm, and keys the hand bar to follow the picking hand (the thread does the strumming).

The build's `marionette` stage (`run`, after `stepped`) draws the threads from where the anchors on the bars and the
ends on her are on every frame, once everything is keyed: so a stepped member's threads step with her, and the bars are
held on the same steps. Each thread's own length is its span at `from`: straight while it is pulled, sagging when she
comes closer, dangling under the cross as it falls in, parted at a cut (the piece on the cross yanked up out of sight,
the piece on her falling limp over her and off onto the floor)."""
import json
import math

import numpy as np

from ... import scn
from ...scn import Request, _xf32, xf
from ...scn.xf import Euler, Matrix, Quaternion, Vector

from ...core import armtwist as AT
from ...core import marionette as MR
from ...core import marionette_world as MW
from ...core import perform as PF
from ...core import stepped as STP
from ...core import timeline as TL
from .. import keys as K
from .. import scene as S
from . import BuildError, targets

ENDS = {"head": ("head", (0.0, 0.0, 0.175)), "back": ("upper_body2", None), "wrist_L": ("wrist.L", (0.0, 0.0, 0.02)),
        "wrist_R": ("wrist.R", (0.0, 0.0, 0.02)), "knee_L": ("knee.L", (0.0, -0.045, 0.0)),
        "knee_R": ("knee.R", (0.0, -0.045, 0.0))}       # where each thread meets her: a bone and an offset (her frame)
BACK = (0.0, 0.075, -0.045)     # the back's end: from the middle of her shoulders, behind and a little lower
SIDE = {"head": 1.0, "back": 1.0, "wrist_L": 1.0, "wrist_R": -1.0, "knee_L": 1.0, "knee_R": -1.0}


def _frame(M):
    """Her frame from the cast root's world matrix `M`: its place and turn (x her left, y behind her, z up), no scale."""
    loc, rot, _ = M.decompose()
    return Matrix.Translation(loc) @ rot.to_matrix().to_4x4(), rot


def _m(a):
    """A sampled [4, 4] float32 array as a Matrix (the same numbers)."""
    return Matrix(np.asarray(a).tolist())


def _v(a):
    return Vector(np.asarray(a).tolist())


def _places(got, obs):
    """[F, len(obs), 3] float64: where the sampled objects `obs` are on every frame."""
    return np.stack([got.matrix_world(o)[:, :3, 3] for o in obs], 1).astype(float)


def _spec(ctx, name):
    v = ctx.section("perform", name).get("marionette")
    return v if isinstance(v, dict) and v else None


def plan(ctx, name):
    """(P, prop, card numbers) of a member's marionette table; None without one."""
    spec = _spec(ctx, name)
    if spec is None:
        return None
    where = f"perform.{name}.marionette"
    beats = []
    try:
        beats = TL.beats(ctx.timeline(spec, where))[0]
    except BuildError:
        if any(isinstance(spec.get(k), dict) for k in ("rock", "tilt", "turn", "sway", "knees")):
            raise
    try:
        P = MR.normalize(spec, beats)
    except MR.MarionetteError as e:
        raise BuildError(f"perform.{name}.{e}" if str(e).startswith("marionette") else f"{where}: {e}") from None
    prop = ctx.props.get(P["prop"])
    if prop is None or "marionette" not in prop.card:
        raise BuildError(f"{where}: prop = {P['prop']!r} is no library:marionette prop (props: {sorted(ctx.props)})")
    card = prop.card["marionette"]
    if P["control"] and not P["world"].get("free"):            # on a control: the threads it has (the slot `threads`);
        P["parts"] = tuple(p for p in MR.PARTS if p in card.get("threads", MR.PARTS))   # the others never drawn
    return P, prop, card


def _no_legs(P):
    """True when the control has no knee threads: no leg bar either."""
    return not {"knee_L", "knee_R"} & set(P.get("parts", MR.PARTS))


def _key_hidden(ob, frames, hidden):
    K.set_fcurve(ob, "hide_render", 0, frames, np.asarray(hidden, float), interp="CONSTANT")


def _keyed_hidden(sc, ob, frames):
    """Where a [[key]] already hides `ob` (a project hiding a thread over a span its lens would see it cross her
    face): kept hidden. Without such keys nothing is hidden here."""
    v = sc.curve(ob, "hide_render", 0, np.asarray(frames, float))
    return v >= 0.5 if v is not None else np.zeros(len(frames), bool)


def _basis(sc, ob):
    """`ob`'s matrix_basis (its channels as a matrix) where the scene stands."""
    return _m(sc.sample(Request().basis(ob), [sc.frame_current]).matrix_basis(ob)[0])


def _key_points(cu, frames, pts, interp="LINEAR"):
    """Key every point of the curve `cu`'s first spline on `frames` from `pts` (F, n, 3), point by point and axis by
    axis, in one `sc.key_many`."""
    scn.current().key_many([(cu, f"splines[0].points[{q}].co", c, frames, pts[:, q, c], {"interp": interp})
                            for q in range(pts.shape[1]) for c in range(3)])


def _unshown(ctx, m, prop, card, frames):
    """Her threads, their cut pieces and the control hidden on every frame she is not drawn in (`[[cast]] shows`):
    another take of hers may stand where she stood. A member without `shows` is drawn everywhere: nothing changes."""
    from .marionette_free import _shown
    if not m.spec.get("shows"):
        return
    shown = _shown(ctx, m, frames)
    sc = ctx.sc
    obs = [sc.objects[v] for v in card["bars"].values()]
    obs += [o for o in (sc.objects.get(f"{prop.name}_{k}_{p}") for p in MR.PARTS for k in ("thread", "cut"))
            if o is not None]
    fl = np.asarray(frames, float)
    for ob in obs:
        v = sc.curve(ob, "hide_render", 0, fl)
        was = v >= 0.5 if v is not None else np.full(len(frames), ob.hide_render)
        _key_hidden(ob, frames, was | ~shown)


END_BONES = tuple(b for b, _ in ENDS.values()) + ("arm.L", "arm.R", "leg.L", "leg.R", "ankle.L", "ankle.R")
WORLD_BONES = ("center", "elbow.L", "elbow.R", "wrist.L", "wrist.R", "index1.L", "little1.L", "middle1.L",
               "shoulder.L", "shoulder.R", "leg_ik.L", "leg_ik.R")      # what `_prepare_world` reads of her


def _ask_settled(m, smap, req, more=()):
    """Add to `req` her root, her armature and the heads of the bones the threads are tied to (and `more`, semantic
    names: those the model has)."""
    names = [smap[b] for b in dict.fromkeys(END_BONES + tuple(more)) if b in smap]
    return req.world(m.root).world(m.arm).bones(m.arm, names, head=True)


def _her(got, arm, smap, Fi, row):
    """her(b): the head of her bone `b` (semantic name) in her frame `Fi` on the sample's row `row`."""
    Wa = _m(got.matrix_world(arm)[row])
    bs = got.bones(arm)

    def her(b):
        return Fi @ (Wa @ _v(bs.head[row, bs.index(smap[b])]))
    return her


def prepare(ctx, name, m, ts, frames):
    """Key the cross and the leg bar over her, tie the threads to her and return her channels (mkmmd.core.marionette.
    body_plan, her frame = the armature's axes) with what `hands` needs; None without a `marionette` table, and for a
    member with no control (`tails` alone: the threads are tied to her, nothing of her is keyed)."""
    got = plan(ctx, name)
    if got is None:
        return None
    P, prop, card = got
    where = f"perform.{name}.marionette"
    sc = ctx.sc
    f_s = int(ctx.start + ctx.settle)
    arm = m.arm
    smap = S.semantic_map(arm)
    _end_bones(smap, where)
    world_on = bool(P["control"] and P["world"]["on"])
    req = _ask_settled(m, smap, Request(), WORLD_BONES if world_on else ()).world(prop.root)
    walk = np.asarray(frames, np.int64) if world_on else np.zeros(0, np.int64)
    if world_on:                                                # her root's parent, and the aims' walk over `frames`
        if m.root.parent is not None:
            req.world(m.root.parent)
        _ask_aims(ctx, m, P, req, settled=True)
    got = sc.sample(req, np.r_[walk, f_s])                      # the settled pose: the last row
    r = len(walk)
    F, Frot = _frame(_m(got.matrix_world(m.root)[r]))
    Fi = F.inverted()
    her = _her(got, arm, smap, Fi, r)
    ends = _ends(smap, her)
    if not P["control"]:                                        # six tails, no control: tied on, drawn after stepped
        _tie(prop, arm, ends, F, f_s)
        return None

    a_head = Vector(card["anchors"]["head"]["point"])
    top = ends["head"][1]
    home = Vector((top.x - a_head.x, top.y - a_head.y, top.z + P["height"] - a_head.z))
    leg_home = home + Vector(card["leg_bar"]["home"])
    Wa = _m(got.matrix_world(arm)[r])
    legs = {}
    for s in ("L", "R"):
        hip, knee, ankle = (Wa @ arm.data.bones[smap[f"{b}.{s}"]].head_local for b in ("leg", "knee", "ankle"))
        toe = smap.get(f"toe.{s}") or smap.get(f"toe_ik.{s}")
        foot = (Wa @ arm.data.bones[toe].tail_local - ankle).length if toe else 0.14
        legs[s] = {"thigh": (knee - hip).length, "shin": (ankle - knee).length, "foot": max(foot, 0.08)}
    cross = MR.cross_plan(ts, P, float(card["leg_bar"]["half"]))
    if P["world"]["on"]:                                        # she lies, flies, falls: her root moves (world_plan)
        _tie(prop, arm, ends, F, f_s)
        world = _prepare_world(ctx, name, m, P, prop, card, ts, frames, cross, legs, ends, F, Frot, smap, where, got, r)
        sc.goto(sc.frame_current)                               # her new keys applied where the scene stands
        body = world
        body["report"]["home"] = [round(float(v), 3) for v in world["cross"]["pos"][0]]
        return {"P": P, "prop": prop, "card": card, "body": body, "cross": cross, "F": F, "Frot": Frot,
                "shoulders": {s: her(f"arm.{s}") for s in ("L", "R")}, "world": world}
    body = MR.body_plan(ts, P, cross, legs)
    # the bars, keyed in the prop root's frame
    bars = {k: sc.objects[v] for k, v in card["bars"].items()}
    Mp = _m(got.matrix_world(prop.root)[r])
    Ri = Mp.inverted()
    Rrot_i = Mp.to_quaternion().inverted()
    locs, rots, llocs, lrots = _bar_keys(cross, home, leg_home, F, Ri, Rrot_i, Frot)
    for ob, L, Q in ((bars["cross"], locs, rots), (bars["leg"], llocs, lrots)):
        ob.rotation_mode = "QUATERNION"
        K.key_vec(ob, "location", frames, L, interp="LINEAR")
        K.key_vec(ob, "rotation_quaternion", frames, K.continuous(Q), interp="LINEAR")
    for key, ob in bars.items():                                 # no knee threads: no leg bar
        _key_hidden(ob, frames, ~cross["shown"] | (key == "leg" and _no_legs(P)))
    _tie(prop, arm, ends, F, f_s)
    body["report"]["home"] = [round(v, 3) for v in home]
    return {"P": P, "prop": prop, "card": card, "body": body, "cross": cross, "F": F, "Frot": Frot,
            "shoulders": {s: her(f"arm.{s}") for s in ("L", "R")}}


def _end_bones(smap, where):
    """BuildError naming the bones the threads are tied to (or that place them) the model lacks."""
    missing = [b for b in END_BONES if b not in smap]
    if missing:
        raise BuildError(f"{where}: the model has no {', '.join(missing)} bone (the threads are tied there)")


def _ends(smap, her):
    """{part: (bone, point in her frame)}: where each thread meets her at the settled pose (`her`: `_her`)."""
    ends = {}
    for part, (bone, off) in ENDS.items():
        p = (her("arm.L") + her("arm.R")) / 2 + Vector(BACK) if off is None else her(bone) + Vector(off)
        ends[part] = (smap[bone], p)
    return ends


def _tie(prop, arm, ends, F, frame=None):
    """The threads' ends, tied to her bones where they meet her at the settled pose (`frame`: where she has settled;
    None: the frame the scene is on)."""
    sc = scn.current()
    frame = sc.frame_current if frame is None else frame
    for part, (bone, p) in ends.items():
        e = sc.objects[f"{prop.name}_end_{part}"]
        e.parent = arm
        e.parent_type = "BONE"
        e.parent_bone = bone
        e.matrix_parent_inverse = Matrix.Identity(4)
        sc.place(e, Matrix.Translation(F @ p), frame=frame)


# ---- in the world: she lies, floats, is flown, falls, lands (mkmmd.core.marionette_world)


def _rest_frame(m):
    """Her rest frame (the cast's `at` and `yaw`, under its parent), no scale: what `_frame` reads before her root is
    keyed."""
    root = m.root
    Pw = scn.current().world(root.parent) @ root.matrix_parent_inverse if root.parent else Matrix.Identity(4)
    loc, rot, _ = (Pw @ Matrix.Translation(Vector(m.spec.get("at", (0.0, 0.0, 0.0))))
                   @ Euler((0.0, 0.0, math.radians(float(m.spec.get("yaw", 0.0))))).to_matrix().to_4x4()).decompose()
    return Matrix.Translation(loc) @ rot.to_matrix().to_4x4(), rot


def _heaviest(g, names):
    """[V] each vertex's heaviest group among `names` (group indices) by its own weights (the first of equals in the
    vertex's own order), -1 in none."""
    start, grp, wt = g.deform
    V = len(start) - 1
    vert = np.repeat(np.arange(V), np.diff(start))
    ok = np.isin(grp, np.fromiter(names, np.int64, len(names)))
    pos = np.flatnonzero(ok)
    best = np.full(V, -1)
    if len(pos):
        order = pos[np.lexsort((pos, -wt[pos].astype(np.float64), vert[pos]))]
        first = np.r_[True, vert[order][1:] != vert[order][:-1]]
        best[vert[order][first]] = grp[order][first]
    return best


def _outline(m, smap, Fi, frame):
    """(k, 2) her outline seen from her side at the settled pose (on `frame`), y and z of her frame (mkmmd.core.
    marionette_world.lowest): the skin her head, torso and legs carry (not her arms, nor the sim's chains: hair, ears,
    skirt), the back of her head a hair's thickness further out (she lies on her hair)."""
    sc = scn.current()
    arm = m.arm
    skip = {b for c in (m.rig or {}).get("chains", []) for b in c["bones"]}
    for s in ("L", "R"):
        b = arm.data.bones.get(smap.get(f"arm.{s}", ""))
        if b is not None:
            skip |= {b.name} | {c.name for c in b.children_recursive}
    head = smap.get("head")
    head_set = {head} | ({c.name for c in arm.data.bones[head].children_recursive} - skip) if head else set()
    pts = []
    for ob in m.meshes:
        g = sc.geometry(ob)
        names = {i: n for i, n in enumerate(g.group_names) if n in arm.data.bones}   # mmd_tools adds groups that
        best = _heaviest(g, names)                                                     # are no bone, weighted 1
        me = sc.mesh(ob, frame)
        if len(me.vertices) != len(g.vertices):
            continue
        M = np.array(Fi @ _m(me.matrix_world))
        X = me.vertices.astype(float) @ M[:3, :3].T + M[:3, 3]
        gn = list(g.group_names)
        keep = np.array([i in names and n not in skip for i, n in enumerate(gn)] + [False])[best]
        hair = np.array([i in names and n in head_set for i, n in enumerate(gn)] + [False])[best] * MW_SKULL_HAIR
        X[:, 1] += hair
        pts.append(X[keep][:, 1:3])
    if not pts or not sum(len(p) for p in pts):
        raise BuildError(f"perform.{m.name}.marionette: no skin of her head, body and legs to lie on (meshes: "
                         f"{[o.name for o in m.meshes]})")
    return MW.hull2d(np.concatenate(pts))


MW_SKULL_HAIR = 0.012       # m of hair under the back of her head when she lies on it


def _rides(m, ref_objs):
    """The empty a flown prop rides on her (its `[[flight]]` pivot, parented to her bones or her root), or None."""
    for ob in ref_objs:
        for c in ob.constraints:
            pv = getattr(c, "target", None)
            if pv is not None and pv.parent in (m.arm, m.root):
                return pv
    return None


def _aim_refs(P):
    W = P["world"]
    return [("reach", r["at"]) for r in W["reach"]] + ([("land", W["land"]["at"])] if W["land"] else [])


def _ask_aims(ctx, m, P, req, settled=False):
    """Add to `req` what `_aims` reads on every frame (the targets of `reach` and `land`, the pivots they ride) and,
    `settled` (for the settled row), the roots of the seat's and the scissors' props."""
    for kind, ref in _aim_refs(P):
        if isinstance(ref, (list, tuple)) and len(ref) == 3:
            continue
        targets.ask(ctx, ref, req)
        pv = _rides(m, targets.objects(ctx, ref)) if kind == "reach" else None
        if pv is not None:
            req.world(pv)
    W = P["world"]
    if settled and W.get("free"):
        for pname in (str(W["seat"]["at"]).partition(":")[0], W["scissors"]["prop"] if W.get("scissors") else None):
            p = ctx.props.get(pname) if pname else None
            if p is not None:
                req.world(p.root)
    return req


def _aims(ctx, m, P, Fi, got, settled=None):
    """{"reach": [(n, 3) or {"on", "rel"}], "land": (n, 3), "seat", "scissors"}: the targets of `reach` and `land` in her
    rest frame on every frame of the Sample `got` (a world point once). A target flown on her (a `[[flight]]` hung on
    her head) goes where she goes, so it is given as where it hangs on her (`on`, her rest frame) and its offset from
    there (`rel`). A marionette set free: her seat (`_seat_aim`) and where the scissors' grip lies (`_scissors_aim`),
    read on the one row of `settled`."""
    W = P["world"]
    n = len(got.frames)
    out = {"reach": []}
    if W.get("free"):
        out["seat"] = _seat_aim(ctx, W["seat"]["at"], Fi, settled)
        out["scissors"] = _scissors_aim(ctx, W["scissors"]["prop"], Fi, settled) if W.get("scissors") else None
    Fi32 = np.array(Fi, np.float32)
    for kind, ref in _aim_refs(P):
        if isinstance(ref, (list, tuple)) and len(ref) == 3:
            pts = np.tile(np.asarray(Fi @ Vector(ref)), (n, 1))
        else:
            pv = _rides(m, targets.objects(ctx, ref)) if kind == "reach" else None
            pts = xf.matvec(Fi32, targets.points(ctx, ref, got).astype(np.float32)).astype(float)
            if pv is not None:
                on = xf.matvec(Fi32, got.matrix_world(pv)[:, :3, 3]).astype(float)
                pts = {"on": on, "rel": pts - on}
        if kind == "reach":
            out["reach"].append(pts)
        else:
            out["land"] = pts
    return out


def _seat_aim(ctx, ref, Fi, settled):
    """{hip, facing, floor} of a seat `"<prop>:<use>"` (a `use.sit` point: its hip point, the way it faces, its floor) in
    her rest frame."""
    pname, _, use = str(ref).partition(":")
    p = ctx.props.get(pname)
    if p is None:
        raise BuildError(f"marionette.seat = {ref!r}: no prop {pname!r} (props: {sorted(ctx.props)})")
    e = p.use("sit", use or None)
    Mp = _m(settled.matrix_world(p.root)[0])
    hip = Mp @ Vector(e["hip"])
    facing = (Mp.to_3x3() @ Vector(e.get("facing", (0.0, -1.0, 0.0)))).normalized()
    floor = (Mp @ Vector((0.0, 0.0, float(e.get("floor_z", 0.0))))).z
    return {"hip": np.asarray(Fi @ hip), "facing": np.asarray(Fi.to_3x3() @ facing),
            "floor": float((Fi @ Vector((hip.x, hip.y, floor))).z)}


def _scissors_aim(ctx, pname, Fi, settled):
    """{grip}: where the hand takes the scissors as they lie (their `use.grip` point, else their root), her rest frame."""
    p = ctx.props.get(pname)
    if p is None:
        raise BuildError(f"marionette.scissors.prop = {pname!r}: no such prop (props: {sorted(ctx.props)})")
    grips = p.card.get("use", {}).get("grip", [])
    g = next((u for u in grips if u.get("name") == "hold"), grips[0] if grips else None)
    Mp = _m(settled.matrix_world(p.root)[0])
    at = Mp @ Vector(g["point"]) if g and "point" in g else Mp.translation
    return {"grip": np.asarray(Fi @ at)}


def _prepare_world(ctx, name, m, P, prop, card, ts, frames, cross, legs, ends, F, Frot, smap, where, got, r):
    """The world plan (mkmmd.core.marionette_world.world_plan): her measures, her root keyed (a turn about her hips and
    a move), the bars, the surface she rests on and where a yank takes her thread. Returns the plan."""
    root, arm = m.root, m.arm
    if root is None or root == arm:
        raise BuildError(f"{where}: she lies, flies and falls by her root, and the member has none to move")
    if root.rotation_mode not in ("XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"):
        raise BuildError(f"{where}: the root {root.name!r} turns in {root.rotation_mode}, not Euler angles")
    spec = ctx.section("perform", name)
    if spec.get("walk") or spec.get("tumble") or spec.get("step_turn") or spec.get("spin"):
        raise BuildError(f"{where}: lie, float, release, land, yank and knot move her root, as walk, tumble, step_turn "
                         f"and spin do: give her one of them (a fall's tumble is `release.tumble`)")
    pose = ctx.section("pose", name)
    if pose.get("sit") or pose.get("feet") or pose.get("hips"):
        raise BuildError(f"{where}: a marionette that lies or flies stands where her threads put her: drop `sit`, "
                         f"`feet` and `hips` from [pose.{name}]")
    for k in ctx.data.get("key", []):
        if k.get("target") == root.name and k.get("prop") in ("location", "rotation_euler") and not k.get("relative"):
            raise BuildError(f"{where}: a [[key]] keys {root.name!r} {k['prop']} outright, which the marionette keys: "
                             f"give it `relative = true`")
    Fi = F.inverted()

    Wa = _m(got.matrix_world(arm)[r])
    bs = got.bones(arm)

    def her(b):
        return np.asarray(Fi @ (Wa @ _v(bs.head[r, bs.index(smap[b])])))

    def rest(b):
        return np.asarray(Fi.to_3x3() @ (Wa.to_3x3() @ arm.data.bones[smap[b]].head_local))

    need = ("center", "elbow.L", "elbow.R", "wrist.L", "wrist.R", "index1.L", "little1.L", "middle1.L")
    for b in need + (("shoulder.L", "shoulder.R") if P["world"].get("free") else ()):
        if b not in smap:
            raise BuildError(f"{where}: the model has no {b} bone (her body and her hands move on it)")
    rig = {"pivot": her("center"), "crown": np.asarray(ends["head"][1]), "hang": np.asarray(ends["back"][1]),
           "hull": _outline(m, smap, Fi, int(got.frames[r])),
           "shoulders": {s: her(f"arm.{s}") for s in ("L", "R")}, "hips": {s: her(f"leg.{s}") for s in ("L", "R")},
           "ankles": {s: her(f"leg_ik.{s}") if f"leg_ik.{s}" in smap else her(f"ankle.{s}") for s in ("L", "R")},
           "arms": {s: {"upper": float(np.linalg.norm(rest(f"elbow.{s}") - rest(f"arm.{s}"))),
                        "fore": float(np.linalg.norm(rest(f"wrist.{s}") - rest(f"elbow.{s}")))} for s in ("L", "R")},
           "legs": legs, "anchors": {p: card["anchors"][p]["point"] for p in MR.PARTS},
           "leg_home": card["leg_bar"]["home"]}
    if P["world"].get("free"):                                    # a raised hand lifts its shoulder (marionette_free)
        rig["clavicles"] = {s: her(f"shoulder.{s}") for s in ("L", "R")}
    palm = np.cross(rest("index1.L") - rest("wrist.L"), rest("little1.L") - rest("wrist.L"))
    palm = AT.palm_down(palm, np.array([0.0, 0.0, 1.0]))           # MMD rests the palms down (her own frame)
    rig["rest"] = {"upper": rest("elbow.L") - rest("arm.L"), "fore": rest("wrist.L") - rest("elbow.L"),
                   "dir": rest("middle1.L") - rest("wrist.L"), "palm": palm / np.linalg.norm(palm)}
    world = MW.world_plan(ts, P, cross, rig, _aims(ctx, m, P, Fi, got.take(np.arange(r)), got.take([r])))
    # her root: a body point q goes to F (pos + R q), so the root's world matrix is F T(pos) R F^-1 M0
    M0 = _m(got.matrix_world(root)[r])
    base = Fi @ M0
    Pw = _m(got.matrix_world(root.parent)[r]) @ root.matrix_parent_inverse if root.parent else Matrix.Identity(4)
    Pwi = Pw.inverted()
    f_s = int(got.frames[r])                                     # her channels where she has settled
    prev = Euler([v[0] if v is not None else root.rotation_euler[c]
                  for c, v in ((c, ctx.sc.curve(root, "rotation_euler", c, [f_s])) for c in range(3))],
                 root.rotation_euler.order)
    locs, eul = [], []
    for i in range(len(ts)):
        X = Matrix([list(r) for r in world["root"]["rot"][i]]).to_4x4()
        X.translation = Vector(world["root"]["pos"][i])
        loc, rot, _ = (Pwi @ F @ X @ base).decompose()
        e = rot.to_euler(root.rotation_mode, prev)
        locs.append(tuple(loc))
        eul.append(tuple(e))
        prev = e
    K.key_vec(root, "location", frames, locs, interp="LINEAR")
    K.key_vec(root, "rotation_euler", frames, eul, interp="LINEAR")
    # the bars, the surface under her, where a yank takes the head thread: keyed in the prop root's frame
    Mp = _m(got.matrix_world(prop.root)[r])
    Ri = Mp.inverted()
    Rrot_i = Mp.to_quaternion().inverted()
    bars = {k: ctx.sc.objects[v] for k, v in card["bars"].items()}
    for key, ob in (("cross", bars["cross"]), ("leg", bars["leg"])):
        pl = world[key]
        ob.rotation_mode = "QUATERNION"
        K.key_vec(ob, "location", frames, [tuple(Ri @ (F @ Vector(p))) for p in pl["pos"]], interp="LINEAR")
        K.key_vec(ob, "rotation_quaternion", frames, K.continuous(
            [tuple(Rrot_i @ Frot @ Matrix([list(r) for r in R3]).to_quaternion()) for R3 in pl["rot"]]), interp="LINEAR")
        _key_hidden(ob, frames, ~pl["shown"] | (key == "leg" and _no_legs(P)))
    _key_hidden(bars["hand"], frames, ~world["cross"]["shown"])
    for kind, pts in (("rest", world["rest"]), ("grab", world["grab"])):
        ob = ctx.sc.objects.get(f"{prop.name}_{kind}")
        if ob is None:
            ctx.log(f"perform {name}: the prop {prop.name!r} has no {kind} object (an older build of it)")
            continue
        ob.rotation_mode = "QUATERNION"
        K.key_vec(ob, "location", frames, [tuple(Ri @ (F @ Vector(p))) for p in pts], interp="LINEAR")
        K.key_vec(ob, "rotation_quaternion", frames, [tuple(Rrot_i @ Frot)] * len(frames), interp="LINEAR")
    return world


# ---- the per-frame quaternion and matrix maths as xf many-forms (each row the bits of mathutils' one-at-a-time form)

_F32 = np.float32


def _rows(v, n):
    """`v` (a Vector, Quaternion or sequence) as float32 repeated over `n` rows."""
    return np.broadcast_to(np.array(v, _F32), (n, len(v)))


def _turns(axis, a):
    """Quaternion(axis, a) of every angle of `a` (float64, taken as float32 as mathutils takes them)."""
    a = np.asarray(a, float)
    return xf.axis_angle_quat(_rows(axis, len(a)), a)


def _bar_keys(cross, home, leg_home, F, Ri, Rrot_i, Frot):
    """The cross bar's and the leg bar's keys in the prop root's frame: locations Ri @ (F @ (home + pos)) and
    rotations (Rrot_i @ Frot) @ turn @ tilt @ rock (the leg bar: half the turn, then its roll)."""
    n = len(cross["turn"])
    FR = _rows(Rrot_i @ Frot, n)
    Ri, F = np.array(Ri, _F32), np.array(F, _F32)

    def place(base, pos):
        return xf.matvec(Ri, xf.matvec(F, np.array(base, _F32) + np.asarray(pos, _F32)))

    q = xf.quat_mul(xf.quat_mul(_turns((0, 0, 1), cross["turn"]), _turns((0, 1, 0), cross["tilt"])),
                    _turns((1, 0, 0), cross["rock"]))
    ql = xf.quat_mul(_turns((0, 0, 1), 0.5 * np.asarray(cross["turn"], float)),
                     _turns((0, 1, 0), -np.asarray(cross["leg_roll"], float)))
    return place(home, cross["pos"]), xf.quat_mul(FR, q), place(leg_home, cross["leg_pos"]), xf.quat_mul(FR, ql)


def _guitar_keys(q0, l0, nl, ang, pivot, scale):
    """The guitar root's keys turned by `ang` about the normal `nl` through `pivot`: rotations qb @ qn and locations
    l0 + qb.to_matrix() @ (Diagonal(scale) @ (pivot - qn @ pivot)), qb each frame's own rotation normalised."""
    n = len(ang)
    qb = xf.quat_normalized(np.asarray(q0, _F32))
    qn = _turns(nl, ang)
    pv = _rows(pivot, n)
    v = _xf32.matvec(np.diag(np.array(scale, _F32)), pv - xf.quat_vec(qn, pv))           # 3x3 @ vector
    return xf.quat_mul(qb, qn), np.asarray(l0, _F32) + _xf32.matvec(xf.quat_to_mat3(qb), v)


def _hang_quats(rot, w, r0, d, i0):
    """The goal's rotations of a swung hand: each frame's own normalised, slerped by `w` toward the cut frame's turned
    by the arm's swing (r0's rotation difference to `d`, where the hand is from the shoulder)."""
    q = xf.quat_normalized(np.asarray(rot, _F32))
    on = np.flatnonzero(np.asarray(w) > 0.0)
    if len(on):
        dd = np.asarray(d[on], _F32)
        swung = xf.quat_mul(xf.rotation_difference(_rows(r0, len(on)), dd), _rows(q[i0], len(on)))
        q[on] = xf.quat_slerp(q[on], swung, np.asarray(w, float)[on])
    return q


def _hand_bar_keys(ang, at, pivot):
    """The hand bar's rotations Quaternion(y, -ang) and locations at + pivot - q @ pivot."""
    qs = _turns((0, 1, 0), -np.asarray(ang, float))
    pv = _rows(pivot, len(qs))
    return qs, (np.array(at, _F32) + pv) - xf.quat_vec(qs, pv)


def _grip(m, side):
    """The grip of a hand's pose table ("guitar:strum", ...), "" without one."""
    rig = m.hands.get(side)
    return str(((rig or {}).get("h") or {}).get("grip") or "")


def _keyed(ob, path, n_comp, frames, still):
    """(F, n_comp) values of an object's keyed property on `frames` (its value where it has no curve)."""
    sc = scn.current()
    out = np.empty((len(frames), n_comp))
    for c in range(n_comp):
        v = sc.curve(ob, path, c, frames)
        out[:, c] = v if v is not None else still[c]
    return out


def _guitar(ctx, m, mp, frames, gname):
    """Turn the worn guitar about its face normal through the point between her hands by the plan's `guitar` (+ its
    neck up): the hand bar's tilt lifts one hand and lowers the other. The hands ride it. Keys on top of the root's own
    turn (a strum's neck kick)."""
    ang = mp["body"]["guitar"]
    g = ctx.props.get(gname)
    if g is None or np.abs(ang).max() < 1e-4:
        return None
    entry = next((u for u in g.card.get("use", {}).get("grip", []) if u.get("normal")), None)
    if entry is None:
        return None
    root = g.root
    f_s = int(ctx.start + ctx.settle)
    goals = [m.ik[s][0] for s in ("L", "R") if s in m.ik]
    req = Request().world(root)
    for o in goals:
        req.world(o)
    got = ctx.sc.sample(req, [f_s])                              # where she has settled
    Mr = _m(got.matrix_world(root)[0])
    gi = Mr.inverted()
    hands = [gi @ _m(got.matrix_world(o)[0]).translation for o in goals]
    pivot = sum(hands, Vector()) / len(hands) if hands else Vector()
    nl = Vector(entry["normal"]).normalized()
    Rw = Mr.to_3x3().normalized()
    rise = (Rw @ (Quaternion(nl, 0.1) @ Vector((0.0, 0.0, 1.0)))).z - (Rw @ Vector((0.0, 0.0, 1.0))).z
    sign = 1.0 if rise > 0 else -1.0
    if root.rotation_mode != "QUATERNION":
        q = _basis(ctx.sc, root).to_quaternion()
        root.rotation_mode = "QUATERNION"
        root.rotation_quaternion = q
    q0 = _keyed(root, "rotation_quaternion", 4, frames, tuple(root.rotation_quaternion))
    l0 = _keyed(root, "location", 3, frames, tuple(root.location))
    scale = _basis(ctx.sc, root).to_scale()
    rots, locs = _guitar_keys(q0, l0, nl, sign * np.asarray(ang, float), pivot, scale)
    K.key_vec(root, "rotation_quaternion", frames, K.continuous(rots), interp="LINEAR")
    K.key_vec(root, "location", frames, locs, interp="LINEAR")
    return {"deg": round(float(np.degrees(np.abs(ang).max())), 1)}


def _hang(ctx, m, mp, ts, frames, side, cut):
    """A hand whose thread is cut drops off what it played and swings on its arm into its hang (core.marionette.
    hang_path), in the frame its goal rides, turning with the arm as it swings about the shoulder (so the forearm is
    not wrung); with `back` it goes back to its own keys over that window."""
    goal, _pole = m.ik[side]
    got = ctx.sc.sample(Request().world(goal).basis(goal), [int(ctx.start + ctx.settle)])   # where she has settled
    Pf = _m(got.matrix_world(goal)[0]) @ _m(got.matrix_basis(goal)[0]).inverted()   # the frame the goal's keys are in
    shoulder = np.asarray(Pf.inverted() @ (mp["F"] @ mp["shoulders"][side]))
    to_goal = Pf.to_3x3().inverted() @ mp["Frot"].to_matrix()
    goal.rotation_mode = "QUATERNION"
    loc = _keyed(goal, "location", 3, frames, tuple(goal.location))
    rot = _keyed(goal, "rotation_quaternion", 4, frames, tuple(goal.rotation_quaternion))
    i0 = min(int(np.searchsorted(ts, cut["t"])), len(ts) - 1)
    start = loc[i0]
    hang = np.asarray(start) + np.asarray(to_goal @ Vector(cut["hang"]))
    path = MR.hang_path(ts, cut["t"], start, shoulder, hang)
    w = MR.step(ts, cut["t"])
    if "back" in cut:
        w = w * (1.0 - PF.smooth((ts - cut["back"][0]) / (cut["back"][1] - cut["back"][0])))
    new = loc + w[:, None] * (path - loc)
    quats = _hang_quats(rot, w, start - shoulder, path - shoulder, i0)
    K.key_vec(goal, "location", frames, [tuple(v) for v in new], interp="LINEAR")
    K.key_vec(goal, "rotation_quaternion", frames, K.continuous(quats), interp="LINEAR")
    return {"t": cut["t"], "drop_mm": round(float(np.linalg.norm(hang - start)) * 1000, 1)}


def _hand_bar(ctx, m, mp, ts, frames, gname):
    """The hand bar follows the picking hand: its end over that hand goes up and down with the hand's strokes (the
    thread does the strumming) while that thread holds, the bar turning about the other hand's eye so that thread keeps
    its pull."""
    g = ctx.props.get(gname)
    side = next((s for s in ("R", "L") if s in m.ik and m.ik[s][0].parent is (g.root if g else None)
                 and _grip(m, s).endswith(":strum")), None) if g else None
    if side is None:
        return None
    bar = ctx.sc.objects[mp["card"]["bars"]["hand"]]
    anchors = mp["card"]["anchors"]
    x_hand = float(anchors[f"wrist_{side}"]["point"][0])
    pivot = Vector(anchors[f"wrist_{'L' if side == 'R' else 'R'}"]["point"])
    pivot.z = 0.0
    lever = x_hand - pivot.x
    goal = m.ik[side][0]
    loc = _keyed(goal, "location", 3, frames, tuple(goal.location))
    dz = _xf32.matvec(np.array(ctx.sc.world(g.root).to_3x3(), _F32), np.asarray(loc - loc[0], _F32))[:, 2].astype(float)
    dz = dz - PF.lowpass(dz, 30)                                 # the strokes, not where the hand rests
    held = MR.held(ts, mp["P"], f"wrist_{side}") * (1.0 - MR.slack_curve(ts, mp["P"], f"wrist_{side}"))
    ang = np.arcsin(np.clip(dz * held / abs(lever), -0.3, 0.3)) * (-1.0 if lever < 0 else 1.0)
    at = Vector(mp["card"]["hand_bar"]["at"])
    qs, bar_locs = _hand_bar_keys(ang, at, pivot)
    bar.rotation_mode = "QUATERNION"
    K.key_vec(bar, "rotation_quaternion", frames, qs, interp="LINEAR")
    K.key_vec(bar, "location", frames, bar_locs, interp="LINEAR")
    return {"side": side, "deg": round(float(np.degrees(np.abs(ang).max())), 1)}


def _raise_bar(sc, card, frames, rise):
    """Keys the hand bar up by the mean of its ends' rises and rolls it by their difference (mkmmd.core.marionette
    .bar_raise), on top of what it is keyed to already."""
    bar = sc.objects[card["bars"]["hand"]]
    x = abs(float(card["anchors"]["wrist_L"]["point"][0]))
    loc = _keyed(bar, "location", 3, frames, tuple(bar.location))
    bar.rotation_mode = "QUATERNION"
    rot = _keyed(bar, "rotation_quaternion", 4, frames, tuple(bar.rotation_quaternion))
    ang = np.arcsin(np.clip((rise[:, 1] - rise[:, 0]) / (2.0 * x), -0.9, 0.9))
    K.key_vec(bar, "rotation_quaternion", frames, xf.quat_mul(np.asarray(rot, _F32), _turns((0, 1, 0), ang)),
              interp="LINEAR")
    K.key_vec(bar, "location", frames, [tuple(v + (0.0, 0.0, float(z))) for v, z in zip(loc, rise.mean(axis=1))],
              interp="LINEAR")


def hands(ctx, name, m, mp, ts, frames):
    """After the strum: the guitar turned with the hand bar, the hands whose threads are cut or let go (`slack`) swung
    on their arms, the hand bar following the picking hand; in the world (`world_hands`) her hands where the plan has
    them. Returns report numbers."""
    if mp.get("world") is not None:
        return _world_hands(ctx, name, m, mp, frames)
    spec = ctx.section("perform", name)
    st = spec.get("strum")
    st = st[0] if isinstance(st, list) and st else st
    gname = mp["P"]["guitar"] or (st.get("prop") if isinstance(st, dict) else None)
    out = {}
    if gname:
        out["guitar"] = _guitar(ctx, m, mp, frames, gname)
        out["hand_bar"] = _hand_bar(ctx, m, mp, ts, frames, gname)
    for c in mp["P"]["cuts"]:
        for th in c["threads"]:
            if th.startswith("wrist_"):
                side = th[-1]
                grip = _grip(m, side)
                if side in m.ik and not grip.endswith(":neck"):      # a hand on a neck holds on to it
                    out[f"hang_{side}"] = _hang(ctx, m, mp, ts, frames, side, c)
    for e in mp["P"]["slack"]:                                    # let go, both hands drop off what they play (the
        for th in (e["up"] if e.get("drop", True) else ()):       # fretting hand too) until drawn up again; `drop`
            #                                                       false: they keep to their keys, the threads hang
            side = th[-1]
            if th.startswith("wrist_") and side in m.ik and th in mp["P"].get("parts", MR.PARTS):
                up = e["up"][th]
                out[f"slack_{side}"] = _hang(ctx, m, mp, ts, frames, side,
                                             {"t": e["t"], "hang": e["hang"][side], "back": (up, up + MR.SLACK_BACK)})
    return out


def _world_hands(ctx, name, m, mp, frames):
    """Her hands where the world plan has them (mkmmd.core.marionette_world: held by their threads, lying on the water
    up by her face, reaching, swimming, cut free and swinging, treading the air, out for her balance): each arm IK's
    goal keyed on every frame from the wrist, the hand's direction and its palm, and its elbow's pole. A hand needs a
    pose table to have an arm IK (`at` anywhere: the threads take it from there). With `arms = "guitar"` her hands stay
    on the guitar she wears: each needs its grip on it (the neck's, the strum's), which keys it, and nothing is keyed
    here (her threads ride her wrists)."""
    smap = S.semantic_map(m.arm)
    F, Frot = mp["F"], mp["Frot"].to_matrix()
    guitar = mp["P"]["world"]["arms"] == "guitar"
    out = {}
    for side in ("L", "R"):
        if side not in m.ik:
            ctx.log("WARNING", f"perform.{name}.marionette: her {side} hand has no arm IK, so its thread cannot move "
                               f"it: give [pose.{name}.hands.{side}] an `at` (anywhere)")
            continue
        rig = m.hands[side]
        grip = _grip(m, side)
        if guitar:
            if not grip.endswith((":neck", ":strum")):
                raise BuildError(f"perform.{name}.marionette: arms = \"guitar\" leaves her hands on the guitar she "
                                 f"wears: give [pose.{name}.hands.{side}] its grip there (\"<guitar>:neck\" or "
                                 f"\"<guitar>:strum\")")
            continue
        if rig.get("ride_bone") or (grip and grip != "rest"):
            raise BuildError(f"perform.{name}.marionette: her {side} hand rides or grips something, and her threads "
                             f"move it: give it an `at` alone (or `arms = \"guitar\"` to play the guitar she wears)")
        goal, pole = m.ik[side]
        H = mp["world"]["hands"][side]
        arm = m.arm
        wb = arm.data.bones[smap[f"wrist.{side}"]]
        Bl = wb.matrix_local.to_3x3().normalized()                # the wrist's rest turn, armature space
        head = {k: arm.data.bones[smap[f"{k}.{side}"]].head_local for k in ("wrist", "index1", "little1")}
        n_arm = (head["index1"] - head["wrist"]).cross(head["little1"] - head["wrist"]).normalized()
        n_arm = AT.palm_down(n_arm, Vector((0.0, 0.0, 1.0)))      # palms down at rest, in her own frame (the world's
        n_loc = Bl.inverted() @ n_arm                             # z is no guide once she lies on her back)
        y_loc = Vector((0.0, 1.0, 0.0))
        rest_basis = Matrix(np.array(AT.basis(np.array(y_loc), np.array(n_loc))).tolist())
        locs, rots, poles = [], [], []
        for i in range(len(frames)):
            d, p = Frot @ Vector(H["dir"][i]), Frot @ Vector(H["palm"][i])
            Rw = Matrix(np.array(AT.basis(np.array(d), np.array(p))).tolist()) @ rest_basis.transposed()
            M = Rw.to_4x4()
            M.translation = F @ Vector(H["wrist"][i])
            Ml = rig["par_inv"] @ (M @ Matrix.Translation((0.0, wb.length, 0.0)))
            locs.append(tuple(Ml.translation))
            rots.append(tuple(Ml.to_quaternion()))
            poles.append(tuple(rig["pole_inv"] @ (F @ Vector(H["pole"][i]))))
        goal.rotation_mode = "QUATERNION"
        K.key_vec(goal, "location", frames, locs, interp="LINEAR")
        K.key_vec(goal, "rotation_quaternion", frames, K.continuous(rots), interp="LINEAR")
        K.key_vec(pole, "location", frames, poles, interp="LINEAR")
        if "shrug" in H:                                          # set free: a raised hand lifts its shoulder
            Rra = ctx.sc.world(m.root).to_3x3().normalized().inverted() @ ctx.sc.world(arm).to_3x3().normalized()
            u = (Rra.inverted() @ Vector((0.0, 1.0, 0.0))).normalized()     # her front-to-back axis, armature axes
            sg = 1.0 if side == "L" else -1.0
            K.key_bone_arm(arm, smap[f"shoulder.{side}"], frames, [Quaternion(u, -sg * float(a)) for a in H["shrug"]],
                           interp="LINEAR")
        rest = mp["world"]["rig"]["rest"]
        R = mp["world"]["root"]["rot"]
        d, p = np.einsum("nji,nj->ni", R, H["dir"]), np.einsum("nji,nj->ni", R, H["palm"])
        S0 = H["shoulder"] if "shoulder" in H else np.tile(mp["world"]["rig"]["shoulders"][side], (len(frames), 1))
        reach = np.linalg.norm(H["body"] - S0, axis=1)
        tw = np.array([AT.twists(rest, side, S0[i], H["elbow"][i], H["body"][i], d[i], p[i])
                       for i in range(0, len(frames), 3)])
        out[f"hand_{side}"] = {"reach_mm": [round(float(reach.min()) * 1000, 1), round(float(reach.max()) * 1000, 1)],
                               "forearm_twist": [round(float(tw[:, 0].min()), 1), round(float(tw[:, 0].max()), 1)],
                               "arm_twist": [round(float(tw[:, 1].min()), 1), round(float(tw[:, 1].max()), 1)]}
        if "shrug" in H:
            out[f"hand_{side}"]["shrug_deg"] = round(math.degrees(float(np.max(H["shrug"]))), 1)
    return out


# ---- the stage: the threads


def _windows(ctx, name):
    entries = ctx.data.get("stepped", [])
    if not entries:
        return []
    try:
        return [w for w in STP.normalize(entries, list(ctx.cast), ctx.fps, ctx.frame0, ctx.end) if name in w["cast"]]
    except STP.StepError as e:
        raise BuildError(str(e)) from None


def _last(ctx, m):
    shows = m.spec.get("shows")
    if shows:
        return min(ctx.end, int(math.ceil(ctx.frame(max(float(b) for _a, b in shows)))))
    return ctx.end


WRAP = (("neck", 0.07, 0.0), ("head", 0.13, 0.06), ("crown", 0.06, -0.03), ("crown", 0.0, 0.015))
#   the back thread's way round her when she lies on her back: m behind and up from her neck's base, the base of her
#   skull and her crown (where the head thread is tied): under her nape, behind her skull, over the top of her head


def _resample(pts, n):
    """n points evenly along the polyline pts (m, 3)."""
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.linspace(0.0, cum[-1], n)
    return np.stack([np.interp(u, cum, pts[:, j]) for j in range(3)], 1)


def _wrapped(a, b, L, n, side, axes, at, w):
    """A thread from b (on her back) to a that wraps round under her nape, the back of her head and over her crown when
    she lies on her back (`w` 0..1 how far the straight line would go through her): b, the wrap points (`at` {neck,
    head, crown} world points, her axes: x left, y back, z up), then free to a, sagging as a thread of length L does
    over what is left of it."""
    back, up = axes[:, 1], axes[:, 2]
    way = [at[k] + back * dy + up * dz for k, dy, dz in WRAP]
    t = np.linspace(0.0, 1.0, len(way) + 2)[1:-1]
    way = [(1.0 - w) * (b + (a - b) * u) + w * p for u, p in zip(t, way)]
    held = np.array([b] + way)
    used = float(np.linalg.norm(np.diff(held, axis=0), axis=1).sum())
    free = MR.sag_points(held[-1], a, max(L - used, 1e-3), n, side)
    return _resample(np.concatenate([held, free]), n)


def _threads_world(ctx, m, P, prop, card, frames, ts, A, B, body, got):
    """The threads of a marionette in the world (mkmmd.core.marionette_world): each one's length the shortest span it
    has while it pulls her (so it is straight whenever it pulls and sags only when the control comes down to her), a
    twang when it snaps taut, the back thread round under her nape and her head while she lies on her back, a cut piece
    hanging from her (she is tied to it), the head thread streaming between her and the falling control and lying
    slack over the ground she lands on, taken by a hand at the grab point and pulled, every thread whole again from the
    knot. Keys the threads, the pieces and the snips; returns the report's `threads`."""
    n, npts = len(frames), int(card["thread"]["points"])
    F, Frot = _rest_frame(m)
    Fr = np.array(Frot.to_matrix())
    Ri = np.array(ctx.sc.world(prop.root).inverted())
    radius = float(card["thread"]["radius"])
    cross = MR.cross_plan(ts, P, float(card["leg_bar"]["half"]))
    Rg, Tm = MW.regimes(ts, P)
    taut = MW.taut(ts, P, cross)
    ball = None
    if P["world"]["land"]:
        at = _aims(ctx, m, P, F.inverted(), got)["land"]
        c = np.array([tuple(F @ Vector(p)) for p in at]) - np.array([0.0, 0.0, P["world"]["land"]["radius"]])
        ball = (c, P["world"]["land"]["radius"] + radius + 0.002)
    rep = {}
    for j, part in enumerate(MR.PARTS):
        a_, b_ = A[:, j], B[:, j]
        span = np.linalg.norm(a_ - b_, axis=1)
        hold = MW.held(ts, P, part) > 0.5
        on = taut & hold
        i_on = int(np.clip(np.searchsorted(ts, P["from"]), 0, n - 1))
        L = float(span[on].min()) if on.any() else float(span[i_on])
        tc = MR.cut_time(P, part)
        cut = next((c for c in P["cuts"] if part in c["threads"]), None)
        side = Fr @ np.array([SIDE[part], 0.0, 0.0])
        # it snaps taut: a twang (how hard: how fast the slack was taken up)
        rate = np.gradient(span, ts) if n > 1 else np.zeros(n)
        slack = span < L - 0.015
        snaps = [(ts[i], min(abs(float(rate[i])) * 0.012, 0.02)) for i in range(1, n)
                 if slack[i - 1] and not slack[i] and hold[i]]
        main, low = np.empty((n, npts, 3)), np.empty((n, npts, 3))
        show_main, show_low = np.zeros(n, bool), np.zeros(n, bool)
        snip = np.empty((n, 3))
        C = None
        vel = np.gradient(b_, ts, axis=0) if n > 1 else np.zeros_like(b_)
        for i, t in enumerate(ts):
            a, b = a_[i], b_[i]
            low[i] = b
            if hold[i]:
                C = None
                if part == "head" and Rg["yanked"][i] and not Rg["carry"][i]:     # a hand pulls it at the grab
                    g = body["grab"][i]
                    main[i] = _resample(np.array([a, g, b]), npts)
                elif part == "back" and body["axes"][i][:, 1] @ (a - b) < 0.0:
                    w = float(np.clip(-(body["axes"][i][:, 1] @ _unitv(a - b)) / 0.25, 0.0, 1.0))
                    main[i] = _wrapped(a, b, L, npts, side, body["axes"][i],
                                       {"neck": body["neck"][i], "head": body["head"][i], "crown": B[i, 0]}, w)
                else:                                           # landed, it has paid out round the stirrer: slack
                    paid = max(L, 1.12 * span[i]) if Rg["landed"][i] and part == "head" else L
                    main[i] = MR.sag_points(a, b, paid, npts, side)
                if Rg["fall"][i] and part == "head":            # streaming in the air between her and the control
                    tau = t - Tm["rel"]
                    sweep = np.sin(np.pi * np.linspace(0.0, 1.0, npts))
                    main[i] += np.outer(0.04 * L * sweep * math.sin(9.0 * tau + 0.7), side)
                    main[i] += np.outer(0.02 * L * sweep ** 2 * math.sin(14.0 * tau), Fr @ np.array([0.0, 1.0, 0.0]))
                if ball is not None and Rg["landed"][i]:        # slack on the ground she landed on, not through it
                    d = main[i] - ball[0][i]
                    r = np.linalg.norm(d, axis=1)
                    inside = r < ball[1]
                    main[i][inside] = ball[0][i] + d[inside] / r[inside, None] * ball[1]
                for ts_, amp in snaps:
                    main[i] += np.outer(MR.twang(npts, t - ts_, amp), side)
                show_main[i] = True
            else:
                if C is None:
                    C = MR.point_at(main[i - 1] if i else MR.sag_points(a, b, L, npts, side), cut["at"] if cut else 0.5)
                    t_cut = t
                tau = t - t_cut
                main[i] = MR.cut_upper(a, C, tau, npts, side)
                show_main[i] = tau < MR.YANK + 0.08
                v = vel[i]
                hang = np.array([0.0, 0.0, -1.0]) - 0.12 * v / max(float(np.linalg.norm(v)), 1.0)
                low[i] = MR.cut_lower(b, C, tau, hang, -1e9, None, radius, npts)     # tied to her: it hangs from her
                show_low[i] = True
            snip[i] = body["grab"][i] if (part == "head" and Rg["yanked"][i]) else (
                MR.point_at(main[i], cut["at"] if cut else 0.5) if C is None else C)
        for kind, pts, shown in (("thread", main, show_main), ("cut", low, show_low)):
            ob = ctx.sc.objects[f"{prop.name}_{kind}_{part}"]
            local = pts @ Ri[:3, :3].T + Ri[:3, 3]
            _key_points(ob.data, frames, local)
            _key_hidden(ob, frames, _keyed_hidden(ctx.sc, ob, frames) | ~shown | (part not in P.get("parts", MR.PARTS)))
        sn = ctx.sc.objects[f"{prop.name}_snip_{part}"]
        K.key_vec(sn, "location", frames, [tuple(v) for v in snip @ Ri[:3, :3].T + Ri[:3, 3]], interp="LINEAR")
        rep[part] = {"length_m": round(L, 3), "cut": None if tc == math.inf else round(tc, 3), "snaps": len(snaps)}
    return rep


def _key_width(P, prop, frames, ts):
    """`width`: every thread's and cut piece's radius over time (eased keys): a thread reads as thread in a close plate
    (a thin one while she lies under a lens a metre or two away) and as a line in a wide shot."""
    if not P.get("width"):
        return
    r = PF.eased_keys(ts, P["width"])
    for part in MR.PARTS:
        for kind in ("thread", "cut"):
            K.set_fcurve(scn.current().objects[f"{prop.name}_{kind}_{part}"].data, "bevel_depth", 0, frames, r,
                         interp="LINEAR")


def _unitv(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def run(ctx):
    out = {}
    for name, m in ctx.cast.items():
        got = plan(ctx, name)
        if got is None or m.arm is None:
            continue
        P, prop, card = got
        sc = ctx.sc
        bars = [sc.objects[v] for v in card["bars"].values()]
        if P["world"]["on"]:                                      # the surface and the grab step with her too
            bars += [o for o in (sc.objects.get(f"{prop.name}_{k}") for k in ("rest", "grab")) if o is not None]
        ws = _windows(ctx, name)                                  # the bars step with her, window by window
        curves = [(ob, fc.data_path, fc.array_index, ws) for ob in bars if ws
                  for fc in (ob.animation_data.action.fcurves if ob.animation_data and ob.animation_data.action else ())]
        held = sc.ext("stepped").hold(sc, curves, each=True).count("held") * len(ws)
        if not P["control"] or P["world"].get("free"):            # set free, or tails alone (build/marionette_free.py)
            from . import marionette_free as MFREE
            out[name] = MFREE.run(ctx, name, m, P, prop, card, held)
            ctx.log("marionette", name, json.dumps(out[name]))
            continue
        f0 = max(ctx.start, int(math.floor(ctx.frame(P["from"] - P["drop"]))) - 1)
        f1 = _last(ctx, m)
        frames = np.arange(f0, f1 + 1)
        ts = np.array([ctx.time(f) for f in frames])
        anchors = [sc.objects[card["anchors"][p]["object"]] for p in MR.PARTS]
        ends = [sc.objects[f"{prop.name}_end_{p}"] for p in MR.PARTS]
        n = len(frames)
        smap = S.semantic_map(m.arm)
        grab = sc.objects.get(f"{prop.name}_grab")
        req = Request()                                           # the walk: anchors, ends (and her body, the grab,
        for o in anchors + ends:                                  # the aims when she is in the world)
            req.world(o)
        if P["world"]["on"]:
            req.world(m.arm).bones(m.arm, [smap["neck"], smap["head"]], head=True)
            if grab is not None:
                req.world(grab)
            _ask_aims(ctx, m, P, req)
        got = sc.sample(req, frames)
        A, B = _places(got, anchors), _places(got, ends)
        body = None
        if P["world"]["on"]:                                      # what the back thread wraps round, and the yank
            Wa = got.matrix_world(m.arm)
            bs = got.bones(m.arm)
            body = {"axes": xf.normalized3(Wa[:, :3, :3]).astype(float),
                    "grab": _places(got, [grab])[:, 0] if grab is not None else B[:, 0].copy()}
            for key, b in (("neck", "neck"), ("head", "head")):
                body[key] = xf.matvec(Wa, bs.head[:, bs.index(smap[b])]).astype(float)
        if P["world"]["on"]:
            rep = _threads_world(ctx, m, P, prop, card, frames, ts, A, B, body, got)
            _key_width(P, prop, frames, ts)
            _unshown(ctx, m, prop, card, frames)
            out[name] = {"prop": prop.name, "frames": [int(frames[0]), int(frames[-1])], "threads": rep,
                         "bar_curves_stepped": held}
            ctx.log("marionette", name, json.dumps(out[name]))
            continue
        F, Frot = _frame(sc.world(m.root))
        Fr = np.array(Frot.to_matrix())
        floor = float(F.translation.z)
        i_on = int(np.clip(np.searchsorted(ts, P["from"]), 0, n - 1))
        lengths = np.linalg.norm(A[i_on] - B[i_on], axis=1)
        jw = [MR.PARTS.index("wrist_L"), MR.PARTS.index("wrist_R")]
        rise = MR.bar_raise(ts, P, A[:, jw], B[:, jw], lengths[jw])
        if rise.max() > 1e-4:                                     # a raised hand lifts its end of the hand bar
            A[:, jw, 2] += rise
            _raise_bar(sc, card, frames, rise)
        Ri = np.array(sc.world(prop.root).inverted())
        npts = int(card["thread"]["points"])
        rep = {}
        for j, part in enumerate(MR.PARTS):
            tc = MR.cut_time(P, part)
            cut = next((c for c in P["cuts"] if part in c["threads"]), None)
            side = Fr @ np.array([SIDE[part], 0.0, 0.0])
            drape = Fr @ np.asarray(MR.DRAPE[part], float)
            main = np.empty((n, npts, 3))
            low = np.empty((n, npts, 3))
            show_main, show_low = np.zeros(n, bool), np.zeros(n, bool)
            snip = np.empty((n, 3))
            L = float(lengths[j])
            sl = MR.slack_curve(ts, P, part)                      # let go from above: paid out past her, in a curve
            give = max((e["give"] for e in P["slack"] if part in e["up"]), default=0.0)
            ups = [e["up"][part] for e in P["slack"] if part in e["up"]]
            C = B_slide = None
            ta = P["from"] - P["drop"]
            low[:] = B[:, j, None, :]
            on = np.flatnonzero((ts >= P["from"]) & (ts < tc))   # on her, held: every such frame at once
            if len(on):
                a, b = A[on, j], B[on, j]
                Ls = np.full(len(on), L)
                k = sl[on] > 0.0                                  # let go: paid out past her
                if k.any():
                    ex = np.sqrt(MR._dot(a[k] - b[k], a[k] - b[k])) - L
                    Ls[k] = L + sl[on][k] * (give + np.where(0.0 > ex, 0.0, ex))
                main[on] = MR.sags(a, b, Ls, npts, side)
                main[on] += MR.twangs(npts, ts[on] - P["from"])[:, :, None] * side
                for u in ups:                                     # drawn tight again: it twangs
                    main[on] += MR.twangs(npts, ts[on] - u)[:, :, None] * side
                show_main[on] = True
            free = n                                              # the first frame cut free (C set)
            for i, t in enumerate(ts):
                if P["from"] <= t < tc:
                    continue
                a, b = A[i, j], B[i, j]
                if t < ta:
                    main[i] = MR.dangle(a, L, 0.0, npts, side)
                elif t < P["from"] - MR.ATTACH:
                    main[i] = MR.dangle(a, L, t - ta, npts, side)
                    show_main[i] = True
                elif t < P["from"]:
                    s = float(PF.smooth((t - P["from"] + MR.ATTACH) / MR.ATTACH))
                    e = (1.0 - s) * (a + np.array([0.0, 0.0, -L])) + s * b
                    main[i] = (1.0 - s) * MR.dangle(a, L, t - ta, npts, side) + s * MR.sag_points(a, e, L * 1.03, npts, side)
                    show_main[i] = True
                else:
                    if C is None:
                        C = MR.point_at(main[i - 1] if i else MR.sag_points(a, b, L, npts, side), cut["at"])
                        free = i
                    tau = t - tc
                    main[i] = MR.cut_upper(a, C, tau, npts, side)
                    show_main[i] = tau < MR.YANK + 0.08
                    if tau >= MR.SLIDE and B_slide is None:
                        B_slide = b.copy()
                    low[i] = MR.cut_lower(b, C, tau, drape, floor, B_slide, float(card["thread"]["radius"]), npts)
                    show_low[i] = True
            snip[:free] = MR.points_at(main[:free], cut["at"] if cut else 0.5)
            if C is not None:
                snip[free:] = C
            for kind, pts, shown in (("thread", main, show_main), ("cut", low, show_low)):
                ob = sc.objects[f"{prop.name}_{kind}_{part}"]
                local = pts @ Ri[:3, :3].T + Ri[:3, 3]
                cu = ob.data
                _key_points(cu, frames, local)
                _key_hidden(ob, frames, _keyed_hidden(sc, ob, frames) | ~shown | (part not in P.get("parts", MR.PARTS)))
            sn = sc.objects[f"{prop.name}_snip_{part}"]
            K.key_vec(sn, "location", frames, [tuple(v) for v in snip @ Ri[:3, :3].T + Ri[:3, 3]], interp="LINEAR")
            rep[part] = {"length_m": round(L, 3), "cut": None if tc == math.inf else round(tc, 3)}
        _key_width(P, prop, frames, ts)
        _unshown(ctx, m, prop, card, frames)
        out[name] = {"prop": prop.name, "frames": [int(frames[0]), int(frames[-1])], "threads": rep,
                     "bar_curves_stepped": held}
        ctx.log("marionette", name, json.dumps(out[name]))
    return out
