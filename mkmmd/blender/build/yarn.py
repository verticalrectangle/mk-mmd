"""yarn: a thread of yarn between two figures, tied in a bow at one end and wound on a ball at the other (docs/design.md:
Yarn; mkmmd.core.yarn has the maths). The stage runs after everything that moves a figure (stepped, the marionette's
threads), so it reads the tie and the ball's place where the figures are on each pose, and keys:

  <name>          an empty at the world's origin, the parent of the rest (Yarn collection)
  <name>_thread   the thread: a bevelled poly curve of mkmmd.core.yarn.POINTS points from the tie to the ball's side, in
                  world coordinates (its first point the knot, its last where it leaves the ball: a fuse reads them)
  <name>_ball     the ball: a sphere of radius 1 with strands wound on it, keyed where it is, turned as it pays out,
                  scaled to its radius
  <name>_bow      the bow and the ring it is tied with, keyed on the tie in the tie's frame

each on the poses of its `step` grid (CONSTANT from half a frame before each, as the theatre's), or on every frame
without one. Materials: `<name>_yarn` (the thread, the ball, the bow) and `<name>_wind` (the strands on the ball): give
them tones with `[[vector.materials]]` rules."""
import math

import numpy as np

from ...core import palette as PAL
from ...core import paper_theatre as PT
from ...core import yarn as YN
from ...scn import Request, xf
from .. import scene as S
from . import BuildError, targets


def _hex(ctx, c, where):
    """A palette slot or '#rrggbb' as '#rrggbb'; 'slot:slot:t' mixes two slots (t the second's share)."""
    try:
        if isinstance(c, str) and c.count(":") == 2:
            a, b, t = c.split(":")
            return PAL.mix(PAL.resolve(a, ctx.palette), PAL.resolve(b, ctx.palette), float(t))
        return PAL.resolve(c, ctx.palette)
    except (KeyError, ValueError, AttributeError) as e:
        raise BuildError(f"{where}: colour {c!r}: {e} (palette slots: {', '.join(sorted(ctx.palette))})") from None


def _material(ctx, name, hexc):
    m = ctx.sc.make("material", name, color=hexc, rough=0.9)
    m.diffuse_color = (*PAL.linear(hexc), 1.0)
    return m


def _ask(ctx, ref, req, where):
    """Add to `req` what the tie point or a ball's point `ref` reads (targets.ask), and what its frame (`_frame`)
    reads."""
    try:
        targets.ask(ctx, ref, req)
    except BuildError as e:
        raise BuildError(f"{where}: {e}") from None
    except (KeyError, AttributeError) as e:
        raise BuildError(f"{where}: cannot read {ref!r}: {e}") from None
    return req


def _rides(ctx, ref):
    """What the target `ref`'s frame (`_frame`) is read off: ("bone", member, bone), ("object", handle) or None (the
    world's)."""
    if isinstance(ref, str) and ref.startswith("cast:"):
        name, _, bone = ref[5:].partition(".")
        m = ctx.cast[name]
        return ("bone", m, S.resolve_bone(m.arm, bone)) if bone else ("object", m.root)
    if isinstance(ref, str):
        prop, _, use = ref.partition(":")
        p = ctx.props.get(prop)
        if p is None:
            return None
        for items in p.card.get("use", {}).values():
            for u in items if isinstance(items, list) else []:
                if isinstance(u, dict) and u.get("name") == use and u.get("object") in ctx.sc.objects:
                    return ("object", ctx.sc.objects[u["object"]])
        return ("object", p.root)
    if isinstance(ref, dict) and "prop" in ref and ref["prop"] in ctx.props:
        return ("object", ctx.props[ref["prop"]].root)
    if isinstance(ref, dict) and "cast" in ref and ref["cast"] in ctx.cast:
        m = ctx.cast[ref["cast"]]
        if ref.get("bone"):
            return ("bone", m, S.resolve_bone(m.arm, ref["bone"]))
        return ("object", m.root)
    return None


def _ask_frame(ctx, ref, req):
    r = _rides(ctx, ref)
    if r is not None and r[0] == "bone":
        req.world(r[1].arm).bones(r[1].arm, [r[2]], matrix=True)
    elif r is not None:
        req.world(r[1])
    return req


def _frame(ctx, ref, got):
    """The unscaled world rotation (F, 3, 3) of what the target `ref` rides on every frame of the Sample `got`: a
    bone's, a member's root, a prop's root (or the object a use point rides), the world's for a world point."""
    r = _rides(ctx, ref)
    F = len(got.frames)
    if r is None:
        return np.repeat(np.eye(3)[None], F, 0)
    if r[0] == "bone":
        bs = got.bones(r[1].arm)
        M = xf.matmul(got.matrix_world(r[1].arm), bs.matrix[:, bs.index(r[2])])
    else:
        M = got.matrix_world(r[1])
    return xf.normalized3(M[:, :3, :3]).astype(float)


def _curve(ctx, name, coll, parent, mat, radius):
    pts = np.zeros((YN.POINTS, 4))
    pts[:, 2] = -np.arange(YN.POINTS) / (YN.POINTS - 1)
    pts[:, 3] = 1.0
    o = ctx.sc.make("curve", name, coll, parent, splines=[("POLY", pts)], materials=[mat])
    cu = o.data
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 1
    cu.use_fill_caps = True
    return o


def _shown_keys(ctx, P, objs):
    """The writes (`sc.key_many`) hiding the yarn's objects on every frame outside its `shows` windows (CONSTANT, keyed
    where it changes)."""
    if not P["shows"]:
        return []
    frames = np.arange(ctx.start, ctx.end + 1)
    show = YN.shown(P, (frames - ctx.frame0) / ctx.fps)
    at = np.concatenate([[0], np.flatnonzero(show[1:] != show[:-1]) + 1])
    return [(ob, "hide_render", 0, frames[at].astype(float), (~show[at]).astype(float), {"interp": "CONSTANT"})
            for ob in objs]


def _walk(ctx, P, req):
    """What the yarn `P` reads on its poses' frames, added to the Request `req`: its poses' times and frames, and
    the (targets, offset) the ball rides on each."""
    where = f"yarn {P['name']!r}"
    f_first = int(ctx.start + ctx.settle)                      # the pose settles over the pre-roll's first frames
    keys, ts, interp = PT.key_times(f_first, ctx.end, ctx.frame0, ctx.fps, P["step"], P["step_from"])
    shown_f = np.round(ctx.frame0 + ts * ctx.fps).astype(int)
    shown_f = np.clip(shown_f, f_first, ctx.end)
    rides = YN.ball_rides(P, ts)                          # [(targets, offset)] a pose: a few distinct ones
    held = {}                                             # (target keys, offset) -> its index
    ride = np.array([held.setdefault((tuple(repr(r) for r in ats), tuple(off)), len(held)) for ats, off in rides])
    at = {repr(r): r for ats, _ in rides for r in ats}
    _ask_frame(ctx, P["from"], _ask(ctx, P["from"], req, f"{where} from"))
    for r in at.values():
        _ask(ctx, r, req, f"{where} ball.at")
    for i, v in enumerate(P["via"]):
        _ask(ctx, v["at"], req, f"{where} via[{i}].at")
    return {"keys": keys, "ts": ts, "interp": interp, "frames": shown_f, "held": held, "ride": ride, "at": at}


def build_one(ctx, P, coll, W, req):
    """The yarn `P` in collection `coll` from its walk `W` (`_walk`), whose reads `req` asks: its objects first (the
    sample's view-layer update then evaluates them: their bounds are saved), then the walk, then the keys."""
    sc = ctx.sc
    N = YN.names(P)
    mats = YN.materials(P)
    where = f"yarn {P['name']!r}"
    yarn = _material(ctx, mats["yarn"], _hex(ctx, P["color"], f"{where} color"))
    wind = _material(ctx, mats["wind"], _hex(ctx, P["wind"], f"{where} wind"))
    root = sc.make("empty", N["root"], coll)
    root.empty_display_size = 0.05
    thread = _curve(ctx, N["thread"], coll, root, yarn, P["radius"])
    r0 = 0.5 * P["ball"]["size"]
    shape = P["ball"]["shape"]
    objs, ball, bow, bud, beads = [thread], None, None, None, []
    if shape != "none":
        mesh = YN.ball_mesh(P["radius"] / r0, P["seed"]) if shape == "yarn" else YN.bauble_mesh()
        ball = sc.make("mesh", N["ball"], coll, root, mesh=mesh, materials=lambda i: wind if i == 1 else yarn)
        ball.rotation_mode = "QUATERNION"
        objs.append(ball)
    if P["bow"] is not None:
        bow = sc.make("mesh", N["bow"], coll, root, mesh=YN.bow_mesh(P["bow"], P["radius"]), materials=lambda i: yarn)
        bow.rotation_mode = "QUATERNION"
        objs.append(bow)
    if P["bud"] is not None:
        bud = sc.make("mesh", N["bud"], coll, root, mesh=YN.bud_mesh(P["bud"]["size"]), materials=lambda i: yarn)
        bud.rotation_mode = "QUATERNION"
        objs.append(bud)
    if P["beads"] is not None:
        for k in range(P["beads"]["count"]):
            beads.append(sc.make("mesh", N[f"bead{k}"], coll, root, mesh=YN.bead_mesh(P["beads"]["size"]),
                                 materials=lambda i: wind))
        objs.extend(beads)
    for o in (ball, bow, bud, *beads):
        if o is not None:
            o["mk_form_exempt"] = "yarn: soft thread wound and tied, no hard form"   # (library.shell.exempt)

    got = sc.sample(req, W["frames"], memo="yarn")             # the walk: every pose's frame at once
    keys, ts, interp, shown_f = W["keys"], W["ts"], W["interp"], W["frames"]
    n = len(ts)
    turn = np.array(xf.Euler(tuple(math.radians(a) for a in (P["bow"] or {}).get("turn", (0, 0, 0))), "XYZ")
                    .to_matrix())
    knot = np.asarray((P["bow"] or {}).get("at", (0.0, 0.0, 0.0)), float)   # the thread starts at the bow's knot
    tied = targets.points(ctx, P["from"], got)
    tie = _frame(ctx, P["from"], got) @ turn
    A = tied + tie @ knot
    pts = {k: targets.points(ctx, r, got) for k, r in W["at"].items()}
    C = np.empty((n, 3))
    for (ats, off), g in W["held"].items():
        sel = np.flatnonzero(W["ride"] == g)
        C[sel] = np.mean([pts[k][sel] for k in ats], axis=0) + np.asarray(off, float)
    res = YN.plan(P, ts, A, C, P["step"], [targets.points(ctx, v["at"], got) for v in P["via"]])

    cu = thread.data
    o = {"interp": interp}
    pts = res["points"]
    w = [(cu, f"splines[0].points[{q}].co", c, keys, pts[:, q, c], o) for q in range(YN.POINTS) for c in range(3)]
    if P["width"]:
        from ...core import perform as PF
        w.append((cu, "bevel_depth", 0, keys, PF.eased_keys(ts, P["width"]), o))

    def vec(ob, path, v):
        w.extend((ob, path, c, keys, v[:, c], o) for c in range(v.shape[1]))

    if ball is not None:
        vec(ball, "location", res["ball"])
        vec(ball, "rotation_quaternion", YN.quats(res["rot"]))
        vec(ball, "scale", np.repeat(res["radius"][:, None], 3, 1))
    if bow is not None:
        vec(bow, "location", np.asarray(tied, float))
        vec(bow, "rotation_quaternion", YN.quats(tie))
    if bud is not None:
        fr0 = _frame(ctx, P["from"], got)
        vec(bud, "location", np.asarray(tied, float) + fr0 @ np.asarray(P["bud"]["at"], float))
        vec(bud, "rotation_quaternion", YN.quats(fr0))
    if beads:
        at, scale = YN.beads(P, ts, pts)
        for k, ob in enumerate(beads):
            vec(ob, "location", at[:, k])
            vec(ob, "scale", np.repeat(scale[:, k:k + 1], 3, 1))
    sc.key_many(w + _shown_keys(ctx, P, objs))                    # every key of the yarn in one write
    on = YN.shown(P, ts)
    sel = on if on.any() else np.ones(n, bool)
    return {"objects": [o.name for o in [root, *objs]], "materials": mats, "poses": n,
            "frames": [int(shown_f[0]), int(shown_f[-1])], "step": P["step"],
            "span_m": [round(float(res["span"][sel].min()), 3), round(float(res["span"][sel].max()), 3)],
            "length_m": [round(float(res["length"][sel].min()), 3), round(float(res["length"][sel].max()), 3)],
            "sag_m": [round(float(res["sag"][sel].min()), 3), round(float(res["sag"][sel].max()), 3)],
            "paid_m": round(float(res["paid"][sel].max()), 3),
            "ball_mm": [round(2000.0 * float(res["radius"][sel].max()), 1),
                        round(2000.0 * float(res["radius"][sel].min()), 1)],
            "snaps": res["snaps"]}


def run(ctx):
    entries = ctx.data.get("yarn", [])
    if isinstance(entries, dict):
        entries = [entries]
    if not entries:
        return {}
    coll = ctx.sc.make("collection", "Yarn")
    out = {}
    seen = set()
    for i, spec in enumerate(entries):
        try:
            P = YN.normalize(spec, i)
        except YN.YarnError as e:
            raise BuildError(str(e)) from None
        if P["name"] in seen:
            raise BuildError(f"yarn {i}: name {P['name']!r} is given twice")
        seen.add(P["name"])
        try:
            req = Request()
            W = _walk(ctx, P, req)
            out[P["name"]] = build_one(ctx, P, coll, W, req)
        except PT.TheatreError as e:
            raise BuildError(f"yarn {P['name']!r}: {e}") from None
        ctx.log("yarn", P["name"], out[P["name"]])
    return out
