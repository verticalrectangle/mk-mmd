"""stepped: the cast on twos (docs/design.md: Stepped motion). `[[stepped]] = {from, to, cast, fps = 12}` holds each named
member's whole motion for 1 / fps s at a time over its window: every animated object under the member's root (the root,
the armature and its bones, the hands' goals, the morphs' placeholder) and the shape keys of its meshes keep the pose of
the window's last step (mkmmd.core.stepped) until the next one, keyed CONSTANT from half a frame before each step so no
frame's shutter spans a step, while the cameras keep every frame. A VMD playing on an NLA strip (the motion stage's) is
held through the strip's own clock (Animated Strip Time, keyed to play as it did). It runs after everything that keys
the cast (pose, motion, perform, keys, sim, folds), so the hair steps with her, and so does the strap of what she wears
(its band plays from a point cache: the cache's own clock is held); a garment's cloth copy that Blender simulates does
not step, and a curve with modifiers (none of mk's own) is left as it is and counted."""
import numpy as np

from ... import scn
from ...core import stepped as STP
from .. import keys as K
from . import BuildError

AUTO_CLAMPED = 4             # handle type (RNA enum) of the keys a window adds


def _owners(m):
    """The datablocks that animate member `m`: every object under its root (the root too) and its meshes' shape keys."""
    root = m.root or m.arm
    if root is None:
        return []
    out = []
    for ob in [root, *root.children_recursive]:
        out.append(ob)
        if ob.type == "MESH" and ob.data.shape_keys is not None:
            out.append(ob.data.shape_keys)
    return out


def _clock(sc, strip):
    """An NLA strip's own time as its curve `strip_time` (Animated Strip Time), keyed to play as it did: its action's
    first frame at its start, its last at its end, linear between (mk's motion strips neither repeat nor run
    backward). Returns the curve as (owner, path, index)."""
    if not strip.use_animated_time:
        strip.use_animated_time = True
        sc.key(strip, "strip_time", 0, [strip.frame_start, strip.frame_end],
               [strip.action_frame_start, strip.action_frame_end], interp="LINEAR")
    return strip, "strip_time", 0


def _ridden_goals(m):
    """Her hands' goals and poles that are not under her root (a goal that rides a prop is parented to it)."""
    root = m.root or m.arm
    under = {ob.name for ob in [root, *root.children_recursive]} if root is not None else set()
    return [ob for pair in m.ik.values() for ob in pair if ob is not None and ob.name not in under]


def _curves(sc, m, windows):
    """[((owner, path, index), the windows it steps in)] of member `m`: every curve of the actions that move it, and
    the clock of each NLA strip that plays under it (a VMD's bones and morphs) with the windows that overlap the strip;
    with the windows that have `rides`, the curves of her goals that ride something outside her (their own keys on
    what they ride: a hand let go drops off it on her steps; what they ride still moves on every frame)."""
    out, seen = [], set()
    for owner in _owners(m):
        ad = owner.animation_data
        if ad is None:
            continue
        if ad.action is not None and ad.action.name not in seen:
            seen.add(ad.action.name)
            out += [((owner, fc.data_path, fc.array_index), windows) for fc in ad.action.fcurves]
        for track in ad.nla_tracks:
            for s in track.strips:
                over = [w for w in windows if w["from"] < s.frame_end and w["to"] > s.frame_start]
                if over:
                    out.append((_clock(sc, s), over))
    riding = [w for w in windows if w.get("rides")]
    for owner in _ridden_goals(m) if riding else ():
        ad = owner.animation_data
        if ad is not None and ad.action is not None and ad.action.name not in seen:
            seen.add(ad.action.name)
            out += [((owner, fc.data_path, fc.array_index), riding) for fc in ad.action.fcurves]
    return out


def _strap_clocks(ctx, name):
    """The point caches of the straps member `name` wears (the sim stage's Mesh Cache modifiers), each as the curve
    (owner, path, index) of the cache frame it shows, keyed to play as it did: the band then steps with its wearer
    instead of sliding on her between two of her poses. A worn prop's strap is the object `<prop>_strap` wear made
    (build/wear.py: `build_strap`), read off the scene: nothing kept in memory since pose is needed."""
    from .wear import spec_of
    out = []
    for spec in ctx.data.get("prop", []):
        w = spec_of(spec)
        ob = ctx.sc.objects.get(f"{spec['name']}_strap") if w and w[0] == name else None
        mc = next((m for m in ob.modifiers if m.type == "MESH_CACHE"), None) if ob is not None else None
        if mc is None:
            continue
        mc.play_mode, mc.time_mode = "CUSTOM", "FRAME"
        first, last = float(ctx.frames[0]), float(ctx.frames[-1])
        path = f'modifiers["{mc.name}"].eval_frame'
        K.set_fcurve(ob, path, 0, [first, last], [first - mc.frame_start, last - mc.frame_start], interp="LINEAR")
        out.append((ob, path, 0))
    return out


def _at(w):
    """The frames a window reads its curve on: each step's, then its end's (half a frame before `to`)."""
    return list(w["steps"]) + [w["to"] - 0.5]


def hold(owner, path, index, w):
    """Key the F-curve `owner`'s `path`[`index`] so it holds its value at each step of window `w` from half a frame
    before that step to half a frame before the next, and takes up its own curve again from half a frame before the
    window ends. The keys outside the window keep their values, interpolation and handles."""
    sc = scn.current()
    values = sc.curve(owner, path, index, _at(w))
    sc.put(owner, path, index, _held(sc.keys(owner, path, index), w, values))


def _held(cur, w, values):
    """The keys `cur` (mkmmd.scn.Keys) with window `w` held at `values` (each step's, then its end's): `hold`'s keys."""
    frames = np.asarray([s - 0.5 for s in w["steps"]] + [w["to"] - 0.5], np.float64)
    x = cur.frame
    keep = (x < frames[0] - 1e-6) | (x > frames[-1] + 1e-6)
    before = np.nonzero(x <= frames[-1] + 1e-6)[0]
    tail = int(cur.interpolation[before[-1]]) if len(before) else K.INTERP["LINEAR"]   # the closing key goes on as it did
    n = len(frames)
    values = np.asarray(values, np.float64)
    new_co = np.stack([frames, values], 1)
    interp = np.full(n, K.INTERP["CONSTANT"], np.uint8)
    interp[-1] = tail
    order = np.argsort(np.concatenate([x[keep], frames]), kind="stable")

    def cat(a, b):
        return np.concatenate([a[keep], b])[order]

    auto = np.full(n, AUTO_CLAMPED, np.uint8)
    return scn.Keys(cat(x, frames), cat(cur.value, values), cat(cur.interpolation, interp),
                    cat(cur.handle_left, new_co), cat(cur.handle_right, new_co), cur.extrapolation, cur.modifiers,
                    cur.mute, cat(cur.handle_left_type, auto), cat(cur.handle_right_type, auto),
                    cat(cur.easing, np.zeros(n, np.uint8)))


def _moved(cur, w):
    """Where a curve without Bezier segments reads differently once window `w` is held in `cur` (half-open, in frames):
    from the key before the window's first key to the key after its closing one."""
    x = cur.frame
    a = int(np.searchsorted(x, w["steps"][0] - 0.5 - 1e-6))
    c = int(np.searchsorted(x, w["to"] - 0.5 + 1e-6)) - 1
    return (x[a - 1] if a >= 1 else -np.inf), (x[c + 1] if c + 1 < len(x) else np.inf)


def hold_all(owner, path, index, ws, cur=None):
    """`hold` for each window of `ws` in order, a curve with no Bezier segment read and written once (the sim's chain
    bones: thousands of keys, a window each rewrote). Each window's values are read off the curve as it was (all the
    windows' frames in one `curve`): what `hold` reads after the windows before it, as none of them moved the curve
    where it reads (its steps and its end lie outside each earlier window's `_moved` span; with no Bezier segment no
    handle is read). Its keys, their interpolation and easing come out as `hold` makes them, and so does the curve on
    every frame; only the handles, which nothing reads, are those one update sets. A curve with a Bezier segment, or
    one an earlier window moved where a later one reads, is held one window after another. `cur`: the curve's keys
    when the caller has read them."""
    if len(ws) > 1:
        sc = scn.current()
        cur = cur if cur is not None else sc.keys(owner, path, index)
        if not (cur.interpolation == K.INTERP["BEZIER"]).any():
            at = [_at(w) for w in ws]
            ends = np.cumsum([0] + [len(a) for a in at])
            values = sc.curve(owner, path, index, [t for a in at for t in a])
            spans = []
            for j, w in enumerate(ws):
                if any(lo <= t < hi for lo, hi in spans for t in at[j]):
                    break
                cur = _held(cur, w, values[ends[j]:ends[j + 1]])
                spans.append(_moved(cur, w))
            else:
                sc.put(owner, path, index, cur)
                return
    for w in ws:
        hold(owner, path, index, w)


def run(ctx):
    entries = ctx.data.get("stepped", [])
    if not entries:
        return {}
    try:
        windows = STP.normalize(entries, list(ctx.cast), ctx.fps, ctx.frame0, ctx.end)
    except STP.StepError as e:
        raise BuildError(str(e)) from None
    todo, per = [], {}                                            # every member's curves, then its straps' clocks,
    for name, m in ctx.cast.items():                              # held in one call (in that order)
        mine = [w for w in windows if name in w["cast"]]
        if not mine:
            continue
        a = len(todo)
        todo += [(*curve, over) for curve, over in _curves(ctx.sc, m, mine)]
        b = len(todo)
        todo += [(*curve, mine) for curve in _strap_clocks(ctx, name)]
        per[name] = (mine, a, b, len(todo))
    got = ctx.sc.ext("stepped").hold(ctx.sc, todo)
    out = {}
    for name, (mine, a, b, c) in per.items():
        held, skipped = got[a:b].count("held"), got[a:b].count("modifiers")
        out[name] = {"windows": [[w["from"], w["to"] - 1] for w in mine], "poses": sum(len(w["steps"]) for w in mine),
                     "curves": held}
        if c > b:
            out[name]["straps"] = c - b
        if skipped:
            out[name]["curves_with_modifiers"] = skipped
        ctx.log("stepped", name, out[name]["windows"], out[name]["poses"], "poses over", held, "curves")
    return out
