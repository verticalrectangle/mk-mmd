"""stepped: the cast on twos (docs/design.md: Stepped motion). `[[stepped]] = {from, to, cast, fps = 12}` holds each named
member's whole motion for 1 / fps s at a time over its window: every animated object under the member's root (the root,
the armature and its bones, the hands' goals, the morphs' placeholder) and the shape keys of its meshes keep the pose of
the window's last step (mkmmd.core.stepped) until the next one, keyed CONSTANT from half a frame before each step so no
frame's shutter spans a step, while the cameras keep every frame. A VMD playing on an NLA strip (the motion stage's) is
held through the strip's own clock (Animated Strip Time, keyed to play as it did). It runs after everything that keys
the cast (pose, motion, perform, keys, sim, folds), so the hair steps with her, and so does the strap of what she wears
(its band plays from a point cache: the cache's own clock is held); a garment's cloth copy that Blender simulates does
not step, and a curve with modifiers (none of mk's own) is left as it is and counted."""
import bpy
import numpy as np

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


def _clock(strip):
    """An NLA strip's own time as an fcurve (Animated Strip Time), keyed to play as it did: its action's first frame at
    its start, its last at its end, linear between (mk's motion strips neither repeat nor run backward)."""
    if not strip.use_animated_time:
        strip.use_animated_time = True
        kp = strip.fcurves.find("strip_time").keyframe_points
        kp.clear()
        kp.add(2)
        kp.foreach_set("co", [strip.frame_start, strip.action_frame_start, strip.frame_end, strip.action_frame_end])
        kp.foreach_set("interpolation", [K.INTERP["LINEAR"]] * 2)
    fc = strip.fcurves.find("strip_time")
    fc.update()
    return fc


def _curves(m, windows):
    """[(fcurve, the windows it steps in)] of member `m`: every curve of the actions that move it, and the clock of
    each NLA strip that plays under it (a VMD's bones and morphs) with the windows that overlap the strip."""
    out, seen = [], set()
    for owner in _owners(m):
        ad = owner.animation_data
        if ad is None:
            continue
        if ad.action is not None and ad.action.name not in seen:
            seen.add(ad.action.name)
            out += [(fc, windows) for fc in ad.action.fcurves]
        for track in ad.nla_tracks:
            for s in track.strips:
                over = [w for w in windows if w["from"] < s.frame_end and w["to"] > s.frame_start]
                if over:
                    out.append((_clock(s), over))
    return out


def _strap_clocks(ctx, name):
    """The point caches of the straps member `name` wears (the sim stage's Mesh Cache modifiers), each as an fcurve of
    the cache frame it shows, keyed to play as it did: the band then steps with its wearer instead of sliding on her
    between two of her poses."""
    out = []
    for prop in ctx.props.values():
        worn = getattr(prop, "worn", None) or {}
        st = worn.get("strap")
        ob = bpy.data.objects.get(st["object"]) if st and worn.get("cast") == name else None
        mc = next((m for m in ob.modifiers if m.type == "MESH_CACHE"), None) if ob is not None else None
        if mc is None:
            continue
        mc.play_mode, mc.time_mode = "CUSTOM", "FRAME"
        first, last = float(ctx.frames[0]), float(ctx.frames[-1])
        path = f'modifiers["{mc.name}"].eval_frame'
        K.set_fcurve(ob, path, 0, [first, last], [first - mc.frame_start, last - mc.frame_start], interp="LINEAR")
        out.append(ob.animation_data.action.fcurves.find(path))
    return out


def _get(kp, name, width):
    a = np.empty(len(kp) * width, np.float64 if name in ("co", "handle_left", "handle_right") else np.int32)
    kp.foreach_get(name, a)
    return a.reshape(-1, width) if width > 1 else a


def hold(fc, w):
    """Key the fcurve so it holds its value at each step of window `w` from half a frame before that step to half a frame
    before the next, and takes up its own curve again from half a frame before the window ends. The keys outside the
    window keep their values, interpolation and handles."""
    kp = fc.keyframe_points
    steps = w["steps"]
    values = [fc.evaluate(s) for s in steps] + [fc.evaluate(w["to"] - 0.5)]
    _write(fc, _held(_keys(kp), w, values))


KEY_ROWS = (("co", 2), ("handle_left", 2), ("handle_right", 2), ("interpolation", 1), ("handle_left_type", 1),
            ("handle_right_type", 1), ("easing", 1))


def _keys(kp):
    return {name: _get(kp, name, width) for name, width in KEY_ROWS}


def _held(cur, w, values):
    """The keys `cur` (KEY_ROWS arrays) with window `w` held at `values` (each step's, then its end's): `hold`'s keys."""
    steps = w["steps"]
    frames = np.asarray([s - 0.5 for s in steps] + [w["to"] - 0.5], np.float64)
    co = cur["co"]
    keep = (co[:, 0] < frames[0] - 1e-6) | (co[:, 0] > frames[-1] + 1e-6)
    before = np.nonzero(co[:, 0] <= frames[-1] + 1e-6)[0]
    tail = int(cur["interpolation"][before[-1]]) if len(before) else K.INTERP["LINEAR"]   # the closing key goes on as it did
    n = len(frames)
    new_co = np.stack([frames, np.asarray(values, np.float64)], 1)
    rows = {"co": (co[keep], new_co), "handle_left": (cur["handle_left"][keep], new_co),
            "handle_right": (cur["handle_right"][keep], new_co),
            "interpolation": (cur["interpolation"][keep],
                              np.asarray([K.INTERP["CONSTANT"]] * (n - 1) + [tail], np.int32)),
            "handle_left_type": (cur["handle_left_type"][keep], np.full(n, AUTO_CLAMPED, np.int32)),
            "handle_right_type": (cur["handle_right_type"][keep], np.full(n, AUTO_CLAMPED, np.int32)),
            "easing": (cur["easing"][keep], np.zeros(n, np.int32))}
    order = np.argsort(np.concatenate([co[keep][:, 0], frames]), kind="stable")
    return {name: np.concatenate([a, b])[order] for name, (a, b) in rows.items()}


def _write(fc, cur):
    kp = fc.keyframe_points
    kp.clear()
    kp.add(len(cur["co"]))
    for name, a in cur.items():
        kp.foreach_set(name, a.ravel())
    fc.update()


def _moved(cur, w):
    """Where a curve without Bezier segments reads differently once window `w` is held in `cur` (half-open, in frames):
    from the key before the window's first key to the key after its closing one."""
    x = cur["co"][:, 0]
    a = int(np.searchsorted(x, w["steps"][0] - 0.5 - 1e-6))
    c = int(np.searchsorted(x, w["to"] - 0.5 + 1e-6)) - 1
    return (x[a - 1] if a >= 1 else -np.inf), (x[c + 1] if c + 1 < len(x) else np.inf)


def hold_all(fc, ws):
    """`hold` for each window of `ws` in order, a curve with no Bezier segment read and written once (the sim's chain
    bones: thousands of keys, a window each rewrote). Each window's values are read off the curve as it was: what
    `hold` reads after the windows before it, as none of them moved the curve where it reads (its steps and its end
    lie outside each earlier window's `_moved` span; with no Bezier segment no handle is read). Its keys, their
    interpolation and easing come out as `hold` makes them, and so does the curve on every frame; only the handles,
    which nothing reads, are those one fc.update() sets. A curve with a Bezier segment, or one an earlier window moved
    where a later one reads, is held one window after another."""
    cur = _keys(fc.keyframe_points) if len(ws) > 1 else None
    if cur is not None and not (cur["interpolation"] == K.INTERP["BEZIER"]).any():
        spans = []
        for w in ws:
            at = list(w["steps"]) + [w["to"] - 0.5]
            if any(lo <= t < hi for lo, hi in spans for t in at):
                break
            cur = _held(cur, w, [fc.evaluate(t) for t in at])
            spans.append(_moved(cur, w))
        else:
            _write(fc, cur)
            return
    for w in ws:
        hold(fc, w)


def run(ctx):
    entries = ctx.data.get("stepped", [])
    if not entries:
        return {}
    try:
        windows = STP.normalize(entries, list(ctx.cast), ctx.fps, ctx.frame0, ctx.end)
    except STP.StepError as e:
        raise BuildError(str(e)) from None
    out = {}
    for name, m in ctx.cast.items():
        mine = [w for w in windows if name in w["cast"]]
        if not mine:
            continue
        held, skipped = 0, 0
        for fc, over in _curves(m, mine):
            if not len(fc.keyframe_points):
                continue
            if len(fc.modifiers):
                skipped += 1
                continue
            hold_all(fc, over)
            held += 1
        straps = _strap_clocks(ctx, name)
        for fc in straps:
            hold_all(fc, mine)
        out[name] = {"windows": [[w["from"], w["to"] - 1] for w in mine], "poses": sum(len(w["steps"]) for w in mine),
                     "curves": held}
        if straps:
            out[name]["straps"] = len(straps)
        if skipped:
            out[name]["curves_with_modifiers"] = skipped
        ctx.log("stepped", name, out[name]["windows"], out[name]["poses"], "poses over", held, "curves")
    return out
