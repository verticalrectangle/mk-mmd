"""NLA cases for mkr-rig's `nla` module: objects, pose bones and shape keys animated through NLA strips, the values
read from Blender's evaluated datablocks frame by frame.

Run: bl -b --factory-startup --python nla_cases.py -- OUTDIR

Seeded: writes the same cases again. Each OUTDIR/<group>.json is {"cases": [case, ...]}, a case being
{"name", "channels": [{"path", "index", "stored", "default"?}],
 "actions": {name: [{"path", "index", "extrapolation", "keys": [[frame, value], ...]}]},  (linear keys)
 "anim": {"action", "blend", "influence", "extrapolation", "use_nla", "use_tweak_mode"},
 "tracks": [{"name", "mute", "solo", "strips": [{every setting as Blender holds it, "action",
             "controls": {"influence"|"strip_time": [[frame, value], ...]}}]}],  (bottom to top)
 "frames": [...], "values": [[one per channel] per frame]}.
A frame is the 32-bit scene time Blender evaluates (`frame + subframe`); a strip's control curves are recorded at
every case frame and at the strip's ends; `stored` is the channel's value before any evaluation; `default` is given
for a custom property (its UI default, 0 without one), the one default a property's path does not tell.

The repository keeps it trimmed and compacted: run `python mkr/mkr-rig/tests/trim_cases.py nla` after it.
"""

import json
import math
import os
import random
import struct
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]
os.makedirs(OUT, exist_ok=True)
rng = random.Random(20261204)
sc = bpy.context.scene


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def scene_time(f):
    """`frame_set`'s arguments for `f` and the 32-bit time Blender then evaluates."""
    whole = math.floor(f)
    sub = f32(f - whole)
    return whole, sub, f32(whole + sub)


# --- owners -------------------------------------------------------------------------------------------------------

OBJECT = {
    "location": [0.4, -0.7, 1.3],
    "rotation_euler": [0.1, -0.2, 0.3],
    "rotation_quaternion": [0.3, 0.4, 0.5, 0.6],
    "rotation_axis_angle": [0.2, 0.3, 0.4, 0.5],
    "scale": [1.5, 0.8, 2.0],
    '["cp"]': 3.0,  # UI default 0.25
    '["cq"]': 2.5,  # no UI data
}
BONE = {
    "location": [0.4, -0.7, 1.3],
    "rotation_quaternion": [0.3, 0.4, 0.5, 0.6],
    "rotation_euler": [0.1, -0.2, 0.3],
    "scale": [1.5, 0.8, 2.0],
    '["bp"]': 1.5,
}


def new_object(name):
    o = bpy.data.objects.new(name, None)
    sc.collection.objects.link(o)
    for k, v in OBJECT.items():
        if k.startswith('["'):
            o[k[2:-2]] = v
        else:
            setattr(o, k, v)
    o.id_properties_ui("cp").update(default=0.25)
    o.animation_data_create()
    return o, o


def new_bones(name):
    arm = bpy.data.armatures.new(name)
    o = bpy.data.objects.new(name, arm)
    sc.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT")
    for i, b in enumerate(["bn_a", "bn_b"]):
        eb = arm.edit_bones.new(b)
        eb.head, eb.tail = (i, 0, 0), (i, 1, 0)
    bpy.ops.object.mode_set(mode="OBJECT")
    for b in ["bn_a", "bn_b"]:
        pb = o.pose.bones[b]
        for k, v in BONE.items():
            if k.startswith('["'):
                pb[k[2:-2]] = v
            else:
                setattr(pb, k, v)
    o.animation_data_create()
    return o, o


def new_keys(name):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    o = bpy.data.objects.new(name, me)
    sc.collection.objects.link(o)
    o.shape_key_add(name="Basis")
    for k, v in [("k_a", 0.6), ("k_b", 0.35)]:
        kb = o.shape_key_add(name=k)
        kb.slider_min, kb.slider_max, kb.value = -10.0, 10.0, v
    key = me.shape_keys
    key.animation_data_create()
    return o, key


OWNERS = {"object": new_object, "bones": new_bones, "keys": new_keys}


def channel_paths(kind, which):
    """The channels `which` names (`"loc"`, `"quat"`... or a full path) of an owner kind as (path, index)."""
    out = []
    for w in which:
        if isinstance(w, tuple):
            out.append(w)
            continue
        if kind == "object":
            table = {"loc": ("location", 3), "eul": ("rotation_euler", 3), "quat": ("rotation_quaternion", 4),
                     "aa": ("rotation_axis_angle", 4), "scale": ("scale", 3), "cp": ('["cp"]', 1),
                     "cq": ('["cq"]', 1)}
            path, n = table[w]
            out += [(path, i) for i in range(n)]
        elif kind == "bones":
            for b in ["bn_a", "bn_b"]:
                table = {"loc": ("location", 3), "eul": ("rotation_euler", 3), "quat": ("rotation_quaternion", 4),
                         "scale": ("scale", 3), "cp": ('["bp"]', 1)}
                path, n = table[w]
                full = f'pose.bones["{b}"]' + ("" if path.startswith("[") else ".") + path
                out += [(full, i) for i in range(n)]
        else:
            out += [(f'key_blocks["{k}"].value', 0) for k in ["k_a", "k_b"]]
    return out


def is_array(owner_id, path):
    v = owner_id.path_resolve(path)
    return hasattr(v, "__len__")


def read(owner_id, path, index):
    v = owner_id.path_resolve(path)
    return float(v[index]) if hasattr(v, "__len__") else float(v)


# --- actions and strips -------------------------------------------------------------------------------------------

def make_action(name, chans, span=(1.0, 11.0), nkeys=(2, 4), ranges=None):
    """An action keying `chans` [(path, index)] with linear keys over `span`, random values and extrapolation."""
    a = bpy.data.actions.new(name)
    for path, index in chans:
        fc = a.fcurves.new(path, index=index)
        n = rng.randint(*nkeys)
        lo, hi = (ranges or {}).get((path, index), span)
        xs = sorted({round(lo + (hi - lo) * k / (n - 1), 3) for k in range(n)})
        if "scale" in path:
            vr = (0.4, 2.5)
        elif "quaternion" in path or "axis_angle" in path:
            vr = (-1.0, 1.0)
        elif path.endswith(".influence"):
            vr = (0.1, 0.9)
        elif "key_blocks" in path:
            vr = (-0.5, 1.5)
        else:
            vr = (-2.0, 2.0)
        for x in xs:
            fc.keyframe_points.insert(x, rng.uniform(*vr)).interpolation = "LINEAR"
        fc.extrapolation = rng.choice(["CONSTANT", "LINEAR"])
    return a


def ramp_action(name, path="location", index=0, a=1.0, b=11.0):
    """One linear channel, value -2 + 0.5 (frame - 1) extrapolated linearly: its value tells the action frame."""
    act = bpy.data.actions.new(name)
    fc = act.fcurves.new(path, index=index)
    for x in (a, b):
        fc.keyframe_points.insert(x, -2.0 + 0.5 * (x - 1.0)).interpolation = "LINEAR"
    fc.extrapolation = "LINEAR"
    return act


def put_strip(track, action, start, scale=1.0, repeat=1.0, action_range=None, blend="REPLACE", extrapolation="HOLD",
              blend_in=0.0, blend_out=0.0, auto_blend=False, reverse=False, mute=False, influence=None,
              strip_time=None, cyclic=False):
    """A strip set as the UI would: `influence`/`strip_time` are control keys [(frame, value, interpolation)] (the
    strip's own frames when given as fractions of its length: `("rel", t, value, interp)`)."""
    s = track.strips.new(f"{action.name}@{start}", int(math.floor(start)), action)
    if action_range is not None:
        s.action_frame_start, s.action_frame_end = action_range
    s.scale = scale
    s.repeat = repeat
    s.frame_start_ui = start
    s.use_auto_blend = False
    s.blend_in, s.blend_out = blend_in, blend_out
    s.use_auto_blend = auto_blend
    s.blend_type = blend
    s.extrapolation = extrapolation
    s.use_reverse = reverse
    s.mute = mute
    for prop, keys, flag in [("influence", influence, "use_animated_influence"),
                             ("strip_time", strip_time, "use_animated_time")]:
        if keys is None:
            continue
        setattr(s, flag, True)
        fc = s.fcurves.find(prop)
        fc.keyframe_points.clear()
        for k in keys:
            if k[0] == "rel":
                _, t, v, ip = k
                x = s.frame_start + t * (s.frame_end - s.frame_start)
            else:
                x, v, ip = k
            fc.keyframe_points.insert(x, v, options={"FAST"}).interpolation = ip
        fc.extrapolation = "LINEAR" if prop == "strip_time" else "CONSTANT"
        fc.update()
    s.use_animated_time_cyclic = cyclic
    return s


STRIP_FIELDS = ["frame_start", "frame_end", "action_frame_start", "action_frame_end", "scale", "repeat", "blend_type",
                "extrapolation", "blend_in", "blend_out", "use_auto_blend", "influence", "use_animated_influence",
                "strip_time", "use_animated_time", "use_animated_time_cyclic", "use_reverse", "mute",
                "use_sync_length"]


def interesting(ad, lo, hi, n_random):
    """Frames around every strip's ends, blends and cycles, and random ones in [lo, hi]."""
    fs = set()
    for t in ad.nla_tracks:
        for s in t.strips:
            a, b = s.frame_start, s.frame_end
            for x in (a, b, a + s.blend_in, b - s.blend_out, (a + b) / 2):
                fs.update([x, x - 0.5, x + 0.5, x - 0.01, x + 0.01])
            cyc = (s.action_frame_end - s.action_frame_start) * s.scale
            k = 1
            while cyc > 0 and a + k * cyc < b and k < 8:
                fs.update([a + k * cyc, a + k * cyc - 0.25, a + k * cyc + 0.25])
                k += 1
    if ad.action is not None:
        a, b = ad.action.frame_range
        fs.update([a - 1, a, a + 0.5, b, b + 0.5, b + 1])
    fs.update(rng.uniform(lo, hi) for _ in range(n_random))
    fs.update(float(x) for x in range(int(math.floor(lo)), int(math.ceil(hi)) + 1, 3))
    return sorted(fs)


def record(name, owner_id, ad, which_channels, frames=None, lo=None, hi=None, n_random=25, kind=None):
    chans = channel_paths(kind, which_channels)
    if lo is None:
        ends = [x for t in ad.nla_tracks for s in t.strips for x in (s.frame_start, s.frame_end)]
        if ad.action is not None:
            ends += list(ad.action.frame_range)
        lo, hi = min(ends) - 6.0, max(ends) + 6.0
    if frames is None:
        frames = interesting(ad, lo, hi, n_random)
    times = sorted({scene_time(f) for f in frames}, key=lambda t: t[2])
    channels = []
    for path, index in chans:
        c = {"path": path, "index": index, "stored": read(owner_id, path, index)}
        if path.endswith('["cp"]'):
            c["default"] = 0.25
        elif path.endswith('["cq"]') or path.endswith('["bp"]'):
            c["default"] = 0.0
        channels.append(c)
    used = set()
    if ad.action is not None:
        used.add(ad.action)
    tracks = []
    for t in ad.nla_tracks:
        strips = []
        for s in t.strips:
            d = {k: getattr(s, k) for k in STRIP_FIELDS}
            d["type"] = s.type
            d["name"] = s.name
            d["action"] = s.action.name if s.action else None
            used.add(s.action)
            ctl = {}
            for fc in s.fcurves:
                pts = sorted({x for (_, _, x) in times} | {s.frame_start, s.frame_end})
                ctl[fc.data_path] = [[x, fc.evaluate(x)] for x in pts]
            d["controls"] = ctl
            strips.append(d)
        tracks.append({"name": t.name, "mute": t.mute, "solo": t.is_solo, "strips": strips})
    actions = {}
    for a in sorted(used, key=lambda a: a.name):
        actions[a.name] = [{"path": fc.data_path, "index": fc.array_index, "extrapolation": fc.extrapolation,
                            "keys": [[k.co[0], k.co[1]] for k in fc.keyframe_points]} for fc in a.fcurves]
    anim = {"action": ad.action.name if ad.action else None, "blend": ad.action_blend_type,
            "influence": ad.action_influence, "extrapolation": ad.action_extrapolation, "use_nla": ad.use_nla,
            "use_tweak_mode": ad.use_tweak_mode}
    values = []
    for whole, sub, t in times:
        sc.frame_set(whole, subframe=sub)
        dg = bpy.context.evaluated_depsgraph_get()
        ev = owner_id.evaluated_get(dg)
        values.append([read(ev, p, i) for p, i in chans])
    for ob in list(sc.collection.objects):  # done with: later cases need not evaluate it
        sc.collection.objects.unlink(ob)
    return {"name": name, "channels": channels, "actions": actions, "anim": anim, "tracks": tracks,
            "frames": [t for _, _, t in times], "values": values}


counter = [0]


def owner(kind):
    counter[0] += 1
    return OWNERS[kind](f"{kind}_{counter[0]}")


groups = {}

# --- time: one strip, the time mapping -----------------------------------------------------------------------------
cases = []
TIME = [
    ("plain", dict()),
    ("scaled_repeat", dict(scale=0.37, repeat=2.5)),
    ("scaled_repeat_reversed", dict(scale=0.37, repeat=2.5, reverse=True, extrapolation="HOLD_FORWARD")),
    ("stretched_part", dict(scale=2.3, repeat=0.6, extrapolation="NOTHING")),
    ("repeat_whole", dict(repeat=2.0)),
    ("repeat_whole_reversed", dict(repeat=2.0, reverse=True)),
    ("repeat_whole_scaled", dict(repeat=3.0, scale=0.37)),
    ("cut_fractional", dict(start=20.3, action_range=(3.25, 8.5), scale=1.7, repeat=1.5)),
    ("cut_reversed_nothing", dict(start=-4.6, action_range=(2.5, 9.75), scale=0.61, repeat=1.8, reverse=True,
                                  extrapolation="NOTHING")),
    ("blends", dict(scale=0.37, repeat=2.5, blend_in=1.25, blend_out=0.8)),
    ("blends_forward", dict(start=12.5, blend_in=4.0, blend_out=2.5, extrapolation="HOLD_FORWARD")),
    ("blends_nothing", dict(blend_in=3.0, blend_out=3.0, extrapolation="NOTHING", repeat=1.4)),
    ("blend_in_long", dict(repeat=2.0, blend_in=15.0, blend_out=4.0)),
]
for i in range(8):
    TIME.append((f"random_{i}", dict(
        start=round(rng.uniform(-20, 40), 2), scale=round(rng.uniform(0.2, 3.0), 3),
        repeat=round(rng.uniform(0.3, 3.5), 3), reverse=rng.random() < 0.4,
        action_range=(round(rng.uniform(-3, 4), 2), round(rng.uniform(6, 14), 2)) if rng.random() < 0.6 else None,
        extrapolation=rng.choice(["HOLD", "HOLD_FORWARD", "NOTHING"]),
        blend_in=round(rng.uniform(0, 2), 2) if rng.random() < 0.5 else 0.0,
        blend_out=round(rng.uniform(0, 2), 2) if rng.random() < 0.5 else 0.0)))
for name, kw in TIME:
    o, oid = owner("object")
    act = ramp_action(f"time_{name}")
    put_strip(o.animation_data.nla_tracks.new(), act, kw.pop("start", 20.0), **kw)
    cases.append(record(f"time_{name}", oid, o.animation_data, [("location", 0), ("location", 1)], kind="object",
                        n_random=40))
groups["time"] = cases

# --- controls: animated influence and strip time -------------------------------------------------------------------
cases = []
CONTROLS = [
    ("influence_linear_clamped", dict(influence=[("rel", 0.0, -0.5, "LINEAR"), ("rel", 1.0, 1.5, "LINEAR")])),
    ("influence_ignores_blends", dict(blend_in=3.0, blend_out=2.0, extrapolation="HOLD_FORWARD",
                                      influence=[("rel", 0.0, 0.2, "LINEAR"), ("rel", 1.0, 0.7, "LINEAR")])),
    ("influence_bezier_nothing", dict(extrapolation="NOTHING", influence=[
        ("rel", 0.0, 0.0, "BEZIER"), ("rel", 0.3, 0.6, "BEZIER"), ("rel", 0.8, 0.6, "BEZIER"),
        ("rel", 1.0, 0.0, "BEZIER")])),
    ("time_backwards", dict(strip_time=[("rel", 0.0, 9.0, "LINEAR"), ("rel", 1.0, 2.5, "LINEAR")])),
    ("time_fast", dict(strip_time=[("rel", 0.0, 1.0, "LINEAR"), ("rel", 1.0, 31.0, "LINEAR")],
                       extrapolation="HOLD_FORWARD")),
    ("time_cyclic", dict(strip_time=[("rel", 0.0, 1.0, "LINEAR"), ("rel", 1.0, 31.0, "LINEAR")], cyclic=True)),
    ("time_cyclic_negative", dict(strip_time=[("rel", 0.0, -3.0, "LINEAR"), ("rel", 1.0, 17.0, "LINEAR")],
                                  cyclic=True)),
    ("time_cyclic_backwards", dict(strip_time=[("rel", 0.0, 25.0, "LINEAR"), ("rel", 1.0, -8.0, "LINEAR")],
                                   cyclic=True, extrapolation="NOTHING")),
    ("time_ignores_scale", dict(scale=0.37, repeat=2.5, reverse=True, extrapolation="NOTHING",
                                strip_time=[("rel", 0.0, -3.0, "LINEAR"), ("rel", 1.0, 17.0, "LINEAR")])),
    ("time_cut_cyclic", dict(action_range=(3.25, 8.5), cyclic=True, start=20.3,
                             strip_time=[("rel", 0.0, 2.0, "LINEAR"), ("rel", 0.5, 12.0, "LINEAR"),
                                         ("rel", 1.0, 4.0, "LINEAR")])),
    ("time_stepped", dict(strip_time=[("rel", 0.0, 1.0, "CONSTANT"), ("rel", 0.25, 3.5, "CONSTANT"),
                                      ("rel", 0.5, 6.0, "CONSTANT"), ("rel", 0.75, 8.5, "CONSTANT"),
                                      ("rel", 1.0, 11.0, "CONSTANT")])),
    ("both", dict(blend_in=2.0, scale=1.3, influence=[("rel", 0.0, 0.1, "LINEAR"), ("rel", 1.0, 0.9, "LINEAR")],
                  strip_time=[("rel", 0.0, 4.0, "LINEAR"), ("rel", 1.0, 9.0, "LINEAR")])),
]
for name, kw in CONTROLS:
    o, oid = owner("object")
    act = ramp_action(f"ctl_{name}")
    put_strip(o.animation_data.nla_tracks.new(), act, kw.pop("start", 20.0), **kw)
    cases.append(record(f"controls_{name}", oid, o.animation_data, [("location", 0)], kind="object", n_random=40))
groups["controls"] = cases

# --- tracks: which strip of a track plays, mute, solo, overlapping tracks -------------------------------------------
cases = []
EXT = ["HOLD", "HOLD_FORWARD", "NOTHING"]
for e1 in EXT:
    for e2 in EXT:
        o, oid = owner("object")
        t = o.animation_data.nla_tracks.new()
        put_strip(t, ramp_action("gap_a"), 20.0, extrapolation=e1)
        put_strip(t, ramp_action("gap_b", a=-3.0, b=8.0), 40.5, scale=0.8, extrapolation=e2)
        cases.append(record(f"gap_{e1}_{e2}", oid, o.animation_data, [("location", 0)], kind="object"))


def three(name, mutes, exts, touching=False):
    o, oid = owner("object")
    t = o.animation_data.nla_tracks.new()
    starts = [20.0, 30.0, 40.0] if touching else [20.0, 40.0, 60.0]
    for k, (m, e, st) in enumerate(zip(mutes, exts, starts)):
        put_strip(t, ramp_action(f"three_{k}", a=1.0 + 3 * k, b=11.0 + 3 * k), st, extrapolation=e, mute=m)
    cases.append(record(name, oid, o.animation_data, [("location", 0)], kind="object"))


three("middle_muted", [False, True, False], ["HOLD_FORWARD", "HOLD_FORWARD", "HOLD"])
three("first_muted", [True, False, False], ["HOLD", "HOLD", "NOTHING"])
three("last_muted", [False, False, True], ["HOLD", "NOTHING", "HOLD_FORWARD"])
three("touching", [False, False, False], ["HOLD", "HOLD_FORWARD", "NOTHING"], touching=True)
three("touching_middle_muted", [False, True, False], ["NOTHING", "NOTHING", "HOLD_FORWARD"], touching=True)

# Two tracks overlapping, the upper at 0.3; channels the upper's action lacks pass through.
for k, (blend, auto) in enumerate([("REPLACE", False), ("REPLACE", True), ("ADD", False), ("COMBINE", True)]):
    o, oid = owner("object")
    ch = channel_paths("object", ["loc", "eul"])
    lo_act = make_action(f"over_lo_{k}", ch)
    hi_act = make_action(f"over_hi_{k}", [c for c in ch if c[1] != 1])
    put_strip(o.animation_data.nla_tracks.new(), lo_act, 20.0, scale=1.4, extrapolation="HOLD")
    put_strip(o.animation_data.nla_tracks.new(), hi_act, 27.25, blend=blend, extrapolation="NOTHING", auto_blend=auto,
              influence=None if auto else [("rel", 0.0, 0.3, "LINEAR"), ("rel", 1.0, 0.3, "LINEAR")])
    cases.append(record(f"overlap_{blend}_{'auto' if auto else 'infl'}", oid, o.animation_data, ["loc", "eul"],
                        kind="object"))

# Mute and solo: a channel only on an unevaluated track keeps its stored value.
SOLO = [("track_muted", [(True, False), (False, False)]), ("both_muted", [(True, False), (True, False)]),
        ("upper_solo", [(False, False), (False, True)]), ("lower_solo_muted", [(True, True), (False, False)]),
        ("lone_solo_muted", [(True, True)]), ("strips_muted", None)]
for name, flags in SOLO:
    for with_action in (False, True):
        o, oid = owner("object")
        acts = [make_action(f"solo_x_{name}", [("location", 0), ("location", 2)]),
                make_action(f"solo_y_{name}", [("location", 1), ("location", 2)])]
        for k, (mute, solo) in enumerate(flags or [(False, False), (False, False)]):
            t = o.animation_data.nla_tracks.new()
            put_strip(t, acts[k], 20.0 + 3 * k, extrapolation="NOTHING", mute=flags is None)
            t.mute = mute
            t.is_solo = solo
        if with_action:
            ad = o.animation_data
            ad.action = make_action(f"solo_t_{name}", [("location", 0), ("rotation_euler", 0)], span=(15.0, 25.0))
            ad.action_influence, ad.action_extrapolation = 0.3, "NOTHING"
        cases.append(record(f"{name}{'_action' if with_action else ''}", oid, o.animation_data, ["loc", "eul"],
                            kind="object"))
groups["tracks"] = cases

# --- blend: every mode over a lower strip and over the defaults, every kind of channel -----------------------------
cases = []
MODES = ["REPLACE", "ADD", "SUBTRACT", "MULTIPLY", "COMBINE"]
BLEND_FRAMES = [10.0, 19.5, 20.0, 21.25, 22.0, 23.7, 25.0, 26.5, 28.125, 29.9, 31.0, 32.0, 33.3, 40.0]
for kind, which in [("object", ["loc", "eul", "quat", "aa", "scale", "cp", "cq"]),
                    ("bones", ["loc", "quat", "eul", "scale", "cp"]), ("keys", ["k"])]:
    for mode in MODES:
        for over in ("lower", "defaults"):
            o, oid = owner(kind)
            ch = channel_paths(kind, which)
            ad = oid.animation_data
            upper_ch = ch
            if over == "lower":
                put_strip(ad.nla_tracks.new(), make_action(f"bl_lo_{kind}_{mode}", ch), 20.0,
                          blend=rng.choice(MODES), extrapolation="HOLD")
                # partial channels on the upper strip: a quaternion with some components only
                upper_ch = [c for c in ch if not (c[0].endswith("rotation_quaternion") and c[1] in (0, 3))
                            and not (c[0].endswith("rotation_euler") and c[1] == 2)]
            put_strip(ad.nla_tracks.new(), make_action(f"bl_hi_{kind}_{mode}", upper_ch), 22.0, blend=mode,
                      extrapolation="NOTHING", influence=[("rel", 0.0, 0.3, "LINEAR"), ("rel", 1.0, 0.8, "LINEAR")])
            cases.append(record(f"{kind}_{mode}_over_{over}", oid, ad, which, kind=kind, frames=BLEND_FRAMES))
# A constraint's influence (object and pose bone) keyed on a NOTHING strip: its default (0, not the 1 a new
# constraint has).
for kind, path in [("object", 'constraints["c"].influence'), ("bones", 'pose.bones["bn_a"].constraints["c"].influence')]:
    o, oid = owner(kind)
    con = (o if kind == "object" else o.pose.bones["bn_a"]).constraints.new("COPY_LOCATION")
    con.name, con.influence = "c", 0.6
    ad = o.animation_data
    put_strip(ad.nla_tracks.new(), make_action(f"bl_con_{kind}", [(path, 0)]), 20.0, extrapolation="NOTHING",
              blend_in=2.0)
    cases.append(record(f"constraint_influence_{kind}", oid, ad, [(path, 0)], kind=kind, frames=BLEND_FRAMES))
# A partial quaternion alone (the other components from the defaults) and a lower strip of each mode alone.
for mode in MODES:
    o, oid = owner("object")
    ad = o.animation_data
    put_strip(ad.nla_tracks.new(), make_action(f"bl_part_{mode}", [("rotation_quaternion", 1),
                                                                     ("rotation_quaternion", 2),
                                                                     ("rotation_euler", 0), ("scale", 1)]),
              20.0, blend=mode, extrapolation="NOTHING")
    cases.append(record(f"partial_{mode}", oid, ad, ["quat", "eul", "scale"], kind="object", frames=BLEND_FRAMES))
groups["blend"] = cases

# --- action: the animation data's own action above the tracks ------------------------------------------------------
cases = []
for mode in MODES:
    for ext in EXT:
        o, oid = owner("object")
        ad = o.animation_data
        ch = channel_paths("object", ["loc", "quat", "scale"])
        put_strip(ad.nla_tracks.new(), make_action(f"act_lo_{mode}_{ext}", ch), 20.0, extrapolation="HOLD")
        ad.action = make_action(f"act_{mode}_{ext}", [c for c in ch if c != ("location", 2)], span=(5.0, 15.0))
        ad.action_blend_type, ad.action_extrapolation, ad.action_influence = mode, ext, 0.3
        cases.append(record(f"action_{mode}_{ext}", oid, ad, ["loc", "quat", "scale"], kind="object", n_random=15))
ACTION_MISC = ["no_tracks", "use_nla_off", "empty_track", "all_muted", "key_ranges", "one_key", "manual_range"]
for name in ACTION_MISC:
    o, oid = owner("object")
    ad = o.animation_data
    if name != "no_tracks":
        t = ad.nla_tracks.new()
        if name != "empty_track":
            put_strip(t, make_action(f"misc_lo_{name}", [("location", 0), ("location", 1)]), 20.0,
                      extrapolation="HOLD_FORWARD")
        t.mute = name == "all_muted"
    ranges = None
    if name == "key_ranges":
        ranges = {("location", 0): (5.0, 15.0), ("location", 2): (2.5, 9.0)}
    act = make_action(f"misc_{name}", [("location", 0), ("location", 2)], span=(5.0, 15.0), ranges=ranges)
    if name == "one_key":
        act = bpy.data.actions.new("misc_one_key")
        fc = act.fcurves.new("location", index=0)
        fc.keyframe_points.insert(7.0, 1.25)
        fc.extrapolation = "LINEAR"
    if name == "manual_range":
        act.use_frame_range = True
        act.frame_start, act.frame_end = 8.0, 12.0
    ad.action = act
    ad.action_blend_type, ad.action_extrapolation, ad.action_influence = "REPLACE", "NOTHING", 0.3
    ad.use_nla = name != "use_nla_off"
    cases.append(record(f"action_{name}", oid, ad, ["loc"], kind="object", lo=0.0, hi=40.0))
groups["action"] = cases

# --- mk: the strips mk's motion stage lays (and its stepped stage's clocks) ---------------------------------------
cases = []
FPS = 60.0


def dance(name, chans, frames):
    """A dance-like action: a linear key on every second frame of its range for each channel."""
    a = bpy.data.actions.new(name)
    for path, index in chans:
        fc = a.fcurves.new(path, index=index)
        xs = [float(x) for x in range(int(frames[0]), int(frames[1]) + 1, 2)]
        vals = [rng.uniform(-1, 1)]
        for _ in xs[1:]:
            vals.append(vals[-1] + rng.uniform(-0.15, 0.15))
        fc.keyframe_points.add(len(xs))
        fc.keyframe_points.foreach_set("co", [c for x, v in zip(xs, vals) for c in (x, v)])
        fc.keyframe_points.foreach_set("interpolation", [1] * len(xs))  # LINEAR
        fc.update()
    return a


def clock(s):
    """The stepped stage's strip clock: its action's first frame at its start, its last at its end, linear."""
    s.use_animated_time = True
    kp = s.fcurves.find("strip_time").keyframe_points
    kp.clear()
    kp.add(2)
    kp.foreach_set("co", [s.frame_start, s.action_frame_start, s.frame_end, s.action_frame_end])
    kp.foreach_set("interpolation", [1, 1])
    s.fcurves.find("strip_time").update()


MK = [
    ("hold_scaled", dict(start=10.37, scale=1.0 / 1.07, src=(12.0, 70.0), extend="HOLD")),
    ("forward_two", dict(start=5.0, scale=1.25, src=(1.0, 40.0), extend="HOLD_FORWARD", second=(70.5, 0.9))),
    ("nothing_blends", dict(start=8.5, scale=0.8, src=(3.0, 50.0), extend="NOTHING", blend=(0.25, 0.5))),
    ("influence_keyed", dict(start=8.5, scale=1.1, src=(3.0, 50.0), extend="NOTHING", blend=(0.2, 0.3),
                             influence=0.6)),
    ("influence_keyed_no_blends", dict(start=12.0, scale=1.0, src=(1.0, 40.0), extend="HOLD", influence=0.45)),
    ("clocked", dict(start=10.37, scale=1.0 / 1.07, src=(12.0, 70.0), extend="HOLD_FORWARD", clock=True)),
    ("clocked_nothing", dict(start=6.0, scale=0.9, src=(2.0, 44.0), extend="NOTHING", clock=True,
                             second=(60.25, 1.2))),
    ("repeated", dict(start=4.0, scale=0.75, src=(1.0, 24.0), extend="HOLD", repeat=3.0)),
]
for name, kw in MK:
    for kind in ("bones", "keys"):
        o, oid = owner(kind)
        ad = oid.animation_data
        which = ["loc", "quat"] if kind == "bones" else ["k"]
        ch = channel_paths(kind, which)
        src = kw["src"]
        a = dance(f"mk_{name}_{kind}", ch, (src[0] - 4, src[1] + 4))
        bi, bo = kw.get("blend", (0.0, 0.0))
        strips = [(kw["start"], kw["scale"], a)]
        if "second" in kw:
            strips.append((kw["second"][0], kw["second"][1], dance(f"mk_{name}_{kind}_2", ch, (src[0], src[1]))))
        for k, (start, scale, act) in enumerate(strips):
            t = ad.nla_tracks.new()
            t.name = f"motion{k}"
            infl = None
            if "influence" in kw:
                s = put_strip(t, act, start, scale=scale, action_range=src, repeat=kw.get("repeat", 1.0))
                a0, b0 = s.frame_start, s.frame_end
                v = kw["influence"]
                pts = sorted({a0: 0.0 if bi else v, a0 + bi * FPS: v, b0 - bo * FPS: v, b0: 0.0 if bo else v}.items())
                infl = [(f, val, "BEZIER") for f, val in pts]
                t.strips.remove(s)
            s = put_strip(t, act, start, scale=scale, action_range=src, repeat=kw.get("repeat", 1.0),
                          blend_in=bi * FPS, blend_out=bo * FPS, extrapolation=kw["extend"], influence=infl)
            if kw.get("clock"):
                clock(s)
        cases.append(record(f"mk_{name}_{kind}", oid, ad, which, kind=kind, n_random=30))
groups["mk"] = cases

# --- quat: COMBINE of quaternions at small angles (Blender rebuilds the angle in 32-bit floats) --------------------
QN = 250


def random_rotation(kind):
    """A quaternion (w, x, y, z): an angle of `kind` ("tiny" 1e-6..1e-2 rad, "small" 1e-2..0.3, "any" up to 2 pi)
    about a random axis, sometimes negated (w < 0) or not of unit length."""
    if kind == "tiny":
        angle = 10 ** rng.uniform(-6, -2)
    elif kind == "small":
        angle = 10 ** rng.uniform(-2, math.log10(0.3))
    else:
        angle = rng.uniform(0, 2 * math.pi)
    axis = [rng.gauss(0, 1) for _ in range(3)]
    n = math.sqrt(sum(a * a for a in axis))
    q = [math.cos(angle / 2)] + [a / n * math.sin(angle / 2) for a in axis]
    if rng.random() < 0.2:
        q = [-c for c in q]
    if rng.random() < 0.3:
        k = rng.uniform(0.7, 1.3)
        q = [c * k for c in q]
    return q


def per_frame_action(name, path, quats):
    """An action keying `path` (a quaternion) with one linear key on each frame 1..len(quats)."""
    a = bpy.data.actions.new(name)
    for i in range(4):
        fc = a.fcurves.new(path, index=i)
        fc.keyframe_points.add(len(quats))
        fc.keyframe_points.foreach_set("co", [c for f, q in enumerate(quats) for c in (f + 1.0, q[i])])
        fc.keyframe_points.foreach_set("interpolation", [1] * len(quats))
        fc.update()
    return a


def quat_series(lower_kind_mix):
    kinds = ["tiny"] * 6 + ["small"] * 2 + ["any"] * 2 if lower_kind_mix else ["tiny"] * 7 + ["small"] * 2 + ["any"]
    return [random_rotation(rng.choice(kinds)) for _ in range(QN)]


for infl in (1.0, 0.7, 0.3):
    cases = []
    for layout in ("action_over_default", "action_over_strip", "action_over_two", "strip_over_strip"):
        o, oid = owner("object")
        o.rotation_mode = "QUATERNION"
        ad = o.animation_data
        path = "rotation_quaternion"
        tag = f"{layout}_{infl}"
        const = [("rel", 0.0, 0.5, "LINEAR"), ("rel", 1.0, 0.5, "LINEAR")]
        if layout == "action_over_default":
            put_strip(ad.nla_tracks.new(), make_action(f"q_loc_{tag}", [("location", 0)], span=(1.0, QN)), 1.0)
        else:
            put_strip(ad.nla_tracks.new(), per_frame_action(f"q_lo_{tag}", path, quat_series(True)), 1.0)
        if layout == "action_over_two":
            put_strip(ad.nla_tracks.new(), per_frame_action(f"q_mid_{tag}", path, quat_series(True)), 1.0,
                      influence=const)
        top = per_frame_action(f"q_top_{tag}", path, quat_series(False))
        if layout == "strip_over_strip":
            put_strip(ad.nla_tracks.new(), top, 1.0, blend="COMBINE",
                      influence=None if infl == 1.0 else [("rel", 0.0, infl, "LINEAR"), ("rel", 1.0, infl, "LINEAR")])
        else:
            ad.action = top
            ad.action_blend_type, ad.action_extrapolation, ad.action_influence = "COMBINE", "HOLD", infl
        cases.append(record(f"quat_{tag}", oid, ad, ["quat"], kind="object",
                            frames=[float(f) for f in range(1, QN + 1)]))
    groups[f"quat_{int(round(infl * 10))}"] = cases

def short(x):
    """Every number as the shortest text that gives its 32-bit value back (all are Blender's 32-bit floats); one
    not finite as the string "nan", "inf" or "-inf"."""
    if isinstance(x, float):
        return float(f"{x:.9g}") if math.isfinite(x) else str(x)
    if isinstance(x, list):
        return [short(v) for v in x]
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items()}
    return x


for name, cs in groups.items():
    path = os.path.join(OUT, f"{name}.json")
    with open(path, "w") as f:
        json.dump({"cases": short(cs)}, f, separators=(",", ":"))
    print(name, len(cs), os.path.getsize(path))
