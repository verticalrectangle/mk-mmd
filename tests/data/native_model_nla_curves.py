# Records the curves an NLA strip gets from use_animated_time / use_animated_influence for
# tests/data/native_model_nla_curves.json.
#   bl -b --factory-startup --python tests/data/native_model_nla_curves.py -- OUT.json
import bpy, json, sys
D = bpy.data
act = D.actions.new("a")
fc = act.fcurves.new("location", index=0)
fc.keyframe_points.add(2)
fc.keyframe_points[0].co = (10.0, 0.0)
fc.keyframe_points[1].co = (30.0, 1.0)
ob = D.objects.new("o", None)
bpy.context.scene.collection.objects.link(ob)
ad = ob.animation_data_create()
KEY = ("co", "handle_left", "handle_right", "interpolation", "handle_left_type", "handle_right_type", "easing",
       "type", "back", "amplitude", "period")


def key(k):
    return {a: (list(getattr(k, a)) if a in ("co", "handle_left", "handle_right") else getattr(k, a)) for a in KEY}


def curves(s):
    return [{"data_path": f.data_path, "array_index": f.array_index, "extrapolation": f.extrapolation,
             "group": f.group.name if f.group else None, "keys": [key(k) for k in f.keyframe_points]}
            for f in s.fcurves]


SEQS = [  # (flags set in order, "-" unsets; the scene's frame; the strip's scale)
    (["use_animated_time"], 1, 1.0), (["use_animated_time"], 17, 2.0), (["use_animated_influence"], 17, 2.0),
    (["use_animated_influence", "use_animated_time"], 23, 1.0), (["use_animated_time", "use_animated_influence"], 23, 1.0),
    (["use_animated_time", "-use_animated_time", "use_animated_time"], 23, 1.0),
]
out = []
for i, (flags, cur, scale) in enumerate(SEQS):
    bpy.context.scene.frame_set(cur)
    s = ad.nla_tracks.new().strips.new("s", 5 + 100 * i, act)
    s.scale = scale
    s.influence = 0.75
    steps = []
    for f in flags:
        setattr(s, f.lstrip("-"), not f.startswith("-"))
        steps.append({"set": f, "curves": curves(s), "strip_time": s.strip_time, "influence": s.influence})
    out.append({"frame_current": cur, "start": 5 + 100 * i, "scale": scale, "steps": steps})
json.dump(out, open(sys.argv[-1], "w"), indent=0)
