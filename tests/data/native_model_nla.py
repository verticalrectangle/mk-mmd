# Records an NLA strip's frames after each write for tests/data/native_model_nla.json.
#   bl -b --factory-startup --python tests/data/native_model_nla.py -- OUT.json
import bpy, json, sys
D = bpy.data
F = ["frame_start", "frame_end", "frame_start_ui", "frame_end_ui", "action_frame_start", "action_frame_end", "scale",
     "repeat", "blend_in", "blend_out", "use_auto_blend", "use_sync_length"]
act = D.actions.new("a")
fc = act.fcurves.new("location", index=0)
fc.keyframe_points.add(2)
fc.keyframe_points[0].co = (10.0, 0.0)
fc.keyframe_points[1].co = (30.0, 1.0)
ob = D.objects.new("o", None)
ad = ob.animation_data_create()
n = [0]

def fresh():
    n[0] += 1
    tr = ad.nla_tracks.new()
    return tr.strips.new("s", 5, act)

def state(s):
    return {k: getattr(s, k) for k in F}

SEQS = [
    [("action_frame_start", 12.0)], [("action_frame_start", 35.0)], [("action_frame_start", 2.5)],
    [("action_frame_end", 25.0)], [("action_frame_end", 5.0)], [("action_frame_end", 40.5)],
    [("scale", 2.0)], [("scale", 0.37)], [("scale", 0.0001)], [("scale", 20000.0)],
    [("repeat", 2.5)], [("repeat", 0.001)],
    [("frame_start_ui", 7.25)], [("frame_start_ui", -3.0)], [("frame_end_ui", 40.0)], [("frame_end_ui", 6.0)],
    [("frame_start", 7.25)], [("frame_start", 30.0)], [("frame_start", -4.0)], [("frame_end", 40.0)], [("frame_end", 6.0)],
    [("blend_in", 3.0)], [("blend_in", 50.0)], [("use_auto_blend", False), ("blend_in", 3.0), ("blend_out", 30.0)],
    [("blend_in", 3.0), ("use_auto_blend", False)], [("blend_in", 3.0), ("blend_out", 4.0), ("scale", 0.1)],
    [("action_frame_start", 12.0), ("action_frame_end", 18.0), ("scale", 1.5), ("frame_start_ui", 7.5)],
    [("scale", 2.0), ("action_frame_end", 20.0)], [("repeat", 2.0), ("scale", 0.5), ("action_frame_start", 15.0)],
    [("action_frame_end", 20.0), ("action_frame_start", 25.0)], [("frame_start_ui", 7.333), ("scale", 1.7)],
    [("use_sync_length", True), ("action_frame_end", 22.0)],
]
out = {"fields": F, "initial": None, "cases": []}
for seq in SEQS:
    s = fresh()
    if out["initial"] is None:
        out["initial"] = state(s)
    steps = []
    for k, v in seq:
        err = None
        try:
            setattr(s, k, v)
        except Exception as e:
            err = str(e)
        steps.append({"set": [k, v], "error": err, "after": state(s)})
    out["cases"].append(steps)
json.dump(out, open(sys.argv[-1], "w"), indent=0)
