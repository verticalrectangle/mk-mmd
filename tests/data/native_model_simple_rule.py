# Records Blender's is_simple_expression for SCRIPTED drivers (variables m, a; tests/data/native_model_simple_rule.json).
import bpy, json, sys
EXPRS = [
    "m", "a", "1.0", "1", "-m", "+m", "m + a", "m - a", "m * a", "m / a", "m ** 2", "m % 2", "m // 2",
    "(m + a) * 2", "1.60000002 * lerp(1, 2.2, m)", "pow(lerp(0.963560647, 0.915153571, m), 2.2)",
    "lerp(a, m, 0.5)", "(m) * lerp(1, 3, a)", "pow(m, 2)", "min(m, a)", "max(m, a)", "min(m, a, 1)", "max(m)",
    "clamp(m)", "clamp(m, 0, 1)", "smoothstep(0, 1, m)", "abs(m)", "sqrt(m)", "exp(m)", "log(m)", "log(m, 2)",
    "sin(m)", "cos(m)", "tan(m)", "asin(m)", "acos(m)", "atan(m)", "atan2(m, a)", "floor(m)", "ceil(m)",
    "trunc(m)", "round(m)", "int(m)", "fmod(m, a)", "degrees(m)", "radians(m)", "sign(m)", "hypot(m, a)",
    "pi", "pi * m", "True", "False", "frame", "frame / 10", "m < a", "m <= a", "m > a", "m >= a", "m == a",
    "m != a", "0 < m < 1", "not m", "m and a", "m or a", "m if a else 0", "1e3 * m", ".5 * m", "0x10",
    "1_000", "m.real", "m[0]", "'s'", "undefined_name", "pow(m, a=2)", "lerp(m)", "sin()", "math.sin(m)",
    "bpy.context.scene.frame_current", "-(-m)", "2 * -m", "m * (a)", "((m))", "abs(-m) * 2.5 + 1",
    "1 if m > 0.5 else 2", "max(min(m, 1), 0)", "lerp(1, 2.2, m) * 1.6", "m*a/2-1", "pow(2, m)",
]
D = bpy.data; sc = bpy.context.scene
o = D.objects.new("o", None); sc.collection.objects.link(o); o["p"] = 0.5
out = {}
for i, ex in enumerate(EXPRS):
    o[f"q{i}"] = 0.0
    d = o.driver_add(f'["q{i}"]').driver
    d.type = "SCRIPTED"
    for n in ("m", "a"):
        v = d.variables.new(); v.name = n; v.targets[0].id = o; v.targets[0].data_path = '["p"]'
    d.expression = ex
    out[ex] = d.is_simple_expression
json.dump(out, open(sys.argv[-1], "w"), indent=0)
