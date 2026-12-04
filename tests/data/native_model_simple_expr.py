import bpy, json, sys
D = bpy.data; sc = bpy.context.scene
o = D.objects.new("o", None); sc.collection.objects.link(o); o["p"] = 0.0
out = {}
for i, (typ, expr) in enumerate([("SCRIPTED", None), ("AVERAGE", None), ("SUM", None), ("MIN", None), ("MAX", None),
        ("SCRIPTED", "var*2"), ("SCRIPTED", "1.0"), ("SCRIPTED", "frame/10"), ("SCRIPTED", "sin(var)"), ("SCRIPTED", "bpy.context"),
        ("AVERAGE", "var*2")]):
    o[f"q{i}"] = 0.0
    d = o.driver_add(f'["q{i}"]').driver
    r = {"new": d.is_simple_expression, "new_type": d.type, "new_expr": d.expression}
    if expr is not None: d.expression = expr
    r["after_expr"] = d.is_simple_expression
    d.type = typ; r["after_type"] = d.is_simple_expression
    v = d.variables.new(); v.targets[0].id = o; v.targets[0].data_path = '["p"]'
    r["after_var"] = d.is_simple_expression
    sc.frame_set(2); bpy.context.view_layer.update(); r["after_eval"] = d.is_simple_expression
    out[f"{i}:{typ}:{expr}"] = r
json.dump(out, open(sys.argv[-1], "w"), indent=1)
