# Records a curve's and its splines' resolutions for tests/data/native_model_curves.json.
#   bl -b --factory-startup --python tests/data/native_model_curves.py -- OUT.json
import bpy, json, sys
D = bpy.data
cu = D.curves.new("c", "CURVE")
out = {"new_curve": [cu.resolution_u, cu.resolution_v, cu.render_resolution_u]}
cu.resolution_u = 12; cu.resolution_v = 7; cu.render_resolution_u = 5
sp = cu.splines.new("NURBS")
out["spline_new_after_curve_12_7"] = [sp.resolution_u, sp.resolution_v]
sp2 = cu.splines.new("POLY"); sp3 = cu.splines.new("BEZIER")
out["poly_bezier_new"] = [[s.resolution_u, s.resolution_v] for s in (sp2, sp3)]
sp.resolution_u = 20
cu.resolution_u = 3
out["after_curve_resolution_u_3"] = [s.resolution_u for s in cu.splines]
cu.resolution_v = 2
out["after_curve_resolution_v_2"] = [s.resolution_v for s in cu.splines]
cu.render_resolution_u = 9
out["after_render_resolution_u_9"] = [s.resolution_u for s in cu.splines]
cu.resolution_u = 3
out["after_curve_resolution_u_3_again_same"] = [s.resolution_u for s in cu.splines]
json.dump(out, open(sys.argv[-1], "w"))
