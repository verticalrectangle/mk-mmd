# Records unit systems' units and looks across view transforms for tests/data/native_model_colour_units.json.
#   bl -b --factory-startup --python tests/data/native_model_colour_units.py -- OUT.json
import bpy, json, sys
u = bpy.context.scene.unit_settings
out = {"start": [u.system, u.length_unit, u.mass_unit, u.time_unit, u.temperature_unit]}
for sysname in ("IMPERIAL", "NONE", "METRIC"):
    u.system = sysname
    out[sysname] = [u.length_unit, u.mass_unit, u.time_unit, u.temperature_unit]
u.length_unit = "CENTIMETERS"; u.system = "IMPERIAL"; out["cm_then_imperial"] = u.length_unit
u.system = "METRIC"; out["back_metric"] = u.length_unit
vs = bpy.context.scene.view_settings
out["vs_start"] = [vs.view_transform, vs.look]
vs.view_transform = "Standard"; vs.look = "High Contrast"; vs.view_transform = "Filmic"; out["std_high_to_filmic"] = vs.look
vs.view_transform = "Raw"; out["to_raw"] = vs.look
vs.view_transform = "AgX"; vs.look = "AgX - Punchy"; vs.view_transform = "Standard"; out["agx_punchy_to_standard"] = vs.look
json.dump(out, open(sys.argv[-1], "w"))
