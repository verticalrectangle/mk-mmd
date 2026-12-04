"""The bake's Blender-only captures, made once as parts (kind "lut") and read by the native bake's assembler
(mkmmd/native/bake.py): a view transform as a lookup table depends only on the view settings and Blender's colour
management, so it is captured once per distinct settings and Blender version, not on every build.

    lut(out, settings, file="view_lut.bin") -> record

`settings`: {view_transform, look, exposure, gamma, display_device} (the scene's view and display settings as the bake
reads them: bake_lit.view_settings; a curve mapping is refused: its points are not part of the key). Writes `out/<file>`
(float32 [n, n, n, 3], bake_lit's grid) and answers the record bake_lit writes beside it: {file, n, lo, hi, zero,
floor}. The Standard view of the looks (`looks_lut.bin`) is the settings {view_transform "Standard", look "None",
exposure 0, gamma 1}; a [[look.span]]'s look and the screen layer's LUT likewise. Blender only: modelling of a
capture, made by the part maker."""
import os

import bpy

from .build import bake_lit as BL

KEYS = ("view_transform", "look", "exposure", "gamma")


def lut(out, settings, file="view_lut.bin"):
    """Capture the view transform `settings` (module docstring) into `out/file`; its record."""
    if settings.get("use_curve_mapping"):
        raise ValueError("a view with a curve mapping: its curve is not part of a LUT part's key")
    sc = bpy.context.scene
    vs, ds = sc.view_settings, sc.display_settings
    ds.display_device = settings.get("display_device", "sRGB")
    vs.view_transform = settings["view_transform"]           # before the look: setting the transform resets it
    vs.look = settings.get("look", "None")
    vs.exposure = float(settings.get("exposure", 0.0))
    vs.gamma = float(settings.get("gamma", 1.0))
    vs.use_curve_mapping = False
    os.makedirs(out, exist_ok=True)
    table, zero, floor = BL._capture(sc, out)
    table.astype("<f4").tofile(os.path.join(out, file))
    return {"file": file, "n": BL.LUT_N, "lo": BL.LUT_LO, "hi": BL.LUT_HI, "zero": zero.tolist(),
            "floor": floor.tolist()}
