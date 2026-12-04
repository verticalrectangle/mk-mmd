"""The perform group's extension, native twin of `mkmmd/blender/scn_ext_perform.py` (specs/wave4c.md).

- `ring_material(sc, mat, prefix, rim, rim_gain)`: the strings' rebuilt material (kind iii): the same change Blender's
  makes to the node graph, made on the material's lit record (`sc.materials[name].lit`: `bake_lit._material_doc`'s
  {settings, tree, anim, keyed, receives_shadow}, which the native scene keeps and saves for the bake's assembler).
  The change is replayed from `perform_ring.json`, recorded in Blender by `tests/blender_perform_ring_case.py`: the
  settings it changes, the node records it adds and the links after it (the old ones but the one into the active
  output's Surface, then the new ones, `@surface` standing for what fed the Surface). `rim` and `rim_gain` are the
  recorded case's (strings.RIM, strings.RIM_GAIN): other values are refused.
- `motion_action`: a part (Blender only); no twin."""
import copy
import json
import os

_RING = None
_RECORDED = {"rim": (0.30, 0.92), "rim_gain": 0.85}


def _ring():
    global _RING
    if _RING is None:
        with open(os.path.join(os.path.dirname(__file__), "perform_ring.json"), encoding="utf-8") as fh:
            _RING = json.load(fh)
    return _RING


def ring_material(sc, mat, prefix, rim, rim_gain):
    """As Blender's: put the coverage mix into the string material `mat` once; False (nothing changed) for no material,
    one without nodes, one that has it already (a node `<prefix>_mix`), or one whose active output's Surface is not
    linked."""
    rec = getattr(mat, "lit", None) if mat else None
    if not rec or not getattr(mat, "use_nodes", True) or not rec.get("tree"):
        return False
    t = _ring()
    if prefix != t["prefix"] or tuple(rim) != _RECORDED["rim"] or float(rim_gain) != _RECORDED["rim_gain"]:
        raise ValueError(f"ring_material: recorded for prefix {t['prefix']!r}, rim {_RECORDED['rim']}, gain "
                         f"{_RECORDED['rim_gain']}: re-record tests/blender_perform_ring_case.py for others")
    tree = rec["tree"]
    names = {n["name"] for n in tree["nodes"]}
    if f"{prefix}_mix" in names:
        return False
    outs = [n for n in tree["nodes"] if n["bl_idname"] == "ShaderNodeOutputMaterial"]
    out = next((n for n in outs if n["props"].get("is_active_output")), outs[0] if outs else None)
    if out is None:
        return False
    into = [ln for ln in tree["links"] if ln[2] == out["name"] and ln[3] == "Surface"]
    if not into:
        return False
    src = into[0][:2]

    def place(ln):
        ln = list(src) + ln[2:] if ln[0] == "@surface" else list(ln)
        if ln[2] == "Material Output":                       # the case's output: this material's active one
            ln[2] = out["name"]
        return ln

    tree["links"] = [ln for ln in tree["links"] if ln not in into] + [place(ln) for ln in t["links"]]
    tree["nodes"] = tree["nodes"] + copy.deepcopy(t["nodes"])
    rec["settings"].update(t["settings"])
    return True
