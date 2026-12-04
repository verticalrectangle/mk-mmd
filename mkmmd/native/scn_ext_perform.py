"""The perform group's extension, native twin of `mkmmd/blender/scn_ext_perform.py` (specs/wave4c.md).

- `ring_material(sc, mat, prefix, rim, rim_gain)`: the strings' rebuilt material (kind iii): the same change Blender's
  makes to the node graph, made on the material's lit record (`sc.materials[name].lit`: `bake_lit._material_doc`'s
  {settings, tree, anim, keyed, receives_shadow}, which the native scene keeps and saves for the bake's assembler; a
  part's material without one yet gets its part's capture first, `_lit`).
  The change is replayed from `perform_ring.json`, recorded in Blender by `tests/blender_perform_ring_case.py`: the
  settings it changes, the node records it adds and the links after it (the old ones but the one into the active
  output's Surface, then the new ones, `@surface` standing for what fed the Surface). `rim` and `rim_gain` are the
  recorded case's (strings.RIM, strings.RIM_GAIN): other values are refused.
- `motion_action`: a part (Blender only); no twin."""
import copy
import json
import os

_RING = None
_LITS = {}      # lit.json path -> [(mtime_ns, size), its bytes, its materials once parsed]: read once while it stands
_RECORDED = {"rim": (0.30, 0.92), "rim_gain": 0.85}


def _ring():
    global _RING
    if _RING is None:
        with open(os.path.join(os.path.dirname(__file__), "perform_ring.json"), encoding="utf-8") as fh:
            _RING = json.load(fh)
    return _RING


def _lit(sc, mat):
    """The material's lit record (`mat.lit`); a part's material that has none yet gets its part's capture (the one
    part folder under `sc.parts_dir` whose lit.json holds a material of that name: two such parts are refused)."""
    rec = getattr(mat, "lit", None)
    if rec is not None or not getattr(sc, "parts_dir", None):
        return rec
    found = []
    keys = {json.dumps(mat.name).encode(), json.dumps(mat.name, ensure_ascii=False).encode()}
    for p in sorted(os.listdir(sc.parts_dir)):
        f = os.path.join(sc.parts_dir, p, "lit.json")
        if os.path.exists(f):
            st = os.stat(f)
            got = _LITS.get(f)
            if got is None or got[0] != (st.st_mtime_ns, st.st_size):
                with open(f, "rb") as fh:
                    got = _LITS[f] = [(st.st_mtime_ns, st.st_size), fh.read(), None]
            if not any(k in got[1] for k in keys):          # the name is nowhere in the file: not parsed
                continue
            if got[2] is None:
                got[2] = json.loads(got[1]).get("materials", {})
            m = got[2].get(mat.name)
            if m is not None:
                found.append((p, m))
    if len(found) > 1:
        raise ValueError(f"ring_material: material {mat.name!r} is in parts {[p for p, _ in found]}: which is it?")
    if not found:
        return None
    mat.lit = copy.deepcopy(found[0][1])
    return mat.lit


def ring_material(sc, mat, prefix, rim, rim_gain):
    """As Blender's: put the coverage mix into the string material `mat` once; False (nothing changed) for no material,
    one without nodes, one that has it already (a node `<prefix>_mix`), or one whose active output's Surface is not
    linked."""
    rec = _lit(sc, mat) if mat else None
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
