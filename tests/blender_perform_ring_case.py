"""Records what `mkmmd.blender.scn_ext_perform.ring_material` (perform's strings) does to a material's lit record
(`bake_lit._material_doc`), for its native twin (`mkmmd/native/scn_ext_perform.py`), which replays it on a part's
record. Run in Blender:

    ~/blender .../blender -b --factory-startup --python tests/blender_perform_ring_case.py

Writes `mkmmd/native/perform_ring.json`: the settings the rebuild changes, the node records it adds (in order), and
the links after it in order, the old ones kept first but the one into the active output's Surface, the source of that
link written "@surface". Checked on two materials (a bare Principled one, and one shaped like the guitar's strings with
links of its own): both must give the same template."""
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import bpy  # noqa: E402

from mkmmd.blender import scn_ext_perform as EXT  # noqa: E402
from mkmmd.blender.build import bake_lit as BL  # noqa: E402
from mkmmd.blender.build import strings as STR  # noqa: E402


def used():
    return {"groups": set(), "images": set(), "objects": set()}


def case(name, extra):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    if extra:
        p = nt.nodes["Principled BSDF"]
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        a = nt.nodes.new("ShaderNodeMath")
        a.operation = "SUBTRACT"
        nt.links.new(lw.outputs["Facing"], a.inputs[1])
        nt.links.new(a.outputs[0], p.inputs["Emission Strength"])
    before = BL._material_doc(m, used())
    surface = ["Principled BSDF", "BSDF"]
    assert EXT.ring_material(None, m, STR.NODE, STR.RIM, STR.RIM_GAIN)
    after = BL._material_doc(m, used())
    old = {n["name"] for n in before["tree"]["nodes"]}
    assert [n for n in after["tree"]["nodes"] if n["name"] in old] == before["tree"]["nodes"]
    kept = [ln for ln in before["tree"]["links"] if ln[2:] != ["Material Output", "Surface"]]
    assert after["tree"]["links"][:len(kept)] == kept
    new = [list(surface_of(ln, surface)) for ln in after["tree"]["links"][len(kept):]]
    settings = {k: v for k, v in after["settings"].items() if before["settings"].get(k) != v}
    assert {k: v for k, v in before.items() if k not in ("tree", "settings")} == \
        {k: v for k, v in after.items() if k not in ("tree", "settings")}
    return {"prefix": STR.NODE, "settings": settings,
            "nodes": [n for n in after["tree"]["nodes"] if n["name"] not in old], "links": new}


def surface_of(ln, surface):
    return (["@surface", "@surface"] + ln[2:]) if ln[:2] == surface else ln


cases = [case("plain", False), case("like_guitar", True)]
assert cases[0] == cases[1], "the rebuild depends on the material"
with open(os.path.join(HERE, "mkmmd", "native", "perform_ring.json"), "w", encoding="utf-8") as fh:
    json.dump(cases[0], fh, indent=1, ensure_ascii=False)
print("perform_ring: recorded", len(cases[0]["nodes"]), "nodes,", len(cases[0]["links"]), "links")
