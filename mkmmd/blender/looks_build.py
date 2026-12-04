"""What the build reads of the render-time looks (docs/design.md: Shots): which objects a look sorts and what its object
patterns and material rules match (mkmmd.core.shotstyle), the shot table and the windows a look is chosen from, and a
`[[ring]]`'s centre. The shots stage, the bake and the lit export read these on the scene interface (mkmmd.scn); the
renderer that draws the looks is mkmmd.blender.styles (Blender's own), which takes these names from here."""
import ast
import json

from ..core import medium as MD
from ..core import shotstyle as SS
from .. import scn
from ..scn import xf

FLAT_TYPES = {"MESH", "CURVE", "SURFACE", "FONT", "META", "CURVES", "POINTCLOUD"}
TEXT_GROUP = "mk_text_"                  # the node groups of the text stage: its objects are type


def _truthy_props(ob):
    return frozenset(k for k in ob.keys() if not k.startswith("_") and not hasattr(ob[k], "to_dict") and bool(ob[k]))


def _collections(ob):
    """Names of the collections `ob` is in, with every ancestor collection."""
    parents = {}
    for c in scn.current().collections:
        for ch in c.children:
            parents.setdefault(ch.name, []).append(c)
    out, seen, todo = [], set(), list(ob.users_collection)
    while todo:
        c = todo.pop()
        if c.name in seen:
            continue
        seen.add(c.name)
        out.append(c.name)
        todo.extend(parents.get(c.name, []))
    return tuple(out)


def record(ob):
    """What the object patterns match (mkmmd.core.shotstyle.Obj) for one object."""
    return SS.Obj(ob.name, _collections(ob), _truthy_props(ob))


def object_records(scene=None):
    """What the object patterns match (mkmmd.core.shotstyle.Obj) for every renderable object of the scene."""
    sc = scene or scn.current().scene
    return [record(o) for o in sc.objects if o.type in FLAT_TYPES]


def _keyed_visibility(ob):
    """The object's `hide_render` is keyed: hidden on one frame, it may show on another."""
    return scn.current().keys(ob, "hide_render", 0) is not None


def renders(ob):
    """The object may render in a shot: shown now, or hidden now by keys that show it on another frame (a look sorts its
    objects once, when the shot starts, and must know those too)."""
    return not ob.hide_render or _keyed_visibility(ob)


def look_objects(scene):
    """The objects a look sorts, in the scene's order: the flat types that may render (`renders`)."""
    return [o for o in scene.objects if o.type in FLAT_TYPES and renders(o)]


def _materials(ob):
    """Every material of the object: its slots and the Set Material nodes of its geometry-nodes modifiers."""
    mats = [s.material for s in ob.material_slots if s.material is not None]
    for mod in ob.modifiers:
        if mod.type == "NODES" and mod.node_group is not None:
            todo, seen = [mod.node_group], set()
            while todo:
                ng = todo.pop()
                if ng.name in seen:
                    continue
                seen.add(ng.name)
                for n in ng.nodes:
                    if n.bl_idname == "GeometryNodeSetMaterial" and n.inputs["Material"].default_value is not None:
                        mats.append(n.inputs["Material"].default_value)
                    if getattr(n, "node_tree", None) is not None:
                        todo.append(n.node_tree)
    out, seen = [], set()
    for m in mats:
        if m.name not in seen and m.use_nodes and m.node_tree is not None:
            seen.add(m.name)
            out.append(m)
    return out


def look_materials(ob):
    """The names of the materials a vector look numbers for the object (mkmmd.core.shotstyle.vector_materials): its
    slots, then its node materials (`_materials`), repeats left in."""
    return [s.material.name for s in ob.material_slots if s.material is not None] + [m.name for m in _materials(ob)]


def is_soft(ob):
    """An object whose material lets the scene through (a Transparent shader in it): a lightning bolt, a glow shell."""
    return any(n.bl_idname == "ShaderNodeBsdfTransparent" for m in _materials(ob) for n in m.node_tree.nodes)


def is_type(ob):
    return any(m.type == "NODES" and m.node_group is not None and m.node_group.name.startswith(TEXT_GROUP)
               for m in ob.modifiers)


def ring_point(ring, frame):
    """The world point (Vector) a `[[ring]]` with a point centre sweeps out from on `frame`: its expression evaluated
    in mk's namespace on the scene as it stands (mkmmd.core.rings). A failing expression is a RuntimeError naming it."""
    c = ring["center"]
    try:                                              # a fixed point ([x, y, z] in the table) reads nothing
        return xf.Vector(ast.literal_eval(c["expr"]))
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    if type(scn.current()).__module__.startswith("mkmmd.native"):
        raise RuntimeError(f"ring {ring['index']}: center {c['expr']!r} is an expression in mk's namespace (bone(), "
                           f"obj(), screen() on the evaluated scene), which only Blender evaluates")
    from .ops_core import _namespace                  # mk's expression namespace (Blender's, until ops_core is ported)
    ns = _namespace(None)
    ns["frame"] = frame
    try:
        return xf.Vector(eval(compile(c["expr"], "<mk ring>", "eval"), ns))   # noqa: S307 - the project's own expression
    except Exception as e:  # noqa: BLE001 - any failure of the user's expression is reported with its ring
        raise RuntimeError(f"ring {ring['index']}: center {c['expr']!r} failed at frame {frame}: {e}") from None


class LookTable:
    """The scene's look tables (scene["mk_shots"], ["mk_rings"], ["mk_medium"]) and the look in force on a frame
    (`spec_at`); mkmmd.blender.styles.Looks draws it."""

    def __init__(self, scene=None):
        self.sc = scene or scn.current().scene
        try:
            self.table = json.loads(self.sc.get("mk_shots", "[]"))
        except ValueError:
            self.table = []
        try:
            self.rings = json.loads(self.sc.get("mk_rings", "{}"))
        except ValueError:
            self.rings = {}
        try:
            self.medium = json.loads(self.sc.get("mk_medium", "[]"))
        except ValueError:
            self.medium = []

    def spec_at(self, frame, aspect=None, shot=None):
        """(look name, kind, spec) of the look at `frame` for an output aspect, or (name, None, None): a [[medium]]
        window's ("medium <i>") when one holds the frame and has a look for the aspect, else the shot's (its name).
        `shot` names the shot to look through instead of the one in the cut at `frame` (the plates of a transition or
        insert: a window draws them in its look too)."""
        if shot is None:
            entry = SS.shot_at(self.table, frame)
        else:
            entry = next((e for e in self.table if e["name"] == shot), None)
            if entry is None:
                raise RuntimeError(f"no shot named {shot!r} in the scene's shot table (run mk build)")
        w = MD.at(self.medium, frame)
        if w is not None:
            look = w["styles"].get(aspect) if aspect is not None else next(iter(w["styles"].values()), None)
            if look:
                kind = next(iter(look))
                return f"medium {w['index']}", kind, look[kind]
        if entry is None:
            return None, None, None
        styles = entry.get("styles") or {}
        look = styles.get(aspect) if aspect is not None else (next(iter(styles.values())) if styles else None)
        if not look:
            return entry["name"], None, None
        kind = next(iter(look))
        return entry["name"], kind, look[kind]
