"""The native twin of mkmmd/blender/scn_ext_look.py: what the camera and look code asks of the scene beyond its verbs
(the build's record of what reads a shot camera, mkmmd.blender.build.recamera.facts)."""
import contextlib


def pointers(sc, struct):
    """The objects a constraint's or modifier's record (`struct`) names: its `target`, every object reference of its
    properties, the Armature constraint's targets. Blender's answer (its RNA's object pointers), or more: any string
    of the record that names an object of the scene counts."""
    names = set()

    def walk(v):
        if isinstance(v, dict):
            if v.get("id_type") == "OBJECT" and isinstance(v.get("name"), str):
                names.add(v["name"])
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, str):
            names.add(v)
    walk(struct._rec)
    obs = sc.objects
    return [obs[n] for n in sorted(names) if n in obs]

def readers(sc, names):
    """What of the scene's drivers, node groups and materials' trees reads a shot camera (`names`: the cameras and
    their data), as mkmmd.blender.build.recamera._readers asks of Blender's datablocks: a driver whose expression or
    a target's data path speaks of a camera or that names one, a node group or a material's tree (its hand-over
    record) that names one or reads the active camera. Lines saying what; the records are read whole, so this says
    as much as Blender's check or more."""
    names = set(names)
    found = []

    def hits(v, driver=False):
        if isinstance(v, dict):
            if driver and any("camera" in str(v.get(k) or "") for k in ("expression", "data_path")):
                return True
            return any(hits(x, driver) for x in v.values())
        if isinstance(v, (list, tuple)):
            return any(hits(x, driver) for x in v)
        return isinstance(v, str) and (v in names or v == "GeometryNodeInputActiveCamera")
    for an in sc.m._doc["anim"]:
        for d in an.get("drivers") or ():
            if hits(d, True):
                found.append(f"a driver of {an['owner']['name']} reads a camera")
    for g in sc.m._doc.get("node_groups") or ():
        if hits(g):
            found.append(f"node group {g.get('name') if isinstance(g, dict) else g} reads a camera")
    for mat in sc.m.materials:
        if hits(getattr(mat, "lit", None)):
            found.append(f"material {mat.name}'s tree reads a camera")
    return found



def only(sc, objects):
    """Blender's walk scoped to `objects`; the native scene's walks are `sample`'s own: a null context."""
    return contextlib.nullcontext()
