"""Group 6's extension, native twin (mkmmd/blender/scn_ext_g6.py is Blender's; the contracts are there). The functions
that compute on the scene answer on the native model's handles (`mkmmd.native.model*`: Blender's names); the
Blender-only ones (`probe_argv`, `linked`, `node_settings`, `same_image`, `copy_image`) have no twin: they serve
`breathe`, which the native build refuses (its probe is a second build with the other palette and the comparison of
the two builds' material graphs, which the native model does not hold)."""
from .model_rna import NotModelled

_ESC = {"\\": "\\\\", '"': '\\"', "\a": "\\a", "\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t",
        "\v": "\\v"}


def animated(sc, owner):
    """Blender's twin: the data paths keyed (the action's, the NLA strips' actions') or driven on `owner`."""
    ad = getattr(owner, "animation_data", None) if owner is not None else None
    if ad is None:
        return set()
    paths = set()
    for act in [ad.action] + [s.action for t in ad.nla_tracks for s in t.strips]:
        if act is not None:
            paths.update(fc.data_path for fc in act.fcurves)
    paths.update(d.data_path for d in ad.drivers)
    return paths


def driver(sc, owner, path):
    """Blender's twin: the first driver F-curve of `owner` on `path`, or None."""
    ad = owner.animation_data
    return next((d for d in (ad.drivers if ad else ()) if d.data_path == path), None)


def extend_driver(sc, fc, variables, expression):
    """Blender's twin: single-property variables added after the driver's own, its expression set."""
    d = fc.driver
    for name, idb, data_path in variables:
        v = d.variables.new()
        v.name, v.type = name, "SINGLE_PROP"
        t = v.targets[0]
        t.id_type = getattr(idb, "ID_TYPE", "OBJECT")
        t.id, t.data_path = idb, data_path
    d.expression = expression


def escape_identifier(sc, name):
    """Blender's twin (its behaviour measured: backslash, double quote and \\a \\b \\f \\n \\r \\t \\v escaped)."""
    return "".join(_ESC.get(c, c) for c in name)


def attribute(sc, me, name):
    """Blender's twin would read a mesh attribute; the native model keeps no mesh attributes (a part's meshes are in
    its mesh files, read by the bake's assembler): refused."""
    raise NotModelled("ext g6.attribute", "mesh attributes are not in the native model (breathe only)")


def probe_argv(sc, start_file, job_path, result_path):
    """No twin: `[look] breathe`'s probe is this build's stages before `breathe` run again with the other palette,
    whose material, world, light and node-group values breathe compares with this build's and drives between. The
    native build holds no material graphs to compare, so a breathing project is refused (the build is Blender's)."""
    raise NotModelled("[look] breathe", "its probe build and the comparison of material graphs are Blender's")


def set_attribute(sc, me, name, data_type, domain, values):
    """See `attribute`: refused."""
    raise NotModelled("ext g6.set_attribute", "mesh attributes are not in the native model (breathe only)")
