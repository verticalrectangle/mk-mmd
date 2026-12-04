"""Group 6's extension, native twin (mkmmd/blender/scn_ext_g6.py is Blender's; the contracts are there). The functions
that compute on the scene answer on the native model's handles (`mkmmd.native.model*`: Blender's names). `graphs`
answers "records": breathe runs natively in mkmmd/native/breathe_records.py (its probe a second native build, the
graphs compared as lit records, a part mesh's attribute read from its dump), so the Blender-only ones (`probe_argv`,
`linked`, `node_settings`, `same_image`, `copy_image`) and the handle-based `attribute`, `set_attribute` have no
twin here."""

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


def graphs(sc):
    """Blender's twin: "records" (bake_lit's graph records, `mat.lit`; breathe's native breath)."""
    return "records"
