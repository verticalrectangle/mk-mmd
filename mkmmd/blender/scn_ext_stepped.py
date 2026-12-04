"""The stepped stage's holds (Blender's backend; `sc.ext("stepped")`).

`hold` COMPUTES ON THE SCENE (reads keys, evaluates curves, writes keys): its native twin is
`mkmmd/native/scn_ext_stepped.py` (every curve in one call of mkr-rig's `held`, the same rule). Here each curve is held
by the stage's own rule, `mkmmd.blender.build.stepped.hold_all` (or `hold` window by window), through the verbs."""


def hold(sc, curves, each=False):
    """Hold the F-curves `curves` [(owner, path, index, windows)] in order: each with every window of its own
    (`stepped.hold_all`; `each`: `stepped.hold` one window after another, every window read off the curve as the one
    before it left it). A curve without keys is left as it is ("empty"), and so is one with F-curve modifiers
    ("modifiers"). Returns each curve's outcome: "held", "empty" or "modifiers"."""
    from .build import stepped as STP
    out = []
    for owner, path, index, ws in curves:
        k = sc.keys(owner, path, index)
        if not len(k):
            out.append("empty")
            continue
        if k.modifiers:
            out.append("modifiers")
            continue
        if each:
            for w in ws:
                STP.hold(owner, path, index, w)
        else:
            STP.hold_all(owner, path, index, ws, k)
        out.append("held")
    return out
