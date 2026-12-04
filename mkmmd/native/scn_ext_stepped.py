"""The stepped stage's holds, natively (`sc.ext("stepped")`): the twin of `mkmmd/blender/scn_ext_stepped.py`.

`hold` COMPUTES ON THE SCENE: every curve is read in one `sc.key_columns`, held in ONE call of mkr-rig's `held`
(`rig.hold`: the stage's rule, `hold_all` on each curve and `FCurve.update()` after each write, proven against
Blender's own run of it) and written back in one `sc.put_columns`. No Python loop per key."""
import numpy as np

from . import rig


def hold(sc, curves, each=False):
    """As Blender's twin: hold `curves` [(owner, path, index, windows)]; "held", "empty" (no keys, or baked samples)
    or "modifiers" per curve. `each` (window after window) is `held`'s rule already where it can differ (a Bezier
    segment, or a window reading inside an earlier one's span); elsewhere only the handles of curves with no Bezier
    key differ, and the scene keeps none of those."""
    out = ["empty"] * len(curves)
    if not curves:
        return out
    fcs = [sc._fc(owner, path, index, create=False) for owner, path, index, _ in curves]
    cols = sc.key_columns(fcs)
    ks = cols["key_start"].astype(np.int64)
    count = np.diff(ks)
    mods = np.asarray(cols["modifiers"])
    live = (count > 0) & ~np.asarray(cols["sampled"], bool)
    for i in np.flatnonzero(live & (mods > 0)):
        out[i] = "modifiers"
    todo = np.flatnonzero(live & (mods == 0))
    if not len(todo):
        return out
    at, wins = {}, []                                      # each list of windows once (a member's curves share it)
    first, nwin = np.empty(len(todo), np.uint64), np.empty(len(todo), np.uint64)
    for j, i in enumerate(todo):
        ws = curves[i][3]
        if id(ws) not in at:
            at[id(ws)] = (len(wins), len(ws))
            wins += [(list(w["steps"]), float(w["to"])) for w in ws]
        first[j], nwin[j] = at[id(ws)]
    W = rig.windows(wins)
    n = count[todo]
    start = np.concatenate([[0], np.cumsum(n)])
    rows = np.repeat(ks[todo] - start[:-1], n) + np.arange(start[-1])
    held = rig.hold(start.astype(np.uint64), cols["key_frame"][rows], cols["key_value"][rows], cols["key_interp"][rows],
                    first, nwin, W["step_start"], W["steps"], W["to"],
                    ext_start=np.asarray(cols["ext_start"], np.int64)[todo],
                    key_ext_f32=cols["key_ext_f32"], key_ext_u8=cols["key_ext_u8"],
                    extrapolation=[cols["extrapolation"][i] for i in todo],
                    discrete=[bool(cols["discrete"][i]) for i in todo], integer=[bool(cols["integer"][i]) for i in todo],
                    smoothing=[cols["auto_smoothing"][i] for i in todo])
    held["ext_start"] = held["key_start"][:-1].astype(np.int64)  # `held` gives every key its handle row
    sc.put_columns([fcs[i] for i in todo], held)
    for i in todo:
        out[i] = "held"
    return out
