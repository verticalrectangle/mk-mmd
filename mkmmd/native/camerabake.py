"""The native camera-only bake (docs/design.md: Building; docs/native_build.md: "The short paths"): what the bake holds
of some shot cameras made again on the built scene, written into a copy of the last bake as the whole bake writes it.

`mkr-rig bake SCENE BAKE OUT --cameras A,B --clip` walks the plan of those cameras alone (`Plan::only_cameras`: their
`cameras/`, `camera_clip/` and `lit.cameras/` rows; the evaluator steps only what they read) and searches their clip
ranges on their live frames alone (`Searcher::new_for`), on the walk inputs the last whole bake kept (`walk.json`
beside the bake: the mesh dumps the search draws, the bones' names, the cache paths' remaps). Their rows go into a
copy of the bake (a reflink where the file system makes them) at the bake's own offsets, with their records (sensor,
fit, fisheye, the lit camera's type) and bake.json's cut and shot table made as the assembler makes them; every other
byte is the last bake's. clip.json keeps every other camera's keys and what the search saw on their frames; every
shot camera's `clip_start` is keyed from it (the kept scene is the one before the bake keyed them). The reach record
(clip.reach.npz) is the objects' and the live frames', which a change of cameras alone leaves as they were."""
import json
import os
import shutil
import subprocess
import time

import numpy as np

from . import build as NB

ROWS = {"cameras": ("offset", 15), "camera_clip": ("clip_at", 2)}


class Refused(Exception):
    """The camera-only bake cannot be made here (the whole bake runs instead)."""


def walk_path(bake):
    """Where the whole bake keeps its walk's inputs (`mkmmd.native.bake._rows`)."""
    return os.path.join(os.path.dirname(bake), "walk.json")


def run(ctx, cams):
    """Write the shot cameras `cams` into the bake of `ctx`'s build and key their clip_start (the clip search riding
    the walk when the clip stage left it to the bake), the scene file saved again with those keys. The stage's report;
    Refused when the bake cannot be written this way."""
    out = ctx.path(ctx.out)
    scene = NB.scene_path(out)
    rep, keys = write(NB.bake_path(out), scene, cams, clip=ctx.clip == "bake", doc=ctx.sc.m._doc)
    if keys:
        t = time.perf_counter()
        sc = ctx.sc
        for k in keys:
            coll, name = k["owner"]
            sc.key(getattr(sc, coll)[name], k["path"], k["index"], k["frames"], k["values"], interp=k["interp"])
        sc.save(scene)
        os.utime(os.path.join(NB.bake_path(out), "bake.json"))   # newer than the scene file: not stale
        rep["times"]["keys_save"] = round(time.perf_counter() - t, 2)
    return rep


def write(bake, scene, cams, *, clip=False, doc=None, rig_bin=None):
    """The rows of the shot cameras `cams` of the scene file `scene` (its scene.json `doc` when the caller holds it)
    written into the bake folder `bake` (module docstring); with `clip`, their clip search too, merged into clip.json
    beside the bake. (report, every shot camera's clip_start keys to put on the scene, as the bake stage keys them: []
    without `clip`); Refused when the
    bake cannot be written this way (it is then as it was)."""
    t0 = time.perf_counter()
    times = {}
    top = os.path.dirname(bake)
    clip_path = os.path.join(top, "clip.json")
    for p in (os.path.join(bake, "bake.json"), walk_path(bake)) + ((clip_path,) if clip else ()):
        if not os.path.exists(p):
            raise Refused(f"no {os.path.basename(p)} from the last bake")
    from .bake import _Scene
    S = _Scene(scene, doc)
    with open(os.path.join(bake, "bake.json"), "rb") as fh:
        raw = fh.read()                          # its text: the splice patches the records it changes in place
    doc = json.loads(raw)                        # the bake's, from here on
    shots = S.scene_json("mk_shots", "[]")
    want = sorted({c for e in shots for c in (e.get("cameras") or {}).values() if c in S.objects})
    if [c["name"] for c in doc["cameras"]] != want:
        raise Refused("the shot cameras are not the bake's")
    if any(c not in want for c in cams):
        raise Refused("a camera made again is not one of the shot table's")
    times["read"] = time.perf_counter() - t0

    t = time.perf_counter()
    work = bake + ".cameras"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, "meshes"))
    with open(walk_path(bake), encoding="utf-8") as fh:
        walk = json.load(fh)
    for nm, d in walk["meshes"].items():
        os.symlink(d, os.path.join(work, "meshes", nm))
    with open(os.path.join(work, "bones.json"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(walk["bones"], ensure_ascii=False))
    new = os.path.join(work, "out", "bake")
    os.makedirs(os.path.dirname(new))
    cmd = [str(rig_bin or NB.rig_bin()), "bake", scene, bake, new, "--bones", os.path.join(work, "bones.json"),
           "--meshes", os.path.join(work, "meshes"), "--cameras", ",".join(cams)]
    if clip:
        cmd.append("--clip")
    for a, b in walk["remap"]:
        cmd += ["--remap", f"{a}={b}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        shutil.rmtree(work, ignore_errors=True)
        raise Refused(f"mkr-rig bake --cameras failed: {(r.stderr.strip() or r.stdout.strip())[-2000:]}")
    times["walk"] = time.perf_counter() - t

    t = time.perf_counter()
    with open(os.path.join(new, "bake.json"), encoding="utf-8") as fh:
        got = json.load(fh)
    n = doc["frames"]
    put = []                                         # (old offset in floats, new offset, floats)
    old_cams, got_cams = {c["name"]: c for c in doc["cameras"]}, {c["name"]: c for c in got["cameras"]}
    edits = [(r, _dump(r)) for c in cams for r in (old_cams[c], doc["lit"]["cameras"][c])]  # (record, its old text)
    old_top = {k: _dump(doc[k]) for k in ("cut", "shots")}
    from ..core import fisheye as FE
    for c in cams:
        for field, w in ROWS.values():
            put.append((old_cams[c][field], got_cams[c][field], n * w))
        cd = S.cameras[S.objects[c]["data"]]["props"]
        rec = old_cams[c]
        rec.update(sensor=float(cd["sensor_width"]), sensor_height=float(cd["sensor_height"]), fit=cd["sensor_fit"])
        rec.pop("fisheye", None)
        fish = FE.params(cd)
        if fish is not None:
            rec["fisheye"] = {"projection": fish[0], "lens": fish[1], "field": fish[2]}
        lo, lg = doc["lit"]["cameras"][c], got["lit"]["cameras"][c]
        width = {m[0]: m[1] for m in got["per_frame"]}.get(lg["offset"])
        if width is None or lo.get("frames") != lg.get("frames") or \
                {m[0]: m[1] for m in doc["per_frame"]}.get(lo["offset"]) != width:
            raise Refused(f"camera {c!r}: its lit row is not laid out as the bake's")
        put.append((lo["offset"], lg["offset"], n * width))
        lo["type"] = S.cameras[S.objects[c]["data"]]["props"]["type"]
    fps, frame0 = doc["fps"], doc["frame0"]
    doc["cut"] = {o["name"]: [{"shot": e["name"], "from": round((e["from"] - frame0) / fps, 4),
                               "to": round((e["to"] - frame0) / fps, 4), "camera": e["cameras"].get(o["name"])}
                              for e in sorted((e for e in shots if not e.get("plate")), key=lambda e: e["from"])
                              if e["cameras"].get(o["name"])] for o in doc["outputs"]}
    doc["shots"] = shots
    part = bake + ".part"
    shutil.rmtree(part, ignore_errors=True)
    subprocess.run(["cp", "-a", "--reflink=auto", bake, part], check=True)
    rows = np.memmap(os.path.join(new, "bake.bin"), "<u4", "r")
    with open(os.path.join(part, "bake.bin"), "r+b") as fh:
        for at, src, cnt in put:
            fh.seek(4 * at)
            fh.write(rows[src:src + cnt].tobytes())
    del rows
    patches = _patch(raw, [(old, _dump(r)) for r, old in edits] +
                     [(f'"{k}": {old}', f'"{k}": {_dump(doc[k])}') for k, old in old_top.items()])
    if patches is None:                          # a record changed its length: the file written again
        with open(os.path.join(part, "bake.json"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, ensure_ascii=False))
    elif patches:
        with open(os.path.join(part, "bake.json"), "r+b") as fh:
            for at, b in patches:
                fh.seek(at)
                fh.write(b)
    report = None
    if clip:
        report = _merge_clip(clip_path, os.path.join(os.path.dirname(new), "clip.json"), cams, shots)
    shutil.rmtree(bake)
    os.replace(part, bake)
    times["splice"] = time.perf_counter() - t

    keys = []
    if clip:
        with open(clip_path, encoding="utf-8") as fh:
            keys = json.load(fh)["keys"]           # every shot camera's: the kept scene is the one before the bake
    shutil.rmtree(work, ignore_errors=True)
    os.utime(os.path.join(bake, "bake.json"))      # newer than the scene file the keys save: not stale
    res = {"out": bake, "cameras": list(cams), "times": {k: round(v, 2) for k, v in times.items()},
           "seconds": round(time.perf_counter() - t0, 2)}
    if report is not None:
        res["clip_report"] = report
    return res, keys


def _merge_clip(path, part, cams, shots):
    """clip.json with the cameras `cams` as the search `part` (theirs alone) found them: their keys in place, what it
    saw on their live frames under each camera's place among all live there (`shots`: the shot table), the report over every camera's keys.
    The report written; the file replaced."""
    with open(path, encoding="utf-8") as fh:
        old = json.load(fh)
    with open(part, encoding="utf-8") as fh:
        new = json.load(fh)
    by = {k["camera"]: k for k in new["keys"]}
    if set(by) != set(cams) or not set(cams) <= {k["camera"] for k in old["keys"]}:
        raise Refused("the clip search keyed other cameras than the bake's")
    old["keys"] = [by.get(k["camera"], k) for k in old["keys"]]
    live = {}                                      # frame -> cameras live on it, as `clip::walk::live` orders them
    for e in shots:
        for c in e["cameras"].values():
            for f in range(int(e["keyed"][0]), int(e["keyed"][1]) + 1):
                live.setdefault(f, []).append(c)
    seen = old["seen"]
    for key, v in new["seen"].items():
        f, j = key.split(",")
        mine = [c for c in live.get(int(f), []) if c in by]
        seen[f"{f},{live[int(f)].index(mine[int(j)])}"] = v
    old["report"] = _report([v for k in old["keys"] for v in k["values"]], len(old["keys"]))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(old, ensure_ascii=False) + "\n")   # as the search writes it (clip::walk `Clip::json`)
    return old["report"]


def _report(values, cameras):
    """`clip::walk::report`, as the search's report writes it."""
    rep = {"in": "bake"}
    if not values:
        return rep
    v = sorted(values)
    n = len(v)
    med = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0
    rep.update(cameras=cameras, frames=n, near_m=[float(f"{v[0]:.4f}"), float(f"{med:.3f}"), float(f"{v[-1]:.2f}")],
               touching=sum(1 for x in values if x <= 0.001))
    return rep


def _dump(v):
    """A value's text as bake.json holds it (Python's `json.dumps` defaults, which the assembler's writer matches)."""
    return json.dumps(v, ensure_ascii=False)


def _patch(raw, edits):
    """Where bake.json's bytes `raw` take each (old text, new text) of `edits` that changed: [(offset, new bytes)];
    None when an old text is not found exactly once or its new text has another length (the file is then written
    again whole)."""
    out = []
    for old, new in edits:
        if old == new:
            continue
        o, n = old.encode("utf-8"), new.encode("utf-8")
        if len(o) != len(n):
            return None
        at = raw.find(o)
        if at < 0 or raw.find(o, at + 1) >= 0:
            return None
        out.append((at, n))
    return out
