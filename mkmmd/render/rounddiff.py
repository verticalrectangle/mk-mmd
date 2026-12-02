"""mk round's diff (docs/design.md: The round): an output's frames against the baseline, the frames of the last accepted
round, by shot and layer.

Keys first: a frame whose key (keys.json, mkmmd.render.reuse) is the baseline's is the same picture, it and its layers,
and none of its files is opened; when every frame's key agrees not even the folders are walked. The files of the other
frames (the frame, and its layers below the folder: `plate/NAME/`, `figure/ID/`, `point/ID/`...) are compared by ONE
native process, `mkr diff` (mkr/mkr/src/diff.rs): the same bytes are the same file, a PNG that differs is compared pixel
by pixel, any other file by its bytes. Python plans, starts it and groups what it says by shot (the bake's shot table,
mkmmd.core.shotstyle.shot_at) and layer (`frame`, `plate/NAME`, `figure`, `point`, ...)."""
import json
import os
import re
import subprocess
from pathlib import Path

from ..core import shotstyle as SS
from . import mkr as MKR
from . import reuse as RU

FILE = re.compile(r"^(\d{5})\.[A-Za-z0-9]+$")       # a frame's file: NNNNN.png, NNNNN.json (not .part, not keys.json)
SHEET_ROWS = 4                                       # the most changed frames a sheet shows


class DiffError(RuntimeError):
    pass


def frame_of(rel):
    """The frame number of a file relative to the frames folder (`00361.png`, `plate/NAME/00361.png`)."""
    return int(rel.rsplit("/", 1)[-1][:5])


def layer_of(rel):
    """The layer a file belongs to: `frame` for the frames themselves, `plate/NAME` for a plate shot's frames, else the
    layer's folder (`figure`, `point`, `matte`, `screen`, ...)."""
    parts = rel.split("/")
    if len(parts) == 1:
        return "frame"
    if parts[0] == "plate" and len(parts) > 2:
        return f"plate/{parts[1]}"
    return parts[0]


def _top(d):
    """The frame numbers of the frames at the top of a folder (a scan of its names, no file opened)."""
    if not d.is_dir():
        return set()
    with os.scandir(d) as it:
        return {int(e.name[:5]) for e in it if FILE.match(e.name) and e.is_file()}


def listing(d, frames):
    """{frame: [files relative to `d`]} of `frames` (a set) in a frames folder and its layers' folders, by their names."""
    out = {}

    def walk(path, rel):
        with os.scandir(path) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    walk(e.path, rel + e.name + "/")
                elif FILE.match(e.name):
                    f = int(e.name[:5])
                    if f in frames:
                        out.setdefault(f, []).append(rel + e.name)
    if d.is_dir():
        walk(d, "")
    return out


def plan(base, now):
    """What the diff of the frames folder `now` against `base` opens: {frames: frames in either, same_key: frames whose
    key is the baseline's (not opened), compare: [files of the others, in both folders' listings, sorted]}."""
    ka, kb = RU.load(base), RU.load(now)
    frames = _top(base) | _top(now) | set(ka) | set(kb)
    todo = {f for f in frames if ka.get(f) is None or ka.get(f) != kb.get(f)}
    files = set()
    if todo:
        for d in (base, now):
            for fs in listing(d, todo).values():
                files.update(fs)
    return {"frames": len(frames), "same_key": len(frames) - len(todo), "compare": sorted(files, key=lambda r: (frame_of(r), r))}


def call(base, now, items, work, sheets=None, rows=SHEET_ROWS):
    """`mkr diff` of `items` (paths, or (path, tag) pairs: a tag puts the file on that tag's sheet in `sheets`) in `base`
    against `now`; its report (mkr/mkr/src/diff.rs). `work`: where the list and the report are written."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    lst, out = work / ("sheets.txt" if sheets else "diff.txt"), work / ("sheets.json" if sheets else "diff.json")
    lst.write_text("".join((f"{i[0]}\t{i[1]}" if isinstance(i, tuple) else i) + "\n" for i in items), encoding="utf-8")
    argv = [str(MKR.binary()), "diff", "--a", str(base), "--b", str(now), "--list", str(lst), "--json", str(out)]
    if sheets:
        argv += ["--sheets", str(sheets), "--max-sheets", str(rows)]
    proc = subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise DiffError(f"mkr diff failed ({proc.returncode}): {proc.stderr.strip()[-800:]}")
    return json.loads(out.read_text(encoding="utf-8"))


def runs(frames):
    """Sorted frame numbers as [[first, last], ...] of consecutive ones."""
    out = []
    for f in sorted(frames):
        if out and f == out[-1][1] + 1:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def shot_name(shots, frame):
    return (SS.shot_at(shots, frame) or {}).get("name", "-")


def group(report, shots):
    """`mkr diff`'s report by shot and layer: {shot: {layer: {frames, runs, pixels, pixels8, max, box}}}, `box` the union
    of the changed pixels' boxes in frame fractions [x0, y0, x1, y1] from the top left (None for a layer of other files,
    whose `bytes` counts the files that differ); a file on one side only counts in `only_in` ({now, baseline: files})."""
    acc = {}
    for rec in report.get("changed", ()):
        f, rel = frame_of(rec["path"]), rec["path"]
        g = acc.setdefault(shot_name(shots, f), {}).setdefault(layer_of(rel), {"frames": set(), "pixels": 0,
                                                                              "pixels8": 0, "max": 0, "box": None})
        g["frames"].add(f)
        if rec.get("bytes"):
            g["bytes"] = g.get("bytes", 0) + 1
            continue
        g["pixels"] += rec["pixels"]
        g["pixels8"] += rec["pixels8"]
        g["max"] = max(g["max"], rec["max"])
        w, h = rec["size"]
        x0, y0, x1, y1 = rec["box"]
        b = [x0 / w, y0 / h, x1 / w, y1 / h]
        g["box"] = b if g["box"] is None else [min(g["box"][0], b[0]), min(g["box"][1], b[1]),
                                               max(g["box"][2], b[2]), max(g["box"][3], b[3])]
    for rec in report.get("missing", ()):
        f, rel = frame_of(rec["path"]), rec["path"]
        g = acc.setdefault(shot_name(shots, f), {}).setdefault(layer_of(rel), {"frames": set(), "pixels": 0,
                                                                              "pixels8": 0, "max": 0, "box": None})
        g["frames"].add(f)
        side = {"a": "now", "b": "baseline"}.get(rec["side"], "neither")
        g.setdefault("only_in", {})[side] = g.get("only_in", {}).get(side, 0) + 1
    out = {}
    for shot in sorted(acc, key=lambda s: min(min(g["frames"]) for g in acc[s].values())):
        out[shot] = {}
        for layer in sorted(acc[shot], key=lambda name: (name != "frame", name)):
            g = acc[shot][layer]
            g["runs"] = runs(g["frames"])
            g["frames"] = len(g["frames"])
            if g["box"] is not None:
                g["box"] = [round(v, 4) for v in g["box"]]
            out[shot][layer] = g
    return out


def unexpected(by_shot, expect):
    """The changed shots `expect` does not name (none when nothing is expected: the diff only reports)."""
    return [] if expect is None else [s for s in by_shot if s not in set(expect)]


def tag(shot, layer):
    """A sheet's file name for a shot and a layer."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{shot}__{layer}")


def worst(report, shots, rows=SHEET_ROWS):
    """The files the sheets show: each shot and layer's `rows` most changed PNGs, as (path, tag) pairs."""
    by = {}
    for rec in report.get("changed", ()):
        if rec.get("bytes"):
            continue
        key = tag(shot_name(shots, frame_of(rec["path"])), layer_of(rec["path"]))
        by.setdefault(key, []).append(rec)
    out = []
    for key, recs in sorted(by.items()):
        recs.sort(key=lambda r: (-r["pixels"], r["path"]))
        out += [(r["path"], key) for r in recs[:rows]]
    return out


def diff(base, now, shots, work, expect=None):
    """The diff of the frames folder `now` against the baseline `base`: {frames, same_key, compared, opened (files read
    by mkr diff), decoded, by_shot (`group`), unexpected, seconds, report: mkr diff's report file}."""
    import time
    t0 = time.time()
    p = plan(base, now)
    out = {"frames": p["frames"], "same_key": p["same_key"], "compared": len(p["compare"])}
    report = call(base, now, p["compare"], work) if p["compare"] else {"changed": [], "missing": [], "decoded": 0,
                                                                       "same_bytes": 0, "seconds": 0.0}
    out["decoded"], out["same_bytes"], out["mkr_seconds"] = report["decoded"], report["same_bytes"], report["seconds"]
    out["by_shot"] = group(report, shots)
    out["unexpected"] = unexpected(out["by_shot"], expect)
    out["seconds"] = round(time.time() - t0, 2)
    out["raw"] = report
    return out
