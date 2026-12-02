"""mk round: a round of a video as one command: build, draw what changed, compare with the last accepted frames by
shot, run the checks; on a pass post and hand over a packet of exactly the frames that moved."""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from ..render import rounddiff as RD
from .common import CHECK_FAILED, OK, RUNTIME, USAGE, UsageError, add_project_arg, emit, get_project
from .render import PRESETS, frames_dir

HELP = """A round, in order (docs/design.md: The round):
  1. mk build as it is (nothing, a look, a camera, one member, whole); --no-build: the round on what is built.
  2. mk render --engine mkr --no-blender of the whole clip: its by_shot (kept, drawn, why).
  3. the diff against the baseline, renders/<preset>/<output>.accepted/ (the frames of the last `mk round --accept`):
     frames whose keys agree are not opened, the others' files compared by one `mkr diff`; by shot and layer (frame,
     plate/NAME, figure, point): frames, runs, pixels, the largest difference, the changed box. With --expect (or the
     project's [round] expect = [...]) a changed shot not named fails the round; without, the diff only reports.
  4. every [[check]] of the project, as mk check runs them: a failed check fails the round.
  5. on a pass: mk post --preset PRESET --gpu --output NAME (not with --no-post), then the packet
     out/round/<stamp>/: report.json, report.md and sheets/<shot>__<layer>.png, a before|after sheet of each changed
     shot and layer's most changed frames, cropped to the changed box.
Exit 0 only on a pass, 1 on a failed round, 2 usage, 3 a step that broke.

`mk round --accept`: the frames as they stand become the baseline (a reflink copy with keys.json and the mk.toml that
made them); nothing else runs.

Examples:
  mk round --output 9x16                         # the round; the diff reports what moved
  mk round --output 9x16 --expect kit,house2     # ... and fails if anything else moved
  mk round --output 9x16 --no-build --no-post    # on what is built, no videos
  mk round --output 9x16 --accept                # the frames on disk are the new baseline
"""


def add(sub):
    p = sub.add_parser("round", help="build, render, diff against the accepted frames by shot, check, post",
                       description=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=sorted(PRESETS), default="final", help="the render's preset (default final)")
    p.add_argument("--output", metavar="NAME", help="the output (default: the project's only one)")
    p.add_argument("--expect", metavar="SHOT[,SHOT...]", help="the shots this round may change: another one fails it")
    p.add_argument("--no-build", action="store_true", help="the round on what is built: no mk build")
    p.add_argument("--no-post", action="store_true", help="no mk post on a pass (the packet is still made)")
    p.add_argument("--accept", action="store_true", help="make the frames on disk the baseline, and nothing else")
    add_project_arg(p)
    p.set_defaults(func=run)


def baseline_dir(frames):
    """The baseline of a frames folder: `<output>.accepted` beside it."""
    return frames.with_name(frames.name + ".accepted")


def _mk(argv):
    """One mk command in its own process (its progress on our stderr): (exit code, its JSON report (the last JSON value
    it printed), seconds)."""
    t0 = time.time()
    proc = subprocess.run([sys.executable, "-m", "mkmmd.cli.main", *argv], stdout=subprocess.PIPE, text=True)
    out, doc, at, dec = proc.stdout, {}, 0, json.JSONDecoder()
    while True:
        at = out.find("{", at)
        if at < 0:
            break
        try:
            doc, at = dec.raw_decode(out, at)
        except ValueError:
            doc = {"stdout": out[-2000:]}
            break
    return proc.returncode, doc, round(time.time() - t0, 2)


def _copy(src, dst):
    """`dst` as a reflink copy of the folder `src` (cp -a --reflink=auto), made beside it and swapped in whole."""
    part, old = dst.with_name(dst.name + ".part"), dst.with_name(dst.name + ".old")
    for d in (part, old):
        if d.exists():
            shutil.rmtree(d)
    proc = subprocess.run(["cp", "-a", "--reflink=auto", str(src), str(part)], stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        shutil.rmtree(part, ignore_errors=True)
        raise RuntimeError(f"cp {src} {part}: {proc.stderr.strip()}")
    if dst.exists():
        dst.rename(old)
    part.rename(dst)
    if old.exists():
        shutil.rmtree(old)


def accept(proj, frames):
    t0 = time.time()
    if not (frames / "keys.json").is_file():
        raise UsageError(f"{frames} holds no keys.json: render it with mkr (mk render --engine mkr) before accepting it")
    base = baseline_dir(frames)
    _copy(frames, base)
    shutil.copy2(proj.root / "mk.toml", base / "mk.toml")
    from ..render import reuse as RU
    return {"accepted": str(base), "frames": len(RD._top(base)), "keys": len(RU.load(base)),
            "seconds": round(time.time() - t0, 2)}


def _shots(proj):
    """The cut's shot table as the scene's bake has it (what mk render's by_shot reads), [] without a bake."""
    try:
        return json.loads((proj.blend.with_suffix(".bake") / "bake.json").read_text(encoding="utf-8")).get("shots") or []
    except (OSError, ValueError, AttributeError):
        return []


def _expect(args, proj, shots):
    names = [s.strip() for s in args.expect.split(",") if s.strip()] if args.expect else \
        (proj.data.get("round") or {}).get("expect")
    if names is None:
        return None
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise UsageError(f"[round] expect = {names!r}: a list of shot names")
    known = {s.get("name") for s in shots if not s.get("plate")}
    wrong = [n for n in names if known and n not in known]
    if wrong:
        raise UsageError(f"--expect: no shot named {wrong} (the cut's: {sorted(n for n in known if n)})")
    return names


def run(args):
    proj = get_project(args, required=True)
    if args.output:
        out = next((o for o in proj.outputs if o.name == args.output), None)
        if out is None:
            raise UsageError(f"no [[output]] named {args.output!r} (the project's: {[o.name for o in proj.outputs]})")
    elif len(proj.outputs) == 1:
        out = proj.outputs[0]
    else:
        raise UsageError(f"pass --output (the project's: {[o.name for o in proj.outputs]})")
    frames = frames_dir(proj, args.preset, out.name)
    if args.accept:
        if args.expect or args.no_build or args.no_post:
            raise UsageError("--accept only copies the frames: no other flag")
        emit(accept(proj, frames))
        return OK
    t0 = time.time()
    shots = _shots(proj)
    expect = _expect(args, proj, shots)
    report = {"project": str(proj.root), "output": out.name, "preset": args.preset, "expect": expect,
              "steps": {}, "ok": False}
    steps = report["steps"]
    common = ["--project", str(proj.root)]

    def done(code, why=None):
        if why:
            report["failed"] = why
        report["seconds"] = round(time.time() - t0, 2)
        emit(report)
        return code

    # 1. the build
    if args.no_build:
        steps["build"] = {"skipped": "--no-build: the round on what is built"}
    else:
        code, doc, s = _mk(["build", *common])
        steps["build"] = {"code": code, "seconds": s, "unchanged": "unchanged" in doc,
                          **({"error": doc.get("error")} if code else {})}
        if code:
            return done(code if code in (CHECK_FAILED, USAGE) else RUNTIME, "build")
        shots = _shots(proj)                         # a build can move the cut
    # 2. the render: what changed is drawn, the rest kept by its key
    code, doc, s = _mk(["render", *common, "--preset", args.preset, "--output", out.name, "--engine", "mkr",
                        "--no-blender"])
    rep = (doc.get("outputs") or {}).get(out.name) or {}
    steps["render"] = {"code": code, "seconds": s, "rendered": rep.get("rendered"),
                       "by_shot": rep.get("by_shot") or [], **({"error": doc.get("error")} if code else {}),
                       **({"blender_would_draw": doc["blender_would_draw"]} if "blender_would_draw" in doc else {}),
                       **({"stale": rep["stale"]} if rep.get("stale") else {})}
    if code:
        return done(code if code in (CHECK_FAILED, USAGE) else RUNTIME, "render")
    # 3. the diff against the baseline
    base = baseline_dir(frames)
    work = proj.mk_dir / "round"
    if not base.is_dir():
        steps["diff"] = {"skipped": f"no baseline {base}: `mk round --accept` makes one"}
        diff = None
    else:
        try:
            diff = RD.diff(base, frames, shots, work, expect)
        except RD.DiffError as e:
            steps["diff"] = {"error": str(e)}
            return done(RUNTIME, "diff")
        steps["diff"] = {k: v for k, v in diff.items() if k != "raw"}
        steps["diff"]["baseline"] = str(base)
    # 4. the checks
    if not proj.checks:
        steps["checks"] = {"skipped": "the project has no [[check]]"}
        checks_ok = True
    else:
        code, doc, s = _mk(["check", *common])
        checks_ok = code == OK
        steps["checks"] = {"code": code, "seconds": s, "passed": doc.get("passed"), "failed": doc.get("failed"),
                           "results": doc.get("results") or [], **({"error": doc.get("error")} if "error" in doc else {})}
        if code not in (OK, CHECK_FAILED):
            return done(code, "checks")
    why = []
    if diff and diff["unexpected"]:
        why.append("unexpected shots " + ", ".join(diff["unexpected"]))
    if not checks_ok:
        why.append("checks")
    if why:
        return done(CHECK_FAILED, "; ".join(why))
    # 5. a pass: the post, then the packet
    if args.no_post:
        steps["post"] = {"skipped": "--no-post"}
    else:
        code, doc, s = _mk(["post", *common, "--preset", args.preset, "--gpu", "--output", out.name])
        steps["post"] = {"code": code, "seconds": s, **({"error": doc.get("error")} if code else {}),
                         "videos": doc.get("videos") or doc.get("outputs")}
        if code:
            return done(code if code in (CHECK_FAILED, USAGE) else RUNTIME, "post")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    packet = proj.root / "out" / "round" / stamp
    t1 = time.time()
    sheets = {}
    if diff and diff["raw"].get("changed"):
        try:
            made = RD.call(base, frames, RD.worst(diff["raw"], shots), work, sheets=packet / "sheets")
        except RD.DiffError as e:
            steps["packet"] = {"error": str(e)}
            return done(RUNTIME, "packet")
        sheets = {k: str(Path(v).relative_to(packet)) for k, v in made["sheets"].items()}
    report["ok"] = True
    report["packet"] = str(packet)
    steps["packet"] = {"seconds": round(time.time() - t1, 2), "sheets": len(sheets)}
    report["seconds"] = round(time.time() - t0, 2)
    packet.mkdir(parents=True, exist_ok=True)
    (packet / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    (packet / "report.md").write_text(markdown(report, sheets), encoding="utf-8")
    emit(report)
    return OK


def _runs(rs):
    return ", ".join(f"{a}-{b}" if b > a else str(a) for a, b in rs)


def markdown(report, sheets):
    """The packet's report.md: the steps' seconds, then by shot: kept, drawn, what changed against the baseline (frames,
    pixels, where, the sheet), then the checks."""
    st = report["steps"]
    lines = [f"# Round {Path(report['packet']).name}: {'PASS' if report['ok'] else 'FAIL'}", "",
             f"Project `{report['project']}`, output `{report['output']}`, preset `{report['preset']}`; expected: "
             + (", ".join(report["expect"]) if report["expect"] is not None else "anything (the diff only reports)"),
             "", "| step | seconds | |", "|---|---|---|"]
    for name in ("build", "render", "diff", "checks", "post", "packet"):
        s = st.get(name) or {}
        note = s.get("skipped") or ("unchanged" if s.get("unchanged") else "")
        if name == "render":
            note = f"drawn {s.get('rendered')}"
        if name == "diff" and "skipped" not in s:
            note = (f"{s['same_key']} of {s['frames']} frames kept their key (not opened); {s['compared']} files "
                    f"compared, {s['same_bytes']} the same bytes, {s['decoded']} decoded")
        if name == "checks" and "skipped" not in s:
            note = f"{s.get('passed')} passed, {s.get('failed')} failed"
        lines.append(f"| {name} | {s.get('seconds', '')} | {note} |")
    lines.append(f"| round | {report['seconds']} | |")
    diff = (st.get("diff") or {}).get("by_shot") or {}
    render = {}
    for line in (st.get("render") or {}).get("by_shot") or []:
        shot, _, rest = line.partition(": ")
        render[shot] = rest
    lines += ["", "## By shot", ""]
    if "skipped" in (st.get("diff") or {}):
        lines += [f"No diff: {st['diff']['skipped']}", ""]
    for shot in list(dict.fromkeys([*render, *diff])):
        lines.append(f"### {shot}{'' if shot in diff else ' (unchanged)'}")
        if shot in render:
            lines.append(f"- render: {render[shot]}")
        for layer, g in (diff.get(shot) or {}).items():
            where = ""
            if g.get("box"):
                x0, y0, x1, y1 = g["box"]
                where = f", where x {x0:.2f}-{x1:.2f}, y {y0:.2f}-{y1:.2f} (from the top left)"
            what = f"{g['bytes']} files' bytes" if g.get("bytes") else \
                f"{g['pixels']} pixels ({g['pixels8']} by more than 8 levels), max {g['max']}"
            miss = "".join(f", {n} files {dict(now='new', baseline='gone').get(side, 'on neither side')}"
                           for side, n in (g.get("only_in") or {}).items())
            sheet = sheets.get(RD.tag(shot, layer))
            lines.append(f"- {layer}: {g['frames']} frames ({_runs(g['runs'])}), {what}{where}{miss}"
                         + (f"; sheet [{sheet}]({sheet})" if sheet else ""))
        lines.append("")
    checks = (st.get("checks") or {}).get("results") or []
    if checks:
        lines += ["## Checks", ""]
        for r in checks:
            lim = " ".join(f"{k} {r[k]}" for k in ("min", "max") if r.get(k) is not None)
            val = r.get("value")
            val = f"{val:.4g}" if isinstance(val, (int, float)) else str(val)
            lines.append(f"- {'ok' if r.get('ok') else 'FAIL'} {r.get('name')}: {r.get('error') or val}"
                         + (f" ({lim})" if lim else ""))
        lines.append("")
    return "\n".join(lines)
