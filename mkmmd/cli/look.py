"""mk look: render quick views to look at (cut, cameras, orbits around a target), with strips, sheets, A/B and guides."""
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import bridge
from .. import config as CFG
from .. import cutfx as CF
from .. import footage as FT
from .. import framefx as FF
from .. import mandala as MDF
from .. import pageturn as PAGE
from .. import picturefx as PFX
from .. import pixmap as PX
from .. import post as P
from ..core import cast as CN
from ..core import framefx as FX
from ..core import screentype as SRT
from ..core import transition as TR
from ..ref.photos import ascii_text
from .common import add_project_arg, cut_breath, cut_plan, emit, get_project, parse_frames, scene_path, UsageError

PRESETS = {"front": (0, 8), "3q": (35, 12), "left": (90, 8), "back": (180, 10), "right": (-90, 8),
           "3q_right": (-35, 12), "3q_back": (145, 15), "top": (0, 80), "low": (0, -20)}

HELP = """Render quick views of a scene to look at. Nothing is saved to the .blend.

Views:
  (default)          the cut: the scene camera with its timeline markers, once per output of mk.toml
  --cam NAME         through a named camera
  --view LIST        preset directions around --target, relative to the cast member's facing:
                     """ + " ".join(PRESETS) + """
                     or yaw:elev pairs such as 20:15 (degrees; yaw 0 = in front, 90 = the model's left)
  Engine: mkr (the default) draws the images from the scene's bake (`mk build` writes it), at --size's share of each
  output: the cut, and a shot's camera with --cam <shot>@<output>. It refuses, before drawing anything, a bake older than
  the scene and anything it cannot draw: nothing is rendered in Blender. Orbit views (--view), --hide, --ab, --map and a
  SCENE.blend argument need a Blender engine (--engine eevee, workbench or cycles).
  Shots of the cut with a render-time look (`style = "silhouette"` or `"vector"`, `reflection = {...}` in [[shot]]) are
  drawn in it, as `mk render` draws them; --no-styles draws every shot as it is lit. Frames inside a [[transition]] /
  [[insert]] / [[glitch]] or an [[fx]], and frames with screen type are previewed composited, as `mk post` makes them (the
  frames an echo, a slitscan or a push reads are rendered beside them); a frame of the loop's wrap (a page turn at the
  clip's end) turns over frame 0 as finished, which the cut draws beside it.

Layout: one image per frame, view and output, written to --out as <view>_<output>_<frame>.jpg (the cut is view `cut`,
orbit views are named after their preset or yaw_elev, orbits without --output are the square output `sq`); --sheet adds
a contact sheet (rows = view x output, columns = frames), --strip one row per view, --ab OTHER.blend renders the same
views there and pairs them side by side, --guides draws thirds and the 5 % safe area. --ref PHOTO[,PHOTO...] writes
ref.jpg: each reference photo beside a rendered view at the render's height, to compare a model with the real thing at
the same angle (photo i goes with view i; one photo is repeated beside every view and one view beside every photo; a
view is its first frame and size).

Measuring: --map writes <image>.map.npz beside every image, what is at each of its pixels (material, object, the point
in the world and on the model at rest, its depth) from the scene's own geometry seen through the image's camera; `mk
measure` reads edges, extents, gaps, points and distances off it in pixels and centimetres, and `mk mark` draws a grid
to read positions and a plan (lines, curves, fills, circles, labels, in pixels or world points) on the image.

Examples:
  mk look --frames 200,400,600 --sheet                       # the cut, every aspect
  mk look --view front,left,back --target 'bone("head").head' --dist 0.6 --frames 300 --sheet
  mk look --frames t=0:1.3:0.3 --sheet --no-styles           # the lightning shot as it is lit, not as the flat look
  mk look --view 3q --target 'bone("elbow.L").head' --dist 0.35 --lens 60 --frames 189:189
  mk look --cam CloseUp --frames t=2:4:0.5 --strip --engine workbench
  mk look --frames 1 --view 35:12,90:8 --target '(0, 0, 0.7)' --dist 7 --ref refs/car/front_left.jpg,refs/car/side.jpg
  mk look --frames 61 --view front --target '(0, 0, 1.07)' --dist 1.1 --lens 60 --size 1100 --map
"""


def add(sub):
    p = sub.add_parser("look", help="render quick views (cut, cameras, orbits); sheets and A/B", description=HELP,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", nargs="?", metavar="SCENE.blend", help="default: the project's scene")
    p.add_argument("--frames", required=True, help="frame spec: 181:280 (inclusive), 181:280:5 (step), 100,140,200, "
                   "t=1.5:3.0 (clip seconds, needs a project), all")
    p.add_argument("--cam", action="append", metavar="NAME", help="named camera (repeatable)")
    p.add_argument("--view", help="comma list of presets or yaw:elev pairs (orbit views around --target)")
    p.add_argument("--target", help="expression for the orbit target (default: the cast's head)")
    p.add_argument("--dist", type=float, default=1.0, help="orbit distance (m, default 1)")
    p.add_argument("--lens", type=float, default=50.0, help="orbit lens (mm, default 50)")
    p.add_argument("--cast", help="cast member: whose facing the presets follow and whose head is the default target")
    p.add_argument("--output", action="append", metavar="NAME", help="output(s) from mk.toml (default: all for the "
                   "cut and cameras, square for orbits)")
    p.add_argument("--size", type=int, default=640, help="longest image side in pixels (default 640)")
    p.add_argument("--engine", choices=("mkr", "eevee", "workbench", "cycles"), default="mkr",
                   help="mkr (default: mk's renderer, from the scene's bake), or Blender's eevee, workbench (fast, flat) "
                   "or cycles")
    p.add_argument("--samples", type=int, default=16, help="render samples (default 16)")
    p.add_argument("--hide", action="append", default=[], metavar="OBJECT", help="hide an object (repeatable)")
    p.add_argument("--no-styles", action="store_true", help="draw every shot as it is lit, ignoring its silhouette / "
                   "reflection look (the cut shows them by default, as `mk render` draws them)")
    p.add_argument("--no-transitions", action="store_true", help="show the cut's frames without the [[transition]] / "
                   "[[insert]] / [[glitch]] effects (by default a frame inside one is previewed composited, as `mk post` "
                   "makes it)")
    p.add_argument("--sheet", action="store_true", help="also write a contact sheet")
    p.add_argument("--strip", action="store_true", help="also write one strip per view")
    p.add_argument("--ab", metavar="OTHER.blend", help="render the same views on another scene and pair them")
    p.add_argument("--ref", action="append", metavar="PHOTO[,PHOTO...]", help="reference photos to show beside the "
                   "rendered views in ref.jpg (same height; mk ref photos fetches licensed ones)")
    p.add_argument("--guides", action="store_true", help="draw thirds and the safe area")
    p.add_argument("--map", action="store_true", help="also write <image>.map.npz beside each image: what is at each "
                   "pixel, for mk measure and mk mark")
    p.add_argument("--out", help="folder (default: <project>/.mk/look/<time> or ~/.cache/mk/look/<time>)")
    add_project_arg(p)
    p.set_defaults(func=run)


def _sizes(names, proj, square, longest):
    def fit(w, h):
        s = longest / max(w, h)
        return max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)
    if names:
        if not proj:
            raise UsageError("--output needs a project")
        return [dict(name=o.name, **dict(zip(("w", "h"), fit(*o.size)))) for o in map(proj.output, names)]
    if square or not proj or not proj.outputs:
        return [{"name": "sq", "w": longest, "h": longest}]
    return [dict(name=o.name, **dict(zip(("w", "h"), fit(*o.size)))) for o in proj.outputs]


def _font(px):
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def guides(path, safe=0.05):
    im = Image.open(path).convert("RGB")
    d = ImageDraw.Draw(im)
    w, h = im.size
    for k in (1, 2):
        d.line([(w * k / 3, 0), (w * k / 3, h)], fill=(156, 207, 216), width=1)
        d.line([(0, h * k / 3), (w, h * k / 3)], fill=(156, 207, 216), width=1)
    d.rectangle([w * safe, h * safe, w * (1 - safe), h * (1 - safe)], outline=(246, 193, 119), width=2)
    im.save(path, quality=90)


def grid(rows, out, label_px=16):
    """rows: [(row label, [(cell label, path), ...])] -> one image."""
    font = _font(label_px)
    cells = [[Image.open(p) for _, p in r] for _, r in rows]
    cw = max(im.width for r in cells for im in r)
    ch = max(im.height for r in cells for im in r)
    pad, top, left = 6, label_px + 8, max(int(font.getlength(lbl)) for lbl, _ in rows) + 16
    ncol = max(len(r) for r in cells)
    sheet = Image.new("RGB", (left + ncol * (cw + pad), len(rows) * (ch + top + pad)), (35, 33, 54))
    d = ImageDraw.Draw(sheet)
    for i, ((lbl, items), ims) in enumerate(zip(rows, cells)):
        y = i * (ch + top + pad)
        d.text((6, y + top + ch // 2 - label_px // 2), lbl, fill=(224, 222, 244), font=font)
        for j, ((clbl, _), im) in enumerate(zip(items, ims)):
            x = left + j * (cw + pad)
            d.text((x, y + 2), clbl, fill=(144, 140, 170), font=font)
            sheet.paste(im, (x, y + top))
    sheet.save(out, quality=90)
    return str(out)


def ref_paths(specs, proj):
    """The reference images named by --ref values (comma lists, repeatable): relative paths are tried from the working
    directory, then from the project folder."""
    out = []
    for spec in specs or []:
        for item in str(spec).split(","):
            item = item.strip()
            if not item:
                continue
            p = Path(item).expanduser()
            if not p.is_absolute() and not p.exists() and proj:
                p = proj.root / p
            if not p.is_file():
                raise UsageError(f"--ref: no such image {item!r}")
            out.append(p)
    if not out:
        raise UsageError("--ref needs at least one image")
    return out


def pair_refs(refs, shots):
    """[(photo, shot)] rows for the side-by-side sheet: photo i beside view i, where a view is its first frame and size;
    the shorter list repeats (one photo beside every view, one view beside every photo)."""
    views = {}
    for s in shots:
        views.setdefault(s["view"], s)
    views = list(views.values())
    return [(refs[i % len(refs)], views[i % len(views)]) for i in range(max(len(refs), len(views)))]


def side_by_side(pairs, out, label_px=14, pad=8):
    """One image, a row per (photo, shot): the photo scaled to the render's height beside it, labelled above."""
    font, top = _font(label_px), label_px + 8
    rows = []
    for ref, shot in pairs:
        render = Image.open(shot["path"]).convert("RGB")
        photo = Image.open(ref).convert("RGB")
        photo = photo.resize((max(1, round(photo.width * render.height / photo.height)), render.height), Image.LANCZOS)
        rows.append((ref, shot, photo, render))
    sheet = Image.new("RGB", (max(p.width + r.width + 3 * pad for _, _, p, r in rows),
                              sum(r.height + top + pad for _, _, _, r in rows) + pad), (35, 33, 54))
    d, y = ImageDraw.Draw(sheet), pad
    for ref, shot, photo, render in rows:
        d.text((pad, y), "reference: " + ascii_text(ref.name)[:60], fill=(246, 193, 119), font=font)
        d.text((2 * pad + photo.width, y), ascii_text(f"{shot['view']} {shot['size']} frame {shot['frame']}"),
               fill=(224, 222, 244), font=font)
        sheet.paste(photo, (pad, y + top))
        sheet.paste(render, (2 * pad + photo.width, y + top))
        y += render.height + top + pad
    sheet.save(out, quality=90)
    return str(out)


def write_maps(shots):
    """The pixel map beside each image the op handed a camera and geometry for (mkmmd.pixmap); returns their paths. The
    geometry files are removed."""
    geos, out = {}, []
    for s in shots:
        g, cam = s.pop("map_geo", None), s.pop("map_camera", None)
        if not g or cam is None:
            continue
        if cam.get("type") not in ("PERSP", "ORTHO"):
            raise UsageError(f"--map: camera {cam.get('name')!r} is {cam.get('type')}; maps take perspective or "
                             "orthographic cameras")
        if g not in geos:
            with np.load(g, allow_pickle=False) as z:
                geos[g] = {k: z[k] for k in z.files}
        s["map"] = PX.Map.make(geos[g], cam).save(PX.map_path(s["path"]))
        out.append(s["map"])
    for g in geos:
        Path(g).unlink(missing_ok=True)
    return out


def _frame_fx(plan, proj, size, layers_dir, stems, output, breath=None):
    """The plan's frame effects over one output of a look: the cut's other frames come from the plates rendered beside
    the images (TR.fx_frames), the projected points and the collages' figures from the layers, a collage's own `shot`
    from its plates there, footage from its clips; with `breath` (mkmmd.post.Breath) each frame's colours its mix's."""
    def frame_of(g):
        shot = TR.cut_shot(plan["cuts"], g)
        if layers_dir is None or shot is None:
            return None
        return P.read(layers_dir / TR.plate_rel(shot, g), size)

    def plate_of(shot, g):
        return None if layers_dir is None else P.read(layers_dir / TR.plate_rel(shot, g), size)

    def point_of(key, g):
        if layers_dir is None:
            raise FileNotFoundError(f"point {key} at frame {g}: no layers were rendered")
        return CF.read_point(layers_dir, key, g, size)

    def figure_of(key, g):
        if layers_dir is None:
            raise FileNotFoundError(f"figure {key} at frame {g}: no layers were rendered")
        return CF.read_figure(layers_dir, key, g, size)

    def bare_of(key, g):
        return None if layers_dir is None else P.read(layers_dir / TR.bare_rel(key, g), size)
    try:
        return FF.FrameFx(plan["fx"], size, fps=proj.fps, frame0=proj.frame0, frame_of=frame_of, point_of=point_of,
                          figure_of=figure_of, stem_of=stems, hits=FF.project_hits(proj.root, proj.data), output=output,
                          footage_of=FT.source(proj.root), font_of=PFX.font_source(proj.root),
                          sprite_of=MDF.sprite_source(proj.root), plate_of=plate_of, bare_of=bare_of, breath=breath)
    except FX.FxError as e:
        raise UsageError(str(e)) from None


def _one_each(frame, items):
    """A frame's layer items, one per file they write (TR.rel_paths): two collages of the same figure ask for one layer,
    and drawing it twice at once races on its file."""
    seen, out = set(), []
    for it in items:
        key = tuple(TR.rel_paths(it, int(frame)))
        if key not in seen:
            seen.add(key)
            out.append(it)
    return out


def _mkr_shots(args, proj, frames, held, dem, views, out):
    """The images of a look drawn by mkr from the scene's bake, listed as the Blender job lists them ({view, size, frame,
    path, screen}): the cut's frames (and `held`, frame 0 under the wrap's page) through each output's shot cameras with
    the layers `dem` ({frame: [items]}: what the effects read) and the screen type beside them, and a shot camera's view
    (`--cam <shot>@<output>`) as that shot's plates. Nothing is left to Blender: what mkr cannot draw is refused before
    anything is drawn."""
    from .. import gpulock as GL
    from ..render import mkr as MKR
    from ..render import plan as PL
    from .render import mkr_bake
    if proj is None:
        raise UsageError("--engine mkr draws a project's scene from its bake: run mk look in a project")
    for flag, given in (("--view", args.view), ("--hide", args.hide), ("--ab", args.ab), ("--map", args.map),
                        ("a SCENE.blend argument", args.scene)):
        if given:
            raise UsageError(f"{flag} needs a Blender engine (--engine eevee): mkr draws the cut and shot cameras")
    bake, doc = mkr_bake(proj)
    cams = {cam: (sh["name"], o) for sh in doc.get("shots") or [] for o, cam in (sh.get("cameras") or {}).items()}
    want = {}                                        # output: (the cut's frames, {frame: [layer items]}, [(camera, shot)])
    if any(v["kind"] == "shot" for v in views):
        for n in args.output or [o.name for o in proj.outputs]:
            want[n] = (sorted({int(f) for f in frames} | set(held)), {int(f): _one_each(f, its) for f, its in dem.items()},
                       [])
    for v in views:
        if v["kind"] != "camera":
            continue
        if v["camera"] not in cams:
            raise UsageError(f"--cam {v['camera']}: mkr draws the shots' cameras, <shot>@<output> "
                             f"({', '.join(sorted(cams)[:6])}{' ...' if len(cams) > 6 else ''})")
        shot, n = cams[v["camera"]]
        _, items, cs = want.setdefault(n, ([], {}, []))
        cs.append((v["camera"], shot))
        for f in frames:
            bucket = items.setdefault(int(f), [])
            if {"kind": "plate", "shot": shot} not in bucket:
                bucket.append({"kind": "plate", "shot": shot})
    jobs, problems, blob = [], [], None
    for n, (main, items, cs) in want.items():
        o = proj.output(n)
        pct = max(1, min(100, round(100 * args.size / max(o.size))))
        req = MKR.request(doc, items, None, main, outputs=() if args.no_styles else [n])
        try:
            got = MKR.plan(bake, [n], main or sorted(int(f) for f in frames), req)["outputs"][n]
        except MKR.EngineError as e:
            raise UsageError(f"mkr: {e}") from None
        problems += [f"{n} frame {f}: {got['blender'][f]}" for f in main if f in got["blender"]]
        for f, whys in (got.get("layers") or {}).items():
            for it, why in zip(req["items"].get(str(f), []), whys):
                if why:
                    problems.append(f"{n} frame {f}, its {it['kind']}{' of ' + it['shot'] if it.get('shot') else ''}: {why}")
        problems += [f"{n} frame {f}, its screen type: {why}"
                     for f, why in ((got.get("screen") or {}).get("blender") or {}).items() if f in main]
        d = out / "layers" / n
        d.mkdir(parents=True, exist_ok=True)
        mine, _ = MKR.split(req, got, d, n)
        if not main:                                 # a camera's plates alone: none of the cut's frames, looks or type
            mine["screen"] = None
            for lk in ((mine.get("looks") or {}).get("outputs") or {}).values():
                lk["frames"] = {}
        ids = MKR.look_ids(mine, n)
        looks = None
        if ids:
            blob = PL.load(bake)[1] if blob is None else blob
            looks = MKR.compose_jobs(doc, blob, n, mine["looks"]["outputs"][n], o.size, pct, d, ids)
        jobs.append((n, main, cs, d, pct, mine, looks))
    if problems:
        raise UsageError(f"mkr cannot draw {len(problems)} of the things asked for, and mk look leaves nothing to "
                         f"Blender:\n  " + "\n  ".join(problems[:12]) + ("\n  ..." if len(problems) > 12 else ""))
    with GL.held("mk look"):
        for n, main, _, d, pct, mine, looks in jobs:
            try:
                MKR.draw(bake, n, main, d, {"samples": args.samples, "percent": pct}, mine, looks=looks)
            except MKR.EngineError as e:
                raise UsageError(f"mkr: {e}") from None
    shots = []
    for n, main, cs, d, _, _, _ in jobs:
        for f in main:
            png, path = d / f"{f:05d}.png", out / f"cut_{n}_{f:05d}.jpg"
            Image.open(png).convert("RGB").save(path, quality=90)
            png.unlink()
            screen, neg = d / SRT.layer_rel(f), d / SRT.negative_rel(f)
            shots.append({"view": "cut", "size": n, "frame": f, "path": str(path),
                          "screen": str(screen) if screen.exists() else None,
                          "negative": str(neg) if neg.exists() else None})
        for cam, shot in cs:
            for f in frames:
                path = out / f"{cam}_{n}_{int(f):05d}.jpg"
                Image.open(d / TR.plate_rel(shot, int(f))).convert("RGB").save(path, quality=90)
                shots.append({"view": cam, "size": n, "frame": int(f), "path": str(path)})
    return shots


def _rgb(path):
    """A rendered image as float RGB, as the effects take it."""
    return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255.0


def run(args):
    proj = get_project(args)
    if args.engine == "mkr":                         # drawn from the bake: the scene is only named in the report
        from ..native import checks as NC
        blend = NC.scene_for(args.scene, proj) or scene_path(args.scene, proj)
    else:
        blend = scene_path(args.scene, proj, blender=f"mk look --engine {args.engine}")
    frames = parse_frames(args.frames, proj)
    refs = ref_paths(args.ref, proj) if args.ref else []
    cast_arm = None
    if args.cast or (proj and len(proj.cast) == 1):
        cast_arm = CN.armature_name(proj.cast_member(args.cast)) if proj else None
    views = []
    for c in args.cam or []:
        views.append({"name": c, "kind": "camera", "camera": c})
    if args.view:
        target = args.target or (f'bone("head", {cast_arm!r}).head' if cast_arm else 'bone("head").head')
        for spec in args.view.split(","):
            spec = spec.strip()
            if spec in PRESETS:
                yaw, elev = PRESETS[spec]
            elif ":" in spec:
                yaw, elev = (float(x) for x in spec.split(":"))
            else:
                raise UsageError(f"unknown view {spec!r} (presets: {', '.join(PRESETS)}, or yaw:elev)")
            views.append({"name": spec.replace(":", "_"), "kind": "orbit", "target": target, "facing": cast_arm,
                          "yaw": yaw, "elev": elev, "dist": args.dist, "lens": args.lens})
    if not views:
        views.append({"name": "cut", "kind": "shot"})
    sizes = _sizes(args.output, proj, square=bool(args.view) and not args.cam, longest=args.size)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out).expanduser() if args.out else (
        (proj.mk_dir / "look" / stamp) if proj else CFG.cache_dir() / "look" / stamp)
    layers = None                                   # what the cut's transitions, inserts and glitches need for these frames
    plan = cut_plan(proj) if proj and not args.no_styles and not args.no_transitions and any(
        v["kind"] == "shot" for v in views) else None
    breath = cut_breath(proj, plan) if plan is not None else None   # [look] breathe: each frame's colours, its mix's
    wrap = TR.wrap_of(plan)                         # the loop's wrap: its frames turn over frame 0 as finished, which the
    held = [wrap["still"]] if wrap is not None and wrap["still"] not in frames and any(   # cut draws beside them when
        wrap["first"] <= f <= wrap["last"] for f in frames) else []                       # it is not asked for
    dem = {}
    if TR.has_effects(plan):
        want = {int(f) for f in frames} | set(held)
        for tr in plan["transitions"]:               # an expand / collapse also needs the frame where it fills the frame
            if tr["kind"] in ("expand", "collapse") and any(f in want for f in range(tr["first"], tr["last"] + 1)):
                want.add(TR.covering_frame(tr))
        dem = TR.demands(plan, want)
        hits = FF.project_hits(proj.root, proj.data) if plan.get("fx") else None   # a booth's captures on a lane
        for g, items in TR.fx_frames(plan, list(frames) + held, hits).items():  # the cut's frames an echo, a film reads
            bucket = dem.setdefault(g, [])
            bucket += [it for it in items if it not in bucket]
        if dem:
            layers = {"dir": str(out / "layers"), "demands": {str(f): items for f, items in dem.items()}}
    t0 = time.time()
    if args.engine == "mkr":                          # mk's renderer: the images from the scene's bake, none in Blender
        shots = {"a": _mkr_shots(args, proj, frames, held, dem, views, out)}
    else:
        job = {"frames": frames, "views": views, "sizes": sizes, "engine": args.engine, "samples": args.samples,
               "hide": args.hide, "armature": cast_arm, "styles": not args.no_styles, "map": args.map}
        scenes = [("a", blend)] + ([("b", Path(args.ab).expanduser().resolve())] if args.ab else [])
        shots = {}
        for tag, sc in scenes:
            extra = {"layers": layers} if layers and tag == "a" else {}
            if held and tag == "a":                  # the cut draws frame 0 too, for under the wrap's page
                extra["views"] = [dict(v, frames=list(frames) + held) if v["kind"] == "shot" else v for v in views]
            shots[tag] = bridge.run("look", {**job, **extra, "out": str(out / tag if args.ab else out)}, blend=sc,
                                    project=proj, timeout=3600)
    fxs, ffxs, done = {}, {}, {}
    stems = FF.stem_source(proj.root, proj.mk_dir / "cache" / "timeline") if plan and plan.get("fx") else None

    def finish(tag, s):
        """The cut's image `s` as mk post finishes a frame before its grade, (picture, effects laid on, type laid on):
        scene a's cut effects and frame effects, then the screen type; the picture None when nothing was laid on it."""
        if s["path"] in done:
            return done[s["path"]]
        size, f = Image.open(s["path"]).size, int(s["frame"])
        fx = ffx = None
        if tag == "a" and TR.has_effects(plan):      # a spin draws no layers: the cut's own frames
            fx = fxs.get(s["size"])
            if fx is None:
                fx = fxs[s["size"]] = CF.CutFx(plan, out / "layers" / s["size"], size, s["size"],
                                               footage_of=FT.source(proj.root), sprite_of=MDF.sprite_source(proj.root),
                                               hits_of=lambda: FF.project_hits(proj.root, proj.data), breath=breath)
        if stems is not None and tag == "a":
            ffx = ffxs.get(s["size"])
            if ffx is None:
                ffx = ffxs[s["size"]] = _frame_fx(plan, proj, size, Path(layers["dir"]) / s["size"] if layers else None,
                                                  stems, s["size"], breath)
        has_fx = fx is not None and fx.active(f)
        has_ffx = ffx is not None and ffx.active(f)
        layer = P.read_rgba(s["screen"], size) if s.get("screen") else None
        neg = P.read_rgba(s["negative"], size) if layer is not None and s.get("negative") else None
        im = None
        if has_fx or has_ffx or layer is not None:
            im = _rgb(s["path"])
        entries = ffx.entries(f) if has_ffx else []
        early, nxt = fx.under(f, entries) if has_fx else ([], [])   # a picture's: drawn on the cut's own frame, or on
        try:                                                          # the incoming plate, before the cut effects compose
            for e in early:                                           # (mkmmd.postframes)
                im = ffx._apply(e, f, im)
        except (FileNotFoundError, FX.FxError) as e:
            raise UsageError(str(e)) from None

        def incoming(pic):
            try:
                for e in nxt:
                    pic = ffx._apply(e, f, pic)
            except (FileNotFoundError, FX.FxError) as e:
                raise UsageError(str(e)) from None
            return pic
        if has_fx:
            try:
                fx.check([f])
                im = fx.frame(f, im, incoming if nxt else None)
            except (TR.TransitionError, FileNotFoundError) as e:
                raise UsageError(str(e)) from None
        try:
            for e in entries:
                if not (has_fx and e.get("under")):
                    im = ffx._apply(e, f, im)
        except (FileNotFoundError, FX.FxError) as e:
            raise UsageError(str(e)) from None
        if layer is not None:
            im = SRT.composite(im, layer, neg)
        done[s["path"]] = (im, has_fx or has_ffx, layer is not None)
        return done[s["path"]]

    under = {s["size"]: s for s in shots["a"]       # frame 0 of the cut in each size, for under the wrap's page
             if wrap is not None and s["view"] == "cut" and int(s["frame"]) == wrap["still"]}
    effects, typed = [], 0
    for tag in shots:
        for s in shots[tag]:                         # composite the effects, then the screen type, over the cut's frames
            f = int(s["frame"])
            if s["view"] != "cut" or (tag == "a" and f in held):
                continue
            im, drew, has_type = finish(tag, s)
            if tag == "a" and wrap is not None and wrap["first"] <= f <= wrap["last"]:
                below = finish(tag, under[s["size"]])[0]   # the loop's wrap: this frame turned over frame 0, both finished
                im = PAGE.frame(wrap if breath is None else breath.at("transition", wrap, f), f,
                                _rgb(s["path"]) if im is None else im,
                                _rgb(under[s["size"]]["path"]) if below is None else below)
                drew = True
            if drew:
                effects.append({"frame": s["frame"], "size": s["size"]})
            typed += has_type
            if im is not None:
                Image.fromarray(P.to_u8(im)).save(s["path"], quality=90)
    for tag in shots:                                # the layers were for the composite: no files left beside the images
        for s in shots[tag]:
            for key in ("screen", "negative"):
                if s.get(key):
                    lp = Path(s[key])
                    lp.unlink(missing_ok=True)
                    for d in (lp.parent, lp.parent.parent):
                        try:
                            d.rmdir()
                        except OSError:
                            pass
    if held:                                         # frame 0 lay under the wrap's page: it is not an image asked for
        for s in shots["a"]:
            if s["view"] == "cut" and int(s["frame"]) in held:
                Path(s["path"]).unlink(missing_ok=True)
                if s.get("map_geo"):
                    Path(s["map_geo"]).unlink(missing_ok=True)
        shots["a"] = [s for s in shots["a"] if not (s["view"] == "cut" and int(s["frame"]) in held)]
    if args.guides:                                  # last, so the thirds and the safe area sit over effects and type
        for lst in shots.values():
            for s in lst:
                guides(s["path"])
    res = {"scene": str(blend), "out": str(out), "seconds": round(time.time() - t0, 1),
           "images": [s["path"] for s in shots["a"]]}
    if effects:
        res["effects"] = effects                      # frames shown with their transition / insert composited
    if typed:
        res["screen_type_frames"] = typed             # frames with screen type laid over them ([[text]] with `screen`)
    if args.map:
        res["maps"] = write_maps(shots["a"])
        if args.ab:
            res["maps_b"] = write_maps(shots["b"])
    if args.ab:
        res["images_b"] = [s["path"] for s in shots["b"]]
        pairs = []
        for sa, sb in zip(shots["a"], shots["b"]):
            pairs.append((f"{sa['view']} {sa['size']} {sa['frame']}", [("A", sa["path"]), ("B", sb["path"])]))
        res["ab"] = grid(pairs, out / "ab.jpg")
    if refs:
        pairs = pair_refs(refs, shots["a"])
        res["ref"] = side_by_side(pairs, out / "ref.jpg")
        res["ref_pairs"] = [{"photo": str(r), "view": s["view"], "frame": s["frame"]} for r, s in pairs]
    if args.sheet or args.strip:
        rows = {}
        for s in shots["a"]:
            rows.setdefault(f"{s['view']} {s['size']}", []).append((str(s["frame"]), s["path"]))
        if args.sheet:
            res["sheet"] = grid(list(rows.items()), out / "sheet.jpg")
        if args.strip:
            res["strips"] = [grid([(k, v)], out / f"strip_{k.replace(' ', '_')}.jpg") for k, v in rows.items()]
    emit(res)
    return 0
