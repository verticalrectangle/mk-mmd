"""sky on the GPU (mkr-post fx/sky.rs, its clips decoded by fx/clip.rs): each frame's numbers worked out with the CPU
path's own code (mkmmd.sky.SkyFx: the segment on the frame, its clip's frame index, the melts going on and their
columns' shares; mkmmd.core.table.view_map, the view's map; mkmmd.table.carry_plan, how carried_rgb reads the clip
through it; the true-colour grade's float32 numbers as mkmmd.table.trued and toe use them), mkr-post decoding the
clip's own planes (one long-lived ffmpeg a clip, as mkmmd.footage's true read; on the card where it gives the very
planes) and drawing every pixel.

    source(clip)                    a mkmmd.footage.Clip as fx/clip.rs Source reads it
    layer(ffx, clip, n, view, grade, soften, frame)   a clip layer (fx/sky.rs Layer): clip frame n through `view` at
                                    the frame's second and the true-colour `grade`, softened `soften` clip px
    melt(ffx, key, m, s)            a melt at strength s (fx/sky.rs Melt)
    picture(ffx, fx, frame)         what sky `fx` draws on `frame` (fx/sky.rs Picture), None where mkr-post cannot
    ops(ffx, fx, frame)             the sky entry's op

A smear's held picture stays in mkr-post from frame to frame; each frame's op carries every step of its window, so
mkr-post works it out again from its start when the frame before went another way, as the CPU path does. Its own
motion is Farneback's flow worked out on the GPU (fx/farneback.rs: OpenCV's algorithm in float32, not its bits).
Left to the CPU (picture None): a grade by warmth (it reads OpenCV's decode, swscale's YUV to RGB, not the true read),
the clear sky's paper, a segment of layers, a clip's trails, a table's segment, a smear out of a table."""
import hashlib
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .. import config as CFG
from .. import footage as FT
from .. import framefx as FF
from .. import picturefx as PFX
from .. import sky as SKY
from .. import table as TBF
from ..core import framefx as FX
from ..core import sky as SY
from ..core import table as TB
from .numbers import f32, f32s

CARD = ("h264",)            # codecs the card (VAAPI) decodes to the very planes ffmpeg's software decoder gives
_CODECS = {}                # clip path -> its video's codec (ffprobe, once a process)
_CARDS = {}                 # (MK_VAAPI_DEVICE, MK_CONFIG) -> the card (_card: the config read once, not every frame)


def _codec(path):
    """The codec of the clip at `path`'s first video stream (ffprobe's name), "" when ffprobe cannot say."""
    key = str(path)
    if key not in _CODECS:
        try:
            done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=codec_name", "-of", "default=nw=1:nk=1", key], capture_output=True,
                                  text=True, timeout=60)
            _CODECS[key] = done.stdout.strip() if done.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            _CODECS[key] = ""
    return _CODECS[key]


def _card():
    """The render node the card decodes on (the config's vaapi_device), None when there is none or no ffmpeg."""
    key = (os.environ.get("MK_VAAPI_DEVICE"), os.environ.get("MK_CONFIG"))
    if key not in _CARDS:
        dev = CFG.load()["vaapi_device"]
        _CARDS[key] = dev if dev and Path(dev).exists() and shutil.which("ffmpeg") else None
    return _CARDS[key]


def source(clip):
    """Clip `clip` (mkmmd.footage.Clip) as mkr-post's reader takes it (fx/clip.rs Source): its true read's planes
    (mkmmd.footage.true_format: pixel format, depth, subsampling, range, matrix, start), the frame rate and count
    OpenCV gives it, and the card that decodes it (an H.264 clip; None: ffmpeg's software decoder)."""
    fmt = clip.true_format()
    kr, kb = FT.MATRICES[fmt["matrix"]]
    card = _card() if _codec(clip.path) in CARD else None
    return {"path": str(clip.path), "pix": fmt["pix"], "size": [int(clip.size[0]), int(clip.size[1])],
            "depth": int(fmt["depth"]), "sub": [int(v) for v in fmt["sub"]], "full": bool(fmt["full"]), "kr": kr,
            "kb": kb, "start": float(fmt["start"]), "fps": float(clip.fps), "count": int(clip.count), "vaapi": card}


def _grade(tg):
    """A true-colour grade (mkmmd.core.table.true_grade's) as fx/sky.rs Grade takes it: what mkmmd.table.trued and toe
    multiply, raise and add by, in float32 as numpy holds them, each None where trued leaves that step out."""
    gain = np.asarray(tg["gain"], np.float32)
    f = np.asarray(tg["floor"], np.float32)
    knee = np.float32(TB.TOE * float(f.max()))
    return {"gain": f32s(gain) if (gain != 1.0).any() else None,
            "power": f32(1.0 / tg["gamma"]) if tg["gamma"] != 1.0 else None,
            "saturation": f32(tg["saturation"]) if tg["saturation"] != 1.0 else None,
            "floor": f32s(f), "knee": float(np.float32(1.0 / knee)) if knee > 0.0 else None}


def inverse(M):
    """The 2 x 3 map M (source px -> frame px) inverted as cv2.warpAffine inverts it (in float64, its own formula),
    as the float32 its warps take."""
    m = [float(v) for v in np.asarray(M, np.float64).ravel()]
    d = m[0] * m[4] - m[1] * m[3]
    d = 1.0 / d if d != 0 else 0.0
    a11, a22 = m[4] * d, m[0] * d
    m[0], m[1], m[3], m[4] = a11, m[1] * -d, m[3] * -d, a22
    b1 = -m[0] * m[2] - m[1] * m[5]
    b2 = -m[3] * m[2] - m[4] * m[5]
    m[2], m[5] = b1, b2
    return f32s(m)


def layer(ffx, clip, n, view, grade, soften, frame):
    """Frame `n` of `clip` (a mkmmd.footage.Clip) seen through `view` (a table's) at `frame`'s second and graded by the
    true-colour `grade`, softened by `soften` clip px: TBF.trued(TBF.carried_rgb(clip.frame(n, true=True), D, ...))
    as fx/sky.rs Layer draws it."""
    D = TB.view_map(view, ffx._t(frame), ffx.size, clip.size, 0.5 / ffx.fps)
    p = TBF.carry_plan(D, ffx.size, clip.size, soften)
    return {"source": source(clip), "index": int(n), "crop": [int(v) for v in p["crop"]],
            "shrink": None if p["shrink"] is None else [int(v) for v in p["shrink"]], "blur": float(p["blur"]),
            "m": inverse(p["M"]), "cubic": bool(p["cubic"]), "grade": _grade(grade)}


def _kept(ffx, values):
    """`values` as float32 in a file of the scratch folder named by its bytes, written once and kept (several workers
    write the same bytes: the file appears whole), as mkr-post reads a kept input."""
    data = np.ascontiguousarray(values, np.float32).tobytes()
    path = Path(ffx.paths.scratch) / f"sky-{hashlib.sha1(data).hexdigest()[:16]}.f32"
    if not path.exists():
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return str(path)


def melt(ffx, key, m, s):
    """Melt `m` at strength `s` (mkmmd.core.sky.melts_at's) as fx/sky.rs Melt takes it: its columns' shares as
    SkyFx._sky_melt draws them (mkmmd.sky.bands, kept by `key` in the same place) and its area's ramps, each in a kept
    file; None for a streak that moves nothing (melt_all leaves the picture as it is)."""
    W, H = ffx.size
    share = ffx._sky_bands.get(key)
    if share is None:
        share = ffx._sky_bands[key] = SKY.bands(W, m["seed"] * 1009 + sum(key), ffx.px)
    length = m["length"] * H * s
    if m["run"] != "light" and not np.rint(0.5 * np.float32(length) * share).any():
        return None
    out = {"light": m["run"] == "light", "up": m["dir"] == "up", "level": f32(m["level"]),
           "stretch": f32(1.0 / SKY.STRETCH), "length": f32(length), "shares": _kept(ffx, share), "area": None}
    if m["area"] is not None:
        rows, cols = PFX.rect_ramps((W, H), tuple(m["area"]), m["feather"] * H)
        out["area"] = _kept(ffx, np.concatenate([rows, cols]))
    return out


def _melts(ffx, keyed):
    """[(key, melt, strength)] as fx/sky.rs Melts, those that move nothing left out."""
    return [got for got in (melt(ffx, key, m, s) for key, m, s in keyed) if got is not None]


def _scratch(ffx):
    return ffx.paths is not None and ffx.paths.scratch is not None


def _segment(ffx, fx, i, frame):
    """Segment `i` of sky `fx` on `frame` (SkyFx.sky_segment) as fx/sky.rs Segment draws it: its clip layer with the
    layer's melts; None when it is no clip layer through a true-colour grade, or its clip's trails run there."""
    t = ffx._t(frame)
    seg = fx["clips"][i]
    if seg["table"] is not None or len(seg["layers"]) != 1:
        return None
    lay = seg["layers"][0]
    if lay["paper"] is not None or lay["true"] is None:
        return None
    melts = [((fx["index"], i, 0, k), m, s) for k, m, s in SY.melts_at(lay, t)]
    if melts and not _scratch(ffx):
        return None
    clip = ffx._sky_layer(fx, i, 0)[0]
    if SY.trail_window(lay, seg["t"], t, clip.fps) is not None:
        return None
    n = clip.index(t - seg["t"], lay["in"], lay["rate"], lay["loop"])
    soften = fx["grade"]["soften"] * clip.size[1]
    return {"layer": layer(ffx, clip, n, lay["view"], lay["true"], soften, frame), "melts": _melts(ffx, melts)}


def _sky_melts(ffx, fx, frame):
    """The sky's own melts on `frame` as fx/sky.rs Melts (None: they need the scratch folder there is not)."""
    keyed = [((fx["index"], k), m, s) for k, m, s in SY.melts_at(fx, ffx._t(frame))]
    return None if keyed and not _scratch(ffx) else _melts(ffx, keyed)


def _smear(ffx, fx, i, frame):
    """The smear into segment `i` of sky `fx` on `frame` (SkyFx._smeared) as fx/sky.rs Smear draws it: what it holds
    (the segment before on the frame before the smear, or the plain picture of the sky it is from there), the new
    segment on every frame of the window up to this one with the share broken through, the break order and the made-up
    flow's moves as SkyFx._smear_plan works them out, or the numbers of its own motion; None where mkr-post cannot."""
    seg, sm = fx["clips"][i], fx["clips"][i]["smear"]
    if not _scratch(ffx):
        return None
    key = ("sky", fx["index"], i)
    order, made, small, block = ffx._smear_plan(key, sm)
    t0 = seg["t"]
    f0 = FX.frame_of(t0, ffx.fps, ffx.frame0)
    if sm["from"] is not None:                       # another sky's picture, as it is (no smear of its own there)
        e = SY.named(ffx.fxs, sm["from"])
        held = None if e is None or e["kind"] not in SY.KINDS else picture(ffx, e, f0 - 1)
        if held is None or held.get("smear") is not None:
            return None
        old, old_melts = held["segment"], held["melts"]
    else:
        old, old_melts = (None, None) if i == 0 else (_segment(ffx, fx, i - 1, f0 - 1), _sky_melts(ffx, fx, f0 - 1))
    if old is None or old_melts is None:
        return None
    steps = []
    for g in range(f0, frame + 1):
        s = _segment(ffx, fx, i, g)
        if s is None:
            return None
        u = SY.smear_share(sm, ffx._t(g), t0)
        steps.append({"frame": g, "segment": s, "u": f32(1.0 if u is None else u)})
    u = float(steps[-1]["u"])
    W, H = ffx.size
    out = {"segment": int(i), "old": old, "old_melts": old_melts, "first": None, "steps": steps,
           "order": _kept(ffx, order), "ow": int(order.shape[1]), "oh": int(order.shape[0]), "made": None, "own": None,
           "bleed": None if sm["bleed"] <= 0.0 else [f32(SKY.BLEED_HELD * sm["bleed"] * u),
                                                     f32(SKY.BLEED_NEW * sm["bleed"] * (1.0 - u))]}
    if made is not None:
        moves, b, carries = made
        out["made"] = {"moves": _kept(ffx, moves.astype(np.float32)), "gw": int(moves.shape[1]), "gh": int(moves.shape[0]),
                       "blocks": _kept(ffx, np.concatenate([FF._block_of(W, b), FF._block_of(H, b)])),
                       "steps": int(carries)}
    else:
        first = _segment(ffx, fx, i, f0 - 1)
        if first is None:
            return None
        cell = max(block * SKY.SMALL, 1.0)
        out["first"] = first
        out["own"] = {"small": [int(small[0]), int(small[1])], "gw": max(int(math.ceil(small[0] / cell)), 1),
                      "gh": max(int(math.ceil(small[1] / cell)), 1), "gain": f32(sm["gain"]), "scale": f32(W / small[0])}
    return out


def picture(ffx, fx, frame):
    """What sky `fx` draws on `frame` (SkyFx.sky_picture) for mkr-post (fx/sky.rs Picture): its segment there (its clip
    layer with the layer's melts) or, through a smear's window, the smear into it, then the sky's melts; None where it
    is left to the CPU (this module's docstring)."""
    if ffx._footage_of is None:
        return None
    t = ffx._t(frame)
    i = SY.segment_at(fx, t)
    sm = fx["clips"][i]["smear"]
    if sm is not None and SY.smear_share(sm, t, fx["clips"][i]["t"]) is not None:
        segment, smear = None, _smear(ffx, fx, i, frame)
        if smear is None:
            return None
    else:
        segment, smear = _segment(ffx, fx, i, frame), None
        if segment is None:
            return None
    melts = _sky_melts(ffx, fx, frame)
    if melts is None:
        return None
    return {"id": int(fx["index"]), "frame": int(frame), "size": [int(v) for v in ffx.size], "segment": segment,
            "smear": smear, "melts": melts}


def ops(ffx, fx, frame):
    t = ffx._t(frame)
    s = float(np.clip(FX.strength(fx, t), 0.0, 1.0))
    if s <= 0.0 or fx["clips"][SY.segment_at(fx, t)]["table"] is not None or fx.get("name") in ffx._key_skies:
        return []                         # nothing drawn: a table draws its window, a key the sky it names
    pic = picture(ffx, fx, frame)
    return None if pic is None else [{"op": "sky", "picture": pic, "s": s}]
