"""Video clips as pictures (docs/design.md: Frame effects, Footage): a clip named by a file or an asset-registry slug, its frames
decoded with OpenCV (FFmpeg) to display-space RGB, the last few kept, and fitted to a picture of any size: `cover` (filled,
cropped about a focus point) or `contain` (whole, on a colour), mirrored or not. The footage frame effect lays a figure
over them (mkmmd.framefx); anything else that shows a clip (a split screen's video half) reads it through this module.

    source(root)                 callable(clip) -> Clip, each clip opened once (what FrameFx takes as `footage_of`)
    resolve(clip, root)          the clip's path: a file (project-relative, absolute or ~/...) or a registry slug
    Clip(path)                   .path .fps .count .size (w, h) .duration
      .index(t, start, rate, loop)    the clip frame shown t s into a span that starts `start` s into the clip
      .frame(i, true)                 frame i decoded, RGB uint8 (h, w, 3): OpenCV's, or with `true` the true read
      .picture(t, size, start, rate, loop, fit, focus, mirror, back, crop, true)   float32 RGB 0..1 (h, w, 3) at size
                                      (w, h), the whole frame or a `crop` of it
      .true_format()                  how the true read decodes it (true_format)
      .matte()                        the clip's matte (matte_path: a Clip of its own, read as it is, frame for frame)
    matte_path(path)             where a clip's matte lies: <stem>.matte<suffix> beside it
    fit(rgb, size, fit, focus, mirror, back)   one decoded frame fitted to a size
    fitted(rgb, size, fit, focus, mirror)      the part of it that shows, resized (uint8), and where it lands
    fit_box(src, size, fit, focus, mirror)     where: the part that shows, the size it takes, where it lands, how
    true_format(stream, size)    how the true read decodes a clip ffprobe describes: its planes, matrix and range
    yuv_rgb(y, u, v, fmt)        a frame's own planes through its matrix and range: uint8 RGB

OpenCV's reader turns a frame's YUV into RGB with FFmpeg's swscale by the clip's colour tags, and a clip that has none
through BT.601, swscale's default; a player reads untagged HD as BT.709. So an untagged HD clip comes out of OpenCV off
in its colours, its greens darker and its blues and reds shifted (some 30 code values on saturated ones, a dozen on
an ordinary day's footage), and a tagged one within two code values of its own decode (swscale's fixed point, about
one too dark). The true read (`true = True`) decodes as a player does, exactly: ffmpeg hands over the frame's own planes
(`-f rawvideo` in its own pixel format, nothing converted; frame i is the one on screen i / fps into the clip by the
frames' own timestamps, the same wherever the read started: _true_open) and numpy turns them into RGB through the
clip's matrix (its tag; untagged, BT.709 at 1280 wide or over 576 lines, BT.601 below) and range (limited unless tagged
full), each chroma sample over the pixels it covers, as OpenCV's own decode lays it, rounded to the nearest code value.
Reads that do not ask for it are OpenCV's, as they were: what a finished video drew from them stays as it is.

A clip may carry a matte, its alpha, as a second video beside it: `<stem>.matte<suffix>` (`hand.mp4` and
`hand.matte.mp4`), grey (white the clip, black nothing), the same size and frame count. OpenCV drops a video's own alpha
channel (VP9, ProRes 4444), so a cut-out clip comes as the two files; the cutout frame effect shows the clip through it.

A FootageError (a FileNotFoundError) says what is wrong: a missing or unreadable clip, one in a codec the OpenCV here
does not decode (it names the codec and an ffmpeg line), a span that starts past its end, a missing or mismatched matte,
a true read of a clip that is not planar YUV or is HDR (it names an ffmpeg line)."""
import json
import math
import re
import subprocess
import weakref
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXT = (".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mpg", ".mpeg", ".mts", ".m2ts", ".ogv")
FITS = ("cover", "contain")
FRAMES = 3                      # decoded frames kept per clip (a 4K frame is 25 MB)
PICTURES = 2                    # fitted pictures kept per clip (one shown over several frames of a slower clip)
SKIP = 120                      # frames read on rather than seeking (a seek decodes on from the key frame before)
SEEK_MARGIN = 4.0               # frames before the one wanted that the true read's ffmpeg seeks to (its own cut after a
                                # seek is a frame off now and then: the frames' timestamps make the cut)
OPEN = 2                        # clips a source always keeps open, the last asked (a 4K decoder and its frames: some 300 MB)
OPEN_BYTES = 600 << 20          # and as many more as fit this (a clip counts w * h * 36 bytes: 4K 300 MB, 1080p 75 MB):
                                # a project that shows four clips frame after frame must not reopen two every frame
DECODE_THREADS = 4              # FFmpeg's threads per clip: its default, one a core, spends twice the CPU on a frame
                                # (the frames are the same bytes whatever the count)
MATTE = ".matte"                # a clip's matte: <stem>.matte<suffix> beside it
MATRICES = {"bt709": (0.2126, 0.0722), "smpte170m": (0.299, 0.114), "bt470bg": (0.299, 0.114),
            "bt2020nc": (0.2627, 0.0593), "smpte240m": (0.212, 0.087), "fcc": (0.30, 0.11)}   # (Kr, Kb) by ffprobe's name
UNTAGGED = ("", "unknown", "unspecified", "reserved")
HDR = ("smpte2084", "arib-std-b67")                  # PQ and HLG: no true read of them (tone-map them first)
PLANAR = re.compile(r"yuv(j?)(420|422|444)p(?:(9|10|12|14|16)le)?$")   # the pixel formats a true read takes
SUBSAMPLING = {"420": (2, 2), "422": (2, 1), "444": (1, 1)}
CONVERT = "`ffmpeg -i IN -c:v libx264 -crf 12 -pix_fmt yuv420p -colorspace bt709 OUT.mp4`"
TONEMAP = ("`ffmpeg -i IN -vf zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,"
           "zscale=t=bt709:m=bt709:r=tv,format=yuv420p -c:v libx264 -crf 12 -colorspace bt709 OUT.mp4`")


def _capture(path):
    """OpenCV's FFmpeg reader of the clip at `path`, decoding on DECODE_THREADS threads."""
    return cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, DECODE_THREADS])


class FootageError(FileNotFoundError):
    """A clip that is missing or unreadable, or a span that starts past its end without `loop`."""


def is_file(clip):
    """Whether `clip` names a file (a path separator, `~` or a video extension) rather than an asset-registry slug."""
    s = str(clip)
    return any(c in s for c in "/\\~") or Path(s).suffix.lower() in VIDEO_EXT


def matte_path(path):
    """Where the matte of the clip at `path` lies: `<stem>.matte<suffix>` beside it."""
    p = Path(path)
    return p.with_name(p.stem + MATTE + p.suffix)


def resolve(clip, root=None):
    """The path of `clip`: a file (project-relative to `root`, absolute or ~/...) or the slug of an asset-registry entry
    whose path is a video (`mk ref footage` registers Pexels clips so). A FootageError when there is no such file."""
    s = str(clip).strip()
    if not s:
        raise FootageError("clip: empty (a video file or an asset slug)")
    if is_file(s):
        p = Path(s).expanduser()
        if not p.is_absolute() and root is not None:
            p = Path(root) / p
        if not p.is_file():
            raise FootageError(f"clip {s!r}: {p} does not exist")
        return p
    from .assets import AssetError, Registry          # the registry only for a slug (a file needs none)
    reg = Registry()
    try:
        e = reg.get(s)
    except AssetError:
        videos = sorted(x["slug"] for x in reg.entries if Path(x.get("path") or "").suffix.lower() in VIDEO_EXT)
        raise FootageError(f"clip {s!r}: not a video file and not an asset in {reg.path} (the videos there: "
                           f"{', '.join(videos) or 'none'}; `mk ref footage ID` downloads and registers a Pexels clip)"
                           ) from None
    p = Path(e.get("path") or "").expanduser()
    if not p.is_absolute():
        p = reg.root / p
    if p.suffix.lower() not in VIDEO_EXT:
        raise FootageError(f"clip {s!r}: the asset's path {p} is not a video ({' '.join(VIDEO_EXT)})")
    if not p.is_file():
        raise FootageError(f"clip {s!r}: the asset's file {p} does not exist")
    return p


def source(root=None):
    """callable(clip) -> Clip for a project at `root`: each clip resolved (`resolve`) and made once, the OPEN asked last
    kept open and, behind them, the ones asked before while they fit OPEN_BYTES together (the others let go of their
    decoders and frames until they are asked again; reopening a clip seeks, decoding on from a key frame, some hundred
    milliseconds of a frame)."""
    opened = OrderedDict()

    def get(clip):
        if clip not in opened:
            opened[clip] = Clip(resolve(clip, root))
        opened.move_to_end(clip)
        held = 0
        for n, c in enumerate(reversed(list(opened.values()))):
            held += c.size[0] * c.size[1] * 36
            if n >= OPEN and held > OPEN_BYTES:
                c.close()
        return opened[clip]
    return get


INTERS = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "nearest": cv2.INTER_NEAREST}


def fit_box(src, size, fit="cover", focus=(0.5, 0.5), mirror=False, nearest=False):
    """How a frame of `src` (w, h) px meets a picture of `size` (w, h) (`fit()`): ((x, y, w, h) the part of the frame that
    shows, in the frame as shown (mirrored first with `mirror`), the size (w, h) it is resized to, where in the picture
    its top left lands (x, y), how it is resized: "area" (shrunk) or "cubic", or with `nearest` "nearest" (each pixel the
    frame's pixel it lands nearest: a game's pixels kept hard); one of its own size is left as it is)."""
    if fit not in FITS:
        raise ValueError(f"fit {fit!r}: one of {', '.join(FITS)}")
    W, H = int(size[0]), int(size[1])
    w, h = int(src[0]), int(src[1])
    fx, fy = float(focus[0]), float(focus[1])
    if mirror:
        fx = 1.0 - fx
    if fit == "cover":                          # the part that shows, in the frame's own pixels, then resized
        s = max(W / w, H / h)
        cw, ch = min(max(int(round(W / s)), 1), w), min(max(int(round(H / s)), 1), h)
        x0 = int(round(min(max(fx * w - cw / 2.0, 0.0), w - cw)))
        y0 = int(round(min(max(fy * h - ch / 2.0, 0.0), h - ch)))
        return (x0, y0, cw, ch), (W, H), (0, 0), "nearest" if nearest else "area" if s < 1.0 else "cubic"
    s = min(W / w, H / h)
    sw, sh = min(max(int(round(w * s)), 1), W), min(max(int(round(h * s)), 1), H)
    return (0, 0, w, h), (sw, sh), ((W - sw) // 2, (H - sh) // 2), "nearest" if nearest else "area" if s < 1.0 \
        else "cubic"


def fitted(rgb, size, fit="cover", focus=(0.5, 0.5), mirror=False, nearest=False):
    """A decoded frame (uint8 RGB (h, w, 3)) resized as `fit()` lays it in a picture of `size` (w, h): (the part that
    shows, uint8 RGB (sh, sw, 3), resized by OpenCV; where its top left lands in the picture (x, y))."""
    (x0, y0, cw, ch), (sw, sh), at, how = fit_box((rgb.shape[1], rgb.shape[0]), size, fit, focus, mirror, nearest)
    if mirror:
        rgb = rgb[:, ::-1]
    part = np.ascontiguousarray(rgb[y0:y0 + ch, x0:x0 + cw])
    return cv2.resize(part, (sw, sh), interpolation=INTERS[how]), at


def fit(rgb, size, fit="cover", focus=(0.5, 0.5), mirror=False, back=(0.0, 0.0, 0.0), nearest=False):
    """A decoded frame (uint8 RGB (h, w, 3)) fitted to `size` (w, h) as float32 RGB 0..1: `cover` fills it, scaled to the
    larger of the two ratios and cropped with the video's point `focus` ([x, y], 0..1 of the video as the file has it) as
    near the middle as the crop allows; `contain` shows it whole, scaled to the smaller ratio, centred on `back`.
    `mirror` flips it left to right (the focus point flips with it); `nearest` keeps its pixels hard. `fit_box` works
    out where, `fitted` resizes."""
    small, (px, py) = fitted(rgb, size, fit, focus, mirror, nearest)
    if fit == "cover":
        return small.astype(np.float32) / np.float32(255.0)
    W, H = int(size[0]), int(size[1])
    sh, sw = small.shape[:2]
    out = np.empty((H, W, 3), np.float32)
    out[:] = np.asarray(back, np.float32)
    out[py:py + sh, px:px + sw] = small.astype(np.float32) / np.float32(255.0)
    return out


def true_format(stream, size):
    """How the true read decodes a clip whose video stream ffprobe describes as `stream` (its pix_fmt, width, height,
    color_space, color_range, color_transfer, start_time and rotation) and OpenCV shows at `size` (w, h): {pix (the
    planes' own format), depth (bits), sub (the chroma's subsampling, x and y), full (range), matrix (ffprobe's name),
    tagged, start (s), bytes (a frame's), luts}: `luts` (y, r_v, g_u, g_v, b_u), each code's share of R, G and B
    (0..255, float32): R = y[Y] + r_v[Cr], G = y[Y] + g_u[Cb] + g_v[Cr], B = y[Y] + b_u[Cb]. Untagged, HD (1280 wide
    or over 576 lines) is BT.709 and smaller BT.601; the range is limited unless tagged full (or a yuvj format). A
    FootageError for what it cannot decode true: not planar YUV, HDR, a matrix it does not know, or ffmpeg's frame not
    OpenCV's size."""
    pix = stream.get("pix_fmt") or ""
    m = PLANAR.match(pix)
    if m is None:
        raise FootageError(f"its pixel format {pix or 'unknown'} is not planar YUV (4:2:0, 4:2:2, 4:4:4), which the true "
                           f"read decodes: convert it, for one {CONVERT}")
    if stream.get("color_transfer") in HDR:
        raise FootageError(f"it is HDR ({stream['color_transfer']}), which the true read does not decode: tone-map it "
                           f"to BT.709 first, for one {TONEMAP}")
    space = stream.get("color_space") or ""
    tagged = space not in UNTAGGED
    if not tagged:
        space = "bt709" if size[0] >= 1280 or size[1] > 576 else "smpte170m"
    if space not in MATRICES:
        raise FootageError(f"its matrix {space} is none the true read knows ({', '.join(MATRICES)}): convert it, for "
                           f"one {CONVERT}")
    w, h = int(stream.get("width") or 0), int(stream.get("height") or 0)
    turn = next((float(s["rotation"]) for s in stream.get("side_data_list") or () if "rotation" in s), 0.0)
    if round(turn) % 180:
        w, h = h, w
    if (w, h) != (int(size[0]), int(size[1])):
        raise FootageError(f"ffmpeg gives its frames {w}x{h} and OpenCV {size[0]}x{size[1]}: no true read of it")
    depth = int(m.group(3) or 8)
    sx, sy = SUBSAMPLING[m.group(2)]
    full = bool(m.group(1)) or stream.get("color_range") in ("pc", "jpeg")
    kr, kb = MATRICES[space]
    kg = 1.0 - kr - kb
    q, top = float(1 << (depth - 8)), float((1 << depth) - 1)
    oy, ky, oc, kc = (0.0, top, 128.0 * q, top) if full else (16.0 * q, 219.0 * q, 128.0 * q, 224.0 * q)
    code = np.arange(1 << depth, dtype=np.float64)
    yy, cc = 255.0 * (code - oy) / ky, 255.0 * (code - oc) / kc
    luts = [yy, 2.0 * (1.0 - kr) * cc, -2.0 * (1.0 - kb) * kb / kg * cc, -2.0 * (1.0 - kr) * kr / kg * cc,
            2.0 * (1.0 - kb) * cc]
    cw, ch = -(-w // sx), -(-h // sy)
    return {"pix": pix, "depth": depth, "sub": (sx, sy), "full": full, "matrix": space, "tagged": tagged,
            "start": float(stream.get("start_time") or 0.0), "bytes": (1 if depth == 8 else 2) * (w * h + 2 * cw * ch),
            "luts": [t.astype(np.float32) for t in luts]}


def yuv_rgb(y, u, v, fmt):
    """A frame's own planes (`y` (h, w), `u` and `v` subsampled by fmt's `sub`; uint8, or uint16 above 8 bits) through
    its matrix and range (true_format's `luts`, the chroma's shares worked out at its own size and laid over the pixels
    each sample covers): uint8 RGB (h, w, 3), rounded to the nearest code value and clipped."""
    h, w = y.shape
    sx, sy = fmt["sub"]
    ly, rv, gu, gv, bu = fmt["luts"]
    take = cv2.LUT if fmt["depth"] == 8 else (lambda p, t: t[p])
    Y = take(y, ly)
    chroma = (take(v, rv), cv2.add(take(u, gu), take(v, gv)), take(u, bu))
    if sx > 1 or sy > 1:
        chroma = (cv2.resize(c, (c.shape[1] * sx, c.shape[0] * sy), interpolation=cv2.INTER_NEAREST)[:h, :w]
                  for c in chroma)
    return cv2.merge([cv2.add(Y, np.ascontiguousarray(c), dtype=cv2.CV_8U) for c in chroma])


def _probe(path):
    """ffprobe's account of the first video stream of the clip at `path` (what true_format reads)."""
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
           "stream=pix_fmt,width,height,color_space,color_range,color_transfer,start_time:stream_side_data=rotation",
           "-of", "json", str(path)]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        streams = json.loads(done.stdout or "{}").get("streams") or []
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        raise FootageError(f"{Path(path).name}: ffprobe could not read it for the true read ({e})") from None
    if done.returncode != 0 or not streams:
        raise FootageError(f"{Path(path).name}: ffprobe finds no video stream in it ({done.stderr.strip()[:300]})")
    return streams[0]


def _stop(proc):
    """End a true read's ffmpeg (its clip let go of, or seeking elsewhere)."""
    if proc.poll() is None:
        proc.kill()
    proc.stdout.close()
    proc.wait()


class Clip:
    """One video file read frame by frame: `fps`, `count` (frames), `size` (w, h) and `duration` (s) from its container;
    a frame decoded once is kept until a few others have been. `close` lets go of the decoder and the frames until the
    next frame is asked. The true read (`frame(i, true=True)`) has a decoder and frames of its own: ffmpeg's planes of
    the frames from the one asked on, through a pipe."""

    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FootageError(f"{self.path} does not exist")
        cap = _capture(self.path)
        if not cap.isOpened():
            raise FootageError(f"{self.path}: not a video OpenCV can read")
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if self.fps <= 0 or self.count <= 0 or min(self.size) <= 0:
            cap.release()
            raise FootageError(f"{self.path}: no frame rate, frame count or size in it ({self.fps:g} fps, {self.count} "
                               f"frames, {self.size[0]}x{self.size[1]})")
        if not cap.grab():                              # it opens and no frame comes out: a codec this OpenCV lacks
            code = int(cap.get(cv2.CAP_PROP_FOURCC))
            cap.release()
            codec = "".join(chr(code >> 8 * i & 255) for i in range(4)).strip("\0 ") or "unknown"
            raise FootageError(f"{self.path}: OpenCV here cannot decode it (codec {codec}): convert it first, for one "
                               f"`ffmpeg -i IN -c:v libx264 -crf 12 -pix_fmt yuv420p OUT.mp4`")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self._cap, self._next = cap, 0                  # the frame the next read() returns
        self._frames, self._pictures = OrderedDict(), OrderedDict()
        self._matte = None
        self._true = None                               # true_format, once a true frame is asked
        self._true_frames = OrderedDict()
        self._ffmpeg, self._true_next, self._true_buf = None, 0, None   # its decoder, the frame it gives next
        self._true_pts = None                           # the frames' timestamps (_true_table), once a true frame is asked
        self._ffmpeg_end = None                         # what ends that decoder, at close or when the clip goes

    @property
    def duration(self):
        return self.count / self.fps

    def close(self):
        """Let go of the decoders and of the decoded frames and pictures (a clip not shown for a while), its matte's too."""
        if self._cap is not None:
            self._cap.release()
        self._cap, self._next = None, 0
        self._frames.clear()
        self._pictures.clear()
        self._true_close()
        self._true_frames.clear()
        if self._matte is not None:
            self._matte.close()

    def matte(self):
        """The clip's matte (`matte_path`), opened once: a Clip of its own whose frame i (its grey) is the alpha of this
        clip's frame i. A FootageError when there is none, or it is not this clip's size and length."""
        if self._matte is None:
            p = matte_path(self.path)
            if not p.is_file():
                raise FootageError(f"{self.path.name}: no matte beside it ({p.name}: a grey video of its size and length, "
                                   f"white where the clip shows)")
            m = Clip(p)
            if m.size != self.size or m.count != self.count:
                raise FootageError(f"{p.name} is {m.size[0]}x{m.size[1]}, {m.count} frames; its clip "
                                   f"{self.size[0]}x{self.size[1]}, {self.count}: a matte is its clip's size and length")
            self._matte = m
        return self._matte

    def index(self, t, start=0.0, rate=1.0, loop=False):
        """The clip's frame (0 .. count - 1) on screen `t` seconds into a span that starts `start` seconds into the clip
        and plays at `rate` times its speed (0: a still): past its end the last frame holds or, with `loop`, the clip
        starts over. A FootageError when the span starts past the end without `loop`."""
        if not loop and int(math.floor(start * self.fps + 1e-6)) >= self.count:
            raise FootageError(f"{self.path.name}: in = {start:g} s is past its end ({self.duration:.2f} s, {self.count} "
                               f"frames at {self.fps:g} fps): an earlier `in`, or `loop = true`")
        i = max(int(math.floor((start + rate * t) * self.fps + 1e-6)), 0)
        return i % self.count if loop else min(i, self.count - 1)

    def frame(self, i, true=False):
        """Frame `i` decoded, RGB uint8 (h, w, 3): OpenCV's decode, or with `true` the true read (by the clip's own matrix
        and range). Reading on from the frame read last is fast; anything else seeks."""
        i = int(i)
        if not 0 <= i < self.count:
            raise IndexError(f"{self.path.name}: frame {i} is outside 0..{self.count - 1}")
        if true:
            return self._true_frame(i)
        got = self._frames.get(i)
        if got is not None:
            self._frames.move_to_end(i)
            return got
        if self._cap is None:                           # closed: opened again, at its first frame
            self._cap = _capture(self.path)
            if not self._cap.isOpened():
                raise FootageError(f"{self.path}: not a video OpenCV can read")
        if not self._next <= i <= self._next + SKIP:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            self._next = i
        while self._next < i:
            if not self._cap.grab():
                raise FootageError(f"{self.path.name}: frame {self._next} of {self.count} could not be read")
            self._next += 1
        ok, bgr = self._cap.read()
        if not ok or bgr is None:
            raise FootageError(f"{self.path.name}: frame {i} of {self.count} could not be decoded")
        self._next = i + 1
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._frames[i] = rgb
        while len(self._frames) > FRAMES:
            self._frames.popitem(last=False)
        return rgb

    def true_format(self):
        """How the true read decodes this clip (true_format, ffprobe asked once)."""
        if self._true is None:
            try:
                self._true = true_format(_probe(self.path), self.size)
            except FootageError as e:
                raise FootageError(f"{self.path.name}: {e}") from None
        return self._true

    def _true_table(self):
        """The timestamps of the clip's frames (s from the video's start, in the order shown): its packets', as ffprobe
        reads them without decoding, asked once (fx/clip.rs Table reads them the same)."""
        if self._true_pts is None:
            fmt = self.true_format()
            cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of",
                   "csv=p=0", str(self.path)]
            try:
                done = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            except (OSError, subprocess.SubprocessError) as e:
                raise FootageError(f"{self.path.name}: ffprobe could not read its frames' timestamps ({e})") from None
            pts = []
            for line in done.stdout.splitlines():
                try:
                    pts.append(float(line.strip().rstrip(",")) - fmt["start"])
                except ValueError:
                    pass
            if done.returncode != 0 or not pts:
                raise FootageError(f"{self.path.name}: ffprobe gives no timestamps of its frames "
                                   f"({done.stderr.strip()[:300]})")
            self._true_pts = np.sort(np.asarray(pts, np.float64))
        return self._true_pts

    def _true_index(self, i):
        """The frame (its place in the timestamps' order) on screen at index i: the last whose timestamp is not past
        i / fps, by half a frame's leeway (a timestamp a hair off its slot is that slot's; a slot the clip skips shows
        the frame before)."""
        pts = self._true_table()
        return max(int(np.searchsorted(pts, (i + 0.5) / self.fps, side="right")) - 1, 0)

    def _true_frame(self, i):
        """Frame `i` by the true read: ffmpeg's planes of the frame on screen at its time by the frames' own timestamps
        (_true_index), through the clip's matrix and range (yuv_rgb). ffmpeg reads on from the frame it gave last, or
        starts again at it."""
        j = self._true_index(i)
        got = self._true_frames.get(j)
        if got is not None:
            self._true_frames.move_to_end(j)
            return got
        fmt = self.true_format()
        if self._ffmpeg is None or not self._true_next <= j <= self._true_next + SKIP:
            self._true_open(j)
        while self._true_next <= j:
            planes = self._true_planes(fmt, self._true_next == j)
            if planes is None:
                n = self._true_next
                self._true_close()
                raise FootageError(f"{self.path.name}: frame {n} of {self.count} could not be read (ffmpeg's frames "
                                   f"end before it)")
            self._true_next += 1
        rgb = yuv_rgb(*planes, fmt)
        self._true_frames[j] = rgb
        while len(self._true_frames) > FRAMES:
            self._true_frames.popitem(last=False)
        return rgb

    def _true_open(self, j):
        """ffmpeg decoding the clip's planes from frame `j` (its place in _true_table) on, the clip's timestamps kept:
        a seek a few frames before it (ffmpeg's own cut after a seek is a frame off now and then), and what comes before
        it dropped by its timestamp (halfway between it and the frame before), so it comes first and every frame after
        it is the next by timestamp, wherever the read started."""
        self._true_close()
        fmt = self.true_format()
        pts = self._true_table()
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", str(DECODE_THREADS), "-copyts"]
        cut = fmt["start"] + 0.5 * (pts[j - 1] + pts[j]) if 0 < j < len(pts) else None
        if cut is not None and cut - SEEK_MARGIN / self.fps > fmt["start"]:
            cmd += ["-seek_timestamp", "1", "-ss", f"{cut - SEEK_MARGIN / self.fps:.6f}"]
        cmd += ["-i", str(self.path), "-map", "0:v:0"]
        if cut is not None:
            cmd += ["-vf", f"select=gte(t\\,{cut:.6f})"]
        cmd += ["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", fmt["pix"], "pipe:1"]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        except OSError as e:
            raise FootageError(f"{self.path.name}: ffmpeg did not start for the true read ({e})") from None
        self._ffmpeg, self._true_next = proc, j
        self._ffmpeg_end = weakref.finalize(self, _stop, proc)

    def _true_close(self):
        if self._ffmpeg_end is not None:
            self._ffmpeg_end()
        self._ffmpeg, self._ffmpeg_end, self._true_next = None, None, 0

    def _true_planes(self, fmt, keep):
        """The next frame's planes from ffmpeg ((y, u, v) arrays over a buffer the next read overwrites; () when not
        `keep`), None when its frames have ended."""
        n = fmt["bytes"]
        if self._true_buf is None or len(self._true_buf) != n:
            self._true_buf = bytearray(n)
        view, got = memoryview(self._true_buf), 0
        out = self._ffmpeg.stdout
        while got < n:
            k = out.readinto(view[got:])
            if not k:
                return None
            got += k
        if not keep:
            return ()
        w, h = self.size
        sx, sy = fmt["sub"]
        cw, ch = -(-w // sx), -(-h // sy)
        dt = np.uint8 if fmt["depth"] == 8 else np.dtype("<u2")
        a = np.frombuffer(self._true_buf, dt)
        return a[:w * h].reshape(h, w), a[w * h:w * h + cw * ch].reshape(ch, cw), a[w * h + cw * ch:].reshape(ch, cw)

    def picture(self, t, size, start=0.0, rate=1.0, loop=False, fit="cover", focus=(0.5, 0.5), mirror=False,
                back=(0.0, 0.0, 0.0), crop=None, true=False, nearest=False):
        """The clip's picture `t` seconds into a span (`index`) fitted to `size` (`fit()`): float32 RGB 0..1 (h, w, 3), the
        same array again while the same frame is asked at the same size (do not write into it). With `crop` (x0, y0, x1,
        y1: fractions of the frame as the file has it) that part alone is the picture fitted, and `focus` a point of it.
        With `true` the frame is the true read's (`frame`); with `nearest` its pixels are kept hard (`fit()`)."""
        i = self.index(t, start, rate, loop)
        crop = None if crop is None else tuple(float(v) for v in crop)
        key = (i, int(size[0]), int(size[1]), fit, float(focus[0]), float(focus[1]), bool(mirror),
               tuple(float(c) for c in back), crop, bool(true), bool(nearest))
        got = self._pictures.get(key)
        if got is None:
            rgb = self.frame(i, true)
            if crop is not None:
                w, h = self.size
                x0, y0 = int(round(crop[0] * w)), int(round(crop[1] * h))
                rgb = rgb[y0:max(int(round(crop[3] * h)), y0 + 1), x0:max(int(round(crop[2] * w)), x0 + 1)]
            got = self._pictures[key] = _fit(rgb, size, fit, focus, mirror, back, nearest)
            while len(self._pictures) > PICTURES:
                self._pictures.popitem(last=False)
        else:
            self._pictures.move_to_end(key)
        return got


_fit = fit                      # Clip.picture's `fit` argument hides the function inside it
