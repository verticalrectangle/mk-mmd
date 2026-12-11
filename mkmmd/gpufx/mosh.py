"""mosh on the GPU (mkr-post fx/mosh.rs). Along the cut's own motion: the motion between its frames worked out here as
FrameFx._moshed works it (mkmmd.framefx.mosh_blocks: optical flow at a quarter size, averaged over blocks), each
frame's blocks written once to the scratch folder, and every step since the span's start handed over with the picture
it starts from; mkr-post keeps the held picture from frame to frame and takes only this frame's step when it holds the
frame before. With a made-up `flow`: its block moves (FrameFx._flow) written once, the picture carried along them
frame after frame from the span's first frame as it reaches the mosh (or the held second's frame); a flow that `add`s
is carried after each step of the cut's own motion. What mkr-post alone draws (core.framefx.native_only): a picture
file held (`plate`: the PNG's path; mkr-post reads it, fits it to cover the output and lays it by its alpha), `clear`
(`edges`: what comes from past the frame is empty; `figure`: her figure layer on each frame empties what lies under it,
`sweeps`). A frame the cut has not rendered, or a flowing mosh whose frame before went another way, is drawn on the
CPU (which refuses what is native only)."""
import os
from pathlib import Path

import numpy as np

from .. import framefx as FF
from .. import post as P
from ..core import framefx as FX

_MAPS = {}                  # (frame size, b, flow size, blocks) -> (cols, rows)


def _state(ffx):
    """This process's notes on the moshes of `ffx`: "blocks" {(entry index, frame g or "flow"): what was written for
    it}, "flowed" {flowing entry index: the last frame handed over to mkr-post}."""
    got = getattr(ffx, "_gpu_mosh", None)
    if got is None:
        got = ffx._gpu_mosh = {"blocks": {}, "flowed": {}}
    return got


def _maps(size, b, small, gw, gh):
    """(cols, rows): the block each column and row of a frame of `size` reads, as mkmmd.framefx.mosh_field's nearest
    resizes read them."""
    key = (size, b, small, gw, gh)
    if key not in _MAPS:
        idx = np.ascontiguousarray(np.stack(np.meshgrid(np.arange(gw, dtype=np.float32),
                                                        np.arange(gh, dtype=np.float32)), -1))
        field = FF.mosh_field(idx, b, small, size) * np.float32(FF.MOSH_SCALE)
        _MAPS[key] = (field[0, :, 0].astype(np.int64).tolist(), field[:, 0, 1].astype(np.int64).tolist())
    return _MAPS[key]


def _step(ffx, fx, g, paths):
    """(file, b, flow size, blocks shape) of the cut's motion from frame g - 1 to g, worked out once in this process."""
    blocks_of, key = _state(ffx)["blocks"], (fx["index"], g)
    if key not in blocks_of:
        size = ffx.size
        blocks, b, small = FF.mosh_blocks(P.read(paths.frame(g - 1), size), P.read(paths.frame(g), size),
                                          fx["block"] * ffx.px)
        path = Path(paths.scratch) / f"{os.getpid()}-mosh{fx['index']}-{g}.f32"
        blocks.tofile(path)
        blocks_of[key] = (str(path), b, small, blocks.shape[:2])
    return blocks_of[key]


def _moves(ffx, fx):
    """(file, cols, rows, (gh, gw)) of a mosh's made-up flow: its block moves (FrameFx._flow) written once."""
    moves, b = ffx._flow(fx)
    key = (fx["index"], "flow")
    st = _state(ffx)
    if key not in st["blocks"]:
        path = Path(ffx.paths.scratch) / f"{os.getpid()}-moshflow{fx['index']}.f32"
        moves.astype(np.float32).tofile(path)
        w, h = ffx.size
        st["blocks"][key] = (str(path), FF._block_of(w, b).tolist(), FF._block_of(h, b).tolist(), moves.shape[:2])
    return st["blocks"][key]


def ops(ffx, fx, frame):
    paths = ffx.paths
    if paths is None or paths.scratch is None:
        return None
    pure = fx["flow"] is not None and not fx["flow"]["add"]
    op = _flowing(ffx, fx, frame) if pure else _cut_motion(ffx, fx, frame)
    if op is None:
        return None
    op.update(op="mosh", id=fx["index"], frame=frame, s=float(np.clip(FX.strength(fx, ffx._t(frame)), 0.0, 1.0)))
    if fx["mask"] is not None:
        fig = paths.figure(FX.figure_key(fx), frame)
        if not paths.fits(fig):
            return None
        op["mask"] = {"figure": str(fig), "inside": fx["mask"] == "figure"}
    if isinstance(fx["hold"], str):
        op["plate"] = str(ffx._sprite_of([fx["hold"]])[0])
    op["alpha"] = isinstance(fx["hold"], str) or bool(fx["clear"])
    op["edges"] = "edges" in fx["clear"]
    if "figure" in fx["clear"]:
        st = _state(ffx)
        swept = st.setdefault("swept", {})
        on = pure or swept.get(fx["index"]) == frame - 1   # mkr-post holds the frame before: only this frame's sweep
        sweeps = []
        for g in ([frame] if on else range(fx["f0"], frame + 1)):
            fig = paths.figure(FX.figure_key(fx), g)
            if not paths.fits(fig):
                return None
            sweeps.append([g, str(fig)])
        op["sweeps"] = sweeps
        swept[fx["index"]] = frame
    _state(ffx).setdefault("flowed" if pure else "handed", {})[fx["index"]] = frame
    return [op]


def dropped(ffx, frame):
    """The ops worked out for `frame` were not sent (mkmmd.postframes.Output.plan): a flowing mosh handed over there
    goes on from there no more (the next frame is drawn on the CPU)."""
    st = _state(ffx)
    for notes in (st["flowed"], st.get("swept", {}), st.get("handed", {})):
        for i in [i for i, g in notes.items() if g == frame]:
            del notes[i]


def _flowing(ffx, fx, frame):
    """A mosh with a made-up flow: on the span's first frame the picture it starts from (as it reaches the mosh, or the
    frame of its held second), carried the flow's `steps` along its block moves (FrameFx._flow, mosh_carry), and as
    many more on each frame after, from what mkr-post held of the frame before as this process handed it over (a chunk
    of frames only starts on the span's first: FrameFx.safe); None (the CPU) when that frame went another way."""
    f0 = fx["f0"]
    st = _state(ffx)
    if frame != f0 and st["flowed"].get(fx["index"]) != frame - 1:
        return None
    start = None
    if frame == f0 and isinstance(fx["hold"], float):
        g = FX.hold_frame(fx)
        start = ffx.paths.frame(g) if g >= ffx.frame0 else None
        if start is None or not ffx.paths.fits(start) or any(e["index"] < fx["index"] for e in ffx.entries(g)):
            return None
    path, cols, rows, (gh, gw) = _moves(ffx, fx)
    return {"flow": {"moves": path, "fresh": frame == f0, "carries": int(fx["flow"]["steps"])}, "steps": [],
            "start": None if start is None else str(start), "gw": gw, "gh": gh, "cols": cols, "rows": rows}


def _cut_motion(ffx, fx, frame):
    """A mosh along the cut's own motion (and a flow it `add`s after each step): the picture it starts from and every
    step since the span's start. None (the CPU) when that picture, the frame before the span (or its held second's) as
    it reached the mosh at its own time, is no file of the cut: an effect before the mosh in the table acts on it."""
    paths = ffx.paths

    def cut(g):                             # the cut's frame g, as FrameFx._get reads it
        return paths.frame(g) if g >= ffx.frame0 else None
    if cut(frame) is None:                  # its motion would run to the picture as it reaches the mosh
        return None
    f0 = fx["f0"]
    plate = isinstance(fx["hold"], str)
    taken = plate                           # what mkr-post holds needs no file of the cut
    if plate:
        g0, start = None, None
    else:
        g0 = FX.hold_frame(fx) if fx["hold"] is not None else f0 - 1 if cut(f0 - 1) is not None else f0
        start = cut(g0)                     # the frame it holds: its `hold`'s, or the one before the span (or its first)
        if any(e["index"] < fx["index"] for e in ffx.entries(g0)):
            # the frame it holds as it reached the mosh is no file of the cut: mkr-post takes it as it reaches the op
            # on that very frame (a `hold` of the span's first frame), and goes on only from what it holds of the frame
            # before (handed over in order); else the CPU
            if frame != g0 and _state(ffx).get("handed", {}).get(fx["index"]) != frame - 1:
                return None
            start, taken = None, True
    held = taken or start is not None or frame == f0
    for g in (g0, f0, frame):
        if g is not None and cut(g) is not None and not paths.fits(cut(g)):
            return None
    steps, shape = [], None
    for g in range(f0 + 1, frame + 1):
        if held and cut(g - 1) is not None and cut(g) is not None:
            if not paths.fits(cut(g - 1)):
                return None
            path, b, small, shape = _step(ffx, fx, g, paths)
            steps.append([g, path])
    w, h = ffx.size
    if shape is None:                       # no step: the blocks' layout is not needed, any will do
        b, small, shape = 1, (w, h), (1, 1)
    gh, gw = shape
    cols, rows = _maps((w, h), b, small, gw, gh)
    op = {"start": None if start is None else str(start), "steps": steps, "gw": gw, "gh": gh, "cols": cols,
          "rows": rows}
    if fx["flow"] is not None:              # `add`: the flow carried after each step, on the same blocks
        path, fcols, frows, fshape = _moves(ffx, fx)
        if steps and (tuple(fshape) != (gh, gw) or fcols != cols or frows != rows):
            raise FX.FxError(f"fx {fx['index']} (mosh): its flow's blocks do not fall on the cut's motion's at this "
                             f"output's size (a `block` of whole quarter pixels: 16, 20, 32 at 1080)")
        if not steps:
            op.update(gw=fshape[1], gh=fshape[0], cols=fcols, rows=frows)
        op["flow"] = {"moves": path, "fresh": False, "carries": int(fx["flow"]["steps"])}
        op["add"] = True
    return op


def _held_late(ffx, fx):
    """The frame a mosh holds when mkr-post can never take it (the CPU then draws the mosh on its whole span), or None:
    a picture an effect before it in the table acts on (no file of the cut), held from a frame that is not where
    mkr-post would take it as it reaches the op: along the cut's motion its held second's frame (or the frame before its
    span) off its span's first frame (_cut_motion); along a made-up flow alone its held second's frame (_flowing)."""
    if isinstance(fx["hold"], str):
        return None
    f0 = fx["f0"]
    if fx["flow"] is not None and not fx["flow"]["add"]:
        if not isinstance(fx["hold"], float):
            return None
        g = FX.hold_frame(fx)
    else:
        g = FX.hold_frame(fx) if fx["hold"] is not None else f0 - 1 if f0 - 1 >= ffx.frame0 else f0
        if g == f0:
            return None
    return g if any(e["index"] < fx["index"] for e in ffx.entries(g)) else None


def cpu_frames(ffx, fx):
    """[(first, past)] frames mosh `fx` is always left to the CPU on (mkmmd.postgpu.cpu_alone): its whole span when
    the picture it holds is one mkr-post can never take (_held_late)."""
    return [] if _held_late(ffx, fx) is None else [(fx["f0"], fx["f1"])]


def cpu_why(ffx, fx):
    """Why mosh `fx` is left to the CPU, in a clause (mkmmd.postgpu.clash)."""
    g = _held_late(ffx, fx)
    if g is None:
        return "its frames are left to the CPU"
    t = (g - ffx.frame0) / ffx.fps
    return (f"it holds frame {g} ({t:.4f} s) as the effects before it in the table drew it, which mkr-post takes only "
            f"as it reaches the mosh on its span's first frame: start the span on the held second (`from` = `hold`)")
