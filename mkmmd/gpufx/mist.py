"""mist on the GPU (mkr-post fx/mist.rs): a mist entry's numbers on the frame as mkmmd.haze.mist and bloom work them out,
float32 as numpy rounds them (the threshold, the knee, the light's gain, the blurs' shares, the strength, the tint, the
diffusion's share), how mkmmd.haze.blur makes each of its blurs (shrunk by area to a size where the Gaussian's sigma is
BLUR_PX, or at full size where the sigma is that small), and its `mask` (FrameFx._masked's figure layer); mkr-post draws
the highlights' light, the blurs, the diffusion, the blend, the clip and the mask."""
from .. import haze as HZ
from ..core import framefx as FX
from .numbers import f32, f32s


def blurred(size, sigma):
    """How mkmmd.haze.blur blurs a picture of `size` (w, h) by `sigma` px: OpenCV's Gaussian of `sigma` px at `small`
    (w, h: the picture shrunk to it by area, the blur enlarged back), or at full size (`small` None)."""
    w, h = size
    k = sigma / HZ.BLUR_PX
    if k <= 1.0:
        return {"sigma": max(float(sigma), 0.3), "small": None}
    return {"sigma": HZ.BLUR_PX, "small": [max(1, int(round(w / k))), max(1, int(round(h / k)))]}


def ops(ffx, fx, frame):
    s = max(float(FX.strength(fx, ffx._t(frame))), 0.0)
    if s <= 0.0:
        return []
    mask = None
    if fx["mask"] is not None:
        if ffx.paths is None:
            return None
        layer = ffx.paths.figure(FX.figure_key(fx), frame)
        if not ffx.paths.fits(layer):
            return None
        mask = {"layer": str(layer), "ground": fx["mask"] == "ground"}
    radius = fx["radius"] * min(ffx.size)
    near, far, wide = HZ.BLOOM
    knee = fx["knee"]
    return [{"op": "mist", "threshold": f32(fx["threshold"]),
             "knee": [f32(knee), f32(4.0 * knee)] if knee > 0.0 else None,
             "k": f32s((HZ.GLOW, 1e-4, near, far)),
             "blurs": [blurred(ffx.size, radius), blurred(ffx.size, wide * radius)],
             "s": f32(s), "tint": None if fx["tint"] is None else f32s(fx["tint"]),
             "diffuse": None if fx["diffuse"] <= 0.0 else {
                 "blur": blurred(ffx.size, 0.5 * radius), "mix": f32(HZ.DIFFUSE * fx["diffuse"] * min(s, 1.0))},
             "screen": fx["blend"] == "screen", "mask": mask}]
