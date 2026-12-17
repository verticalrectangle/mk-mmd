"""The ruled page: a drawing's paper as a notebook page, bpy-free (docs/design.md: Frame effects, The ruled page):
`[[fx]] kind = "ruled"` checked. mkr-post draws it (fx/ruled.rs; mkmmd.gpufx.ruled): there is no CPU path.

The page lies UNDER the picture: each pixel is multiplied by the page over the look's own `paper` colour, so the paper
becomes the page's `color` and a pencil line stays a pencil line on it; faint `rule` lines every `spacing` px (at 1080
on the short side) from `top` down and one `margin` line `left` of the frame across, fixed to the frame (the frame is
the page), each a little uneven in its ink as a printed rule is. An effect laid after it (the turn) takes it under
with the paper."""
KINDS = ("ruled",)
KEYS = {"ruled": {"paper", "color", "rule", "margin", "spacing", "top", "left", "width", "seed"}}
DEFAULTS = {"ruled": {"paper": "#ffffff", "color": "#f3efe4", "rule": "#9fb9d8", "margin": "#d8726c", "spacing": 62.0,
                      "top": 0.09, "left": 0.13, "width": 2.4, "seed": 1}}


def _fx():
    from . import framefx as FX
    return FX


def normalize(spec, out, palette, what):
    """A ruled entry's own keys checked and filled in, in place."""
    FX = _fx()
    for k in ("paper", "color", "rule", "margin"):
        out[k] = FX._colour(out[k], palette, f"{what} {k}")
    out["spacing"] = FX._num(out["spacing"], f"{what} spacing", 4.0, 1080.0)
    out["top"] = FX._num(out["top"], f"{what} top", 0.0, 1.0)
    out["left"] = FX._num(out["left"], f"{what} left", -1.0, 1.0)
    out["width"] = FX._num(out["width"], f"{what} width", 0.5, 32.0)
    out["seed"] = FX._num(out["seed"], f"{what} seed", 0, 2 ** 31 - 1, integer=True)
