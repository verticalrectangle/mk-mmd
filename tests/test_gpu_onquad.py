"""A clip laid `on` a flat object of the scene (mkmmd.core.onquad; mkmmd.gpufx.sky.layer's `quad`, fx/sky.rs quad_map):
the object's box corners projected through a camera into point layers as `mk render` writes them, and mkr-post's
picture checked against each pixel's ray meeting the card's plane, on a card seen at a steep angle and partly off the
frame and on a wall running past the lens with two corners behind it; a key's clip on a card the same way. Skipped
without the mkr-post binary or a GPU."""
import json
import math
import shutil

import numpy as np
import pytest

import gpu_fixtures as GF
from mkmmd import footage as FT
from mkmmd import postgpu as PG
from mkmmd.core import onquad as OQ
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR
from test_gpu_sky import write

FPS, F0 = 30, 1
W, H = 216, 384
FOCAL = 300.0                           # px
CLIP = (64, 48)                         # a small clip: each of its pixels some px wide on the frame
UP = np.array([0.0, -1.0, 0.0])         # the world's up in the camera's frame (x right, y down, z ahead)

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")


def card(centre, normal, half, flip=False):
    """A card facing the camera along `normal` (toward it), `half` its half width and height: (its box's eight corners
    in Blender's bound_box order in the camera's frame, centre, right, up). Its own axes are the right (or the left with
    `flip`), the normal and the up, as an object turned in the world has them; its thickness 2 mm."""
    c, n = np.asarray(centre, float), np.asarray(normal, float)
    right = np.cross(UP, n)
    ax = -right if flip else right
    az = np.cross(ax, n)                                    # a proper turn: x cross y = z
    hx, hy, hz = half[0], 0.001, half[1]
    out = []
    for i in range(8):
        sx, sy, sz = (1 if i >= 4 else -1), (1 if i in (2, 3, 6, 7) else -1), (1 if i in (1, 2, 5, 6) else -1)
        out.append(c + sx * hx * ax + sy * hy * n + sz * hz * az)
    return out, c, right, UP, half


def project(q):
    """A point layer's file as mk render writes it: frame fractions, depth along the view axis, frame heights per metre."""
    x, y, z = q
    return {"p": [(x / z * FOCAL + W / 2) / W, (y / z * FOCAL + H / 2) / H], "depth": z, "m": abs(FOCAL / (z * H))}


def lay_points(folder, fx_index, corners, frames):
    for f in frames:
        for k, q in enumerate(list(corners) + [corners[0] + UP]):
            p = folder / TR.point_rel(f"x{fx_index}q{k}", f)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(project(q)))


def expected(pic, geo):
    """What each frame pixel shows: the clip's pixel its ray meets on the card's plane (nearest), the edge's beyond the
    card, black where the ray meets the plane behind the camera; and where that is clear of a pixel's edge."""
    _, c, right, up, (hx, hz) = geo
    cw, ch = pic.shape[1], pic.shape[0]
    n = np.cross(right, up)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    d = np.stack([(xx + 0.5 - W / 2) / FOCAL, (yy + 0.5 - H / 2) / FOCAL, np.ones_like(xx)], -1)
    dn = d @ n
    t = (c @ n) / np.where(np.abs(dn) < 1e-12, 1e-12, dn)
    hit = d * t[..., None] - c
    u = (hit @ right / (2 * hx) + 0.5) * cw
    v = (-(hit @ up) / (2 * hz) + 0.5) * ch
    ui = np.clip(np.floor(np.clip(u, 0, cw)), 0, cw - 1).astype(int)
    vi = np.clip(np.floor(np.clip(v, 0, ch)), 0, ch - 1).astype(int)
    front = t > 0
    want = np.where(front[..., None], pic[vi, ui], 0)
    clear = ((np.abs(u - np.round(u)) > 0.02) | (u < -1) | (u > cw + 1)) & \
            ((np.abs(v - np.round(v)) > 0.02) | (v < -1) | (v > ch + 1)) & (np.abs(dn) > 1e-3)
    return want.astype(np.uint8), clear, front


@pytest.fixture(scope="module")
def gpu(tmp_path_factory):
    g = GF.GPU((W, H), tmp_path_factory.mktemp("gpu"))
    yield g
    g.close()


def draw(gpu, folder, entry, geo, frame):
    data = {"project": {"duration": 1.0}, "output": [{"name": "o", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": 1.0}], "fx": [{"from": 0.0, "to": 1.0, **entry}]}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-dawn"))
    lay_points(folder, 0, geo[0], [frame])
    ffx = GF.frame_fx(pl["fx"], (W, H), folder, fps=FPS, frame0=F0, footage_of=FT.source(folder))
    fx = ffx.fxs[0]
    under = np.full((H, W, 3), 0.25, np.float32)
    if fx["kind"] == "key":
        under[:] = [0.125, 0.784, 0.29]                     # the key's colour all over: the clip wherever it is drawn
    ops = PG.ops(ffx, fx, frame)
    assert ops, "drawn by mkr-post"
    got = np.frombuffer(gpu.draw(under, PG.hand(ffx, ops)), np.uint8).reshape(H, W, 3)
    pic = FT.Clip(folder / "c.mp4").frame(frame - F0, true=True)
    return got, pic


def compare(got, want, clear):
    diff = np.abs(got.astype(int) - want.astype(int)).max(-1)
    off = (diff > 1) & clear
    assert off.sum() <= 0.002 * clear.sum(), f"{off.sum()} of {clear.sum()} clear pixels off by more than a level"


@pytest.mark.parametrize("name, geo", [
    ("steep", card([0.2, -0.1, 3.0], [math.sin(math.radians(65)), 0.0, -math.cos(math.radians(65))], (1.2, 0.9),
                   flip=True)),
    ("past the lens", card([1.0, -0.2, 2.0], [-1.0, 0.0, 0.0], (3.0, 1.0))),
])
def test_a_sky_clip_lies_on_its_card_in_perspective_with_its_pixels_hard(gpu, tmp_path, name, geo):
    write(tmp_path / "c.mp4", 6, size=CLIP)
    entry = {"kind": "sky", "sample": "nearest", "on": "card", "clips": [{"t": 0.0, "clip": "c.mp4"}],
             "grade": {"floor": [0.0, 0.0, 0.0]}}
    if name == "past the lens":
        assert geo[0][4][2] < 0 < geo[0][0][2]               # its far side's corners behind the camera
    got, pic = draw(gpu, tmp_path, entry, geo, F0 + 3)
    want, clear, front = expected(pic, geo)
    compare(got, want, clear)
    assert front.any() and len(np.unique(want[H // 2], axis=0)) > 4   # the clip seen across it, not one colour held


def test_a_key_clip_on_a_card_turned_a_quarter(gpu, tmp_path):
    """A key's own clip `on` its object with `turn = 90`: the clip's top on the card's right side as seen."""
    write(tmp_path / "c.mp4", 6, size=CLIP)
    geo = card([0.0, 0.0, 2.5], [0.3, 0.0, -1.0] / np.linalg.norm([0.3, 0.0, -1.0]), (0.6, 0.8))
    entry = {"kind": "key", "clip": "c.mp4", "color": "#20c84a", "tolerance": 0.3, "soft": 0.05, "sample": "nearest",
             "on": {"object": "card", "turn": 90}}
    got, pic = draw(gpu, tmp_path, entry, geo, F0 + 2)
    turned = np.ascontiguousarray(np.rot90(pic, k=-1))     # clockwise: its top along the card's right
    want, clear, front = expected(turned, geo)
    compare(got, want, clear & front)


def test_the_points_and_a_face_behind_the_camera():
    pts = OQ.points({"index": 3, "on": {"object": "glass", "turn": 0}})
    assert [k for k, _ in pts] == [f"x3q{k}" for k in range(9)]
    assert pts[8][1].endswith(" + Vector((0.0, 0.0, 1.0))") and "bound_box[0]" in pts[8][1]
    geo = card([0.0, 0.0, -3.0], [0.0, 0.0, 1.0], (1.0, 1.0))
    layers = [project(q) for q in list(geo[0]) + [geo[0][0] + UP]]
    pts = [((d["p"][0], d["p"][1]), d["depth"], d["m"]) for d in layers]
    assert OQ.homography(pts, (W, H), CLIP) is None


def test_a_grown_key_takes_the_rim_of_a_paler_key_colour(gpu, tmp_path):
    """`grow`: a keyed patch with a rim of a paler green round it (a looked object's drawn edge) is keyed rim and all,
    while the picture farther out stays; without it the rim is left."""
    under = np.full((H, W, 3), 0.25, np.float32)
    under[97:203, 47:153] = [0.8, 0.9, 0.82]                # the rim, 3 px: a pale green the key leaves
    under[100:200, 50:150] = [0.125, 0.784, 0.29]           # the key's colour

    def keyed(grow):
        data = {"project": {"duration": 1.0}, "output": [{"name": "o", "size": [W, H]}],
                "shot": [{"name": "a", "from": 0.0, "to": 1.0}],
                "fx": [{"from": 0.0, "to": 1.0, "kind": "key", "color": "#20c84a", "space": "chroma",
                        "tolerance": 0.25, "soft": 0.0, "back": "#ff0000", "grow": grow}]}
        pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-dawn"))
        ffx = GF.frame_fx(pl["fx"], (W, H), tmp_path, fps=FPS, frame0=F0)
        ops = PG.ops(ffx, ffx.fxs[0], F0)
        return np.frombuffer(gpu.draw(under, PG.hand(ffx, ops)), np.uint8).reshape(H, W, 3).astype(int)

    plain, grown = keyed(0.0), keyed(25.0)                 # 25 px at 1080: 5 px here (the rim's corners 4.3 px out)
    red = lambda a: (a[..., 0] > 240) & (a[..., 1] < 20)
    assert red(plain[100:200, 50:150]).all() and not red(plain[98, 60:140]).any()     # the rim left
    assert red(grown[97:203, 47:153]).all()                                           # rim and all
    assert (grown[:90] == plain[:90]).all() and (grown[:, 160:] == plain[:, 160:]).all()
