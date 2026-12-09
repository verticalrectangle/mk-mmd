"""The side bow's open ring loops and streaming tails (hair_bow), on the lock hairdo's stand-in head and body
(hair_fixtures.py). bpy-free."""
import numpy as np

import hair_fixtures as HF
from mkmmd.model.parts import hair, hair_bow as HB
from mkmmd.model.parts.hair_geo import MeshAccum, unit
from mkmmd.model.parts.hair_rig import Rig

LOCKS = {"top": {"family": "back", "count": 9, "layer": 1,
                 "guides": [{"root": ["part", 0.0], "to": [100, 100], "length": 0.20},
                            {"root": ["part", 1.0], "to": [180, 104], "length": 0.20},
                            {"root": ["part", 0.0], "to": [-100, 100], "length": 0.20}]}}


def _turned(blk, deg):
    """The most any vertex's faces look apart (degrees): a flat ribbon's front, back and edges share no vertex."""
    V = np.asarray(blk.verts)
    by = {}
    for f in blk.faces:
        q = V[f]
        n = unit(np.cross(q[1] - q[0], q[-1] - q[0]))
        for i in f:
            by.setdefault(i, []).append(n)
    worst = max(float(np.degrees(np.arccos(np.clip(min(a @ b for a in ns for b in ns), -1.0, 1.0)))) for ns in by.values())
    return worst < deg


def test_a_ring_loop_is_flat_ribbon_round_an_open_middle():
    """A loop of `loops = "ring"`: a band of ribbon shaded flat (no vertex between faces turned apart, so it does not
    read as a bent wire), nothing of it near its middle (you see through it), as long and as wide as asked."""
    a, b = np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    blk = HB.ring_block(np.zeros(3), a, b, 0.06, 0.025, 0.02, 0.002, 80.0)
    V = np.asarray(blk.verts)
    middle = 0.5 * 0.06 * a
    assert np.linalg.norm(V - middle, axis=1).min() > 0.4 * 0.025
    assert V[:, 2].max() > 0.06 and np.ptp(V[:, 0]) > 2 * 0.025
    assert _turned(blk, 30.0)


def test_a_flat_tail_is_shaded_flat_with_its_v_cut():
    """`band_block` (the tails of `tails.flat`): front, back, edges and ends share no vertex, and the end row's middle is
    pulled back by `notch`; `tail_block`'s lens shares its edge vertices between faces turned 90 degrees apart."""
    P = np.stack([np.zeros(10), np.zeros(10), -np.linspace(0.0, 0.3, 10)], -1)
    F = np.tile([0.0, -1.0, 0.0], (10, 1))
    blk = HB.band_block(P, F, np.tile([1.0, 0.0, 0.0], (10, 1)), 0.02, 0.0015, notch=0.016)
    assert _turned(blk, 30.0)
    V = np.asarray(blk.verts)
    assert V[:, 2].min() == np.float64(-0.3) and np.isclose(V[np.abs(V[:, 0]) < 1e-9, 2].min(), -0.3 + 0.016)
    assert not _turned(HB.tail_block(P, F[0], 0.02, 0.0015, 0.016, edge=0.4), 30.0)


def test_streaming_tails_leave_the_knot_apart_and_curve_away_from_her_head(tmp_path):
    """With `tails.leave` the tails head out of her head and down, `part` apart, bending down toward their ends: each
    ends well out from the head's vertical axis, the two ends apart, and each falls more steeply at its end than at
    the knot."""
    ctx = HF.make_ctx(tmp_path, {"hair": {"style": "locks", "partings": {"part": [[30, 40], [90, 20], [150, 14]]},
                                          "locks": LOCKS, "braids": {"enabled": False}, "ears": {"enabled": False},
                                          "tails": {"enabled": False}}})
    parts = {**ctx.parts, "hair": hair.build(ctx)}
    centre = np.asarray(ctx.parts["head"].info["head_center"], float)

    def tails(more):
        rig = Rig()
        info = HB.bow(parts, centre, {"at": [-80.0, 54.0], "tails": {"length": 0.22, "sway": 0.0, **more}},
                      MeshAccum("bow", ["r"]), rig)
        out = []
        for tag in ("A", "B"):
            pts = np.array([b.head for b in rig.bones if b.name.startswith(f"リボン横{tag}")] +
                           [[b.tail for b in rig.bones if b.name.startswith(f"リボン横{tag}")][-1]])
            out.append(pts)
        return info, out

    def reach(p):                                       # metres out from the vertical axis through the head
        return float(np.hypot(p[0] - centre[0], p[1] - centre[1]))
    info, (A, B) = tails({"leave": 30.0, "settle": 80.0, "part": 50.0})
    knot = reach(info["centre"])
    for P in (A, B):
        assert reach(P[-1]) > knot + 0.05
        first, last = unit(P[1] - P[0]), unit(P[-1] - P[-2])
        assert -last[2] > -first[2] + 0.2                                 # steeper at its end than at the knot
    assert np.linalg.norm(A[-1] - B[-1]) > 0.06
    _, (A0, B0) = tails({})                                               # by default they hang down by the hair
    assert max(reach(A0[-1]), reach(B0[-1])) < knot + 0.05


def test_a_painted_bow_keeps_its_dark_colour_in_a_texture(tmp_path):
    """`[hair_bow] painted`: the ribbon's colour in a small texture under a white diffuse (a flat dark violet washes out
    to lilac under the studio's light); `shade`, `specular`, `shininess` its toon shade and its sheen."""
    def mat(more):
        ctx = HF.make_ctx(tmp_path / str(len(more)), {"hair": {"style": "locks", "locks": LOCKS,
                                                                "partings": {"part": [[30, 40], [90, 20], [150, 14]]},
                                                                "braids": {"enabled": False}, "ears": {"enabled": False},
                                                                "tails": {"enabled": False}},
                                                       "hair_bow": {"at": [-80.0, 54.0], **more}})
        ctx.parts["hair"] = hair.build(ctx)
        ctx.part = "hair_bow"
        return HB.build(ctx).materials[0]
    flat, painted = mat({}), mat({"painted": True, "shininess": 60.0})
    assert not flat.texture and flat.diffuse[0] < 0.6
    assert painted.texture and painted.diffuse == (1.0, 1.0, 1.0, 1.0) and painted.shininess == 60.0
