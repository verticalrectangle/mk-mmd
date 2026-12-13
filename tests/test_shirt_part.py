"""The shirt part's check (materials by place), its open front (rings resampled from edge to edge), the values it
refuses, and the part built on the girl base over a skirt: its materials, its open front, its hem's open ring of
chains; an open ring of chains (outfit_rig.Rig.ring) is not tied across its opening."""
import re

import numpy as np
import pytest

from mkmmd.model import build as BD
from mkmmd.model import part as PT
from mkmmd.model import spec as SP
from mkmmd.model.parts import outfit as OU
from mkmmd.model.parts import outfit_rig as ORIG
from mkmmd.model.parts import shirt as SHIRT
from mkmmd.model.parts.outfit_skirt import bone_names

CK = SHIRT.DEFAULTS["check"]


def test_check_shares():
    rep = CK["size"]
    h, v = np.meshgrid(np.linspace(0.0, 4 * rep, 400, endpoint=False), np.linspace(0.0, 4 * rep, 400, endpoint=False))
    cls = SHIRT.check_of(h.ravel(), v.ravel(), CK, 1.0)
    share = np.bincount(cls, minlength=4) / cls.size
    band, line = CK["band"], CK["line"]
    assert abs(share[SHIRT.CROSS] - band ** 2) < 0.02                        # both bands
    assert abs(share[SHIRT.BAND] - (2 * band * (1 - band) - 2 * line * band)) < 0.02     # one band, under the lines
    assert abs(share[SHIRT.LINE] - (1 - (1 - line) ** 2)) < 0.02             # the lines, unbroken
    on_line = np.abs(((h.ravel() / rep - 0.5) % 1.0) - 0.5) < 0.4 * line    # well inside a line across her
    assert (cls[on_line] == SHIRT.LINE).all()                               # it crosses the bands too (a windowpane)


def test_open_rings_edges_on_the_opening():
    th = np.linspace(0.0, 2 * np.pi, 192, endpoint=False)
    zs = np.linspace(1.2, 0.6, 7)
    rings = np.array([np.stack([0.15 * np.sin(th), -0.12 * np.cos(th), np.full_like(th, z)], 1) for z in zs])

    def half(z):
        return 0.02 + 0.05 * (1.2 - np.asarray(z, float)) / 0.6
    out = SHIRT.open_rings(rings, 0.0, half)
    assert out.shape == rings.shape
    for k, z in enumerate(zs):
        for end in (out[k, 0], out[k, -1]):
            assert end[1] < 0.0 and abs(abs(end[0]) - half(z)) < 1e-3     # the edges lie on |x| = half(z), in front
        assert (SHIRT.opening(out[k], 0.0, half) > -1e-6).all()             # nothing inside the opening
        assert out[k, len(th) // 2, 1] > 0.1                                # and it goes round her back


@pytest.mark.parametrize("over, frag", [
    ({"check": {"size": 0}}, "[shirt.check] size = 0"),
    ({"check": {"band": 1.2}}, "[shirt.check] band = 1.2"),
    ({"check": {"line": 0.4}}, "[shirt.check] line = 0.4"),
    ({"check": {"band": 0.8, "line": 0.3}}, "[shirt.check] band + line"),
    ({"open": {"neck": -0.01}}, "[shirt.open] neck = -0.01"),
    ({"end": 0}, "[shirt] end = 0"),
    ({"length": 0.01}, "[shirt] length = 0.01"),
    ({"skirt": {"columns": 2}}, "[shirt.skirt] columns = 2"),
])
def test_values_the_shirt_cannot_use_are_refused_naming_the_key(over, frag):
    with pytest.raises(ValueError, match=re.escape(frag)):
        SHIRT.check(SP.merge(SHIRT.DEFAULTS, over))


def test_a_shirt_with_a_skirt_must_rename_its_hem_chains():
    """Over a skirt the hem's chains would take the skirt's bone names: the build says to set the prefix, and with
    another prefix it goes on; without a part of that kind the default stands."""
    with pytest.raises(ValueError, match=re.escape("set [shirt.skirt] prefix")):
        SHIRT.check(SP.merge(SHIRT.DEFAULTS, {}), ["body", "shirt", "skirt"])
    SHIRT.check(SP.merge(SHIRT.DEFAULTS, {"skirt": {"prefix": "シャツ裾"}}), ["body", "shirt", "skirt"])
    SHIRT.check(SP.merge(SHIRT.DEFAULTS, {"length": 0.19, "end": 0.62}), ["body", "pants", "socks", "shirt"])


@pytest.fixture(scope="module")
def worn(tmp_path_factory):
    """The girl base in the shirt over a skirt, the hem's chains renamed: ({part name: Part}, the body's Fit)."""
    spec = SP.load("base:girl", ['model.parts=["body", "shirt", "skirt"]', 'shirt.skirt.prefix="シャツ裾"'])
    ctx = BD.BuildCtx(spec, tmp_path_factory.mktemp("shirt"), seed=1)
    parts = {p.name: p for p in BD.run(spec, ctx=ctx)}
    ctx.part = "test"
    return parts, OU.make_fit(ctx)


def test_the_shirt_builds_open_in_front_in_its_nine_materials_its_hem_not_tied_across_the_opening(worn):
    parts, fit = worn
    p = parts["shirt"]
    PT.check(p)
    assert {m.name for m in p.materials} == {SHIRT.MAT_GROUND, SHIRT.MAT_BAND, SHIRT.MAT_CROSS, SHIRT.MAT_LINE,
                                             *SHIRT.MAT_COLLAR, SHIRT.MAT_TEE}
    info, oc, S = p.info, SHIRT.DEFAULTS["open"], fit.S
    V = p.meshes[0].verts
    V = V[V[:, 2] < info["z_seam"]]                                  # the body's rings, under the yoke
    t = np.clip((info["z_top"] - V[:, 2]) / (info["z_top"] - info["z_hem"]), 0.0, 1.0)
    half = (oc["neck"] + (oc["hem"] - oc["neck"]) * t) * S
    assert len(V) and not ((V[:, 1] < info["axis_y"]) & (np.abs(V[:, 0]) < half - 1e-3)).any()
    names = info["hem"]["names"]
    joints = {j.name for j in p.joints}
    assert names[0][0].startswith("シャツ裾") and f"J_{names[0][0]}_{names[0][1]}" in joints
    for row in names:
        assert f"J_{row[-1]}_{row[0]}" not in joints and f"J_{row[0]}_{row[-1]}" not in joints


def test_an_open_ring_of_chains_is_not_tied_from_its_last_column_to_its_first():
    th = np.arange(4) * np.pi / 2
    pts = np.array([[[0.2 * np.sin(a), -0.2 * np.cos(a), z] for z in (1.0, 0.9, 0.8)] for a in th])
    names = bone_names(4, 2, "c")

    def ties(closed):
        rig = ORIG.Rig()
        rig.ring(names, pts, "下半身", "skirt", 0.03, (), "下半身", "Skirt", closed=closed)
        return {j.name for j in rig.joints} - {f"J_{n}" for row in names for n in row}
    shut, open_ = ties(True), ties(False)
    assert len(shut) == 8 and len(open_) == 6
    assert shut - open_ == {"J_c03_1_c00_1", "J_c03_2_c00_2"}
