"""Garments made from the body (outfit_shell's cut skin, the sweater's lofted knit) and the parts made of them: sweater,
pants, socks, sneakers and choker, on the girl base (her breasts grown as [body] bust lets a character's be). bpy-free."""
import numpy as np
import pytest

from mkmmd import pixmap as PX
from mkmmd.core import families
from mkmmd.core import folds as FD
from mkmmd.model import assemble as AS
from mkmmd.model import build as BD
from mkmmd.model import lab as LAB
from mkmmd.model import skin as SK
from mkmmd.model import spec as SP
from mkmmd.model.parts import outfit as OU
from mkmmd.model.parts import outfit_geo as G
from mkmmd.model.parts import outfit_legs as LG
from mkmmd.model.parts import outfit_fit as OF
from mkmmd.model.parts import outfit_ink as INK
from mkmmd.model.parts import outfit_rig as ORIG
from mkmmd.model.parts import outfit_shell as SH
from mkmmd.model.parts import sneakers as SN
from mkmmd.model.parts import sweater as SW

WEAR = 'model.parts=["body", "head", "sweater", "pants", "socks", "sneakers", "choker"]'


@pytest.fixture(scope="module")
def dressed(tmp_path_factory):
    """The girl base wearing every garment part: (ctx, {part name: Part}, the body's Fit)."""
    spec = SP.load("base:girl", [WEAR, "body.bust=0.02"])
    ctx = BD.BuildCtx(spec, tmp_path_factory.mktemp("wear"), seed=1)
    parts = {p.name: p for p in BD.run(spec, ctx=ctx)}
    ctx.part = "test"
    return ctx, parts, OU.make_fit(ctx)


@pytest.fixture(scope="module")
def posable(dressed, tmp_path_factory):
    """The dressed girl as one model the lab can pose (mkmmd.model.lab: its bones, grants and weights as in the PMX)."""
    asm = AS.assemble(list(dressed[1].values()), name="girl", scale=0.08)
    return LAB.from_pmx(asm.pmx, tmp_path_factory.mktemp("posable"), 0.08, "girl")


def _turned(model, bone, R):
    """The model's points with the one bone turned by R (its local rotation; its children and helpers follow)."""
    return model.skin(model.V, model.N, model.matrices({model.bones.index(bone): R}))[0]


def _grid(n=6):
    """A unit square in the z = 0 plane, n x n quads split into triangles, facing +z; weights a = x, b = 1 - x."""
    t = np.linspace(0.0, 1.0, n + 1)
    X, Y = np.meshgrid(t, t, indexing="ij")
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    idx = np.arange(V.shape[0]).reshape(n + 1, n + 1)
    tris = []
    for i in range(n):
        for j in range(n):
            a, b, c, d = idx[i, j], idx[i + 1, j], idx[i + 1, j + 1], idx[i, j + 1]
            tris += [(a, b, c), (a, c, d)]
    W = np.stack([V[:, 0], 1.0 - V[:, 0]], 1)
    return SH.Shell(V, np.array(tris), np.tile([0.0, 0.0, 1.0], (len(V), 1)), ["a", "b"], W)


def _area_normals(sh):
    a, b, c = (sh.verts[sh.tris[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    return 0.5 * np.linalg.norm(n, axis=1), n


def test_a_cut_follows_the_level_line_and_keeps_what_the_skin_carries():
    """Clipping keeps exactly the part where the field is >= 0: the cut runs along the level line (new vertices on it,
    interpolated), the kept area is exact, every triangle keeps its winding and the weights stay linear across the cut."""
    sh = _grid()
    f = sh.verts[:, 0] + 0.5 * sh.verts[:, 1] - 0.62               # a slanted line through the cells
    out = sh.clip(f)
    g = out.verts[:, 0] + 0.5 * out.verts[:, 1] - 0.62
    assert g.min() > -1e-12
    on = np.abs(g) < 1e-12
    assert on.sum() >= 7                                           # the cut made vertices on the line
    area, n = _area_normals(out)
    # the region x + y / 2 >= 0.62 of the unit square: 1 - the trapezoid below the line
    assert area.sum() == pytest.approx(1.0 - (0.62 - 0.25), abs=1e-12)
    assert (n[:, 2] > 0).all()
    assert np.allclose(out.W[:, 0], out.verts[:, 0]) and np.allclose(out.W.sum(1), 1.0)


def test_a_band_is_cut_on_both_sides():
    sh = _grid()
    out = sh.band(sh.verts[:, 0], 0.23, 0.71)
    assert out.verts[:, 0].min() == pytest.approx(0.23) and out.verts[:, 0].max() == pytest.approx(0.71)
    assert _area_normals(out)[0].sum() == pytest.approx(0.48)
    assert len(out.loops()) == 1                                   # a strip of the square: one boundary loop


def test_a_rim_closes_an_edge_back_towards_the_skin():
    """A rim adds a strip under the chosen boundary, `rim_depth` along the skin's normal below it, wound like the shell."""
    sh = _grid(4).band(_grid(4).verts[:, 0], 0.0, 0.5)
    loop = sh.loops()[0]
    P = sh.verts + sh.normals * 0.01
    p = sh.patch(P, np.zeros(len(P)), np.zeros(len(P)), rims=[loop], rim_depth=0.004)
    inner = p.v[len(np.unique(sh.tris)):]
    assert len(inner) == len(loop)
    assert np.allclose(inner[:, 2], 0.006)
    assert len(p.f) == len(sh.tris) + len(loop)


def test_a_finer_shell_keeps_the_surface_its_winding_and_what_the_skin_carries():
    """Subdividing splits every triangle in four at the middles of its edges: the same surface, every triangle wound as
    before, one new vertex per edge (neighbours share it: no cracks), weights and fields interpolated."""
    sh = _grid(3)
    sh.fields["x"] = sh.verts[:, 0].copy()
    out = sh.subdivide()
    assert len(out.tris) == 4 * len(sh.tris) and len(out.verts) == len(sh.verts) + len(sh.edges())
    area, n = _area_normals(out)
    assert area.sum() == pytest.approx(1.0) and (n[:, 2] > 0).all()
    assert np.allclose(out.W[:, 0], out.verts[:, 0]) and np.allclose(out.fields["x"], out.verts[:, 0])
    assert len(out.loops()) == 1 and len(out.loops()[0]) == 2 * len(sh.loops()[0])


def test_loose_cloth_that_starts_above_its_skin_keeps_that_skins_radius():
    """outfit_shell.drape: where the skin under the cloth starts lower in front than at the back (a knit hanging from a
    band that dips in front), the cloth's front starts at the front skin's own radius: it neither falls onto the axis
    nor takes the back's radius (which would push the front out like a barrel)."""
    a = (np.arange(144) + 0.5) / 144
    A, Z = np.meshgrid(a, np.linspace(0.0, 0.3, 31))
    back = np.abs(A - 0.5) < 0.25
    keep = back | (Z >= 0.06)                                              # the front's skin only from 6 cm down
    r = np.where(back, 0.15, 0.10)
    R = SH.drape(Z[keep], A[keep], r[keep], np.array([0.0, 0.03, 0.2]), np.zeros(3), taper=0.0)
    assert np.allclose(R, 0.10, atol=0.004)


def _tube(r=0.1, h=0.1, n=40, rows=8, jitter=0.0):
    """A vertical tube (radius r, z 0..h), n vertices round each of rows + 1 rings, wound outwards; fields u (the angle,
    a turn = 1) and z; each vertex `jitter` of the spacing off its ring position round the tube."""
    rng = np.random.default_rng(0)
    a = (np.arange(n)[None, :] + jitter * rng.uniform(-0.5, 0.5, (rows + 1, n))) / n
    z = np.repeat(np.linspace(0.0, h, rows + 1), n)
    V = np.stack([r * np.sin(2 * np.pi * a.ravel()), -r * np.cos(2 * np.pi * a.ravel()), z], 1)
    tris = []
    for i in range(rows):
        for j in range(n):
            p, q = i * n + j, i * n + (j + 1) % n
            tris += [(p, q, q + n), (p, q + n, p + n)]
    N = V * [1.0, 1.0, 0.0] / r
    return SH.Shell(V, np.array(tris), N, ["a"], np.ones((len(V), 1)), {"u": a.ravel() % 1.0, "z": z})


@pytest.mark.parametrize("jitter", [0.0, 0.6])
def test_rib_lines_cross_a_ribbed_piece_every_spacing(jitter):
    """outfit_ink.ribs draws a line across a ribbed piece (a tube here, across = its height) every `spacing` round it: as
    many as fit, evenly, each straight across nearly the whole depth on the outside, wherever the mesh's vertices lie
    (a line placed at a vertex's own value must still cross the piece, not collapse onto the vertex)."""
    sh = _tube(jitter=jitter)
    lines = INK.ribs(sh, sh.verts, "u", 0.02, "z", 0.0, 0.1, np.random.default_rng(3), broken=0.0)
    assert abs(len(lines) - round(2 * np.pi * 0.1 / 0.02)) <= 1
    ang = []
    for pts, nn, _, fl in lines:
        t = np.arctan2(pts[:, 0], -pts[:, 1])
        assert np.ptp(fl["z"]) > 0.7 * 0.1 and np.ptp(np.unwrap(t)) < 0.15          # across, ends at the last crossing
        assert (np.einsum("ij,ij->i", nn, pts * [1.0, 1.0, 0.0]) > 0).all()
        ang.append(np.mean(np.unwrap(t)) % (2 * np.pi))
    gaps = np.diff(np.sort(ang), append=np.min(ang) + 2 * np.pi) * 0.1
    assert 0.4 * 0.02 < gaps.min() and gaps.max() < 1.6 * 0.02


@pytest.mark.parametrize("name, gap", [("sweater", 0.0015), ("pants", 0.0002)])
def test_tight_cloth_stays_off_the_skin_between_its_vertices_too(dressed, name, gap):
    """Cloth must keep its triangles, not only its vertices, off the skin: a bump of the skin between the vertices (a
    knee cap, a hip bone) shows through as skin-coloured spots. (The pants come closest in the crotch, where the nearest
    skin flips between the thighs, and the sweater's knit in the armpit's crease, between her side and her arm.)"""
    parts = dressed[1]
    assert parts[name].info["min_gap"] > gap


def test_the_sweater_leaves_the_shoulders_bare_and_ends_at_the_wrists(dressed):
    _, parts, fit = dressed
    V = np.asarray(parts["sweater"].meshes[0].verts)
    for side, sg in (("L", 1.0), ("R", -1.0)):
        sh, arm, elbow, wrist = (np.asarray(fit.L[f"{n}.{side}"], float) for n in ("shoulder", "arm", "elbow", "wrist"))
        # the top of the shoulder between the neck and the arm joint is bare (up to 5 mm short of the joint: at the joint
        # the band starts round the arm, its top 6 to 7 mm below the joint's height in front of it)
        u = sg * V[:, 0]
        near = (u > sg * 0.5 * (sh[0] + arm[0]) - 0.02) & (u < sg * arm[0] - 0.005) & (np.abs(V[:, 1] - sh[1]) < 0.04)
        assert not (near & (V[:, 2] > arm[2] - 0.01)).any()
        # nothing on the hand: past the wrist along the forearm only the cuff's few millimetres
        ax = (wrist - elbow) / np.linalg.norm(wrist - elbow)
        assert ((V[sg * V[:, 0] > 0.15] - wrist) @ ax).max() < 0.008 * fit.S
    w = parts["sweater"].meshes[0].weights
    assert any(b.endswith("腕") for b in w) and "上半身2" in w


def test_a_sweater_that_swings_hangs_its_lower_part_on_a_ring_of_chains(dressed, tmp_path):
    _, parts, _ = dressed
    assert not any(b.name.startswith("上着") for b in parts["sweater"].bones)      # none unless asked
    spec = SP.load("base:girl", ['model.parts=["body", "sweater"]', "sweater.swing.enabled=true",
                                 "sweater.waistband.offset=0.03"])
    part = next(p for p in BD.run(spec, ctx=BD.BuildCtx(spec, tmp_path, seed=1)) if p.name == "sweater")
    mesh, info = part.meshes[0], part.info["swing"]
    V = np.asarray(mesh.verts)
    hem = [b for b in part.bones if b.name.startswith("上着")]
    assert len(hem) == 36 and hem[0].parent == "下半身" and families.classify(hem[0].name) == "coat"
    share = sum(w for b, w in mesh.weights.items() if b.startswith("上着"))
    torso = np.abs(V[:, 0]) < 0.12                                        # not her sleeves
    assert share[V[:, 2] > info["z_hold"] + 0.002].max() < 1e-6           # the knit keeps its skin's weights above
    assert share[torso & (V[:, 2] < part.info["z_waistband"])].min() > 0.999      # the waistband hangs on the chains


def _hung(mesh, fit):
    """The mesh's points with her arms hung as the skin's weights would carry them: what the arm bones carry turns about
    each shoulder joint until the upper arm points straight down."""
    V = np.asarray(mesh.verts, float)
    arm_w = sum(np.asarray(w, float) for b, w in mesh.weights.items() if OF.is_arm(b))
    P = V.copy()
    for side, sg in (("L", 1.0), ("R", -1.0)):
        j, e = (np.asarray(fit.L[f"{n}.{side}"], float) for n in ("arm", "elbow"))
        phi = -sg * np.arctan2(sg * (e[0] - j[0]), j[2] - e[2])             # brings the elbow under the joint
        on = sg * V[:, 0] > 0.0
        d = V[on] - j
        hung = np.stack([j[0] + d[:, 0] * np.cos(phi) - d[:, 2] * np.sin(phi), V[on, 1],
                         j[2] + d[:, 0] * np.sin(phi) + d[:, 2] * np.cos(phi)], 1)
        P[on] += arm_w[on, None] * (hung - V[on])
    return P


def test_with_her_arms_down_the_band_is_one_level_ring(dressed):
    """The band wraps the top of her body as a real off-shoulder sweater's folded collar does: with her arms hanging down
    it runs round her chest, the outside of each upper arm and her back at one height (within 1 cm), so it never stops
    at a shoulder or rises over one, and round each arm, seen from its side, its front, its back and behind her, no knit
    shows above the band's top (the knit under each arm rose into a fin there while the band's line lay below the
    armpit)."""
    _, parts, fit = dressed
    m, body = parts["sweater"].meshes[0], parts["body"].meshes[0]
    P = _hung(m, fit)
    rib = m.mats.index(SW.MAT_RIB)
    R = P[np.unique([i for f, k in zip(m.faces, m.face_mat) if k == rib for i in f])]
    R = R[R[:, 2] > float(fit.L["bust_front"][2]) - 0.05]                    # the band, not the waistband or cuffs
    tops = [R[(np.abs(R[:, 0]) < 0.02) & (R[:, 1] < 0.0), 2].max(), R[(np.abs(R[:, 0]) < 0.02) & (R[:, 1] > 0.0), 2].max()]
    for side, sg in (("L", 1.0), ("R", -1.0)):
        j = np.asarray(fit.L[f"arm.{side}"], float)
        tops.append(R[(sg * R[:, 0] > abs(j[0]) + 0.02) & (np.abs(R[:, 1] - j[1]) < 0.02), 2].max())
    assert np.ptp(tops) < 0.01, np.round(tops, 4)
    hung = {"sweater": P, "body": _hung(body, fit)}
    for side, sg in (("L", 1.0), ("R", -1.0)):
        j = np.asarray(fit.L[f"arm.{side}"], float)
        at = np.array([sg * abs(j[0]), j[1], j[2] - 0.04])
        for eye in ((sg * 0.6, 0.0), (sg * 0.4, 0.4), (0.0, 0.6), (sg * 0.4, -0.4)):
            m_ = _map({"body": parts["body"], "sweater": parts["sweater"]}, _look_at(at + [*eye, 0.05], at), 400, hung)
            ys, xs = np.nonzero(m_.mask(SW.MAT_KNIT))
            Q = m_.points(xs, ys)
            near = np.linalg.norm(Q[:, :2] - at[:2], axis=1) < 0.06
            assert not near.any() or Q[near, 2].max() < min(tops), (side, eye, Q[near, 2].max(), min(tops))


def test_a_bent_elbow_keeps_the_sleeve_round(posable):
    """Bent 110 degrees, each sleeve keeps its round at the elbow, as a sleeve does (the helper bone there turns half the
    bend): at the joint the outside of the bend stays at least 85 % as far from the elbow as it was at rest (skinned
    between the upper arm and the forearm alone it fell to 56 %, the sleeve flattened into a hinge)."""
    m = posable
    ids = np.unique(m.T[m.tri_mat == m.mat_names.index(SW.MAT_KNIT)])
    for jp in ("左", "右"):
        a, e, w = (m.heads[m.bones.index(f"{jp}{n}")] for n in ("腕", "ひじ", "手首"))
        R = LAB.rot(np.cross(w - e, (0.0, -1.0, 0.0)), 110.0)            # the forearm comes forward
        P = _turned(m, f"{jp}ひじ", R)
        up, fore = LAB.unit(a - e), LAB.unit(R @ (w - e))
        inner, axis = LAB.unit(up + fore), LAB.unit(np.cross(up, fore))

        def reach(Q, way, plane, e=e):
            d = Q[ids] - e
            at = (np.abs(d @ plane) < 0.006) & (np.linalg.norm(d, axis=1) < 0.12)
            return float((d[at] @ way).max())
        rest = reach(m.V, LAB.unit(np.cross(axis, w - e)), LAB.unit(w - e))
        bent = reach(P, -inner, LAB.unit(np.cross(axis, inner)))
        assert bent > 0.85 * rest, (jp, bent, rest)


def test_a_raised_arm_keeps_her_armpit_covered(posable):
    """Raised 90 degrees out to her side, an arm shows none of the skin under it between the sleeve and the body: the
    helper bone at the shoulder turns half the arm's turn, so the cloth there spreads instead of the band and the knit
    parting, and where they still part the lining lies on the skin. Seen from in front, from behind and from her
    side, under 60 pixels of that skin show, a sliver along the band's top edge where the lining starts (3300 did
    without the helper, under 1000 with it and no lining)."""
    m = posable
    names = sorted(("skin", SW.MAT_KNIT, SW.MAT_RIB, SW.MAT_LINING), key=m.mat_names.index)
    keep = [m.mat_names.index(n) for n in names]
    on = np.isin(m.tri_mat, keep)
    for jp, sg in (("左", 1.0), ("右", -1.0)):
        j = m.heads[m.bones.index(f"{jp}腕")]
        P = _turned(m, f"{jp}腕", LAB.rot((0.0, -1.0, 0.0), sg * 90.0))
        geo = {"posed": P, "rest": m.V, "tris": m.T[on], "tri_object": np.zeros(int(on.sum()), np.int32),
               "tri_material": np.searchsorted(keep, m.tri_mat[on]).astype(np.int32),
               "tri_face": np.zeros(int(on.sum()), np.int32), "objects": np.array(["model"]),
               "materials": np.array(names)}
        at = j + np.array([-sg * 0.01, 0.0, -0.07])
        shown = 0
        for eye in ((sg * 0.12, -0.35, -0.12), (sg * 0.12, 0.35, -0.12), (sg * 0.35, 0.0, -0.2)):
            mp = PX.Map.make(geo, {"matrix": _look_at(at + np.array(eye), at).tolist(), "lens": 50.0,
                                   "sensor": [36.0, 24.0], "size": [400, 400]})
            ys, xs = np.nonzero(mp.mask(["skin"]))
            Q, Qr = mp.points(xs, ys), mp.points(xs, ys, rest=True)
            shown += int(((np.linalg.norm(Q - at, axis=1) < 0.06) & (Qr[:, 2] < j[2] - 0.035)
                          & (sg * Qr[:, 0] > abs(j[0]) - 0.04)).sum())
        assert shown < 60, (jp, shown)


def _knit_body(m):
    """Vertex ids of the knit body in the posable model: of the knit's separate pieces (welded where vertices
    coincide), the one nearest her middle."""
    T = m.T[m.tri_mat == m.mat_names.index(SW.MAT_KNIT)]
    ids, inv = np.unique(T, return_inverse=True)
    weld = np.unique(np.round(m.V[ids] / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    E = weld[inv.reshape(-1, 3)]
    lab = np.arange(weld.max() + 1)
    while True:                                             # every triangle's corners take their smallest label
        new = lab.copy()
        np.minimum.at(new, E.ravel(), np.repeat(lab[E].min(1), 3))
        new = new[new]
        if (new == lab).all():
            break
        lab = new
    of = lab[weld]
    return ids[of == min(np.unique(of), key=lambda k: np.abs(m.V[ids[of == k], 0]).mean())]


def test_the_body_s_knit_goes_with_her_arm_on_her_skin(dressed, posable):
    """The knit body's top rings go round her shoulders under the band, and under each arm its side hangs off her.
    Over skin her arms' bones carry over a third of, it lies on her skin (within 9 mm) and goes with it: raised 100
    degrees to her side, the arm leaves it within 12 mm of her skin, under the sleeve's ease. Loose there and carried
    by the shoulder's helper bone, it went up with the arm through the arm's own sleeve."""
    _, _, fit = dressed
    m = posable
    body = _knit_body(m)
    arm = sum(w for b, w in fit.skin.weights.items() if OF.is_arm(b))
    _, _, tri, bary = fit.skin.closest(m.V[body])
    carried = body[np.einsum("qc,qc->q", bary, arm[fit.skin.tris[tri]]) > 0.35]
    skin = m.T[m.tri_mat == m.mat_names.index("skin")]
    for jp, sg in (("左", 1.0), ("右", -1.0)):
        on = carried[sg * m.V[carried, 0] > 0.0]
        rest = np.linalg.norm(SK.closest_on_mesh(m.V[on], m.V, skin)[0] - m.V[on], axis=1)
        P = _turned(m, f"{jp}腕", LAB.rot((0.0, -1.0, 0.0), sg * 100.0))
        up = np.linalg.norm(SK.closest_on_mesh(P[on], P, skin)[0] - P[on], axis=1)
        assert len(on) > 80 and rest.max() < 0.009 and up.max() < 0.012, (jp, len(on), rest.max(), up.max())


def test_the_lining_wears_the_band_under_the_band_and_the_knit_below(dressed):
    """Her skin under the sweater wears the sweater's picture (the lining), so what of her comes through the cloth in a
    pose shows the sweater: down the middle of her chest the band's rib from under the band's top as far down as the
    band's own face reaches (within 1 cm), the knit below."""
    _, parts, fit = dressed
    m, lin = parts["sweater"].meshes

    def front(mesh, mat):
        ids = np.unique([i for f, k in zip(mesh.faces, mesh.face_mat) if k == mesh.mats.index(mat) for i in f])
        P = np.asarray(mesh.verts)[ids]
        return P[(np.abs(P[:, 0]) < 0.02) & (P[:, 1] < 0.0), 2]
    band = front(m, SW.MAT_RIB)
    band = band[band > float(fit.L["bust_front"][2]) - 0.05]               # not the waistband
    rib, knit = front(lin, SW.MAT_RIB), front(lin, SW.MAT_LINING)
    assert rib.min() > knit.max() - 0.001 and abs(rib.min() - band.min()) < 0.01
    assert band.max() - 0.03 < rib.max() < band.max()


def test_the_sleeves_bag_hangs_from_its_chains(posable):
    """Under each sleeve a row of chains along the upper arm and one along the forearm carry the bag of cloth hanging
    under the arm, so it swings where physics moves them: with every chain turned 40 degrees about the arm, the bag's
    bottom moves more than 8 mm (the middle of each row), while the sleeve on top of the arm does not move at all."""
    m = posable
    ids = np.unique(m.T[m.tri_mat == m.mat_names.index(SW.MAT_KNIT)])
    for jp in ("左", "右"):
        a, e, w = (m.heads[m.bones.index(f"{jp}{n}")] for n in ("腕", "ひじ", "手首"))
        roots = {row: [n for n in m.bones if n.startswith(f"{jp}袖下{row}_") and n.endswith("_1")] for row in (1, 2)}
        assert len(roots[1]) >= 3 and len(roots[2]) >= 3, roots
        rots = {m.bones.index(n): LAB.rot(LAB.unit(e - a) if row == 1 else LAB.unit(w - e), 40.0)
                for row, names in roots.items() for n in names}
        moved = np.linalg.norm(m.skin(m.V, m.N, m.matrices(rots))[0] - m.V, axis=1)[ids]
        for p, q in ((a, e), (e, w)):
            along, mid = LAB.unit(q - p), 0.5 * (p + q)
            rel = m.V[ids] - mid
            perp = rel - np.outer(rel @ along, along)
            near = (np.abs(rel @ along) < 0.25 * np.linalg.norm(q - p)) & (np.linalg.norm(perp, axis=1) < 0.08)
            h = perp @ LAB.unit(np.array([0.0, 0.0, 1.0]) - along * along[2])         # up, square to the arm
            bottom, top = near & (h < 0.6 * h[near].min()), near & (h > 0.6 * h[near].max())
            assert np.median(moved[bottom]) > 0.008 and moved[top].max() < 0.0005, (jp, np.median(moved[bottom]),
                                                                                    moved[top].max())


def test_the_sweater_wears_colliders_the_size_of_its_knit_for_its_sleeves_bags(dressed):
    """A sleeve's bag must lie on the knit when an arm comes to her side, not hang in it: her own colliders are her
    skin's, 2 to 3 cm inside the loose knit. So the sweater wears static colliders that hug its knit body (four fifths
    of it within 1 cm of them between the band and the waistband), and the chains under its sleeves have capsules as
    thick as the bag (over 1 cm), each clear of those colliders at rest so that it collides with them (but the chain
    nearest each armpit, which hangs against her side)."""
    _, parts, fit = dressed
    part = parts["sweater"]
    shell = [rb for rb in part.bodies if rb.group == ORIG.WORN]
    m, z0, z1 = part.meshes[0], part.info["z_waistband"] + 0.02, part.info["band_top_z"] - 0.07
    knit = m.mats.index(SW.MAT_KNIT)
    V = np.asarray(m.verts)[np.unique([i for f, k in zip(m.faces, m.face_mat) if k == knit for i in f])]
    body = V[(np.abs(V[:, 0]) < 0.08) & (V[:, 2] > z0) & (V[:, 2] < z1)]
    off = np.abs(ORIG.union_sdf(body, shell))
    assert len(shell) >= 3 and len(body) > 2000 and np.percentile(off, 80) < 0.01, np.percentile(off, [50, 80, 99])
    bags = [rb for rb in part.bodies if "袖下" in rb.name]
    room = np.array([ORIG.union_sdf([rb.location], shell)[0] - rb.size[0] for rb in bags])
    far = np.array(["袖下1_1_" not in rb.name for rb in bags])
    assert max(rb.size[0] for rb in bags) > 0.01 and room[far].min() > -1e-4, (room[far].min(), room[~far])


def test_the_fold_shapes_bunch_the_cloth_out(dressed, posable):
    """Every fold shape the sweater declares (one per joint angle that drives it, in the rig description) bunches its
    knit outward, in ridges standing out of the cloth: each lifts some of it more than 2 mm along the knit's outward
    normal, and none sinks any of it more than 2 mm into the sweater (the back of a bending elbow drawing taut is the
    most it may pull in)."""
    _, parts, _ = dressed
    m = posable
    folds = parts["sweater"].rig["folds"]
    assert len({f["morph"] for f in folds}) == 9 and all(f["morph"] in m.morphs for f in folds)
    for f in {f["morph"] for f in folds}:
        idx, d = m.morphs[f]
        out = np.einsum("ij,ij->i", d, m.N[idx])
        assert out.max() > 0.002 and out.min() > -0.002, (f, out.max(), out.min())


def test_the_elbow_fold_shows_as_the_elbow_bends(dressed, posable):
    """The fold in the crook of each elbow follows its driver: none with the arm straight, raised or not, nearly all of it
    with the elbow bent 100 degrees; and it moves only the sleeve round the elbow (within 9 cm of it)."""
    _, parts, _ = dressed
    m = posable
    folds = [f for f in parts["sweater"].rig["folds"] if f["morph"].startswith(SW.FOLD_NAMES["elbow"][0])]
    dirs = {n: LAB.unit(m.tails[i] - m.heads[i]) for i, n in enumerate(m.bones)}
    for f in folds:
        jp = f["morph"][-1]
        _, e, w = (m.heads[m.bones.index(f"{jp}{n}")] for n in ("腕", "ひじ", "手首"))
        poses = [{}, {f"{jp}腕": LAB.rot((0.0, -1.0, 0.0), (1.0 if jp == "左" else -1.0) * 80.0)},
                 {f"{jp}ひじ": LAB.rot(np.cross(w - e, (0.0, -1.0, 0.0)), 100.0)}]
        got = []
        for p in poses:
            G = m.matrices({m.bones.index(b): R for b, R in p.items()})
            D = {n: G[i][:3, :3][None] for i, n in enumerate(m.bones)}
            got.append(float(FD.weights([f], D, dirs)[f["morph"]][0]))
        assert got[0] == got[1] == 0.0 and got[2] > 0.9, (f["morph"], got)
        idx, d = m.morphs[f["morph"]]
        moved = m.V[idx[np.linalg.norm(d, axis=1) > 0.0002]]
        assert np.linalg.norm(moved - e, axis=1).max() < 0.09


def test_the_sweater_s_cloth_copy_is_held_at_its_bands_and_hangs_free_between(dressed):
    """The knit's cloth copy (mkmmd.model.cloth) is held where the sweater is: under the band on her chest, where the
    body goes in under the waistband and the sleeves into the cuffs; free between (her waist, her elbows), so the cloth
    stage can let it hang and swing; the sleeves held toward their shape more than the body and colliding with nothing
    (a sleeve rides an arm that moves faster than cloth can follow; caught between an arm and her chest it would be
    pushed off), the body colliding. Its goal is the knit's skin weights, the sleeve chains' share given back to the
    arm (the cloth hangs instead of them), every vertex's summing to 1."""
    _, parts, fit = dressed
    info, c = parts["sweater"].info, parts["sweater"].rig["cloth"][0]
    V, P, W = c["points"]["sim"], c["pins"], c["sim_weights"]
    torso = np.abs(V[:, 0]) < 0.10
    chest = torso & (V[:, 1] < -0.05) & (V[:, 2] > info["band_top_z"] - 0.035) & (V[:, 2] < info["band_top_z"])
    waist = torso & (V[:, 2] > info["z_waistband"] + 0.04) & (V[:, 2] < info["band_top_z"] - 0.10)
    hem = torso & (V[:, 2] < V[torso, 2].min() + 0.003)
    assert V[hem, 2].max() < info["z_waistband"]                          # the body's last ring is inside the waistband
    for name, want, held in (("chest", chest, True), ("waist", waist, False), ("into the waistband", hem, True)):
        assert want.sum() > 20 and ((P[want] > 0.9) if held else (P[want] < 0.05)).all(), (name, P[want].min(),
                                                                                            P[want].max())
    for side in ("L", "R"):
        elbow = np.linalg.norm(V - np.asarray(fit.L[f"elbow.{side}"]), axis=1) < 0.05
        dw = np.linalg.norm(V - np.asarray(fit.L[f"wrist.{side}"]), axis=1)
        end = dw < dw.min() + 0.01                                          # the sleeve's last ring, in the cuff
        assert elbow.sum() > 10 and (P[elbow] < 0.05).all()
        assert dw.min() < SW.DEFAULTS["cuff"]["length"] and end.sum() > 10 and (P[end] > 0.9).all(), (side, dw.min())
    sleeves = np.abs(V[:, 0]) > 0.16                                        # her arms, away from her body
    assert np.allclose(c["holds"][sleeves], SW.DEFAULTS["cloth"]["sleeve_hold"]) and (c["holds"][waist] == 0).all()
    assert not c["collides"][sleeves].any() and c["collides"][waist].all()
    assert not [b for b in c["bones"] if "袖下" in b] and np.allclose(W.sum(1), 1.0, atol=1e-5)


def test_the_sweater_s_cloth_copy_lies_on_its_knit_at_any_size_and_starts_clear_of_what_it_collides_with(dressed):
    """The cloth copy's vertices are points of the knit itself, also once the part is scaled (a character's [model]
    height), or the knit bound to it would jump at the first frame; at rest the free cloth stands at least the cloth's
    `distance` off what it collides with (or it pops off the body when the simulation starts), and that collider lies
    inside her skin, set in by `inset`."""
    from scipy.spatial import cKDTree

    from mkmmd.model import part as PT
    _, parts, fit = dressed
    for k in (1.0, 1.07):
        sw = PT.scaled(parts["sweater"], k)
        c, m = sw.rig["cloth"][0], sw.meshes[0]
        knit = np.unique(np.concatenate([f for f, i in zip(m.faces, m.face_mat) if m.mats[i] == SW.MAT_KNIT]))
        d = cKDTree(m.verts[knit]).query(c["points"]["sim"])[0]
        assert d.max() < 1e-6, (k, d.max())
    c = parts["sweater"].rig["cloth"][0]
    collide = OF.Skin(c["points"]["collide"], c["collide_faces"])
    gap = collide.closest(c["points"]["sim"][(c["pins"] < 0.5) & (c["collides"] > 0)])[0]
    assert gap.min() > c["settings"]["distance"], gap.min()
    depth = fit.skin.closest(c["points"]["collide"])[0]
    assert depth.max() < -0.5 * SW.DEFAULTS["cloth"]["inset"], depth.max()


def test_the_band_opens_under_each_arm(dressed):
    """An off-shoulder sweater, not a tube top with arm rings: the band goes over each upper arm and opens in a slit
    under it, so the skin straight under each shoulder joint, 3 cm along the arm, lies below the band's depth, and the
    cloth nearest to it is the knit, not the band."""
    ctx, parts, fit = dressed
    S = fit.S
    sh = SH.Shell.from_part(parts["body"])
    c = SP.merge(SW.DEFAULTS, ctx.spec.get("sweater"))
    depth = SW.band_depth(sh.verts, sh.share(SH.ARM), fit, c)[0]
    m = parts["sweater"].meshes[0]
    V, fm = np.asarray(m.verts), np.asarray(m.face_mat)
    knit = V[np.unique([i for f, k in zip(m.faces, fm) if k == m.mats.index(SW.MAT_KNIT) for i in f])]
    rib = V[np.unique([i for f, k in zip(m.faces, fm) if k == m.mats.index(SW.MAT_RIB) for i in f])]
    s, P = SH.both_sides(sh.verts, fit.L), sh.verts
    for sg in (1.0, -1.0):
        arm = np.asarray(fit.L["arm.L" if sg > 0 else "arm.R"], float)
        under = (sg * P[:, 0] > 0) & (np.abs(s - 0.03 * S) < 0.006) & (P[:, 2] < arm[2] - 0.02 * S) \
            & (np.abs(P[:, 1] - arm[1]) < 0.01)
        assert under.sum() >= 1 and (depth[under] > c["band"]["height"] * S).all(), depth[under]
        for p in P[under]:
            assert np.linalg.norm(knit - p, axis=1).min() < np.linalg.norm(rib - p, axis=1).min(), (sg, p)


def _map(parts, M, size=500, posed=None):
    """The pixel map (mkmmd.pixmap) of the dressed parts seen by a 50 mm camera with the matrix M (4, 4): at rest, or
    with a one-mesh part's points `posed[name]` (n, 3)."""
    P, T, tm, mats = [], [], [], []
    off = 0
    posed = posed or {}
    for name, part in parts.items():
        for mesh in part.meshes:
            if not len(mesh.verts):
                continue
            ids = [mats.index(n) if n in mats else mats.append(n) or len(mats) - 1 for n in mesh.mats]
            for f, k in zip(mesh.faces, mesh.face_mat):
                for j in range(1, len(f) - 1):
                    T.append((f[0] + off, f[j] + off, f[j + 1] + off))
                    tm.append(ids[k])
            P.append(np.asarray(posed.get(name, mesh.verts), float))
            off += len(mesh.verts)
    P = np.concatenate(P)
    geo = {"posed": P, "rest": P, "tris": np.asarray(T), "tri_object": np.zeros(len(T), np.int32),
           "tri_material": np.asarray(tm, np.int32), "tri_face": np.zeros(len(T), np.int32),
           "objects": np.array(["model"]), "materials": np.array(mats)}
    return PX.Map.make(geo, {"matrix": np.asarray(M).tolist(), "lens": 50.0, "sensor": [36.0, 24.0], "size": [size, size]})


def _look_at(eye, at):
    """A camera matrix (4, 4) at `eye` looking at `at`, upright."""
    back = (np.asarray(eye, float) - at) / np.linalg.norm(np.asarray(eye, float) - at)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = right, np.cross(back, right), back, eye
    return M


def _front_map(parts, z, x=0.0, dist=1.2, size=500):
    """The pixel map of the dressed parts at rest from straight in front, at height z."""
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = (1, 0, 0), (0, 0, 1), (0, -1, 0), (x, -dist, z)
    return _map(parts, M, size)


def test_the_band_runs_on_across_the_front_of_each_armpit(dressed):
    """The band is one piece round the top of her body: seen from the front at rest, from her chest over each arm it runs
    on across the armpit's front, with no knit showing through the middle of its depth there (a band that opened across
    the front of the armpit would show the knit through a notch from its top to its bottom edge)."""
    _, parts, fit = dressed
    S = fit.S
    arm = np.asarray(fit.L["arm.L"], float)
    m = _front_map(parts, arm[2] - 0.05 * S)
    band, knit = m.mask([SW.MAT_RIB]), m.mask(SW.MAT_KNIT)
    _, ys, _ = m.cam.project(np.array([[0.0, -0.2, arm[2] + 0.02 * S], [0.0, -0.2, arm[2] - 0.12 * S]]))
    rows = np.arange(int(ys[0]), int(ys[1]) + 1)                           # the collar's heights, not the waistband's
    for sg in (1.0, -1.0):
        xs, _, _ = m.cam.project(np.array([[sg * 0.6 * arm[0], 0.0, arm[2]], [sg * 1.2 * arm[0], 0.0, arm[2]]]))
        shown = 0
        for col in range(int(min(xs)), int(max(xs)) + 1):
            hit = rows[band[rows, col]]
            if len(hit) > 1:
                third = (hit[-1] - hit[0]) // 3
                shown += int(knit[hit[0] + third:hit[-1] - third + 1, col].sum())
        assert shown == 0, (sg, shown)


def _band_rows(ctx, parts, fit):
    """The band's rings (SW.band) as the sweater builds them for this body: (rings, the skin shell with its fields)."""
    sh = SH.Shell.from_part(parts["body"])
    c = SP.merge(SW.DEFAULTS, ctx.spec.get("sweater"))
    share = sh.share(SH.ARM)
    depth, blend, _ = SW.band_depth(sh.verts, share, fit, c)
    sh.fields.update(band=depth, blend=blend)
    z_wb = parts["sweater"].info["z_waistband"]
    near = (np.abs(sh.verts[:, 2] - z_wb) < 0.03 * fit.S) & (share < 0.3) & (sh.share(SH.LEG) < 0.3)
    centre_y = float(0.5 * (sh.verts[near, 1].min() + sh.verts[near, 1].max()))
    return SW.band(fit, sh, c, centre_y)[0], sh


def test_the_band_is_one_smooth_ribbed_roll(dressed):
    """The band is knitted as one even piece: round every row of its face its columns (four to a rib) stay evenly
    spaced, never bunched into a pleat or pulled apart into a tear (where it turns from her body onto an arm the columns
    collapsed to a point and gaped 4 cm), down her front and back each column runs straight down it (a skewed column
    tents the face into a ridge), and all of its face faces away from her (offset 1 cm out of the tight crease where her
    arm meets her back, it folded over itself)."""
    ctx, parts, fit = dressed
    rings, _ = _band_rows(ctx, parts, fit)
    face = rings[SW.face_rows("band", rings)]
    gaps = np.linalg.norm(np.roll(face, -1, 1) - face, axis=2)
    med = np.median(gaps, axis=1, keepdims=True)
    assert gaps.min() > 0.3 * med.min() and gaps.max() < 3.0 * med.max(), (gaps.min(), gaps.max(), med.ravel())
    for back in (False, True):
        col = int(np.argmin(np.abs(face[0, :, 0]) + 10.0 * ((face[0, :, 1] > 0.0) != back)))
        assert np.ptp(face[:, col, 0]) < 0.0015, (back, face[:, col, 0])
    P, T = face.reshape(-1, 3), SW.grid_tris(*face.shape[:2])
    c = P[T].mean(1)
    n, out = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), c - fit.skin.closest(c)[1]
    facing = np.einsum("ij,ij->i", n, out) / (np.linalg.norm(n, axis=1) * np.linalg.norm(out, axis=1))
    facing *= np.sign(np.median(facing))                                     # whichever way the rings wind
    assert facing.min() > 0.0, facing.min()


def test_no_knit_shows_above_the_band(dressed):
    """Her shoulders are bare above the band: no knit lies above the band's top line (a sleeve's top poking out over
    the band, as tabs at the shoulders), and where the band covers the knit, the knit is behind it."""
    ctx, parts, fit = dressed
    rings, sh = _band_rows(ctx, parts, fit)
    K = _knit(parts["sweater"])
    _, tri, bary, _ = SK.closest_on_mesh(K, sh.verts, sh.tris)
    depth = (sh.fields["band"][sh.tris[tri]] * bary).sum(1)
    assert depth.min() > -0.002 * fit.S, depth.min()
    face = rings[SW.face_rows("band", rings)].reshape(-1, 3)
    covered = depth < SP.merge(SW.DEFAULTS, ctx.spec.get("sweater"))["band"]["height"] * fit.S - 0.005
    d_knit = fit.skin.closest(K[covered])[0]
    near = np.argmin(((K[covered][:, None, :] - face[None, :, :]) ** 2).sum(-1), axis=1)
    assert covered.sum() > 100 and (d_knit < fit.skin.closest(face[near])[0]).all()


def test_the_band_stays_with_her_body_when_her_arms_move(dressed):
    """Round her chest and her back the band carries none of what her shoulders and arms take of the skin under it,
    so it stays where her body is when an arm moves (with the girdle's share it bulged and pulled in pleats over her
    back in a pose with the arms forward)."""
    _, parts, fit = dressed
    m = parts["sweater"].meshes[0]
    V, fm = np.asarray(m.verts), np.asarray(m.face_mat)
    rib = np.unique([i for f, k in zip(m.faces, fm) if k == m.mats.index(SW.MAT_RIB) for i in f])
    x_arm = abs(float(fit.L["arm.L"][0]))
    band = rib[(V[rib, 2] > float(fit.L["bust_front"][2]) - 0.05) & (np.abs(V[rib, 0]) < x_arm - 0.05 * fit.S)]
    girdle = sum(np.asarray(w, float) for b, w in m.weights.items()
                 if b[:1] in ("左", "右") and b[1:] in ("肩", "腕", "腕捩", "ひじ", "手捩", "手首"))
    assert len(band) > 100 and girdle[band].max() < 0.05, girdle[band].max()


def _knit(part):
    """The sweater's knit vertices (n, 3)."""
    m = part.meshes[0]
    k = m.mats.index(SW.MAT_KNIT)
    return np.asarray(m.verts)[np.unique([i for f, fm in zip(m.faces, m.face_mat) if fm == k for i in f])]


def test_no_skin_shows_where_the_sleeves_meet_her_sides(dressed):
    """The sleeves meet the body's knit under each arm as a sweater's do, with no skin showing between them: seen from
    the front and from the back at rest, from the band's bottom to 6 cm below it, from 3 cm in from the shoulder joint
    to 5 cm out past it, nothing of her skin shows (a sleeve starting too far out, or a body stopping short of the
    armpit, leaves a hole there)."""
    _, parts, fit = dressed
    S = fit.S
    arm = np.asarray(fit.L["arm.L"], float)
    top = arm[2] - 0.022 * S - 0.05 * S                                       # the band's bottom at the joint
    for back in (False, True):
        m = _front_map(parts, arm[2] - 0.05 * S)
        if back:                                                                # the same camera turned round
            M = np.eye(4)
            M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = (-1, 0, 0), (0, 0, 1), (0, 1, 0), (0.0, 1.2, arm[2] - 0.05 * S)
            m = _map(parts, M)
        skin = m.mask(["skin"])
        for sg in (1.0, -1.0):
            corners = np.array([[sg * (abs(arm[0]) - 0.03 * S), 0.0, top], [sg * (abs(arm[0]) + 0.05 * S), 0.0, top - 0.06 * S]])
            xs, ys, _ = m.cam.project(corners)
            win = skin[int(min(ys)):int(max(ys)) + 1, int(min(xs)):int(max(xs)) + 1]
            assert win.size > 400 and win.sum() == 0, (back, sg, int(win.sum()))


def test_the_knit_spans_the_cleavage(dressed):
    """Over her breasts the knit goes straight across from one to the other, as a sweater does, instead of dipping into
    the cleavage: at the height of the bust its middle is no more than 1.5 mm behind the most forward knit beside it."""
    _, parts, fit = dressed
    K = _knit(parts["sweater"])
    z = float(fit.L["bust_front"][2])
    row = np.abs(K[:, 2] - z) < 0.01
    middle = row & (np.abs(K[:, 0]) < 0.004)
    beside = row & (np.abs(K[:, 0]) > 0.02) & (np.abs(K[:, 0]) < 0.06)
    assert middle.sum() >= 2 and beside.sum() >= 4
    assert K[middle, 1].min() - K[beside, 1].min() < 0.0015, (K[middle, 1].min(), K[beside, 1].min())


def _painted(part, tex_dir, material):
    """(points (n, 3), their colours (n, 3) 0..1) of a material's face corners, read from its texture at their UVs
    (v up: v 1 is the picture's top row)."""
    from PIL import Image
    m = part.meshes[0]
    mat = next(x for x in part.materials if x.name == material)
    img = np.asarray(Image.open(tex_dir / mat.texture).convert("RGB"), float) / 255.0
    of_corner = np.repeat(np.asarray(m.face_mat), [len(f) for f in m.faces]) == m.mats.index(material)
    uv = np.asarray(m.uv)[of_corner]
    x = np.floor((uv[:, 0] % 1.0) * img.shape[1]).astype(int) % img.shape[1]
    y = np.clip(np.floor((1.0 - uv[:, 1]) * img.shape[0]).astype(int), 0, img.shape[0] - 1)
    return np.asarray(m.verts)[np.concatenate([np.asarray(f) for f in m.faces])[of_corner]], img[y, x]


def test_the_sweater_worn_as_a_dress_is_coloured_down_its_length_and_trimmed_with_lace(tmp_path):
    """With its waistband on her thighs the sweater is a dress. A gradient colours the knit from the band down to the
    hem and along each sleeve to its cuff; the band takes a colour of its own and a dark line along its lower edge, the
    hem keeps the rib's; a frill of lace hangs under the hem."""
    spec = SP.load("base:girl", ['model.parts=["body", "sweater"]', "sweater.waistband.above_hip=-0.11",
                                 "sweater.lace.enabled=true", 'colors.sweater.knit=[[0.0, "#ffe000"], [1.0, "#2020ff"]]',
                                 'colors.sweater.rib="#20c040"', 'colors.sweater.band="#ff2020"',
                                 'colors.sweater.line="#101010"'])
    ctx = BD.BuildCtx(spec, tmp_path, seed=1)
    part = next(p for p in BD.run(spec, ctx=ctx) if p.name == "sweater")
    hip = float(ctx.land["leg.L"][2])
    P, C = _painted(part, tmp_path, SW.MAT_KNIT)
    body = np.abs(P[:, 0]) < 0.05
    top, low = body & (P[:, 2] > P[body, 2].max() - 0.06), body & (P[:, 2] < hip - 0.05)
    assert top.sum() > 50 and low.sum() > 50                              # the knit goes on below her hips
    assert C[top].mean(0)[0] > 0.7 and C[top].mean(0)[2] < 0.35           # yellow under the band
    assert C[low].mean(0)[2] > 0.7 and C[low].mean(0)[0] < 0.4            # blue by the hem
    cuffs = np.abs(P[:, 0]) > 0.8 * np.abs(P[:, 0]).max()
    assert C[cuffs].mean(0)[2] > 0.6 > C[cuffs].mean(0)[0]                # and blue where a sleeve ends
    R, RC = _painted(part, tmp_path, SW.MAT_RIB)
    band, hem = (R[:, 2] > hip + 0.2) & (np.abs(R[:, 0]) < 0.08), R[:, 2] < hip - 0.05
    lined = RC[band].max(1) < 0.2
    assert lined.any() and not (RC[hem].max(1) < 0.2).any()                 # the dark line is the band's alone
    assert RC[band][~lined].mean(0)[0] > 0.7 > RC[band][~lined].mean(0)[1]  # the band red
    assert RC[hem].mean(0)[1] > 0.5 > RC[hem].mean(0)[0]                    # the hem the rib's green
    L, _ = _painted(part, tmp_path, SW.MAT_LACE)
    assert 0.015 < R[hem][:, 2].min() - L[:, 2].min() < 0.04 and L[:, 2].max() < hip


def test_cloth_pictures_take_gradients_and_bands_of_colour():
    from mkmmd.model.parts import outfit_wear as WR
    ramp = WR.gradient([[1.0, "#0000ff"], [0.0, "#ff0000"]])
    assert WR.gradient("#ff0000") is None and np.allclose(WR.at(ramp, [0.0, 0.5, 1.0]), [[1, 0, 0], [0.5, 0, 0.5], [0, 0, 1]])
    with pytest.raises(ValueError, match="two stops"):
        WR.gradient([[0.0, "#ff0000"]])
    knit = WR.knit_ramp(ramp, 3, size=64).astype(float)
    assert knit.shape == (192, 64, 4) and knit[-1, :, 0].mean() > 200 > 60 > knit[0, :, 0].mean()   # v 0: the bottom row
    ribs = WR.rib_bands([(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], lines=[(0.10, 0.15, (0.0, 0.0, 1.0))], rows=40).astype(float)
    assert ribs.shape == (80, 256, 4) and ribs[60, :, 0].mean() > 200 and ribs[20, :, 1].mean() > 200   # band 0 at v 0
    assert ribs[int(80 * (1.0 - 0.125)), :, 2].mean() > 200                                           # the line in band 0
    v = WR.band_v(np.array([-0.3, 0.2, 1.4]), 1, 3)
    assert (np.diff(v) > 0).all() and 1 / 3 < v.min() and v.max() < 2 / 3
    lace = WR.lace((1.0, 1.0, 1.0)).astype(float)
    assert lace.shape == (256, 256, 4) and lace[:100, :, :3].mean() > lace[200:, :, :3].mean() > 200   # a hem drawn darker


def _breast_fronts(parts, fit):
    """The most forward point of her skin on each side within 3 cm of the bust_front landmark's height."""
    sh = SH.Shell.from_part(parts["body"])
    K, zb, arm = sh.verts, float(fit.L["bust_front"][2]), sh.share(SH.ARM)
    out = []
    for sg in (1.0, -1.0):
        near = (arm < 0.3) & (np.abs(K[:, 2] - zb) < 0.03 * fit.S) & (sg * K[:, 0] > 0.01 * fit.S)
        out.append(K[near][np.argmin(K[near][:, 1])])
    return out


def test_the_knit_lies_on_the_breasts_and_follows_her_waist_in_loosely(dressed):
    """The loose knit shows her figure as the drawing does: over the front of her breasts it lies close (within 8 mm),
    and below them it follows her in towards the waist, loosely, instead of falling straight like a barrel: at her waist
    its sides stand 6 to 16 mm off her skin, its front 6 to 30 mm, and seen from the front it is at most a fifth wider
    than she is there."""
    _, parts, fit = dressed
    S = fit.S
    K = _knit(parts["sweater"])
    d = fit.skin.closest(K)[0]
    fronts = _breast_fronts(parts, fit)
    for f in fronts:
        on = np.linalg.norm(K - f, axis=1) < 0.015 * S
        assert on.sum() >= 3 and np.median(d[on]) < 0.008, np.median(d[on])
    z_front = min(float(f[2]) for f in fronts)
    z_w = 0.5 * (z_front - 0.07 * S + parts["sweater"].info["z_waistband"])    # her waist, under the breasts
    at = np.abs(K[:, 2] - z_w) < 0.01
    az = SH.azimuth(K, (0.0, float(np.mean(K[at, 1]))))
    for a0, lo, hi in ((0.0, 0.006, 0.03), (0.25, 0.006, 0.016), (0.75, 0.006, 0.016)):   # front, her left, her right
        sel = at & (np.abs((az - a0 + 0.5) % 1.0 - 0.5) < 0.04)
        assert lo < np.median(d[sel]) < hi, (a0, np.median(d[sel]))
    B = np.asarray(parts["body"].meshes[0].verts)
    waist = (np.abs(B[:, 2] - z_w) < 0.01) & (np.abs(B[:, 0]) < 0.2)       # her trunk there, not her hands
    assert np.ptp(K[at & (np.abs(K[:, 0]) < 0.2), 0]) < 1.2 * np.ptp(B[waist, 0])


def test_the_knit_curves_in_under_the_breasts_before_it_hangs(dressed):
    """Straight under each breast's fullest point the knit's front comes in towards her ribs faster just under the bust
    (1 to 5 cm below it) than lower down (9 to 13 cm, where it hangs at her waist's ease), at least 1.3 times as fast: it
    curves in under her breasts, then hangs. Falling straight from the bust (as fast as lower down, or slower) it made
    one flat panel down to the waistband that read as a hard V."""
    _, parts, fit = dressed
    S = fit.S
    K = _knit(parts["sweater"])
    for f in _breast_fronts(parts, fit):
        col = np.abs(K[:, 0] - f[0]) < 0.008 * S
        y = [K[col & (np.abs(K[:, 2] - (f[2] - b * S)) < 0.004 * S), 1].min() for b in (0.01, 0.05, 0.09, 0.13)]
        under, lower = (y[1] - y[0]) / (0.04 * S), (y[3] - y[2]) / (0.04 * S)
        assert f[2] - 0.13 * S > parts["sweater"].info["z_waistband"] + 0.05 * S   # lower down is above the blouse
        assert under > 0.1 and under > 1.3 * lower, (under, lower)


@pytest.mark.parametrize("name", ["pants", "socks"])
def test_drawn_lines_lie_just_outside_what_they_are_drawn_on(dressed, name):
    """Every pen stroke of a garment lies a fraction of a millimetre outside its cloth: never inside it, where it cannot
    be seen, never floating off it. (A stroke's edge may dip into a tight crease: a few vertices.)"""
    _, parts, _ = dressed
    m = parts[name].meshes[0]
    ink = m.mats.index(next(n for n in m.mats if n.endswith("線")))
    V = np.asarray(m.verts)
    fm = np.asarray(m.face_mat)
    cloth = OF.Skin(V, [tuple(f) for f, k in zip(m.faces, fm) if k != ink])
    iv = np.unique([i for f, k in zip(m.faces, fm) if k == ink for i in f])
    near = cloth.closest(V[iv])[0]
    assert len(iv) > 50 and parts[name].info["lines"] > 5
    assert (near <= 0.0).mean() < 0.03 and np.percentile(near, 95) < 0.0012


def test_pants_run_from_the_waist_into_the_socks(dressed):
    _, parts, fit = dressed
    P = np.asarray(parts["pants"].meshes[0].verts)
    S = np.asarray(parts["socks"].meshes[0].verts)
    hip, ankle = float(fit.L["leg.L"][2]), float(fit.L["ankle.L"][2])
    assert P[:, 2].max() == pytest.approx(hip + 0.080 * fit.S, abs=0.003)
    assert P[:, 2].min() < S[:, 2].max() - 0.015                     # tucked in: the sock's cuff is over the hem
    assert S[:, 2].min() < ankle - 0.05                               # the socks go down over the feet


def test_socks_stand_over_the_tucked_pants(dressed):
    """Where a sock covers the pants it stands further off the skin than they do, so the pants never show through."""
    _, parts, fit = dressed
    pants = parts["pants"].meshes[0]
    socks = parts["socks"].meshes[0]
    Vp, Vs = np.asarray(pants.verts), np.asarray(socks.verts)
    lo = float(Vp[:, 2].min())
    sel = (Vs[:, 2] > lo + 0.005) & (Vs[:, 2] < float(Vs[:, 2].max()) - 0.01)
    ds = fit.skin.closest(Vs[sel])[0]
    dp = fit.skin.closest(Vp[Vp[:, 2] < float(Vs[:, 2].max()) - 0.01])[0]
    assert ds.min() > dp.max()


def test_the_sneakers_face_sits_on_the_foot(dressed):
    """The painted face is in the upper's grid coordinates: u = 0.5 at the toe, v = 0 at the welt; the toe cap is the
    cap colour there, the stripes run along both sides, the laces cross the front higher up; the edges are drawn in ink
    as in the design: the toe cap's and the foxing's, and each lace a light bar between two ink lines."""
    parts = dressed[1]
    m = parts["sneakers"].meshes[0]
    V = np.asarray(m.verts)
    corners = np.array([i for f in m.faces for i in f])
    fm = np.repeat(np.asarray(m.face_mat), [len(f) for f in m.faces])
    up = fm == 0
    left = V[corners, 0] > 0
    toe = np.argmin(np.where(up & left, V[corners, 1], np.inf))
    assert m.uv[toe][0] == pytest.approx(0.5, abs=0.03)
    c = SP.merge(SN.DEFAULTS, None)
    col = {k: np.asarray(v, float) for k, v in {"upper": (0.9, 0.85, 0.9), "cap": (1.0, 1.0, 0.9), "sole": (1, 1, 1),
                                                "lace": (0.95, 0.95, 0.95), "speckle": (0.6, 0.6, 0.6),
                                                "stripe_front": (0.0, 0.0, 1.0), "stripe_back": (1.0, 0.0, 0.0),
                                                "tread": (0.5, 0.5, 0.5), "ink": (0.1, 0.0, 0.1)}.items()}
    c["speckles"]["count"] = 0
    img = SN.face_texture(col, c, size=(720, 200)).astype(float) / 255.0

    def at(deg, v):
        return img[int((1.0 - v) * 199), int((deg / 360.0 + 0.5) * 719), :3]
    assert np.allclose(at(0.0, 0.1), col["cap"], atol=0.01)
    for sgn in (1, -1):                                              # both sides, low at the front, up the heel
        assert np.allclose(at(sgn * 70.0, 0.21), col["stripe_front"] * 0.85 + col["stripe_back"] * 0.15, atol=0.15)
        assert at(sgn * 170.0, 0.84)[0] > 0.8
        assert np.allclose(at(sgn * 120.0, c["foxing"]), col["ink"], atol=0.02)       # the foxing's edge
    assert np.allclose(at(0.0, 0.5 + 0.42 / 8), col["lace"], atol=0.01)
    assert np.allclose(at(0.0, c["cap"]["v"]), col["ink"], atol=0.02)                 # the toe cap's edge
    toe_col = img[:, 360, :3]
    lace, ink = (np.all(np.abs(toe_col - col[k]) < 0.02, 1) for k in ("lace", "ink"))
    rows = np.flatnonzero(lace)
    assert len(rows) >= int(c["laces"]["count"])
    assert all(ink[r - 2:r].any() and ink[r + 1:r + 3].any() for r in rows)


def _left_canvas(fit, cfg, under, grids=None):
    """The left shoe's canvas (upper and collar) built by sneakers() with `cfg` and the garments `under` it."""
    soup = G.Soup("t", ["a", "b"])
    info = SN.sneakers(fit, cfg, soup, under, grids)
    m = soup.mesh()
    V = np.asarray(m.verts)
    used = np.unique([i for f, k in zip(m.faces, m.face_mat) if k == 0 for i in f])
    return V[used[V[used, 0] > 0]], info


def test_the_sneakers_stand_over_the_socks_under_them(dressed):
    """The canvas stands over the sock under it, measured as the skin measures (its height over the skin less the
    sock's at the sock's nearest point): the sock's own offset and smoothing stand it further off the toes than the
    skin, and a canvas that cleared only the skin let the sock through its toe box."""
    ctx, parts, fit = dressed
    under = SN.garments_under(ctx)
    F = LG.Foot(fit, "L")
    srf = SN._under(under, F, 0.5)
    bare, _ = _left_canvas(fit, None, None)
    assert SN._over(F, srf, bare)[0].min() < 0.0                    # the case: the sock comes through a bare canvas
    worn, _ = _left_canvas(fit, None, under)
    assert SN._over(F, srf, worn)[0].min() > 0.0                    # over the sock everywhere


def test_slouched_socks_stand_off_the_leg_in_soft_rings(dressed):
    """[socks] slouch stands the knit above `rise` further off the leg in `folds` rings, up to `amp` and back to the
    plain sock between them; the foot and the ankle, inside a shoe, stay as they were."""
    from mkmmd.model.parts import socks as SO
    _, parts, fit = dressed
    S, amp = fit.S, 0.004

    def sock(cfg):
        soup = G.Soup("t", ["a", "b"])
        SO.socks(fit, parts["body"], dict(cfg, ink={"enabled": False}), soup)
        return np.asarray(soup.mesh().verts)
    plain, slouched = sock({}), sock({"slouch": {"amp": amp, "folds": 2.0}})
    assert plain.shape == slouched.shape
    z_ank = float(fit.L["ankle.L"][2])
    d = fit.skin.closest(slouched)[0] - fit.skin.closest(plain)[0]
    low = plain[:, 2] < z_ank + SO.DEFAULTS["rise"] * S
    assert np.abs(d[low]).max() < 0.0005
    up = plain[:, 2] > z_ank + SO.DEFAULTS["rise"] * S + 0.02 * S
    assert d[up].max() > 0.7 * amp * S and d[up].min() < 0.3 * amp * S

def test_a_sneaker_on_a_last_has_a_round_toe_box_and_a_straight_padded_heel(dressed):
    """With `[sneakers] last` the toe box stands about `h` over the foot's floor just behind the toe tip, where the
    canvas offset from the skin follows the toes down; behind, the shaft runs straight from the welt up to the collar
    over the hollow above the heel, as a padded counter does (hugging the leg it read as a rain boot); the canvas keeps
    its distance from the skin."""
    _, _, fit = dressed
    F = LG.Foot(fit, "L")
    S = fit.S
    h = SN.DEFAULTS["last"]["h"]

    def toe_top(V):
        return float(V[(V[:, 1] > F.y_tip + 0.03 * S) & (V[:, 1] < F.y_tip + 0.045 * S), 2].max())
    plain, _ = _left_canvas(fit, None, None)
    grids = {}
    last, info = _left_canvas(fit, {"last": {"enabled": True}}, None, grids)
    assert toe_top(plain) < F.floor + 0.8 * h * S
    assert toe_top(last) > F.floor + 0.9 * h * S
    sh = SP.merge(SP.merge(LG.DEFAULTS["shoe"], SN.SHOE), None)
    assert info["min_dist"] > 0.8 * sh["min_gap"] * S
    heel = grids["L"][1][0]                                          # the column at the heel (u = 0), welt to collar
    r = np.linalg.norm(heel[:, :2] - F.c_a, axis=1)
    chord = r[0] + (r[-1] - r[0]) * (heel[:, 2] - heel[0, 2]) / (heel[-1, 2] - heel[0, 2])
    assert (chord - r).max() < 0.0015


def test_a_face_painted_from_the_shape_draws_the_cap_on_one_curve_and_a_stripe_each_side(dressed):
    """[sneakers] paint: every texel takes its colour from its point on the shoe, so the toe cap's back edge lies on one
    ellipse in the shoe's side view (drawn in the grid's coordinates it waved with the rows), and the stripe runs along
    both sides alike."""
    _, _, fit = dressed
    grids = {}
    _left_canvas(fit, {"last": {"enabled": True}}, None, grids)
    F, P, N, uu, z_w, z_cap = grids["L"]
    rgb = {"upper": (0, 1, 0), "cap": (1, 0, 0), "lace": (0, 0, 1), "stripe_front": (1, 1, 0), "stripe_back": (1, 1, 0),
           "panel": (0, 1, 1), "dot": (0, 1, 1), "ink": (0, 0, 0)}
    col = {k: np.asarray(v, float) for k, v in rgb.items()}
    pc = SP.merge(SN.DEFAULTS["paint"], None)
    size = (1024, 256)
    img = SN.paint_face(col, pc, F, P, N, uu, z_w, z_cap, size)[..., :3].astype(float) / 255.0
    X = SN.texel_points(P, uu, size)
    xs, zr, length, height, lat, _ = SN._side_view(F, P, X, z_w)
    e = (xs / (pc["cap"][0] * length)) ** 2 + (zr / (pc["cap"][1] * height)) ** 2 - 1.0
    is_cap = np.all(np.abs(img - col["cap"]) < 0.01, -1)
    assert is_cap[e < -0.08].all() and not is_cap[e > 0.08].any()
    stripe = np.all(np.abs(img - col["stripe_front"]) < 0.01, -1)
    side = (X[..., :2] - F.c_a) @ lat
    outer, inner = int((stripe & (side > 0)).sum()), int((stripe & (side < 0)).sum())
    assert outer > 0 and 0.7 < inner / outer < 1.4
    assert np.ptp(zr[stripe & (side > 0)]) == pytest.approx(np.ptp(zr[stripe & (side < 0)]), rel=0.1)


def test_shade_keys_keep_pale_cloth_pale_in_its_shade(tmp_path):
    """`[sweater] shade`, `[socks] shade` and `[sneakers] shade` set the toon shade of the knit, the sock and the shoe's
    upper: at 1 their shaded side is their own colour (the studio's light left a light knit in shade a full step darker
    and more purple), while what is left at its default (the sweater's ribs) keeps its shade."""
    from PIL import Image
    spec = SP.load("base:girl", ['model.parts=["body", "sweater", "socks", "sneakers"]', "body.bust=0.02",
                                 "sweater.shade.knit=[1.0, 1.0, 1.0]", "socks.shade=[1.0, 1.0, 1.0]",
                                 "sneakers.shade.upper=[1.0, 1.0, 1.0]"])
    ctx = BD.BuildCtx(spec, tmp_path, seed=1)
    parts = {p.name: p for p in BD.run(spec, ctx=ctx)}

    def darkest(part, mat):
        m = next(m for m in parts[part].materials if m.name == mat)
        return int(np.asarray(Image.open(next(tmp_path.rglob(m.toon))).convert("RGB")).min())
    assert darkest("sweater", SW.MAT_KNIT) >= 250
    assert darkest("socks", "靴下") >= 250
    assert darkest("sneakers", SN.MAT_UPPER) >= 250
    assert darkest("sweater", "セーターリブ") < 230


def test_the_choker_rings_the_neck_with_its_flower_in_front(dressed):
    _, parts, fit = dressed
    ch = parts["choker"]
    V = np.asarray(ch.meshes[0].verts)
    neck, head = float(fit.L["neck"][2]), float(fit.L["head"][2])
    assert neck < V[:, 2].min() and V[:, 2].max() < head
    flower = np.asarray(ch.info["flower"])
    assert flower[1] < float(fit.L["neck"][1]) - 0.02 and flower[0] > 0.0      # at the throat, towards her left
    assert ch.info["min_gap"] > 0.0
