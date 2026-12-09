"""Head part invariants (bpy-free): the part is well formed, the eyes close like 2D anime (lid sheets and strips, the skin
does not move), morphs stay in their region and are symmetric, the iris layers stay behind the skin for every gaze, normals
point outward. Builds the head against a stand-in body part (neck ring and head landmark)."""
import numpy as np
import pytest

from mkmmd.model import build, part as P, spec
from mkmmd.model.parts import head_decal as DC, head_lid as HL

REQUIRED = ["まばたき", "笑い", "ウィンク", "ウィンク右", "ウィンク２", "ｳｨﾝｸ２右", "はぅ", "なごみ", "びっくり", "じと目", "瞳小",
            "あ", "い", "う", "え", "お", "ω", "口角上げ", "口角下げ", "真面目", "困る", "怒り", "にこり", "上", "下", "照れ"]
LIDS = ["まばたき", "ウィンク", "ウィンク右", "ウィンク２", "ｳｨﾝｸ２右", "笑い", "はぅ", "なごみ", "じと目", "びっくり"]
SHEET = (HL.SHEET["rows"] + 1) * HL.SHEET["nu"]                 # vertices per lid sheet; order: upper L, lower L, upper R, lower R
NOSE_TIP = (0.0, -0.1170, 1.2330)                               # model space: the spec's [proportions.face] nose_tip [y, z]


def build_head(tmp, head_cfg=None):
    sp = spec.from_dict({"model": {"name": "t", "parts": ["head"]},
                         "colors": {"skin": {"base": "#f1e7d6"}, "eyes": {}, "mouth": {}},
                         "proportions": {"head": {}, "face": {"nose_tip": list(NOSE_TIP[1:])}, "hair_guides": {}},
                         **({"head": head_cfg} if head_cfg else {})})
    ctx = build.BuildCtx(sp, tmp, seed=1)
    ctx.part = "body"
    ctx.parts["body"] = P.Part("body", info=dict(neck_top=dict(z=1.159, center=(0.0, 0.0057), rx=0.0229, ry=0.0303),
                                                 skin=dict(base="#f1e7d6", toon="body_skin_toon.png")))
    ctx.land.update(head=np.array([0.0, -0.0045, 1.2041]), neck=np.array([0.0, 0.002, 1.1563]))
    ctx.part = "head"
    from mkmmd.model.parts import head as H
    part = H.build(ctx)
    P.check(part)
    return part


@pytest.fixture(scope="module")
def head(tmp_path_factory):
    return build_head(tmp_path_factory.mktemp("tex"))


def test_the_smirk_is_lopsided_and_only_there_when_asked(head, tmp_path):
    """[head.mouth] smirk adds にやり２, a grin whose left corner (her left, +x) rises well above its right one; a head
    that does not ask has no such morph."""
    assert "にやり２" not in {m.name for m in head.morphs}
    part = build_head(tmp_path, {"mouth": {"smirk": 0.6}})
    assert "にやり２" in {m.name for m in part.morphs}
    face = mesh(part, "face")
    d, V = face.morphs["にやり２"], np.asarray(face.verts)
    side = np.abs(V[:, 0]) > 0.012                                  # out by the corners, past the lips' middle
    up_l, up_r = d[side & (V[:, 0] > 0), 2].max(), d[side & (V[:, 0] < 0), 2].max()
    assert up_l > 2.0 * up_r > 0.0


def test_the_smirk_opens_to_sharp_corners(tmp_path):
    """にやり２ is a sharp grin, not a rounded one: on each side the opening narrows to a point at the corner, so 85 % of
    the way out (along the closed mouth line) it is under a quarter as tall as in the middle."""
    part = build_head(tmp_path, {"mouth": {"smirk": 0.6}})
    face, m = mesh(part, "face"), part.info["mouth"]
    V, d = np.asarray(face.verts), face.morphs["にやり２"]

    def opening(x):                                                  # the moved slit lines' heights at rest-x `x`
        z = []
        for ids in (np.asarray(m["slit_upper"]), np.asarray(m["slit_lower"])):
            o = np.argsort(V[ids, 0])
            z.append(np.interp(x, V[ids, 0][o], (V[ids, 2] + d[ids, 2])[o]))
        return z[0] - z[1]
    middle = opening(0.0)
    assert middle > 0.01
    for sg in (1.0, -1.0):
        assert 0.0 < opening(sg * 0.85 * m["half_width"]) < 0.25 * middle, sg


def test_the_smirk_bares_the_teeth_from_the_lip_down(tmp_path):
    """In にやり２ the upper lip rises off the teeth: their roots ride the lip's edge (no dark gap opens between the lip and
    the teeth: each root ends up at most a millimetre under the risen lip's lower edge, never below it), their tips rise
    part of the way, so the bared teeth stand taller under the lip, but the tips follow the lip at least a third of the
    way (the bared teeth do not become long blocks)."""
    part = build_head(tmp_path, {"mouth": {"smirk": 0.6}})
    mo, face = mesh(part, "mouth"), mesh(part, "face")
    teeth = mo.mats.index(next(m.name for m in part.materials if m.name_en == "teeth"))
    ids = sorted({i for f, k in zip(mo.faces, mo.face_mat) if k == teeth for i in f})
    V, d = np.asarray(mo.verts)[ids], mo.morphs["にやり２"][ids]
    roots, tips = V[0::2], V[1::2]                                   # each column: the root above, the tip below
    assert (roots[:, 2] > tips[:, 2]).all()
    mid = np.abs(roots[:, 0]) < 0.005                                # the lips' middle third
    assert mid.sum() >= 9
    Vf, df = np.asarray(face.verts), face.morphs["にやり２"]
    for r, dr in zip(roots[mid], d[0::2][mid]):
        lip = ((np.abs(Vf[:, 0] - r[0]) < 0.001) & (np.linalg.norm(Vf[:, 1:] - r[1:], axis=1) < 0.002)
               & (df[:, 2] > 0.0))                                    # the upper lip's edge over this root, risen
        edge = (Vf[lip, 2] + df[lip, 2]).min()
        assert dr[2] > 0.003 and -0.0003 < r[2] + dr[2] - edge < 0.001
    up_root, up_tip = d[0::2][mid, 2], d[1::2][mid, 2]
    assert (up_tip > up_root / 3.0).all() and (up_tip < up_root).all()


def mesh(part, name):
    return next(m for m in part.meshes if m.name == name)


def moved(m, name, eps=1e-9):
    d = m.morphs.get(name)
    return np.zeros(len(m.verts), bool) if d is None else np.abs(d).max(1) > eps


def edge_rows(which):
    """Vertex indices of the free edge of the upper (0) / lower (1) sheet of the left (0) / right (1) eye."""
    out = {}
    for k, (side, kind) in enumerate((("L", "upper"), ("L", "lower"), ("R", "upper"), ("R", "lower"))):
        a = k * SHEET + HL.SHEET["rows"] * HL.SHEET["nu"]
        out[(side, kind)] = np.arange(a, a + HL.SHEET["nu"])
    return out


def test_declared_morphs_cover_the_required_list(head):
    names = {m.name for m in head.morphs}
    assert set(REQUIRED) <= names
    assert {m.panel for m in head.morphs} <= set(P.PANELS)
    for n in names:                                    # every declared morph moves something
        assert any(n in m.morphs and np.abs(m.morphs[n]).max() > 0 for m in head.meshes), n


def test_the_skin_does_not_move_for_the_lid_morphs(head):
    face = mesh(head, "face")
    for n in LIDS + ["瞳小"]:
        d = face.morphs.get(n)
        assert d is None or np.abs(d).max() <= 5e-4, n          # at most 0.5 mm anywhere (in fact: not at all)


def test_blink_closes_the_lid_sheets_without_gaps(head):
    lids = mesh(head, "lids")
    V = lids.verts + lids.morphs["まばたき"]
    rows = edge_rows(None)
    for side in ("L", "R"):
        up, lo = V[rows[(side, "upper")]], V[rows[(side, "lower")]]
        assert np.linalg.norm(up - lo, axis=1).max() < 2e-4      # the two lids meet within 0.2 mm all along the eye
        assert np.ptp(V[rows[(side, "upper")]][:, 2]) > 0.002    # on a curve, not a point


def test_half_blink_puts_the_upper_lid_half_way_down(head):
    lids = mesh(head, "lids")
    d = lids.morphs["まばたき"]
    rows = edge_rows(None)[("L", "upper")]
    mid = rows[len(rows) // 2]
    full = abs(d[mid][2])
    assert full > 0.008                                         # travels 8+ mm at the middle of the eye
    # the sheet is a vertex morph: at 0.5 its free edge is exactly half way (linear), eye graphics stay put
    assert np.abs(mesh(head, "eyes").morphs.get("まばたき", np.zeros((1, 3)))).max() == 0


def test_the_closed_lids_cover_the_iris(head):
    """The iris, the pupil and the highlights sit just behind the opening (as drawn eyes do), so a closed eye must still
    cover them: in every closed-eye drawing, each of their points lies behind the closed lid sheets or the skin."""
    lids, eyes, face = mesh(head, "lids"), mesh(head, "eyes"), mesh(head, "face")
    skin = [f for f, mi in zip(face.faces, face.face_mat) if face.mats[mi] == "顔"]
    layers = np.unique([i for f, mi in zip(eyes.faces, eyes.face_mat) if eyes.mats[mi] != "白目" for i in f])
    P = eyes.verts[layers]
    skin_surf = DC.SkinSurface(face.verts, skin, np.zeros(len(skin), int))
    for n in ("まばたき", "笑い", "はぅ", "なごみ"):
        lid_surf = DC.SkinSurface(lids.verts + lids.morphs[n], lids.faces, np.zeros(len(lids.faces), int))
        y_front = np.full(len(P), np.inf)
        for s in (lid_surf, skin_surf):
            tri, bary = s.bind(P[:, 0], P[:, 2], strict=False)
            ok = tri >= 0
            y_front[ok] = np.minimum(y_front[ok], s.point(tri[ok], bary[ok])[:, 1])
        assert np.isfinite(y_front).all(), n                      # every point is under the closed lids or the skin
        assert (P[:, 1] - y_front).min() > 2e-4, (n, (P[:, 1] - y_front).min())      # and behind them (forward is -y)


def test_morphs_stay_in_their_region(head):
    face, lines, lids = mesh(head, "face"), mesh(head, "lines"), mesh(head, "lids")
    eye_z = head.info["eyes"]["L"]["center"][2]
    mouth_z = head.info["mouth"]["centre"][2]
    for n in LIDS:
        for m in (lids, lines):
            z = m.verts[moved(m, n)][:, 2]
            assert z.size and z.min() > eye_z - 0.05 and z.max() < eye_z + 0.06, (n, m.name)
    for n in ("あ", "い", "う", "え", "お", "ω", "口角上げ", "口角下げ", "にやり"):
        z = face.verts[moved(face, n)][:, 2]
        assert z.size and abs(z.mean() - mouth_z) < 0.03 and z.max() < mouth_z + 0.04, n
    for n in ("上", "下", "にこり", "真面目", "困る", "怒り", "悲しみ"):        # brows: only the brow strips move
        assert not moved(face, n).any(), n
        assert moved(lines, n).any(), n
    assert not moved(face, "照れ").any()
    assert moved(mesh(head, "blush"), "照れ").all()


def test_the_lash_strips_stay_in_front_of_the_skin_and_the_lids_in_every_lid_morph(head):
    """A lid morph moves the lines round the eye (the lash band and its blades, the lower lash, the crease) over the lid
    sheets and partly onto the skin round the eye (the surprised eye lifts the band clear of the lid, the moods hang it from
    a lowered lid): none of their faces may dip behind the skin, or the skin shows through the lashes in holes, nor behind
    the lid sheets, or a closed-eye drawing breaks up where it crosses them."""
    face, lines, lids = mesh(head, "face"), mesh(head, "lines"), mesh(head, "lids")
    skin = [f for f, mi in zip(face.faces, face.face_mat) if face.mats[mi] == "顔"]
    surf = DC.SkinSurface(face.verts, skin, np.zeros(len(skin), int))
    strips = [f for f, mi in zip(lines.faces, lines.face_mat) if lines.mats[mi] in ("睫毛", "下睫毛", "二重")]
    t = [(a, b) for a in np.linspace(0, 1, 5) for b in np.linspace(0, 1, 5) if a + b <= 1]
    for n in [None] + LIDS + ["困る", "悲しみ", "怒り", "にこり", "真面目"]:
        V = lines.verts if n is None else lines.verts + lines.morphs.get(n, 0.0)
        Q = np.array([V[f[0]] + a * (V[f[1]] - V[f[0]]) + b * (V[f[2]] - V[f[0]]) for f in strips for a, b in t])
        tri, bary = surf.bind(Q[:, 0], Q[:, 2], strict=False)
        ok = tri >= 0                                          # inside the opening the strips lie over the lids, not skin
        behind = Q[ok, 1] - surf.point(tri[ok], bary[ok])[:, 1]   # > 0: behind the skin (forward is -y)
        assert behind.max() < 2.5e-4, (n, behind.max())
        if n is None:
            continue                                           # at rest the sheets are tucked away behind the margins
        sheets = DC.SkinSurface(lids.verts + lids.morphs.get(n, 0.0), lids.faces, np.zeros(len(lids.faces), int))
        tri, bary = sheets.bind(Q[:, 0], Q[:, 2], strict=False)
        ok = tri >= 0
        assert (Q[ok, 1] - sheets.point(tri[ok], bary[ok])[:, 1]).max() < 0.0, n


def test_wink_morphs_are_mirrored(head):
    lids = mesh(head, "lids")
    a, b = moved(lids, "ウィンク"), moved(lids, "ウィンク右")
    assert a.any() and b.any() and not (a & b).any()
    assert (lids.verts[a][:, 0] > 0).all() and (lids.verts[b][:, 0] < 0).all()
    A = lids.verts[a] + lids.morphs["ウィンク"][a]
    B = (lids.verts[b] + lids.morphs["ウィンク右"][b]) * np.array([-1.0, 1.0, 1.0])
    d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2).min(1)
    assert d.max() < 1e-4                               # the closed shapes mirror each other within 0.1 mm


def test_rest_pose_is_symmetric(head):
    face = mesh(head, "face")
    V = face.verts
    sel = np.nonzero((np.abs(V[:, 0]) > 1e-4) & (V[:, 2] > 1.22) & (V[:, 2] < 1.32) & (V[:, 1] < -0.04))[0]
    M = V[sel] * np.array([-1.0, 1.0, 1.0])
    d = np.linalg.norm(V[sel][:, None, :] - M[None, :, :], axis=2).min(1)
    assert d.max() < 5e-5


def _inside(poly, pts):
    """Even-odd point-in-polygon test (numpy)."""
    x, y = pts[:, 0], pts[:, 1]
    ins = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-30) + xi)
        ins ^= cond
        j = i
    return ins


def test_the_iris_stays_behind_the_skin_for_every_gaze(head):
    """Rotate the eye layers about the eye bone: outside the lid opening nothing may come in front of the skin. The iris is
    a flat disc just behind the opening, pushed back as far as the skin round the opening needs for the eye's gaze range
    (head_eye DEFAULTS gaze), so it stays behind the skin at 15 deg outward, 25 deg inward and 15 deg up or down."""
    face, eyes = mesh(head, "face"), mesh(head, "eyes")
    surf = DC.SkinSurface(face.verts, face.faces, np.zeros(len(face.faces), int))
    worst = -1.0
    for side, sg, bone in (("L", 1.0, "左目"), ("R", -1.0, "右目")):
        e = head.info["eyes"][side]
        E = np.asarray(e["center"])
        poly = np.asarray(e["opening"])
        c = poly.mean(0)
        grown = c + (poly - c) * 1.06
        rows = np.nonzero(eyes.weights[bone] > 0.5)[0]
        P0 = eyes.verts[rows]
        for yaw, pitch in ((15 * sg, 0), (-25 * sg, 0), (0, 15), (0, -15), (15 * sg, 15), (-25 * sg, -15), (15 * sg, -15), (-25 * sg, 15)):
            ay, ap = np.radians(yaw), np.radians(pitch)
            Rz = np.array([[np.cos(ay), -np.sin(ay), 0], [np.sin(ay), np.cos(ay), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, np.cos(ap), -np.sin(ap)], [0, np.sin(ap), np.cos(ap)]])
            Q = (P0 - E) @ (Rz @ Rx).T + E
            Q = Q[~_inside(grown, Q[:, [0, 2]])]
            tri, bary = surf.bind(Q[:, 0], Q[:, 2], strict=False)
            ok = tri >= 0                                      # beyond the front skin: hidden by the head's side
            if ok.any():
                worst = max(worst, float(-(Q[ok, 1] - surf.point(tri[ok], bary[ok])[:, 1]).min()))
    assert worst < 0.0, worst                           # nothing comes in front of the skin


def test_the_white_stays_inside_the_head(head):
    """The white is a pocket that opens out behind the lids: outside the opening none of it may come in front of the skin
    (it would show through the cheek or the temple)."""
    face, eyes = mesh(head, "face"), mesh(head, "eyes")
    skin = [f for f, mi in zip(face.faces, face.face_mat) if face.mats[mi] == "顔"]
    surf = DC.SkinSurface(face.verts, skin, np.zeros(len(skin), int))
    white = np.unique([i for f, mi in zip(eyes.faces, eyes.face_mat) if eyes.mats[mi] == "白目" for i in f])
    P = eyes.verts[white]
    out = np.ones(len(P), bool)
    for side in ("L", "R"):
        poly = np.asarray(head.info["eyes"][side]["opening"])
        c = poly.mean(0)
        out &= ~_inside(c + (poly - c) * 1.02, P[:, [0, 2]])
    Q = P[out]
    tri, bary = surf.bind(Q[:, 0], Q[:, 2], strict=False)
    ok = tri >= 0
    assert ok.sum() > 50                                     # the pocket opens out behind the skin around the opening
    gap = Q[ok, 1] - surf.point(tri[ok], bary[ok])[:, 1]
    assert gap.min() > 0.0, gap.min()


def test_normals_point_outward(head):
    face = mesh(head, "face")
    c = head.info["head_center"]
    out = ((face.verts - c) * face.normals).sum(1)
    assert (out > 0).mean() > 0.995
    shell = head.info["skin"]
    V, T = np.asarray(shell["verts"]), np.asarray(shell["faces"])
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    assert (((V[T].mean(1) - c) * n).sum(1) > 0).all()


def test_mouth_is_closed_at_rest_and_opens_with_the_vowels(head):
    face = mesh(head, "face")
    m = head.info["mouth"]
    up, lo = face.verts[m["slit_upper"]], face.verts[m["slit_lower"]]
    assert np.linalg.norm(up.mean(0) - lo.mean(0)) < 1e-4
    heights = {}
    for n in ("あ", "い", "う", "え", "お"):
        d = face.morphs[n]
        heights[n] = float((up + d[m["slit_upper"]])[:, 2].mean() - (lo + d[m["slit_lower"]])[:, 2].mean())
    assert heights["あ"] > 0.009 and heights["あ"] > heights["う"] > 0.002
    widths = {n: np.ptp(face.verts[m["slit_upper"]][:, 0] + face.morphs[n][m["slit_upper"]][:, 0]) for n in ("い", "う")}
    assert widths["い"] > widths["う"] + 0.008


def test_the_nose_point_is_where_the_spec_puts_it(head):
    """[proportions.face] nose_tip is the front-most point of the face at its height (it was ignored: a flat face), and the
    nose stands out: nothing on the midline below it (the upper lip, the mouth, the chin) comes out as far."""
    V = mesh(head, "face").verts
    near = V[(np.abs(V[:, 0]) < 0.002) & (np.abs(V[:, 2] - NOSE_TIP[2]) < 0.004)]
    tip = near[np.argmin(near[:, 1])]
    assert np.abs(tip - NOSE_TIP)[1:].max() < 0.0012, tip
    below = V[(np.abs(V[:, 0]) < 0.002) & (V[:, 2] < NOSE_TIP[2] - 0.014) & (V[:, 2] > NOSE_TIP[2] - 0.060)]
    assert below[:, 1].min() > NOSE_TIP[1] + 0.003, below[:, 1].min()


def test_the_jaw_shadow_stays_under_the_jaw(head):
    """The texture's shadow strip (the skin under the jaw and the neck) never reaches the chin or the cheeks seen from the
    front: the chin and the throat behind it share azimuth and height, which one cylinder map cannot tell apart."""
    from mkmmd.model.parts import head_tex as TX
    face = mesh(head, "face")
    skin = [i for i, mi in enumerate(face.face_mat) if face.mats[mi] == "顔"]
    start = np.concatenate([[0], np.cumsum([len(f) for f in face.faces])])
    V = face.verts
    for i in skin:
        f = face.faces[i]
        P = V[list(f)]
        n = np.cross(P[1] - P[0], P[2] - P[0])
        n = n / np.linalg.norm(n)
        v = face.uv[start[i]:start[i + 1], 1]
        if n[1] < -0.6 and n[2] > -0.3 and P[:, 1].max() < -0.07:   # the face's front: in the face part of the map
            assert v.min() > TX.UNDER_V, (P.mean(0), v)
        if P[:, 2].max() < 1.165:                                # the neck at the seam ring: in the shadow strip
            assert v.max() < TX.UNDER_V, (P.mean(0), v)


def test_the_mouth_interior_stays_behind_the_skin_when_it_opens(head):
    """The bag behind the lips follows them further than the skin under the lower lip follows: it must stay behind that
    skin (it showed through the chin as dark patches)."""
    face, mouth = mesh(head, "face"), mesh(head, "mouth")
    skin = [f for f, mi in zip(face.faces, face.face_mat) if face.mats[mi] == "顔"]
    bag = np.unique([i for f, mi in zip(mouth.faces, mouth.face_mat) if mouth.mats[mi] == "口内" for i in f])
    for name in ("あ", "い", "う", "え", "お", "ω"):
        surf = DC.SkinSurface(face.verts + face.morphs[name], skin, np.zeros(len(skin), int))
        Q = mouth.verts[bag] + mouth.morphs[name][bag]
        tri, bary = surf.bind(Q[:, 0], Q[:, 2], strict=False)
        ok = tri >= 0
        gap = Q[ok, 1] - surf.point(tri[ok], bary[ok])[:, 1]
        gap = gap[gap > -0.01]                                   # the skin right in front, not the throat seen through the lips
        assert gap.min() > 0.0005, (name, gap.min())


def test_the_blush_stays_under_the_skin_in_every_mouth_shape(head):
    """The 照れ patches wait 1.2 mm under the cheeks: every mouth shape must carry them along with the skin (ω pulled the
    cheeks in and they showed through as dark spots)."""
    face, blush = mesh(head, "face"), mesh(head, "blush")
    skin = [f for f, mi in zip(face.faces, face.face_mat) if face.mats[mi] == "顔"]
    for name in ("あ", "い", "う", "え", "お", "ω", "口角上げ", "口角下げ", "にやり"):
        surf = DC.SkinSurface(face.verts + face.morphs[name], skin, np.zeros(len(skin), int))
        Q = blush.verts + blush.morphs.get(name, np.zeros_like(blush.verts))
        tri, bary = surf.bind(Q[:, 0], Q[:, 2], strict=False)
        ok = tri >= 0
        assert ok.sum() > 100
        gap = Q[ok, 1] - surf.point(tri[ok], bary[ok])[:, 1]
        assert gap.min() > 0.0005, (name, gap.min())


def test_the_corner_shapes_leave_the_middle_of_the_lips_still():
    """口角上げ / 口角下げ lift and lower the corners, 1.2 cm from the midline: the middle of the lips stays (np.sign(0) put
    a "corner" on the midline column, and the middle of the upper lip rose 2.8 mm on its own: a crease)."""
    from mkmmd.model.parts import head_mouth as MO
    c = dict(MO.DEFAULTS)
    P = np.array([[x, -0.1, c["z"] + dz] for dz in np.linspace(-0.006, 0.006, 7) for x in np.linspace(-0.004, 0.004, 9)])
    for key in ("mouth_smile", "mouth_down"):
        d = MO.lip_field(P, np.zeros(len(P)), c, **MO.SHAPES[key])
        assert np.abs(d[P[:, 0] == 0.0]).max() < 2e-4, key


def test_the_skin_arrives_at_the_inner_corner_of_each_eye_without_diving(head):
    """Between the nose and the inner corner of each eye the skin sets back early and arrives nearly facing forward, as
    drawn eyes (and the imported face) do: it dived 3.4 mm over the last 6 mm into the corner, a dark crease. It never
    goes below the corner either (a pit)."""
    face = mesh(head, "face")
    skin = [f for f, mi in zip(face.faces, face.face_mat) if face.mats[mi] == "顔"]
    surf = DC.SkinSurface(face.verts, skin, np.zeros(len(skin), int))
    s = np.array([6, 5, 4, 3, 2.5, 2, 1.5, 1, 0.5, 0.25, 0.05]) / 1000          # before the corner, towards the nose
    for side, sg in (("L", 1.0), ("R", -1.0)):
        poly = np.asarray(head.info["eyes"][side]["opening"])
        c = poly[np.argmin(sg * poly[:, 0])]
        tri, bary = surf.bind(c[0] - sg * s, np.full(len(s), c[1]))
        rel = surf.point(tri, bary)[:, 1] - surf.point(tri[-1:], bary[-1:])[0, 1]   # + = deeper than at the rim
        assert -rel[0] < 0.0025, (side, -rel[0])
        assert rel[1:-1].max() < 0.0001, (side, rel[1:-1].max())


def test_published_info(head):
    i = head.info
    for k in ("head_center", "head_radii", "skull_top", "skin", "hairline", "hairline_side", "nape", "face_outline", "ears",
              "cat_ear_anchors", "eyes", "brows", "neck_ring", "landmarks"):
        assert k in i, k
    assert i["hairline"][0, 0] > 0 > i["hairline"][-1, 0]          # left temple first
    assert i["eyes"]["L"]["center"][0] > 0
    assert len(i["neck_ring"]) == 32


def test_lash_bands_do_not_fold():
    """A thick band offset from the curved lid margin must not fold over itself (the skin would show through the folds)."""
    from mkmmd.model.parts import head_eye as EY, head_shape as HS, head_skin as SK
    shape = HS.HeadShape()
    grid = SK.Grid(shape, dict(n_cols=80, face_deg=2.1, spacing_face=0.0042, spacing_neck=0.0048, spacing_top=0.0070))
    sb = SK.SkinBuilder(shape, grid)
    eye = EY.add_eye(sb, "L")
    for name, sh in dict(EY.upper_lines(eye), lashlow=EY.lower_lash(eye)).items():
        lo, hi = sh["lo"], sh["hi"]
        signs = []
        for k in range(len(lo) - 1):
            a, b, c, d = lo[k], lo[k + 1], hi[k + 1], hi[k]
            area = 0.0
            for p, q in ((a, b), (b, c), (c, d), (d, a)):
                area += p[0] * q[1] - q[0] * p[1]
            if abs(area) > 1e-10:
                signs.append(np.sign(area))
        assert len(set(signs)) == 1, (name, "folded quads", signs)


def test_a_band_that_drops_less_closes_into_a_shorter_flick():
    """The closed eye ends in a flick down and out, as the open band runs down the eye's outer side: a band that drops
    less (the spec's lash out_v) closes into a shorter flick in the same direction; the head part's own drawing (Rin's)
    closes as it always has."""
    from mkmmd.model.parts import head_eye as EY
    rin = np.array(HL.closed_flick({}))
    soft = np.array(HL.closed_flick({"lash": {"out_v": 0.6 * EY.UPPER_LASH["out_v"]}}))
    assert tuple(rin) == HL.CLOSED_FLICK
    assert np.linalg.norm(soft) == pytest.approx(0.6 * np.linalg.norm(rin))
    assert soft @ rin == pytest.approx(np.linalg.norm(soft) * np.linalg.norm(rin))     # same direction


def test_the_cheeks_blush_is_as_strong_and_where_it_is_asked_and_may_be_hatched():
    """The face texture's blush: stronger with `cheek_k`, moved by `cheek_at`, and with `cheek_lines` strokes of the
    line's colour across each cheek (as many dark runs along a row through the blush's middle)."""
    from mkmmd.model.parts import head_tex as TX
    base, red = "#ffffff", "#ff0000"

    def redness(img):                                                     # how much the green is gone: (h, w) 0 .. 1
        return 1.0 - img[..., 1].astype(float) / 255.0
    soft, strong = (redness(TX.face_skin(base, red, cheek_k=k, nose_k=0.0)) for k in (0.3, 0.8))
    y, x = np.unravel_index(int(strong.argmax()), strong.shape)
    assert strong[y, x] == pytest.approx(0.8, abs=0.03) and soft[y, x] == pytest.approx(0.3, abs=0.03)
    assert strong[y, strong.shape[1] - 1 - x] == pytest.approx(strong[y, x], abs=0.01)     # the other cheek, mirrored
    moved = redness(TX.face_skin(base, red, cheek_k=0.8, nose_k=0.0, cheek_at=(TX.CHEEK_AT[0] + 0.3, TX.CHEEK_AT[1])))
    side = np.unravel_index(int(moved[:, : moved.shape[1] // 2].argmax()), (moved.shape[0], moved.shape[1] // 2))
    left = np.unravel_index(int(strong[:, : strong.shape[1] // 2].argmax()), (strong.shape[0], strong.shape[1] // 2))
    assert side[0] == pytest.approx(left[0], abs=2) and abs(side[1] - left[1]) == pytest.approx(0.3 / (2 * np.pi) * 1024, abs=3)
    lined = TX.face_skin(base, "#ffc0c0", cheek_k=0.3, nose_k=0.0, cheek_lines=3, line="#800000").astype(float)
    row = lined[y, x - 40:x + 40, 1] < 150.0                              # the strokes' dark red along the row
    assert int((np.diff(row.astype(int)) == 1).sum()) == 3


def test_a_spec_opening_shapes_the_eye_and_the_lids_still_close(tmp_path):
    """[head.eye.opening] sets the lid opening (a slanted cat eye: the inner corner low, the outer one high): the eye's
    published outline runs through the asked corners, and the blink still closes the lid sheets onto one line."""
    op = {"corner_in": [-0.0195, -0.0080], "corner_out": [0.0330, 0.0085],
          "upper": [[-0.0110, 0.0110], [0.0210, 0.0215]], "lower": [[-0.0160, -0.0310], [0.0220, -0.0320]]}
    part = build_head(tmp_path, {"eye": {"opening": op}})
    e = part.info["eyes"]["L"]
    xz, c = np.asarray(e["opening"]), np.asarray(e["pupil"])[[0, 2]]
    inner, outer = xz[np.argmin(xz[:, 0])] - c, xz[np.argmax(xz[:, 0])] - c
    assert outer[1] - inner[1] == pytest.approx(0.0165, abs=0.0015)      # the outer corner 16.5 mm over the inner one
    assert np.ptp(xz[:, 0]) == pytest.approx(0.0525, abs=0.0015)
    lids = mesh(part, "lids")
    V = lids.verts + lids.morphs["まばたき"]
    rows = edge_rows(None)
    for side in ("L", "R"):
        assert np.linalg.norm(V[rows[(side, "upper")]] - V[rows[(side, "lower")]], axis=1).max() < 2e-4


def test_the_wing_carries_extra_lashes_as_separate_pointed_blades(tmp_path):
    """[head.lashwing] extra adds long lashes beside the wing: each its own pointed blade (pieces lashwing2, lashwing3),
    as long as asked from the middle of its root and heading as asked, none folded, the wing itself as it was; built,
    the lines have no zero-area faces (Blender gives those no normal) and the blink folds the lashes into the line."""
    from mkmmd.model.parts import head_eye as EY, head_shape as HS, head_skin as SK
    shape = HS.HeadShape()
    grid = SK.Grid(shape, dict(n_cols=80, face_deg=2.1, spacing_face=0.0042, spacing_neck=0.0048, spacing_top=0.0070))
    eye = EY.add_eye(SK.SkinBuilder(shape, grid), "L")
    extra = [[0.12, 0.42, 0.0085, 78.0], [0.80, 1.02, 0.0060, 40.0]]
    plain = EY.upper_lines(eye)
    lines = EY.upper_lines(eye, {"lashwing": {"extra": extra}})
    assert "lashwing2" not in plain and "lashwing4" not in lines
    assert np.array_equal(lines["lashwing"]["lo"], plain["lashwing"]["lo"])
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    for k, (_, _, length, angle) in enumerate(extra):
        b = lines[f"lashwing{k + 2}"]
        lo, hi = b["lo"], b["hi"]
        assert b["tip"] and np.array_equal(lo[-1], hi[-1])
        root = 0.5 * (lo[0] + hi[0])
        assert np.linalg.norm(lo[-1] - root) == pytest.approx(length, rel=1e-6)
        assert np.degrees(np.arctan2(*(lo[-1] - root)[::-1])) == pytest.approx(angle, abs=1e-6)
        signs = {np.sign(cross(lo[i + 1] - lo[i], hi[i] - lo[i])) for i in range(len(lo) - 2)}
        assert len(signs) == 1
    part = build_head(tmp_path, {"lashwing": {"extra": extra[:1]}})
    m = mesh(part, "lines")
    V = np.asarray(m.verts)
    area = [sum(np.linalg.norm(np.cross(V[f[i]] - V[f[0]], V[f[i + 1]] - V[f[0]])) for i in range(1, len(f) - 1))
            for f in m.faces]
    assert min(area) > 1e-12
    base = build_head(tmp_path, {})
    assert len(V) > len(mesh(base, "lines").verts)
    assert moved(m, "まばたき").sum() > moved(mesh(base, "lines"), "まばたき").sum()


def test_a_tilted_mouth_rests_in_a_closed_smirk(tmp_path):
    """[head.mouth] tilt lifts one corner of the closed mouth (negative: her right, -x): that corner sits higher by the
    tilt, the other where the smile puts it, and the mouth stays closed."""
    part = build_head(tmp_path, {"mouth": {"tilt": -0.003}})
    face, m = mesh(part, "face"), part.info["mouth"]
    V = np.asarray(face.verts)
    up = V[np.asarray(m["slit_upper"])]
    left, right = up[np.argmax(up[:, 0])], up[np.argmin(up[:, 0])]
    assert right[2] - left[2] == pytest.approx(0.003 * (abs(right[0]) / m["half_width"]) ** 2, abs=2e-4)
    assert right[2] - left[2] > 0.002
    lo = V[np.asarray(m["slit_lower"])]
    o_up, o_lo = np.argsort(up[:, 0]), np.argsort(lo[:, 0])
    assert np.abs(np.interp(lo[o_lo, 0], up[o_up, 0], up[o_up, 2]) - lo[o_lo, 2]).max() < 1e-6


def test_the_generated_face_mixes_morphs_from_the_spec(tmp_path):
    """[[head.morphs]] on the generated face: a new morph whose offsets in every mesh are the weighted sum of the named
    morphs' (her smug face: the grin, the lids lowered, the brows down)."""
    mix = {"にやり２": 1.0, "じと目": 0.35, "怒り": 0.6}
    part = build_head(tmp_path, {"mouth": {"smirk": 0.4}, "morphs": [{"name": "ドヤ顔", "en": "smug", "mix": mix}]})
    assert {m.name: m.panel for m in part.morphs}["ドヤ顔"] == "other"
    moved_any = False
    for m in part.meshes:
        want = sum(w * m.morphs[k] for k, w in mix.items() if k in m.morphs)
        if isinstance(want, int):
            assert "ドヤ顔" not in m.morphs
            continue
        assert np.allclose(m.morphs["ドヤ顔"], want)
        moved_any |= bool(np.abs(want).max() > 1e-4)
    assert moved_any


def test_the_smirk_takes_its_shape_from_the_spec(tmp_path):
    """[head.mouth.smirk_shape] reshapes にやり２: its corners move out by its own `wx` (her left one 1 + smirk times as
    much), and `corner_r` widens the patch of skin the corners carry, so skin 2 cm from a corner moves with it."""
    def corner_moves(part):
        face, m = mesh(part, "face"), part.info["mouth"]
        V, d = np.asarray(face.verts), face.morphs["にやり２"]
        ids = np.concatenate([m["slit_upper"], m["slit_lower"]])
        corner = ids[np.argmax(V[ids, 0])]                            # her left corner
        far = (np.abs(np.linalg.norm(V - V[corner], axis=1) - 0.020) < 0.002) & (V[:, 0] > V[corner, 0])
        return d[corner, 0], np.abs(d[far]).max()
    out0, far0 = corner_moves(build_head(tmp_path, {"mouth": {"smirk": 0.6}}))
    out1, far1 = corner_moves(build_head(tmp_path, {"mouth": {"smirk": 0.6, "smirk_shape": {"wx": 0.004, "corner_r": 0.030}}}))
    assert out1 == pytest.approx(1.6 * 0.004, rel=0.05)              # her left corner: 1 + smirk times wx
    assert out0 > 2.4 * out1                                         # the default's wx is 0.011
    assert far0 < 1e-9 < 1e-4 < far1


def test_the_teeth_row_can_follow_the_mouth_with_one_fang_and_stay_white(tmp_path):
    """[head.teeth] reach spans the row over that share of the closed mouth's half width (not `half` metres);
    fang_sides = ["R"] gives her one fang, on her right (-x); white = true lights the teeth as the eye highlights are, so
    they stay white in the lip's shadow."""
    part = build_head(tmp_path, {"teeth": {"reach": 0.5, "fang_sides": ["R"], "fang": 0.004, "fang_x": 0.003,
                                           "white": True}})
    mo, hw = mesh(part, "mouth"), part.info["mouth"]["half_width"]
    teeth = mo.mats.index(next(m.name for m in part.materials if m.name_en == "teeth"))
    ids = sorted({i for f, k in zip(mo.faces, mo.face_mat) if k == teeth for i in f})
    V = np.asarray(mo.verts)[ids]
    roots, tips = V[0::2], V[1::2]
    assert np.ptp(roots[:, 0]) == pytest.approx(hw, rel=0.02)
    long = roots[:, 2] - tips[:, 2]
    assert tips[np.argmax(long), 0] == pytest.approx(-0.003, abs=0.0008)
    assert long[tips[:, 0] > 0].max() < long.max() - 0.003           # no fang on her left
    mat = next(m for m in part.materials if m.name_en == "teeth")
    assert mat.sphere_mode == "add" and tuple(mat.diffuse[:3]) == (0, 0, 0)


def test_the_eye_takes_its_pupil_and_highlights_from_the_spec(tmp_path):
    """[head.eye] iris_size and pupil_size set the iris's and the pupil's semi-axes, highlights the highlights (here one
    per eye); the eye morphs still scale them (瞳小)."""
    base = build_head(tmp_path, {})
    part = build_head(tmp_path, {"eye": {"iris_size": [0.022, 0.025], "pupil_size": [0.006, 0.009],
                                         "highlights": [[-0.008, 0.001, 0.004]]}})

    def piece(p, mat_en, side):
        m = mesh(p, "eyes")
        k = m.mats.index(next(x.name for x in p.materials if x.name_en == mat_en))
        ids = sorted({i for f, j in zip(m.faces, m.face_mat) if j == k for i in f})
        V = np.asarray(m.verts)[ids]
        return V[V[:, 0] > 0] if side == "L" else V[V[:, 0] < 0], m, ids
    iris, _, _ = piece(part, "iris", "L")
    assert np.ptp(iris[:, 0]) == pytest.approx(0.044, rel=0.02) and np.ptp(iris[:, 2]) == pytest.approx(0.050, rel=0.02)
    pupil, _, _ = piece(part, "pupil", "L")
    assert np.ptp(pupil[:, 0]) == pytest.approx(0.012, rel=0.02) and np.ptp(pupil[:, 2]) == pytest.approx(0.018, rel=0.02)
    one, m, ids = piece(part, "highlight", "L")
    two, _, _ = piece(base, "highlight", "L")
    assert len(two) == 2 * len(one)
    assert np.ptp(one[:, 0]) == pytest.approx(0.008, rel=0.02)
    assert np.abs(m.morphs["瞳小"][ids]).max() > 1e-4


def test_brow_moods_from_the_spec_set_and_add_brow_movements(tmp_path):
    """[head.brow.moods] overrides a brow morph's parameters (怒り's inner ends pressed down further) and moves the brows in
    any other face morph it names (笑い, which leaves the brows alone by default, relaxes them: the inner ends rise)."""
    def inner_end(part, morph):
        m = mesh(part, "lines")
        V, d = np.asarray(m.verts), m.morphs.get(morph, np.zeros((len(m.verts), 3)))
        tip = np.asarray(part.info["brows"]["L"])[0]                    # the left brow's inner end
        near = np.linalg.norm(V - tip, axis=1) < 0.006
        assert near.sum() >= 2
        return d[near, 2].mean()
    base = build_head(tmp_path, {})
    part = build_head(tmp_path, {"brow": {"moods": {"angry": {"d_inner": -0.010}, "smile_eyes": {"d_inner": 0.005}}}})
    assert inner_end(base, "笑い") == 0.0 < 0.004 < inner_end(part, "笑い")
    assert inner_end(part, "怒り") < inner_end(base, "怒り") - 0.003 < 0.0
    with pytest.raises(Exception, match="moods"):
        build_head(tmp_path, {"brow": {"moods": {"grumpy": {"dz": 0.001}}}})


def test_the_mouth_shapes_fade_out_before_their_bounds():
    """A corner moved over a wide patch of skin (smirk_shape corner_r) fades out smoothly: the field is not cut off at a
    fixed box round the mouth (a cut pinched the cheek into a dimple)."""
    from mkmmd.model.parts import head_mouth as MO
    cfg = dict(MO.DEFAULTS, half_width=0.026)
    x = np.linspace(0.001, 0.09, 891)
    P = np.stack([x, np.full_like(x, -0.1), np.full_like(x, cfg["z"] + 0.004)], -1)
    d = MO.lip_field(P, np.zeros(len(x)), cfg, wx=0.0075, cl=0.006, corner_r=0.040)
    assert np.abs(np.diff(d, axis=0)).max() < 2e-4
    assert np.abs(d[x > 0.0665]).max() == 0.0
