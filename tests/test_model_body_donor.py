"""The body part in mesh mode (mkmmd.model.parts.body_donor): the girl base's CC0 donor body fitted to a character's
skeleton. It must be a standard body (rig, landmarks, colliders), closed but for the seam the head builds on, standing in
the shoes the outfit makes for her foot, its limbs on her joints and weighted like the generated body. bpy-free."""
from collections import Counter

import numpy as np
import pytest

from mkmmd.core import bonemap
from mkmmd.model import build as BD
from mkmmd.model import part as P
from mkmmd.model import skeleton as SK
from mkmmd.model import spec as SP

MESH = ['body.source="mesh"', 'body.mesh="base:girl/body.npz"']


def make(tmp_path, *overrides):
    spec = SP.load("base:girl", MESH + list(overrides))
    return BD.run(spec, only="body", tex_dir=tmp_path)[0]


@pytest.fixture(scope="module")
def donor(tmp_path_factory):
    return make(tmp_path_factory.mktemp("donor"))


def skin_edges(mesh):
    """Edge use counts of the skin (material 0; the nail plates are open patches on top of it)."""
    c = Counter()
    for f, m in zip(mesh.faces, mesh.face_mat):
        if m == 0:
            for i in range(len(f)):
                c[(min(f[i], f[(i + 1) % len(f)]), max(f[i], f[(i + 1) % len(f)]))] += 1
    return c


def assert_closed_but_for_the_seam(part):
    """The skin is closed except one loop, and that loop lies on the seam ellipse the head part builds its neck on."""
    mesh, nt = part.meshes[0], part.info["neck_top"]
    c = skin_edges(mesh)
    assert max(c.values()) == 2
    nxt = {}
    for a, b in (e for e, k in c.items() if k == 1):
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    assert all(len(v) == 2 for v in nxt.values())
    loop, prev = [next(iter(nxt))], None
    while True:
        step = [v for v in nxt[loop[-1]] if v != prev]
        prev = loop[-1]
        if step[0] == loop[0]:
            break
        loop.append(step[0])
    assert len(loop) == len(nxt)                                          # one loop: no hole at a wrist or anywhere
    V = mesh.verts[loop]
    cx, cy = nt["center"]
    assert np.allclose(V[:, 2], nt["z"], atol=1e-6)
    assert np.allclose(((V[:, 0] - cx) / nt["rx"]) ** 2 + ((V[:, 1] - cy) / nt["ry"]) ** 2, 1.0, atol=1e-6)


def test_mesh_body_is_a_standard_body(donor):
    P.check(donor)
    names = {b.name for b in donor.bones}
    smap = bonemap.build_map({n: n for n in names})
    assert not [s for s in bonemap.REQUIRED if s not in smap]
    for must in ("腕捩", "手捩", "つま先ＩＫ"):
        assert any(must in n for n in names)
    assert [m.name for m in donor.materials] == ["skin", "nail"]
    assert donor.info["mesh"] == "body" and donor.info["source"] == "mesh"
    land = donor.info["landmarks"]
    assert not [n for n in SK.required_landmarks() if n not in land]
    for k, v in land.items():
        if k.endswith(".L"):
            assert np.allclose(land[k[:-2] + ".R"], [-v[0], v[1], v[2]], atol=1e-4), k
    for extra in ("tail_root", "tail_root.L", "tail_root.R", "bust_front", "toe_end.L"):
        assert extra in land
    assert np.asarray(donor.info["tail_normal"])[1] > 0.5                  # the tail root faces backwards (+Y)
    bodies = {b.name: b for b in donor.bodies}
    for r in ("shoulder", "arm", "forearm", "hand", "thigh", "calf", "foot"):
        a, b = bodies[f"col_{r}_L"], bodies[f"col_{r}_R"]
        assert a.size == b.size and np.allclose(b.location, np.asarray(a.location) * [-1, 1, 1], atol=1e-6), r
    assert all(b.bone in names for b in donor.bodies)


def test_mesh_body_is_closed_but_for_the_seam_the_head_builds_on(donor):
    """The forearms are cut and joined to the hands, the head cut off at the neck: no hole anywhere but the neck seam,
    whose every point lies on the ellipse the head part's neck starts from."""
    assert_closed_but_for_the_seam(donor)


def test_mesh_body_stands_in_her_shoes(donor):
    """The donor's flat foot stands on the shoes' inner floor (`foot_inner_floor_z`), as long and as wide as her foot:
    the outfit's shoes are made around it (a foot on tiptoe or sunk into the sole breaks them)."""
    V, F = donor.meshes[0].verts, SP.load("base:girl")["proportions"]["sections"]["foot"]
    land = donor.info["landmarks"]
    foot = V[(V[:, 0] > 0.0) & (V[:, 2] < land["ankle.L"][2] - 0.02) & (V[:, 0] < 0.15)]
    assert abs(foot[:, 2].min() - F["foot_inner_floor_z"]) < 5e-4
    assert abs(np.ptp(foot[:, 1]) - F["foot_length"]) < 0.006
    assert abs(np.ptp(foot[:, 0]) - F["foot_width"]) < 0.008


def test_mesh_body_limbs_sit_on_her_joints(donor):
    """Across each elbow, wrist, knee and ankle the skin's section (on the plane that halves the bend) is centred on her
    joint within 12 mm: the fit carries the donor's limbs onto her skeleton, so the rig bends them where they bend."""
    V, land = donor.meshes[0].verts, donor.info["landmarks"]
    for prev, joint, nxt in (("arm", "elbow", "wrist"), ("elbow", "wrist", "middle1"), ("leg", "knee", "ankle"),
                             ("knee", "ankle", "toe")):
        for side, sg in (("L", 1.0), ("R", -1.0)):
            J = np.asarray(land[f"{joint}.{side}"])
            a = J - np.asarray(land[f"{prev}.{side}"])
            b = np.asarray(land[f"{nxt}.{side}"]) - J
            d = a / np.linalg.norm(a) + b / np.linalg.norm(b)
            d /= np.linalg.norm(d)
            ring = V[(np.abs((V - J) @ d) < 0.004) & (np.linalg.norm(V - J, axis=1) < 0.07) & (V[:, 0] * sg > 0.02)]
            c = 0.5 * (ring.min(0) + ring.max(0))
            off = (c - J) - ((c - J) @ d) * d
            assert len(ring) > 8 and np.linalg.norm(off) < 0.012, (joint, side, np.linalg.norm(off))


def test_mesh_body_is_weighted_like_the_generated_body(donor):
    """Valid PMX weights; the upper arm from 7 cm past the shoulder joint (where the generated arm's shoulder blend ends)
    moves with the arm alone, not the shoulder or the chest, or raising the arm bends it in the middle; thigh, shin,
    foot and forearm on their own bones; the seam ring all neck."""
    mesh, land = donor.meshes[0], donor.info["landmarks"]
    names = list(mesh.weights)
    M = np.stack([mesh.weights[n] for n in names], 1)
    assert (M >= 0).all() and np.allclose(M.sum(1), 1.0, atol=1e-6) and ((M > 0).sum(1) <= 4).all()
    bones = {b.name: b for b in donor.bones}
    assert all(n in bones and bones[n].deform for n in names)
    V = mesh.verts
    A, E = np.asarray(land["arm.L"]), np.asarray(land["elbow.L"])
    d = (E - A) / np.linalg.norm(E - A)
    s = (V - A) @ d
    upper = (s > 0.07) & (s < np.linalg.norm(E - A) - 0.04) & (np.linalg.norm((V - A) - np.outer(s, d), axis=1) < 0.05)
    arm = {"左腕", "左腕捩", "左腕捩1", "左腕捩2", "左腕捩3"}
    assert upper.sum() > 50 and M[upper][:, [i for i, n in enumerate(names) if n in arm]].sum(1).min() > 0.999

    def dominant(mask):
        return Counter(np.array(names)[np.argmax(M[mask], axis=1)]).most_common(1)[0][0]
    x, z = V[:, 0], V[:, 2]
    left = (x > 0.02) & (x < 0.16)
    assert dominant(left & (z > land["knee.L"][2] + 0.08) & (z < land["leg.L"][2] - 0.10)) == "左足"
    assert dominant(left & (z > land["ankle.L"][2] + 0.06) & (z < land["knee.L"][2] - 0.06)) == "左ひざ"
    assert dominant(left & (z < land["ankle.L"][2] - 0.04)) == "左足首"
    W, El = np.asarray(land["wrist.L"]), np.asarray(land["elbow.L"])
    t = (V - El) @ (W - El) / np.linalg.norm(W - El) ** 2
    fore = (t > 0.2) & (t < 0.8) & (np.linalg.norm(V - (El + np.outer(t, W - El)), axis=1) < 0.04)
    assert dominant(fore) in ("左ひじ", "左手捩")
    nt = donor.info["neck_top"]
    seam = np.abs(V[:, 2] - nt["z"]) < 1e-6
    assert seam.sum() > 20 and (mesh.weights["首"][seam] > 0.999).all()


def test_mesh_body_is_symmetric(donor):
    """Every vertex has a mirror twin, and its weights are the twin's with left and right swapped."""
    mesh = donor.meshes[0]
    V = mesh.verts
    key = lambda P: [tuple(k) for k in np.round(P / 1e-5).astype(np.int64)]
    at = {k: i for i, k in enumerate(key(V))}
    twin = np.array([at.get(k, -1) for k in key(V * [-1.0, 1.0, 1.0])])
    assert (twin >= 0).all()
    for n, w in mesh.weights.items():
        m = n.replace("左", "\0").replace("右", "左").replace("\0", "右")
        assert np.allclose(w[twin], mesh.weights.get(m, np.zeros(len(V))), atol=1e-5), n


def _front_radii(V):
    """The skin's most forward point near the left breast and its two principal radii of curvature there (metres, the
    smaller first), from a quadric y(x, z) fitted to the front-facing skin within 3 cm of it."""
    sel = (V[:, 0] > 0.005) & (V[:, 0] < 0.13) & (np.abs(V[:, 2] - 1.04) < 0.07) & (V[:, 1] < 0.0)
    f = V[sel][np.argmin(V[sel][:, 1])]
    near = (np.abs(V[:, 0] - f[0]) < 0.03) & (np.abs(V[:, 2] - f[2]) < 0.03) & (V[:, 1] < f[1] + 0.03) & (V[:, 0] > 0.003)
    X, Z = V[near, 0] - f[0], V[near, 2] - f[2]
    c = np.linalg.lstsq(np.stack([np.ones_like(X), X, Z, X * X, Z * Z, X * Z], 1), V[near, 1], rcond=None)[0]
    return f, np.sort(1.0 / np.linalg.eigvalsh(np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])))


@pytest.fixture(scope="module")
def busty(tmp_path_factory):
    return make(tmp_path_factory.mktemp("busty"), "body.bust=0.05")


def test_bust_grows_round_breasts_forward_and_nothing_else(donor, busty):
    """[body] bust moves the front of each breast forward by that much, the two alike (mirror images), keeping the
    donor's own round shape: at the new front the skin is curved at least half as gently as the donor's is at hers (not
    drawn out into a point); the two meet in the cleavage without adding up; nothing 14 cm or more from the fronts
    moves, nor anything of her back."""
    A = np.asarray(donor.meshes[0].verts)
    B = np.asarray(busty.meshes[0].verts)
    move = B - A
    dist = np.linalg.norm(move, axis=1) / 0.05
    assert 0.97 < dist.max() < 1.005
    fronts = [A[np.argmax(np.where(sg * A[:, 0] > 0, dist, -1.0))] for sg in (1.0, -1.0)]
    assert fronts[0][0] == pytest.approx(-fronts[1][0], abs=1e-6) and move[np.argmax(dist), 1] < -0.045
    (_, before), (_, after) = _front_radii(A), _front_radii(B)
    assert after[0] > 0.5 * before[0], (before, after)
    cleavage = np.argmin(np.linalg.norm(A - 0.5 * (fronts[0] + fronts[1]), axis=1))
    assert dist[cleavage] < 0.9                                         # the two meet there, not add up
    far = np.min([np.linalg.norm(A - f, axis=1) for f in fronts], axis=0) > 0.14
    assert (dist[far] == 0.0).all() and (dist[A[:, 1] > fronts[0][1] + 0.1] == 0.0).all()
    key = lambda P: [tuple(k) for k in np.round(P / 1e-5).astype(np.int64)]
    at = {k: i for i, k in enumerate(key(A))}
    twin = np.array([at.get(k, -1) for k in key(A * [-1.0, 1.0, 1.0])])
    assert (twin >= 0).all() and np.allclose(move[twin] * [-1.0, 1.0, 1.0], move, atol=1e-6)


def test_bust_tip_takes_the_fullest_part_back_and_keeps_the_chest(busty, tmp_path):
    """[body] bust_tip moves each breast's tip on top of the bust (negative: back): the most moved skin is the two tips,
    alike (mirror images), back by that much; the fullest point stays where it was (no hollow with a crest round it)
    and curves more gently there (a flatter breast in profile); nothing 5 cm or more from the tips moves, so the chest
    round them stays where the bust put it."""
    A = np.asarray(busty.meshes[0].verts)
    B = np.asarray(make(tmp_path, "body.bust=0.05", "body.bust_tip=-0.01").meshes[0].verts)
    move = B - A
    dist = np.linalg.norm(move, axis=1)
    assert 0.0098 < dist.max() < 0.01005 and move[np.argmax(dist), 1] > 0.0095
    tips = [A[np.argmax(np.where(sg * A[:, 0] > 0, dist, -1.0))] for sg in (1.0, -1.0)]
    assert tips[0][0] == pytest.approx(-tips[1][0], abs=1e-6) and tips[0][1:] == pytest.approx(tips[1][1:], abs=1e-6)
    (front, before), (moved, after) = _front_radii(A), _front_radii(B)
    assert np.linalg.norm((moved - front)[[0, 2]]) < 0.005, (front, moved)
    assert after[0] > 1.5 * before[0], (before, after)
    far = np.min([np.linalg.norm(A - t, axis=1) for t in tips], axis=0) > 0.05
    assert (dist[far] == 0.0).all()
    key = lambda P: [tuple(k) for k in np.round(P / 1e-5).astype(np.int64)]
    at = {k: i for i, k in enumerate(key(A))}
    twin = np.array([at.get(k, -1) for k in key(A * [-1.0, 1.0, 1.0])])
    assert (twin >= 0).all() and np.allclose(move[twin] * [-1.0, 1.0, 1.0], move, atol=1e-6)


def test_the_grown_bust_moves_with_the_chest(donor, busty):
    """The flesh [body] bust grows follows the chest, not an arm: where the skin moved a third of the bust or more no
    shoulder or arm bone has any weight (the shoulder girdle's share of the upper chest would pull a grown breast in when
    the arm swings down: in a pose with the arms down the bust looked caved in)."""
    grown = np.linalg.norm(np.asarray(busty.meshes[0].verts) - np.asarray(donor.meshes[0].verts), axis=1) > 0.05 / 3
    assert grown.sum() > 20
    girdle = sum(np.asarray(w) for b, w in busty.meshes[0].weights.items()
                 if b[:1] in ("左", "右") and b[1:] in ("肩", "腕", "腕捩", "ひじ", "手捩", "手首"))
    assert girdle[grown].max() < 1e-6, girdle[grown].max()


def _arm_hanging(part, deg=45.0):
    """(rest verts, verts with the left arm swung `deg` further down about its joint, the joint, the triangles): the
    arm's bones turn rigidly about the shoulder joint, the rest stay, each vertex moved by its weight on the arm."""
    m = part.meshes[0]
    V = np.asarray(m.verts, float)
    J = np.asarray(next(b for b in part.bones if b.name == "左腕").head, float)
    arm = sum((np.asarray(w, float) for b, w in m.weights.items()
               if b.startswith("左") and any(k in b for k in ("腕", "ひじ", "手", "指"))), np.zeros(len(V)))
    a = np.radians(deg)
    R = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])   # her left side down
    F = np.array([(f[0], f[i], f[i + 1]) for f in m.faces for i in range(1, len(f) - 1)])
    return V, V + arm[:, None] * ((V - J) @ R.T + J - V), J, F


def test_her_shoulders_stay_round_with_her_arm_hanging(donor):
    """Her arm swung down to hanging (45 degrees below its rest) leaves the shoulder round: its top, between her neck
    and the shoulder joint, rises at most 9 mm, and the skin over the shoulder folds no more sharply than at rest (plus
    3 degrees). Skin there half on the arm's bone swung up like the far end of a lever: the top rose 14 mm into a
    peak, folded at 50 degrees where the rest pose has 33."""
    V, P, J, F = _arm_hanging(donor)
    top = (V[:, 0] > J[0] - 0.05) & (V[:, 0] < J[0] - 0.005) & (np.abs(V[:, 1] - J[1]) < 0.05) & (V[:, 2] > J[2] - 0.03)
    assert top.sum() > 30 and (P[top, 2] - V[top, 2]).max() < 0.009, (P[top, 2] - V[top, 2]).max()
    faces_of = {}
    for i, t in enumerate(F):
        for p, q in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            faces_of.setdefault((min(p, q), max(p, q)), []).append(i)
    pairs = np.array([f for f in faces_of.values() if len(f) == 2])
    c = V[F].mean(1)
    near = (np.linalg.norm(c - J, axis=1) < 0.07) & (c[:, 2] > J[2] - 0.01) & (c[:, 0] > 0.03)
    pairs = pairs[near[pairs[:, 0]] & near[pairs[:, 1]]]

    def sharpest(X):
        n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        return np.degrees(np.arccos(np.clip((n[pairs[:, 0]] * n[pairs[:, 1]]).sum(1), -1.0, 1.0))).max()
    assert len(pairs) > 50 and sharpest(P) < sharpest(V) + 3.0, (sharpest(P), sharpest(V))


def test_the_front_of_her_shoulder_keeps_its_light_with_her_arm_hanging(donor):
    """Her right arm held as the pose stage holds an arm hanging at her side (swung down and rolled about its length:
    82.9 degrees about the axis below, measured on a built scene), the skin over the front of her shoulder, from the
    joint to 4.5 cm in towards her neck, keeps the review studio's key light (in front of her left, above): its darkest
    tenth faces the light at 0.06 or more (0.29 at rest). With none of the arm's share inboard of the joint that skin
    sank into a groove between what turns with the arm and what stays, and its darkest tenth fell to 0.02: a dark
    patch on her shoulder; with all of it there (the peak's weights) to -0.08."""
    m = donor.meshes[0]
    V = np.asarray(m.verts, float)
    J = np.asarray(next(b for b in donor.bones if b.name == "右腕").head, float)
    arm = sum((np.asarray(w, float) for b, w in m.weights.items()
               if b.startswith("右") and any(k in b for k in ("腕", "ひじ", "手", "指"))), np.zeros(len(V)))
    a, t = np.array([0.630, -0.457, 0.628]) / np.linalg.norm([0.630, -0.457, 0.628]), np.radians(82.9)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    R = np.eye(3) + np.sin(t) * K + (1.0 - np.cos(t)) * K @ K
    P = V + arm[:, None] * ((V - J) @ R.T + J - V)
    F = np.array([(f[0], f[i], f[i + 1]) for f in m.faces for i in range(1, len(f) - 1)])

    def normals(X):
        fn = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
        N = np.zeros_like(X)
        for k in range(3):
            np.add.at(N, F[:, k], fn)
        return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    N0, N1 = normals(V), normals(P)
    key = np.array([2.5, -4.0, 3.0]) / np.linalg.norm([2.5, -4.0, 3.0])          # mkmmd/blender/model/studio.py: key
    front = ((V[:, 0] > J[0]) & (V[:, 0] < J[0] + 0.045) & (V[:, 2] > J[2] - 0.015) & (V[:, 2] < J[2] + 0.03)
             & (V[:, 1] < J[1] - 0.005) & (N0[:, 1] < -0.2))
    assert front.sum() > 30 and np.percentile(N0[front] @ key, 10) > 0.2
    assert np.percentile(N1[front] @ key, 10) > 0.06, np.percentile(N1[front] @ key, 10)


def _ring_radii(parts, a, b, f, on):
    """For the vertices `on` within 8 mm of the plane across the line a-b at fraction f of the first part: their mean
    distance from that line in each part, and how many there are."""
    d = (b - a) / np.linalg.norm(b - a)
    out = []
    for i, part in enumerate(parts):
        V = np.asarray(part.meshes[0].verts, float) - a
        t = V @ d
        if i == 0:
            near = on & (np.abs(t - f * np.linalg.norm(b - a)) < 0.008)
        out.append(float(np.linalg.norm(V[near] - t[near, None] * d, axis=1).mean()))
    return out, int(near.sum())


def test_upper_arm_broadens_the_upper_arms_and_leaves_the_forearms(donor, tmp_path):
    """[body] upper_arm = [1.25, 1.1] broadens each upper arm by its girth factor (1.25 at the shoulder, 1.1 at the
    elbow, linear between) wherever the skin is wholly the arm's (from half way down: a ring there grows by 1.17, at
    two thirds by 1.15, at four fifths by 1.13); nearer the shoulder, where the skin shares the torso's fit, it still
    grows (a third of the way down by more than 1.08). The joints stay, and the forearm half way down is as it was."""
    broad = make(tmp_path, "body.upper_arm=[1.25, 1.1]")
    head = lambda part, n: np.asarray(next(b for b in part.bones if b.name == n).head, float)
    assert all(np.allclose(head(broad, n), head(donor, n)) for n in ("左腕", "左ひじ", "左手首"))
    W = donor.meshes[0].weights
    on_arm = sum(np.asarray(w, float) for b, w in W.items() if b.startswith("左") and b[1:] in ("腕", "腕捩")) > 0.95
    on_fore = sum(np.asarray(w, float) for b, w in W.items() if b.startswith("左") and b[1:] in ("ひじ", "手捩")) > 0.95
    sh, el, wr = head(donor, "左腕"), head(donor, "左ひじ"), head(donor, "左手首")
    ratio = {}
    for f in (1 / 3, 0.55, 2 / 3, 0.8):
        (r0, r1), n = _ring_radii((donor, broad), sh, el, f, on_arm)
        assert n >= 12, (f, n)
        ratio[f] = r1 / r0
    assert all(abs(ratio[f] - (1.25 - 0.15 * f)) < 0.025 for f in (0.55, 2 / 3, 0.8)), ratio
    assert ratio[1 / 3] > 1.08, ratio
    (r0, r1), n = _ring_radii((donor, broad), el, wr, 0.5, on_fore)
    assert n >= 12 and abs(r1 / r0 - 1.0) < 0.005, r1 / r0


def test_hips_and_thigh_slim_the_hips_and_thighs_and_leave_the_waist(donor, tmp_path):
    """[body] thigh = [0.85, 1.0] slims each thigh by its girth factor (0.85 at the hip joint, 1 at the knee, linear
    between: half way down, where the skin is wholly the leg's, a ring by 0.925) and [body] hips = 0.8 brings the
    torso's flesh outside the hip joints in (the hips at the joints' height narrower by more than 1.5 cm); the joints,
    the waist and the shins stay as they were."""
    slim = make(tmp_path, "body.hips=0.8", "body.thigh=[0.85, 1.0]")
    head = lambda part, n: np.asarray(next(b for b in part.bones if b.name == n).head, float)
    assert all(np.allclose(head(slim, n), head(donor, n)) for n in ("左足", "左ひざ", "左足首", "上半身"))
    W = donor.meshes[0].weights
    on_thigh = np.asarray(W["左足"], float) > 0.95
    on_shin = np.asarray(W["左ひざ"], float) > 0.95
    hip, knee, ank = head(donor, "左足"), head(donor, "左ひざ"), head(donor, "左足首")
    (r0, r1), n = _ring_radii((donor, slim), hip, knee, 0.5, on_thigh)
    assert n >= 12 and abs(r1 / r0 - 0.925) < 0.02, r1 / r0
    (r0, r1), n = _ring_radii((donor, slim), knee, ank, 0.5, on_shin)
    assert n >= 12 and abs(r1 / r0 - 1.0) < 0.005, r1 / r0

    def width(part, z):
        V = np.asarray(part.meshes[0].verts, float)
        return float(np.ptp(V[np.abs(V[:, 2] - z) < 0.005, 0]))
    assert width(donor, hip[2]) - width(slim, hip[2]) > 0.015
    waist = float(head(donor, "上半身")[2]) + 0.03
    assert width(slim, waist) == pytest.approx(width(donor, waist), abs=0.002)


def test_a_girth_list_shapes_the_leg_along_its_length(donor, tmp_path):
    """[body] shin as a list is the shins' girth at equal steps from the knee to the ankle, linear between: with [1.1,
    0.9, 1.0] a ring half way down is 0.9 of the donor's and one a quarter of the way down 1.0, where the skin is wholly
    the shin's (a soft knee, a trimmed calf); the joints and the thighs stay as they were."""
    prof = make(tmp_path, "body.shin=[1.1, 0.9, 1.0]")
    head = lambda part, n: np.asarray(next(b for b in part.bones if b.name == n).head, float)
    assert all(np.allclose(head(prof, n), head(donor, n)) for n in ("左足", "左ひざ", "左足首"))
    W = donor.meshes[0].weights
    on_shin = np.asarray(W["左ひざ"], float) > 0.95
    on_thigh = np.asarray(W["左足"], float) > 0.95
    hip, knee, ank = head(donor, "左足"), head(donor, "左ひざ"), head(donor, "左足首")
    for f, want in ((0.5, 0.9), (0.25, 1.0)):
        (r0, r1), n = _ring_radii((donor, prof), knee, ank, f, on_shin)
        assert n >= 12 and abs(r1 / r0 - want) < 0.01, (f, r1 / r0)
    (r0, r1), n = _ring_radii((donor, prof), hip, knee, 0.5, on_thigh)
    assert n >= 12 and abs(r1 / r0 - 1.0) < 0.005, r1 / r0


def test_the_skins_toon_step_sits_where_toon_edge_and_toon_soft_put_it(tmp_path):
    """[body.skin] toon_edge and toon_soft place the skin's toon ramp's step into the shade and set its width (the
    ramp's rows run from the lit white at the top to the shade at the bottom, as MMD reads it): with 0.40 and 0.25 the
    rows are white down to 0.525 of the height from the bottom and the shade (toon_shadow_multiplier) from 0.275 down,
    so a wide soft step; the default (0.5, 0.10) steps sharply between 0.55 and 0.45."""
    from PIL import Image

    for ov, (lit_from, shade_to) in (((), (0.55, 0.45)),
                                     (("body.skin.toon_edge=0.40", "body.skin.toon_soft=0.25"), (0.525, 0.275))):
        out = tmp_path / f"toon{len(ov)}"
        out.mkdir()
        part = make(out, "body.skin.toon_shadow_multiplier=[0.8, 0.6, 0.5]", *ov)
        img = np.asarray(Image.open(out / part.materials[0].toon).convert("RGB"), float)[:, 0] / 255.0
        h = len(img)
        v = 1.0 - (np.arange(h) / (h - 1))                          # 1 at the top row, 0 at the bottom row
        white = (img > 0.995).all(1)
        shade = np.abs(img - [0.8, 0.6, 0.5]).max(1) < 0.005
        assert white[v > lit_from + 0.02].all() and not white[v < lit_from - 0.04].any(), (ov, v[white].min())
        assert shade[v < shade_to - 0.02].all() and not shade[v > shade_to + 0.04].any(), (ov, v[shade].max())


DIGIT_END = {"index": ("index3", "左人指３"), "middle": ("middle3", "左中指３"), "ring": ("ring3", "左薬指３"),
             "little": ("little3", "左小指３"), "thumb": ("thumb2", "左親指２")}


def _fingertips(part):
    """Per digit of the left hand: (how far its skin runs past the tip joint, its width 3 mm short of its end) in metres,
    measured on the skin its last bone drives, along that bone."""
    m, L = part.meshes[0], part.info["landmarks"]
    V, out = np.asarray(m.verts), {}
    for f, (joint, bone) in DIGIT_END.items():
        j, tip = np.asarray(L[f"{joint}.L"], float), np.asarray(L[f"{f}_tip.L"], float)
        ln = float(np.linalg.norm(tip - j))
        q = V[np.asarray(m.weights[bone]) > 0.5] - j
        along = q @ ((tip - j) / ln)
        across = np.linalg.norm(q - along[:, None] * ((tip - j) / ln), axis=1)
        near = np.abs(along - (along.max() - 0.003)) < 0.0008
        out[f] = (float(along.max()) - ln, 2.0 * float(across[near].max()))
    return out


def test_claws_draw_the_fingertips_out_into_sharp_points(tmp_path):
    """[body] claws.point draws every fingertip out into a point: each digit's skin runs on about that far past its tip
    joint and, 3 mm short of its end, is under 60 % as wide as the round fingertip is there; with nails = false there
    are no nail plates (the dark points are the claws), and nothing off the digits' last bones moves."""
    (tmp_path / "round").mkdir()
    (tmp_path / "sharp").mkdir()
    plain = make(tmp_path / "round", "body.nails=false")
    part = make(tmp_path / "sharp", "body.nails=false", "body.claws.point=0.008")
    assert "nails" not in {m.name_en for m in part.materials} | {m.name_en for m in plain.materials}
    round_, sharp = _fingertips(plain), _fingertips(part)
    for f in DIGIT_END:
        assert 0.0065 < sharp[f][0] < 0.0095 and abs(round_[f][0]) < 0.0005, (f, sharp[f], round_[f])
        assert sharp[f][1] < 0.6 * round_[f][1], (f, sharp[f], round_[f])
    W = plain.meshes[0].weights
    last = np.max([np.asarray(W[b.replace("左", s)]) for _, b in DIGIT_END.values() for s in ("左", "右")], axis=0)
    A, B = np.asarray(plain.meshes[0].verts), np.asarray(part.meshes[0].verts)
    assert A.shape == B.shape and np.array_equal(A[last == 0.0], B[last == 0.0])


def test_mesh_body_takes_the_designed_hand_too(tmp_path):
    """Without a hand mesh the body's own designed hand is welded on at the wrists, as onto the generated arm."""
    part = make(tmp_path, 'body.hand={}')
    assert_closed_but_for_the_seam(part)
    assert "左人指３" in part.meshes[0].weights


def test_mesh_body_needs_its_asset(tmp_path):
    spec = SP.load("base:girl", ['body.source="mesh"', 'body.mesh=""'])
    with pytest.raises(BD.BuildError, match="needs `mesh`"):
        BD.run(spec, only="body", tex_dir=tmp_path)
    spec = SP.load("base:girl", ['body.source="mesh"', f'body.mesh="{tmp_path / "nowhere.npz"}"'])
    with pytest.raises(BD.BuildError, match="does not exist"):
        BD.run(spec, only="body", tex_dir=tmp_path)


@pytest.mark.parametrize("source", ["mesh", "procedural"])
def test_claws_fade_the_hands_towards_the_fingertips(tmp_path, source):
    """[body] claws paints the hands' tiles of the skin atlas: the skin colour at the wrist, the claw colour at the
    fingertips (the right hand shares the left one's tiles), and leaves the rest of the body as it was."""
    from PIL import Image
    over = [f'body.source="{source}"', 'body.claws={color = "#00ff00", start = 0.3, full = 0.9}']
    part = BD.run(SP.load("base:girl", over), only="body", tex_dir=tmp_path)[0]
    plain = BD.run(SP.load("base:girl", [f'body.source="{source}"']), only="body", tex_dir=tmp_path / "plain")[0]
    m = part.meshes[0]
    img = np.asarray(Image.open(tmp_path / part.materials[0].texture).convert("RGB"), float) / 255.0
    ref = np.asarray(Image.open(tmp_path / "plain" / plain.materials[0].texture).convert("RGB"), float) / 255.0
    V = np.asarray(m.verts)
    corners = np.array([i for f in m.faces for i in f])
    skin = np.repeat(np.asarray(m.face_mat), [len(f) for f in m.faces]) == 0
    L = part.info["landmarks"]

    def colour(k):
        u, v = m.uv[k]
        return img[int((1.0 - v) * (img.shape[0] - 1)), int(u * (img.shape[1] - 1))]
    for side in ("L", "R"):
        w = np.asarray(L[f"wrist.{side}"], float)
        out = w - np.asarray(L[f"elbow.{side}"], float)
        d = np.linalg.norm(V[corners] - w, axis=1)
        hand = skin & ((V[corners] - w) @ out > 0) & (d < 0.25)         # beyond the wrist and near it: the hand
        d = np.where(hand, d, np.nan)
        tip = int(np.nanargmax(d))
        assert colour(tip)[1] > 0.9 and colour(tip)[0] < 0.2           # green at the fingertip
        near = int(np.nanargmin(np.where(d > 0.01, d, np.nan)))
        c = colour(near)
        assert c[0] > 0.8 and c[1] - c[0] < 0.05                          # skin by the wrist
    changed = np.abs(img - ref).max(2) > 0.02
    assert 0 < changed.mean() < 0.4                         # the hands' tiles only (up to a third of the atlas)
