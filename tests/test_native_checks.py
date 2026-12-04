"""mk's expression namespace on the scene interface (mkmmd.blender.ops_core: Space) and the scene `mk check` / `mk q`
read (mkmmd.native.checks), with no Blender: the columns' arithmetic against mathutils' recorded bits, the columns
against the frame-by-frame evaluation on a scene of plain data, the cut's cameras, the rule picking the scene."""
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mkmmd import scn
from mkmmd.blender import ops_core as OC
from mkmmd.native import checks as NC

DATA = Path(__file__).parent / "data" / "native_checks_vecops.json"
F32 = np.float32


# ---------------------------------------------------------------- the columns' arithmetic: mathutils' bits
@pytest.fixture(scope="module")
def cases():
    c = json.loads(DATA.read_text())
    A = OC.Vec(np.array([x["a"] for x in c], F32))
    B = OC.Vec(np.array([x["b"] for x in c], F32))
    K = OC.Num(np.array([x["k"] for x in c], float))
    return c, A, B, K


@pytest.mark.parametrize("key, fn", [
    ("sub", lambda A, B, K: A - B), ("add", lambda A, B, K: A + B), ("neg", lambda A, B, K: -A),
    ("mul", lambda A, B, K: A * K), ("rmul", lambda A, B, K: K * A), ("div", lambda A, B, K: A / K),
    ("cross", lambda A, B, K: A.cross(B)), ("dot", lambda A, B, K: A.dot(B)), ("matdot", lambda A, B, K: A @ B),
    ("len", lambda A, B, K: A.length)])
def test_column_arithmetic_is_mathutils_to_the_bit(cases, key, fn):
    c, A, B, K = cases
    got = fn(A, B, K).a
    want = np.array([x[key] for x in c], got.dtype)
    assert np.array_equal(got, want), f"{key}: {(got != want).reshape(len(c), -1).any(1).sum()} of {len(c)} differ"


# ---------------------------------------------------------------- a scene of plain data
class _Bones(list):
    def __contains__(self, name):
        return any(b.name == name for b in self)

    def __getitem__(self, k):
        return next(b for b in self if b.name == k) if isinstance(k, str) else list.__getitem__(self, k)


class _Objects(dict):
    def __iter__(self):
        return iter(self.values())


class _Scene(scn.Scene):
    """Two bones on an armature, a ball, two cameras switched by markers: every value a seeded function of the frame."""

    def __init__(self):
        bones = _Bones(SimpleNamespace(name=n, parent=None) for n in ("arm_L", "hand_L"))
        self.arm = SimpleNamespace(name="Arm", type="ARMATURE", parent=None, pose=SimpleNamespace(bones=bones))
        mk = lambda n, t: SimpleNamespace(name=n, type=t, parent=None)   # noqa: E731
        self.objects = _Objects({o.name: o for o in (self.arm, mk("ball", "MESH"), mk("camA", "CAMERA"),
                                                     mk("camB", "CAMERA"))})
        marks = [SimpleNamespace(frame=10, camera=self.objects["camA"]), SimpleNamespace(frame=14, camera=self.objects["camB"])]
        self._scene = SimpleNamespace(objects=self.objects, timeline_markers=marks, camera=self.objects["camA"],
                                      get=lambda k, d=None: d, render=SimpleNamespace(resolution_x=100, resolution_y=50))
        self.samples = 0

    @property
    def scene(self):
        return self._scene

    @property
    def frame_current(self):
        return 10

    @staticmethod
    def _m(name, frames):
        out = np.zeros((len(frames), 4, 4), F32)
        for i, f in enumerate(frames):
            r = np.random.default_rng(abs(hash((name, float(f)))) % 2 ** 32)
            q, _ = np.linalg.qr(r.normal(size=(3, 3)))
            out[i, :3, :3] = q * r.uniform(0.5, 2)
            out[i, :3, 3] = r.uniform(-3, 3, 3)
            out[i, 3, 3] = 1
        return out

    def sample(self, req, frames, memo=None, then=None, scoped=True):
        self.samples += 1
        d = req.describe()
        world = {o: self._m(o, frames) for o in d["world"]}
        bones = {}
        for a, names, *_ in d["bones"]:
            names = names or ["arm_L", "hand_L"]
            M = np.stack([self._m(a + n, frames) for n in names], 1)
            bones[a] = scn.Bones(names, M, M[..., :3, 3].copy(), (M[..., :3, 3] + M[..., :3, 1]).astype(F32))
        hidden = {o: np.asarray(frames) % 2 == 0 for o in d["hidden"]}
        return scn.Sample(frames, world, bones, {}, hidden, {})

    def view(self, cam, frames, points, size=None):
        W = self._m(cam.name, frames).astype(float)
        return np.einsum("fij,fj->fi", W[:, :3, :3], np.asarray(points, float)) + size[0] * 1e-3


@pytest.fixture
def space():
    sc = scn.use(_Scene())
    return OC.Space(sc, list(range(8, 18)), "Arm", {"fps": 30.0, "frame0": 10, "outputs": []})


EXPRS = ['bone("hand_L").head', 'bone("hand_L").tail', 'bone("hand_L").center', 'bone("hand_L").length',
         'bone("arm_L").matrix', 'bone("arm_L").matrix @ bone("hand_L").head', 'obj("ball").loc',
         'dist(bone("hand_L").head, obj("ball").loc)', 'dist(obj("ball").loc, (0.1, 0.2, 0.3))',
         '(bone("hand_L").head - obj("ball").loc).length * 1000', 'bone("hand_L").head.z - 0.5 * t',
         'obj("ball").loc.cross(bone("hand_L").tail) / 3', 'bone("hand_L").head @ obj("ball").loc',
         'obj("ball").visible', 'frame', 't', '[bone("hand_L").head, obj("ball").loc]', 'cam().loc',
         'screen(bone("hand_L").head)', 'obj("ball").matrix[1]', 'bone("hand_L").head.x > obj("ball").loc.x']


@pytest.mark.parametrize("expr", EXPRS)
def test_columns_give_the_frame_by_frame_values(space, expr):
    cols = space.values(expr)
    assert space.vectorised == 1, f"{expr} fell back to frame by frame"
    rows = []
    for i in range(space.F):
        v = eval(compile(expr, "<t>", "eval"), space.row(i))  # noqa: S307
        rows.append(v)
    as_list = lambda v: (np.asarray([as_list(x) for x in v]) if isinstance(v, (list, tuple))  # noqa: E731
                         else np.asarray(tuple(v) if hasattr(v, "__len__") else v))
    for i, (a, b) in enumerate(zip(cols, rows)):
        assert np.array_equal(as_list(a), as_list(b)), f"{expr} on frame {space.frames[i]}: {a} against {b}"


@pytest.mark.parametrize("expr", ['angle(bone("hand_L").head, obj("ball").loc)', 'bone("hand_L").dir',
                                  'bone("arm_L").quat', 'max(obj("ball").loc.x, 0)', 'cam()',
                                  'math.degrees(bone("hand_L").head.z)'])
def test_other_forms_are_evaluated_frame_by_frame_from_one_sample(space, expr):
    vals = space.values(expr)
    assert space.per_frame == 1 and len(vals) == space.F
    assert space.sc.samples <= 1                        # the rows come from one sample (cam() needs none), no call a frame


def test_one_sample_reads_every_expression(space):
    for e in EXPRS[:8]:
        space.want(e)
    for e in EXPRS[:8]:
        space.values(e)
    assert space.sc.samples == 1


def test_the_cuts_camera_is_the_last_marker_at_or_before_the_frame(space):
    cams = OC.active_cameras(space.sc, [8, 10, 13, 14, 20])
    assert [c.name for c in cams] == ["camA", "camA", "camA", "camB", "camB"]


def test_an_unknown_bone_is_the_frame_by_frame_error(space):
    with pytest.raises(KeyError, match="nope"):
        space.values('bone("nope").head')


# ---------------------------------------------------------------- which scene
def test_the_scene_is_the_native_build_s_when_it_is_newer(tmp_path):
    blend = tmp_path / "build" / "x.blend"
    scene = tmp_path / "build" / "x.scene"
    proj = SimpleNamespace(blend=blend)
    assert NC.scene_for(None, proj) == blend                          # nothing built: the .blend named
    blend.parent.mkdir()
    blend.write_bytes(b"")
    assert NC.scene_for(None, proj) == blend
    scene.mkdir()
    (scene / "scene.json").write_text("{}")
    (scene / "build.json").write_text("{}")
    os.utime(blend, (time.time() - 10, time.time() - 10))
    assert NC.scene_for(None, proj) == scene and NC.is_scene_file(scene)
    os.utime(blend, (time.time() + 10, time.time() + 10))
    assert NC.scene_for(None, proj) == blend                          # a Blender build after it
    assert NC.scene_for(str(scene), proj) == scene                    # named: taken as given


# ---------------------------------------------------------------- the rays' culls
def _rot(rng, n):
    q = rng.normal(size=(n, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def test_a_ray_enters_a_box_from_outside_at_its_face_from_inside_at_once_and_never_past_its_reach():
    lo, hi = np.array([[0.0, 0, 0]] * 4), np.array([[1.0, 1, 1]] * 4)
    O = np.array([[-1.0, 0.5, 0.5], [0.5, 0.5, 0.5], [-1.0, 0.5, 0.5], [-1.0, 2.0, 0.5]])
    D = np.array([[1.0, 0, 0], [0, 0, 1.0], [1.0, 0, 0], [1.0, 0, 0]])
    got = NC._entry(lo, hi, O, D, np.array([5.0, 5.0, 0.5, 5.0]))
    assert got.tolist() == [1.0, 0.0, np.inf, np.inf]


def test_the_bones_bound_holds_a_linear_blend_skin_on_every_frame():
    """`_Ob.bone_bounds`: each bone's box of its vertices (in its rest space, keys' reach added) carried by its posed
    matrix holds every vertex the weights blend from those bones, and the union holds the mesh."""
    rng = np.random.default_rng(3)
    F, B, V = 20, 4, 300
    rest = np.tile(np.eye(4), (B, 1, 1))
    rest[:, :3, :3], rest[:, :3, 3] = _rot(rng, B), rng.normal(size=(B, 3))
    co = rng.normal(size=(V, 3)).astype(np.float32)
    w = rng.uniform(size=(V, B)) * (rng.uniform(size=(V, B)) < 0.5)
    w[:5] = 0.0                                                       # five vertices no bone moves
    ob = NC._Ob.__new__(NC._Ob)
    ob.V, ob.bone_names, ob.rest_inv = co, [f"b{k}" for k in range(B)], np.linalg.inv(rest)
    ob.vid, ob.col = np.nonzero(w)
    ob.free = ~(w > 0).any(1)
    A = np.tile(np.eye(4), (F, 1, 1))
    A[:, :3, 3] = rng.normal(size=(F, 3))
    P = np.tile(np.eye(4), (F, B, 1, 1))
    P[..., :3, :3], P[..., :3, 3] = _rot(rng, F * B).reshape(F, B, 3, 3), rng.normal(size=(F, B, 3))
    reach = np.zeros(V)
    bb, parts = ob.bone_bounds(A, A, P, reach)                         # the object at the armature's place
    M = A[:, None] @ P @ ob.rest_inv[None]                             # rest to posed world, per bone
    each = np.einsum("fbij,vj->fbvi", M[..., :3, :3], co.astype(float)) + M[..., None, :3, 3]
    n = w / np.where(w.sum(1, keepdims=True) > 0, w.sum(1, keepdims=True), 1.0)
    posed = np.einsum("vb,fbvi->fvi", n, each)
    posed[:, ob.free] = (A[:, None, :3, :3] @ co[ob.free].astype(float)[None, :, :, None])[..., 0] + A[:, None, :3, 3]
    assert (posed >= bb[:, None, 0] - 1e-9).all() and (posed <= bb[:, None, 1] + 1e-9).all()
    for v in range(5, V):                                              # inside the hull of its own bones' boxes
        mine = np.flatnonzero(w[v] > 0)
        if len(mine):
            lo, hi = parts[:, mine, 0].min(1), parts[:, mine, 1].max(1)
            assert ((posed[:, v] >= lo - 1e-9) & (posed[:, v] <= hi + 1e-9)).all()


def test_the_clearance_of_many_frames_at_once_is_frame_by_frame_s_to_the_bit():
    from mkmmd.checks import motion
    rng = np.random.default_rng(1)
    Fk, K, m = 12, 5, 90
    Ws = [{"sphere": (rng.normal(size=(K, 3)), rng.uniform(0.01, 0.2, K)),
           "capsule": (rng.normal(size=(K, 3)), rng.normal(size=(K, 3)), rng.uniform(0.01, 0.2, K)),
           "box": (rng.normal(size=(K, 3)), _rot(rng, K), rng.uniform(0.05, 0.5, (K, 3)), rng.uniform(0, 0.03, K))}
          for _ in range(Fk)]
    fr = np.sort(rng.integers(0, Fk, m))
    lo = rng.normal(size=(m, 3))
    hi = lo + rng.uniform(0.01, 1.0, (m, 3))
    want = np.concatenate([motion.body_gaps(Ws[k], lo[fr == k], hi[fr == k]) for k in np.unique(fr)])
    assert np.array_equal(motion.body_gaps_rows(Ws, fr, lo, hi), want)
