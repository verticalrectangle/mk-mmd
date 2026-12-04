"""mkr-rig through its C interface (`mkmmd.native.rig`): the evaluator's little scenes against Blender's truth dumps,
F-curves against Blender's `FCurve.evaluate` cases, the errors, and (when its scene file exists) the bench."""

import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from mkmmd.native import rig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "mkr" / "mkr-rig" / "tests" / "data"
BENCH = Path.home() / "mk-scratch" / "native" / "scenes" / "bench13"


def data_files(folder: str, stem: str = "*") -> list[Path]:
    """The data folder's `<stem>.json` and `<stem>.json.gz` files, by name."""
    d = DATA / folder
    return sorted([*d.glob(f"{stem}.json"), *d.glob(f"{stem}.json.gz")], key=lambda p: p.name)


def load_data(path: Path):
    """A data file's JSON, gzip or plain."""
    return json.loads(gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text())
BENCH_TRUTH = Path.home() / "mk-scratch" / "native" / "truth" / "bench13"
TOL = 2e-5
FAR = 50.0

if not rig.library_path().is_file():
    pytest.skip(f"mkr-rig's library is not built ({rig.library_path()})", allow_module_level=True)


def truth(d: Path) -> dict:
    t = json.loads((d / "truth.json").read_text())

    def arr(spec):
        return np.fromfile(d / spec["file"], dtype="<f4").reshape(spec["shape"]).astype(np.float64)

    out = {
        "frames": arr(t["frames"]),
        "objects": t["objects"]["names"],
        "matrix_world": arr(t["objects"]["matrix_world"]).reshape(-1, len(t["objects"]["names"]), 4, 4),
        "hide_render": arr(t["objects"]["hide_render"]),
        "armatures": {a["name"]: (a["bones"], a) for a in t["armatures"]},
        "shape_keys": {k["name"]: k for k in t["shape_keys"]},
        "influences": t["influences"],
    }
    out["arr"] = arr
    return out


def cases():
    return sorted(p.name for p in (DATA / "eval").iterdir() if (p / "scene" / "scene.json").is_file())


@pytest.mark.parametrize("case", cases())
def test_scene_against_blender(case):
    d = DATA / "eval" / case
    tr = truth(d / "truth")
    sc = rig.open(d / "scene")
    arms = {a: bones for a, (bones, _) in tr["armatures"].items()}
    s = sc.sampler(objects=tr["objects"], armatures=arms)
    assert s.scoped
    got = s.sample(tr["frames"])
    for i, o in enumerate(s.outputs[0]["ik"]):
        if not o:
            np.testing.assert_allclose(got["objects"][:, i], tr["matrix_world"][:, i], rtol=0, atol=TOL,
                                       err_msg=f"{case}: {tr['objects'][i]}")
    # An armature outside the depsgraph keeps a saved pose the scene file does not hold: named, not compared.
    held = {u.split("'")[1] for u in s.unsupported if u.startswith("armature '")}
    for name, (bones, spec) in tr["armatures"].items():
        if name in held:
            continue
        want = tr["arr"](spec).reshape(-1, len(bones), 4, 4)
        ik = next(o["ik"] for o in s.outputs if o.get("name") == name)
        keep = ~np.array(ik, dtype=bool)
        np.testing.assert_allclose(got["bones"][name][:, keep], want[:, keep], rtol=0, atol=TOL, err_msg=f"{case}: {name}")

    # The whole evaluator: shape keys, hide_render, and the matrices bit for bit the scoped evaluator's.
    w = sc.sampler(objects=tr["objects"], armatures=arms, shape_keys=list(tr["shape_keys"]),
                   hide_render=tr["objects"])
    assert not w.scoped
    whole = w.sample(tr["frames"])
    assert np.array_equal(whole["objects"], got["objects"])
    for name in arms:
        assert np.array_equal(whole["bones"][name], got["bones"][name])
    assert np.array_equal(whole["hide_render"], tr["hide_render"] != 0)
    for name, spec in tr["shape_keys"].items():
        np.testing.assert_allclose(whole["shape_keys"][name], tr["arr"](spec), rtol=0, atol=TOL, err_msg=f"{case}: {name}")


def test_slots_keyed_influence():
    """A constraint's keyed influence read as a slot, scoped, against the truth dump's influences."""
    d = DATA / "eval" / "keyed_influence"
    tr = truth(d / "truth")
    sc = rig.open(d / "scene")
    entries = tr["influences"]["entries"]
    assert entries
    slots = []
    for e in entries:
        path = (f'pose.bones["{e["bone"]}"].' if e["bone"] else "") + f'constraints["{e["constraint"]}"].influence'
        slots.append(("objects", e["owner"], path, 0))
    s = sc.sampler(slots=slots)
    assert s.scoped
    got = s.sample(tr["frames"])["slots"]
    np.testing.assert_allclose(got, tr["arr"](tr["influences"]), rtol=0, atol=TOL)


def scene_parts(d: Path):
    text = (d / "scene.json").read_bytes()
    arrays = json.loads(text)["arrays"]
    keys = {k: np.fromfile(d / a["file"], dtype=a["dtype"]).reshape(a["shape"]) for k, a in arrays.items()}
    return text, keys


def test_open_parts_borrows_and_agrees():
    d = DATA / "eval" / "keyed_influence" / "scene"
    text, keys = scene_parts(d)
    a = rig.open_parts(text, keys)
    assert a._keep[0][0].ctypes.data == keys["key_frame"].ctypes.data  # borrowed, not copied
    del keys  # the scene keeps the arrays alive
    b = rig.open(d)
    tr = truth(d.parent / "truth")
    req = {"objects": tr["objects"], "armatures": list(tr["armatures"]), "hide_render": tr["objects"]}
    fa, fb = a.sample(tr["frames"], **req), b.sample(tr["frames"], **req)
    assert np.array_equal(fa["objects"], fb["objects"])
    assert np.array_equal(fa["hide_render"], fb["hide_render"])
    for k in fb["bones"]:
        assert np.array_equal(fa["bones"][k], fb["bones"][k])


def fcurve_cases():
    out = []
    for p in data_files("fcurve"):
        out.extend(load_data(p)["cases"])
    assert out
    return out


def curve_arrays(c):
    k = np.array([row[:6] for row in c["keys"]], dtype=np.float64).reshape(-1, 6)
    interp = np.array([rig.INTERPOLATION[row[6]] for row in c["keys"]], dtype=np.uint8)
    return k[:, 0], k[:, 1], interp, k[:, 2:6]


def test_curves_against_blender():
    cs = fcurve_cases()
    singles = []
    for c in cs:
        fr, va, ip, h = curve_arrays(c)
        got = rig.curve_eval(fr, va, ip, c["frames"], handles=h, extrapolation=c["extrapolation"],
                             discrete=c["discrete"], integer=c["integer"])
        want = np.array(c["values"])
        scale = max(np.ptp(np.concatenate([want, va])), 1.0)
        assert np.abs(got - want).max(initial=0) / scale <= 2e-5, c["name"]
        singles.append(got)
    # The batch form: every case at once, each at its own frames, the same numbers.
    parts = [curve_arrays(c) for c in cs]
    ks = np.concatenate([[0], np.cumsum([len(p[0]) for p in parts])])
    ss = np.concatenate([[0], np.cumsum([len(c["frames"]) for c in cs])])
    got = rig.curves_eval(
        ks, np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]), np.concatenate([c["frames"] for c in cs]), sample_start=ss,
        handles=np.concatenate([p[3] for p in parts]),
        extrapolation=[rig.EXTRAPOLATION[c["extrapolation"]] for c in cs],
        discrete=[c["discrete"] for c in cs], integer=[c["integer"] for c in cs])
    assert np.array_equal(got, np.concatenate(singles))


def test_curves_batch():
    """60,000 Bezier curves of 30 keys, each at 30 frames: the batch equals one curve alone (timing printed)."""
    rng = np.random.default_rng(1)
    nc, nk = 60_000, 30
    fr = np.tile(np.arange(nk, dtype=np.float64) * 4.0, nc)
    va = rng.normal(size=nc * nk)
    h = np.stack([fr - 1.0, va, fr + 1.0, va], axis=1)
    ks = np.arange(nc + 1, dtype=np.uint64) * nk
    at = np.linspace(-2.0, 4.0 * nk, 30)
    rig.curves_eval(ks[:2], fr[:nk], va[:nk], 2, at, handles=h[:nk])  # warm
    t = time.perf_counter()
    out = rig.curves_eval(ks, fr, va, 2, at, handles=h)
    dt = time.perf_counter() - t
    print(f"curves_eval: {nc} curves x {len(at)} frames in {dt * 1e3:.1f} ms")
    assert out.shape == (nc, len(at))
    i = 12345
    one = rig.curve_eval(fr[i * nk:(i + 1) * nk], va[i * nk:(i + 1) * nk], 2, at, handles=h[i * nk:(i + 1) * nk])
    assert np.array_equal(out[i], one)


def test_errors():
    sc = rig.open(DATA / "eval" / "cross_armature" / "scene")
    with pytest.raises(rig.RigError, match="no object 'nope'"):
        sc.sampler(objects=["nope"])
    with pytest.raises(rig.RigError, match="no bone 'nope'"):
        sc.sampler(armatures={"RigA": ["nope"]})
    with pytest.raises(rig.RigError, match="nothing animates or drives"):
        sc.sampler(slots=[("objects", "RigA", "location", 0)])
    with pytest.raises(rig.RigError, match="scene.json"):
        rig.open(DATA / "eval")
    with pytest.raises(rig.RigError, match="without handles"):
        rig.curve_eval([1, 2], [0, 1], [2, 2], [1.5])
    with pytest.raises(rig.RigError, match="easing"):
        rig.curve_eval([1, 2], [0, 1], [12, 1], [1.5])
    with pytest.raises(rig.RigError, match="curve 1.*not sorted"):
        rig.curves_eval([0, 2, 4], [1, 2, 3, 2], [0, 1, 0, 1], 1, [1.5])
    text, keys = scene_parts(DATA / "eval" / "cross_armature" / "scene")
    keys["key_value"] = keys["key_value"][:-1]
    with pytest.raises(rig.RigError, match="key_value"):
        rig.open_parts(text, keys)
    s = sc.sampler(objects=["RigA"])
    with pytest.raises(rig.RigError, match="outputs given"):
        rig._check(rig.lib().mkr_rig_sample(s._h, None, 0, None, None, 0))


@pytest.mark.skipif(not (BENCH / "scene.json").is_file(), reason="no bench scene file")
def test_bench_one_armature_every_frame():
    t = time.perf_counter()
    sc = rig.open(BENCH)
    t_open = time.perf_counter() - t
    j = json.loads((BENCH / "scene.json").read_text())
    arms = [o["name"] for o in j["objects"] if o["type"] == "ARMATURE" and o.get("in_scene", True)]
    arm = max(arms, key=lambda a: len(next(o for o in j["objects"] if o["name"] == a)["pose"]["bones"]))
    frames = np.arange(j["scene"]["frame_start"], j["scene"]["frame_end"] + 1, dtype=np.float64)
    t = time.perf_counter()
    s = sc.sampler(objects=[arm], armatures=[arm])
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    got = s.sample(frames)
    t_sample = time.perf_counter() - t
    bones = got["bones"][arm]
    print(f"bench: open {t_open:.3f} s; sampler (scoped) {t_build:.3f} s; {arm}: {bones.shape[1]} bones x "
          f"{len(frames)} frames {t_sample:.3f} s")
    # The whole evaluator (`mkr-rig check`'s) gives the same numbers, bit for bit.
    whole = sc.sampler(objects=[arm], armatures=[arm], hide_render=[arm]).sample(frames)
    assert np.array_equal(whole["bones"][arm], bones)
    assert np.array_equal(whole["objects"], got["objects"])
    if not (BENCH_TRUTH / "truth.json").is_file():
        return
    tr = truth(BENCH_TRUTH)
    names, spec = tr["armatures"][arm]
    assert np.array_equal(tr["frames"], frames)
    out = next(o for o in s.outputs if o["kind"] == "bones")
    assert out["names"] == names
    want = tr["arr"](spec).reshape(len(frames), len(names), 4, 4)
    world = np.einsum("fij,fbj->fbi", got["objects"][:, 0], bones[:, :, :, 3])[..., :3]
    far = np.abs(world).max(axis=-1) >= FAR
    ik = np.array(out["ik"], dtype=bool)[None, :].repeat(len(frames), 0)
    err = np.abs(bones - want).max(axis=(-1, -2))
    # `mkr-rig check`'s tolerances: 2e-5 near the origin, 2e-4 far; IK-moved 2e-4 near, 5e-4 far.
    print(f"bench: largest difference from Blender: near {err[~far & ~ik].max(initial=0):.2e}, "
          f"far {err[far & ~ik].max(initial=0):.2e}, IK {err[ik].max(initial=0):.2e}")
    assert err[~far & ~ik].max(initial=0) <= 2e-5
    assert err[far & ~ik].max(initial=0) <= 2e-4


SKIN_BENCH = Path.home() / "mk-scratch" / "native" / "skin" / "bench"


def test_mesh_counts_and_skin_errors():
    assert rig.mesh_counts(DATA / "skin" / "mesh_body") == (90, 176)
    with pytest.raises(rig.RigError):
        rig.mesh_counts(DATA / "skin" / "nope")
    sc = rig.open(DATA / "eval" / "cross_armature" / "scene")
    with pytest.raises(rig.RigError, match="not a mesh"):
        sc.skin("RigA", DATA / "skin" / "mesh_body")


@pytest.mark.skipif(not (BENCH / "scene.json").is_file() or not (SKIN_BENCH / "frames.json").is_file(),
                    reason="no bench scene file or skin dumps")
def test_bench_skin_against_blender():
    """The bench's skinned meshes on a dozen frames, the evaluator feeding them, against Blender's evaluated meshes:
    positions, bound boxes, corner normals; then one on 300 frames, timed."""
    fr = json.loads((SKIN_BENCH / "frames.json").read_text())
    sc = rig.open(BENCH)
    frames = np.array(fr["frames"], dtype=np.float64)
    for name in fr["objects"]:
        t = time.perf_counter()
        sk = sc.skin(name, SKIN_BENCH / f"mesh_{name}")
        t_build = time.perf_counter() - t
        t = time.perf_counter()
        got = sk.evaluate(frames, world=True, bound_box=True, corner_normals=True)
        dt = time.perf_counter() - t
        pos = got["positions"]
        want = np.fromfile(SKIN_BENCH / f"blender_{name}.positions.f32", dtype="<f4").reshape(pos.shape)
        wbox = np.fromfile(SKIN_BENCH / f"blender_{name}.bound_box.f32", dtype="<f4").reshape(got["bound_box"].shape)
        wnrm = np.fromfile(SKIN_BENCH / f"blender_{name}.normals.f32", dtype="<f4").reshape(got["corner_normals"].shape)
        err, berr = np.abs(pos - want).max(), np.abs(got["bound_box"] - wbox).max()
        nerr = np.linalg.norm(got["corner_normals"] - wnrm, axis=-1)
        print(f"skin {name}: {sk.vertex_count} vertices, {sk.corner_count} corners; built {t_build:.3f} s; "
              f"{len(frames)} frames {dt:.3f} s; positions within {err:.1e}, box {berr:.1e}; corner normals: "
              f"{(nerr > 1e-4).mean():.2%} beyond 1e-4, median {np.median(nerr):.1e}")
        assert err <= 1e-4 and berr <= 1e-4
        assert np.median(nerr) <= 1e-5
        assert np.array_equal(sk.positions(frames[:2]), pos[:2])
        assert np.array_equal(sk.bound_box(frames[1:3]), got["bound_box"][1:3])
        assert got["world"].shape == pos.shape and got["world"].dtype == np.float64
    name = max(fr["objects"], key=lambda n: rig.mesh_counts(SKIN_BENCH / f"mesh_{n}")[0] if
               rig.mesh_counts(SKIN_BENCH / f"mesh_{n}")[0] < 100_000 else 0)
    sk = sc.skin(name, SKIN_BENCH / f"mesh_{name}")
    many = np.arange(1.0, 301.0)
    t = time.perf_counter()
    pos = sk.positions(many)
    print(f"skin {name}: {sk.vertex_count} vertices x {len(many)} frames {time.perf_counter() - t:.3f} s")
    # A BVH of one frame's polygons: the nearest point to each vertex is the vertex itself.
    t = time.perf_counter()
    tree = sk.bvh(many[0])
    t_tree = time.perf_counter() - t
    t = time.perf_counter()
    near = tree.find_nearest_many(pos[0].astype(np.float64))
    print(f"bvh: {tree.triangle_count} triangles built {t_tree * 1e3:.1f} ms; {len(pos[0])} find_nearest "
          f"{(time.perf_counter() - t) * 1e3:.1f} ms")
    assert (near["index"] >= 0).all() and np.abs(near["distance"]).max() < 1e-5


def bvh_cases():
    return data_files("skin", "bvh_*")


def on_an_edge(x, verts, polys) -> bool:
    for p in polys:
        a = verts[p]
        b = np.roll(a, -1, axis=0)
        t = np.clip(np.einsum("ij,ij->i", x - a, b - a) / np.einsum("ij,ij->i", b - a, b - a), 0, 1)
        if (np.linalg.norm(a + (b - a) * t[:, None] - x, axis=1) < 1e-6).any():
            return True
    return False


@pytest.mark.parametrize("path", bvh_cases(), ids=lambda p: p.name.split(".")[0])
def test_bvh_against_blender(path):
    """`BVHTree.FromPolygons`' answers recorded from Blender; where ours differ: a tie on another polygon at the
    same distance, or a ray grazing an edge (`tests/skin.rs`' rules)."""
    c = load_data(path)
    verts = np.array(c["vertices"], dtype=np.float64).reshape(-1, 3)
    polys = [np.array(p) for p in c["polygons"]]
    tree = rig.Bvh(verts, None, np.array(c["polygons"])) if c["all_triangles"] else rig.Bvh.from_polygons(verts, c["polygons"])
    for kind, qs in (("nearest", c["nearest"]), ("rays", c["rays"])):
        if not qs:
            continue
        lim = [np.inf if q["distance"] is None else q["distance"] for q in qs]
        if kind == "nearest":
            got = tree.find_nearest_many([q["point"] for q in qs], lim)
        else:
            got = tree.ray_cast_many([q["origin"] for q in qs], [q["direction"] for q in qs], lim)
        for i, q in enumerate(qs):
            w, hit = q["hit"], got["index"][i] >= 0
            if w is None and not hit:
                pass
            elif w is not None and hit and got["index"][i] == w["index"]:
                d = max(np.abs(got["location"][i] - w["location"]).max(), np.abs(got["normal"][i] - w["normal"]).max(),
                        abs(got["distance"][i] - w["distance"]))
                assert d <= 2e-5, f"{kind} {i}"
            elif w is not None and hit and abs(got["distance"][i] - w["distance"]) < 1e-6:
                pass  # a tie
            elif kind == "rays" and w is not None and on_an_edge(np.array(w["location"]), verts, polys):
                pass  # grazing
            elif kind == "rays" and w is None and hit and on_an_edge(got["location"][i], verts, polys):
                pass
            else:
                raise AssertionError(f"{path.stem} {kind} {i}: ours {got['index'][i]}, Blender's {w}")
        single = tree.find_nearest(qs[0]["point"], lim[0]) if kind == "nearest" else \
            tree.ray_cast(qs[0]["origin"], qs[0]["direction"], lim[0])
        assert (single[2] if single[2] is not None else -1) == got["index"][0]


def handle_cases():
    out = []
    for p in data_files("handles"):
        out.extend(load_data(p)["cases"])
    assert out
    return out


def cyclic(c) -> bool:
    """`handles::Ends::new`'s rule on the case's first modifier."""
    m = c["mods"][0] if c["mods"] and c["mods"][0]["type"] == "CYCLES" else None
    rep = ("REPEAT", "REPEAT_OFFSET")
    return bool(m and m["mode_before"] in rep and m["mode_after"] in rep and m["cycles_before"] == 0
                and m["cycles_after"] == 0 and not m["use_restricted_range"] and not m["mute"] and not m["use_influence"])


def test_handles_against_blender():
    """`FCurve.update()` recorded from Blender: keys exactly as it leaves them; handles within 2e-5 relative beyond
    one 32-bit step (`tests/handles.rs`' measure); the build's curves in one batch, the rest one by one (a case the
    module does not implement is refused by name)."""
    f32 = lambda a: np.asarray(a, dtype=np.float32).astype(np.float64)  # noqa: E731
    batch, refused, worst = [], 0, 0.0
    for c in handle_cases():
        b, a = c["in"], c["out"]
        src, fr = rig.normalise_keys(f32(b["f"]))
        assert np.array_equal(fr, f32(a["f"])), c["name"]
        d = fr - f32(b["f"])[src]
        k = {"f": fr, "v": f32(b["v"])[src], "lt": np.array(b["lt"], np.uint8)[src],
             "rt": np.array(b["rt"], np.uint8)[src],
             "h": np.stack([f32(f32(b["lx"])[src] + d), f32(b["ly"])[src], f32(f32(b["rx"])[src] + d),
                            f32(b["ry"])[src]], axis=1)}
        if c["family"] in ("build", "insert"):
            batch.append((c, k))
            continue
        try:
            h = rig.recalc_handles(k["f"], k["v"], k["lt"], k["rt"], c["smoothing"], c["extrapolation"], cyclic(c),
                                   handles=k["h"])
        except rig.RigError as e:
            assert "not implemented" in str(e), c["name"]
            refused += 1
            continue
        worst = max(worst, handle_error(k, h, a))
    ks = np.concatenate([[0], np.cumsum([len(k["f"]) for _, k in batch])])
    cat = lambda n: np.concatenate([k[n] for _, k in batch])  # noqa: E731
    h = rig.recalc_handles_many(ks, cat("f"), cat("v"), cat("lt"), cat("rt"), cat("h"),
                                [c["smoothing"] for c, _ in batch], [c["extrapolation"] for c, _ in batch],
                                [cyclic(c) for c, _ in batch])
    for i, (c, k) in enumerate(batch):
        worst = max(worst, handle_error(k, h[ks[i]:ks[i + 1]], c["out"]))
    print(f"handles: {len(batch)} build curves in a batch, the rest one by one, {refused} refused; "
          f"largest difference {worst:.1e}")
    assert worst <= 2e-5 and len(batch) > 50


def handle_error(k, h, a) -> float:
    n = len(k["f"])
    rng = k["v"].max() - k["v"].min()
    b = np.stack([a["lx"], a["ly"], a["rx"], a["ry"]], axis=1)
    b32 = np.abs(b).astype(np.float32)
    ulp = np.nextafter(b32, np.float32(np.inf)).astype(np.float64) - b32
    gaps = np.diff(k["f"])
    gl = np.concatenate([[gaps[0] if n > 1 else 1.0], gaps]) if n > 1 else np.ones(1)
    gr = np.concatenate([gaps, [gl[-1]]]) if n > 1 else gl
    scale = np.stack([gl, np.maximum(rng, np.abs(b[:, 1] - k["v"])), gr, np.maximum(rng, np.abs(b[:, 3] - k["v"]))], 1)
    d = np.maximum(np.abs(h - b) - ulp, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        e = np.where(d == 0, 0.0, d / scale)
    return float(e.max(initial=0))


def test_handles_batch_speed():
    """60,000 curves of 30 keys (CONT_ACCEL, AUTO_CLAMPED: the build's), on all cores."""
    rng = np.random.default_rng(3)
    nc, nk = 60_000, 30
    fr = np.tile(np.cumsum(rng.integers(1, 12, nk)).astype(np.float64), nc)
    va = rng.normal(size=nc * nk).astype(np.float32).astype(np.float64)
    ks = np.arange(nc + 1, dtype=np.uint64) * nk
    h = np.zeros((nc * nk, 4))
    rig.recalc_handles_many(ks[:2], fr[:nk], va[:nk], 4, 4, h[:nk])
    t = time.perf_counter()
    rig.recalc_handles_many(ks, fr, va, 4, 4, h)
    dt = time.perf_counter() - t
    print(f"recalc_handles_many: {nc} curves x {nk} keys {dt * 1e3:.1f} ms")
    one = rig.recalc_handles(fr[:nk], va[:nk], 4, 4)
    assert np.array_equal(one, h[:nk])


def held_cases():
    out = []
    for p in data_files("held"):
        out.extend(load_data(p)["cases"])
    assert out
    return out


def test_holds_against_blender():
    """The stepped stage's `hold_all` recorded from Blender, every case in one batch (cases `handles` refuses one by
    one): key frames, interpolation, handle types and easing exact; values and handles within 2e-5 (`tests/held.rs`)."""
    ok, refused = [], 0
    for c in held_cases():
        try:
            run_holds([c])
            ok.append(c)
        except rig.RigError as e:
            assert c["smoothing"] == "CONT_ACCEL" and "CONT_ACCEL" in str(e), c["name"]
            refused += 1
    out = run_holds(ok)
    ks = out["key_start"]
    worst = 0.0
    for i, c in enumerate(ok):
        r = np.array(c["after"], dtype=np.float64).reshape(-1, 13)
        s = slice(int(ks[i]), int(ks[i + 1]))
        assert np.array_equal(out["key_frame"][s], r[:, 0].astype(np.float32)), c["name"]
        assert np.array_equal(out["key_interp"][s], r[:, 6].astype(np.uint8)), c["name"]
        assert np.array_equal(out["key_ext_u8"][s], r[:, 7:10].astype(np.uint8)), c["name"]
        before = np.array(c["before"], dtype=np.float64).reshape(-1, 13)
        ys = np.concatenate([r[:, [1, 3, 5]].ravel(), before[:, [1, 3, 5]].ravel()])
        scale = max(np.ptp(ys), 1.0)
        e = out["key_ext_f32"][s].astype(np.float64)
        d = max(np.abs(out["key_value"][s] - r[:, 1]).max() / scale, np.abs(e[:, [0, 2]] - r[:, [2, 4]]).max(),
                np.abs(e[:, [1, 3]] - r[:, [3, 5]]).max() / scale)
        worst = max(worst, d)
        assert d <= 2e-5, c["name"]
    print(f"holds: {len(ok)} cases in one batch within {worst:.1e}, {refused} refused")
    assert ok


def run_holds(cases) -> dict:
    rows = [np.array(c["before"], dtype=np.float64).reshape(-1, 13) for c in cases]
    ks = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    r = np.concatenate(rows)
    wins = [(w["steps"], w["to"]) for c in cases for w in c["windows"]]
    wn = np.array([len(c["windows"]) for c in cases], dtype=np.uint64)
    w = rig.windows(wins)
    return rig.hold(ks, r[:, 0], r[:, 1], r[:, 6], np.concatenate([[0], np.cumsum(wn)[:-1]]), wn, w["step_start"],
                    w["steps"], w["to"], ext_start=ks[:-1].astype(np.int64), key_ext_f32=r[:, [2, 3, 4, 5, 10, 11, 12]],
                    key_ext_u8=r[:, 7:10], extrapolation=[c["extrapolation"] for c in cases],
                    discrete=[c["discrete"] for c in cases], integer=[c["integer"] for c in cases],
                    smoothing=[c["smoothing"] for c in cases])


def test_clock():
    n = 0
    for c in held_cases():
        if c.get("strip") is None:
            continue
        fs, fe, a0, a1 = c["strip"]
        k = rig.clock([fs, a0], [fe, a1], c["smoothing"])
        r = np.array(c["before"], dtype=np.float64).reshape(-1, 13)[:2]
        assert np.array_equal(k["key_frame"], r[:, 0].astype(np.float32))
        assert np.array_equal(k["key_interp"], r[:, 6].astype(np.uint8))
        assert np.abs(k["key_ext_f32"][:, :4] - r[:, 2:6]).max() <= 2e-5, c["name"]
        n += 1
    assert n >= 4


def test_set_keys_moves_samplers_to_the_new_version():
    """A curve's keys replaced: a sampler made before samples the new keys (no new sampler, no re-open); the
    structure stays; `settle` gives every slot and matrix on a frame, as a sampler does."""
    d = DATA / "eval" / "keyed_influence" / "scene"
    text, keys = scene_parts(d)
    sc = rig.open_parts(text, keys)
    path = ("objects", "Rig", 'pose.bones["dst"].constraints["Copy Transforms"].influence', 0)
    s = sc.sampler(slots=[path], armatures=["Rig"])
    frames = np.arange(1.0, 17.0)
    before = s.sample(frames)
    # Curve 17 (that influence) gets two new linear keys, 0.25 to 0.75, appended to the arrays.
    n = len(keys["key_frame"])
    new = {
        "key_frame": np.concatenate([keys["key_frame"], np.float32([1, 16])]),
        "key_value": np.concatenate([keys["key_value"], np.float32([0.25, 0.75])]),
        "key_interp": np.concatenate([keys["key_interp"], np.uint8([1, 1])]),
        "key_ext_f32": keys["key_ext_f32"], "key_ext_u8": keys["key_ext_u8"],
    }
    pinned = sc.pin()
    v = sc.set_keys(new, [17], [n], [2])
    assert v == 1 and sc.version == 1 and pinned.version == 0
    # The pinned version keeps the old keys (and its arrays) while the scene moves on.
    assert np.array_equal(pinned.sampler(slots=[path]).sample(frames)["slots"], before["slots"])
    assert 0 in sc._keep
    del pinned
    after = s.sample(frames)
    assert np.allclose(after["slots"][:, 0], 0.25 + 0.5 * (frames - 1) / 15, atol=1e-6)
    assert not np.allclose(after["bones"]["Rig"], before["bones"]["Rig"])
    fresh = rig.open_parts(text, keys).sampler(slots=[path], armatures=["Rig"]).sample(frames)
    assert np.array_equal(fresh["slots"], before["slots"])
    info = sc.settle_info()
    assert sc.pin().settle_info() is info  # shared per version, with the pins
    slots, mats = sc.settle(5.0)
    # The old arrays are let go once nothing holds the first version (the new version holds it until its whole
    # evaluator is built, to derive from it).
    s.sample(frames[:1])  # prunes
    assert list(sc._keep) == [1]
    i = info["slots"].index(["objects", "Rig", None, path[2], 0])
    assert slots[i] == after["slots"][4, 0]
    rigm = s.scene.sample([5.0], objects=["Rig"])["objects"][0, 0]
    assert np.array_equal(mats[info["objects"].index("Rig")], rigm)
    with pytest.raises(rig.RigError, match="F-curve 99"):
        sc.set_keys(new, [99], [0], [1])
    with pytest.raises(rig.RigError, match="keys 0..9999"):
        sc.set_keys(new, [17], [0], [9999])

def test_set_keys_derived_evaluators_are_a_fresh_open():
    """After `set_keys` (no structure changed) the evaluators derived from the previous version's (a sampler's, the
    whole one with its `settle_part` cuts) give bit for bit what a scene opened with the new keys gives."""
    d = DATA / "eval" / "keyed_influence" / "scene"
    text, keys = scene_parts(d)
    sc = rig.open_parts(text, keys)
    path = ("objects", "Rig", 'pose.bones["dst"].constraints["Copy Transforms"].influence', 0)
    s = sc.sampler(slots=[path], armatures=["Rig"])
    frames = np.arange(1.0, 17.0)
    s.sample(frames)
    info = sc.settle_info()
    ns, no = len(info["slots"]), len(info["objects"])
    objs, want = [info["objects"].index("Rig")], [info["slots"].index(["objects", "Rig", None, path[2], 0])]
    sc.settle_part(5.0, objs, want, np.zeros(ns), np.zeros((no, 4, 4)))  # the whole evaluator and a cut
    n = len(keys["key_frame"])
    new = {
        "key_frame": np.concatenate([keys["key_frame"], np.float32([1, 16])]),
        "key_value": np.concatenate([keys["key_value"], np.float32([0.25, 0.75])]),
        "key_interp": np.concatenate([keys["key_interp"], np.uint8([1, 1])]),
        "key_ext_f32": keys["key_ext_f32"], "key_ext_u8": keys["key_ext_u8"],
    }
    sc.set_keys(new, [17], [n], [2])
    fresh = rig.open_parts(text, keys)
    fresh.set_keys(new, [17], [n], [2])  # a scene whose first evaluators are built on the new keys
    got, exp = s.sample(frames), fresh.sampler(slots=[path], armatures=["Rig"]).sample(frames)
    assert np.array_equal(got["slots"], exp["slots"]) and np.array_equal(got["bones"]["Rig"], exp["bones"]["Rig"])
    for f in (1.0, 5.0, 12.5):
        a, b = sc.settle(f), fresh.settle(f)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        s_out, m_out = np.zeros(ns), np.zeros((no, 4, 4))
        sc.settle_part(f, objs, want, s_out, m_out)
        assert np.array_equal(s_out[want], b[0][want]) and np.array_equal(m_out[objs], b[1][objs])



CURVE_BOUNDS = Path.home() / "mk-scratch" / "native" / "cabi" / "curve_bounds_both.json"


@pytest.mark.skipif(not (BENCH / "scene.json").is_file() or not CURVE_BOUNDS.is_file(),
                    reason="no bench scene file or Blender's curve bounds")
def test_bench_curve_bounds_against_blender():
    """The bench's 37 curve objects (POLY and NURBS) on frames 1 and 500 against Blender
    (`cabi/curve_bounds_both.py`): `ob.bound_box` (`of="mesh"`) within 1e-5 (a curve whose points all merge is
    one ring of its bevel); `ob.evaluated_get(depsgraph).bound_box` (`of="points"`) exactly."""
    d = json.loads(CURVE_BOUNDS.read_text())
    sc = rig.open(BENCH)
    worst = {"mesh": 0.0, "points": 0.0}
    refused = 0
    refused_mesh = 0
    for name, rs in d.items():
        for of, key in (("mesh", "original"), ("points", "evaluated")):
            want = np.array([r[key] for r in rs], dtype=np.float32)
            try:
                got = sc.curve_bounds(name, [1.0, 500.0], of=of)
            except rig.RigError as e:
                assert of == "mesh" and "every point merged" in str(e), name
                refused += 1
                continue
            e = float(np.abs(got - want).max())
            assert e <= (1e-5 if of == "mesh" else 1e-6), (name, of)
            worst[of] = max(worst[of], e)
    names = list(d)
    for of, key in (("mesh", "original"), ("points", "evaluated")):
        got, why = sc.curves_bounds(names, [1.0, 500.0], of=of)
        one, _ = sc.curves_bounds(names, 500.0, of=of)
        assert np.array_equal(one, got[1], equal_nan=True)
        for k, name in enumerate(names):
            single = None if name in why else sc.curve_bounds(name, [1.0, 500.0], of=of)
            assert (single is None and np.isnan(got[:, k]).all()) or np.array_equal(got[:, k], single), name
        assert len(why) == (refused_mesh if of == "mesh" else 0)
    print(f"curve bounds: {len(d)} curves, mesh within {worst['mesh']:.1e} ({refused} refused: every point merged), "
          f"points within {worst['points']:.1e}")
    assert len(d) == 37 and refused == 0


@pytest.mark.skipif(not (BENCH / "scene.json").is_file(), reason="no bench scene file")
def test_bench_curve_mesh_is_the_bounded_mesh():
    """`curve_mesh` gives the mesh `curve_bounds(of="mesh")` bounds, the same per frame batched or alone; valid
    triangle indices; a non-curve refused."""
    sc = rig.open(BENCH)
    d = json.loads((BENCH / "scene.json").read_text())
    curves = [o["name"] for o in d["objects"] if o.get("type") == "CURVE"]
    other = next(o["name"] for o in d["objects"] if o.get("type") != "CURVE")
    for name in curves[:6]:
        pos, tri, cnt = sc.curve_mesh(name, [1.0, 500.0])
        box = sc.curve_bounds(name, [1.0, 500.0])
        for f in range(2):
            v, t = pos[f, :cnt[f, 0]], tri[f, :cnt[f, 1]]
            assert cnt[f, 0] > 0 and cnt[f, 1] > 0 and (t < cnt[f, 0]).all(), name
            assert np.array_equal(v.min(0), box[f].min(0)) and np.array_equal(v.max(0), box[f].max(0)), name
        p1, t1, c1 = sc.curve_mesh(name, [500.0])
        assert np.array_equal(p1[0], pos[1]) and np.array_equal(t1[0], tri[1]) and np.array_equal(c1[0], cnt[1])
    with pytest.raises(rig.RigError, match="not a curve"):
        sc.curve_mesh(other, [1.0])

def test_settle_driver_variables_transforms():
    """TRANSFORMS variables (an armature object's ROT_W and ROT_X) as `settle` gives them, against the shape keys
    Blender drove with them (`smile = w`; `open = -r * 1.5`, clamped to its slider range) on every frame."""
    d = DATA / "eval" / "driver_bone_to_shape_key"
    tr = truth(d / "truth")
    sc = rig.open(d / "scene")
    info = sc.settle_info()
    at = {v[3]: i for i, v in enumerate(info["variables"])}
    blocks = tr["shape_keys"]["Key"]["blocks"]
    want = tr["arr"](tr["shape_keys"]["Key"])
    for fi, f in enumerate(tr["frames"]):
        _, _, v = sc.settle(f, variables=True)
        assert abs(v[at['key_blocks["smile"].value']] - want[fi, blocks.index("smile")]) <= 2e-5, f
        r = v[at['key_blocks["open"].value']]
        assert abs(np.clip(-1.5 * r, 0, 1) - want[fi, blocks.index("open")]) <= 2e-5, f


GOLDEN = Path.home() / "mk-scratch" / "native" / "bed" / "bed_a" / "golden" / "dumps"


@pytest.mark.skipif(not (GOLDEN / "19_marionette" / "scene.json").is_file(), reason="no bed_a golden dumps")
@pytest.mark.parametrize("stage", ["19_marionette", "24_bake"])
def test_settle_driver_variables_single_prop(stage):
    """bed_a's saved scenes (frame left on): every driver variable (SINGLE_PROP, `Key.004`'s among them) as `settle`
    gives it equals the `targets[0].value` Blender wrote there."""
    d = GOLDEN / stage
    j = json.loads((d / "scene.json").read_text())
    sc = rig.open(d)
    info = sc.settle_info()
    _, _, v = sc.settle(j["scene"]["frame_current"], variables=True)
    want = {}
    for a in j["anim"]:
        o = a["owner"]
        for dr in a["drivers"]:
            fc = j["fcurves"][dr["fcurve"]]
            for k, var in enumerate(dr["variables"]):
                want[(o["collection"], o["name"], o.get("embedded"), fc["data_path"], fc["array_index"], k)] = \
                    var["targets"][0]["value"]
    assert len(info["variables"]) == len(want) > 30
    assert any(x[1] == "Key.004" for x in info["variables"])
    for key, got in zip(map(tuple, info["variables"]), v):
        assert abs(got - want[key]) <= 1e-5, key


def test_a_symbol_the_library_lacks_fails_only_its_call(monkeypatch):
    """A library older than rig.py: the binding loads, every other call works, and the call needing what it lacks
    says to rebuild."""
    monkeypatch.setitem(rig._SIG, "mkr_rig_not_in_any_library", [rig._P])
    with pytest.raises(rig.RigError, match="older than rig.py: ask the director to rebuild"):
        rig.lib().mkr_rig_not_in_any_library(None)
    assert rig.mesh_counts(DATA / "skin" / "mesh_body") == (90, 176)

MESHCACHE_CASES = ("axes_flip", "factor04", "scene_none_half", "time_mode", "mdd", "keys_overwrite", "vgroup")


@pytest.mark.parametrize("name", MESHCACHE_CASES)
def test_skin_plays_a_mesh_cache(name):
    """A mesh whose stack is one Mesh Cache modifier: `Skin` plays the cache (Blender's recorded positions,
    `mkr-rig/tests/data/meshcache`, within the cache's 2e-5; bound box from them); a Mesh Cache beside another shown
    modifier is refused."""
    mc = DATA / "meshcache"
    case = json.loads(load_data(mc / "cases.gz")[f"case_{name}"])
    d = DATA / "eval" / "fuse" / "scene"
    text, keys = scene_parts(d)
    j = json.loads(text)
    j["scene"].update(fps=case["fps"], fps_base=case["fps_base"])
    m = dict(case["modifier"])
    m["props"] = dict(m["props"], filepath=str(mc / case["cache"]))
    m["file"] = str(mc / case["cache"])
    spark = next(o for o in j["objects"] if o["name"] == "Spark")
    spark["modifiers"] = [m]
    sc = rig.open_parts(json.dumps(j).encode(), keys)
    sk = sc.skin("Spark", mc / case["mesh"])
    frames = [r["frame"] for r in case["frames"]]
    got = sk.evaluate(frames, bound_box=True)
    want = np.array([r["positions"] for r in case["frames"]]).reshape(got["positions"].shape)
    assert np.abs(got["positions"] - want).max() <= 2e-5
    p = got["positions"]
    assert np.array_equal(got["bound_box"][:, 0], p.min(1)) and np.array_equal(got["bound_box"][:, 6], p.max(1))
    spark["modifiers"] = [m, dict(m, name="other", props={**m["props"], "name": "other"})]
    with pytest.raises(rig.RigError, match="Mesh Cache modifier among"):
        rig.open_parts(json.dumps(j).encode(), keys).skin("Spark", mc / case["mesh"])



def test_skin_points_by_bones():
    """Points weighed to bones: each `Σ wᵢ (pose_i · rest_i⁻¹) p / Σ wᵢ` of the sampled bones (armature space)."""
    d = DATA / "eval" / "cross_armature" / "scene"
    j = json.loads((d / "scene.json").read_text())
    sc = rig.open(d)
    arm = next(o for o in j["objects"] if o["name"] == "RigA")
    data = next(a for a in j["armatures"] if a["name"] == arm["data"])
    names = [b["name"] for b in data["bones"]][:2]
    rest = {b["name"]: np.array(b["matrix_local"], dtype=np.float64).reshape(4, 4) for b in data["bones"]}
    pts = np.array([[0.1, 0.2, 0.3], [0.0, 0.5, 1.0], [-0.3, 0.1, 0.4], [0.2, 0.2, 0.2]], dtype=np.float32)
    w = np.array([[1, 0], [0, 1], [0.25, 0.75], [0, 0]], dtype=np.float32)
    frames = np.array([1.0, 7.5, 16.0])
    got = sc.skin_points("RigA", pts, names, w, frames)
    bones = sc.sample(frames, armatures={"RigA": names})["bones"]["RigA"]
    ph = np.c_[pts.astype(np.float64), np.ones(len(pts))]
    for fi in range(len(frames)):
        defs = [bones[fi, k] @ np.linalg.inv(rest[n]) for k, n in enumerate(names)]
        for v in range(len(pts)):
            s = w[v].sum()
            want = pts[v] if s <= 1e-4 else sum(w[v, k] * (defs[k] @ ph[v])[:3] for k in range(2)) / s
            assert np.abs(got[fi, v] - want).max() <= 2e-6, (fi, v)
    # The evaluator scoped to the groups' bones gives the bits of the whole armature's (every bone a group).
    every = [b["name"] for b in data["bones"]]
    wide = np.zeros((len(pts), len(every)), dtype=np.float32)
    wide[:, [every.index(n) for n in names]] = w
    assert np.array_equal(sc.skin_points("RigA", pts, every, wide, frames).view(np.uint32), got.view(np.uint32))
    with pytest.raises(rig.RigError, match="not an armature"):
        sc.skin_points("Look", pts, names, w, frames)


def _hex_floats(h: str) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(h), dtype="<f4")


def test_apply_world_against_blender():
    """`ob.matrix_world = M` as Blender stores it (`tests/data/object/place_*.json`, every family: free, gimbal,
    parented by object, inverse, bone, relative bone, far): channels and matrices bit for bit, in one batch a file."""
    files = data_files("object", "place_*")
    assert files
    total = 0
    for path in files:
        f = load_data(path)
        n = len(f["mode"])
        kinds = np.array(f["kind"])
        m = lambda k: None if f.get(k) is None else _hex_floats(f[k]).astype(np.float64).reshape(-1, 4, 4)  # noqa: E731
        bone = f.get("pose") is not None
        r = rig.apply_world_many(
            _hex_floats(f["M"]).reshape(n, 4, 4), _hex_floats(f["before"]).astype(np.float64).reshape(n, 30),
            # the cases' mode codes are `ROTATION_MODES`'
            np.array(f["mode"], dtype=np.uint8), np.minimum(kinds, 2), m("parent_world"), m("parent_inverse"),
            m("pose") if bone else None, _hex_floats(f["length"]).astype(np.float64) if bone else None,
            kinds == 3, m("rest") if bone else None)
        after = _hex_floats(f["after"]).reshape(n, 30)
        assert np.array_equal(r["channels"].astype(np.float32).view(np.uint32), after.view(np.uint32)), path.stem
        for k, key in (("matrix_basis", "basis"), ("matrix_local", "local"), ("matrix_world", "world")):
            assert np.array_equal(r[k].view(np.uint32), _hex_floats(f[key]).reshape(n, 4, 4).view(np.uint32)), \
                (path.stem, k)
        if bone:
            # A bone child's matrix_local as Blender's getter reads it: inverse_f32(P) · world, P the bone's frame.
            from mkmmd.native.scn_native import _mul_f32
            P = rig.parent_matrix_f32(m("parent_world"), m("pose"), _hex_floats(f["length"]).astype(np.float64),
                                      kinds == 3, m("rest"))
            local = _mul_f32(rig.inverse_f32(P), _hex_floats(f["world"]).reshape(n, 4, 4))
            assert np.array_equal(local.view(np.uint32), _hex_floats(f["local"]).reshape(n, 4, 4).view(np.uint32)), \
                (path.stem, "parent_matrix_f32")
        total += n
    one = rig.apply_world(np.eye(4), {"location": (1, 2, 3)}, "XYZ")
    assert np.array_equal(one["channels"]["location"], [0, 0, 0]) and one["channels"]["scale"].tolist() == [1, 1, 1]
    inv = rig.inverse_f32(np.diag([2.0, 4.0, 8.0, 1.0]))
    assert inv.dtype == np.float32 and np.array_equal(inv, np.diag([0.5, 0.25, 0.125, 1.0]).astype(np.float32))
    print(f"apply_world: {total} cases, {len(files)} files, bit for bit")


@pytest.mark.parametrize("case", ["keyed_influence", "driver_chain", "driver_bone_to_shape_key", "hidden_and_excluded"])
def test_settle_part_is_settle(case):
    """`settle_part` of some objects and slots: bit for bit `settle`'s entries there, nothing else written."""
    sc = rig.open(DATA / "eval" / case / "scene")
    info = sc.settle_info()
    no, ns = len(info["objects"]), len(info["slots"])
    rng = np.random.default_rng(7)
    for f in (1.0, 6.5, 16.0):
        slots, mats = sc.settle(f)
        for _ in range(4):
            objs = rng.choice(no, size=min(no, 2), replace=False)
            want = rng.choice(ns, size=min(ns, 2), replace=False) if ns else np.empty(0, np.uint32)
            s_out = np.full(ns, -7.0)
            m_out = np.full((no, 4, 4), -7.0)
            sc.settle_part(f, objs, want, s_out, m_out)
            assert np.array_equal(m_out[objs], mats[objs]) and np.array_equal(s_out[want], slots[want])
            rest = np.setdiff1d(np.arange(no), objs)
            assert (m_out[rest] == -7.0).all() and (np.delete(s_out, want) == -7.0).all()


@pytest.mark.skipif(not (BENCH / "scene.json").is_file(), reason="no bench scene file")
def test_bench_settle_part():
    """On the bench: a few objects' matrices bit for bit `settle`'s, in a fraction of its CPU time."""
    sc = rig.open(BENCH)
    info = sc.settle_info()
    no, ns = len(info["objects"]), len(info["slots"])
    objs = [info["objects"].index(n) for n in ("N_glass_arm", "red_thread")]
    slots, mats = sc.settle(700.0)
    s_out, m_out = np.zeros(ns), np.zeros((no, 4, 4))
    sc.settle_part(700.0, objs, [], s_out, m_out)
    assert np.array_equal(m_out[objs], mats[objs])
    t = time.process_time()
    for _ in range(20):
        sc.settle(700.0)
    whole = (time.process_time() - t) / 20
    t = time.process_time()
    for _ in range(20):
        sc.settle_part(700.0, objs, [], s_out, m_out)
    part = (time.process_time() - t) / 20
    print(f"settle {whole * 1e3:.2f} ms CPU, settle_part of 2 objects {part * 1e3:.3f} ms CPU")


def test_patch_a_record():
    """A structural patch replacing an object's record: the new version's matrices follow it (an unparented object
    moved by its location; its child with it); samplers made before move to it; a bad patch names itself."""
    d = DATA / "eval" / "object_stack" / "scene"
    j = json.loads((d / "scene.json").read_text())
    sc = rig.open(d)
    s = sc.sampler(objects=["Base", "Body"])
    before = s.sample([3.0])["objects"][0]
    base = next(o for o in j["objects"] if o["name"] == "Base")
    base["location"] = [base["location"][0] + 1.0, *base["location"][1:]]
    v = sc.patch(json.dumps({"records": {"objects": [base]}}))
    assert v == 1 and sc.version == 1
    after = s.sample([3.0])["objects"][0]
    assert np.allclose(after[0, :3, 3] - before[0, :3, 3], [1, 0, 0], atol=1e-6)
    assert not np.allclose(after[1], before[1])
    with pytest.raises(rig.RigError, match="^patch:"):
        sc.patch(json.dumps({"nonsense": 1}))


def test_settle_info_after_an_added_object_is_the_whole_text():
    """`settle_info` of versions patched with new objects (built from the earlier version's lists plus what the new
    version adds) equals the library's whole text for that version, list for list."""
    d = DATA / "eval" / "keyed_influence" / "scene"
    j = json.loads((d / "scene.json").read_text())
    sc = rig.open(d)
    whole = lambda s: (rig._check(rig.lib().mkr_rig_settle_info(s._h, rig.C.byref(p := rig.C.c_char_p()))),  # noqa: E731
                       json.loads(p.value.decode()))[1]
    ob = dict(j["objects"][0], parent=None)
    for k in range(3):
        sc.settle_info()
        pin = sc.pin()  # the earlier version held while the next one's evaluator derives from it
        sc.patch(json.dumps({"records": {"objects": [dict(ob, name=f"Added{k}")]}}))
        sc.settle(1.0)
        del pin
        assert sc.settle_info() == whole(sc)
        assert sc.settle_info()["objects"][-1] == f"Added{k}"


def test_sim_twins_bit_for_bit():
    """The sim stage's native extension makes the bits of its numpy twin (`sim.world_frames`, `sim.far_items`):
    zero and scaled columns, every pick order, items near the cut."""
    from mkmmd.blender.build import sim as SIM
    rng = np.random.default_rng(7)
    F, nb, S = 40, 30, 50
    for trial in range(6):
        mats = (rng.standard_normal((F, nb, 4, 4)) * rng.uniform(0.01, 100)).astype(np.float32)
        mats[:, :3, 0, :3] = 0.0                                  # a column of zeros: divided by 1e-12
        world = (rng.standard_normal((F, 4, 4)) * rng.uniform(0.1, 10)).astype(np.float32)
        pick, cols = rng.permutation(nb)[:20], rng.permutation(S)[:20]
        for w in (world, None):
            a = np.zeros((F, S, 3)), np.zeros((F, S, 3, 3))
            b = np.zeros((F, S, 3)), np.zeros((F, S, 3, 3))
            SIM.world_frames(mats, w, pick, cols, *a)
            rig.world_frames(mats, w, pick, cols, *b)
            for x, y in zip(a, b):
                assert np.array_equal(x.view(np.uint64), y.view(np.uint64))
    pos, rot = rng.standard_normal((F, S, 3)) * 2, np.zeros((F, S, 3, 3))
    rig.world_frames(rng.standard_normal((F, S, 4, 4)).astype(np.float32), None, range(S), range(S), pos, rot)
    n = 300
    cols, pts, rad = rng.integers(0, S, n), rng.standard_normal((n, 3)) * 0.3, rng.uniform(0.01, 0.2, n)
    mid, span = rng.standard_normal((F, 3)), rng.uniform(0.5, 1.5, F)
    at, reach = rng.standard_normal((F, 4, 3)), rng.uniform(0.1, 0.5, 4)
    mixed = 0
    for cut in np.linspace(-3.0, 1.0, 21):
        want = SIM.far_items(pos, rot, cols, pts, rad, mid, span, at, reach, cut, cut + 1e-6)
        mixed += 0 < want.sum() < n
        assert np.array_equal(rig.sim_far(pos, rot, cols, pts, rad, mid, span, at, reach, cut, cut + 1e-6), want)
    assert mixed >= 3


def test_recalc_handles_init_and_fill_rows():
    """`recalc_handles_many(init=)` from uninitialised handles is the call on handles filled with `init`; `fill_rows`
    sets every row."""
    rng = np.random.default_rng(3)
    lens = rng.integers(1, 40, 200)
    ks = np.concatenate([[0], np.cumsum(lens)]).astype(np.uint64)
    fr = np.concatenate([np.cumsum(rng.uniform(0.5, 3, n)) for n in lens]).astype(np.float32).astype(np.float64)
    va = rng.standard_normal(len(fr)).astype(np.float32).astype(np.float64)
    init = (-1.0, 0.0, 1.0, 0.0)
    a = rig.fill_rows(np.empty((len(fr), 4)), init)
    assert (a == np.array(init)).all()
    rig.recalc_handles_many(ks, fr, va, "AUTO_CLAMPED", "AUTO_CLAMPED", a)
    b = rig.recalc_handles_many(ks, fr, va, "AUTO_CLAMPED", "AUTO_CLAMPED", np.full((len(fr), 4), np.nan), init=init)
    assert np.array_equal(a, b)


@pytest.mark.skipif(not (BENCH / "scene.json").is_file(), reason="no bench scene file")
def test_bench_settle_scan_is_settle_part():
    """`settle_scan`: each slot's last frame with the value 0 is the one `settle_part` frame by frame finds (the
    keyed hide_viewport slots, which a walk's end reads)."""
    sc = rig.open(BENCH)
    info = sc.settle_info()
    want = [j for j, (k, _n, e, p, _) in enumerate(info["slots"]) if k == "objects" and e is None
            and p == "hide_viewport"][:40]
    assert want
    frames = np.arange(0.0, 3101.0, 7.0)
    got = sc.settle_scan(frames, want)
    vals, W = np.zeros(len(info["slots"])), np.zeros((len(info["objects"]), 4, 4))
    seen = np.full(len(want), -1)
    for at in range(len(frames) - 1, -1, -1):
        sc.settle_part(frames[at], [], want, vals, W)
        for i, j in enumerate(want):
            if seen[i] < 0 and not vals[j]:
                seen[i] = at
    assert np.array_equal(got, seen) and (got >= 0).any()
