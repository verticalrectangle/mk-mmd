import json

import numpy as np
import pytest

from mkmmd.solvers import card, geom, strands, strands_gpu

needs_numba = pytest.mark.skipif(not strands.HAVE_NUMBA, reason="numba is not installed")


def _have_solver():
    try:
        card.binary()
        return True
    except RuntimeError:
        return False


# the GPU run takes the GPU lock; it runs where mkr-solve is built (MK_MKR_SOLVE or mkr/target/release/mkr-solve)
needs_gpu_solver = pytest.mark.skipif(not _have_solver(), reason="mkr-solve is not built")


# ---------------------------------------------------------------- a busy scene as the build writes it
def _rig():
    """Three hair locks on the head and a skirt of eight chains in a ring round the hips."""
    bones = {"head": {"head": [0.0, 0.0, 1.5]}, "hips": {"head": [0.0, 0.0, 1.0]}}
    chains = []
    for c in range(3):
        x = 0.06 * (c - 1)
        names = [f"h{c}b{i}" for i in range(5)]
        for i, n in enumerate(names):
            bones[n] = {"head": [x, -0.08, 1.5 - 0.08 * i]}
        chains.append({"family": "side_hair", "root": names[0], "anchor": "head", "bones": names,
                       "parents": list(range(-1, 4)), "ends": [[x, -0.08, 1.5 - 0.08 * (i + 1)] for i in range(5)],
                       "body_radius": [0.02] * 5})
    for c in range(8):
        a = 2 * np.pi * c / 8
        d = np.array([np.cos(a), np.sin(a), 0.0])
        names = [f"s{c}b{i}" for i in range(3)]
        pts = [np.array([0, 0, 1.0]) + (0.12 + 0.02 * i) * d - [0, 0, 0.08 * i] for i in range(4)]
        for i, n in enumerate(names):
            bones[n] = {"head": pts[i].tolist()}
        chains.append({"family": "skirt", "root": names[0], "anchor": "hips", "bones": names,
                       "parents": [-1, 0, 1], "ends": [p.tolist() for p in pts[1:]], "body_radius": [0.03] * 3})
    return {"bones": bones, "chains": chains, "bodies": []}


def busy_job(path, F=40, loop=None, engine="numba"):
    """IN.npz of a solve on a moving head and spinning hips among every kind of shape and a floor, in a gusty,
    turbulent air, under a gravity that dips."""
    rig = _rig()
    chains = geom.Chains(rig, None)
    sources = [["bone", "Arm", "head"], ["bone", "Arm", "hips"], ["world", "", ""], ["object", "", "crate"]]
    colliders = [{"kind": "sphere", "source": ["world", "", ""], "tag": "ball", "c": [0.05, -0.2, 1.3], "R": 0.07},
                 {"kind": "capsule", "source": ["world", "", ""], "tag": "rod", "a": [-0.3, -0.1, 1.2],
                  "b": [0.3, -0.1, 1.2], "R": 0.03},
                 {"kind": "cylinder", "source": ["world", "", ""], "tag": "post",
                  "M": [[1, 0, 0, 0.0], [0, 1, 0, 0.0], [0, 0, 1, 0.85], [0, 0, 0, 1]], "R": 0.1, "hh": 0.1,
                  "rnd": 0.01},
                 {"kind": "box", "source": ["object", "", "crate"], "tag": "crate", "M": np.eye(4).tolist(),
                  "half": [0.05, 0.05, 0.08], "rnd": 0.01},
                 {"kind": "floor", "source": ["world", "", ""], "tag": "floor", "z": 0.7}]
    t = np.arange(F) / 30.0
    pos, quat = np.zeros((F, 4, 3)), np.zeros((F, 4, 4))
    quat[..., 0] = 1.0
    pos[:, 0] = np.stack([0.05 * np.sin(4 * t), 0 * t, 1.5 + 0.02 * np.cos(5 * t)], 1)
    h = np.radians(60.0 * np.sin(3 * t)) / 2                              # the hips turn about z
    pos[:, 1] = [0.0, 0.0, 1.0]
    quat[:, 1] = np.stack([np.cos(h), 0 * h, 0 * h, np.sin(h)], 1)
    pos[:, 3] = np.stack([0.1 + 0.05 * np.sin(6 * t), -0.25 + 0 * t, 1.25 + 0 * t], 1)
    rest_R, rest_p = np.tile(np.eye(3), (4, 1, 1)), np.zeros((4, 3))
    rest_p[0], rest_p[1] = [0.0, 0.0, 1.5], [0.0, 0.0, 1.0]
    spec = {"rig": rig, "armature": "Arm", "frames": [1, F], "fps": 30, "substeps": 5, "settle_s": 0.5,
            "sources": sources, "colliders": colliders, "engine": engine, "window": [1, F],
            "wind": {"direction": [1, 0.3, 0], "speed": 2.0, "gust": 1.0, "gust_period": 1.0, "turbulence": 1.0,
                     "seed": 2},
            "params": {"skirt": {"shear": 0.5}, "side_hair": {"inertia": 0.7}}, "shapes_total": 9}
    if loop is not None:
        spec["loop"] = loop
    np.savez(path, head=chains.head, end=chains.end, bone_rest_R=np.tile(np.eye(3), (len(chains), 1, 1)),
             src_pos=pos, src_quat=quat, rest_R=rest_R, rest_p=rest_p,
             gravity=np.interp(np.arange(F), [0, 15, 25, F - 1], [1.0, 1.0, 0.3, 1.0]),
             spec=np.array(json.dumps(spec)))
    return path


# ---------------------------------------------------------------- without the GPU
def test_bundles_round_trip_every_dtype(tmp_path):
    arrays = {"a": np.arange(6, dtype=np.float64).reshape(2, 3), "b": np.array([1.5], np.float32),
              "c": np.array([[-1, 2]], np.int32), "d": np.zeros((0, 2), np.uint32)}
    card.write_bundle(tmp_path / "x.plan", {"n": 3, "f": [1.0, 2.0]}, arrays)
    sc, got = card.read_bundle(tmp_path / "x.plan")
    assert sc == {"n": 3, "f": [1.0, 2.0]}
    for k, v in arrays.items():
        assert got[k].dtype == v.dtype and np.array_equal(got[k], v)


def test_the_plan_is_the_numba_engines_model(tmp_path):
    s = strands_gpu.Solve(busy_job(tmp_path / "in.npz"))
    s.plan(tmp_path / "x.plan")
    sc, a = card.read_bundle(tmp_path / "x.plan")
    e, M = s.eng, s.M
    assert (sc["nb"], sc["nc"], sc["nk"], sc["f"]) == (M.N, len(M.roots), M.K, M.F) == (39, 11, 4, 40)
    assert sc["nl"] == len(M.link_a) > 0 and sc["nsa"] + sc["nha"] == M.nshear > 0
    assert sc["floor"] == 0.7 and sc["wind"] and sc["turb"] and sc["carries"] and sc["bends"]
    bits = np.unpackbits(a["en"].view(np.uint8), axis=1, bitorder="little")[:, :M.K].astype(bool)
    assert np.array_equal(bits, e.enable)
    assert np.array_equal(a["bone_f"][:, 3], e.Lc) and np.array_equal(a["bone_f"][:, 11], e.bcos)
    assert np.array_equal(a["x0"], e.x) and np.array_equal(a["chain_i"][:, 0], e.cptr[:-1])
    assert a["air"].shape == ((M.F - 1) * M.substeps + 1, 10) and a["gz"][-1] == (-9.81 * M.dt) * M.dt * M.gscale[0]
    assert sc["tpush"] == strands.SMOOTH * np.log(9 + 1.0) + 1e-6


def test_bad_input_is_refused_before_the_gpu(tmp_path, capsys):
    assert strands_gpu.main([]) == 2
    inp = busy_job(tmp_path / "in.npz")
    with np.load(inp) as z:
        a = dict(z)
    spec = json.loads(str(a["spec"]))
    spec["sources"] = spec["sources"][2:]                         # the anchors are not sources
    a["spec"] = np.array(json.dumps(spec))
    np.savez(tmp_path / "bad.npz", **a)
    assert strands_gpu.main([str(tmp_path / "bad.npz"), str(tmp_path / "out.npz")]) == 2
    assert "spec.sources lacks" in capsys.readouterr().err


def test_past_the_kernels_limits_auto_solves_on_the_cpu_and_gpu_is_refused_alone(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(strands_gpu.LIMITS, "bones", 10)                       # the busy scene's 39 bones are past it
    auto, gpu = ((busy_job(tmp_path / f"{e}.in.npz", engine=e), tmp_path / f"{e}.npz") for e in ("auto", "gpu"))
    assert strands_gpu.solve([auto, gpu]) == 2
    assert "39 bones: the GPU solver takes at most 10" in capsys.readouterr().err and not gpu[1].exists()
    with np.load(auto[1]) as z:
        assert json.loads(str(z["report"]))["engine"] == ("numba" if strands.HAVE_NUMBA else "numpy")


def test_a_batch_names_its_bad_input_and_solves_the_others(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(strands_gpu.LIMITS, "bones", 10)                       # the good solve goes to the CPU: no card
    good = (busy_job(tmp_path / "good.in.npz", engine="auto"), tmp_path / "good.npz")
    with np.load(good[0]) as z:
        a = dict(z)
    spec = json.loads(str(a["spec"]))
    spec["sources"] = spec["sources"][2:]
    a["spec"] = np.array(json.dumps(spec))
    np.savez(tmp_path / "bad.in.npz", **a)
    assert strands_gpu.solve([(tmp_path / "bad.in.npz", tmp_path / "bad.npz"), good]) == 2
    err = capsys.readouterr().err
    assert f"{tmp_path / 'bad.in.npz'}: bad input" in err and "spec.sources lacks" in err
    assert good[1].exists() and not (tmp_path / "bad.npz").exists()


# ---------------------------------------------------------------- on the GPU, against numba
@needs_numba
@needs_gpu_solver
@pytest.mark.parametrize("loop", [None, 6])
def test_the_gpu_follows_numba_on_a_busy_scene(tmp_path, loop):
    inp = busy_job(tmp_path / "in.npz", loop=loop)
    assert strands.main([str(inp), str(tmp_path / "numba.npz")]) == 0
    assert strands_gpu.main([str(inp), str(tmp_path / "gpu.npz")]) == 0
    a, b = np.load(tmp_path / "numba.npz"), np.load(tmp_path / "gpu.npz")
    info = json.loads(str(b["report"]))
    assert info["engine"] == "gpu" and info["bones"] == json.loads(str(a["report"]))["bones"]
    assert ("loop" in info) == (loop is not None)
    d = np.linalg.norm(a["x"] - b["x"], axis=2)
    assert d.max() < 2e-4, f"particles {d.max() * 1000:.3f} mm from numba's"       # measured: see docs (Sim, engine)
    ang = 2 * np.arccos(np.clip(np.abs(np.einsum("fnj,fnj->fn", a["quats"], b["quats"])), 0, 1))
    assert np.degrees(ang).max() < 0.2
    assert np.abs(a["pen"] - b["pen"]).max() < 2e-4 + 1e-9 * a["pen"].max()
