"""The pencil look and the flat fills finished on the GPU (`mkr finish`, mkr/mkr/src/sketch.rs) against the CPU look
they port (mkmmd.core.shotstyle's _vector_slots, _flat and _sketch through compose_look), on made-up passes; the pencil's: an outline, inner lines where two groups meet
and where the depth steps, hatch in the shadows, a dense material in close graphite and a bare one left plain, under
type, on a boil step and on the next; and the look jobs of a pencil mkr takes (mkmmd.render.compose.gpu_finish) and
those it leaves to the CPU with their reason. The GPU test is skipped without the mkr binary or a GPU; run it as
`mk gpu run -- pytest ...`."""
import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from mkmmd.core import palette as PAL
from mkmmd.core import shotstyle as SS
from mkmmd.render import compose as CO
from mkmmd.render import mkr as MKR

DAWN = PAL.get("rose-pine-dawn")
VEC = {"colors": {"background": "#F0E8D8", "line": "#202020"},
       "tones": {"red": "#D03030", "blue": {"lit": "#3050D0", "shade": "#203090"}},
       "materials": [{"match": "skin", "tone": "red"}, {"match": "coat*", "tone": "blue", "group": "coat"},
                     {"match": "eye", "tone": "red"}, {"match": "lid", "tone": "red"}]}
MATERIALS = ["skin", "coat", "coat_sleeve", "eye", "lid"]
SKETCH = {"paper": "#F4EEE0", "ink": "#2A2420", "hatch": 7.0, "dense": "lid", "bare": "eye"}
W, H = 480, 360                       # the frame; the passes are twice that


def _passes(seed=5):
    """A frame's passes (top row first, as mkr writes them): ids, depth, shade at twice the frame, type at it."""
    rng = np.random.default_rng(seed)
    h, w = 2 * H, 2 * W
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    ids = np.zeros((h, w), np.uint16)
    depth = np.full((h, w), 50.0, np.float32)

    def lay(mask, mid, z, slope=0.002):
        ids[mask] = mid
        depth[mask] = z + slope * (y[mask] - 300.0)
    lay(((x - 300) / 260) ** 2 + ((y - 380) / 240) ** 2 < 1, 1, 4.0)            # skin
    lay((x > 360) & (x < 700) & (y > 200) & (y < 560), 2, 3.6)                   # coat over it
    lay((x > 660) & (x < 820) & (y > 420) & (y < 520), 3, 3.6)                    # its sleeve: the same group
    lay((x > 600) & (x < 700) & (y > 240) & (y < 300), 2, 2.9)                    # a step in the coat's depth
    lay(((x - 240) ** 2 + (y - 330) ** 2) < 40 ** 2, 4, 3.9)                      # a bare eye
    lay((x > 120) & (x < 300) & (y > 440) & (y < 520), 5, 3.9)                    # a dense lid
    shade = np.clip(110.0 + 90.0 * np.sin(x / 37.0) * np.cos(y / 53.0) + rng.normal(0, 25, (h, w)), 0, 255)
    typ = np.zeros((H, W, 4), np.uint8)
    typ[300:340, 40:260] = [250, 240, 20, 200]                                    # a caption, partly see-through
    return {"id": ids, "depth": depth, "shade": shade.astype(np.uint8), "type": typ}


def _write_look(path, job, passes):
    """A pass file as mkr writes it (mkr/mkr/src/looks.rs, mkmmd.render.compose.read_look)."""
    kinds = {np.dtype(np.uint8): "u8", np.dtype(np.uint16): "u16", np.dtype(np.float32): "f32"}
    recs, at = {}, 1024
    for name, a in passes.items():
        recs[name] = {"offset": at, "shape": list(a.shape), "type": kinds[a.dtype]}
        at = (at + a.nbytes + 15) // 16 * 16
    head = json.dumps({"job": job, "passes": recs}).encode()
    buf = bytearray(at)
    buf[:12 + len(head)] = CO.LOOK_MAGIC + len(head).to_bytes(4, "little") + head
    for name, a in passes.items():
        o = recs[name]["offset"]
        buf[o:o + a.nbytes] = np.ascontiguousarray(a).astype(a.dtype.newbyteorder("<")).tobytes()
    path.write_bytes(bytes(buf))


def _job(path, sketch=SKETCH, t=1.3, role="frame", rings=()):
    spec = SS.normalize({"name": "v", "style": "vector", "sketch": sketch}, DAWN, VEC)["vector"]
    table = SS.vector_table(MATERIALS, spec)
    return {"id": 0, "look": "vector", "role": role, "spec": spec, "table": [list(v) for v in table],
            "rings": list(rings), "ring_t": t, "t": t, "files": [str(path)], "centres": {}}


@pytest.mark.parametrize("sketch, t", [
    (SKETCH, 1.3),
    (SKETCH, 1.3 + 1 / 12),                                   # the next drawing: other wobble, other grain
    ({**SKETCH, "strokes": 1, "grain": 0.0, "hatch": 0.0, "dense": None, "bare": None}, 0.0),
])
def test_the_gpu_draws_the_pencil_the_cpu_draws(tmp_path, sketch, t):
    try:
        exe = MKR.binary()
    except MKR.EngineError as e:
        pytest.skip(str(e))
    job = _job(tmp_path / "gpu.png", sketch, t)
    _write_look(tmp_path / "0.look", 0, _passes())
    rec, why = CO.gpu_finish(job)
    assert why is None
    (tmp_path / "finish.json").write_text(json.dumps(rec))
    r = subprocess.run([str(exe), "finish", "--look", str(tmp_path / "0.look"), "--finish", str(tmp_path / "finish.json")],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0 and any(w in r.stderr for w in ("Vulkan adapter", "needs a GPU", "cannot open the GPU",
                                                         "the adapter")):
        pytest.skip(f"mkr has no GPU: {r.stderr.strip()[-200:]}")
    assert r.returncode == 0, r.stderr[-2000:]
    gpu = np.asarray(Image.open(tmp_path / "gpu.png").convert("RGB")).astype(np.int16)
    head, raw = CO.read_look(tmp_path / "0.look")
    cpu = CO.compose_look(CO.look_passes(raw, "vector"), job)
    cpu = (np.clip(cpu, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).astype(np.int16)
    assert gpu.shape == cpu.shape == (H, W, 3)
    d = np.abs(gpu - cpu).max(2)
    # the bar: a few pixels in a thousand along lines more than 2 of 255 apart
    assert (d > 2).mean() < 3e-3 and (d > 0).mean() < 2e-2, (int(d.max()), float((d > 2).mean()), float((d > 0).mean()))
    assert len(np.unique(cpu.reshape(-1, 3), axis=0)) > 100                # lines, hatch, grain: a real drawing


def test_mkr_takes_the_pencil_and_names_what_it_leaves(tmp_path):
    """A pencil frame, plate or bare frame is mkr's; a matte and a crayon stay on the CPU, each counted under its
    reason."""
    jobs = {"0": _job(tmp_path / "a.png"), "1": _job(tmp_path / "b.png", role="plate"),
            "2": _job(tmp_path / "c.png", role="matte"),
            "3": _job(tmp_path / "d.png", sketch={**SKETCH, "pen": "crayon", "hatch": 0.0, "dense": None,
                                                     "bare": None})}
    finish, because = MKR.finishes(jobs)
    assert sorted(finish) == [0, 1]
    assert set(finish[0]) == {"files", "sketch", "lines", "shade_level", "ids"}
    assert finish[0]["sketch"]["step"] == 15 and finish[0]["ids"][5] == [4, 1] and finish[0]["ids"][4] == [3, 2]
    assert because == {"a matte": 1, "a crayon's sketch (pen = \"crayon\")": 1}


@pytest.mark.parametrize("roles", ["frame", "plate"])
def test_the_gpu_fills_the_flat_look_the_cpu_fills(tmp_path, roles):
    """A vector look of flat fills and lines (neither sketch nor cutout) on test_gpu_cutout's passes: tones of every
    kind (flat, lit and in shadow, drawn from the textures, cel), inner lines and the outline, type over it."""
    import test_gpu_cutout as TC
    try:
        exe = MKR.binary()
    except MKR.EngineError as e:
        pytest.skip(str(e))
    job = TC._job(False, tmp_path / "gpu.png", role=roles)
    _write_look(tmp_path / "0.look", 0, TC._passes())
    rec, why = CO.gpu_finish(job)
    assert why is None and "fill" in rec
    (tmp_path / "finish.json").write_text(json.dumps(rec))
    r = subprocess.run([str(exe), "finish", "--look", str(tmp_path / "0.look"), "--finish", str(tmp_path / "finish.json")],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0 and any(w in r.stderr for w in ("Vulkan adapter", "needs a GPU", "cannot open the GPU",
                                                         "the adapter")):
        pytest.skip(f"mkr has no GPU: {r.stderr.strip()[-200:]}")
    assert r.returncode == 0, r.stderr[-2000:]
    gpu = np.asarray(Image.open(tmp_path / "gpu.png").convert("RGB")).astype(np.int16)
    head, raw = CO.read_look(tmp_path / "0.look")
    cpu = CO.compose_look(CO.look_passes(raw, "vector"), job)
    cpu = (np.clip(cpu, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8).astype(np.int16)
    d = np.abs(gpu - cpu).max(2)
    assert (d > 2).mean() < 1e-3 and (d > 0).mean() < 1e-2, (int(d.max()), float((d > 2).mean()), float((d > 0).mean()))
    assert len(np.unique(cpu.reshape(-1, 3), axis=0)) > 100                # tones, texture, lines, type
