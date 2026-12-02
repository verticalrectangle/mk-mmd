"""strands_over: chain points in front of a target as the shot's camera sees it."""
import json

import numpy as np
import pytest

from mkmmd import checks as CH
from mkmmd.checks import strands as SO
from mkmmd.project import Project


def test_a_point_in_front_of_a_box_from_the_camera_and_one_behind_it():
    c = np.array([0.0, -5.0, 0.0])
    C, R, half = np.zeros((1, 3)), np.eye(3)[None], np.array([[0.5, 0.1, 0.5]])
    X = np.array([[0.1, -1.0, 0.1],          # in front: the ray goes on into the box's near face (y = -0.1)
                  [0.1, 1.0, 0.1],           # behind it
                  [2.0, -1.0, 0.0],          # beside it: the ray misses the box
                  [0.0, 0.0, 0.0]])          # inside it: not in front
    f = SO.box_front(c, X, C, R, half)
    ray = X[0] - c
    assert f[0] == pytest.approx((0.9 / 4.0) * np.linalg.norm(ray))
    assert np.isnan(f[1:]).all()
    # the same box turned a quarter about z (its long side now along y) and moved: still found, from its own axes
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    f2 = SO.box_front(c + [3, 0, 0], X + [3, 0, 0], np.array([[3.0, 0, 0]]), turn[None], np.array([[0.1, 0.5, 0.5]]))
    assert f2[0] == pytest.approx(f[0]) and np.isnan(f2[1:]).all()


def test_a_point_over_the_face_counts_and_one_beside_it_or_behind_the_head_does_not():
    eye_l, eye_r, up = np.array([0.03, 0.0, 1.6]), np.array([-0.03, 0.0, 1.6]), np.array([0.0, 0.0, 1.0])
    X = np.array([[0.03, -0.03, 1.6],        # over her left eye, 3 cm in front of the eyes' plane
                  [0.06, -0.03, 1.6],        # beside her cheek: one eye distance across, out of the region
                  [0.0, -0.02, 1.6 + 0.06],  # above the brow (one eye distance up)
                  [0.0, 0.1, 1.6]])          # behind the head
    region = dict(SO.FACE)
    f = SO.face_front(np.array([0.0, -2.0, 1.6]), X, eye_l, eye_r, up, region)
    assert f[0] == pytest.approx(0.03) and np.isnan(f[1]) and np.isnan(f[2]) and f[3] < 0
    assert SO.face_front(np.array([0.0, -2.0, 1.6]), X, eye_l, eye_r, up, dict(region, across=1.2))[1] == \
        pytest.approx(0.03)
    # seen from behind her the face shows nothing
    assert np.isnan(SO.face_front(np.array([0.0, 2.0, 1.6]), X, eye_l, eye_r, up, region)).all()


RIG = {"bones": {"h1": {"head": [0.0, 0.0, 1.2]}, "h2": {"head": [0.0, 0.0, 1.0]}},
       "chains": [{"family": "back_hair", "bones": ["h1", "h2"], "parents": [-1, 0], "anchor": "head",
                   "ends": [[0.0, 0.0, 1.0], [0.0, 0.0, 0.8]], "body_radius": [0.01, 0.01]}],
       "bodies": []}


class Scene:
    """The sample of a scene: the chain moved by a y offset a frame, a box (the prop's) about (0, 0, 1), a camera at
    (0, -5, 1) looking down +y."""

    def __init__(self, frames, dy):
        self.frames, self.dy = list(frames), np.asarray(dy, float)

    def bones(self, arm, names, frames):
        rest = np.tile(np.eye(4), (len(names), 1, 1))
        for i, b in enumerate(names):
            rest[i, :3, 3] = RIG["bones"][b]["head"]
        W = np.tile(rest, (len(frames), 1, 1, 1))
        W[..., 1, 3] += self.dy[[self.frames.index(f) for f in frames]][:, None]
        return W, rest, names

    def colliders(self, idx):
        return [{"kind": "box", "source": ["world", "", ""], "tag": "guitar_body", "M": np.eye(4) + np.pad(
            np.array([[0.0], [0.0], [1.0]]), ((0, 1), (3, 0))), "half": [0.3, 0.05, 0.3], "rnd": 0.0}]

    source_frames = CH.Data.source_frames

    def camera(self, frames, output=None):
        F = len(frames)
        M = np.eye(4)
        M[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        M[:3, 3] = [0.0, -5.0, 1.0]
        return {"names": ["cam"] * F, "world": np.tile(M, (F, 1, 1)), "lens": np.full(F, 50.0),
                "sensor": np.tile([36.0, 24.0], (F, 1)), "shift": np.zeros((F, 2)), "fisheye": np.zeros((F, 3)),
                "sensor_fit": {}, "resolution": [100, 200], "pixel_aspect": 1.0}


def test_frames_the_member_shows_with_the_chain_in_front_of_the_prop_are_counted_by_shot(tmp_path):
    (tmp_path / "rig.json").write_text(json.dumps(RIG), encoding="utf-8")
    (tmp_path / "mk.toml").write_text(
        '[project]\nfps = 30\nframe0 = 1\nduration = 1\n\n[[output]]\nname = "o"\nsize = [100, 200]\n\n'
        '[[cast]]\nname = "her"\nrig = "rig.json"\nshows = [[0.0, 0.8]]\n\n'
        '[[shot]]\nname = "a"\nfrom = 0.0\n\n[[shot]]\nname = "b"\nfrom = 0.5\n', encoding="utf-8")
    proj = Project.load(tmp_path)
    frames = list(range(1, 31))
    # in front (y -0.3, the box's face at -0.05) on 1-10 and 21-30, behind it on 11-20; she shows up to frame 24
    data = Scene(frames, [-0.3] * 10 + [0.3] * 10 + [-0.3] * 10)
    m = SO.StrandsOver()

    def run(**args):
        args = dict({"cast": "her", "families": ["back_hair"], "over": {"prop": "guitar"}}, **args)
        ctx = CH.Context(None, proj)
        st = m.needs(args, ctx, CH.Need())
        return m.compute(args, ctx, data, frames, st)
    value, detail = run()
    assert value == 14 and detail["frames_measured"] == 24
    assert {s: r["frames"] for s, r in detail["by_shot"].items()} == {"a": "1-10", "b": "21-24"}
    assert detail["by_shot"]["a"]["chains"] == {"h1": 10}
    assert 240 < detail["by_shot"]["a"]["max_mm"] < 260 and detail["lines"][0].startswith("a: 10 frames (1-10)")
    assert run(shots=["b"])[0] == 4
    assert run(margin_mm=300)[0] == 0
    with pytest.raises(CH.CheckError):
        run(over="hands")
