"""The desktop computer, bpy-free: a key goes down ON the step that holds its moment and only for its step or hold, its
anchor is the top of its own cap, the disk goes in at an even pace and clicks home ON its step, inside the case."""
import numpy as np
import pytest

from mkmmd.blender.library.props import desktop_computer_parts as CP
from mkmmd.core import desktop_computer as C
from mkmmd.core import floppy_disk as F


def test_a_key_goes_down_on_its_step_for_its_step_or_its_hold():
    O = C.options({"press": [[1.04, "space"], [2.0, "up", 0.5]], "hold": {"left": [[3.0, 3.25]]}, "step": 12,
                   "step_from": 0.0})
    t = np.arange(0.0, 4.0, 1.0 / 12.0)
    on = lambda key: list(np.round(t[C.down(O, key, t) > 0] * 12).astype(int))
    assert on("space") == [12]                                     # 1.04 is in the step from 1.0: down ON it, one step
    assert on("up") == list(range(24, 30))                         # down 2.0 to 2.5
    assert on("left") == [36, 37, 38]
    assert on("down") == []
    assert C.pressed(O) == ["up", "left", "space"]
    O = C.options({"press": [[15.0833, "space"]]})                  # frame 905's second, truncated: ON its step
    assert list(C.down(O, "space", [15.0, 181 / 12.0, 182 / 12.0])) == [0.0, 1.0, 0.0]
    for bad in ({"press": [[1.0, "q3"]]}, {"press": [[1.0]]}, {"hold": {"up": [[2.0, 1.0]]}}, {"insert": [2.0, 1.0]},
                {"tilt": 40}, {"label": "x"}):
        with pytest.raises(C.ComputerError):
            C.options(bad)


def test_each_live_key_anchor_is_the_top_of_its_own_cap():
    O = C.options({"keyboard": [0.05, -0.38, 12.0]})
    A = C.anchors(O)
    for nm, (mesh, rest, up) in CP.keys(O, live=True).items():
        top = mesh.V @ up
        p, d = np.array(A[f"key_{nm}"][0]), np.array(A[f"key_{nm}"][1])
        assert np.allclose(d, up, atol=1e-5)
        assert (p - rest) @ up == pytest.approx(top.max(), abs=1e-4)         # level with the cap's top
        lateral = mesh.V - np.outer(mesh.V @ up, up)
        assert np.linalg.norm(p - rest - ((p - rest) @ up) * up) < 1e-4       # over its middle
        assert np.abs(lateral).max() < C.KEYS[nm][2] / 2 + 1e-3
    keys = CP.keys(O)                                                  # the other caps keep clear of the live ones
    for nm in C.LIVE:
        p = np.array(A[f"key_{nm}"][0])
        assert np.min(np.linalg.norm(keys.V[:, :2] - p[:2], axis=1)) > 0.005


def test_the_disk_slides_in_and_clicks_home_on_its_step_inside_the_case():
    O = C.options({"insert": [2.0, 2.5], "step": 12, "step_from": 0.0})
    t = np.arange(1.5, 3.0, 1.0 / 12.0)
    d, there = C.disk_in(O, t)
    assert not there[t < 2.0 - 1e-6].any() and there[t >= 2.0 - 1e-6].all()
    inside = d[there]
    assert np.all(np.diff(inside) >= -1e-12)                          # never backs out
    k = int(np.argmin(np.abs(t - 2.5)))
    assert d[k] == pytest.approx(C.DISK_HOME) and d[k] - d[k - 1] == pytest.approx(C.DISK_CLICK + (d[k - 1] - d[k - 2]))
    assert list(C.eject_out(O, t[[k - 1, k]])) == [0.0, 1.0]
    lead = C.FRONT + d[there] + F.SIZE[1] / 2
    assert lead[0] == pytest.approx(C.FRONT + C.DISK_START) and np.all(lead < C.BACK - 0.1)
    home = C.FRONT + C.DISK_HOME - F.SIZE[1] / 2                       # the trailing edge home: inside the front
    assert C.FRONT < home < C.FRONT + 0.01
    disk = CP.drive_disk()
    assert disk.V[:, 2].max() + C.SLOT[1] < C.SLOT[1] + C.SLOT[3] / 2   # it passes the slot's mouth
    assert np.ptp(disk.V[:, 0]) < C.SLOT[2]
