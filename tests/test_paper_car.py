"""The card toy car, its dial gauge and the paper road (mkmmd.core.paper_car, paper_gauge, paper_road)."""
import numpy as np
import pytest

from mkmmd.core import paper_car as PC
from mkmmd.core import paper_gauge as PG
from mkmmd.core import paper_road as PR

FPS = 60.0


def _arrive(t):
    """A 12-a-second grid from 0: the step held on t's frame, a hair early (as paper_toy.Grid.arrive)."""
    f = np.floor(t * FPS + 1e-6)
    return (5 * np.floor(f / 5)) / FPS - PC.EARLY


def test_option_keys_are_not_colour_roles():
    # a slot is read both as an option and as a colour role: one name for both breaks the build
    assert not set(PC.OPTION_KEYS) & set(PC.ROLES)
    assert not {"icon", "size", "sweep", "bounce", "level", "step", "step_from", "on"} & set(PG.ROLES)
    road = {"start", "end", "lanes", "lane", "verge", "spacing", "horizon", "width", "step", "step_from", "on", "scenery", "scenery_size",
            "seed", "cars", "crawl", "sky_top"}
    assert not road & (set(PR.ROLES) | set(PC.ROLES))

def _inside(poly, p):
    """Even-odd point in polygon (y, z)."""
    n, hit = len(poly), False
    for i in range(n):
        (y0, z0), (y1, z1) = poly[i], poly[(i + 1) % n]
        if (z0 > p[1]) != (z1 > p[1]) and p[0] < y0 + (p[1] - z0) * (y1 - y0) / (z1 - z0):
            hit = not hit
    return hit


def test_a_dash_reaching_back_over_the_footwell_leaves_the_feet_and_shins_free():
    O = PC.options({"cowl": 0.86, "cowl_depth": 0.25, "door": 0.74, "wheel": [0.15, 0.84], "rake": 30})
    front = PC.bonnet_profile(O)
    feet = O["cockpit"]["dash_y"] - 0.07, PC.Z_FLOOR + 0.05              # under the dash, in front of its face
    assert not _inside(front, feet) and not _inside(front, (-0.12, 0.45))
    assert _inside(front, (O["cockpit"]["dash_y"] - 0.02, 0.84))          # its top reaches back to the face
    assert PC.card("car", O, {})["use"]["anchor"][2]["point"][1:] == [-0.05, 0.86]
    assert PC.bonnet_lines(O) == [] and PC.bonnet_lines(PC.options({"bonnet_lines": True, "cowl": 0.86}))
    for line, x0, x1 in PC.bonnet_lines(PC.options({"bonnet_lines": True, "cowl": 0.86, "cowl_depth": 0.25})):
        assert line[:, 0].max() < -0.3 and not _inside(front, line[len(line) // 2 + 1])   # front part, proud of the top
    with pytest.raises(PC.CarError):                                      # the wheel behind the dash's face
        PC.options({"cowl_depth": 0.25, "wheel": [-0.1, 0.8]})



def test_needle_on_the_pin_on_its_step_and_knocked_back():
    O = PG.options({"level": [[17.0, 0.2], [19.4, 0.05], [19.64, 0.0]], "sweep": 55, "bounce": 7})
    f = np.arange(1160, 1200, 5)                                  # the steps' first frames
    a = dict(zip(f.tolist(), PG.needle(O, f / FPS, _arrive)))
    assert a[1170] > -54                                          # not there on the step before
    assert a[1175] == pytest.approx(-55 + 7)                      # ON 19.64 (frame 1178, its step 1175): knocked back
    assert a[1180] == pytest.approx(-55 + 7 * 0.35)
    assert a[1185] == pytest.approx(-55) and a[1195] == pytest.approx(-55)
    assert PG.angle(O, 1.0) == pytest.approx(55)


def test_cough_jumps_the_body_and_the_engine_dies():
    O = PC.options({"idle": [[0.0, 19.64]], "cough": [19.64, 19.89], "step": 12})
    t = np.arange(1100, 1260, 5) / FPS + 0.5 / FPS
    dz, pitch = PC.body_motion(O, t, _arrive)
    before, after = t < 19.6, t > 19.64 + 0.25 + PC.COUGH["len"]
    assert np.ptp(dz[before]) > 0                                  # it shivers while it idles
    assert np.all(dz[after] == 0) and np.all(pitch[after] == 0)    # dead still after the second cough
    assert dz[(t > 19.64) & (t < 19.8)].max() > 0.5 * PC.COUGH["jump"]
    off, s = PC.puff_motion(O, 1, t, _arrive)
    assert np.all(s[t < 19.83] == 0) and s[(t > 19.9) & (t < 20.2)].min() > 0
    # a car without `cough_kick` coughs as it always did: a soft bounce over a quarter second, the pitch alternating,
    # the puff growing slowly where it leaves (the numbers it was built with)
    step = lambda f: np.flatnonzero(np.isclose(t, f / FPS + 0.5 / FPS))[0]     # noqa: E731  (the test's steps)
    u = (t[step(1180)] - _arrive(19.64)) / 0.25
    w = np.sin(np.pi * np.clip(u, 0, 1)) * (1.0 - 0.3 * u)
    assert dz[step(1180)] == 0.035 * w and pitch[step(1180)] == 2.5 * np.sin(2 * np.pi * u)
    off0, s0 = PC.puff_motion(O, 0, t, _arrive)
    uu = np.clip((t[step(1190)] - _arrive(19.64)) / 0.9, 0, 1)
    assert off0[step(1190), 2] == 0.35 * uu and s0[step(1190)] == 0.35 + (2.2 - 0.35) * np.sqrt(uu)
    # `cough_kick`: up ON each cough's step, still between them (two jumps, not one shake), the first puff risen off the
    # stack when the second pops
    K = PC.options({"idle": [[0.0, 19.64]], "cough": [19.64, 19.89], "step": 12, "cough_kick": True})
    dz, pitch = PC.body_motion(K, t, _arrive)
    assert dz[step(1175)] > 0.8 * PC.KICK["jump"] and dz[step(1190)] > 0.8 * PC.KICK["jump"]
    assert dz[step(1185)] == 0 and np.all(dz[after] == 0)
    off0, s0 = PC.puff_motion(K, 0, t, _arrive)
    assert s0[step(1175)] > 0.5 and off0[step(1190), 2] > 1.5 * PC.PUFF["size"]


def test_scenery_crawls_a_step_at_a_time():
    O = PR.options({"crawl": [[13.0, 0.3], [14.0, 0.6]]})
    t = np.array([12.9, 13.0, 13.5, 14.0, 15.0])
    assert PR.runner(O, t, lambda x: x - 1e-3).tolist() == [0.0, 0.3, 0.3, 0.6, 0.6]
    with pytest.raises(PC.CarError):
        PR.options({"crawl": [[14.0, 0.3], [13.0, 0.6]]})


def test_a_seated_puppet_let_go_slumps_without_sinking_through_her_seat():
    from mkmmd.core import marionette as MR
    legs = {s: {"thigh": 0.3, "shin": 0.25, "foot": 0.1} for s in "LR"}
    ts = np.arange(12.0, 20.0, 1 / 60)
    at = lambda t: int(np.searchsorted(ts, t))                            # noqa: E731
    P = MR.normalize({"prop": "strings", "from": 10.0, "slack": {"t": 14.3, "up": 28.0, "sink": 0.0}}, None)
    P["parts"] = ("head", "wrist_L", "wrist_R")
    b = MR.body_plan(ts, P, MR.cross_plan(ts, P, 0.2), legs)
    assert np.abs(b["dip"][at(15.5):]).max() < 1e-6                       # the seat holds her
    assert np.degrees(b["head_nod"][at(15.5)]) > 30.0                     # but her head drops
