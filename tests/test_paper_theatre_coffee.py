"""The paper café dressed as a coffee house (mkmmd.core.paper_theatre_coffee, `cafe.coffee`; its meshes in
paper_theatre_parts, no bpy): the earlier cafés keep their roles and material indices, a camera close in front of her
sees nothing round her head but brick, the audience's lights come on, rock and go off on their times and stay inward of
their dolls, clear of her, and every new piece is a closed solid."""
import math

import numpy as np
import pytest

from mkmmd.blender.library.sets import paper_theatre_parts as P
from mkmmd.core import paper_theatre as PT
from mkmmd.core import paper_theatre_cafe as PC
from mkmmd.core import paper_theatre_coffee as PCO

SWAY = [[40.5333, "left"], [41.0333, "right"], [41.2933, "up"], [41.5433, "down"], [42.0333, "left"],
        [42.5233, "right"], [43.0133, "up"], [43.4833, "down"], [43.9833, "left", 0.5], [44.4733, "right", 0.5]]
SPEC = {"name": "theatre", "kind": "paper_theatre", "step": 12, "step_from": 0.0,
        "cafe": {"coffee": {"raise": [39.83, 40.33], "sway": SWAY, "lower": 44.7}}}


def _scene():
    o = PT.options(SPEC)
    lay, cafe = PT.scene(o)
    return o, lay, cafe


def _world(part, at=None):
    """Every plate's outline point of a Part in the set's frame (its plates' frames, the part's place or `at`)."""
    out = []
    for p in part.plates:
        V = np.stack([p.outline[:, 0], np.full(len(p.outline), p.y), p.outline[:, 1]], 1)
        if p.frame is not None:
            R, t = p.frame
            V = V @ np.asarray(R, float).T + np.asarray(t, float)
        out.append(V)
    return np.concatenate(out) + np.asarray(part.at if at is None else at, float)


def test_options_and_the_earlier_cafes_keep_their_roles():
    for bad in ({"coffee": True, "stage": True}, {"coffee": True, "hole": 3.0}, {"coffee": {"lights": 1}},
                {"coffee": {"sway": [[40.0, "left"]]}}, {"coffee": {"raise": 39.8, "sway": [[40.0, "wave"]]}},
                {"coffee": {"raise": 39.8, "sway": [[40.5, "left"], [40.2, "right"]]}},
                {"coffee": {"raise": 39.8, "lower": 39.0}}):
        with pytest.raises(PT.TheatreError):
            PT.options(dict(SPEC, cafe=bad))
    plain = PT.options({"name": "t", "kind": "paper_theatre", "cafe": {"hole": 29.4}})
    assert not set(PT.COFFEE_ROLES) & set(PT.roles(plain))
    earlier = (set(PT.ROLES) | set(PT.POND_ROLES) | set(PT.CAFE_ROLES) | set(PT.FARM_ROLES) | set(PT.STAGE_ROLES)
               | set(PT.OFFICE_ROLES))
    assert not set(PT.COFFEE_ROLES) & earlier            # an earlier role's material index never moves
    o, lay, cafe = _scene()
    assert {"glass", "brick", "iron", "rust", "light"} <= set(PT.roles(o)) and cafe.coffee is not None
    names = {p.name for p in lay.statics}
    assert {"brick_wall", "window", "pane", "boards", "table", "table1", "table2"} <= names
    assert not {"wall", "skyline", "border", "sky"} & names


def test_a_close_camera_sees_nothing_round_her_head_but_brick():
    """A close camera in front of her face at her eyes' height or a little above (her head 0.42 of a 9:16 frame's
    height: the picture 0.6 m high at her plane, 0.17 m each side of her) sees brick and nothing else round her head."""
    o, lay, cafe = _scene()
    pieces = [(p.name, _world(p)) for p in lay.statics if p.name not in ("brick_wall", "floor", "base", "boards",
                                                                           "table", "beam", "pane")]   # (the pane
    #                                                    shows only through the window, whose iron bounds it)
    for h in lay.hangs:
        pieces.append((h.name, _world(h.part, np.asarray(h.anchor) - (0.0, 0.0, h.length))))
    for d in cafe.coffee.dolls:
        pieces.append((d.name, _world(d.body, d.at)))
    for ex, ey, ez in ((0.0, -0.8, 1.08), (0.0, -1.0, 1.3), (0.05, -0.9, 1.2), (-0.05, -0.85, 1.15)):
        for name, V in pieces:
            behind = V[V[:, 1] > 0.05]
            k = -ey / (behind[:, 1] - ey)                  # where each point is seen on her plane (y = 0)
            x, z = ex + k * (behind[:, 0] - ex), ez + k * (behind[:, 2] - ez)
            hit = (np.abs(x - ex) < 0.17) & (np.abs(z - 1.17) < 0.3)
            assert not hit.any(), (name, (ex, ey, ez))


def _step_at(t):
    """A hair before the step of the set's grid held on t's frame."""
    return math.floor(t * 12.0 + 1e-6) / 12.0 - 1e-4


def test_the_lights_come_on_above_the_table_rock_and_go_off_on_their_times_inward_of_their_dolls():
    o, lay, cafe = _scene()
    _k, times, _i = PT.key_times(1, 361 + 2838, 361, 60.0, 12.0, 0.0)
    ch, hidden, _f = PC.motion(o, lay, cafe, times)
    on, off = _step_at(39.83), _step_at(44.7)
    up_t, sink = _step_at(40.33), _step_at(44.7) - PCO.SINK
    arm = {c.object: c.values for c in ch if c.path == "rotation_euler" and c.object.startswith("doll")}
    still = times < on - 1.0 / 12.0
    assert all(np.ptp(v[still]) == 0.0 for v in arm.values())    # still patrons until the count
    up_at = int(np.searchsorted(times, up_t))
    for d in cafe.coffee.dolls:
        assert len(d.lights) == 1                                 # one light, in the inner hand
        shown = ~hidden[f"{d.name}_light_{PCO.hand(d.inward)}"]
        assert not shown[times < on].any() and not shown[times > off].any()
        assert shown[(times > up_t) & (times < sink)].all()      # every step from up to the sink
        ang, length, _h, raised = PCO.arm_angles(o, d.inward, times)
        tip = PCO.tips(o, d, times)
        assert raised[shown].all() and (tip[shown, 2] > 1.0).all()   # never shown hanging, under the table's edge
        assert ang[up_at] == pytest.approx(d.inward * PCO.CENTRE) and length[up_at] == 1.0   # up ON its time
        for s in SWAY:                              # ON each time the pose is the move's
            i = int(np.searchsorted(times, _step_at(s[0])))
            _raised, lean, centre, _hop = PCO.pose(*s[1:])
            assert ang[i] == pytest.approx(d.inward * centre + lean, abs=1.5 if s[1] == "down" else 1e-6)
        mid = (times >= _step_at(SWAY[0][0])) & (times < sink)
        x, z = tip[mid, 0], tip[mid, 2]
        assert (z > 1.33).all() and (z < 1.56).all()
        assert (np.abs(x) > 0.28).all()                         # never reaching her
        assert (d.inward * (x - d.at[0]) > -0.13).all()         # over the doll or inward of it, never out
    d = cafe.coffee.dolls[0]
    i = int(np.searchsorted(times, _step_at(SWAY[2][0])))     # "up" is higher than "left"
    j = int(np.searchsorted(times, _step_at(SWAY[0][0])))
    assert PCO.tips(o, d, times[i:i + 1])[0, 2] > PCO.tips(o, d, times[j:j + 1])[0, 2]


def test_the_new_pieces_are_closed_outward_solids():
    o, lay, cafe = _scene()
    parts = [p for p in lay.statics if p.name in ("window", "pane", "column", "chalkboard", "shelf", "table",
                                                    "table1")]
    parts += [h.part for h in lay.hangs]
    for d in cafe.coffee.dolls[:2]:
        parts += [d.body] + list(d.arms.values()) + list(d.lights.values())
    for part in parts:
        m = P.part_mesh(part, 1)
        assert m.volume() > 0, part.name
