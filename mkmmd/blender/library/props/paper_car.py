"""paper_car: a toy car cut from card for the paper theatre, and paper_gauge: a dial gauge of card with no letters or
digits (the layout, outlines and motion are mkmmd/core/paper_car.py and paper_gauge.py, the meshes paper_car_parts.py
beside this file). Everything that moves is paper moved by hand, keyed on the theatre's step grid.

    [[prop]]
    name = "car"
    card = "library:paper_car"
    slots = { kind = "open", honk = [12.69], cough = [19.64, 19.9], idle = [[12.0, 19.64]],
              steer = [[12.5, 0.0], [12.8, -20.0]], step = 12, step_from = 12.5 }

    [[prop]]
    name = "fuel"
    card = "library:paper_gauge"
    parent = "car_body"                 # it shakes with the body
    at = [0.52, -0.40, 0.76]
    rot = [-20.0, 0.0, 35.0]
    slots = { level = [[17.48, 0.22], [19.64, 0.0]], step = 12, step_from = 17.4666 }

Objects of `paper_car` (`<name>_`): `body` (an empty: what shakes; under it `shell`, the open car's `column` with its
`wheel`, `honk` and the puffs `puff<k>`), `wheels` (on the root: they stand on the floor). Of `paper_gauge`: `face`
and `needle` (turns about its local y)."""
import math

import numpy as np

from ....core import paper_car as PC
from ....core import paper_gauge as PG
from .. import shell as SH
from . import paper_car_parts as CP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK
from .paper_toy import _empty, _grid, _key, _key_shown

FLAT = "card and paper: a toy car for the paper theatre"


def _mats(name, roles, slots, kind, order):
    out = []
    for role in order:
        c = SK.rgb(roles[role], slots, f"{kind}: {role}")
        out.append(MT.paper(f"{name}_{role}", c, tuple(min(1.0, 1.1 * v + 0.02) for v in c)))
    return out


def _obj(name, mesh, coll, parent, mats, loc=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0)):
    o = SH.mesh_object(name, mesh, coll, parent, lambda i: mats[i], loc=loc, rot=rot)
    o.rotation_mode = "XYZ"
    SH.exempt(o, FLAT)
    return o


@register("paper_car")
def paper_car(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PC.options(slots)
    roles = SK.roles(slots, PC.ROLES, "paper_car")
    mats = _mats(name, roles, slots, "paper_car", PC.MATS)
    ob = PC.objects(name, O)
    grid = _grid(O)
    times = grid.times
    body = _empty(ob["body"], coll, root)
    dz, pitch = PC.body_motion(O, times, grid.arrive)
    _key(body, "location", grid, dz, index=2)
    _key(body, "rotation_euler", grid, np.radians(pitch), index=0)
    _obj(ob["shell"], CP.shell(O), coll, body, mats)
    _obj(ob["wheels"], CP.wheels(), coll, root, mats)
    if O["kind"] == "open":
        A, C = PC.steer_axis(O)
        column = _empty(ob["column"], coll, body, loc=tuple(C))
        column.rotation_euler = (-math.radians(90.0 - O["cockpit"]["rake"]), 0.0, 0.0)
        wheel = _obj(ob["wheel"], CP.steering_wheel(O), coll, column, mats)
        _key(wheel, "rotation_euler", grid, -np.radians(PC.eased(
            [(grid.arrive(t), v) for t, v in O["steer"]], times)), index=2)
    honk = _obj(ob["honk"], CP.honk(), coll, body, mats, loc=O["honk_at"], rot=(-PC.HONK["tilt"], 0.0, 0.0))
    s = PC.honk_scale(O, times, grid.arrive) * O["honk_size"]
    _key(honk, "scale", grid, np.repeat(np.maximum(s, 1e-3)[:, None], 3, 1))
    _key_shown(honk, grid.keys, s > 0)
    for k in range(len(O["cough"])):
        p = _obj(ob[f"puff{k}"], CP.puff(k), coll, root, mats, loc=PC.EXHAUST, rot=(0.0, 0.0, PC.PUFF["yaw"]))
        off, sc = PC.puff_motion(O, k, times, grid.arrive)
        _key(p, "location", grid, np.asarray(PC.EXHAUST) + off)
        _key(p, "scale", grid, np.repeat(np.maximum(sc, 1e-3)[:, None], 3, 1))
        _key_shown(p, grid.keys, sc > 0)
    return PC.card(name, O, roles)


@register("paper_gauge")
def paper_gauge(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PG.options(slots)
    roles = SK.roles(slots, PG.ROLES, "paper_gauge")
    mats = _mats(name, roles, slots, "paper_gauge", PG.MATS)
    grid = _grid(O)
    _obj(f"{name}_face", CP.gauge_face(O), coll, root, mats)
    needle = _obj(f"{name}_needle", CP.gauge_needle(O), coll, root, mats)
    _key(needle, "rotation_euler", grid, np.radians(PG.needle(O, grid.times, grid.arrive)), index=1)
    r = 0.5 * O["size"]
    return {"size": [2.2 * r, 0.02, 2.2 * r], "origin": "center", "front": "-Y", "slots": dict(roles),
            "use": {"look": [{"name": "gauge", "point": [0.0, 0.0, 0.0], "object": f"{name}_face"}],
                    "anchor": [{"name": "pivot", "point": [0.0, 0.0, 0.0]}]},
            "gauge": {"size": O["size"], "sweep": O["sweep"], "level": [list(k) for k in O["level"]]}}
