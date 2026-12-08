"""paper_road: a road of paper for the paper theatre, with a queue of card cars standing on it, a horizon of paper
hills and a back cloth behind them, and scenery on a runner along its verges that a hand pulls back a step at a time
(the layout and the crawl are mkmmd/core/paper_road.py; the cars are paper_car's saloon, paper_car_parts.py).

    [[prop]]
    name = "road"
    card = "library:paper_road"
    slots = { lanes = 2, lane = 1.7, end = 60.0, cars = [[-0.85, 3.2], [-0.85, 6.4], [0.85, 4.8]],
              crawl = [[13.0, 0.4], [18.2, 0.8]], step = 12, step_from = 12.5, backcloth = "#0099CD" }

Objects (`<name>_`): `road` (the strip, its dashes, kerbs and verges), `queue` (every car of the queue, one mesh),
`scenery` (the trees, poles and bushes; keyed along y by `crawl`), `horizon` (the sky flat and the hills) and
`backcloth` (one flat colour, between the hills and the sky)."""
from ....core import paper_car as PC
from ....core import paper_road as PR
from ..sets import paper_theatre_parts as P
from . import paper_car_parts as CP
from . import register
from . import showkit as SK
from .paper_car import _mats, _obj
from .paper_toy import _grid, _key

@register("paper_road")
def paper_road(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = PR.options(slots)
    defaults = dict(PR.ROLES)
    defaults.update({k: v for k, v in PC.ROLES.items()})
    roles = SK.roles(slots, defaults, "paper_road")
    mats = _mats(name, roles, slots, "paper_road", CP.ROAD_MATS)
    seed = P.seed_of("paper_road", O["seed"])
    _obj(f"{name}_road", CP.road(O), coll, root, mats)
    _obj(f"{name}_horizon", CP.horizon(O, seed), coll, root, mats)
    _obj(f"{name}_backcloth", CP.backcloth(O, seed), coll, root, mats)
    scen = _obj(f"{name}_scenery", CP.scenery(O, seed), coll, root, mats)
    grid = _grid(O)
    _key(scen, "location", grid, PR.runner(O, grid.times, grid.arrive), index=1)
    q = CP.queue(O)
    if q is not None:
        _obj(f"{name}_queue", q, coll, root, mats)
    return PR.card(name, O, {k: roles[k] for k in PR.ROLES})
