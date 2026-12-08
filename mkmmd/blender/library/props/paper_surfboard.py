"""paper_surfboard: a longboard cut from card, 2.1 m by 0.54 m at the scale of a figure 1.5 m tall, a stripe down the
middle of its deck and a fin under its tail (the outlines and the card are mkmmd/core/paper_surfboard.py, the meshes
paper_surfboard_parts.py beside it). Nothing moves on it: a `[[key]]` on the root, `attach` or `wear` moves it.

    [[prop]]
    name = "board"
    card = "library:paper_surfboard"
    at = [0.0, 0.0, 0.0]
    slots = { deck = "gold", stripe = "love" }

    [pose.her]
    feet = "board:deck"

It lies flat in its own frame: the bottom at z = 0, the deck at z = 0.04, the nose toward -Y, the tail toward +Y, the
origin under the middle of the deck. Anchors (the card): use.feet `deck` (standing on it), use.rest `deck` with
use.anchor `head` and `hips` (lying along it, head to the nose), use.grip `carry` and use.anchor `carry` (the balance
point on the right rail: under an arm), use.anchor `tail` (stood upright on its tail: turn +Y down) and use.grip
`upright` (one hand on the rail about 1.2 m up from the tail), use.anchor `nose`, use.surface `deck`.

Options (the `slots`): fin (true), stripe_to (metres from the nose tip where the stripe ends; default near the tail:
its full length) and the colour roles of mkmmd.core.paper_surfboard.ROLES (deck, rail, bottom,
stripe, fin). Objects `<name>_board` (one mesh, a material per role: `<name>_<role>`) and `<name>_col_deck` (a hidden
box under the deck's middle, its top on the deck: the card's collider, which her hair and clothes lie on). Flat card on
purpose: the board is tagged `mk_form_exempt`."""
from ....core import paper_surfboard as SB
from ....core import shell as CS
from .. import shell as SH
from . import paper_surfboard_parts as SBP
from . import parent_cutout_mats as MT
from . import register
from . import showkit as SK

FLAT = "flat card: a surfboard cut from card (its stripe and its fin)"


@register("paper_surfboard")
def paper_surfboard(name, coll, root, slots=None):
    slots = dict(slots or {})
    O = SB.options(slots)
    roles = SK.roles(slots, SB.ROLES, "paper_surfboard")
    mats = {}
    for key in SB.MATS:
        c = SK.rgb(roles[key], slots, f"paper_surfboard: {key}")
        mats[key] = MT.paper(f"{name}_{key}", c, tuple(min(1.0, 1.12 * v + 0.02) for v in c))
    ob = SB.objects(name)
    board = SH.mesh_object(ob["board"], SBP.board(O["fin"], O["stripe_to"]), coll, root, lambda i: mats[SB.MATS[i]])
    SH.exempt(board, FLAT)
    (cx, cy, cz), size = SB.collider_box()
    box = SH.mesh_object(ob["col_deck"], CS.rounded_box(tuple(size), r=SB.COL["rnd"]), coll, root,
                         lambda i: mats["bottom"], loc=(cx, cy, cz))
    SH.as_collider(box)
    SH.exempt(box, "a collider: the deck under her, never rendered")
    return SB.card(name, O, roles)
