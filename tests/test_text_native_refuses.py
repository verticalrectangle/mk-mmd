"""The text stage's refusals natively (mkmmd/blender/build/text.py `native_refuses`): from the tables alone, exactly
what the native screen type refuses (mkmmd/native/screentype.py `refuses`) plus value and reveal together."""
from types import SimpleNamespace

import pytest

from mkmmd.blender.build import text as TX

KEYS = [[0.0, 0.0], [1.0, 0.02]]
WOBBLE = {"amp": [[0.0, 1.0]], "phase": [[0.0, 0.0], [1.0, 2.0]]}


def why(**entry):
    word = {"name": "w", "text": "word", "screen": True, **entry}
    return TX.native_refuses(SimpleNamespace(data={"text": [word]}, project={}))


def test_plain_screen_words_are_native():
    assert why() is None
    assert why(kinetic={"scale": [[0.0, 0.5], [0.3, 1.0]], "weight": KEYS}) is None
    assert why(kinetic={"weight": KEYS}, outline={"color": "text"}) is None              # Weight with an outline
    assert why(kinetic={"tracking": [[0.0, 1.2], [1.0, 1.2]]}, outline={"color": "text"}) is None    # constant
    assert why(lyrics={"spread": False}, outline={"color": "text"}) is None
    assert why(kinetic={"scale": KEYS}, reveal={"from": 0.0, "to": 1.0}) is None         # Reveal
    assert why(lyrics={"weight": {}, "style": "type", "spread": False}, outline={"color": "text"}) is None
    assert why(kinetic={"wobble": WOBBLE}, backing={"color": "text"}) is None


@pytest.mark.parametrize("entry, says", [
    ({"kinetic": {"drip": {"t": 1.0}}}, "Drip"),
    ({"kinetic": {"orbit": {"keys": KEYS, "track": "ball"}}}, "orbit that tracks"),
    ({"kinetic": {"bend": {"radius": 0.3}, "weight": KEYS}}, "bend with tracking, wobble or weight"),
    ({"kinetic": {"bend": {"radius": 0.3}, "tracking": [[0.0, 1.0], [1.0, 1.2]]}}, "bend with tracking"),
    ({"value": {"keys": KEYS}, "reveal": {"from": 0.0, "to": 1.0}}, "value and reveal together"),
    ({"lyrics": {"layout": {"kind": "ring", "center": "ball"}}}, "orbit that tracks"),
    ({"lyrics": {"layout": {"kind": "ring"}}}, "bend with tracking"),
    ({"lyrics": {"layout": {"kind": "ring"}, "spread": False, "weight": {}}}, "bend with tracking, wobble or weight"),
    ({"lyrics": {"leave": "drip"}}, "Drip"),
    ({"kinetic": {"wobble": WOBBLE}, "outline": {"color": "text"}}, "an outline on a wobbling word"),
    ({"lyrics": {"wobble": True}, "outline": {"color": "text"}}, "an outline on a wobbling word"),
    ({"kinetic": {"tracking": [[0.0, 0.8], [1.0, 1.4]]}, "outline": {"color": "text"}}, "an outline on a keyed Tracking"),
    ({"lyrics": {}, "outline": {"color": "text"}}, "an outline on a keyed Tracking"),          # the spread's Tracking
])
def test_refused_by_name(entry, says):
    assert says in why(**entry)


def test_drip_is_refused_off_screen_too_and_the_rest_only_on_screen():
    assert "Drip" in why(screen=False, kinetic={"drip": {"t": 1.0}})
    assert why(screen=False, kinetic={"wobble": WOBBLE}, outline={"color": "text"}) is None


def test_a_ring_without_spread_bends_natively():
    for spread in (False, {"scale": 0.0}, {"scale": 1e-12}):
        assert why(lyrics={"layout": {"kind": "ring"}, "spread": spread}) is None
    assert "bend with tracking" in why(lyrics={"layout": {"kind": "ring"}, "spread": {"scale": 0.5}})
