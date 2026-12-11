"""mk post's refusal before a run (mkmmd.postgpu.clash): an entry mkr-post alone draws, then one the CPU alone draws on
the same frames, would hand the first to the CPU half way through; the run stops before its first frame, naming both."""
from mkmmd import framefx as FF
from mkmmd import postgpu as PG
from mkmmd.core import palette as PAL
from mkmmd.core import transition as TR

FPS, F0, W, H = 30, 1, 96, 64


def clash(*fx):
    data = {"project": {"duration": 2.0}, "output": [{"name": "t", "size": [W, H]}],
            "shot": [{"name": "a", "from": 0.0, "to": 2.0}], "fx": list(fx)}
    pl = TR.plan(data, FPS, F0, PAL.get("rose-pine-moon"))
    ffx = FF.FrameFx(pl["fx"], (W, H), fps=FPS, frame0=F0, frame_of={}.get, point_of=None,
                     sprite_of=lambda refs: [str(r) for r in refs])
    return PG.clash(ffx)


NATIVE = {"kind": "mosh", "from": 0.0, "to": 1.5, "flow": {"kind": "drift", "add": True}}
CPU = {"kind": "fog", "from": 1.0, "to": 2.0}


def test_a_native_only_entry_before_a_cpu_only_one_on_the_same_frames_is_refused_naming_both():
    why = clash(NATIVE, CPU)
    assert why is not None
    assert "fx 0 (mosh)" in why and "fx 1 (fog)" in why and "1.00 - 1.47 s" in why


def test_the_other_order_or_apart_is_drawn():
    assert clash(CPU, NATIVE) is None
    assert clash(NATIVE, dict(CPU, **{"from": 1.6})) is None


def test_a_native_mosh_holding_a_frame_an_effect_before_it_draws_off_its_first_frame_is_refused():
    """A tint over everything, then a mosh holding 0.5 s along a flow it adds from 0.6 s: mkr-post takes that held
    picture only on the span's own first frame, so the whole mosh would fall to the CPU, which refuses it: named before a
    frame is made. Started on its held second it is drawn."""
    tint = {"kind": "tint", "from": 0.0, "to": 2.0}
    late = {"kind": "mosh", "from": 0.6, "to": 0.8, "hold": 0.5, "flow": {"kind": "zoom", "add": True}}
    why = clash(tint, late)
    assert why is not None and "fx 1 (mosh)" in why and "`from` = `hold`" in why
    assert clash(tint, dict(late, **{"from": 0.5})) is None
    assert clash(late, dict(tint, **{"from": 0.0})) is None
