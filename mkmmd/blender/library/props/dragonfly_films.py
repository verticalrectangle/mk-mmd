"""The dragonfly's wing films keyed (docs/design.md: Flights): no Blender here, so both the prop's builder
(`dragonfly.py`) and the `wire` stage (`build/flight.py`, which runs natively too) key them with it."""
import numpy as np

from ....core import dragonfly as DF
from ....core import paper_theatre as PT
from ...keys import set_fcurve


def key_films(variants, frame_start, frame_end, frame0, fps, step, step_from, hold=None):
    """Show one film variant of every wing a pose (pose k: variant k % FILMS; `variants` [[object, ...] per variant]),
    keyed CONSTANT on every frame or on the step grid; `hold` (n,) bool over every frame keeps the variant it had when
    the hold began (a perched dragonfly's wings stop shimmering)."""
    keys, times, _interp = PT.key_times(frame_start, frame_end, frame0, fps, step, step_from)
    shown = np.round(frame0 + times * fps)
    pose = DF.poses(shown, frame0, fps, step, step_from)
    if hold is not None:
        idx = np.clip((shown - frame_start).astype(int), 0, len(hold) - 1)
        held = np.asarray(hold, bool)[idx]
        for i in range(1, len(pose)):
            if held[i]:
                pose[i] = pose[i - 1]
    which = np.mod(pose, DF.FILMS)
    for v, objs in enumerate(variants):
        hidden = (which != v).astype(float)
        for o in objs:
            for attr in ("hide_render", "hide_viewport"):
                setattr(o, attr, bool(hidden[0]))
                set_fcurve(o, attr, 0, keys, hidden, interp="CONSTANT")
