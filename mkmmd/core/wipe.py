"""The melt: a game's screen wipe as a transition, bpy-free (docs/design.md: Transitions and inserts, `melt`): the
outgoing picture slides down in narrow columns, each starting a little after its neighbour, the incoming picture behind.
mkmmd.core.transition checks and places it; this module checks its keys and says where every column stands on a frame.
mkr-post draws it (fx/columns.rs, after the frame effects, on finished frames: an insert's split frame whole): there is
no CPU path. Two forms, both of a pass that draws the frames in order, mkr-post keeping one finished frame (`held`, a
`hold` op after its effects, mkmmd.cutfx.CutFx.hold_op):
  - inside the film it begins ON its cut: the last frame before the cut, held still as the game holds its old screen,
    slides down over the new shot's live finished frames (`over`), gone on the frame after the window;
  - at the clip's end (`at` = `[project] duration`) it is the loop's wrap and ends ON the clip's end: the live finished
    frames slide down over frame 0 as it was finished when the pass drew it.

The columns are `width` px wide (at 1080 on the short side); each waits `stagger` of the window at most before it
moves, by a seeded walk over `steps` levels (`seed`): neighbours differ by a level at most, so the wipe's lower edge is
a ragged run of steps, never noise. A column, once it moves, falls faster and faster, as the game's own does. The
columns move on twos (even clip frames); on the window's last frame the slowest column has nearly left, on the frame
after it every column has."""
import math
import random

KEYS = {"at", "kind", "dur", "width", "seed", "stagger", "steps"}
DUR = 1.0
DEFAULTS = {"width": 6.0, "seed": 1, "stagger": 0.4, "steps": 16}
FALL = 1.7                      # a moving column's place: its share of the way to the power FALL (it gathers speed)


def normalize(spec, out, palette, what):
    """A melt's own keys checked and filled in (`out` has at, kind, dur)."""
    from .transition import TransitionError

    def num(k, lo, hi, integer=False):
        v = spec.get(k, DEFAULTS[k])
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi or (integer and int(v) != v):
            raise TransitionError(f"{what}: {k} = {v!r}: expected a {'whole ' if integer else ''}number in "
                                  f"{lo} .. {hi}")
        return int(v) if integer else float(v)
    out["width"] = num("width", 1.0, 256.0)
    out["seed"] = num("seed", 0, 2 ** 31 - 1, integer=True)
    out["stagger"] = num("stagger", 0.0, 0.9)
    out["steps"] = num("steps", 1, 256, integer=True)
    return out


def columns(tr, size):
    """(column width in px, how many) on a `size` (w, h) output."""
    w, h = int(size[0]), int(size[1])
    px = max(1, int(round(tr["width"] * min(w, h) / 1080.0)))
    return px, int(math.ceil(w / px))


def starts(tr, n):
    """Each of `n` columns' wait, as a share of the window: a seeded walk over the levels, neighbours a level apart at
    most."""
    rnd = random.Random(tr["seed"])
    s = tr["steps"]
    lv = [rnd.randrange(s)]
    for _ in range(1, n):
        lv.append(min(s - 1, max(0, lv[-1] + rnd.choice((-1, 0, 1)))))
    return [0.0 if s == 1 else tr["stagger"] * v / (s - 1) for v in lv]


def moves(tr, frame0):
    """The window's moves: its even clip frames, then the first even frame after it (where every column has gone)."""
    end = tr["last"] + 1
    return [f for f in range(tr["first"], end) if (f - frame0) % 2 == 0] + [end + (end - frame0) % 2]


def offsets(tr, frame, size, frame0):
    """How far down (px) each column of the outgoing picture has slid on `frame`, as whole pixels."""
    h = int(size[1])
    px, n = columns(tr, size)
    mv = moves(tr, frame0)
    held = [f for f in mv if f <= frame]
    m = len(held) - 1 if held else -1                       # the move this frame holds (-1: none yet, the first odd frame)
    u = (m + 1) / len(mv) if mv else 1.0
    out = []
    for a in starts(tr, n):
        v = 0.0 if u <= a else min(1.0, (u - a) / (1.0 - a))
        out.append(int(round(h * v ** FALL)))
    return out
