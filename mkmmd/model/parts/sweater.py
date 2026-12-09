"""The off-shoulder sweater (part `sweater`, numpy only), made as knitwear is made: separate pieces with clean, even
rows of stitches (lofted rings), each with the thickness of knit at its edges, and the bands ribbed in their shape, not
only in their colour:

  band       a thick folded rib round the top of her body: her chest, her upper arms and her back as one piece, the
             shoulders bare. Its top line is `chest` below the shoulder joints were her arms hanging straight down
             (round her chest and back that line is level, round each upper arm it is a ring across the arm; the two
             meet over the front and the back of the armpit; the arm bones' share of the skin decides, within `reach`
             of the upper arm's bone, fading over `fade`, so the shoulder girdle's share of her upper back does not bend
             it), plus `under` metres right under each arm (fully within a third of `under_span` turns of straight under
             it, fading out at `under_span`, and only within `under_width` of the joint's depth): a slit the arm hides.
             The band is `height` deep below that line. Its rows are pulled taut as an elastic rib is: round her chest
             and back in their own level planes (across the cleavage), on the skin round her arms, out of the skin's
             hollows (Skin.bridge, a ball of `bridge`), smoothed `smooth` times, and `turn_smooth` times more where it
             turns from her body onto an arm (so each row runs on over the fold there). It stands `offset` off them
             (along their normals, smoothed, so a tight crease does not fold its face over itself), slightly full in
             the middle, its top rolled over to the skin (a round of half its thickness, closing down onto her skin
             where the band spans a hollow), its bottom a rounded lip `edge` thick going back in under it; ribbed every
             `rib` metres, `rib_depth` deep, the ribs running down it
  body       the knit body from under the band down into the waistband, rings round a vertical axis through her
             waist's middle: each the convex section of her torso (the cloth spans her cleavage and the small of her
             back) `ease_*` off it (front, side, back), hanging from what is above it, coming in no faster than
             `taper_*` (so it falls from the bust and the shoulder blades instead of following her in at the waist),
             except that under the bust its front may come in as fast as `taper_under`, easing to `taper_front` over
             `under_bust` below the bust's fullest point (it curves in under her breasts before it hangs),
             under each arm standing `pit_ease` more off her side from `pit_drop` below the shoulder joint up (an
             armhole sits below the armpit), a `blouse` over the waistband (its fullest a third of `blouse_height` up),
             gathered into it in `pleats` soft folds `pleat_depth` deep, and a few long folds from the bust down
             (`drape`); where it comes out from under the band, `gathers` soft pleats round it, `gather_depth` deep at
             the band's edge, fading over `gather_fade`. Its top rings go round her shoulders under the band, and what
             of it goes with an arm (within the band's `reach` of the upper arm's bone, or over skin her arms' bones
             carry ARM_ON of) lies on her skin, `arm_gap` off it, with that skin's weights; the rest leaves out what
             her arms and shoulders carry of the skin under it and hangs still when an arm moves. Loose and carried
             by the arm, that web between her arm and her side went up with a raised arm, through the arm's own
             sleeve; on her skin it stays inside the sleeve in any pose
  sleeves    rings along each arm from where the band covers a whole ring by `start_depth` to the cuff: the convex
             section of the arm's own skin, `ease` off it (a table along the arm, 0 at the shoulder, 1 at the cuff),
             sagging `sag` under it at rest and `underarm` more by the armpit (gone 60 % of the way to the elbow), two
             soft folds `elbow_fold` deep in the crook of the elbow (`elbow_at` metres from it), a `puff` over the cuff
             and gathered into it in `pleats` folds `pleat_depth` deep over its last `gather` metres; gathered under the
             band as the body is (`gathers`, `gather_depth`, `gather_fade`)
  under the band  the knit lies at most `inside` x `offset` beyond the band's inner side (in along the skin's normal,
             so it never shows through the band) and carries the band's weights (it moves with the band), leaving it
             over half of `drop` below the band's edge; nothing of it lies above the band's top line (bare shoulders).
             Its vertices stay `gap` off the skin
  waistband  `above_hip` (its top) over the hip joints (landmark leg.L), `height` deep, `offset` off the convex section
             of her hips, `thick`, ribbed (`rib`, `rib_depth`), its hem rolled to the inside and its top a lip the knit
             goes in under. With `above_hip` below zero it sits on her thighs and the sweater is a dress: its body
             hangs from her hips down into it
  lace       (`enabled`) a frill of lace sewn inside the waistband and hanging `height` under it, in soft pleats
             every `pleat` metres, `depth` deep, standing `flare` out at its hem
  cuffs      `length` up the forearm from the wrist, `past` beyond it, the same make as the waistband
  helpers    a helper bone at each elbow (左ひじ補助, turning `elbow` of the elbow's bend) and each shoulder (左腕補助,
             `shoulder` of the upper arm's turn): the knit and ribs the joint's two sides share go to it (`peak` of
             their shared weight; mkmmd.model.helpers), so a bent elbow or a raised arm keeps the sleeve round instead
             of pinching it; 0 leaves the helper out. What of the body's knit lies on her arms (see body) keeps its
             skin's weights at the shoulder: it must go with the skin it lies on
  chains     under each sleeve a row of `upper` short chains along the upper arm and one of `fore` along the forearm
             (bones 左袖下1_1, 左袖下1_2 ...: family sleeve, two bones from her arm's skin down into the sleeve's bag),
             ending `gap` before the band, the elbow and the cuff, each tied sideways to its neighbours (joints in the
             PMX, `ties` in the rig description): the bag under the sleeve goes to them (`peak` of it straight under
             the arm, none at her skin), so it hangs and swings where MMD's physics or mk's solver ([sim] families
             "sleeve") moves them. Their capsules are as thick as the bag (0.4 of its depth, `radius` at most, less
             where the colliders below leave less room at rest) and end at its lowest point, so what the bag comes
             against stops its cloth, not a thread down its middle (give mk's solver the capsules' own size: [sim]
             params sleeve radius = 1); `enabled` false leaves them out
  colliders  (`enabled`) static colliders the size of the knit body, for the sleeves' bags to lie on: the body's own
             colliders are her skin's, 2 to 3 cm inside a loose knit, and a bag they stop hangs deep in the knit when
             an arm comes to her side or across her chest. A stack of capsules lying across her, one every `step`,
             each as wide and as deep as the knit round its height less `inset`, from under the band down to the
             waistband (with `swing`: to where the knit goes over to its chains), each riding the bone of her trunk
             its height belongs to (outfit_rig.Rig.shell: they stop the sleeves' chains and, in mk's solver, hair)
  swing      (`enabled`) the lower part hangs from chains and swings: `columns` chains of `rows` bones round her
             (上着cc_r, family coat; column 0 at the middle of her front, counted toward her left), hung from her hips
             (下半身), their heads `from` metres above the waistband: above them the knit keeps its skin's
             weights (letting go over SWING_HOLD), below it goes over to the chains. The first bone is `root` long (a
             chain's first capsule collides with nothing of her body, so it is short), the others share the rest of
             the way evenly, the last ending at the hem (the lace's when it has one); capsules `radius` thick, or as
             thin as the room to the body's colliders at rest asks, each chain tied sideways to its neighbours round
             the ring (outfit_rig.Rig.ring). A loose sweater (`waistband.offset`, the body's `ease_*`) then sways and
             bounces round her hips where MMD's physics or mk's solver ([sim] families "coat") moves them
  folds      shapes a joint angle drives (morphs in panel "other", the rig description's `folds`, mkmmd.core.folds):
             セーター肘左/右 the crook of the elbow bunching into ridges as it bends (25 to 115 degrees), セーター腕上げ
             左/右 the sleeve's top bunching by the shoulder and the knit standing out over the armpit as the arm rises
             (75 to 150 degrees from hanging), セーター腕前左/右 diagonal folds across her back as the arm reaches
             forward, セーター前屈 ridges across her front above the waistband as she leans forward, セーター捻り左/右
             diagonal folds round her sides as her chest turns on her hips; `depth` scales their bunching (not the
             back of a bending elbow drawn taut), `enabled` false leaves them out (mk keys them from her pose in its
             folds stage; in MMD they are sliders)
  lining     (`enabled`) the skin the sweater covers, as a layer `off` over it that carries the skin's own weights and
             shows what lies over it at rest: the band's rib where the band does (its dark line too), the knit below
             (material セーター裏, the knit's picture), in a mesh of its own (sweater_lining). It runs from `top` under
             the band's top line down to the waistband's top (her hip joints under a longer sweater) and along each
             arm to `cuff` short of the cuff's hem. The sweater's pieces have weights of their own (the band stays
             with her chest when an arm moves, chains carry what hangs), so in a pose they part from one another and
             her skin comes through them; what shows there then is the sweater, never skin
  cloth      a copy of the knit body and sleeves for mk build's cloth stage (the rig description's `cloth`,
             mkmmd.model.cloth): every `every`-th ring and column, held under the band, inside the waistband and the
             cuffs and along each piece's top ring, the sleeves held toward their shape at least `sleeve_hold` and
             colliding with nothing (a sleeve rides an arm that moves faster than cloth can follow), with the skin of
             her torso set in `inset` to collide with; mass, tension, shear, bending, air, quality, distance and hold
             are the knit as cloth (the stage's keys, docs/design.md: Cloth); `enabled` false leaves the copy out
  seed       the draw of the knit's own pleats, drape and gathers

Sizes are metres x S (S = head_tip.z / 1.7 with leg_extra left out). Every piece carries the weights of the skin nearest
to it, smoothed round its rings over `spread` metres (band, body), so the sweater moves with her in any pose; on her
body away from her arms the band and the knit leave out the shoulder girdle's share, so they stay with her chest when
an arm moves. Spec: `[sweater]` (DEFAULTS below, tables merge key by key) and `[colors.sweater]`: `knit` (the body and
sleeves; one colour, or a gradient `[[share, "#rrggbb"], ...]` down the body from the band's top line to the hem, a
sleeve running through it from `sleeve.ramp_from` at the shoulder to its cuff), `rib` (the band, waistband and cuffs;
`band`, `cuff` and `hem` give one a colour of its own, `line` a thin dark line along the band's lower edge) and `lace`;
`[sweater] shade` the toon shade multipliers of the `knit` [0.82, 0.74, 0.88] (its lining too) and the `rib` [0.78, 0.72,
0.86]: lighter keeps a light knit its own colour where the studio's light leaves it in shade.
Materials セーター (knit), セーターリブ (ribs) and セーターレース (the lace), double sided, outlined dark."""
import numpy as np

from .. import cloth as CL
from .. import helpers as HP
from .. import skin as SK
from .. import spec as SP
from ..build import builder
from ..part import Morph, Part
from . import outfit as OU
from . import outfit_fit as OF
from . import outfit_geo as G
from . import outfit_ink as INK
from . import outfit_rig as ORIG
from . import outfit_shell as SH
from . import outfit_wear as WR
from .outfit_dress import frill_base, hang_frill

TAU = 2.0 * np.pi

DEFAULTS = {
    "band": {"chest": 0.022, "under": 0.14, "under_span": 0.14, "under_width": 0.020, "height": 0.050,
             "reach": 0.050, "fade": 0.025, "bridge": 0.10, "smooth": 12, "offset": 0.012,
             "edge": 0.003, "rib": 0.009, "rib_depth": 0.0010, "spread": 0.03, "turn_smooth": 300},
    "body": {"ease_front": 0.008, "ease_side": 0.010, "ease_back": 0.008, "taper_front": 0.18, "taper_side": 0.40,
             "taper_under": 1.2, "under_bust": 0.12,
             "taper_back": 0.30, "blouse": 0.008, "blouse_height": 0.05, "pleats": 22, "pleat_depth": 0.004,
             "drape": 0.004, "inside": 0.3, "drop": 0.035, "gap": 0.003, "spread": 0.02, "gathers": 36,
             "gather_depth": 0.0025, "gather_fade": 0.03, "pit_drop": 0.06, "pit_ease": 0.012, "arm_gap": 0.003},
    "sleeve": {"ease": [[0.0, 0.009], [0.35, 0.010], [0.6, 0.012], [0.85, 0.015], [1.0, 0.016]], "sag": 0.016,
               "puff": 0.004, "pleats": 9, "pleat_depth": 0.0025, "gather": 0.06, "elbow_fold": 0.0025,
               "elbow_at": [-0.012, 0.012], "gathers": 11, "gather_depth": 0.003, "gather_fade": 0.04,
               "start_depth": 0.006, "underarm": 0.045, "ramp_from": 0.12},
    "waistband": {"above_hip": 0.095, "height": 0.034, "offset": 0.004, "thick": 0.005, "rib": 0.008,
                  "rib_depth": 0.0010},
    "cuff": {"length": 0.062, "past": 0.004, "offset": 0.004, "thick": 0.005, "rib": 0.007, "rib_depth": 0.0008},
    "lace": {"enabled": False, "height": 0.028, "pleat": 0.012, "depth": 0.0035, "flare": 0.004},
    "helpers": {"elbow": 0.5, "shoulder": 0.5, "peak": 0.8},
    "chains": {"enabled": True, "upper": 4, "fore": 3, "radius": 0.020, "gap": 0.03, "peak": 1.0},
    "colliders": {"enabled": True, "step": 0.04, "inset": 0.003},
    "swing": {"enabled": False, "columns": 12, "rows": 3, "from": 0.10, "root": 0.02, "radius": 0.020},
    "folds": {"enabled": True, "depth": 2.0},
    "cloth": {"enabled": True, "every": 2, "inset": 0.002, "sleeve_hold": 0.9, "mass": 0.3, "tension": 10.0,
              "shear": 5.0, "bending": 0.5, "air": 1.0, "quality": 10, "distance": 0.003, "hold": 0.3},
    "lining": {"enabled": True, "top": 0.005, "cuff": 0.012, "off": 0.001},
    "shade": {"knit": [0.82, 0.74, 0.88], "rib": [0.78, 0.72, 0.86]},
    "seed": 7,
}
COLORS = {"knit": "#e7a7eb", "rib": "#9f75b0", "band": None, "cuff": None, "hem": None, "line": None,
          "lace": "#fbf7f2"}
RIBS = ("band", "cuff", "hem")       # the rib pieces' bands in the rib picture (WR.rib_bands), in this order
LACE_TILE = 0.04                     # metres of lace per texture tile (four scallops)
SWING_HOLD = 0.03                    # metres above its hem chains' heads over which the knit lets go of her skin's weights
ARM_ON = 0.3                         # the body's knit goes with an arm where her arms' bones carry this much of her skin
MAT_KNIT = "セーター"
MAT_RIB = "セーターリブ"
MAT_LACE = "セーターレース"
MAT_LINING = "セーター裏"
LINE_FROM = 0.84                 # the band's dark line starts this share of the way down its face


# ---------------------------------------------------------------- plane helpers
def convex_hull(P):
    """Convex hull (h, 2) of 2d points, counter-clockwise (monotone chain)."""
    P = np.unique(np.round(np.asarray(P, float), 9), axis=0)
    if len(P) < 3:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in P[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def ray_hull(H, d):
    """(m,) distance along unit rays d (m, 2) from the origin to the convex polygon H (h, 2) round it (-inf: missed)."""
    E = np.roll(H, -1, 0) - H

    def cr(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    den = cr(d[:, None, :], E[None])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cr(H[None], E[None]) / den
        s = cr(H[None], d[:, None, :]) / den
    ok = (np.abs(den) > 1e-15) & (s >= -1e-9) & (s <= 1.0 + 1e-9) & (t > 0.0)
    return np.where(ok, t, -np.inf).max(1)


def hull_radii(r, dirs):
    """Radii (m,) of the convex hull of a star-shaped outline: points dirs (m, 2) x r (m,), at the same directions."""
    H = convex_hull(dirs * np.asarray(r, float)[:, None])
    return np.maximum(ray_hull(H, dirs), r)


def circ_smooth(r, passes, lam=0.5):
    """Laplacian smoothing round the last axis (periodic)."""
    r = np.array(r, float)
    for _ in range(passes):
        r = r + lam * (0.5 * (np.roll(r, 1, -1) + np.roll(r, -1, -1)) - r)
    return r


def row_smooth(R, passes, lam=0.5):
    """Laplacian smoothing along the first axis, its ends kept."""
    R = np.array(R, float)
    for _ in range(passes):
        R[1:-1] = R[1:-1] + lam * (0.5 * (R[:-2] + R[2:]) - R[1:-1])
    return R


def waves(theta, count, rng, spread=3):
    """(m,) smooth irregular waves round a ring (theta in radians), -1..1: a few neighbouring wave counts with random
    strengths and phases, so no two folds are alike."""
    ks = np.arange(max(int(count) - spread, 1), int(count) + spread + 1)
    amp = rng.uniform(0.5, 1.0, len(ks)) * np.exp(-0.5 * ((ks - count) / max(spread * 0.6, 1.0)) ** 2)
    ph = rng.uniform(0.0, TAU, len(ks))

    def w(t):
        return (amp[None, :] * np.sin(np.asarray(t, float)[:, None] * ks[None, :] + ph[None, :])).sum(1)
    return w(theta) / np.abs(w(np.linspace(0.0, TAU, 721))).max()


# ---------------------------------------------------------------- where the band is, on the skin
def band_depth(V, share, fit, c):
    """(depth (n,), arm blend (n,), near the arm (n,)) of the skin's points V: how far below the band's top line each
    lies (see the module docstring: level round the torso, a ring across each upper arm were it hanging down, blended by
    the arm bones' `share` near the arm, plus the slit under each arm), how much of the arm's way it took (0 torso,
    1 arm), and how near the upper arm's bone it is (1 within `reach`, 0 past `reach` + `fade`)."""
    S, L = fit.S, fit.L
    b = c["band"]
    V = np.asarray(V, float)
    z_line = float(L["arm.L"][2]) - b["chest"] * S
    near, hz = np.zeros(len(V)), V[:, 2].copy()
    for side, sg in (("L", 1.0), ("R", -1.0)):
        j, e = np.asarray(L[f"arm.{side}"], float), np.asarray(L[f"elbow.{side}"], float)
        t = np.arctan2(sg * (e[0] - j[0]), j[2] - e[2])                 # the upper arm out from straight down
        on = sg * V[:, 0] > 0.0
        dx, dz = sg * (V[on, 0] - j[0]), V[on, 2] - j[2]
        hz[on] = j[2] + dz * np.cos(t) - dx * np.sin(t)                  # turned with the arm to hang straight down
        a = G.unit(e - j)
        s = np.clip((V[on] - j) @ a, 0.0, float(np.linalg.norm(e - j)))
        d_cap = np.linalg.norm(V[on] - j - s[:, None] * a[None], axis=1)
        near[on] = G.smoothstep(np.clip((b["reach"] + b["fade"] - d_cap / S) / b["fade"], 0.0, 1.0))
    blend = share * near
    depth = z_line - ((1.0 - blend) * V[:, 2] + blend * hz)
    x_arm = 0.5 * (abs(float(L["arm.L"][0])) + abs(float(L["arm.R"][0])))
    y_arm = 0.5 * (float(L["arm.L"][1]) + float(L["arm.R"][1]))
    off = np.abs((SH.limb_angle(V, L) - 0.5 + 0.5) % 1.0 - 0.5)                  # turns from straight under the arm
    span = b["under_span"]
    under = G.smoothstep(np.clip((span - off) / (2.0 / 3.0 * span), 0.0, 1.0))
    by_arm = G.smoothstep(np.clip((np.abs(V[:, 0]) - (x_arm - 0.05 * S)) / (0.03 * S), 0.0, 1.0))
    across = G.smoothstep(np.clip((b["under_width"] * S - np.abs(V[:, 1] - y_arm)) / (0.015 * S), 0.0, 1.0))
    return depth + b["under"] * S * under * by_arm * across, blend, near


class Surface:
    """A triangle surface with per-vertex fields, asked about the points nearest to others."""

    def __init__(self, verts, tris, fields):
        self.verts, self.tris, self.fields = np.asarray(verts, float), np.asarray(tris, np.int64), fields

    def near(self, P):
        """(closest points (q, 3), {field: (q,) or (q, k) at them})."""
        q, tri, bary, _ = SK.closest_on_mesh(np.asarray(P, float).reshape(-1, 3), self.verts, self.tris)
        corners = self.tris[tri]
        out = {}
        for k, f in self.fields.items():
            f = np.asarray(f, float)
            out[k] = np.einsum("qc,qc...->q...", bary, f[corners])
        return q, out


# ---------------------------------------------------------------- the band
def _loop(sh, f, v):
    """The level line f == v on the shell `sh` (its longest piece) as a closed polyline (points, normals), counter-
    clockwise seen from above."""
    lines = INK.isolines(sh, sh.verts, f, v)
    P, N = (np.asarray(x, float) for x in max(lines, key=lambda x: len(x[0]))[:2])
    if np.allclose(P[0], P[-1]):
        P, N = P[:-1], N[:-1]
    if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) < 0:
        P, N = P[::-1], N[::-1]
    return P, N


def _arc(P):
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)]), float(seg.sum())


def _at(P, N, a):
    """Points and normals at arc lengths a along the closed polyline P."""
    s, tot = _arc(P)
    a = np.mod(a, tot)
    Pc, Nc = np.vstack([P, P[:1]]), np.vstack([N, N[:1]])
    i = np.clip(np.searchsorted(s, a, side="right") - 1, 0, len(P) - 1)
    t = ((a - s[i]) / np.maximum(s[i + 1] - s[i], 1e-12))[:, None]
    return Pc[i] * (1.0 - t) + Pc[i + 1] * t, G.unit(Nc[i] * (1.0 - t) + Nc[i + 1] * t)


def _runs(mask):
    """Maximal runs of True in a periodic bool array, as (first, last) index pairs (last may wrap below first)."""
    n = len(mask)
    if mask.all() or not mask.any():
        return [(0, n - 1)] if mask.all() else []
    start = int(np.flatnonzero(~mask)[0])
    out, i = [], None
    for k in range(1, n + 1):
        j = (start + k) % n
        if mask[j] and i is None:
            i = j
        if not mask[j] and i is not None:
            out.append((i, (j - 1) % n))
            i = None
    return out


ARM_TURN = 0.6      # round an arm the band's columns go this much by the turn round it, the rest by the line's length


def band_grid(loops, n, turn_of, w_of, arm_turn_of):
    """(points (K, n, 3), skin normals (K, n, 3), top line length): n columns on each of the closed lines `loops`
    ((points, skin normals), counter-clockwise from above, top first), even along the top line. Round her body (arm
    blend `w_of(points)` under 0.3 on the top line) each column is a constant turn round her were her arms
    hanging (`turn_of(points)`, radians, 0 her front's middle), so it runs straight down her chest and back as the ribs
    of a band do; round each arm, between the last of her body's columns on either side, each lies at the same share of
    the way round the arm (`arm_turn_of(points)`, turns, growing along the lines over the arm) as on the top line, so it
    runs along the arm."""
    rows, nrows, targets, top, arm, shares = [], [], None, None, None, None
    for P, N in loops:
        th = turn_of(P)
        i0 = int(np.argmin(np.abs((th + np.pi) % TAU - np.pi) + 10.0 * (P[:, 1] > np.median(P[:, 1]))))
        P, N, th = np.roll(P, -i0, 0), np.roll(N, -i0, 0), np.roll(th, -i0)
        s, tot = _arc(P)
        th = np.append(np.maximum.accumulate(np.unwrap(th)), th[0] + TAU)
        first = targets is None
        if first:
            top = tot
            targets = np.interp(np.arange(n) * tot / n, s, th)
            arm = _runs(w_of(_at(P, N, np.arange(n) * tot / n)[0]) > 0.3)
            shares = []
        par = np.interp(targets, th, s)
        for r, (i, j) in enumerate(arm):                       # round an arm: by the share of the way round it
            m = (j - i) % n + 1
            a, b = par[(i - 1) % n], par[(j + 1) % n]
            b = b + tot if b <= a else b
            ss = np.linspace(a, b, 200)
            turn = np.unwrap(arm_turn_of(_at(P, N, np.mod(ss, tot))[0]) * TAU) / TAU
            turn = np.maximum.accumulate(np.convolve(np.pad(turn, 15, mode="edge"), np.ones(31) / 31, "valid"))
            frac = ARM_TURN * (turn - turn[0]) / max(turn[-1] - turn[0], 1e-9) \
                + (1.0 - ARM_TURN) * np.linspace(0.0, 1.0, 200)
            if first:
                shares.append(np.interp(np.mod(np.arange(m) * tot / n + (i * tot / n) - a, tot) + a, ss, frac))
            par[(i + np.arange(m)) % n] = np.mod(np.interp(shares[r], frac, ss), tot)
        p, nn = _at(P, N, par)
        rows.append(p)
        nrows.append(nn)
    return np.array(rows), np.array(nrows), top


def taut_rows(B, w, axis_xy):
    """The rows of a (K, n, 3) grid whose torso part (arm blend `w` (K, n) near 0) is pulled taut in its own level
    plane, as an elastic rib round her chest and back is: each point moved out from the vertical axis `axis_xy` onto the
    convex hull of its row's torso points, as much as 1 - w."""
    out = np.array(B, float)
    ax = np.asarray(axis_xy, float)
    for k in range(len(out)):
        torso = w[k] < 0.05
        if torso.sum() < 3:
            continue
        r = np.linalg.norm(out[k, :, :2] - ax, axis=1)
        d = (out[k, :, :2] - ax) / np.maximum(r, 1e-12)[:, None]
        rh = ray_hull(convex_hull(out[k, torso, :2] - ax), d)
        out[k, :, :2] += d * (np.where(np.isfinite(rh) & (rh > r), rh - r, 0.0) * (1.0 - w[k]))[:, None]
    return out


def grid_smooth(B, along, across, lam=0.5):
    """A (K, n, 3) grid smoothed `along` times round its rows (periodic) and `across` times down its columns."""
    B = circ_smooth(np.moveaxis(np.asarray(B, float), 1, -1), along, lam)
    return row_smooth(np.moveaxis(B, -1, 1), across, lam)


def grid_normals(B):
    """Unit normals (K, n, 3) of a (K, n, 3) grid (rows down, columns round, periodic)."""
    return G.unit(np.cross(np.gradient(B, axis=0), np.roll(B, -1, 1) - np.roll(B, 1, 1)))


def grid_tris(K, n):
    """Triangles (2 (K-1) n, 3) of a (K, n) grid, periodic round its rows."""
    k, i = np.meshgrid(np.arange(K - 1), np.arange(n), indexing="ij")
    a, b = k * n + i, k * n + (i + 1) % n
    c, d = a + n, b + n
    return np.concatenate([np.stack([a, c, b], -1).reshape(-1, 3), np.stack([b, c, d], -1).reshape(-1, 3)])


BAND_ROLL, BAND_FACE = 8, 9         # the band's rows: its roll over the top, then its face
RIB_LIP, RIB_FACE = 2, 9            # a ribbed band's rows: its top lip, then its face


def face_rows(name, rings):
    """The rows (a slice) of a piece's rings that show from outside: the knit's all, a band's face."""
    if name == "band":
        return slice(BAND_ROLL, BAND_ROLL + BAND_FACE)
    if name.startswith(("waistband", "cuff")):
        return slice(RIB_LIP, RIB_LIP + RIB_FACE)
    return slice(0, len(rings))


def band(fit, sh, c, centre_y):
    """The folded rib band. Returns (rings (R, n, 3) from the roll's skin side over the top, down the face and back
    in under the lip, the texture's u (n+1,) and v (R,), points inside the fold (R, n, 3) for its facing, the band's
    inner side (a Surface), the top's height at her front's middle)."""
    S = fit.S
    b = c["band"]
    h = b["height"] * S
    levels = np.linspace(0.0, h, BAND_FACE)
    at = Surface(sh.verts, sh.tris, {"blend": sh.fields["blend"]})
    w_of = lambda P: at.near(P)[1]["blend"]

    def turn_of(P):
        P = np.asarray(P, float)
        return np.arctan2(P[:, 0], -(P[:, 1] - centre_y))
    arm_turn_of = lambda P: -SH.limb_angle(np.asarray(P, float), fit.L)    # grows over an arm along the lines
    loops = []
    for v in levels:      # each line pulled taut round her chest and back in its plane, out of the hollows, smoothed
        P, N = _loop(sh, sh.fields["band"], v)
        P = taut_rows(P[None], w_of(P)[None], (0.0, centre_y))[0]
        P = circ_smooth(fit.skin.bridge(P, b["bridge"] * S, 0.0).T, 8).T
        loops.append((fit.push_out(P, 0.0), N))
    _, _, top_len = band_grid(loops[:1], 64, turn_of, w_of, arm_turn_of)
    ribs = max(8, round(top_len / (b["rib"] * S)))
    n = 4 * ribs                                                         # a rib every 4 columns
    flat, Nk, _ = band_grid(loops, n, turn_of, w_of, arm_turn_of)
    w = w_of(flat.reshape(-1, 3)).reshape(flat.shape[:2])
    flat = grid_smooth(flat, int(b["smooth"]), 2)
    turn = (np.abs(w - 0.5) < 0.45).any(0)                             # where the band turns from her body onto an arm
    zone = np.clip(2.0 * np.convolve(np.concatenate([turn[-8:], turn, turn[:8]]).astype(float), np.ones(17) / 17,
                                     "same")[8:-8], 0.0, 1.0)[None, :, None]
    for it in range(int(b["turn_smooth"])):          # there each row runs on smoothly, the band spanning the fold
        flat = flat + 0.5 * zone * (0.5 * (np.roll(flat, 1, 1) + np.roll(flat, -1, 1)) - flat)
        if it % 25 == 24:
            flat = row_smooth(flat, 1) * zone + flat * (1.0 - zone)
            flat = fit.push_out(flat.reshape(-1, 3), 0.0005 * S).reshape(flat.shape)
    flat = fit.push_out(flat.reshape(-1, 3), 0.0005 * S).reshape(flat.shape)
    nrm = grid_normals(flat)                             # consistent over the whole grid: one sign, the skin's majority
    nrm = nrm * np.sign(np.einsum("kij,kij->", nrm, Nk) or 1.0)
    nrm = G.unit(grid_smooth(nrm, 10, 2))      # smoothed: offset along them, a tight crease (where her arm meets her
                                               # back) folded the face over itself
    along = G.unit(np.roll(flat, -1, 1) - np.roll(flat, 1, 1))           # round her, counter-clockwise from above
    down = G.unit(np.cross(along, nrm))                                  # down the band square to its rows, however its
                                                                         # columns lean
    off, edge, rd = b["offset"] * S, b["edge"] * S, b["rib_depth"] * S
    gap = 0.12 * off
    rib = -np.cos(TAU * np.arange(n) / 4.0)                              # wales where the rib texture lights them
    rows, vs = [], []
    rho = 0.5 * (off - gap)                                              # the roll: half round over the top
    _, q0, t0, b0 = fit.skin.closest(flat[0])
    seal = q0 + fit.skin.outward(t0, b0) * gap - (flat[0] + nrm[0] * gap)    # its skin side down onto her skin, where
    for phi in np.linspace(np.pi, 0.0, BAND_ROLL + 1)[:-1]:                  # the band spans a hollow (no opening at
        up = rho * np.sin(phi)                                               # its top for a lock of hair to slip into)
        rows.append(flat[0] + nrm[0] * (gap + rho + rho * np.cos(phi) + rd * rib * 0.5 * (1.0 - np.cos(phi)))[:, None]
                    - down[0] * up + G.smoothstep(np.clip(2.0 * phi / np.pi - 1.0, 0.0, 1.0)) * seal)
        vs.append(-(np.pi - phi) * rho)
    for k in range(len(levels)):                                         # the face, a little full in the middle
        full = 0.10 * off * np.sin(np.pi * levels[k] / h)
        rows.append(flat[k] + nrm[k] * (off + full + rd * rib)[:, None])
        vs.append(levels[k])
    for psi in np.linspace(0.0, np.pi / 2, 4)[1:]:                       # the lip, rounded
        rows.append(flat[-1] + nrm[-1] * (off - edge * (1.0 - np.cos(psi)) + rd * rib * np.cos(psi))[:, None]
                    + down[-1] * edge * np.sin(psi))
        vs.append(h + edge * psi)
    for nn in (0.55 * (off - edge), gap):                                # and back in under the band
        rows.append(flat[-1] + nrm[-1] * nn + down[-1] * edge)
        vs.append(vs[-1] + (off - edge - nn))
    rings = np.array(rows)
    inside = np.broadcast_to((flat[len(levels) // 2] + nrm[len(levels) // 2] * 0.5 * off)[None], rings.shape)
    inner = Surface(flat.reshape(-1, 3), grid_tris(len(levels), n), {})
    front = np.abs(flat[0, :, 0]) < 0.02 * S
    z_top = float(rings[:, front, 2].max()) if front.any() else float(rings[..., 2].max())
    return rings, np.linspace(0.0, ribs / 8.0, n + 1), np.array(vs) / WR.TILE, inside, inner, z_top


# ---------------------------------------------------------------- the knit under the band
def under_band(P, skin_field, fit, c):
    """Knit positions P (n, 3) under the band kept inside it: where the band covers the knit, moved in along the skin's
    normal to at most `inside` of the band's thickness beyond the band's inner side (`band_off` of `skin_field`: how
    far that stands off the skin there), right down to the band's edge, letting go over half of `drop` below the edge.
    Each point keeps its place over the skin, so neighbours stay neighbours where the band turns from her body onto an
    arm (taken to the band's nearest point, the knit tore across the armpit's corner). Returns the new positions."""
    S = fit.S
    bd = c["body"]
    h, drop = c["band"]["height"] * S, bd["drop"] * S
    P = np.array(P, float)
    d, _, tri, bary = fit.skin.closest(P)
    at = skin_field.near(P)[1]
    allow = at["band_off"] + bd["inside"] * c["band"]["offset"] * S
    t = 1.0 - G.smoothstep(np.clip((at["band"] - h) / (0.5 * drop), 0.0, 1.0))
    return P + (t * np.minimum(allow - d, 0.0))[:, None] * fit.skin.outward(tri, bary)


def on_arms(P, skin_field, fit, c):
    """Knit positions P (n, 3) of the body laid on her skin where it goes with an arm (module docstring: body; `on` of
    `skin_field`): moved in along the skin's normal to `arm_gap` off the skin. Returns the new positions."""
    P = np.array(P, float)
    d, _, tri, bary = fit.skin.closest(P)
    t = skin_field.near(P)[1]["on"]
    return P + (t * np.minimum(c["body"]["arm_gap"] * fit.S - d, 0.0))[:, None] * fit.skin.outward(tri, bary)


# ---------------------------------------------------------------- the knit body
def body(fit, c, centre_y, z_top, z_wb, wb_inner, rng, M):
    """(rings (K, M, 3), their outward directions (K, M, 3)) of the knit body round the vertical axis (0, centre_y),
    from z_top down into the waistband, whose inner side at its top is the ring `wb_inner` (M, 3); before the band."""
    S = fit.S
    bd = c["body"]
    th = G.ring_theta(M)
    dirs = G.hdir(th)
    d2 = dirs[:, :2]
    zs = np.arange(z_top, z_wb - 0.014 * S, -0.006 * S)
    front, back = np.clip(np.cos(th), 0, 1) ** 1.5, np.clip(-np.cos(th), 0, 1) ** 1.5
    ease = bd["ease_side"] + (bd["ease_front"] - bd["ease_side"]) * front + (bd["ease_back"] - bd["ease_side"]) * back
    taper = bd["taper_side"] + (bd["taper_front"] - bd["taper_side"]) * front \
        + (bd["taper_back"] - bd["taper_side"]) * back
    u, v = np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    H, last = [], None
    for z in zs:
        r = fit.torso.outline(np.array([0.0, centre_y, z]), u, v, M, "far", rmin=0.02 * S, rmax=0.30 * S)
        r = last if r is None else hull_radii(circ_smooth(r, 2), d2)
        r = np.full(M, 0.1 * S) if r is None else r
        H.append(r)
        last = r
    H = np.array(H)
    z_bust = float(fit.L["bust_front"][2]) if fit.L.has("bust_front") else float(zs[len(zs) // 3])
    # just under the bust the front may come in faster: the knit curves in under her breasts, then hangs
    under = 1.0 - G.smoothstep(np.clip((z_bust - zs) / (bd["under_bust"] * S), 0.0, 1.0))
    R = np.zeros_like(H)
    for k in range(len(zs)):                     # it hangs from what is above it, coming in no faster than the taper
        R[k] = H[k] + ease * S
        if k:
            t_k = taper + (bd["taper_under"] - bd["taper_front"]) * front * under[k]
            R[k] = np.maximum(R[k], R[k - 1] - t_k * (zs[k - 1] - zs[k]))
    R = circ_smooth(row_smooth(R, 3), 4)
    # under each arm the knit falls from lower down (a sweater's armhole sits below the armpit), standing off her side
    z_pit = float(fit.L["arm.L"][2]) - bd["pit_drop"] * S
    side_w = np.clip(np.abs(np.sin(th)), 0.0, 1.0) ** 4
    below_pit = G.smoothstep(np.clip((z_pit - zs) / (0.03 * S) + 1.0, 0.0, 1.0))
    R = R + bd["pit_ease"] * S * (1.0 - below_pit)[:, None] * side_w[None, :]
    wb_r = np.linalg.norm(wb_inner[:, :2] - np.array([0.0, centre_y]), axis=1)
    above = (zs - z_wb) / (bd["blouse_height"] * S)                       # 0 at the rib's top, 1 a blouse above
    R = R + bd["blouse"] * S * np.exp(-((above - 0.3) / 0.35) ** 2)[:, None]
    tuck = G.smoothstep(np.clip(1.0 - (zs - z_wb) / (0.010 * S), 0.0, 1.0))[:, None]
    R = (1.0 - tuck) * R + tuck * (wb_r[None, :] - 0.002 * S)               # in under the rib
    gather = np.clip(1.0 - above, 0.0, 1.0) ** 1.6 * (1.0 - tuck[:, 0])
    R = R + bd["pleat_depth"] * S * gather[:, None] * waves(th, bd["pleats"], rng)[None, :]
    hang = np.clip((z_bust - zs) / max(z_bust - z_wb, 1e-6), 0.0, 1.0) ** 1.2 * (1.0 - tuck[:, 0])
    R = R + bd["drape"] * S * hang[:, None] * waves(th, 7, rng, spread=2)[None, :]
    rings = np.array([np.array([0.0, centre_y, z]) + dirs * R[k][:, None] for k, z in enumerate(zs)])
    return rings, np.broadcast_to(dirs, rings.shape).copy()


def edge_gathers(rings, dirs, skin_field, h, count, depth, fade, rng):
    """Rings (K, M, 3) gathered where they come out from under the band: `count` soft pleats round each ring, `depth`
    deep at the band's edge (its depth h on the skin), dying away over `fade` below it."""
    K, M = rings.shape[:2]
    d = skin_field.near(rings.reshape(-1, 3))[1]["band"].reshape(K, M) - h
    a = depth * G.smoothstep(np.clip(d / (0.25 * fade) + 1.0, 0.0, 1.0)) * np.exp(-np.maximum(d, 0.0) / fade)
    return rings + dirs * (a * waves(G.ring_theta(M), count, rng)[None, :])[..., None]


# ---------------------------------------------------------------- fold shapes (rig description: folds)
FOLD_NAMES = {"elbow": ("セーター肘", "sweater elbow"), "raise": ("セーター腕上げ", "sweater arm up"),
              "forward": ("セーター腕前", "sweater arm forward"), "lean": ("セーター前屈", "sweater lean"),
              "twist": ("セーター捻り", "sweater twist")}


def _ridges(x, pitch, sharp=2.0):
    """0..1 ridges every `pitch` along x (1 on a crest, 0 in the wide trough between: cloth folds bunch in crests)."""
    return (0.5 + 0.5 * np.cos(TAU * np.asarray(x, float) / pitch)) ** sharp


def sleeve_folds(fit, c, side, jp, rings, dirs, ss):
    """{morph: offsets (K, M, 3)} of one sleeve's fold shapes: the elbow's crook bunching into ridges across it as the
    elbow bends, the back of the elbow pulled smooth; the top of the sleeve bunching by the shoulder and the bag under
    the arm standing out (over the armpit) as the arm rises."""
    S, d0 = fit.S, float(c["folds"]["depth"])
    M = rings.shape[1]
    _, _, U, V, _ = arm_frames(fit, side, ss)
    th = G.ring_theta(M)
    s_el = float(np.linalg.norm(np.asarray(fit.L[f"elbow.{side}"], float) - np.asarray(fit.L[f"arm.{side}"], float)))
    crook, outer = np.clip(np.cos(th), 0.0, 1.0) ** 1.5, np.clip(-np.cos(th), 0.0, 1.0) ** 1.5
    env = np.exp(-((ss - s_el) / (0.045 * S)) ** 2)[:, None]
    elbow = S * env * (d0 * crook[None, :] * (0.006 * _ridges(ss - s_el, 0.018 * S)[:, None] + 0.002) - 0.0015 * outer)
    phi_down = np.arctan2(-V[:, 2], -U[:, 2])
    hang = 0.5 * (1.0 + np.cos(th[None, :] - phi_down[:, None]))
    near = np.exp(-((ss - ss[0]) / (0.07 * S)) ** 2)[:, None]
    raise_ = S * d0 * near * (0.004 * (1.0 - hang) ** 2 * _ridges(ss - ss[0], 0.02 * S)[:, None] + 0.004 * hang ** 2)
    name = {k: f"{v[0]}{jp}" for k, v in FOLD_NAMES.items()}
    return {name["elbow"]: elbow[..., None] * dirs, name["raise"]: raise_[..., None] * dirs}


def body_folds(fit, c, rings, dirs, z_wb):
    """{morph: offsets (K, M, 3)} of the knit body's fold shapes: by each armpit the knit standing out as that arm
    rises; diagonal folds across her back from the armpit as an arm reaches forward; ridges across her front above the
    waistband as she leans forward; diagonal folds round her sides as she twists."""
    S, d0 = fit.S, float(c["folds"]["depth"])
    M = rings.shape[1]
    th = G.ring_theta(M)
    zs = rings[:, :, 2].mean(1)
    z_pit = float(fit.L["arm.L"][2]) - c["body"]["pit_drop"] * S
    z_bust = float(fit.L["bust_front"][2]) if fit.L.has("bust_front") else float(zs[len(zs) // 3])
    r = np.linalg.norm(rings[..., :2] - rings[..., :2].mean(1, keepdims=True), axis=2).mean()
    front, back = np.clip(np.cos(th), 0.0, 1.0) ** 1.5, np.clip(-np.cos(th), 0.0, 1.0)
    by_pit = np.exp(-((zs - z_pit) / (0.04 * S)) ** 2)[:, None]
    out = {}
    for side, jp, sg in (("L", "左", 1.0), ("R", "右", -1.0)):
        at_side = np.clip(sg * np.sin(th), 0.0, 1.0)
        out[f"{FOLD_NAMES['raise'][0]}{jp}"] = S * d0 * 0.004 * by_pit * (at_side ** 4)[None, :]
        q = (zs[:, None] - z_pit) + 0.6 * r * (np.pi / 2.0 - np.arccos(np.clip(sg * np.sin(th), -1.0, 1.0)))[None, :]
        band = np.exp(-((zs - (z_pit - 0.04 * S)) / (0.05 * S)) ** 2)[:, None]
        out[f"{FOLD_NAMES['forward'][0]}{jp}"] = S * d0 * 0.008 * band * (back * at_side)[None, :] * _ridges(q, 0.03 * S)
    above = np.clip((zs - z_wb) / (0.10 * S), 0.0, 1.0)
    lean_env = (G.smoothstep(np.clip(above * 5.0, 0.0, 1.0)) * (1.0 - G.smoothstep(np.clip((above - 0.6) / 0.4, 0, 1))))
    out[FOLD_NAMES["lean"][0]] = S * d0 * 0.005 * (lean_env * _ridges(zs - z_wb, 0.025 * S))[:, None] * front[None, :]
    mid = np.clip((zs - z_wb) / max(z_bust - 0.02 * S - z_wb, 1e-6), 0.0, 1.0)
    tw_env = (np.sin(np.pi * mid) ** 1.5)[:, None] * (np.abs(np.sin(th)) ** 0.7)[None, :]
    for jp, sg in (("左", 1.0), ("右", -1.0)):
        q = (zs[:, None] - z_wb) + sg * 0.5 * r * th[None, :]
        out[f"{FOLD_NAMES['twist'][0]}{jp}"] = S * d0 * 0.0045 * tw_env * _ridges(q, 0.04 * S)
    return {k: v[..., None] * dirs for k, v in out.items()}


def fold_drivers(fit, bones):
    """The rig description's `folds` entries of the sweater's shapes (core.folds drivers, PMX bone names; `bones` the
    body's, by name): how far the elbow bends, the arm rises from hanging, the arm reaches forward, she leans forward and
    her chest turns on her hips. The lean and the turn read the top chest bone, so a lean spread over the spine counts
    whole; the lean's angle is measured from forward square to that bone at rest, so standing straight reads 90 degrees
    whichever way a skeleton tips its chest bone."""
    out = []
    chest = "上半身2" if "上半身2" in bones else "上半身"
    b = bones[chest]
    up = G.unit(np.asarray(b.tail if b.tail is not None else bones[b.tail_bone].head, float) - np.asarray(b.head, float))
    ahead = np.array([0.0, -1.0, 0.0])
    fwd = G.unit(ahead - (ahead @ up) * up)
    for side, jp in (("L", "左"), ("R", "右")):
        arm, elbow = (np.asarray(fit.L[f"{n}.{side}"], float) for n in ("arm", "elbow"))
        out += [{"morph": f"{FOLD_NAMES['elbow'][0]}{jp}", "piece": "sweater",
                 "driver": {"kind": "angle", "bone": f"{jp}ひじ", "ref": f"{jp}腕",
                            "dir": [float(x) for x in G.unit(elbow - arm)], "from": 25.0, "to": 115.0}},
                {"morph": f"{FOLD_NAMES['raise'][0]}{jp}", "piece": "sweater",
                 "driver": {"kind": "angle", "bone": f"{jp}腕", "ref": chest, "dir": [0.0, 0.0, -1.0], "from": 75.0,
                            "to": 150.0}},
                {"morph": f"{FOLD_NAMES['forward'][0]}{jp}", "piece": "sweater",
                 "driver": {"kind": "angle", "bone": f"{jp}腕", "ref": chest, "dir": [0.0, -1.0, 0.0], "from": 75.0,
                            "to": 25.0}}]
    out.append({"morph": FOLD_NAMES["lean"][0], "piece": "sweater",
                "driver": {"kind": "angle", "bone": chest, "ref": "下半身", "dir": [float(x) for x in fwd], "from": 84.0,
                           "to": 60.0}})
    for jp, sg in (("左", 1.0), ("右", -1.0)):
        out.append({"morph": f"{FOLD_NAMES['twist'][0]}{jp}", "piece": "sweater",
                    "driver": {"kind": "twist", "bone": chest, "ref": "下半身", "axis": [0.0, 0.0, 1.0],
                               "from": 8.0 * sg, "to": 40.0 * sg}})
    return out


# ---------------------------------------------------------------- along an arm
def arm_frames(fit, side, ss):
    """(points, unit tangents, frames u (towards her front) and v, the arm's length shoulder -> wrist) along the arm's
    centre line at arc lengths ss from the shoulder joint."""
    L = fit.L
    a, e, w = (np.asarray(L[f"{k}.{side}"], float) for k in ("arm", "elbow", "wrist"))
    dense = G.catmull(np.array([a - (e - a) * 0.5, a, e, w, w + (w - e) * 0.6]), 400)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
    s = s - s[int(np.argmin(np.linalg.norm(dense - a, axis=1)))]
    pts = np.stack([np.interp(ss, s, dense[:, k]) for k in range(3)], 1)
    T = G.unit(np.stack([np.interp(ss, s, np.gradient(dense[:, k])) for k in range(3)], 1))
    front = np.array([0.0, -1.0, 0.0])
    U = G.unit(front[None] - T * (T @ front)[:, None])
    return pts, T, U, np.cross(T, U), float(np.linalg.norm(e - a) + np.linalg.norm(w - e))


def _arm_hull(arm_skin, pts, U, V, M, S, rmax=0.08):
    """(K, M) convex hull radii of the arm's own skin round the centre line (rays from it, angle from U towards V)."""
    th = G.ring_theta(M)
    d2 = np.stack([np.cos(th), np.sin(th)], 1)
    H = []
    for k in range(len(pts)):
        r = arm_skin.outline(pts[k], U[k], V[k], M, "far", rmin=0.003 * S, rmax=rmax * S)
        r = H[-1] if r is None and H else (np.full(M, 0.04 * S) if r is None else r)
        r = np.minimum(r, 1.25 * np.median(r))
        H.append(hull_radii(circ_smooth(r, 2), d2))
    return np.array(H)


def sleeve(fit, c, side, arm_skin, skin_field, rng, M):
    """(rings (K, M, 3), their outward directions, the arc lengths of the rings along the arm (K,) and the arm's own skin
    radii round them (K, M)) of one sleeve along the arm into the cuff, before the band: from the first ring that lies
    wholly under the band's top line (its top hidden under the band, its underside inside the body's knit), so no knit
    is above that line where her shoulders are bare."""
    S = fit.S
    sl, cf = c["sleeve"], c["cuff"]
    arm_len = arm_frames(fit, side, np.zeros(1))[4]
    s_end = arm_len - cf["length"] * S + 0.012 * S
    th = G.ring_theta(M)

    def rings_at(ss):
        pts, _, U, V, _ = arm_frames(fit, side, ss)
        dirs = np.cos(th)[None, :, None] * U[:, None, :] + np.sin(th)[None, :, None] * V[:, None, :]
        return pts, U, V, dirs
    probe = np.arange(0.0, 0.10 * S, 0.004 * S)                           # where the band's line crosses the arm
    pts, U, V, dirs = rings_at(probe)
    H0 = _arm_hull(arm_skin, pts, U, V, M, S)
    top = skin_field.near((pts[:, None, :] + dirs * H0[..., None]).reshape(-1, 3))[1]["band"].reshape(H0.shape).min(1)
    under = np.flatnonzero(top >= sl["start_depth"] * S)
    s0 = float(probe[under[0]]) if len(under) else float(probe[-1])
    ss = np.arange(s0, s_end, 0.008 * S)
    pts, U, V, dirs = rings_at(ss)
    H = _arm_hull(arm_skin, pts, U, V, M, S)
    t = ss / arm_len
    tab = np.array(sl["ease"], float)
    phi_down = np.arctan2(V[:, 2] * -1.0, U[:, 2] * -1.0)                  # where down is, round each ring
    hang = 0.5 * (1.0 + np.cos(th[None, :] - phi_down[:, None]))                # 1 straight under the arm
    sag = sl["sag"] * S * np.clip(t / 0.4, 0.0, 1.0)[:, None] * hang
    s_el = float(np.linalg.norm(np.asarray(fit.L[f"elbow.{side}"], float) - np.asarray(fit.L[f"arm.{side}"], float)))
    near_pit = 1.0 - G.smoothstep(np.clip(ss / (0.6 * s_el), 0.0, 1.0))     # most at the armpit, gone 60 % down the arm
    sag = sag + sl["underarm"] * S * near_pit[:, None] * hang ** 2
    R = row_smooth(H + np.interp(t, tab[:, 0], tab[:, 1])[:, None] * S + sag, 4)
    to_end = (s_end - ss) / (sl["gather"] * S)
    R = R + sl["puff"] * S * np.exp(-((to_end - 0.35) / 0.3) ** 2)[:, None]
    pleats = waves(th, sl["pleats"], rng)
    R = R + sl["pleat_depth"] * S * (np.clip(1.0 - to_end, 0.0, 1.0) ** 1.4)[:, None] * pleats[None, :]

    crook = np.clip(np.cos(th), 0.0, 1.0) ** 2                            # the front of the arm: where the elbow bends
    folds_at = np.array(sl["elbow_at"], float) * S
    bumps = np.exp(-0.5 * ((ss[:, None] - s_el - folds_at[None, :]) / (0.006 * S)) ** 2).sum(1)
    R = R + sl["elbow_fold"] * S * bumps[:, None] * crook[None, :]
    tuck = G.smoothstep(np.clip(1.0 - (s_end - ss) / (0.012 * S), 0.0, 1.0))[:, None]
    R = (1.0 - tuck) * R + tuck * (H + (cf["offset"] - 0.001) * S)          # in under the cuff
    return pts[:, None, :] + dirs * R[..., None], dirs, ss, H


def sleeve_chains(fit, c, side, jp, rings, ss, H, rig, find_body, have, statics=()):
    """Rows of short chains hanging under one sleeve (module docstring: chains), one row along the upper arm and one
    along the forearm, each chain tied sideways to its neighbours, its capsules clear of the static colliders
    `statics` at rest; returns {bone: (K, M)} the share of the sleeve's rings (K, M, 3) each chain bone takes (the
    rest keeps the skin's weights), or {} when the chains are off."""
    ch, S = c["chains"], fit.S
    if not ch["enabled"]:
        return {}
    K, M = rings.shape[:2]
    pts, _, U, V, _ = arm_frames(fit, side, ss)
    th = G.ring_theta(M)
    phi_down = np.arctan2(-V[:, 2], -U[:, 2])
    hang = 0.5 * (1.0 + np.cos(th[None, :] - phi_down[:, None]))              # 1 straight under the arm
    bag = G.smoothstep(np.clip((hang - 0.5) / 0.45, 0.0, 1.0))
    s_el = float(np.linalg.norm(np.asarray(fit.L[f"elbow.{side}"], float) - np.asarray(fit.L[f"arm.{side}"], float)))
    gap = ch["gap"] * S
    rows = (("upper", ss[0] + gap, s_el - gap, next(b for b in (f"{jp}腕捩", f"{jp}腕") if b in have), f"{jp}腕"),
            ("fore", s_el + gap, ss[-1] - gap, f"{jp}ひじ", f"{jp}ひじ"))
    share = {}
    n_row = 0
    for key, s0, s1, anchor, body_bone in rows:
        count = int(ch[key])
        if count < 1 or s1 <= s0:
            continue
        n_row += 1
        at = np.linspace(s0, s1, count)
        step = (s1 - s0) / max(count - 1, 1)
        body = find_body(body_bone) if find_body else None
        names = []
        for i, s in enumerate(at):
            k = int(np.argmin(np.abs(ss - s)))
            j = int(np.argmin(rings[k, :, 2]))                                # the bag's lowest point on this ring
            low = rings[k, j] + np.array([0.0, 0.0, -0.002 * S])
            d_out = G.unit(rings[k, j] - pts[k])
            pivot = pts[k] + d_out * H[k, j]                                 # on her arm's skin above it
            depth = float(np.linalg.norm(low - pivot))
            r = min(ch["radius"] * S, 0.4 * depth)                           # as thick as the bag, ending at its lowest
            for _ in range(2 if len(statics) else 0):                        # point, and clear of the colliders at rest
                room = float(ORIG.chain_clearance([pivot, low - G.unit(low - pivot) * r], 0.0, statics)[0])
                r = float(np.clip(room - 0.001, ORIG.MIN_RADIUS, r))
            tip = low - G.unit(low - pivot) * r
            mid = 0.5 * (pivot + tip)
            base = f"{jp}袖下{n_row}_{i + 1}"
            chain = [f"{base}_1", f"{base}_2"]
            rig.chain(chain, [pivot, mid, tip], anchor, "sleeve", r,
                      anchor_body=body.name if body is not None else None, x_hint=G.unit(pts[min(k + 1, K - 1)] - pts[k]),
                      name_en=[f"Sleeve{side}{n_row}_{i + 1}_1", f"Sleeve{side}{n_row}_{i + 1}_2"],
                      dynamic=body is not None, stout=True)
            names.append(chain)
            # the vertices it carries: along the arm a hat over the neighbouring chains (none past the row's ends),
            # round the ring the bag under the arm, down the chain from nothing at her skin to all of it
            along = np.clip(1.0 - np.abs(ss - s) / step, 0.0, 1.0) if count > 1 else \
                np.clip(1.0 - np.abs(ss - s) / gap, 0.0, 1.0)
            if i == 0 and count > 1:
                along = np.where(ss < s, np.clip(1.0 - (s - ss) / gap, 0.0, 1.0), along)
            if i == count - 1 and count > 1:
                along = np.where(ss > s, np.clip(1.0 - (ss - s) / gap, 0.0, 1.0), along)
            down = np.clip(((rings - pivot) @ G.unit(low - pivot)) / max(depth, 1e-6), 0.0, 1.0)
            w = float(ch["peak"]) * along[:, None] * bag * G.smoothstep(np.clip(down / 0.4, 0.0, 1.0))
            share[chain[0]] = share.get(chain[0], 0.0) + w * (1.0 - down)
            share[chain[1]] = share.get(chain[1], 0.0) + w * down
        if len(names) > 1 and all(rb_name in {rb.name for rb in rig.bodies} for rb_name in names[0]):
            rig.tie(names)
    return share


def with_chains(W, share):
    """Weights {bone: (n,)} with the chain bones' `share` ({bone: (n,)}) taken from the rest in proportion."""
    if not share:
        return W
    tot = sum(np.asarray(s, float).reshape(-1) for s in share.values())
    keep = 1.0 - np.minimum(tot, 1.0)
    out = {b: np.asarray(w, float) * keep for b, w in W.items()}
    for b, s in share.items():
        out[b] = out.get(b, 0.0) + np.asarray(s, float).reshape(-1)
    return out


def knit_colliders(fit, c, rings, z_low, z_high, rig):
    """Static colliders the size of the knit body (module docstring: colliders) between the heights z_low and z_high,
    from its `rings` (K, M, 3): capsules lying across her, each as wide and as deep as the knit round its height.
    Returns the bodies."""
    S, L, cc = fit.S, fit.L, c["colliders"]
    P = rings.reshape(-1, 3)
    step = cc["step"] * S
    if z_high <= z_low:
        return []

    def extent(z):                               # the knit's extent in x and y within half a step of a height
        q = P[np.abs(P[:, 2] - z) < 0.5 * step, :2]
        return q.min(0), q.max(0)
    lo, hi = extent(0.5 * (z_low + z_high))
    over = 0.3 * float(np.min(hi - lo))          # a capsule's round top and bottom stand this far past the stack's ends
    z0, z1 = z_low + over, z_high - over
    zs = np.linspace(z0, z1, max(int(np.ceil((z1 - z0) / step)) + 1, 2)) if z1 > z0 else [0.5 * (z_low + z_high)]
    bones = [(float(L[k][2]), b) for k, b in (("upper_body2", "上半身2"), ("upper_body", "上半身")) if b in fit.bone_names]
    out = []
    for i, z in enumerate(zs):
        lo, hi = extent(float(z))
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        k = int(np.argmax(half))                 # it lies along the wider way, as thick as the knit is the other way
        ext = np.zeros(3)
        ext[k] = max(half[k] - half[1 - k], 0.001 * S)       # (2 mm at least: a capsule of no length is no PMX capsule)
        at = np.array([mid[0], mid[1], float(z)])
        bone = next((b for z_b, b in bones if z >= z_b), "下半身")
        out.append(rig.shell(f"col_sweater_{i + 1}", bone, at - ext, at + ext, float(half[1 - k]) - cc["inset"] * S))
    return out


def hem_chains(fit, c, centre_y, body_rings, wb_rings, lace_rings, patches, rig, find_body, statics):
    """Chains round the sweater's lower part (module docstring: swing), and their share of every patch of `patches`
    (the knit body, the waistband, the lace): hung from 下半身, clear of the static colliders `statics` at rest.
    Returns {chains, rows, radii, z_free (their heads), z_hold (down to there the knit keeps its skin's weights)}."""
    sw, S = c["swing"], fit.S
    C, R = max(int(sw["columns"]), 3), max(int(sw["rows"]), 1)
    names = [[f"上着{col:02d}_{r + 1}" for col in range(C)] for r in range(R)]
    face = wb_rings[face_rows("waistband", wb_rings)]
    z_wb = float(face[0][:, 2].mean())
    end = face[-1] if lace_rings is None else lace_rings[-1]
    z_free = z_wb + sw["from"] * S
    hold = z_free + SWING_HOLD * S
    nodes = ORIG.hung_heights(z_free, float(end[:, 2].min()), R, sw["root"] * S)
    surface = np.concatenate([body_rings[body_rings[..., 2].mean(1) > z_wb].reshape(-1, 3), face.reshape(-1, 3)])
    th_s, th_e = G.theta_of(surface, centre_y), G.theta_of(end, centre_y)
    pts = np.zeros((C, R + 1, 3))
    for col in range(C):
        turn = (th_s - col * TAU / C + np.pi) % TAU - np.pi
        for r, z in enumerate(nodes):
            pts[col, r] = surface[int(np.argmin((surface[:, 2] - z) ** 2 + (0.12 * S * turn) ** 2))]
        pts[col, R] = end[int(np.argmin(np.abs((th_e - col * TAU / C + np.pi) % TAU - np.pi)))]
    body = find_body("下半身") if find_body else None
    rad = rig.ring(names, pts, "下半身", "coat", sw["radius"] * S, statics, body.name if body is not None else None,
                   "SweaterHem")
    for p in patches:
        p.w = with_chains(p.w, ORIG.ring_weights(G.theta_of(p.v, centre_y), p.v[:, 2], names, nodes, hold, {}, C))
    return {"chains": C, "rows": R, "radii": [float(rad.min()), float(rad.max())], "z_free": float(z_free),
            "z_hold": float(hold)}


# ---------------------------------------------------------------- ribbed bands
def ribbed(face, out, thick, rib_depth):
    """Rings of a rib band from its outer face (K, M, 3) (top to bottom) and outward unit directions: a lip at the top
    `thick` deep back to what goes in under it, the face ribbed every 4 columns, the bottom edge rolled to the
    inside."""
    M = face.shape[1]
    rib = -np.cos(TAU * np.arange(M) / 4.0)[:, None]                     # wales where the rib texture lights them
    rows = [face[0] - out[0] * thick, face[0] - out[0] * 0.4 * thick][:RIB_LIP]
    rows += [face[k] + out[k] * rib_depth * rib for k in range(len(face))]
    along = G.unit(face[-1] - face[-2])
    rho = 0.5 * thick
    for phi in np.linspace(0.0, np.pi, 6)[1:]:
        rows.append(face[-1] + out[-1] * (rho * (np.cos(phi) - 1.0) + rib_depth * rib * 0.5 * (1.0 + np.cos(phi)))
                    + along * rho * np.sin(phi))
    rows.append(face[-1] - out[-1] * thick - along * thick)
    return np.array(rows)


def _rib_v(rings):
    d = np.linalg.norm(np.diff(rings, axis=0), axis=2).mean(1)
    return np.concatenate([[0.0], np.cumsum(d)]) / WR.TILE


def waistband(fit, c, centre_y):
    """(rings, the face's top ring, the top's height) of the waistband: as many columns as its ribs need (4 a rib)."""
    S = fit.S
    wb = c["waistband"]
    z_top = float(fit.L["leg.L"][2]) + wb["above_hip"] * S
    zs = np.linspace(z_top, z_top - wb["height"] * S, RIB_FACE)
    u, v = np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])

    def faces(M):
        dirs = G.hdir(G.ring_theta(M))
        H = np.array([hull_radii(circ_smooth(fit.core.outline(np.array([0.0, centre_y, z]), u, v, M, "far",
                                                              rmin=0.02 * S, rmax=0.35 * S), 3), dirs[:, :2])
                      for z in zs])
        R = row_smooth(H, 2) + (wb["offset"] + wb["thick"]) * S
        return np.array([np.array([0.0, centre_y, z]) + dirs * R[k][:, None] for k, z in enumerate(zs)]), dirs
    face, _ = faces(128)
    per = float(np.linalg.norm(np.roll(face[0], -1, 0) - face[0], axis=1).sum())
    face, dirs = faces(4 * max(8, round(per / (wb["rib"] * S))))
    return ribbed(face, np.broadcast_to(dirs, face.shape), wb["thick"] * S, wb["rib_depth"] * S), face[0], z_top


def cuff(fit, c, side, arm_skin, M):
    """Rings of one cuff."""
    S = fit.S
    cf = c["cuff"]
    arm_len = arm_frames(fit, side, np.zeros(1))[4]
    ss = np.linspace(arm_len - cf["length"] * S, arm_len + cf["past"] * S, RIB_FACE)
    pts, _, U, V, _ = arm_frames(fit, side, ss)
    th = G.ring_theta(M)
    H = row_smooth(_arm_hull(arm_skin, pts, U, V, M, S), 2)
    dirs = np.cos(th)[None, :, None] * U[:, None, :] + np.sin(th)[None, :, None] * V[:, None, :]
    face = pts[:, None, :] + dirs * (H + (cf["offset"] + cf["thick"]) * S)[..., None]
    return ribbed(face, dirs, cf["thick"] * S, cf["rib_depth"] * S)


# ---------------------------------------------------------------- assembly
GIRDLE = ("肩", "腕", "腕捩", "ひじ", "手捩", "手首")       # what a shoulder or an arm takes of her upper chest and back


def body_only(W, mix, default="上半身2"):
    """Weights {bone: (n,)} with the shoulder girdle's share (GIRDLE, either side) taken out as much as `mix` (n,) and
    given to the rest pro rata (to `default` where the rest has none): cloth round her chest and back that should stay
    with her body when an arm moves, while the skin under it follows the arm's share."""
    girdle = [b for b in W if b[:1] in ("左", "右") and b[1:] in GIRDLE]
    if not girdle or not np.any(mix > 0.0):
        return W
    g = sum(np.asarray(W[b], float) for b in girdle)
    rest = np.maximum(sum((np.asarray(w, float) for b, w in W.items() if b not in girdle), np.zeros_like(g)), 0.0)
    out = {b: np.asarray(w, float) * (1.0 - mix) if b in girdle else np.asarray(w, float) for b, w in W.items()}
    lost = g * mix
    scale = np.where(rest > 1e-9, 1.0 + lost / np.maximum(rest, 1e-9), 1.0)
    for b, wb in out.items():
        if b not in girdle:
            out[b] = wb * scale
    out[default] = out.get(default, np.zeros_like(g)) + np.where(rest > 1e-9, 0.0, lost)
    return out


def carry(W, P, rings, W_rings, t):
    """Weights {bone: (n,)} at points P blended, as much as t (n,), towards those of the closed piece `rings` (K, M, 3)
    at its nearest point (`W_rings` per ring point): cloth that lies under another moves with it."""
    T = grid_tris(*rings.shape[:2])
    _, tri, bary, _ = SK.closest_on_mesh(np.asarray(P, float), rings.reshape(-1, 3), T)
    corners = T[tri]
    zero = np.zeros(len(P))
    return {b: (1.0 - t) * np.asarray(W.get(b, zero), float)
            + t * ((np.asarray(W_rings[b], float)[corners] * bary).sum(1) if b in W_rings else zero)
            for b in set(W) | set(W_rings)}



def round_smooth(A, sigma):
    """(K, M, ...) values smoothed round closed rings (axis 1) with a Gaussian of `sigma` columns."""
    A = np.asarray(A, float)
    if sigma <= 0.0:
        return A
    k = np.arange(-int(np.ceil(3 * sigma)), int(np.ceil(3 * sigma)) + 1)
    if len(k) >= A.shape[1]:
        return np.broadcast_to(A.mean(1, keepdims=True), A.shape).copy()
    g = np.exp(-0.5 * (k / sigma) ** 2)
    return sum(gk * np.roll(A, int(kk), 1) for kk, gk in zip(k, g / g.sum()))


def _patch(rings, u, v, mat, tag, inside, fit, donors, default, mix=None, spread=0.0):
    """A lofted piece (closed rings) facing away from `inside` (per ring point), with the weights of the skin nearest to
    it, smoothed over the piece and round its rings over about `spread` metres (so the cloth turns smoothly where its
    skin hands over from one bone to another); with `mix` (per ring point) the shoulder girdle's share taken out that
    much, likewise smoothed."""
    p = G.orient_outward(G.loft(rings, True, u=u, v=v, mat=mat, tag=tag), np.asarray(inside, float).reshape(-1, 3))
    p.w = fit.weights_for(p.v, donors, default=default, faces=p.f, smooth=2)
    K, M = rings.shape[:2]
    col = float(np.linalg.norm(np.roll(rings, -1, 1) - rings, axis=2).mean())
    sigma = spread / max(col, 1e-9)
    if sigma > 0.0:
        p.w = {b: round_smooth(w.reshape(K, M), sigma).reshape(-1) for b, w in p.w.items()}
    if mix is not None:
        p.w = body_only(p.w, round_smooth(np.asarray(mix, float).reshape(K, M), sigma).reshape(-1))
    return p


def _circ_u(rings, per):
    """u (M+1,) round closed rings: whole tiles of `per` metres round their mean ring (seamless)."""
    per_ring = np.linalg.norm(np.roll(rings, -1, 1) - rings, axis=2).sum(1).mean()
    return np.linspace(0.0, max(1, round(per_ring / per)), rings.shape[1] + 1)


def _rib_u(rings):
    """u (M+1,) round a ribbed piece of M columns (4 a rib): the rib texture has 8 ribs a tile."""
    return np.linspace(0.0, rings.shape[1] / 32.0, rings.shape[1] + 1)


def _body_mix(P, skin_field, h, drop):
    """(n,) how much of the shoulder girdle's share cloth at P leaves out: all of it on her body away from her arms near
    the band, none near an arm (within the band's `reach` of its bone); further down, a drop below the band's edge,
    all of it but where the cloth goes with an arm (`on` of `skin_field`)."""
    near = skin_field.near(np.asarray(P, float).reshape(-1, 3))[1]
    by_band = (1.0 - near["near"]) * G.smoothstep(np.clip((h + 2.0 * drop - near["band"]) / drop, 0.0, 1.0))
    return np.maximum(by_band, 1.0 - near["on"])


def _axis_points(rings, centre_y):
    """Points on the vertical axis (0, centre_y) at the height of each ring point."""
    return np.concatenate([np.zeros_like(rings[..., :1]), np.full_like(rings[..., :1], centre_y), rings[..., 2:3]], -1)


def sweater(fit, body_part, cfg, soup, rig=None, find_body=None, gradient=False):
    """Build the sweater into `soup` (material 0 knit, 1 rib, 2 the lace when it has one), its sleeves' chains into
    `rig` (an outfit_rig.Rig; none: no chains) anchored on the bodies `find_body(bone)` gives. `gradient`: the knit's
    v is the share of the way down each piece (the body 0 .. 1, a sleeve from `sleeve.ramp_from`) instead of tiles,
    for a knit picture coloured down a gradient (WR.knit_ramp, `knit_tiles` tiles of it). Returns info: the band's
    top height at the middle of her front, the waistband's top, the closest each piece comes to the skin, the pieces'
    vertex counts, `knit_tiles`, `line_v` (where along the rib picture's v the band's lower edge lies) and `lining`
    (the lining's patches, for a mesh of their own: `lining()`)."""
    c = SP.merge(DEFAULTS, cfg)
    S = fit.S
    rng = np.random.default_rng(int(c["seed"]))
    sh = SH.Shell.from_part(body_part)
    share = sh.share(SH.ARM)
    depth, blend, near_arm = band_depth(sh.verts, share, fit, c)
    sh.fields.update(band=depth, blend=blend)
    h, drop = c["band"]["height"] * S, c["body"]["drop"] * S
    z_wb = float(fit.L["leg.L"][2]) + c["waistband"]["above_hip"] * S
    near = (np.abs(sh.verts[:, 2] - z_wb) < 0.03 * S) & (share < 0.3) & (sh.share(SH.LEG) < 0.3)
    centre_y = float(0.5 * (sh.verts[near, 1].min() + sh.verts[near, 1].max())) if near.any() else 0.0
    donors = [b for b in fit.skin.weights if not any(b[1:].startswith(t) for t in OF.HAND_STEMS)]
    arm_skin = fit.skin.where([n for n in fit.skin.weights if OF.is_arm(n)], 0.5, name="arm")
    info, pieces = {}, {}
    # ---- the band
    rings, u, v, inside, inner, info["band_top_z"] = band(fit, sh, c, centre_y)
    band_off = np.ones(len(sh.verts))                     # how far the band's inner side stands off the skin under it
    over = depth < h + drop
    band_off[over] = np.linalg.norm(inner.near(sh.verts[over])[0] - sh.verts[over], axis=1)
    on_arm = np.maximum(near_arm, G.smoothstep(np.clip(share / ARM_ON, 0.0, 1.0)))      # where the knit goes with an arm
    skin_field = Surface(sh.verts, sh.tris, {"band": depth, "blend": blend, "near": near_arm, "band_off": band_off,
                                             "on": on_arm})
    rows = face_rows("band", rings)              # a dark line may be drawn along the band's lower edge: the last of
    edge = [v[rows][0] + LINE_FROM * np.ptp(v[rows]), v[rows.stop + 2]]    # its face and its rounded lip
    face_v = tuple(float(x) for x in np.interp([v[rows][0], *edge], v[[0, -1]], WR.band_v(v[[0, -1]], 0, len(RIBS))))
    info["line_v"] = face_v[1:]
    band_patch = _patch(rings, u, WR.band_v(v, 0, len(RIBS)), 1, "band", inside, fit, donors, "上半身2",
                        _body_mix(rings, skin_field, h, drop), spread=c["band"]["spread"] * S)
    soup.add(band_patch)
    pieces["band"] = rings
    face = rings[face_rows("band", rings)]
    k0 = face_rows("band", rings).start * rings.shape[1]
    face_w = {b: w[k0:k0 + face.size // 3] for b, w in band_patch.w.items()}

    def held(P):                                 # how much the band holds knit at P: all under it, none half a drop below
        return 1.0 - G.smoothstep(np.clip((skin_field.near(P)[1]["band"] - (h - drop * 0.25)) / (drop * 0.5), 0.0, 1.0))

    def under_the_band(p):                       # knit the band covers moves with the band, letting go below its edge
        p.w = carry(p.w, p.v, face, face_w, held(p.v))
        return p

    def pins(rings, inside):                     # the cloth copy's pins: under the band, `inside` (K, M), the top ring
        P = np.maximum(held(rings.reshape(-1, 3)).reshape(rings.shape[:2]), inside)
        P[0] = 1.0
        return P
    # ---- the waistband, then the knit body going in under it
    wb_rings, wb_top, info["z_waistband"] = waistband(fit, c, centre_y)
    wb_patch = soup.add(_patch(wb_rings, _rib_u(wb_rings), WR.band_v(_rib_v(wb_rings), 2, len(RIBS)), 1, "waistband",
                               _axis_points(wb_rings, centre_y), fit, donors, "下半身"))
    pieces["waistband"] = wb_rings
    lace = None
    if c["lace"]["enabled"]:                     # a frill of lace sewn inside the hem, hanging under it
        lc = c["lace"]
        hem = wb_rings[face_rows("waistband", wb_rings)][-1]
        axis = np.array([0.0, centre_y, float(hem[:, 2].mean())])
        ring = hem - G.unit((hem - axis) * [1.0, 1.0, 0.0]) * 0.7 * c["waistband"]["thick"] * S
        around = float(np.linalg.norm(np.roll(ring, -1, 0) - ring, axis=1).sum())
        pleats = max(int(round(around / (lc["pleat"] * S))), 8)
        base, out, _ = frill_base(ring, axis, pleats)
        prof = np.array([(0.0, 0.0), (0.3, 0.33), (0.7, 0.67), (1.0, 1.0)]) * [lc["flare"] * S, lc["height"] * S]
        lace, lace_rings = hang_frill(base, out, np.array([0.0, 0.0, -1.0]), prof, pleats, lc["depth"] * S, 2, "lace",
                                      axis, tile_u=LACE_TILE * S, seed=int(c["seed"]) + 3, fit=fit,
                                      margin=c["body"]["gap"] * S, hem_wobble=0.08 * lc["height"] * S)
        lace.w = fit.weights_for(lace.v, donors, default="下半身", faces=lace.f, smooth=2)
        soup.add(lace)
        pieces["lace"] = lace_rings

    def knit_v(rings, top):                      # the knit's v: tiles down it, or the share of the gradient
        v = _rib_v(rings)
        return top + (1.0 - top) * v / max(float(v[-1]), 1e-9) if gradient else v
    Mb = 144
    wb_inner = G.resample_ring(wb_top, Mb)[0]
    out = G.unit(np.concatenate([wb_inner[:, :2] - np.array([0.0, centre_y]), np.zeros((Mb, 1))], 1))
    wb_inner = wb_inner - out * c["waistband"]["thick"] * S
    z_line = float(fit.L["arm.L"][2]) - c["band"]["chest"] * S
    kr, kd = body(fit, c, centre_y, z_line - 0.007 * S, z_wb, wb_inner, rng, Mb)
    bd = c["body"]
    kr = edge_gathers(kr, kd, skin_field, h, bd["gathers"], bd["gather_depth"] * S, bd["gather_fade"] * S, rng)
    kr = under_band(kr.reshape(-1, 3), skin_field, fit, c).reshape(kr.shape)
    kr = on_arms(kr.reshape(-1, 3), skin_field, fit, c).reshape(kr.shape)
    kr = fit.conform(kr, bd["gap"] * S)
    info["knit_tiles"] = max(int(round(float(_rib_v(kr)[-1]))), 1)
    body_patch = under_the_band(_patch(kr, _circ_u(kr, WR.TILE), knit_v(kr, 0.0), 0, "body",
                                       _axis_points(kr, centre_y), fit, donors, "上半身",
                                       _body_mix(kr, skin_field, h, drop), spread=c["body"]["spread"] * S))
    info["own"] = {"body": skin_field.near(body_patch.v)[1]["on"]}         # with an arm it goes as her skin does
    if c["folds"]["enabled"]:
        body_patch.m = {k: d.reshape(-1, 3) for k, d in body_folds(fit, c, kr, kd, z_wb).items()}
    if rig is not None and c["swing"]["enabled"]:            # its lower part hangs from chains round her and swings
        info["swing"] = hem_chains(fit, c, centre_y, kr, wb_rings, pieces.get("lace"),
                                   [p for p in (body_patch, wb_patch, lace) if p is not None], rig, find_body,
                                   [rb for rb in body_part.bodies if rb.mode == "static"])
    shell = []
    if rig is not None and c["colliders"]["enabled"]:        # the knit body as colliders, for the sleeves' bags
        shell = knit_colliders(fit, c, kr, info["swing"]["z_hold"] if "swing" in info else info["z_waistband"],
                               z_line - h, rig)
    info["colliders"] = len(shell)
    soup.add(body_patch)
    pieces["body"] = kr
    z_in = info["z_waistband"] - 0.012 * S                   # the knit is held inside the waistband below its lip,
    cloth = {"body": (kr, pins(kr, 1.0 - G.smoothstep(np.clip((kr[..., 2] - z_in) / (0.03 * S), 0.0, 1.0))))}   # 3 cm
    # ---- sleeves and cuffs
    for side, pre in (("L", "左"), ("R", "右")):
        sr, sd, s_ring, h_arm = sleeve(fit, c, side, arm_skin, skin_field, rng, 64)
        sl = c["sleeve"]
        sr = edge_gathers(sr, sd, skin_field, h, sl["gathers"], sl["gather_depth"] * S, sl["gather_fade"] * S, rng)
        sr = under_band(sr.reshape(-1, 3), skin_field, fit, c).reshape(sr.shape)
        sr = fit.conform(sr, c["body"]["gap"] * S)
        sleeve_patch = under_the_band(_patch(sr, _circ_u(sr, WR.TILE), knit_v(sr, float(sl["ramp_from"])), 0,
                                             f"sleeve_{side}", sr - sd * 0.02 * S, fit, donors, f"{pre}腕"))
        if rig is not None:
            share = sleeve_chains(fit, c, side, pre, sr, s_ring, h_arm, rig, find_body, fit.bone_names, shell)
            sleeve_patch.w = with_chains(sleeve_patch.w, share)
        if c["folds"]["enabled"]:
            sleeve_patch.m = {k: d.reshape(-1, 3) for k, d in sleeve_folds(fit, c, side, pre, sr, sd, s_ring).items()}
        soup.add(sleeve_patch)
        pieces[f"sleeve_{side}"] = sr
        s_in = arm_frames(fit, side, s_ring)[4] - c["cuff"]["length"] * S + 0.006 * S   # held inside the cuff past it,
        cloth[f"sleeve_{side}"] = (sr, pins(sr, np.broadcast_to(                        # letting go over 4 cm above
            G.smoothstep(np.clip((s_ring - s_in) / (0.04 * S) + 1.0, 0.0, 1.0))[:, None], sr.shape[:2])))
        per = float(np.linalg.norm(np.diff(sr[-1], axis=0), axis=1).sum())
        cr = cuff(fit, c, side, arm_skin, 4 * max(8, round(per / (c["cuff"]["rib"] * S))))
        soup.add(_patch(cr, _rib_u(cr), WR.band_v(_rib_v(cr), 1, len(RIBS)), 1, f"cuff_{side}",
                        np.broadcast_to(cr.mean(1, keepdims=True), cr.shape), fit, donors, f"{pre}手首"))
        pieces[f"cuff_{side}"] = cr
    info["lining"] = lining(fit, sh, depth, c, centre_y, z_wb, info["z_waistband"], face_v, gradient) \
        if c["lining"]["enabled"] else []
    gaps = {}
    for k, r in pieces.items():           # what shows: the knit below the band, the bands' faces; vertices and middles
        r = r[face_rows(k, r)]
        mid = 0.25 * (r[:-1] + r[1:] + np.roll(r[:-1], -1, 1) + np.roll(r[1:], -1, 1))
        P = np.concatenate([r.reshape(-1, 3), mid.reshape(-1, 3)])
        d = fit.skin.closest(P)[0]
        shown = skin_field.near(P)[1]["band"] > h if k in ("body", "sleeve_L", "sleeve_R") else np.ones(len(P), bool)
        gaps[k] = float(d[shown].min())
    info.update(min_gap=min(gaps.values()), gaps=gaps, verts={k: int(np.prod(r.shape[:2])) for k, r in pieces.items()},
                cloth=cloth)
    return info


SIDES = (("L", "左"), ("R", "右"))


def lining(fit, sh, depth, c, centre_y, z_wb, z_hem, face_v, gradient):
    """The lining (module docstring: lining) as patches of material 0 (the knit's picture) and 1 (the rib's): the skin
    shell `sh` cut where the sweater covers it (`depth` (n,) under the band's top line, `z_hem` the waistband's top),
    `off` over it. Where the band lies over it, it is the band's face (`face_v`: the rib picture's v at the face's top,
    where its dark line starts and where the line ends); below, its v is the knit's: the share of the way down the body
    (from the band's top line to `z_wb`) and along each sleeve with `gradient`, tiles otherwise."""
    S, L, ln = fit.S, fit.L, c["lining"]
    V, share = sh.verts, sh.share(SH.ARM)                 # what her arm and hand bones carry of each vertex
    h = c["band"]["height"] * S
    reach = 0.5 * (SH.limb_length(L, "L") + SH.limb_length(L, "R")) - ln["cuff"] * S      # along an arm from its joint
    along = SH.both_sides(V, L)
    z_low = max(z_hem, float(L["leg.L"][2]))              # the waistband's top; her hip joints under a longer one
    low = (1.0 - share) * (V[:, 2] - z_low) + share * (reach - along)      # and short of the cuff's hem
    z_line = float(L["arm.L"][2]) - c["band"]["chest"] * S
    down = np.clip((z_line - V[:, 2]) / max(z_line - z_wb, 1e-9), 0.0, 1.0)
    arm = c["sleeve"]["ramp_from"] + (1.0 - c["sleeve"]["ramp_from"]) * np.clip(along / max(reach, 1e-9), 0.0, 1.0)
    cut = SH.Shell(V, sh.tris, sh.normals, sh.bones, sh.W, {
        "in": np.minimum(depth - ln["top"] * S, low), "band": h - depth, "u": SH.azimuth(V, (0.0, centre_y)),
        "knit": (1.0 - share) * down + share * arm if gradient else -V[:, 2] / WR.TILE,
        "rib": np.interp(depth, [0.0, LINE_FROM * h, h], face_v)})
    cut = cut.clip(cut.fields["in"])
    out = []
    for zone, key, mat, rep in ((cut.clip(-cut.fields["band"]), "knit", 0, round(0.9 * S / WR.TILE)),
                                (cut.clip(cut.fields["band"]), "rib", 1, round(0.9 / (8.0 * c["band"]["rib"])))):
        if len(zone.tris):                                # (the rib picture has 8 ribs a tile)
            out.append(zone.patch(zone.offset(ln["off"] * S), zone.fields["u"], zone.fields[key], u_rep=rep, mat=mat,
                                  tag="lining"))
    return out


def joint_helpers(fit, soup, c, parents, own=None):
    """The helper bones at each elbow and shoulder (module docstring: helpers), each riding its joint bone's parent
    (`parents`: bone -> parent of the skeleton), and the weights of every piece in `soup` the joint's two sides share
    given to them; `own` ({piece: (n,) 0..1}): how much each vertex of a piece keeps the weights it has at the
    shoulder instead. Returns the bones."""
    hc, have = c["helpers"], fit.bone_names
    bones = []
    for side, jp in SIDES:
        upper = tuple(b for b in (f"{jp}腕", f"{jp}腕捩", *(f"{jp}腕捩{i}" for i in (1, 2, 3))) if b in have)
        lower = tuple(b for b in (f"{jp}ひじ", f"{jp}手捩", *(f"{jp}手捩{i}" for i in (1, 2, 3))) if b in have)
        girdle = tuple(b for b in ("上半身", "上半身2", "上半身3", f"{jp}肩P", f"{jp}肩", f"{jp}肩C") if b in have)
        arm, elbow, wrist = (np.asarray(fit.L[f"{n}.{side}"], float) for n in ("arm", "elbow", "wrist"))
        for key, joint, head, toward, above, below in (("elbow", f"{jp}ひじ", elbow, wrist, upper, lower),
                                                        ("shoulder", f"{jp}腕", arm, elbow, girdle, upper)):
            if float(hc[key]) <= 0.0:
                continue
            name = f"{joint}補助"
            tail = head + G.unit(toward - head) * 0.03 * fit.S
            bones.append(HP.helper_bone(name, joint, parents[joint], head, tail, ratio=float(hc[key]),
                                        name_en=f"{key} helper_{side}"))
            for p in soup.patches:
                if p.w:
                    w = HP.helper_weights(p.w, above, below, name, peak=float(hc["peak"]))
                    k = (own or {}).get(p.tag) if key == "shoulder" else None
                    p.w = w if k is None else {b: (1.0 - k) * x + k * p.w.get(b, 0.0) for b, x in w.items()}
    return bones


def cloth_copy(fit, c, soup, held, chains, info):
    """The sweater's cloth copy (mkmmd.model.cloth; module docstring: cloth): its knit body and sleeves at every
    `every`-th ring and column, with the knit's weights there (a sleeve chain's share given to the bone the chain hangs
    from, `chains` {chain bone: that bone}: the cloth hangs there instead), held by `held` ({piece: (rings, pins)}:
    under the band, inside the waistband and the cuffs, along each piece's top); the skin of her torso from below the
    waistband to over the band's top, set in `inset` (not her arms: a sleeve keeps its ease round an arm by its hold,
    and an arm faster than cloth would leave a sleeve's cloth caught on its far side)."""
    cc, S = c["cloth"], fit.S
    patches = {p.tag: p for p in soup.patches}
    pieces = []
    for tag, (rings, pin) in held.items():
        g = CL.ring_grid(rings, int(cc["every"]))
        W = {}
        for b, w in patches[tag].w.items():
            b = chains.get(b, b)
            W[b] = W.get(b, 0.0) + w[g.index]
        q = CL.facing_out(g.verts, g.quads, np.repeat(rings.mean(1), rings.shape[1], 0)[g.index])
        sleeve = tag.startswith("sleeve")                   # rides an arm faster than cloth: held, colliding with nothing
        pieces.append({"verts": g.verts, "quads": q, "pins": np.asarray(pin, float).reshape(-1)[g.index], "weights": W,
                       "holds": cc["sleeve_hold"] if sleeve else 0.0, "collides": not sleeve})
    sk = fit.skin
    names = list(sk.weights)
    dom = np.array(names)[np.argmax(np.stack([sk.weights[b] for b in names], 1), 1)]
    torso = ~np.array([OF.is_arm(b) or OF.is_leg(b) or OF.is_head(b) or b == "首" for b in dom])
    z = sk.verts[:, 2]
    keep = torso & (z > info["z_waistband"] - c["waistband"]["height"] * S - 0.02 * S) & (z < info["band_top_z"] + 0.02 * S)
    collider = CL.skin_collider(sk, keep[sk.tris].all(1), cc["inset"] * S)
    settings = {k: v for k, v in cc.items() if k not in ("enabled", "every", "inset", "sleeve_hold")}
    return CL.copy("sweater", [MAT_KNIT], pieces, collider, settings)


@builder("sweater", needs=("body",))
def build(ctx):
    cfg = SP.merge(DEFAULTS, ctx.cfg)
    fit = OU.make_fit(ctx)
    col = WR.colours(ctx, "sweater", COLORS)
    ramp = WR.stops(ctx, "sweater", "knit")
    laced = bool(cfg["lace"]["enabled"])
    soup = G.Soup("sweater", [MAT_KNIT, MAT_RIB] + ([MAT_LACE] if laced else []))
    body = ctx.need("body")
    rig = ORIG.Rig()
    info = sweater(fit, body, cfg, soup, rig, ctx.find_body, gradient=ramp is not None)
    held = info.pop("cloth")
    bones = joint_helpers(fit, soup, cfg, {b.name: b.parent for b in body.bones}, info.pop("own"))
    ribs = [col["rib"] if col[k] is None else col[k] for k in RIBS]
    line = [] if col["line"] is None else [(*info["line_v"], col["line"])]
    knit = WR.knit_ramp(ramp, info["knit_tiles"]) if ramp else WR.knit(col["knit"])
    shade = {k: tuple(float(x) for x in v) for k, v in cfg["shade"].items()}
    mats = [WR.material(ctx, MAT_KNIT, "knit", col["knit"], knit, shadow=shade["knit"]),
            WR.material(ctx, MAT_RIB, "rib", col["rib"], WR.rib_bands(ribs, line), shadow=shade["rib"])]
    if laced:
        mats.append(WR.material(ctx, MAT_LACE, "lace", col["lace"], WR.lace(col["lace"]), shadow=(0.86, 0.84, 0.92),
                                edge_size=0.5))
    mesh = soup.mesh()
    meshes = [mesh]
    under = info.pop("lining")
    if under:                                                # a mesh of its own: the cloth stage binds the knit's faces
        lined = G.Soup("sweater_lining", [MAT_LINING, MAT_RIB])
        for patch in under:
            lined.add(patch)
        meshes.append(lined.mesh())
        mats.append(WR.material(ctx, MAT_LINING, "lining", col["knit"], knit, shadow=shade["knit"],
                                edge_size=0.0))
    info["chains"] = sum(1 for b in rig.bones if "袖下" in b.name and b.name.endswith("_1"))
    english = {f"{jp_}{jp}": f"{en} {side}" for jp_, en in FOLD_NAMES.values() for side, jp in SIDES}
    english.update({jp_: en for jp_, en in FOLD_NAMES.values()})
    morphs = [Morph(n, "other", english.get(n, n)) for n in mesh.morphs]
    layers = {"folds": fold_drivers(fit, {b.name: b for b in body.bones})} if cfg["folds"]["enabled"] else {}
    if cfg["cloth"]["enabled"]:
        parent = {b.name: b.parent for b in rig.bones}
        hung = {}
        for b, a in parent.items():                          # each chain bone -> the bone its chain hangs from
            while a in parent:
                a = parent[a]
            hung[b] = a
        layers["cloth"] = [cloth_copy(fit, cfg, soup, held, hung, info)]
    ctx.log(f"band top {info['band_top_z']:.3f} m on the chest, waistband top {info['z_waistband']:.3f} m, closest to "
            f"the skin {info['min_gap'] * 1000:.1f} mm, {info['chains']} chains under the sleeves, {len(morphs)} folds"
            + (f", {info['swing']['chains']} chains of {info['swing']['rows']} round its hem" if "swing" in info else "")
            + (f", a cloth copy of {len(layers['cloth'][0]['pins'])} vertices" if "cloth" in layers else ""))
    used = {name for m in meshes for name in m.mats}
    return Part("sweater", meshes=meshes, materials=[m for m in mats if m.name in used], bones=bones + rig.bones,
                morphs=morphs, bodies=rig.bodies, joints=rig.joints, info=info, rig=layers)
