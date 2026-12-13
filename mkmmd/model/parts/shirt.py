"""An open shirt over a tee (part `shirt`, numpy only): a loose woven shirt worn unbuttoned, its fronts hanging apart
from the neckline to the hem, sleeves pushed up past the elbows in a rolled band, a hem that swings; under it a
close tee with short sleeves. Composed from the gown's pieces (`gown.yoke`, `gown.body_rings`, `gown.gown_body`,
`gown.skirt_chains`, the sweater's sleeve and helper bones), so it hangs from her bust and shoulder blades as the gown
does and never follows her in at the waist.

A woven check is drawn as materials, not as a picture: every face of the shirt goes to one of four materials by
where its centre lies in the check (each front and the back laid flat as a front camera sees them; along and round
each arm on the sleeves), so a look that colours by material (flat tones, no textures) still draws the check. Faces are 5 to 6 mm: the check's
edges step by a face.

Spec `[shirt]` (sizes in metres x S, S = head_tip.z / 1.7):
  length     0.12    the hem below the hip joints
  open       `enabled` true; `neck` 0.022, `hem` 0.075: half the gap between the two fronts at the neckline and at the
             hem (straight between them); the yoke is cut exactly along it, the body's rings run from one edge round
             her back to the other (false: a closed shirt, the gown's body with its turned-up hem)
  end        0.52    the pushed-up sleeve ends this share of the way from the shoulder to the wrist
  roll       the rolled band at the sleeve's end: `width` 0.032 along the arm, `thick` 0.006 off the sleeve
  check      `enabled` true; `size` 0.105 (one repeat of the check, both ways), `band` 0.36 (the wide band's share of a
             repeat), `line` 0.08 (a thin line's share, halfway between bands, drawn over ground and bands alike: a
             windowpane)
  collar     `enabled` true (with `open`): a stand `stand` 0.026 high at the back of her neck, `stand_front` 0.008 at
             the front edges, and a fall turned over it lying out on her shoulders, `width` 0.045 wide at the back,
             its ends two points `point` 0.080 long lying open on her collarbones, turned out toward her shoulders by
             `spread` 0.7 (0: straight down the fronts); the fall is laid on the yoke,
             `lift` 0.003 over it
  tee        `enabled` true; `hem` 0.02 above the hip joints, `sleeve` 0.24 (share of the arm from the shoulder),
             `off` 0.0018 off her skin, `relax` 3
  yoke       as `[gown.yoke]`, and `subdivide` 3: its shell is subdivided that many times (smaller faces, finer steps
             along the check's edges); `arm` 0.85: it runs out onto each arm while the arm's share of the skin is
             under this, under the sleeve's top, so no gap opens between them
  skirt      the hem's chains (family `skirt`), the gown's keys; with `open` an open ring from one front edge round
             her back to the other, the fronts not tied across the opening. `prefix` "スカート": the chains' bones are
             `<prefix>cc_r`, the names the skirt, bubble_skirt, gown and outfit parts give theirs, so a model with one
             of those too must set another (シャツ裾: family `skirt` still swings it)
  neck, body, hem (`rx`, `ry`, `flare`, `flare_height`, `power`, `thick`), sleeve, helpers, toon, seed: as `[gown]` (gown.DEFAULTS), with a shirt's values below
`[colors.shirt]` ground, band, cross (where two bands cross), line, tee, each with `_shadow`. Materials シャツ地,
シャツ帯, シャツ交差, シャツ線 (double sided: the inside of an open front shows the cloth), the collar's check in its own
four (シャツ襟地, シャツ襟帯, シャツ襟交差, シャツ襟線: a look can outline the collar apart from the fronts; its check
is half a repeat over the fronts', so it reads as a piece of its own) and Tシャツ."""
import dataclasses

import numpy as np

from .. import spec as SP
from ..build import builder
from ..part import Part
from . import gown as GW
from . import outfit as OU
from . import outfit_fit as OF
from . import outfit_geo as G
from . import outfit_rig as ORIG
from . import outfit_shell as SH
from . import outfit_wear as WR
from . import smock as SM
from . import sweater as SW
from .hair_tex import toon_ramp
from .outfit_skirt import bone_names

DEFAULTS = SP.merge(GW.DEFAULTS, {
    "length": 0.12,
    "open": {"enabled": True, "neck": 0.022, "hem": 0.075},
    "end": 0.52,
    "collar": {"enabled": True, "stand": 0.026, "stand_front": 0.008, "width": 0.045, "point": 0.080, "spread": 0.7,
               "lift": 0.003},
    "roll": {"width": 0.032, "thick": 0.006},
    "check": {"enabled": True, "size": 0.105, "band": 0.36, "line": 0.08},
    "tee": {"enabled": True, "hem": 0.02, "sleeve": 0.24, "off": 0.0018, "relax": 3},
    "neck": {"drop": 0.010, "tilt": 12.0, "ease": 0.0030},
    "yoke": {"seam": 0.040, "ease": 0.006, "relax": 10, "subdivide": 3, "arm": 0.85},
    "body": {"ease_front": 0.022, "ease_side": 0.020, "ease_back": 0.020, "taper": 0.08, "waist": 0.030,
             "front_max": 0.045, "folds": 8, "run": 0.6, "waves": 5, "vary": 0.35, "fold_seam": 0.005,
             "fold_hip": 0.004, "fold_hem": 0.008, "step": 0.006, "gap": 0.003},
    "hem": {"rx": 0.20, "ry": 0.16, "power": 1.0, "flare": 0.006, "flare_height": 0.05, "thick": 0.003},
    "sleeve": {"ease": [[0.0, 0.010], [0.3, 0.016], [0.45, 0.020], [0.6, 0.022], [1.0, 0.022]], "sag": 0.008,
               "pleats": 10, "pleat_depth": 0.0015, "folds": 6, "fold_depth": 0.003},
    "skirt": {"enabled": True, "columns": 16, "rows": 4, "from": 0.0, "root": 0.02, "radius": 0.030, "follow": 0.3,
              "prefix": "スカート"},
    "seed": 5,
})
COLORS = {"ground": "#9b4a30", "ground_shadow": "#6e3222", "band": "#5c3150", "band_shadow": "#3f2138",
          "cross": "#3a1d33", "cross_shadow": "#281425", "line": "#d8ac56", "line_shadow": "#a27c38",
          "tee": "#efe8dc", "tee_shadow": "#c9bfb2"}
MAT_GROUND, MAT_BAND, MAT_CROSS, MAT_LINE, MAT_TEE = "シャツ地", "シャツ帯", "シャツ交差", "シャツ線", "Tシャツ"
MAT_COLLAR = ("シャツ襟地", "シャツ襟帯", "シャツ襟交差", "シャツ襟線")     # the collar's check, in materials of its own
GROUND, BAND, CROSS, LINE = 0, 1, 2, 3
CHAINED = ("skirt", "bubble_skirt", "gown", "outfit")     # parts whose chains are named スカートcc_r (bone_names)


def check(c, parts=()):
    """Raise ValueError naming `[shirt.<table>] key` for a value of the merged spec `c` the build cannot use, or for a
    hem whose chains take the names of another part's in the model's `parts`."""
    def num(table, key, ok, what):
        v = (c[table] if table else c)[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not ok(v):
            raise ValueError(f"[shirt{'.' + table if table else ''}] {key} = {v!r}: {what}")
    ck, sk = c["check"], c["skirt"]
    num("check", "size", lambda v: v > 0, "above 0 (one repeat of the check, x S)")
    num("check", "band", lambda v: 0 < v <= 1, "a share of a repeat, above 0, at most 1")
    num("check", "line", lambda v: 0 < v < ck["band"], f"a share of a repeat, above 0 and under `band` ({ck['band']!r})")
    if ck["band"] + ck["line"] > 1:
        raise ValueError(f"[shirt.check] band + line = {ck['band'] + ck['line']:g}: at most 1 (the lines would run "
                         "over the bands)")
    num("open", "neck", lambda v: v >= 0, "0 or more (half the gap at the neckline, x S)")
    num("open", "hem", lambda v: v >= 0, "0 or more (half the gap at the hem, x S)")
    num(None, "end", lambda v: 0 < v <= 1, "a share of the arm from the shoulder, above 0, at most 1")
    num("skirt", "columns", lambda v: v >= 3, "3 or more")
    num(None, "length", lambda v: True, "metres x S")
    if sk["enabled"]:
        if c["length"] + sk["from"] <= sk["root"]:
            raise ValueError(f"[shirt] length = {c['length']!r}: the hem must hang below the chains' first bone "
                             f"(length + [shirt.skirt] from over root = {sk['root']!r})")
        clash = [p for p in parts if p in CHAINED]
        if clash and sk["prefix"] == DEFAULTS["skirt"]["prefix"]:
            raise ValueError(f"[shirt.skirt] prefix = {sk['prefix']!r}: the hem's chains take the bone names of part "
                             f"{clash[0]!r}'s; set [shirt.skirt] prefix to another name (シャツ裾: family `skirt` still "
                             "swings it)")


def subset(p, keep, mat=None):
    """The faces of patch `p` where `keep`, its vertices compacted (weights, uv and morphs carried)."""
    sizes = np.array([len(f) for f in p.f], int)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    idx = np.flatnonzero(keep)
    faces = [p.f[i] for i in idx]
    if not faces:
        return None
    used = np.unique(np.concatenate([np.asarray(f, int) for f in faces]))
    remap = np.full(len(p.v), -1, int)
    remap[used] = np.arange(len(used))
    uv = None if p.uv is None else np.concatenate([p.uv[starts[i]:starts[i] + sizes[i]] for i in idx])
    return G.Patch(p.v[used], [tuple(int(x) for x in remap[list(f)]) for f in faces], uv,
                   None if p.w is None else {b: np.asarray(w, float)[used] for b, w in p.w.items()},
                   p.mat if mat is None else mat, p.tag, None if p.m is None else {k: x[used] for k, x in p.m.items()})


def centres(p):
    return np.array([p.v[list(f)].mean(0) for f in p.f])


def check_of(h, v, ck, S):
    """The check's material (GROUND, BAND, CROSS, LINE) at cloth coordinates h (across) and v (down), metres."""
    rep = ck["size"] * S

    def band(x, share, at):
        return np.abs(((x / rep - at) % 1.0) - 0.5) < 0.5 * share
    bh, bv = band(h, ck["band"], 0.0), band(v, ck["band"], 0.0)
    lh, lv = band(h, ck["line"], 0.5), band(v, ck["line"], 0.5)
    out = np.full(len(h), GROUND, int)
    out[bh ^ bv] = BAND
    out[bh & bv] = CROSS
    out[lh | lv] = LINE                          # a windowpane: the line runs over ground and bands alike
    return out


def torso_hv(P, axis_y):
    """The check's flat projection on her body: each front and the back laid flat as a front camera sees them (x
    across, mirrored on the back), z down; the side seams where they meet."""
    front = P[:, 1] < axis_y
    return np.where(front, P[:, 0], -P[:, 0]), -P[:, 2]


def arm_hv(P, fit, side, ck, S):
    """Cloth coordinates on a sleeve: round the arm the check is measured on a fixed 0.05 x S radius, not the sleeve's
    own, so a repeat round it is not `check.size` (kept: the models made are cut with it); along the arm from the
    shoulder."""
    a, e = (np.asarray(fit.L[f"{n}.{side}"], float) for n in ("arm", "elbow"))
    ax = G.unit(e - a)
    d = P - a
    along = d @ ax
    rad = d - along[:, None] * ax
    ref = G.unit(np.cross(ax, [0.0, 0.0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0.0, 0.0]))
    th = np.arctan2(rad @ np.cross(ax, ref), rad @ ref)
    return th * 0.05 * S, along


def roll_rings(edge, axis, thick, width):
    """A rolled band over a sleeve's end ring `edge` (M, 3): out from the edge and back along -`axis` over `width`."""
    c = edge.mean(0)
    d = edge - c
    d -= (d @ axis)[:, None] * axis
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    prof = [(0.0, 0.0), (0.7, 0.06), (1.0, 0.25), (1.05, 0.5), (1.0, 0.75), (0.75, 0.94), (0.35, 1.0)]
    return np.array([edge + d * (s * thick) - axis * (t * width) for s, t in prof])


def sleeves(fit, sh, c, soup, rng, donors):
    """Both pushed-up sleeves and their rolled bands into `soup`. Returns info."""
    S = fit.S
    sc = GW.sleeve_cfg(c)
    arm_skin = fit.skin.where([n for n in fit.skin.weights if OF.is_arm(n)], 0.5, name="arm")
    start = SW.Surface(sh.verts, sh.tris, {"band": sh.fields["start"]})
    info = {}
    for side, pre in SW.SIDES:
        sr, sd, ss, H = SW.sleeve(fit, sc, side, arm_skin, start, rng, 64)
        arm_len = SW.arm_frames(fit, side, np.zeros(1))[4]
        k = int(np.clip(np.searchsorted(ss, c["end"] * arm_len), 4, len(ss)))
        sr, sd, ss = sr[:k], sd[:k], ss[:k]
        sl = c["sleeve"]
        amp = sl["fold_depth"] * S * G.smoothstep(np.clip(ss / (0.3 * arm_len), 0.0, 1.0))
        sr = sr + sd * (amp[:, None] * SW.waves(G.ring_theta(sr.shape[1]), int(sl["folds"]), rng, spread=2)[None, :])[
            ..., None]
        sr = fit.conform(sr, c["body"]["gap"] * S)
        soup.add(SW._patch(sr, SW._circ_u(sr, WR.TILE), SW._rib_v(sr), GROUND, f"sleeve_{side}", sr - sd * 0.02 * S,
                           fit, donors, f"{pre}腕"))
        axis = G.unit(sr[-1].mean(0) - sr[-4].mean(0))
        rr = roll_rings(sr[-1], axis, c["roll"]["thick"] * S, c["roll"]["width"] * S)
        rr = fit.conform(rr, c["body"]["gap"] * S)
        soup.add(SW._patch(rr, SW._circ_u(rr, WR.TILE), SW._rib_v(rr), GROUND, f"roll_{side}",
                           np.broadcast_to(sr[-1].mean(0), rr.shape), fit, donors, f"{pre}ひじ"))
        info[side] = {"rings": len(ss), "end": float(ss[-1]), "arm_len": float(arm_len)}
    return info


def hem_chains(fit, c, rig, find_body, statics, rings, patches):
    """The hem's chains (family `skirt`), an open ring from one front edge round her back to the other: `rings` are
    the open rings, column c of C at the share c / (C - 1) along them, the two fronts not tied across the opening.
    Their share of the patches' weights goes by angle round her, cloth in the opening's angle going to the edge's
    column. Returns info."""
    S, ch = fit.S, c["skirt"]
    C, R = max(int(ch["columns"]), 3), max(int(ch["rows"]), 1)
    names = bone_names(C, R, ch["prefix"])
    z_hip = 0.5 * (float(fit.L["leg.L"][2]) + float(fit.L["leg.R"][2]))
    z_free = z_hip + ch["from"] * S
    end = rings[-1]
    nodes = ORIG.hung_heights(z_free, float(end[:, 2].min()), R, ch["root"] * S)
    hold = z_free + GW.HOLD * S
    zs, M = rings[:, 0, 2], rings.shape[1]
    pts = np.zeros((C, R + 1, 3))
    for col in range(C):
        j = int(round(col * (M - 1) / (C - 1)))
        for r, z in enumerate(nodes):
            k = int(np.clip(np.searchsorted(-zs, -z), 1, len(zs) - 1))
            t = (zs[k - 1] - z) / max(zs[k - 1] - zs[k], 1e-9)
            pts[col, r] = rings[k - 1, j] + t * (rings[k, j] - rings[k - 1, j])
        pts[col, R] = end[j]
    body = find_body("下半身") if find_body else None
    rad = rig.ring(names, pts, "下半身", "skirt", ch["radius"] * S, statics, body.name if body is not None else None,
                   "Skirt", closed=False)
    axis_y = float(np.mean(rings[..., 1]))
    th_c = G.theta_of(pts[:, R], axis_y) % (2.0 * np.pi)       # the opening is round 0: the columns' angles are monotonic
    order = np.argsort(th_c)
    keep = float(ch["follow"])
    for p in patches:
        f = np.interp(G.theta_of(p.v, axis_y) % (2.0 * np.pi), th_c[order], np.arange(C, dtype=float)[order])
        share = ORIG.ring_weights(f * 2.0 * np.pi / C, p.v[:, 2], names, nodes, hold, {}, C)
        p.w = SW.with_chains(p.w, {b: (1.0 - keep) * w for b, w in share.items()})
    return {"chains": C, "rows": R, "radii": [float(rad.min()), float(rad.max())], "names": names}


def collar(fit, c, ring_n, neck_c, axis_y, half, donors, under):
    """The collar (module docstring: collar): a stand round the back of her neck and a fall turned over it, lying
    out on her shoulders, its ends two points lying open on her collarbones. A patch (material GROUND)."""
    S, cc = fit.S, c["collar"]
    mid = ring_n.mean(0)                                    # round the neckline's own middle (the gown's neck_c
    cy = float(mid[1])                                      # is its tilted plane's point, not its middle)
    base = open_rings(ring_n[None], cy, half)[0]
    N = len(base)
    up = np.array([0.0, 0.0, 1.0])
    d = base - mid
    d[:, 2] = 0.0
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    fr = np.clip(np.cos(G.theta_of(base, cy)), 0.0, 1.0)                      # 1 at her front, 0 at her back
    hs = (cc["stand"] * (1.0 - fr) + cc["stand_front"] * fr)[:, None] * S
    w = (cc["width"] + (cc["point"] - cc["width"]) * fr ** 2)[:, None] * S
    side = np.zeros_like(d)
    side[:, 0] = np.sign(base[:, 0])
    f2 = fr[:, None] ** 2                                   # the points open out across her collarbones and down
    out = d * (1.0 - f2) + f2 * (cc["spread"] * side + 0.35 * d - 0.8 * up)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    rows = [base + d * 0.002 * S,
            base + up * hs * 0.95 + d * 0.003 * S,
            base + up * hs + d * 0.008 * S,
            base + up * hs * 0.55 + out * (0.30 * w),
            base + out * (0.65 * w) - up * (0.06 * w),
            base + out * w - up * (0.14 * w)]
    sup = SM.surface(under.v, SH.triangulate(under.f))                       # the fall lies on the yoke
    grid = []
    for k, r in enumerate(rows):
        if k < 3:
            grid.append(fit.push_out(r, 0.002 * S))
        else:
            _, q, tri, bary = sup.closest(r)
            grid.append(q + sup.outward(tri, bary) * cc["lift"] * S)
    grid = np.array(grid)
    p = G.orient_outward(G.loft(grid, False, u=np.linspace(0.0, 1.0, N), v=np.linspace(0.0, 1.0, len(rows)),
                                mat=GROUND, tag="collar"),
                         np.broadcast_to(mid, grid.shape).reshape(-1, 3))
    p.w = fit.weights_for(p.v, donors, default="上半身2", faces=p.f, smooth=2)
    return p


def opening(P, axis_y, half):
    """A field that is negative inside the front opening (in front of the axis, |x| under `half(z)`), cut along 0."""
    return np.abs(P[:, 0]) - half(P[:, 2]) + 10.0 * np.maximum(P[:, 1] - axis_y, 0.0)


def open_rings(rings, axis_y, half):
    """The body's closed rings (K, M, 3) resampled as open ones (K, M, 3) from one edge of the opening round her back
    to the other, the edges exactly on |x| = half(z) in front of the axis."""
    K, M = rings.shape[:2]
    out = np.empty_like(rings)
    for k in range(K):
        R = rings[k]
        f = opening(R, axis_y, half)
        j0 = int(np.argmin(np.where(R[:, 1] < axis_y, np.abs(R[:, 0]), np.inf)))      # the front middle
        R, f = np.roll(R, -j0, 0), np.roll(f, -j0)                                     # front middle first
        R, f = np.concatenate([R, R[:1]]), np.concatenate([f, f[:1]])
        a = int(np.argmax(f > 0.0))                                                    # first point out of it
        b = len(f) - 1 - int(np.argmax(f[::-1] > 0.0))                                 # last point out of it
        ta = (a - 1) + f[a - 1] / (f[a - 1] - f[a]) if a > 0 else 0.0
        tb = b + f[b] / (f[b] - f[b + 1]) if b < len(f) - 1 else float(len(f) - 1)
        t = np.linspace(ta, tb, M)
        i = np.clip(np.floor(t).astype(int), 0, len(R) - 2)
        out[k] = R[i] + (t - i)[:, None] * (R[i + 1] - R[i])
    return out


def yoke(fit, sh, c, z_seam, axis_y, v_of, half):
    """gown.yoke, overlapping the sleeves' tops (`arm`), its front cut open along the opening's edges, its shell
    subdivided `subdivide` times."""
    S, yc = fit.S, c["yoke"]
    V = sh.verts
    cut = SH.Shell(V, sh.tris, sh.normals, sh.bones, sh.W,
                   {"below": sh.fields["below"], "seam": V[:, 2] - z_seam, "arm": yc["arm"] - sh.fields["arm"],
                    "open": opening(V, axis_y, half)})
    for k in ("below", "seam", "arm", "open"):
        cut = cut.clip(cut.fields[k])
    for _ in range(int(yc["subdivide"])):
        cut = cut.subdivide()
    ease = yc["ease"] * S
    P = cut.offset(ease, relax=int(yc["relax"]), fit=fit, gap=0.6 * ease)
    u = SH.azimuth(cut.verts, (0.0, axis_y))
    return cut.patch(P, u, v_of(cut.verts[:, 2]), mat=GROUND, tag="yoke", rims=cut.loops(), rim_depth=0.9 * ease)


def tee(fit, sh, c, z_hip):
    """The tee's patch: her skin from the neckline down to `hem` above the hip joints and out along each arm to
    `sleeve` of its length, `off` off it."""
    S, L, tc = fit.S, fit.L, c["tee"]
    V, share = sh.verts, sh.fields["arm"]
    reach = 0.5 * (SH.limb_length(L, "L") + SH.limb_length(L, "R")) * tc["sleeve"]
    along = SH.both_sides(V, L)
    low = (1.0 - share) * (V[:, 2] - (z_hip + tc["hem"] * S)) + share * (reach - along)
    cut = SH.Shell(V, sh.tris, sh.normals, sh.bones, sh.W, {
        "below": sh.fields["below"] - 0.006 * S, "low": low, "leg": 0.5 - sh.share(SH.LEG),
        "u": SH.azimuth(V), "v": -V[:, 2] / WR.TILE})
    for k in ("below", "low", "leg"):
        cut = cut.clip(cut.fields[k])
    P = cut.offset(tc["off"] * S, relax=int(tc["relax"]), fit=fit, gap=0.6 * tc["off"] * S)
    return cut.patch(P, cut.fields["u"], cut.fields["v"], mat=0, tag="tee", rims=cut.loops(),
                     rim_depth=0.8 * tc["off"] * S)


def materials(ctx, c, col):
    mats = []
    for name, en, key in ((MAT_GROUND, "shirt_ground", "ground"), (MAT_BAND, "shirt_band", "band"),
                          (MAT_CROSS, "shirt_cross", "cross"), (MAT_LINE, "shirt_line", "line"),
                          (MAT_TEE, "tee", "tee")):
        m = WR.material(ctx, name, en, col[key], None, shadow=GW.shadow_of(col, key), edge_size=0.6)
        m.toon = ctx.save_png(f"{en}_toon", toon_ramp(shadow=GW.shadow_of(col, key), edge=c["toon"]["edge"],
                                                      soft=c["toon"]["soft"]))
        m.edge_color = GW.ink(col[f"{key}_shadow"])
        mats.append(m)
    for name, m in zip(MAT_COLLAR, mats[:4]):
        mats.append(dataclasses.replace(m, name=name, name_en=f"collar_{m.name_en[6:]}"))
    return mats


@builder("shirt", needs=("body",))
def build(ctx):
    c = SP.merge(DEFAULTS, ctx.cfg)
    check(c, ctx.get("model.parts", []))
    fit = OU.make_fit(ctx)
    col = WR.colours(ctx, "shirt", COLORS)
    S, L = fit.S, fit.L
    rng = np.random.default_rng(int(c["seed"]))
    body_part = ctx.need("body")
    statics = [rb for rb in body_part.bodies if rb.mode == "static"]
    sh = GW.weld_shell(SH.Shell.from_part(body_part))
    ring_n, neck_c, neck_n = GW.neckline(fit, c)
    sh.fields["below"] = -(sh.verts - neck_c) @ neck_n
    sh.fields["arm"] = sh.share(SH.ARM)
    sh.fields["start"] = GW.start_depth(fit, sh, c["sleeve"]["start"])
    trunk = [b for b in fit.skin.weights if not (OF.is_arm(b) or OF.is_leg(b) or OF.is_head(b))]
    donors = [b for b in fit.skin.weights if not any(b[1:].startswith(t) for t in OF.HAND_STEMS)]
    z_hip = 0.5 * (float(L["leg.L"][2]) + float(L["leg.R"][2]))
    z_hem = z_hip - c["length"] * S
    z_bust = float(L["bust_front"][2]) if L.has("bust_front") else float(L["upper_body2"][2]) + 0.06 * S
    z_seam = z_bust + c["yoke"]["seam"] * S
    z_top = float(ring_n[:, 2].max())
    core = fit.core.verts[np.unique(fit.core.tris)]
    hips = core[np.abs(core[:, 2] - z_hip) < 0.03 * S]
    axis_y = float(0.5 * (hips[:, 1].min() + hips[:, 1].max())) if len(hips) else 0.0

    def v_of(z):
        return GW.pic_v(z, z_hem, z_top)
    oc = c["open"]

    def half(z):
        if not oc["enabled"]:
            return np.full(np.shape(z), -1.0)
        t = np.clip((z_top - np.asarray(z, float)) / max(z_top - z_hem, 1e-6), 0.0, 1.0)
        return (oc["neck"] + (oc["hem"] - oc["neck"]) * t) * S
    stage = G.Soup("shirt", [MAT_GROUND])
    rig = ORIG.Rig()
    info = {}
    stage.add(yoke(fit, sh, c, z_seam, axis_y, v_of, half))
    folds = GW.fold_field(c, rng, z_seam, z_hip, z_hem, S)
    rings, dirs, zs = GW.body_rings(fit, c, axis_y, z_seam + 0.010 * S, z_seam, z_hem, folds)
    rings = fit.conform(rings, c["body"]["gap"] * S)
    closed = rings
    if c["open"]["enabled"]:
        rings = open_rings(closed, axis_y, half)
        body_patch = G.orient_outward(G.loft(rings, False, u=np.linspace(0.0, 1.0, rings.shape[1]), v=v_of(zs),
                                             mat=GROUND, tag="body"),
                                      np.concatenate([np.zeros((rings.shape[0] * rings.shape[1], 1)),
                                                      np.full((rings.shape[0] * rings.shape[1], 1), axis_y),
                                                      rings[..., 2].reshape(-1, 1)], 1))
    else:
        body_patch, _ = GW.gown_body(fit, c, rings, dirs, zs, axis_y, v_of)
    body_patch.w = fit.weights_for(body_patch.v, trunk, default="下半身", faces=body_patch.f, smooth=2)
    if c["skirt"]["enabled"] and oc["enabled"]:
        info["hem"] = hem_chains(fit, c, rig, ctx.find_body, statics, rings, [body_patch])
    elif c["skirt"]["enabled"]:
        info["hem"] = GW.skirt_chains(fit, c, rig, ctx.find_body, statics, closed, [closed[-1]], axis_y,
                                      [body_patch], prefix=c["skirt"]["prefix"])
    stage.add(body_patch)
    info["sleeves"] = sleeves(fit, sh, c, stage, rng, donors)
    if c["collar"]["enabled"] and oc["enabled"]:
        stage.add(collar(fit, c, ring_n, neck_c, axis_y, half,
                         [b for b in donors if not OF.is_arm(b)], stage.patches[0]))
    bones = SW.joint_helpers(fit, stage, GW.sleeve_cfg(c), {b.name: b.parent for b in body_part.bones})
    # ---- the open front, and the check as materials
    ck = c["check"]
    soup = G.Soup("shirt", [MAT_GROUND, MAT_BAND, MAT_CROSS, MAT_LINE, *MAT_COLLAR])
    for p in stage.patches:
        ctr = centres(p)
        keep = np.ones(len(ctr), bool)
        if p.tag.startswith(("sleeve_", "roll_")):
            h, v = arm_hv(ctr, fit, p.tag[-1], ck, S)
        else:
            h, v = torso_hv(ctr, axis_y)
            if p.tag == "collar":                # cut from the cloth half a repeat over: it stands apart from the fronts
                h, v = h + 0.5 * ck["size"] * S, v + 0.5 * ck["size"] * S
        cls = check_of(h, v, ck, S) if ck["enabled"] else np.zeros(len(ctr), int)
        for m in (GROUND, BAND, CROSS, LINE):
            q = subset(p, keep & (cls == m), mat=m + 4 * (p.tag == "collar"))
            if q is not None:
                soup.add(q)
    meshes = [GW.tidy(soup.mesh())]
    if c["tee"]["enabled"]:
        under = G.Soup("shirt_tee", [MAT_TEE])
        under.add(tee(fit, sh, c, z_hip))
        meshes.append(GW.tidy(under.mesh()))
    mats = materials(ctx, c, col)
    for gap, bone, which in GW.overlaps(rig, statics):
        ctx.log(f"WARNING shirt chain {bone} is {-gap * 1000:.0f} mm inside {which} at rest ([shirt.skirt])")
    info.update(z_hem=z_hem, z_seam=z_seam, z_top=z_top, axis_y=axis_y)
    ctx.log(f"shirt from {z_top:.3f} m (neckline) to its hem at {z_hem:.3f} m, open {oc['neck'] * S * 2000:.0f} to "
            f"{oc['hem'] * S * 2000:.0f} mm, sleeves to {info['sleeves']['L']['end']:.3f} of "
            f"{info['sleeves']['L']['arm_len']:.3f} m, {info.get('hem', {}).get('chains', 0)} chains round the hem")
    used = {name for m in meshes for name in m.mats}
    return Part("shirt", meshes=meshes, materials=[m for m in mats if m.name in used], bones=bones + rig.bones,
                bodies=rig.bodies, joints=rig.joints, info=info)
