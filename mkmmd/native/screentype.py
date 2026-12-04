"""Screen type natively: a kinetic word's screen record (bake_lit.py SCREEN) computed from its keys, not fitted.

A screen word is a kinetic text (`mkmmd/blender/scn_ext_type.py` `_tree_kinetic`): its letters are filled once and
every keyed channel moves RIGID pieces. Each island of the drawn mesh (a letter or a piece of one, a letter's copy on the
weight ring, its outline, the backing strip) is a fixed shape placed by a map per frame; the bake holds a word as
exactly that (`mkmmd/core/fitgeo.py`: prototypes, per island a 4x4 map per frame, one value per island of the attributes
the materials read), and Blender's bake FITS those maps from every frame's evaluated vertices. Here they are COMPUTED
from the channels, in the tree's order, on the word's REST mesh (the part's capture, mkmmd/blender/screentype_capture.py:
the word evaluated with every Value node neutral and drawn as the bake draws it, in the world):

  letters   tracking (String to Curves' Character Spacing: letter l's x moves by (s - s0) x its slope, measured per
            letter: em / 2 per letter from the aligned middle), then the wobble (a turn by -amp cos(th) tilt about the
            letter's middle, a rise amp amount em sin(th), a sway amp amount em sway cos(th), th = 2 pi (phase - l / wave))
  copies    the weight ring: copy c moved by Weight em (cos, sin) of its ring point (the centre copy stays)
  motion    about the pivot: scale (Pop SquashX, Pop SquashY, Pop) and turn (Rot degrees), the tilt seen in perspective
            (Yaw, Pitch, from persp em: a projective map keeping the depth), then the shift (Dx em + DxPanel panel width,
            Dy em + DyPanel panel height)
  orbit     a turn by Orbit degrees about the ring's centre
  world     the object's matrix (the rest mesh is in the world: the map is W F W^-1), glTF axes (x, z the plane, y depth)
  Show      the frame is hidden when Show <= 0.5 (the Switch); `mk_alpha` = Opacity on every island, `mk_tint` = Tint on
            the letters and their outlines (0 on the strip)

The tree's own clamp of the perspective (a point nearer than a tenth of the viewing distance) is not modelled: a tilt
beyond 84 degrees. Refused by name (ScreenTypeError; `refuses` from the text's tables alone, before any build):
Drip (a per-letter Random Value: Blender's numbers), an orbit that tracks an object, a keyed Weight with an outline (the
outline's reach moves: not rigid), bend with tracking, wobble or weight (bent letters moving apart are no longer one
shape), an outline on a wobbling word (Blender's outline welds change as the letters turn), Reveal (the typewriter:
not proven natively), and at bake time a world matrix that mixes the depth into the plane or moves.

    records, left_out = words(sc, objects, parts, frame0, n, put)   # the assembler's one call (see `words`)
    rec, stats = word_record(cap, P, ch, n, window, put)     # one word's `by_frame` record and what it holds
        cap     the capture's arrays (kinetic.npz)
        P       the word's constants (make_text's mk_kinetic `constants`; `world`: the object's matrix_world)
        ch      {Value node name: (n,) values on the bake's frames} (keyed or the node's default)
        window  (k0, k1): the bake frames of mk_show
        put     put(array, dtype) -> BYTE offset in lit.bin (bake_lit's `_Blob.put`)
    F, alpha, tint, shown = frame_maps(P, layout, ch, n)       # the maps alone (rest world glTF -> world glTF)
"""
import numpy as np

from ..core import fitgeo as FG

AXES3 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
WEIGHT_COPIES = 12
F32 = np.float32


class ScreenTypeError(ValueError):
    pass


def _f(x):
    return np.asarray(x, F32)


def _eye(n):
    return np.broadcast_to(np.eye(4), (n, 4, 4)).copy()


def _translate(x, y, z):
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    T = np.broadcast_to(np.eye(4), x.shape + (4, 4)).copy()
    T[..., 0, 3], T[..., 1, 3], T[..., 2, 3] = x, y, z
    return T


def _turn_z(a):
    a = np.asarray(a, float)
    T = np.broadcast_to(np.eye(4), a.shape + (4, 4)).copy()
    c, s = np.cos(a), np.sin(a)
    T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1] = c, -s, s, c
    return T


def _scale(x, y, z):
    x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
    T = np.broadcast_to(np.eye(4), x.shape + (4, 4)).copy()
    T[..., 0, 0], T[..., 1, 1], T[..., 2, 2] = x, y, z
    return T


def _channel(ch, name, n, rest):
    v = ch.get(name)
    return np.full(n, F32(rest), F32) if v is None else _f(v).reshape(n)


def _tilt(yaw, pitch, dist):
    """The tilt seen in perspective (scn_ext_type._tilted) in the decoder's form, Blender axes: rows x, y the turned
    point times dist, row z the point's own z (affine), row w (-turned z, dist): x' = x / w, y' = y / w, z' = z."""
    rx, ry = np.radians(-pitch.astype(float)), np.radians(yaw.astype(float))
    n = rx.size
    cx, sx, cy, sy = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
    R = np.zeros((n, 3, 3))              # Euler XYZ with z = 0: Ry Rx
    R[:, 0] = np.stack([cy, sy * sx, sy * cx], 1)
    R[:, 1] = np.stack([np.zeros(n), cx, -sx], 1)
    R[:, 2] = np.stack([-sy, cy * sx, cy * cx], 1)
    T = np.zeros((n, 4, 4))
    T[:, 0, :3], T[:, 1, :3] = dist * R[:, 0], dist * R[:, 1]
    T[:, 2, 2] = 1.0
    T[:, 3, :3], T[:, 3, 3] = -R[:, 2], dist
    return T


def _post(A, N):
    """The decoder-form map of an affine A (Blender axes, the depth z kept apart from the plane) after the decoder-form
    map N (x and y divided by w, z affine)."""
    M = np.empty(np.broadcast_shapes(A.shape, N.shape))
    for r in (0, 1):
        M[..., r, :] = (A[..., r, 0, None] * N[..., 0, :] + A[..., r, 1, None] * N[..., 1, :]
                        + A[..., r, 3, None] * N[..., 3, :])
    M[..., 2, :] = A[..., 2, 2, None] * N[..., 2, :]
    M[..., 2, 3] += A[..., 2, 3]
    M[..., 3, :] = N[..., 3, :]
    return M


def _varies(v):
    return v is not None and np.ptp(np.asarray(v)) > 0.0


def refuses(kin, outline=False, reveal=False):
    """Why a kinetic word cannot be baked natively, from its tables alone (`kin`: mkmmd.core.typefx.kinetic_spec of
    the text, `outline`: it has an outline, `reveal`: the typewriter), or None. `mk build` asks this before building,
    so such a word goes to Blender with this line."""
    if kin.get("drip"):
        return "screen type: Drip (a per-letter Random Value) is not native"
    if (kin.get("orbit") or {}).get("track"):
        return "screen type: an orbit that tracks an object is not native"
    if outline and "weight" in kin:
        return "screen type: a keyed Weight with an outline (the outline's reach moves) is not native"
    if outline and kin.get("wobble"):
        return "screen type: an outline on a wobbling word (Blender's outline welds change as letters turn) is not native"
    if kin.get("bend") and (kin.get("wobble") or "weight" in kin or "tracking" in kin):
        return "screen type: bend with tracking, wobble or weight (bent letters moving apart) is not native"
    if reveal:
        return "screen type: Reveal (the typewriter) is not native"
    return None


def check(P, ch):
    """The refusals of the module docstring on a word's constants (make_text's mk_kinetic) and channels, by name."""
    kin = {"drip": P.get("drip") or "Drip" in ch, "orbit": P.get("orbit"), "wobble": P.get("wobble"),
           "bend": P.get("bend")}
    kin.update({k: True for k, c in (("weight", "Weight"), ("tracking", "Tracking")) if _varies(ch.get(c))})
    why = refuses(kin, outline=bool(P.get("outline")), reveal="Reveal" in ch)
    if why:
        raise ScreenTypeError(why)
    W = np.asarray(P.get("world", np.eye(4)), float)
    if np.any(W[2, :2] != 0.0) or np.any(W[:2, 2] != 0.0) or np.any(W[3] != (0.0, 0.0, 0.0, 1.0)):
        raise ScreenTypeError("screen type: a world matrix that mixes the depth into the plane")


def frame_maps(P, layout, ch, n):
    """(F (n, I, 4, 4) float64: the rest mesh's world glTF coordinates -> the world on each frame, in the decoder's map
    form; alpha (n, I) f32; tint (n, I) f32; shown (n,) bool (the Show switch)).
    `layout`: per island `letter` (-1: the strip), `copy` (-1: none or the ring's centre); per letter `slope` and
    `pivot` (x, y in the tree's own frame, before the placement (tx, ty))."""
    check(P, ch)
    em = F32(P["em"])
    letter = np.asarray(layout["letter"], np.int64)
    copy = np.asarray(layout["copy"], np.int64)
    I = len(letter)
    # ---- the motion about the pivot (Blender axes, the placed frame), per frame
    pop = _channel(ch, "Pop", n, 1.0)
    sx = pop * _channel(ch, "SquashX", n, 1.0) if "SquashX" in ch else pop
    sy = pop * _channel(ch, "SquashY", n, 1.0) if "SquashY" in ch else pop
    rot = np.radians(_channel(ch, "Rot", n, 0.0)).astype(F32)
    px, py = (F32(v) for v in P["pivot"])
    pw, ph = (F32(v) for v in (P.get("panel") or (0.0, 0.0)))
    shx, shy = np.full(n, px, F32), np.full(n, py, F32)
    for name, k, out in (("Dx", em, shx), ("DxPanel", pw, shx), ("Dy", em, shy), ("DyPanel", ph, shy)):
        if name in ch:
            out += _channel(ch, name, n, 0.0) * k
    pre = _turn_z(rot) @ _scale(sx, sy, pop) @ _translate(-px, -py, 0.0)            # (n, 4, 4)
    tilt = _tilt(_channel(ch, "Yaw", n, 0.0), _channel(ch, "Pitch", n, 0.0), float(F32(P["persp"]))) \
        if ("Yaw" in ch or "Pitch" in ch) else _eye(n)
    post = _translate(shx, shy, 0.0)
    if P.get("orbit") and "Orbit" in ch:
        cx, cy = P["orbit"]["center"]
        post = (_translate(cx, cy, 0.0) @ _turn_z(np.radians(_channel(ch, "Orbit", n, 0.0)).astype(F32))
                @ _translate(-cx, -cy, 0.0)) @ post
    W = np.asarray(P.get("world", np.eye(4)), float)
    post = W @ post
    # ---- per island before the motion: letters (tracking, wobble), copies (weight)
    own = np.broadcast_to(np.eye(4), (n, I, 4, 4)).copy()
    moved = letter >= 0
    if moved.any() and ("Tracking" in ch or P.get("wobble")):
        L = int(letter.max()) + 1
        dxl = np.zeros((n, L))
        if "Tracking" in ch:
            slope = np.asarray(layout["slope"], float)[:L]
            dxl = (_channel(ch, "Tracking", n, P["s0"]).astype(float) - float(P["s0"]))[:, None] * slope[None]
        A = _translate(dxl, 0.0, 0.0)
        w = P.get("wobble")
        if w:
            amp = _channel(ch, "WobAmp", n, 0.0)[:, None]
            phase = _channel(ch, "WobPhase", n, 0.0)[:, None]
            th = ((phase - np.arange(L, dtype=F32)[None] / F32(w["wave"])) * F32(2.0 * np.pi)).astype(F32)
            s, c = np.sin(th), np.cos(th)
            lift = amp * F32(float(w["amount"]) * em)
            rz = (amp * c) * F32(-np.radians(float(w["tilt"])))
            piv = np.asarray(layout["pivot"], float)[:L]
            cxl = piv[None, :, 0] + float(P["tx"]) + dxl
            cyl = np.broadcast_to(piv[None, :, 1] + float(P["ty"]), dxl.shape)
            A = (_translate(cxl + lift * c * F32(w["sway"]), cyl + lift * s, 0.0) @ _turn_z(rz)
                 @ _translate(-cxl, -cyl, 0.0)) @ A
        own[:, moved] = A[:, letter[moved]]
    ring = (copy >= 0) & (copy < WEIGHT_COPIES)
    if ring.any() and "Weight" in ch:
        r = _channel(ch, "Weight", n, 0.0) * em
        ang = np.arange(WEIGHT_COPIES) * (2.0 * np.pi / WEIGHT_COPIES)
        unit = np.c_[np.cos(ang), np.sin(ang)].astype(F32)
        off = r[:, None, None].astype(float) * unit[copy[ring]][None]
        own[:, ring] = _translate(off[..., 0], off[..., 1], 0.0) @ own[:, ring]
    N = tilt[:, None] @ (pre[:, None] @ own)
    S = np.eye(4)
    S[:3, :3] = AXES3
    Wr = np.asarray(P.get("rest_world", W), float)                 # the world the rest mesh was captured in
    F = S @ _post(post[:, None], N) @ (np.linalg.inv(Wr) @ S.T)
    # ---- the attributes and what shows
    alpha = np.repeat(_channel(ch, "Opacity", n, 1.0)[:, None], I, 1)
    tint = np.where(moved[None], _channel(ch, "Tint", n, 0.0)[:, None], F32(0.0)).astype(F32)
    shown = _channel(ch, "Show", n, 1.0) > F32(0.5)
    return F, alpha, tint, shown


# ================================================================================================= the record
def segment(cap):
    """The rest mesh's fitgeo.Segment (prototypes and base maps) and per island (letter, copy)."""
    attrs = {k: cap[k] for k in cap if k.startswith(("attr:", "uv:", "color:", "generated"))}
    seg = FG.Segment(cap["P"], cap["N"], attrs, cap["tris"], [list(map(int, s)) for s in cap["slots"]], cap["src"])
    L = seg.layout
    li = np.asarray(cap["li"], np.int64)[L.src]
    cp = np.asarray(cap["cp"], np.int64)[L.src]
    letter = np.maximum.reduceat(li, L.v0[:-1]) - 1
    copy = np.maximum.reduceat(cp, L.v0[:-1]) - 1
    return seg, {"letter": letter, "copy": np.where(copy >= WEIGHT_COPIES, -1, copy),
                 "slope": cap.get("letter_slope"), "pivot": cap.get("letter_pivot")}


def encode(seg, F, values, shown, put):
    """The word's `by_frame` record (fitgeo.Word.record's layout): one geometry (the segment's tables), each shown
    frame a pose of a map per island (F[k] after the island's base map, as float32) with its island values (`values`
    {key: (n, I[, comp])}); a frame equal to the last stored shares its pose."""
    n = len(F)
    M = (F @ np.asarray(seg.base.maps, float)[None]).astype("<f4")
    vals = [np.asarray(values[k], "<f4").reshape(n, len(seg.proto), -1) for k in seg.island_keys]
    frames = np.full(n, -1, np.int64)
    poses = np.full(n, -1, np.int64)
    geoms, last = [], None
    head = np.array([FG.ISLANDS, 1, 0, 0], "<u4").tobytes()
    for k in np.flatnonzero(shown):
        if not geoms:
            geoms.append(seg.write(put))
        block = head + M[k].tobytes() + b"".join(v[k].tobytes() for v in vals)
        if last is None or last[0] != block:
            last = (block, put(np.frombuffer(block, np.uint8), "u8"))
        frames[k], poses[k] = 0, last[1]
    return {"geoms": geoms, "frames": [int(f) for f in frames], "poses": [int(p) for p in poses]}


def island_values(keys, alpha, tint, base_vals):
    """The island attributes the materials read, per frame: mk_alpha and mk_tint computed, any other its rest value."""
    out = {}
    n = len(alpha)
    for key in keys:
        name = key.split(":", 1)[-1]
        if name == "mk_alpha":
            out[key] = alpha
        elif name == "mk_tint":
            out[key] = tint
        else:
            out[key] = np.broadcast_to(np.asarray(base_vals[key], F32)[None], (n,) + np.shape(base_vals[key]))
    return out


def word_record(cap, P, ch, n, window, put):
    """(the word's `by_frame` record, stats): the module docstring."""
    seg, layout = segment(cap)
    P = dict(P, s0=float(cap.get("s0", 0.0)), rest_world=cap.get("world", P.get("world", np.eye(4))))
    F, alpha, tint, shown = frame_maps(P, layout, ch, n)
    win = np.zeros(n, bool)
    win[max(int(window[0]), 0):min(int(window[1]), n)] = True
    shown &= win
    vals = island_values(seg.island_keys, alpha, tint, seg.base_vals)
    rec = encode(seg, F, vals, shown, put)
    return rec, {"frames": int(shown.sum()), "islands": int(seg.layout.count), "geoms": len(rec["geoms"])}


# ================================================================================================= the assembler's call
CAPTURE = "mkmmd.blender.screentype_capture:capture"


def captures(parts):
    """{scene object name: (kinetic.npz path, mk_kinetic args with scene names)} of the parts' screen-type captures;
    `parts` [(part folder, its merge mapping {"objects": {...}, "materials": {...}, "node_groups": {...}})]."""
    import json
    from pathlib import Path
    out = {}
    for folder, mapping in parts:
        meta = json.loads((Path(folder) / "part.json").read_text(encoding="utf-8"))
        for c in meta.get("captures") or []:
            if c["function"] != CAPTURE:
                continue
            a = dict(c["args"])
            ren = {k: (mapping or {}).get(k, {}) for k in ("objects", "materials", "node_groups")}
            a["object"] = ren["objects"].get(a["object"], a["object"])
            a["tree"] = ren["node_groups"].get(a["tree"], a["tree"])
            a["materials"] = ren["materials"]
            out[a["object"]] = (Path(folder) / c["folder"] / "kinetic.npz", a)
    return out


def words(sc, S, parts, frame0, n, put):
    """The screen-type words of the scene, natively: (records, left_out).

    sc      the evaluator (`mkmmd.native.rig.open(scene_dir)`)
    S       the assembler's scene file reader (objects by name with `custom`; `anim_paths(owner)`)
    parts   [(part folder, merge mapping)] in the build's order (their screentype captures)
    frame0, n, put: the bake's first Blender frame, its frame count, and lit.bin's put(array, dtype) -> BYTE offset

    Per object with `mk_screen` (in the scene's order of `S.objects`): its capture, its constants with the object's
    matrix_world from the evaluator, every Value node of its tree on the bake's frames (the evaluator's value of a keyed
    one, else the node's default), its `mk_show` window; `records` [{name, by_frame (fitgeo.Word.record's layout),
    materials (per material slot, scene names), show, aspect, knockout, negative, stats}] for bake_lit's SCREEN mesh
    record, `left_out` [{name, why, aspect, show}] (no capture, a refusal)."""
    caps = captures(parts)
    frames = frame0 + np.arange(n, dtype=np.float64)
    todo, left = [], []
    for name, o in S.objects.items():
        cu = o.get("custom") or {}
        if "mk_screen" not in cu:
            continue
        show = [int(v) for v in cu["mk_show"]] if cu.get("mk_show") else None
        head = {"name": name, "aspect": cu.get("mk_aspect"), "show": show}
        if name not in caps:
            left.append(dict(head, why="screen type: its text part has no screentype capture"))
            continue
        todo.append((head, cu, *caps[name]))
    if not todo:
        return [], left
    slots, owners = [], []
    for head, cu, path, a in todo:
        keyed = S.anim_paths(("node_groups", a["tree"], None))
        for node in a["defaults"]:
            p = f'nodes["{node}"].outputs[0].default_value'
            if p in keyed:
                owners.append((head["name"], node))
                slots.append(("node_groups", a["tree"], p, 0))
    got = sc.sampler(objects=[h["name"] for h, *_ in todo], slots=slots).sample(frames)
    col = {key: i for i, key in enumerate(owners)}
    records = []
    for j, (head, cu, path, a) in enumerate(todo):
        W = got["objects"][:, j]
        k0, k1 = (head["show"][0] - frame0, head["show"][1] - frame0) if head["show"] else (0, n)
        win = slice(max(k0, 0), max(min(k1, n), 0))
        if win.stop > win.start and np.ptp(W[win], axis=0).max() > 0.0:
            left.append(dict(head, why="screen type: its object moves (a world matrix per frame) is not native"))
            continue
        ch = {}
        for node, v in a["defaults"].items():
            i = col.get((head["name"], node))
            ch[node] = np.full(n, v, F32) if i is None else got["slots"][:, i].astype(F32)
        z = np.load(path)
        cap = {k: z[k] for k in z.files}
        try:
            rec, stats = word_record(cap, dict(a["constants"], world=W[win.start if win.stop > win.start else 0]),
                                     ch, n, (k0, k1), put)
        except ScreenTypeError as e:
            left.append(dict(head, why=str(e)))
            continue
        mats = [a["materials"].get(m, m) if m else None for m in (str(x) for x in cap["mats"])]
        records.append(dict(head, by_frame=rec, materials=mats, stats=stats,
                            knockout="mk_knockout" in cu, negative="mk_negative" in cu))
    return records, left
