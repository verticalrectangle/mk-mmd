"""A clip laid on a flat object of the scene (docs/design.md: Frame effects: key, sky; `on`), bpy-free: a key's clip or
a sky's clips drawn in true perspective on the object (a backdrop card, a screen's glass, a page), whatever the shot's
camera does, by mkr-post alone (mkmmd.gpufx.sky.layer through `quad`).

    on      "<object>" or {object, turn}: the scene object (its name as the built scene has it) the clip lies on. Its
            bounding box's thinnest side is its thickness: the clip fills the face across the other two, at the middle
            of that thickness, corner to corner. The clip's top is the face's side toward the world's up (a face
            lying flat: its side away from the camera) and it is seen from the camera's side of the face (never
            mirrored). `turn`: quarter turns clockwise of the clip on the face (0, 90, 180, 270; default 0).

The planner projects the box's eight corners and a point a metre above its first through the camera of the shot in the
cut on every frame (point layers x<i>q0 .. x<i>q8, `mk build --bake` after adding one), and works each frame's map out
from them (`homography`): a pixel whose ray meets the face's plane behind the camera is not on it, so corners behind
the lens and off the frame need nothing of their own. The key's own mask still cuts it out (what stands in front of
the object stays in front)."""
import math

CORNERS = 8                                  # the bounding box's corners, Blender's bound_box order:
BOX = {(0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 1): 2, (0, 1, 0): 3,     # (x, y, z) sides (0 low, 1 high) -> its index
       (1, 0, 0): 4, (1, 0, 1): 5, (1, 1, 1): 6, (1, 1, 0): 7}
TURNS = (0, 90, 180, 270)


def _fx():
    from . import framefx
    return framefx


def normalize(v, what):
    """`on`: None, or {object, turn}."""
    FX = _fx()
    if v is None:
        return None
    spec = {"object": v} if isinstance(v, str) else v
    if not isinstance(spec, dict) or not isinstance(spec.get("object"), str) or not spec["object"]:
        raise FX.FxError(f"{what}: on = {v!r}: the name of the scene object the clip lies on, or {{object, turn}}")
    extra = sorted(set(spec) - {"object", "turn"})
    if extra:
        raise FX.FxError(f"{what}: on: unknown keys {extra} (known: object, turn)")
    turn = spec.get("turn", 0)
    if isinstance(turn, bool) or turn not in TURNS:
        raise FX.FxError(f"{what}: on turn = {turn!r}: quarter turns clockwise, one of {', '.join(map(str, TURNS))}")
    if any(c in spec["object"] for c in "'\\"):
        raise FX.FxError(f"{what}: on = {spec['object']!r}: an object name without quotes or backslashes")
    return {"object": spec["object"], "turn": int(turn)}


def keys(fx):
    """The point layer keys of its box's corners and of the point above the first."""
    return [f"x{fx['index']}q{k}" for k in range(CORNERS + 1)]


def points(fx):
    """[(key, expression)]: the bounding box's corners through the object's world matrix, and the first a metre up."""
    if fx.get("on") is None:
        return []
    return list(zip(keys(fx), box_points(fx["on"]["object"])))


def box_points(name):
    """The expressions of object `name`'s bounding box corners in the world and of the first a metre up."""
    corner = [f"(lambda o: o.matrix_world @ Vector(o.bound_box[{k}]))(bpy.data.objects['{name}'])"
              for k in range(CORNERS)]
    return corner + [corner[0] + " + Vector((0.0, 0.0, 1.0))"]


# ================================================================================================= the map
def _sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _unit(a):
    n = math.sqrt(_dot(a, a))
    return [x / n for x in a] if n > 0 else [0.0, 0.0, 0.0]


def _mid(a, b):
    return [(x + y) / 2 for x, y in zip(a, b)]


def _inverse3(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None
    return [[(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
            [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
            [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det]]


def homography(pts, size, clip_size, turn=0):
    """The 3 x 3 (row-major, 9 floats) taking a frame pixel's centre (x + 0.5, y + 0.5, 1) to the clip's (u, v, 1) in
    its pixels, up to a scale positive where the face is in front of the camera; None when the whole face is behind
    the camera or seen edge on. `pts`: the nine point layers ((fx, fy) frame fractions from the top left, depth along
    the view axis, frame heights per metre at that depth), the box's corners in Blender's bound_box order then the
    first's point a metre up; `size` the frame's (w, h), `clip_size` the clip's."""
    w, h = size
    if any(not all(math.isfinite(v) for v in (p[0][0], p[0][1], p[1])) for p in pts):
        return None
    hom = [[p[0][0] * w * p[1], p[0][1] * h * p[1], p[1]] for p in pts]   # (x z, y z, z): linear in the world
    ahead = [p for p in pts[:CORNERS] if p[1] > 0 and p[2] > 0 and math.isfinite(p[2])]
    if not ahead:
        return None
    best = max(ahead, key=lambda p: p[1])
    focal = best[2] * h * best[1]                                         # px: frame heights per metre x depth
    cam = [[(q[0] - w / 2 * q[2]) / focal, (q[1] - h / 2 * q[2]) / focal, q[2]] for q in hom]   # metres, y down
    def index(sides):                                                     # {axis: side} -> the corner's index
        return BOX[tuple(sides.get(k, 0) for k in range(3))]
    edge = {k: _sub(cam[index({k: 1})], cam[0]) for k in range(3)}
    flat = min(range(3), key=lambda k: _dot(edge[k], edge[k]))
    a, b = [k for k in range(3) if k != flat]

    def face(ka, kb, m):                                                  # the face's middle at sides ka, kb
        return _mid(m[index({a: ka, b: kb})], m[index({a: ka, b: kb, flat: 1})])
    corner_cam = {(ka, kb): face(ka, kb, cam) for ka in (0, 1) for kb in (0, 1)}
    corner_hom = {(ka, kb): face(ka, kb, hom) for ka in (0, 1) for kb in (0, 1)}
    if all(c[2] <= 0 for c in corner_hom.values()):
        return None
    ea, eb = _sub(corner_cam[(1, 0)], corner_cam[(0, 0)]), _sub(corner_cam[(0, 1)], corner_cam[(0, 0)])
    centre = [sum(c[k] for c in corner_cam.values()) / 4 for k in range(3)]
    normal = _unit(_cross(ea, eb))
    if _dot(normal, centre) > 0:                                          # toward the camera (at the origin)
        normal = [-x for x in normal]
    up = _unit(_sub(cam[CORNERS], cam[0]))
    if abs(_dot(up, normal)) > math.sqrt(0.5):                            # lying flat: its top away from the camera
        up = centre
    up = _unit(_sub(up, [x * _dot(up, normal) for x in normal]))
    ua, ub = _dot(_unit(ea), up), _dot(_unit(eb), up)
    top_axis, top_side = (0, ua > 0) if abs(ua) >= abs(ub) else (1, ub > 0)
    right = _cross(up, normal)
    side_edge = eb if top_axis == 0 else ea
    right_side = _dot(side_edge, right) > 0

    def at(top, right_):                                                  # the corner at the clip's top/bottom, right/left
        s_top = top_side if top else not top_side
        s_right = right_side if right_ else not right_side
        k = (int(s_top), int(s_right)) if top_axis == 0 else (int(s_right), int(s_top))
        return corner_hom[k]
    quad = [at(True, False), at(True, True), at(False, True), at(False, False)]   # TL, TR, BR, BL
    k = TURNS.index(turn)
    quad = quad[k:] + quad[:k]                                            # the clip turned clockwise on the face
    tl, tr, bl = quad[0], quad[1], quad[3]
    m = [[tl[r], tr[r] - tl[r], bl[r] - tl[r]] for r in range(3)]         # (1, u, v) -> (x z, y z, z)
    g = _inverse3(m)
    if g is None:
        return None
    cw, ch = clip_size
    out = [[g[1][c] * cw for c in range(3)], [g[2][c] * ch for c in range(3)], [g[0][c] for c in range(3)]]
    s = max(abs(x) for row in out for x in row)
    return [x / s for row in out for x in row]
