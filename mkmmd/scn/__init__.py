"""The scene interface: the build's stages' only door to the scene (docs/native_build.md: Layer 3).

A stage is given `sc` (`ctx.sc`) and talks to the scene through it. Two backends answer it with one behaviour:
Blender's (`mkmmd.blender.scn_bpy.Scene`: the handles are Blender's own objects, the verbs call Blender as the stages
did before the port; the reference, byte for byte) and the native one (`mkmmd.native`: plain data and `mkr-rig`). This
module is importable without Blender (Python 3.11, numpy 1.24) and holds no backend: the contract, written so that a
backend can be built from the text alone, and the request and result types every backend shares.

HANDLES ARE DATA. `sc.objects`, `sc.armatures`, `sc.actions`, `sc.collections`, `sc.materials`, `sc.meshes`,
`sc.curves`, `sc.cameras`, `sc.lights`, `sc.node_groups`: collections by name (`[name]`, `.get(name)`, `name in`,
iteration in Blender's order: sorted by name), as `bpy.data`'s. A handle answers Blender's own names for its STORED data
(`ob.name`, `ob.type`, `ob.parent`, `ob.data`, `ob.location`, `ob.rotation_mode`, `ob.constraints`, `ob["mk_x"]`,
`arm.data.bones[b].matrix_local`, `arm.pose.bones[b].rotation_quaternion`, `con.influence = 0.3`,
`ob.constraints.new("IK")`) and takes writes to them; a new thing has Blender's defaults. `sc.scene` is the scene
(`frame_start`, `frame_end`, `render.fps`, `camera`, `timeline_markers`, its custom properties). Everything that
COMPUTES goes through a verb below, never through a handle: an object's `matrix_world`, a pose bone's `matrix`, `head`,
`tail`, an evaluated mesh, `FCurve.evaluate`, a key's handles.

CONVENTIONS (every verb, both backends):
- Frames are the scene's frame numbers (integers unless a verb says otherwise). A frame outside the scene's range is
  evaluated like any other: the animation there (keys extrapolated as each curve says), never clamped to the range.
- Lengths in metres, angles in radians, rotations as Blender keeps them (quaternions `(w, x, y, z)`).
- A matrix is Blender's: column vectors, the translation in the last column. As numpy it is `[4, 4]` indexed
  `[row, column]` (`np.array(Matrix)`); `M[:3, 3]` is the translation.
- Evaluated values are float32 (Blender evaluates in 32-bit floats; the native backend rounds its float64 results);
  key frames and values, curve values and frame lists are float64 holding what the scene stores.
- Spaces: an object's `matrix_world` is world space; a bone's `matrix`, `head`, `tail` are ARMATURE space (Blender's
  `pose_bone.matrix`, `.head`, `.tail`): world = the armature's `matrix_world @` them.
- Names: a handle's name is Blender's. `make` gives an object, a mesh, a curve, a camera, a light the name asked for
  (a thing of that name is removed first, with its data when nothing else uses it: a rebuild in the same session);
  a collection or a material of that name is the one there when it exists; an action takes Blender's unique name
  (the name, else `name.001`, `name.002` ...: the lowest free three-digit suffix).
- Arithmetic on evaluated values that a port moves out of mathutils into numpy uses `mkmmd.scn.xf`'s array forms
  (`xf.matvec`, `xf.matmul`, `xf.normalized3`), which are mathutils' float32 arithmetic to the bit (so Blender's
  backend keeps the build's bytes).

THE VERBS (`Scene` below has each one's contract):
  sample(req, frames, memo=None, then=None)   evaluated values on a list of frames, all at once (one call a walk)
  update()                                    values after stored writes made current (view_layer.update)
  key_insert(owner, path, frame)              key the current value with Blender's inserted-key defaults
  datablocks() / files() / filepath           every datablock; the files the scene points at; its own path
  goto(frame)                                 put the scene on a frame (for `world` / `place` reads there)
  world(ob)                                   an object's world matrix where the scene is now (unanimated reads)
  place(ob, matrix)                           put an object where its world matrix is `matrix` (matrix_world = M)
  mesh(ob, frame=None)                        an object's evaluated mesh (local vertices, triangles, its matrix)
  geometry(ob)                                an object's rest mesh: vertices, polygons, triangles, weights, shape
                                              keys, UVs, material indices
  key(owner, path, index, frames, values, ...)  write an F-curve's keys (keys.set_fcurve)
  keys(owner, path, index)                    read an F-curve's keys back
  key_many(writes) / curve_many(reads)        `key` / `curve` for many curves in one call
  curve(owner, path, index, frames)           an F-curve's values on frames (FCurve.evaluate)
  make(kind, name, ...) / remove(thing)       create or delete an object, empty, mesh, curve, camera, light,
                                              collection, material, marker, action
  drive(owner, path, index, ...)              a driver: expression and variables
  part(kind, name, build, *args)              a set, prop or model built once and kept (the part cache)
  save(path)                                  the scene as the build leaves it
  ext(name)                                   a port group's extension module (Blender-only tooling, modelling)
"""
import numpy as np

__all__ = ["Scene", "Request", "Sample", "Bones", "Shapes", "Keys", "Mesh", "Geometry", "current", "use",
           "INTERP", "INTERP_NAMES"]

INTERP = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2, "SINE": 3, "QUAD": 4, "CUBIC": 5, "QUART": 6, "QUINT": 7,
          "EXPO": 8, "CIRC": 9, "BACK": 10, "BOUNCE": 11, "ELASTIC": 12}   # Blender's keyframe interpolation codes
INTERP_NAMES = {v: k for k, v in INTERP.items()}


def _name(thing):
    return thing if isinstance(thing, str) else thing.name


# ============================================================================================== the request
class Request:
    """What a walk reads on every frame (`Scene.sample`). Build it, then ask once:

        req = scn.Request()
        req.world(ob)                                  # ob's matrix_world                     [F, 4, 4]
        req.basis(ob)                                  # ob's matrix_basis (its channels)      [F, 4, 4]
        req.mesh(ob)                                   # ob's evaluated vertices (object)      [F, V, 3]
        req.bones(arm, ["wrist.L"], head=True)         # named pose bones (None: every bone)   [F, B, 4, 4] / [F, B, 3]
        req.shapes(ob, ["blink"])                      # shape key values of ob's mesh         [F, K]
        req.hidden(ob)                                 # ob's hide_render                      [F] bool
        req.prop(ob, "mk_grow")                        # ob's custom property                  [F] float64
        got = sc.sample(req, frames)

    Objects and armatures are given as handles or names (kept by name). Asking twice merges: an armature's bone names
    and what is read of them are the union of the asks; asking for every bone (`names=None`) wins over names. Helpers
    add what they need to a request a stage builds (`targets.ask`), so a stage's whole walk is one `sample`."""

    def __init__(self):
        self._world = {}            # object name -> None (ordered)
        self._basis = {}            # object name -> None
        self._meshes = {}           # object name -> None
        self._bones = {}            # armature object name -> {"names": {name: None} | None, "matrix", "head", "tail"}
        self._shapes = {}           # object name -> {name: None} | None
        self._hidden = {}           # object name -> None
        self._props = {}            # (object name, property) -> None

    def world(self, ob):
        self._world[_name(ob)] = None
        return self

    def basis(self, ob):
        """`ob`'s matrix_basis (its own channels as a matrix, no parent or constraint) on each frame."""
        self._basis[_name(ob)] = None
        return self

    def mesh(self, ob):
        """`ob`'s evaluated vertices (object space, as `Scene.mesh` gives them) on each frame: `got.mesh(ob)`
        [F, V, 3] float32; a vertex count that changes between frames is an error."""
        self._meshes[_name(ob)] = None
        return self

    def bones(self, arm, names=None, matrix=False, head=False, tail=False):
        """Pose bones of the armature object `arm`: `names` (Blender's bone names, resolved by the caller) or every
        bone (None, in the armature's own order); `matrix`, `head`, `tail`: which of the pose bone's armature-space
        values to read (at least one)."""
        if not (matrix or head or tail):
            raise ValueError("Request.bones: ask for matrix, head or tail")
        e = self._bones.setdefault(_name(arm), {"names": {}, "matrix": False, "head": False, "tail": False})
        if names is None or e["names"] is None:
            e["names"] = None
        else:
            for n in names:
                e["names"][n] = None
        e["matrix"] |= bool(matrix)
        e["head"] |= bool(head)
        e["tail"] |= bool(tail)
        return self

    def shapes(self, ob, names=None):
        """The shape key values of the mesh object `ob`'s key: `names` (key block names) or every block (None, in the
        key's order, the reference key first)."""
        if names is None or self._shapes.get(_name(ob), {}) is None:
            self._shapes[_name(ob)] = None
        else:
            d = self._shapes.setdefault(_name(ob), {})
            for n in names:
                d[n] = None
        return self

    def hidden(self, ob):
        self._hidden[_name(ob)] = None
        return self

    def prop(self, ob, name):
        self._props[(_name(ob), name)] = None
        return self

    def objects(self):
        """Every object the request reads (names, ordered): what a backend evaluates (and what it depends on)."""
        out = dict.fromkeys(self._world)
        out.update(dict.fromkeys(self._basis))
        out.update(dict.fromkeys(self._meshes))
        out.update(dict.fromkeys(self._bones))
        out.update(dict.fromkeys(self._shapes))
        out.update(dict.fromkeys(self._hidden))
        out.update(dict.fromkeys(o for o, _ in self._props))
        return list(out)

    def describe(self):
        """The request as plain data (stable: a walk's memo key is made of it)."""
        return {"world": list(self._world), "basis": list(self._basis), "meshes": list(self._meshes),
                "bones": [[a, None if e["names"] is None else list(e["names"]), e["matrix"], e["head"], e["tail"]]
                          for a, e in self._bones.items()],
                "shapes": [[o, None if n is None else list(n)] for o, n in self._shapes.items()],
                "hidden": list(self._hidden),
                "props": [list(k) for k in self._props]}

    def __bool__(self):
        return bool(self._world or self._basis or self._meshes or self._bones or self._shapes or self._hidden or self._props)


# ============================================================================================== the results
class Bones:
    """An armature's sampled pose bones: `names` (in the order the arrays hold them), `matrix` [F, B, 4, 4], `head`,
    `tail` [F, B, 3] (float32, armature space; None for what was not asked)."""

    def __init__(self, names, matrix=None, head=None, tail=None):
        self.names = list(names)
        self._at = {n: i for i, n in enumerate(self.names)}
        self.matrix, self.head, self.tail = matrix, head, tail

    def index(self, name):
        """The column of bone `name` (KeyError naming it when it was not asked)."""
        try:
            return self._at[name]
        except KeyError:
            raise KeyError(f"bone {name!r} was not sampled (asked: {len(self.names)} bones)") from None


class Shapes:
    """An object's sampled shape keys: `names`, `value` [F, K] float32."""

    def __init__(self, names, value):
        self.names = list(names)
        self._at = {n: i for i, n in enumerate(self.names)}
        self.value = value

    def index(self, name):
        try:
            return self._at[name]
        except KeyError:
            raise KeyError(f"shape key {name!r} was not sampled") from None


class Sample:
    """What `Scene.sample` read: `frames` [F] (int64; float64 when one is between frames) and, by the request's object names, `matrix_world(ob)`
    [F, 4, 4] float32, `bones(arm)` (Bones), `shapes(ob)` (Shapes), `hide_render(ob)` [F] bool, `prop(ob, name)`
    [F] float64. Asking for what the request did not name is a KeyError naming it."""

    def __init__(self, frames, world, bones, shapes, hidden, props, basis=None, meshes=None):
        self._basis = basis or {}
        self._meshes = meshes or {}
        frames = np.asarray(frames)
        self.frames = frames.astype(np.int64) if np.all(np.mod(frames, 1) == 0) else frames.astype(np.float64)
        self._world, self._bones, self._shapes, self._hidden, self._props = world, bones, shapes, hidden, props

    def matrix_world(self, ob):
        return self._get(self._world, _name(ob), "matrix_world")

    def matrix_basis(self, ob):
        return self._get(self._basis, _name(ob), "matrix_basis")

    def mesh(self, ob):
        return self._get(self._meshes, _name(ob), "mesh")

    def bones(self, arm):
        return self._get(self._bones, _name(arm), "bones")

    def shapes(self, ob):
        return self._get(self._shapes, _name(ob), "shapes")

    def hide_render(self, ob):
        return self._get(self._hidden, _name(ob), "hide_render")

    def prop(self, ob, name):
        return self._get(self._props, (_name(ob), name), "prop")

    @staticmethod
    def _get(d, k, what):
        try:
            return d[k]
        except KeyError:
            raise KeyError(f"sample: {what} of {k!r} was not requested") from None

    def take(self, rows):
        """The Sample of the frames at `rows` (indices into `frames`, any order, repeats allowed): several walks asked
        in one `sample` over the union of their frames each take theirs (numpy fancy indexing: copies)."""
        rows = np.asarray(rows, np.int64)
        bones = {a: Bones(b.names, *(None if x is None else x[rows] for x in (b.matrix, b.head, b.tail)))
                 for a, b in self._bones.items()}
        shapes = {o: Shapes(s.names, s.value[rows]) for o, s in self._shapes.items()}
        return Sample(self.frames[rows], {o: a[rows] for o, a in self._world.items()}, bones, shapes,
                      {o: a[rows] for o, a in self._hidden.items()}, {k: a[rows] for k, a in self._props.items()},
                      {o: a[rows] for o, a in self._basis.items()}, {o: a[rows] for o, a in self._meshes.items()})

    # the arrays as one flat dict and back (a walk's memo keeps them)
    def arrays(self):
        out = {"frames": self.frames}
        for i, a in enumerate(self._world.values()):
            out[f"w{i}"] = a
        for i, a in enumerate(self._basis.values()):
            out[f"m{i}"] = a
        for i, a in enumerate(self._meshes.values()):
            out[f"v{i}"] = a
        for i, b in enumerate(self._bones.values()):
            for k in ("matrix", "head", "tail"):
                if getattr(b, k) is not None:
                    out[f"b{i}{k}"] = getattr(b, k)
        for i, s in enumerate(self._shapes.values()):
            out[f"s{i}"] = s.value
        for i, a in enumerate(self._hidden.values()):
            out[f"h{i}"] = a
        for i, a in enumerate(self._props.values()):
            out[f"p{i}"] = a
        return out

    @classmethod
    def from_arrays(cls, req, names, z):
        """The Sample `arrays()` wrote for `req`; `names`: {armature: bone names, ("shapes", ob): key names}."""
        d = req.describe()
        world = {o: z[f"w{i}"] for i, o in enumerate(d["world"])}
        bones = {a: Bones(names[a], *(z.get(f"b{i}{k}") for k in ("matrix", "head", "tail")))
                 for i, (a, *_) in enumerate(d["bones"])}
        shapes = {o: Shapes(names[("shapes", o)], z[f"s{i}"]) for i, (o, _) in enumerate(d["shapes"])}
        hidden = {o: z[f"h{i}"] for i, o in enumerate(d["hidden"])}
        props = {tuple(k): z[f"p{i}"] for i, k in enumerate(d["props"])}
        basis = {o: z[f"m{i}"] for i, o in enumerate(d["basis"])}
        meshes = {o: z[f"v{i}"] for i, o in enumerate(d["meshes"])}
        return cls(z["frames"], world, bones, shapes, hidden, props, basis, meshes)


class Keys:
    """An F-curve's keys (`Scene.keys`): `frame`, `value` [N] float64 (the stored float32 values), `interpolation`
    [N] uint8 (INTERP's codes), `handle_left`, `handle_right` [N, 2] float64 (frame, value), `extrapolation`
    ("CONSTANT" | "LINEAR"), `modifiers` (how many F-curve modifiers it has), `mute`, `handle_left_type`,
    `handle_right_type` [N] uint8 (FREE 0, AUTO 1, VECTOR 2, ALIGNED 3, AUTO_CLAMPED 4), `easing` [N] uint8 (AUTO 0,
    EASE_IN 1, EASE_OUT 2, EASE_IN_OUT 3)."""

    def __init__(self, frame, value, interpolation, handle_left, handle_right, extrapolation="CONSTANT", modifiers=0,
                 mute=False, handle_left_type=None, handle_right_type=None, easing=None):
        self.frame, self.value, self.interpolation = frame, value, interpolation
        self.handle_left, self.handle_right = handle_left, handle_right
        self.extrapolation, self.modifiers, self.mute = extrapolation, modifiers, mute
        self.handle_left_type, self.handle_right_type, self.easing = handle_left_type, handle_right_type, easing

    def __len__(self):
        return len(self.frame)


class Mesh:
    """An evaluated mesh (`Scene.mesh`): `vertices` [V, 3] float32 in the OBJECT's space (modifiers, shape keys and
    the armature applied), its polygons `loop_start`, `loop_total` [P] int32 and `loops` [L] int32 (each loop's vertex), `triangles` [T, 3] int32 (loop triangles' vertex indices), `polygon` [T] int32 (each
    triangle's polygon), `matrix_world` [4, 4] float32 (world = matrix_world @ vertex), `frame` (where it was taken)."""

    def __init__(self, vertices, triangles, polygon, matrix_world, frame, loop_start=None, loop_total=None, loops=None):
        self.vertices, self.triangles, self.polygon = vertices, triangles, polygon
        self.matrix_world, self.frame = matrix_world, frame
        self.loop_start, self.loop_total, self.loops = loop_start, loop_total, loops

    def world(self):
        """The vertices in world space [V, 3] float32 (mathutils' arithmetic)."""
        from . import xf
        return xf.matvec(self.matrix_world[None], self.vertices)

    def bounds(self):
        """(min, max) [3] of the world-space vertices."""
        w = self.world()
        return w.min(axis=0), w.max(axis=0)


class Geometry:
    """A mesh object's REST mesh (`Scene.geometry`; no modifier, no shape key applied): `vertices` [V, 3] float32
    (object space), `loop_start`, `loop_total` [P] int32 and `loops` [L] int32 (each loop's vertex), `triangles`
    [T, 3] int32 and `triangle_polygon` [T] int32, `edges` [E, 2] int32, `material_index` [P] int32, `polygon_area` [P] and `polygon_center` [P, 3] float32 (object space, Blender's own values), `weights` {group name: [V] float32,
    0 where a vertex is not in the group}, `deform`: (start [V+1] int64, group [N] int32, weight [N] float32), each vertex's entries in its own order (Blender's `v.groups`) at [start[v], start[v+1]), `group` the vertex group's index as stored (an index past `group_names` is kept), `group_names` [the object's vertex groups' names by index], `shape_keys` {block name: [V, 3] float32, the reference first},
    `uv` {layer name: [L, 2] float32}, `attributes` {name: (domain, [N] or [N, w] float32)} (the mesh's float attributes, not Blender's internal `.`-named ones), `materials` [material names by slot]. The per-vertex
    fields a backend reads slowly (`weights`, `deform`, `group_names`, `shape_keys`, `uv`, `attributes`) may be read on
    first access (`lazy`: field -> a function returning a dict of fields), from the mesh as it is then."""

    def __init__(self, lazy=None, **kw):
        self.__dict__.update(kw)
        self._lazy = lazy or {}

    def __getattr__(self, name):
        lazy = self.__dict__.get("_lazy") or {}
        if name not in lazy:
            raise AttributeError(name)
        got = lazy[name]()
        self.__dict__.update(got)
        for k in got:
            lazy.pop(k, None)
        return got[name]


# ============================================================================================== the contract
class Scene:
    """The verbs. A backend subclasses it and gives every one; the collections (`objects`, `armatures`, `actions`,
    `collections`, `materials`, `meshes`, `curves`, `cameras`, `lights`, `node_groups`) and `scene` are its
    attributes. `frame_start`, `frame_end`, `fps` (frames a second: `render.fps / render.fps_base`) and
    `frame_current` are read off the scene."""

    objects = armatures = actions = collections = materials = meshes = curves = cameras = lights = node_groups = None
    scene = None

    @property
    def frame_start(self):
        return int(self.scene.frame_start)

    @property
    def frame_end(self):
        return int(self.scene.frame_end)

    @property
    def fps(self):
        return self.scene.render.fps / self.scene.render.fps_base

    @property
    def frame_current(self):
        return int(self.scene.frame_current)

    # ---------------------------------------------------------------------------------------------- evaluation
    def sample(self, req, frames, memo=None, then=None, scoped=True):
        """Evaluate the scene on every frame of `frames` (a list or array of frames, in any order, repeats allowed; a
        frame between two, e.g. 12.5, is evaluated as Blender's `frame_set(12, subframe=0.5)`, a whole one as
        `frame_set(12)`) and read what `req` (Request) asks; returns a Sample whose arrays have one row per frame, in the
        order given. Only what the request reads and what that depends on (parents, constraint, modifier and driver
        targets, followed through) need be evaluated: values are those of a full evaluation of the scene on that
        frame. `memo`: a name for the walk (e.g. "yarn"): a backend may keep the readings by everything they depend
        on and give them back unevaluated to a later build (Blender's: mkmmd.blender.build.walkmemo, used on a build
        of one member's change). `then`: the frame the scene is on after the call (None: the frame it was on before;
        "last": as the walk left it, on the last of `frames`, with no frame change after it: in Blender's backend the
        objects outside the walk's scope keep the values of their last evaluation, as a walk that ended inside
        scope.only left them; given readings from the memo, the scene goes to the last frame). `scoped`: Blender's
        backend only, its values unchanged either way: False walks the whole scene (no scope.only: what a walk that
        was plain frame_set did to the scene's other state, e.g. selection, which scope.only drops, is kept);
        the native backend ignores it."""
        raise NotImplementedError

    filepath = None       # the scene file the scene was opened from or last saved to ("" for a new one)
    runtime_dir = None    # Blender's install folder with a trailing separator (Blender's backend), None natively

    def update(self):
        """Make the values that follow from stored writes current (Blender's `view_layer.update()`: a parent's or a
        `matrix_basis` write seen by the next `world`), without changing frame or re-applying keys."""
        raise NotImplementedError

    def key_insert(self, owner, path, frame, index=-1):
        """Key the CURRENT value of `owner`'s `path` (every index when -1) on `frame` with Blender's defaults for an
        inserted key (`keyframe_insert`: the owner's action made and named as Blender names it, BEZIER, AUTO_CLAMPED
        handles, an enum keyed as its value). For a property keyed step by step as a stage sets it; keys known as arrays
        are `key`."""
        raise NotImplementedError

    def datablocks(self):
        """Every datablock of the scene's file (every collection of `bpy.data` but window managers, workspaces and
        screens), each once, as handles."""
        raise NotImplementedError

    def files(self):
        """The absolute paths of the files the scene points at and its renderer reads itself: images, fonts,
        libraries, sounds, movie clips, cache files, volumes (not generated or viewer images, not `<builtin>`), and the
        .blend files appended datablocks came from."""
        raise NotImplementedError

    def goto(self, frame):
        """Put the scene on the whole frame `frame` (Blender's `frame_set`), for the reads and writes of stored values
        that follow where the scene stands (`world`, `place`): a stage that went to a frame to place things on it.
        Evaluated values on frames are a `sample`."""
        raise NotImplementedError

    def world(self, ob):
        """`ob`'s world matrix on the frame the scene is on (an xf.Matrix, float32): for what does not move or is read
        where the scene stands (a rest pose before any key). A value read on many frames is a `sample`."""
        raise NotImplementedError

    def place(self, ob, matrix, frame=None):
        """Set `ob`'s local channels (location, rotation in its rotation mode, scale) so that its world matrix on the
        frame the scene is on is `matrix` (4x4: an xf.Matrix or an array), its parent where it is on that frame:
        Blender's `ob.matrix_world = matrix`. Keys on those channels win again on the next frame change. `frame`: place
        it where its parent is on that frame (the scene goes there, the values after stored writes are made current,
        the matrix is written, the scene goes back to the frame it was on)."""
        raise NotImplementedError

    def mesh(self, ob, frame=None, tag=False):
        """`ob`'s evaluated mesh (Mesh) on `frame` (None: where the scene is; the scene is left where it was). `tag`:
        `ob` is evaluated again first (a write to its modifiers' inputs since the last evaluation is seen)."""
        raise NotImplementedError

    def shape_key(self, ob, name, co, slider_max=1.0):
        """Write the shape key `name` of the mesh object `ob` at positions `co` [V, 3] (object space; stored as
        float32): the mesh's reference key "Basis" made from its vertices when it has no keys, the block made from the
        reference when missing; then slider_min 0, `slider_max`, value 0. Returns the key block (a handle)."""
        raise NotImplementedError

    def attribute(self, ob, name, values, domain="POINT", kind="FLOAT"):
        """Write the attribute `name` of `ob`'s mesh (made of `kind` FLOAT | FLOAT_VECTOR | FLOAT_COLOR | INT on
        `domain` when missing; an existing one keeps its type): `values` [N] or [N, w] stored as float32 (int32 for
        INT). Read back in `geometry(ob).attributes`."""
        raise NotImplementedError

    def view(self, cam, frames, points, size=None):
        """Where the world points `points` [F, 3] fall through the camera object `cam` on each of `frames`: [F, 3]
        float64 (x, y in 0..1 from the picture's bottom left for `size` (w, h; None: the scene's resolution), depth),
        as mkmmd.blender.fisheye.view (Blender's world_to_camera_view; a fisheye lens through core.fisheye)."""
        raise NotImplementedError

    def geometry(self, ob, cache=False):
        """The rest mesh of the mesh object `ob` (Geometry). `cache=True`: the Geometry read before for this object is
        given again (the same object: do not change its arrays) unless its mesh datablock, vertex, polygon or loop
        count, vertex group names or shape key count changed since; a write to its vertices, weights or shape keys
        that changes none of those is NOT seen: ask with cache=True only for meshes the build does not edit (a
        model's, a part's)."""
        raise NotImplementedError

    # ---------------------------------------------------------------------------------------------- animation
    def key(self, owner, path, index, frames, values, interp="BEZIER", replace=True, group=None, extrapolation=None):
        """Write the keys (frames, values) [N] of `owner`'s F-curve `path`[`index`] in one go and return the F-curve
        (a handle: `extrapolation`, `keyframe_points[i].interpolation` stay writable). `owner`: any datablock with
        animation (an object, an armature object for `pose.bones["b"]...`, a curve, a shape-key Key, a material, a
        node tree, the scene); its action is made when it has none (named `<owner>_act`, Blender's unique name) and
        the curve when the action lacks it (in action group `group` when given). Every key gets `interp` ("CONSTANT",
        "LINEAR", "BEZIER"); Bezier keys get AUTO_CLAMPED handles, which the backend computes as Blender's
        `FCurve.update` does (keys sorted, handles recalculated). Values are stored as float32. `replace=False`
        merges: the curve's existing keys inside [min(frames), max(frames)] (1e-6 either side) are removed, the
        others kept, and the new ones put in frame order (a stable sort: on a tie the old key comes first).
        `extrapolation`: "CONSTANT" or "LINEAR" written on the curve when given (a new curve's is CONSTANT). `owner` may
        be an NLA strip: its own curve (`influence`, which exists once `use_animated_influence` is set) is written."""
        raise NotImplementedError

    def keys(self, owner, path, index=0):
        """`owner`'s F-curve `path`[`index`] in its action (Keys), or None when it has no such curve."""
        raise NotImplementedError

    def key_many(self, writes):
        """`key` for many curves at once: `writes` a list of (owner, path, index, frames, values) or (owner, path,
        index, frames, values, options) with `options` a dict of `key`'s keywords (interp, replace, group,
        extrapolation); the same as those `key` calls in that order. Returns their F-curves in order."""
        out = []
        for w in writes:
            owner, path, index, frames, values = w[:5]
            out.append(self.key(owner, path, index, frames, values, **(w[5] if len(w) > 5 else {})))
        return out

    def curve_many(self, reads):
        """`curve` for many: `reads` a list of (owner, path, index, frames); a list of their results in order."""
        return [self.curve(owner, path, index, frames) for owner, path, index, frames in reads]

    def put(self, owner, path, index, keys):
        """Make the keys of `owner`'s existing F-curve `path`[`index`] those of `keys` (Keys: frames, values, handles,
        interpolation, handle types, easing; back, amplitude and period Blender's defaults), then sort them and compute
        the handles their types call for as Blender's `FCurve.update` does. `owner` may be an NLA strip (its own
        curve). For keys read with `keys`, changed, and written back; new keys are `key`."""
        raise NotImplementedError

    def curve(self, owner, path, index, frames):
        """The values [F] float64 of `owner`'s F-curve (`owner` may be an NLA strip: its own curves, `influence`) `path`[`index`] on `frames` (floats allowed), as Blender's
        `FCurve.evaluate` gives them (interpolation, extrapolation, modifiers), or None when it has no such curve."""
        raise NotImplementedError

    def drive(self, owner, path, index=None, kind="SCRIPTED", expression="", variables=()):
        """A driver on `owner`'s `path`[`index`] (index None: the whole property, a scalar): `kind` ("SCRIPTED",
        "AVERAGE", "SUM", "MIN", "MAX"), `expression` (SCRIPTED), `variables`: [(name, target id, data_path)] single-
        property variables in order (the target's id type from what it is). Returns the driver's F-curve handle."""
        raise NotImplementedError

    # ---------------------------------------------------------------------------------------------- things
    def make(self, kind, name, collection=None, parent=None, **kw):
        """Create a thing named `name` and return its handle (see the module's Names). Objects are linked into
        `collection` (a handle) and parented to `parent` (an object, or None) with an identity parent inverse.
          "collection"                 when new, linked under `collection` (a collection) or the scene's
          "empty"                      an empty object
          "mesh"     mesh, materials, location=(0,0,0), rotation=(0,0,0)   a `mkmmd.core.shell.Mesh` as a mesh object
                     (faces smooth, its UVs, edge creases, custom normals from its area-weighted vertex normals);
                     `materials`: role -> material handle (the mesh's polygon roles, sorted, are its slots);
                     rotation in DEGREES (Euler XYZ)
          "curve"    splines=[(type, points [n, 4])], materials=[...]   a curve object: 3D settings are the
                     stage's writes on `ob.data` after (dimensions, bevel_depth ...)
          "mesh"     data=None            an object of the mesh datablock `data` (None: a new empty mesh of the name)
          "mesh_data" vertices, loop_total, loops, material_index=None, smooth=False, normals=None, attributes={}
                     a mesh datablock (Blender's unique name, nothing removed): polygons from loop_total (loop_start
                     their running sum), edges computed, shaded smooth, custom normals [L, 3], attributes
                     {name: (domain, array)} in order (an [N] array FLOAT, [N, 3] FLOAT_VECTOR). With `edges` [E, 2]
                     instead of polygons (loop_total, loops left out): an edge mesh made as vertices, edges, the
                     attributes, `materials` appended, then updated (no edges computed)
          "node_group" tree_type="GeometryNodeTree"   a node group (one of that name removed first)
          "node_material" blended=False, replace=True   a node material with no nodes (replace: one of that name
                     removed first; blended: BLENDED render method, backface culling); else Blender's unique name
          "font"     path                 the font file loaded (an already loaded one taken) and packed
          "camera", "light" (light_type="POINT"|"SUN"|"SPOT"|"AREA")    an object with new data of that kind
          "material" color="#rrggbb", rough=0.5, metal=0.0, emission=None, strength=0.0   a node material
                     (Principled BSDF's base colour, roughness, metallic, emission); an existing one of that name is
                     taken and set
          "marker"   frame, camera=None   a timeline marker on the scene (markers may share names)
          "strip"    owner, action, start, track=None   an NLA strip of `action` from frame `start` (int) on the
                     owner's track named `track` (made when missing: Blender's `nla_tracks.new()`, renamed to `track`
                     when given), owner's animation data made when it has none; the strip's settings are handle writes
          "action"   owner=None           an action (Blender's unique name), or the action of `owner` (a datablock),
                                          made and assigned when it has none"""
        raise NotImplementedError

    def remove(self, thing):
        """Delete an object (and its data when nothing else uses it), a collection, a material, an action, a marker
        or a mesh/curve datablock. Removing what is not there is no error when given by name."""
        raise NotImplementedError

    def part(self, kind, name, build, *args, **kw):
        """A set, a prop, a model or a motion (`kind`: "set", "prop", "model", "motion") named `name` (its cache key),
        built by `build(*args, **kw)` (a callable, or "package.module:function": a Blender-side builder a ported module
        names without importing it) the
        first time its table or the library's code changes and taken from the part cache after; returns what `build`
        returns. Keyword-only `table`, `files`, `palette`, `makers` are the part's key (what it is a function of) and
        are not passed to `build`. A file kind (`part_dump.FILE_KINDS`, e.g. "lut") is built as `build(folder,
        *args, **kw)` into the part's folder (`<parts folder>/<kind>_<name>`) and returns `build`'s record (in Blender's
        backend: `build`'s own result, built as today; the native backend loads the part's
        objects and gives back the same structure by the handles' names)."""
        raise NotImplementedError

    def ext(self, name):
        """The extension module `name` of this backend: a port group's own Blender-only tooling and modelling (node
        groups, mesh data with edges and typed attributes, images, a probe's command, RNA helpers), moved as it was
        into `mkmmd/blender/scn_ext_<name>.py` (Blender's backend) with its twin `mkmmd/native/scn_ext_<name>.py`
        (native). Its functions take `sc` first and state their contract as the verbs do, or say "Blender only:
        modelling, becomes a part". A stage calls `ctx.sc.ext("<name>").fn(ctx.sc, ...)`. What computes on the scene
        in general (evaluation, keys, making scene things) is a verb here, not an extension."""
        raise NotImplementedError

    def clear(self):
        """Empty the file: every object and collection removed, then the meshes, armatures, materials, actions,
        cameras, lights, curves and images nothing uses."""
        raise NotImplementedError

    def bounds(self, ob):
        """`ob`'s evaluated bound box in object space: [8, 3] float32, Blender's `bound_box` corner order."""
        raise NotImplementedError

    def save(self, path, frame=None, compress=True):
        """Write the scene as the build leaves it to `path` (Blender's: the .blend, compressed; native: the scene
        file)."""
        raise NotImplementedError


# ============================================================================================== the active scene
_ACTIVE = []


def use(sc):
    """Make `sc` the scene helpers without a `ctx` reach (`current()`); returns it."""
    _ACTIVE[:] = [sc]
    return sc


def current():
    """The scene `use` set (the build sets `ctx.sc`); inside Blender with none set, Blender's backend on its scene."""
    if not _ACTIVE:
        from ..blender import scn_bpy
        _ACTIVE.append(scn_bpy.Scene())
    return _ACTIVE[0]
