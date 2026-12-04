"""The scene's things by Blender's names: objects, poses and bones, constraints, modifiers, armatures, meshes and their
shape keys, cameras, lights, curves, collections, markers and the scene's own settings. Records are the scene file's
(docs/native_build.md, "The scene file"); see model.py for the whole."""

import math

import numpy as np

from .model_base import EULER, IDProps, Nested, RecList, Struct, mutating
from .model_rna import Computed, NotInScene, NotModelled, f32, num_in, num_out, scalar, table, unique_in

GEOMETRY = "sc.geometry"
SAMPLE = "sc.sample"
MESH = "sc.mesh"
UI_ONLY = "Blender's selection and UI state: the Blender backend's (a native scene has none)"


class ID(Struct, IDProps):
    """A datablock: its name is unique among its kind (renaming follows Blender's rule and every reference)."""

    __slots__ = ()
    ID_TYPE = None
    KIND = None  # the scene's collection (`objects`, `meshes`...)

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        if not isinstance(v, str):
            raise TypeError(f"bpy_struct: item.attr = val: {self._struct()}.name expected a string type")
        self._sc._rename(self, v)

    @property
    def name_full(self):
        return self._rec["name"]

    @property
    def id_type(self):
        return self.ID_TYPE

    @property
    def id_data(self):
        return self

    @property
    def original(self):
        return self

    @property
    def library(self):
        return None  # the scene file holds no linked datablocks (the dump refuses duplicates by name)

    @property
    def animation_data(self):
        return self._sc._anim_of(self)

    def animation_data_create(self):
        return self._sc._anim_create(self)

    def animation_data_clear(self):
        self._sc._anim_clear(self)

    def driver_add(self, path, index=-1):
        return self._sc._driver_add(self, path, index)

    def driver_remove(self, path, index=-1):
        return self._sc._driver_remove(self, path, index)

    def evaluated_get(self, depsgraph=None):
        raise Computed(f"{self._struct()}.evaluated_get", f"{SAMPLE} / {MESH}")

    def keyframe_insert(self, *a, **k):
        raise NotModelled(f"{self._struct()}.keyframe_insert", "write keys with sc.key (arrays)")


# --- objects -----------------------------------------------------------------------------------------------------

OBJECT_TOP = frozenset({
    "rotation_mode", "location", "rotation_euler", "rotation_quaternion", "rotation_axis_angle", "scale",
    "delta_location", "delta_rotation_euler", "delta_rotation_quaternion", "delta_scale", "matrix_parent_inverse",
    "hide_render", "hide_viewport", "parent_type", "parent_bone", "parent_vertices"})
DATA_KIND = {"MESH": "meshes", "CURVE": "curves", "SURFACE": "curves", "FONT": "curves", "CAMERA": "cameras",
             "LIGHT": "lights", "ARMATURE": "armatures"}


class Object(ID):
    __slots__ = ()
    STRUCT = "Object"
    ID_TYPE = "OBJECT"
    KIND = "objects"
    TOP = OBJECT_TOP
    COMPUTED = {"matrix_world": SAMPLE, "matrix_local": SAMPLE, "bound_box": MESH,
                "dimensions": MESH, "to_mesh": MESH, "to_mesh_clear": MESH, "ray_cast": MESH,
                "closest_point_on_mesh": MESH, "visible_get": SAMPLE, "is_deform_modified": MESH}
    REFUSED = {"select_set": UI_ONLY, "select_get": UI_ONLY, "hide_set": UI_ONLY, "hide_get": UI_ONLY,
               "vertex_groups": f"geometry: {GEOMETRY}",
               "particle_systems": "not in the scene file", "find_armature": "not modelled"}

    def _order(self, name):
        m = self._rec["rotation_mode"]
        return m if name == "rotation_euler" and m in EULER else "XYZ"

    def _tkey(self):
        return f"object/{self._rec['type']}"

    @property
    def type(self):
        return self._rec["type"]

    @property
    def matrix_basis(self):
        raise Computed("Object.matrix_basis", SAMPLE)

    @matrix_basis.setter
    def matrix_basis(self, M):
        """Decomposed into the channels as Blender does (recorded: tests/data/native_model.json
        `matrix_basis_set`): location = translation - delta_location, scale = scale / delta_scale (a negative
        determinant negates all three, as `decompose` does); the rotation in the object's mode: QUATERNION
        `delta⁻¹ @ q`, AXIS_ANGLE `q`'s axis and angle (no delta), an Euler order `(D⁻¹ @ R).to_euler(order)` with D the
        delta Euler's matrix, not made compatible with the previous angles."""
        from mkmmd.scn import xf
        a = np.asarray(M, np.float64)
        if a.shape != (4, 4):
            raise ValueError(f"Object.matrix_basis: a 4x4 matrix, not {a.shape}")
        loc, q, sc = xf.Matrix(a.tolist()).decompose()
        r = self._rec
        self._set("location", np.asarray(loc) - np.asarray(r["delta_location"], np.float64))
        self._set("scale", np.asarray(sc) / np.asarray(r["delta_scale"], np.float64))
        mode = r["rotation_mode"]
        if mode == "QUATERNION":
            self._set("rotation_quaternion", np.asarray(xf.Quaternion(r["delta_rotation_quaternion"]).inverted() @ q))
        elif mode == "AXIS_ANGLE":
            ax, ang = q.to_axis_angle()
            self._set("rotation_axis_angle", np.array([ang, *ax]))
        else:
            D = xf.Euler([num_in(x) for x in r["delta_rotation_euler"]], mode).to_matrix()
            self._set("rotation_euler", np.asarray((D.inverted() @ q.to_matrix()).to_euler(mode)))

    @property
    def data(self):
        k = DATA_KIND.get(self._rec["type"])
        n = self._rec["data"]
        return None if k is None or n is None else self._sc._coll(k)[n]

    @data.setter
    def data(self, v):
        k = DATA_KIND.get(self._rec["type"])
        if k is None or not isinstance(v, ID) or v.KIND != k:
            raise TypeError(f"Object.data: a {self._rec['type']} object takes {k or 'no data'}, not {v!r}")
        self._rec["data"] = v.name
        self._rec["props"]["data"] = {"id_type": v.ID_TYPE, "name": v.name}

    @property
    def parent(self):
        n = self._rec["parent"]
        return None if n is None else self._sc.objects[n]

    @parent.setter
    def parent(self, v):
        if v is not None and not isinstance(v, Object):
            raise TypeError(f"bpy_struct: item.attr = val: Object.parent expected a Object type, not {type(v).__name__}")
        if v is not None:
            p = v
            while p is not None:
                if p is self:
                    raise RuntimeError(f"Object.parent: '{v.name}' would be its own ancestor")
                p = p.parent
        self._sc._reparent(self, v)

    @property
    def children(self):
        return tuple(self._sc._children(self))

    @property
    def children_recursive(self):
        out = []
        stack = list(self._sc._children(self))[::-1]
        while stack:
            c = stack.pop()
            out.append(c)
            stack.extend(list(self._sc._children(c))[::-1])
        return out

    @property
    def material_slots(self):
        """Its material slots as the scene file keeps them (`link`, `material`); how many there are follows the
        data's materials (not in the scene file: no slot is added here)."""
        recs = self._rec.get("material_slots")
        if recs is None:
            raise NotInScene("Object.material_slots")
        return RecList(self._sc, recs, MaterialSlot, self)

    @property
    def users_collection(self):
        return tuple(self._sc._collection(n) for n in self._rec["collections"])

    @property
    def constraints(self):
        return Constraints(self._sc, self._rec["constraints"], "object")

    @property
    def modifiers(self):
        return Modifiers(self._sc, self._rec["modifiers"])

    @property
    def pose(self):
        p = self._rec.get("pose")
        return None if p is None else self._sc._handle(p, Pose, self)

    def shape_key_add(self, name="Key", from_mix=True):
        return self._sc._shape_key_add(self, name)


class MaterialSlot(Struct):
    __slots__ = ("_ob",)
    STRUCT = "MaterialSlot"
    PROPS = None

    def __init__(self, sc, rec, ob):
        super().__init__(sc, rec)
        object.__setattr__(self, "_ob", ob)

    @property
    def name(self):
        return self._rec["material"] or ""

    @property
    def material(self):
        n = self._rec["material"]
        return None if n is None else self._sc.materials[n]

    @material.setter
    def material(self, v):
        ref = self._sc._idref_of(v, "Material", "MaterialSlot.material")
        self._rec["material"] = None if ref is None else ref["name"]

    @property
    def link(self):
        return self._rec["link"]

    @link.setter
    def link(self, v):
        if v not in ("OBJECT", "DATA"):
            raise TypeError(f'bpy_struct: item.attr = val: enum "{v}" not found in (\'OBJECT\', \'DATA\')')
        self._rec["link"] = v


class Pose(Struct):
    __slots__ = ("_ob",)
    STRUCT = "Pose"
    PROPS = None

    def __init__(self, sc, rec, ob):
        super().__init__(sc, rec)
        object.__setattr__(self, "_ob", ob)

    @property
    def bones(self):
        return RecList(self._sc, self._rec["bones"], PoseBone, self._ob)

    @property
    def id_data(self):
        return self._ob


class PoseBone(Struct, IDProps):
    __slots__ = ("_ob",)
    STRUCT = "PoseBone"
    PROPS = None
    COMPUTED = {"matrix": SAMPLE, "matrix_channel": SAMPLE, "head": SAMPLE, "tail": SAMPLE, "matrix_basis": SAMPLE,
                "length": SAMPLE, "evaluate_envelope": SAMPLE}
    REFUSED = {"bone_group": "not in the scene file"}

    def __init__(self, sc, rec, ob):
        super().__init__(sc, rec)
        object.__setattr__(self, "_ob", ob)

    def _order(self, name):
        m = self._rec["rotation_mode"]
        return m if name == "rotation_euler" and m in EULER else "XYZ"

    def _what(self, name):
        return f"PoseBone '{self._rec['name']}'.{name}"

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        raise NotModelled("PoseBone.name", "renaming a bone is a modelling step (an armature's edit)")

    @property
    def id_data(self):
        return self._ob

    @property
    def bone(self):
        return self._ob.data.bones[self._rec["name"]]

    @property
    def parent(self):
        p = self.bone.parent
        return None if p is None else self._ob.pose.bones[p.name]

    @property
    def children(self):
        bones = self._ob.pose.bones
        return [bones[b.name] for b in self.bone.children]

    @property
    def constraints(self):
        return Constraints(self._sc, self._rec["constraints"], "bone")


class Armature(ID):
    __slots__ = ()
    STRUCT = "Armature"
    ID_TYPE = "ARMATURE"
    KIND = "armatures"
    PROPS = None

    @property
    def bones(self):
        return Bones(self._sc, self._rec["bones"], Bone, self)

    @property
    def edit_bones(self):
        raise NotModelled("Armature.edit_bones", "editing bones is a modelling step (an asset)")


class Bones(RecList):
    __slots__ = ()

    def __getitem__(self, k):
        if isinstance(k, str):
            r = self._sc._bone_index(self._args[0])[0].get(k)
            if r is None:
                raise KeyError(f'bpy_prop_collection[key]: key "{k}" not found')
            return self._h(r)
        return super().__getitem__(k)

    def get(self, k, default=None):
        r = self._sc._bone_index(self._args[0])[0].get(k)
        return default if r is None else self._h(r)

    def __contains__(self, k):
        if isinstance(k, str):
            return k in self._sc._bone_index(self._args[0])[0]
        return super().__contains__(k)


class Bone(Struct, IDProps):
    """A rest bone (Blender's `Bone`): every field the scene file keeps, read-only as in Blender outside edit mode."""

    __slots__ = ("_arm",)
    STRUCT = "Bone"
    PROPS = None

    def __init__(self, sc, rec, arm):
        super().__init__(sc, rec)
        object.__setattr__(self, "_arm", arm)

    def _what(self, name):
        return f"Bone '{self._rec['name']}'.{name}"

    @property
    def name(self):
        return self._rec["name"]

    @property
    def id_data(self):
        return self._arm

    @property
    def parent(self):
        n = self._rec["parent"]
        return None if n is None else self._arm.bones[n]

    @property
    def children(self):
        return [self._arm.bones[n] for n in self._sc._bone_index(self._arm)[1].get(self._rec["name"], ())]

    @property
    def children_recursive(self):
        out = []
        stack = self.children[::-1]
        while stack:
            b = stack.pop()
            out.append(b)
            stack.extend(b.children[::-1])
        return out


# --- constraints and modifiers -----------------------------------------------------------------------------------

class Constraint(Struct):
    """A constraint: `type`, `name` (unique in its stack), `target` and every property of its type by name."""

    __slots__ = ("_where",)
    TOP = frozenset({"mute", "influence", "subtarget"})

    def __init__(self, sc, rec, where):
        super().__init__(sc, rec)
        object.__setattr__(self, "_where", where)

    def _struct(self):
        return table().struct(self._tkey())

    def _tkey(self):
        return f"constraint/{self._where}/{self._rec['type']}"

    def _what(self, name):
        return f"constraint '{self._rec['name']}' ({self._rec['type']}).{name}"

    @property
    def type(self):
        return self._rec["type"]

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        stack = self._sc._stack_of(self._rec)
        n = unique_in([r["name"] for r in stack if r is not self._rec], v, self._default_name())
        self._rec["name"] = n
        self._rec["props"]["name"] = n

    def _default_name(self):
        return table().record(f"constraint/{self._where}/{self._rec['type']}")["name"]

    @property
    def target(self):
        if "target" not in self._schema():
            raise AttributeError(f"'{self._struct()}' object has no attribute 'target'")
        n = self._rec["target"]
        return None if n is None else self._sc.objects[n]

    @target.setter
    def target(self, v):
        if "target" not in self._schema():
            raise AttributeError(f"'{self._struct()}' object has no attribute 'target'")
        ref = self._sc._idref_of(v, "Object", f"{self._struct()}.target")
        self._rec["target"] = None if ref is None else ref["name"]
        self._rec["props"]["target"] = ref


class Constraints(RecList):
    """An object's or a pose bone's constraint stack."""

    __slots__ = ()

    def __init__(self, sc, recs, where):
        super().__init__(sc, recs, Constraint, where)

    def new(self, type):
        where = self._args[0]
        kind = f"constraint/{where}/{type}"
        if not table().has(kind):
            items = sorted(k.rsplit("/", 1)[1] for k in table().templates if k.startswith(f"constraint/{where}/"))
            raise TypeError(f'ObjectConstraints.new(): error with keyword argument "type" -  enum "{type}" not found '
                            f"in {tuple(items)}")
        rec = table().record(kind)
        rec["name"] = rec["props"]["name"] = unique_in([r["name"] for r in self._recs], rec["name"], rec["name"])
        self._recs.append(rec)
        self._sc._stacks[id(rec)] = self._recs
        return self._h(rec)

    def remove(self, c):
        i = self._index(c, f"constraint '{c.name}'")
        del self._recs[i]
        self._sc._forget(c._rec)

    def clear(self):
        for r in self._recs:
            self._sc._forget(r)
        del self._recs[:]

    def move(self, a, b):
        self._recs.insert(b, self._recs.pop(a))


class Modifier(Struct):
    __slots__ = ()

    def _struct(self):
        k = f"modifier/{self._rec['type']}"
        return table().struct(k) if table().has(k) else None

    def _what(self, name):
        return f"modifier '{self._rec['name']}' ({self._rec['type']}).{name}"

    @property
    def type(self):
        return self._rec["type"]

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        stack = self._sc._stack_of(self._rec)
        n = unique_in([r["name"] for r in stack if r is not self._rec], v, self._rec["type"].title())
        self._rec["name"] = self._rec["props"]["name"] = n

    def _store(self, name, raw):
        super()._store(name, raw)
        if name == "filepath" and self._rec["type"] == "MESH_CACHE":
            self._rec["file"] = self._sc._abspath(raw)


class Modifiers(RecList):
    __slots__ = ()

    def __init__(self, sc, recs):
        super().__init__(sc, recs, Modifier)

    def new(self, name, type):
        kind = f"modifier/{type}"
        if not table().has(kind):
            raise NotModelled(f"modifiers.new(type='{type}')", "no defaults recorded (rna_dump.py MODIFIERS)")
        rec = table().record(kind)
        rec["name"] = rec["props"]["name"] = unique_in([r["name"] for r in self._recs], name, type.title())
        self._recs.append(rec)
        self._sc._stacks[id(rec)] = self._recs
        return self._h(rec)

    def remove(self, m):
        i = self._index(m, f"modifier '{m.name}'")
        del self._recs[i]
        self._sc._forget(m._rec)


# --- data --------------------------------------------------------------------------------------------------------

class Mesh(ID):
    __slots__ = ()
    STRUCT = "Mesh"
    ID_TYPE = "MESH"
    KIND = "meshes"
    PROPS = None
    COMPUTED = {k: GEOMETRY for k in ("vertices", "edges", "polygons", "loops", "loop_triangles", "attributes",
                                      "uv_layers", "vertex_normals", "corner_normals", "polygon_normals",
                                      "color_attributes", "calc_loop_triangles", "from_pydata", "update",
                                      "materials", "texspace_location", "texspace_size")}

    @property
    def shape_keys(self):
        n = self._rec.get("shape_keys")
        return None if n is None else self._sc.shape_keys[n]


class Key(ID):
    __slots__ = ()
    STRUCT = "Key"
    ID_TYPE = "KEY"
    KIND = "shape_keys"
    PROPS = None

    @property
    def key_blocks(self):
        return RecList(self._sc, self._rec["blocks"], ShapeKey, self)

    @property
    def reference_key(self):
        return self.key_blocks.get(self._rec["reference_key"])

    @property
    def user(self):
        return self._sc._idref(self._rec["user"])


class ShapeKey(Struct):
    """A key block. `value` is kept inside [slider_min, slider_max]; slider_min stays 0.001 under slider_max and
    within -10, slider_max 0.001 over slider_min and within 10 (all in 32 bits), as Blender keeps them."""

    __slots__ = ("_key",)
    STRUCT = "ShapeKey"
    PROPS = None
    COMPUTED = {"data": GEOMETRY, "points": GEOMETRY, "normals_vertex_get": GEOMETRY, "normals_polygon_get": GEOMETRY,
                "normals_split_get": GEOMETRY}

    def __init__(self, sc, rec, key):
        super().__init__(sc, rec)
        object.__setattr__(self, "_key", key)

    def _what(self, name):
        return f"ShapeKey '{self._rec['name']}'.{name}"

    @property
    def id_data(self):
        return self._key

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        blocks = self._key._rec["blocks"]
        old = self._rec["name"]
        n = unique_in([b["name"] for b in blocks if b is not self._rec], v, "Key")
        self._rec["name"] = n
        for b in blocks:
            if b["relative_key"] == old:
                b["relative_key"] = n
        if self._key._rec["reference_key"] == old:
            self._key._rec["reference_key"] = n

    @property
    def relative_key(self):
        return self._key.key_blocks[self._rec["relative_key"]]

    @relative_key.setter
    def relative_key(self, v):
        if not isinstance(v, ShapeKey) or v._key is not self._key:
            raise TypeError("ShapeKey.relative_key: a key block of the same key")
        self._rec["relative_key"] = v.name

    def _set(self, name, v):
        r = self._rec
        lo, hi = num_in(r["slider_min"]), num_in(r["slider_max"])
        if name == "value":
            x = scalar("ShapeKey", name, self._schema()[name], v)
            r["value"] = num_out(f32(min(max(x, lo), hi)))
        elif name == "slider_min":
            x = scalar("ShapeKey", name, self._schema()[name], v)
            r["slider_min"] = num_out(f32(min(max(x, -10.0), f32(hi - 0.001))))
            self._clamp_value()
        elif name == "slider_max":
            x = scalar("ShapeKey", name, self._schema()[name], v)
            r["slider_max"] = num_out(f32(max(min(x, 10.0), f32(lo + 0.001))))
            self._clamp_value()
        else:
            super()._set(name, v)

    def _clamp_value(self):
        r = self._rec
        lo, hi = num_in(r["slider_min"]), num_in(r["slider_max"])
        r["value"] = num_out(min(max(num_in(r["value"]), lo), hi))


class Camera(ID):
    """A camera. Its angles follow its lens and sensor as Blender derives them (2 atan(sensor / 2 lens), in 32
    bits; `angle` is `angle_y` when the sensor fit is VERTICAL, else `angle_x`)."""

    __slots__ = ()
    STRUCT = "Camera"
    ID_TYPE = "CAMERA"
    KIND = "cameras"
    DERIVED = ("lens", "sensor_width", "sensor_height", "sensor_fit")

    def _store(self, name, raw):
        super()._store(name, raw)
        if name in self.DERIVED:
            g = self._rec["props"]
            lens = num_in(g["lens"])
            ax = f32(2.0 * math.atan(num_in(g["sensor_width"]) / (2.0 * lens)))
            ay = f32(2.0 * math.atan(num_in(g["sensor_height"]) / (2.0 * lens)))
            g["angle_x"], g["angle_y"] = ax, ay
            g["angle"] = ay if g["sensor_fit"] == "VERTICAL" else ax

    def _set(self, name, v):
        if name in ("angle", "angle_x", "angle_y"):
            raise NotModelled(f"Camera.{name}", "write the lens")
        super()._set(name, v)


class Light(ID):
    __slots__ = ()
    ID_TYPE = "LIGHT"
    KIND = "lights"

    def _struct(self):
        return table().struct(f"light/{self._rec['props']['type']}")

    @property
    def type(self):
        return self._rec["props"]["type"]

    @type.setter
    def type(self, v):
        if not table().has(f"light/{v}"):
            raise TypeError(f'bpy_struct: item.attr = val: enum "{v}" not found')
        new = table().record(f"light/{v}")["props"]
        old = self._rec["props"]
        for k in new:
            if k in old and k != "type":
                new[k] = old[k]
        new["type"] = v
        self._rec["props"] = new
        object.__setattr__(self, "_arr", None)
        self._sc._kept.discard(self)


class Curve(ID):
    __slots__ = ()
    ID_TYPE = "CURVE"
    KIND = "curves"
    COMPUTED = {"evaluated_get": SAMPLE}
    REFUSED = {"materials": "materials are not in the scene file"}

    def _struct(self):
        return self._rec["type"]

    def _tkey(self):
        return "curve"

    def _set(self, name, v):
        """`fill_mode` takes the items of the curve's dimensions; a change of `dimensions` maps the fill mode as
        Blender does (rna_defaults.json `rules.curve_dimensions`: 2D NONE -> 3D FULL, BOTH -> HALF and back)."""
        rule = table().rules["curve_dimensions"]
        g = self._rec["props"]
        if name == "fill_mode":
            g["fill_mode"] = scalar(self._struct(), name, self._schema()[name], v, rule["fill_items"][g["dimensions"]])
            return
        if name == "dimensions":
            old = g["dimensions"]
            new = scalar(self._struct(), name, self._schema()[name], v)
            if new != old:
                g["fill_mode"] = rule["after"][f"{old}->{new}"][g["fill_mode"]]
            g["dimensions"] = new
            return
        super()._set(name, v)

    @property
    def splines(self):
        return Splines(self._sc, self._rec["splines"], Spline, self)

    @property
    def shape_keys(self):
        n = self._rec.get("shape_keys")
        return None if n is None else self._sc.shape_keys[n]


class Splines(RecList):
    __slots__ = ()

    def new(self, type):
        kind = f"spline/{type}"
        if not table().has(kind):
            raise TypeError(f'enum "{type}" not found in (\'POLY\', \'BEZIER\', \'NURBS\')')
        rec = table().record(kind)
        self._recs.append(rec)
        return self._h(rec)

    def remove(self, s):
        del self._recs[self._index(s, "spline")]
        self._sc._forget(s._rec)

    def clear(self):
        for r in self._recs:
            self._sc._forget(r)
        del self._recs[:]


POINT_ATTRS = {"co": ("co", 4), "radius": ("radius", 1), "tilt": ("tilt", 1), "weight_softbody": ("weight", 1)}
BEZIER_ATTRS = {"co": ("co", 3), "handle_left": ("handle_left", 3), "handle_right": ("handle_right", 3),
                "radius": ("radius", 1), "tilt": ("tilt", 1), "weight_softbody": ("weight", 1)}


class Spline(Struct):
    __slots__ = ("_cu",)
    STRUCT = "Spline"

    def __init__(self, sc, rec, cu):
        super().__init__(sc, rec)
        object.__setattr__(self, "_cu", cu)

    @property
    def id_data(self):
        return self._cu

    @property
    def type(self):
        return self._rec["type"]

    @type.setter
    def type(self, v):
        scalar("Spline", "type", self._schema()["type"], v)
        self._rec["type"] = self._rec["props"]["type"] = v

    @property
    def points(self):
        if self._rec["type"] == "BEZIER":
            return Points(self._sc, [], SplinePoint, self, POINT_ATTRS, "spline_point")
        return Points(self._sc, self._rec["points"], SplinePoint, self, POINT_ATTRS, "spline_point")

    @property
    def bezier_points(self):
        if self._rec["type"] != "BEZIER":
            return Points(self._sc, [], BezierPoint, self, BEZIER_ATTRS, "bezier_point")
        return Points(self._sc, self._rec["bezier_points"], BezierPoint, self, BEZIER_ATTRS, "bezier_point")

    def _count(self):
        g = self._rec["props"]
        if "point_count_u" in g:
            g["point_count_u"] = len(self._rec["bezier_points"] if self._rec["type"] == "BEZIER"
                                     else self._rec["points"])


class Points(RecList):
    """A spline's points: `add(n)` (Blender's new points' values), `foreach_get` / `foreach_set` in Blender's flat
    layouts (`co` 4 a point, 3 a Bezier point)."""

    __slots__ = ()

    def _h(self, rec):
        return self._sc._handle(rec, self._cls, self._args[0])

    def add(self, count=1):
        self._recs.extend(table().record(self._args[2]) for _ in range(count))
        self._args[0]._count()

    def foreach_get(self, attr, buf):
        key, k = self._attr(attr)
        n = len(self._recs)
        a = np.array([num_in(x) for r in self._recs for x in (r[key] if k > 1 else (r[key],))], np.float64)
        _fill(buf, a, n * k, attr)

    def foreach_set(self, attr, seq):
        key, k = self._attr(attr)
        n = len(self._recs)
        a = np.asarray(seq, np.float64).reshape(-1)
        if a.size != n * k:
            raise RuntimeError(f"internal error setting the array: {attr} takes {n * k} values, not {a.size}")
        a = a.astype(np.float32).astype(np.float64).reshape(n, k)
        for r, row in zip(self._recs, a.tolist()):
            r[key] = row if k > 1 else row[0]
        for r in self._recs:
            self._sc._drop_kept(r)

    def _attr(self, attr):
        m = self._args[1]
        if attr not in m:
            raise NotModelled(f"points.foreach_*('{attr}')", f"the scene file keeps {sorted(m)}")
        return m[attr]


def _fill(buf, a, n, what):
    """Blender's foreach_get: the buffer (a numpy array or a list) holds exactly the values."""
    size = buf.size if isinstance(buf, np.ndarray) else len(buf)
    if size != n:
        raise RuntimeError(f"internal error setting the array: {what} has {n} values, the buffer {size}")
    if isinstance(buf, np.ndarray):
        buf[...] = a.reshape(buf.shape)
    else:
        buf[:] = a.tolist()


class SplinePoint(Struct):
    __slots__ = ("_sp",)
    STRUCT = "SplinePoint"
    PROPS = None
    ALIAS = {"weight_softbody": "weight"}
    REFUSED = {"weight": "the NURBS weight is co[3]; the scene file's `weight` is weight_softbody",
               "select": "not in the scene file", "hide": "not in the scene file"}

    def __init__(self, sc, rec, sp):
        super().__init__(sc, rec)
        object.__setattr__(self, "_sp", sp)

    def _raw(self, name):
        name = self.ALIAS.get(name, name)
        return (self._rec[name], True) if name in self._rec else (None, False)

    def _store(self, name, raw):
        self._rec[self.ALIAS.get(name, name)] = raw


class BezierPoint(SplinePoint):
    __slots__ = ()
    STRUCT = "BezierSplinePoint"
    REFUSED = {"select_control_point": "not in the scene file", "select_left_handle": "not in the scene file",
               "select_right_handle": "not in the scene file", "hide": "not in the scene file"}


# --- collections, markers, the scene -----------------------------------------------------------------------------

class Collection(ID):
    __slots__ = ()
    STRUCT = "Collection"
    ID_TYPE = "COLLECTION"
    KIND = "collections"
    PROPS = None

    @property
    def objects(self):
        return CollObjects(self._sc, self)

    @property
    def children(self):
        return CollChildren(self._sc, self)

    @property
    def all_objects(self):
        seen, out = set(), []
        stack = [self]
        while stack:
            c = stack.pop()
            for n in c._rec["objects"]:
                if n not in seen:
                    seen.add(n)
                    out.append(self._sc.objects[n])
            stack.extend(list(c.children)[::-1])
        return out

    @property
    def name(self):
        return self._rec["name"]

    @name.setter
    def name(self, v):
        if self._rec is self._sc._doc["collections"][0]:
            raise AttributeError('bpy_struct: attribute "name" from "Collection" is read-only')
        self._sc._rename(self, v)


class CollObjects:
    __slots__ = ("_sc", "_c")

    def __init__(self, sc, c):
        self._sc = sc
        self._c = c

    def __iter__(self):
        return (self._sc.objects[n] for n in list(self._c._rec["objects"]))

    def __len__(self):
        return len(self._c._rec["objects"])

    def __getitem__(self, k):
        names = self._c._rec["objects"]
        if isinstance(k, int):
            return self._sc.objects[names[k]]
        if k in names:
            return self._sc.objects[k]
        raise KeyError(f'bpy_prop_collection[key]: key "{k}" not found')

    def get(self, k, default=None):
        return self._sc.objects[k] if k in self._c._rec["objects"] else default

    def __contains__(self, k):
        n = k if isinstance(k, str) else k.name
        return n in self._c._rec["objects"]

    def keys(self):
        return list(self._c._rec["objects"])

    def link(self, ob):
        if ob.name in self._c._rec["objects"]:
            raise RuntimeError(f"Object '{ob.name}' already in collection '{self._c.name}'")
        self._c._rec["objects"].append(ob.name)
        ob._rec["collections"].append(self._c.name)

    def unlink(self, ob):
        if ob.name not in self._c._rec["objects"]:
            raise RuntimeError(f"Object '{ob.name}' not in collection '{self._c.name}'")
        self._c._rec["objects"].remove(ob.name)
        ob._rec["collections"].remove(self._c.name)


class CollChildren:
    __slots__ = ("_sc", "_c")

    def __init__(self, sc, c):
        self._sc = sc
        self._c = c

    def __iter__(self):
        return (self._sc._collection(n) for n in list(self._c._rec["children"]))

    def __len__(self):
        return len(self._c._rec["children"])

    def __getitem__(self, k):
        names = self._c._rec["children"]
        if isinstance(k, int):
            return self._sc._collection(names[k])
        if k in names:
            return self._sc._collection(k)
        raise KeyError(f'bpy_prop_collection[key]: key "{k}" not found')

    def get(self, k, default=None):
        return self._sc._collection(k) if k in self._c._rec["children"] else default

    def __contains__(self, k):
        n = k if isinstance(k, str) else k.name
        return n in self._c._rec["children"]

    def keys(self):
        return list(self._c._rec["children"])

    def link(self, c):
        if c.name in self._c._rec["children"]:
            raise RuntimeError(f"Collection '{c.name}' already in collection '{self._c.name}'")
        self._c._rec["children"].append(c.name)
        self._sc._layer_collection(c.name)

    def unlink(self, c):
        if c.name not in self._c._rec["children"]:
            raise RuntimeError(f"Collection '{c.name}' not in collection '{self._c.name}'")
        self._c._rec["children"].remove(c.name)


class Marker(Struct):
    __slots__ = ()
    STRUCT = "TimelineMarker"
    PROPS = None

    @property
    def camera(self):
        n = self._rec["camera"]
        return None if n is None else self._sc.objects[n]

    @camera.setter
    def camera(self, v):
        ref = self._sc._idref_of(v, "Object", "TimelineMarker.camera")
        self._rec["camera"] = None if ref is None else ref["name"]


class Markers(RecList):
    """The scene's timeline markers (names need not be unique: `[name]` is the first)."""

    __slots__ = ()

    def new(self, name, frame=0):
        rec = table().record("marker")
        rec["name"] = name
        rec["frame"] = int(frame)
        self._recs.append(rec)
        return self._h(rec)

    def remove(self, m):
        del self._recs[self._index(m, "marker")]
        self._sc._forget(m._rec)

    def clear(self):
        for r in self._recs:
            self._sc._forget(r)
        del self._recs[:]


SCENE_FIELDS = {"frame_start", "frame_end", "frame_step", "frame_current", "use_preview_range",
                "frame_preview_start", "frame_preview_end"}


SETTINGS = {"view_settings": "ColorManagedViewSettings", "display_settings": "ColorManagedDisplaySettings",
            "sequencer_colorspace_settings": "ColorManagedSequencerColorspaceSettings", "eevee": "SceneEEVEE",
            "display": "SceneDisplay", "unit_settings": "UnitSettings"}


class SceneID(ID):
    """The scene datablock (`bpy.context.scene`): frames, camera, markers, its collection, custom properties, its
    world; its settings as the scene file keeps them (`render`, `view_settings`, `display_settings`,
    `sequencer_colorspace_settings`, `eevee`, `display`: read and written by name, checked by the RNA table)."""

    __slots__ = ()
    STRUCT = "Scene"
    ID_TYPE = "SCENE"
    KIND = "scenes"
    PROPS = None
    COMPUTED = {"frame_set": SAMPLE, "frame_current_final": SAMPLE}
    REFUSED = {k: "not in the scene file" for k in
               ("cycles", "node_tree", "rigidbody_world", "view_layers", "sequence_editor",
                "tool_settings", "cursor")}

    def __getattr__(self, name):
        st = SETTINGS.get(name)
        if st is not None:
            rec = self._rec.get(name)
            if rec is None:
                raise NotInScene(f"Scene.{name}")
            if self.HOOKED and self._sc.before_read is not None:
                self._sc._reading()
            return self._sc._handle(rec, Nested, st)
        return super().__getattr__(name)

    @property
    def world(self):
        n = self._rec.get("world")
        return None if n is None else self._sc.worlds[n]

    @world.setter
    def world(self, v):
        ref = self._sc._idref_of(v, "World", "Scene.world")
        self._rec["world"] = None if ref is None else ref["name"]

    def _raw(self, name):
        r = self._rec
        if name in SCENE_FIELDS:
            return r[name], True
        extra = r.get("extra", {})
        return extra.get(name), name in extra

    def _store(self, name, raw):
        if name in SCENE_FIELDS:
            self._rec[name] = raw
        else:
            self._rec.setdefault("extra", {})[name] = raw

    @property
    def name(self):
        return self._rec["name"]

    @property
    def camera(self):
        n = self._rec["camera"]
        return None if n is None else self._sc.objects[n]

    @camera.setter
    def camera(self, v):
        ref = self._sc._idref_of(v, "Object", "Scene.camera")
        self._rec["camera"] = None if ref is None else ref["name"]

    @property
    def timeline_markers(self):
        return Markers(self._sc, self._rec["markers"], Marker)

    @property
    def collection(self):
        return self._sc._handle(self._sc._doc["collections"][0], Collection)

    @property
    def objects(self):
        return self._sc._scene_objects()

    @property
    def render(self):
        return self._sc._handle(self._rec, Render)


RENDER_FIELDS = {"fps", "fps_base", "frame_map_old", "frame_map_new"}


class Render(Struct):
    __slots__ = ()
    STRUCT = "RenderSettings"
    PROPS = None

    def _raw(self, name):
        r = self._rec
        g = r.get("render", {})
        if name in g:
            return g[name], True
        if name in RENDER_FIELDS:
            return r[name], True
        return None, False

    def _store(self, name, raw):
        if name in RENDER_FIELDS:
            self._rec[name] = raw
        self._rec.setdefault("render", {})[name] = raw


class World(ID):
    """A world: its settings by name (`props`), `use_nodes`, `color`; its node graph is the record's `tree` (bake_lit's
    graph format), not handles (NotModelled: `node_tree`)."""

    __slots__ = ()
    STRUCT = "World"
    ID_TYPE = "WORLD"
    KIND = "worlds"
    TOP = frozenset({"use_nodes", "color"})
    REFUSED = {"node_tree": "a world's graph is the scene file's `tree` record (bake_lit's format), not handles"}


class Material(ID):
    """A material as the scene file keeps it: its name, `use_nodes`, ID properties (its settings and graph are the
    parts' captures: NotModelled here)."""

    __slots__ = ()
    STRUCT = "Material"
    ID_TYPE = "MATERIAL"
    KIND = "materials"
    PROPS = None
    REFUSED = {"node_tree": "a material's graph is the part's capture, not handles"}


mutating(Constraints, "new", "remove", "clear", "move")
mutating(Modifiers, "new", "remove")
mutating(Splines, "new", "remove", "clear")
mutating(Points, "add", "foreach_set")
mutating(CollObjects, "link", "unlink", subject=lambda self, ob: (self._c._rec, ob._rec))
mutating(CollChildren, "link", "unlink", subject=lambda self, c: (self._c._rec, c._rec))
mutating(Markers, "new", "remove", "clear")
