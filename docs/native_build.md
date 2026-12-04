# The native build: `mk build` without Blender

`mk build` runs its stages inside Blender and then walks every frame to bake what mkr draws. After the solvers moved to
the card (docs/build_speed.md) all that is left of a build's time is Blender's Python posing and keying the cast and
Blender's dependency graph evaluating the scene frame by frame (15 to 23 ms a frame change, several walks a build): a
change to one cast member is 438 s on the bench. This is the plan to take Blender out of that, layer by layer, each
layer proved against Blender before anything switches to it. Update the status of each layer as it lands.

## What stays in Blender

Modelling: sets, props, text geometry and the import of a model are made with Blender's tools, once, and kept as
assets. Blender's own cloth simulation (`[cloth.<cast>]`). Everything else of a build is to run without it.

## The layers

| Layer | What | Proof | Status |
|---|---|---|---|
| 1 | **The evaluator** (`mkr/mkr-rig`): a saved scene's bones, objects, shape keys, cameras and curve points on every frame, from a scene file | every value of the bench scene on every frame against Blender's own evaluation (the truth dump) | on the bench: everything IK does not move within 2e-5 on all 3101 frames (bones 8.2e-6, objects 9.7e-6; 2e-4 beyond 50 m, Blender's own 32-bit steps there); IK bones within 5.4e-4 near the origin; 1.5 s on 12 cores where Blender walks them in 69 s ("The evaluator" below). Other scenes: in work |
| 2 | **The walks**: the bake's per-frame rows and by-frame meshes, the sim's sampling, the cameras' searches, the checks, read from the evaluator instead of from Blender's frame changes | the bake's arrays against a Blender bake's; mkr's frames against the reference frames | the bake's rows: written natively, the bench's `bake.json` byte for byte Blender's and every row within one 32-bit step, 0.7 s ("Layer 2: the bake's per-frame rows" below); by-frame meshes, the bake stage calling it, the stages' own walks: in work |
| 3 | **The stages**: pose, perform, moves, motion, marionette, stepped, shots and the rest keying a native scene, the assets taken from a cache | the native scene against the one Blender's stages make, stage by stage; frames | open: ported to a narrow scene interface with two backends, Blender's and the native one (`~/mk-scratch/native/specs/api_by_stage.md` measured both ways: a port changes about 1,600 lines in 45 modules; a native scene answering the unchanged code would need 419 attributes with Blender's behaviour and 663 more by reflection) |
| 4 | **The cutover**: the native build is `mk build`; Blender's is the reference a parity test runs | the suite; the bench's times | open |

## Conventions (binding for every module of `mkr-rig`)

- Blender 4.2.3 is the reference: `~/blender-portable/blender-4.2.3-linux-x64/blender`, run ONLY through
  `~/mk-scratch/native/bin/bl ARGS` (it lets one Blender run at a time: memory). A truth case is whatever that Blender
  computes; where its documentation and its numbers disagree, the numbers win.
- 64-bit floats in the evaluator; glam's types through `crate::math` (`DMat4`, `DQuat`, `DVec3`). A matrix is as
  Blender's: column vectors, the translation in the last column. Files and test cases hold a matrix as 16 numbers in
  row-major order (`[x for row in M for x in row]` of a Python `Matrix`); a quaternion as Blender's `(w, x, y, z)`
  (`math::quat_wxyz`, `math::wxyz` at the boundary: glam's is `(x, y, z, w)`). Angles in radians. Frames are Blender's
  frame numbers (floats).
- A module is pure: functions of their arguments, no I/O (but `scene` and `truth`, which read files), no globals, no
  `unsafe`. An input the module does not implement is an `Err` naming it (a constraint's mode, a curve's easing),
  NEVER a silent guess.
- Blender computes in 32-bit floats: a case agrees when every matrix entry is within 2e-5 of Blender's (metres and
  unit vectors; 1e-4 where a module says why: an iterative solve). Say in the module's doc comment where ours differs
  from Blender's and by how much.
- Tests: `mkr/mkr-rig/tests/<module>.rs` (`#![cfg(feature = "<module>")]`) reads cases from
  `mkr/mkr-rig/tests/data/<module>/*.json` (each file under 300 KB), which `mkr/mkr-rig/tests/blender/<module>_cases.py`
  wrote from Blender (run with `bl -b --factory-startup --python THAT.py -- OUTDIR`; seeded, so it writes the same
  cases again). Cases cover every option the module takes, at awkward values (negative scale, 180 degree turns, an
  influence of 0.3), not only the bench's settings.
- Build and test one module alone: `cd mkr && CARGO_TARGET_DIR=~/mk-scratch/native/target/<you> cargo test -p mkr-rig
  --no-default-features --features <module> --offline`. Only crates already in `mkr/Cargo.lock` (no new dependency).
- No project, character or product names in code, tests or docs. Bone names in test data are made up.

## The bench

`~/mk-scratch/perf/bench13/proj/build/stars_calling.blend` (read-only; `~/mk-scratch/perf/bench13/README.md`): 624
objects, 19 armatures with 4893 bones (all quaternion), 31 million keyframes (linear 29.2 M, constant 2.0 M, Bezier
17.7 k; constant extrapolation; no curve modifiers, no NLA), frames 1 to 3101 at 60 fps. Its inventory is
`~/mk-scratch/native/ref/inventory_bench13.json` (made by `~/mk-scratch/native/inventory.py`). What it holds that an
evaluator must reproduce:

- bone constraints: Transformation 238 (local to local, add), Copy Transforms 238 (pose to pose), Limit Rotation 130
  (owner local), IK 130 (chains of 1, 2 and 3 bones; 26 with a pole; `lock_ik` on 26 bones, `use_ik_limit` on 26;
  their influences keyed), Damped Track 104 (muted, influence 0), Locked Track 26, Copy Rotation 26 (world, from an
  empty), Copy Location 26 (world, `head_tail` 1); object constraints: Damped Track 6;
- parents: an object 518, a bone 50; rotation modes: bones quaternion, objects Euler XYZ 553 and quaternion 71;
- drivers: 204 shape key values and 18 material node values, each a scripted expression that is one variable (a
  single property);
- curves: 37 (poly splines with a bevel; 2892 keyed point coordinates; 4 hook modifiers); meshes: 13 armature
  modifiers, 6 mesh caches; `hide_render` keyed on 195 objects; 25 cameras.

## The truth dump

`~/mk-scratch/native/truth/<name>/`: `truth.json` and raw little-endian `float32` files it names, each with its shape:
`frames` (the frame numbers); per armature its bones' names and `pose_bone.matrix` (armature space) `[F, B, 16]`;
every object's `matrix_world` `[F, N, 16]` and `hide_render` `[F, N]`; per shape-key datablock its blocks' values
`[F, K]`; per camera its lens, shifts, sensor and clip ends `[F, 6]`; per curve its points' evaluated coordinates
`[F, P, 4]`. `mkr-rig`'s `truth` module reads it.

## The scene file

Everything of a saved scene the evaluator needs to compute every bone, object, shape key value, camera and curve point
on every frame without Blender. `bl -b SCENE.blend --python mkmmd/blender/scene_dump.py -- OUTDIR` (or
`scene_dump.dump(OUTDIR)` inside Blender) writes a folder: `scene.json` (the structure) and the raw little-endian
arrays it names under `arrays`, each `{file, dtype, shape}`. `mkr-rig`'s `scene` module reads it (`Scene::read`).

- Keys: every F-curve's keys (actions', NLA strips' own, drivers') in `key_frame.f32`, `key_value.f32` `[N]` and
  `key_interp.u8` `[N]` (Blender's interpolation codes, the table in `enums`); a curve's keys are
  `keys: [start, count]` of its entry in `fcurves`. Only a curve with a key neither constant nor linear also has rows
  from its `ext` start in `key_ext.f32` `[M, 7]` (handle left x, y, handle right x, y, back, amplitude, period) and
  `key_ext.u8` `[M, 3]` (handle left type, handle right type, easing). Values are Blender's 32-bit floats as stored.
  An F-curve of baked samples (`sampled`) has its samples as linear keys.
- `fcurves`: per curve its data path, array index, extrapolation, mute, group, keys, ext and modifiers (generic), and
  `discrete`, `integer`: its DISCRETE_VALUES and INT_VALUES flags, which RNA does not show but which change its values
  (`keyframe_insert` sets INT on an integer property, both on a boolean or enum; `fcurves.new` sets none: a value
  written to an integer property is then truncated). The dump measures them with `FCurve.evaluate` inside the first
  segment whose keys differ and whose left key is not constant (discrete: the value holds the left key's; integer:
  discrete or integral); `false` on a float property, `null` where they make no difference (no such segment) or the
  path does not resolve on the action's first user. The bench: 14955 curves false, 234 `hide_*` curves (all keys
  constant) null.
  `actions`: name, `id_root`, frame range, `use_frame_range`, `use_cyclic`, its curves by index.
- `anim`: per datablock with animation data (`owner`: its `bpy.data` collection, name, and `embedded: "node_tree"`
  for a material's or world's node tree): its action by name, `action_blend_type`, `action_extrapolation`,
  `action_influence`, `use_nla`, `use_tweak_mode`; NLA tracks bottom to top (name, mute, solo) with their strips
  (type, action, frame and action ranges, scale, repeat, blend type and in/out, extrapolation, influence and
  `use_animated_influence`, strip time, reverse, mute, sync length, their own curves by index, modifiers, a meta
  strip's strips, and every simple property in `props`); drivers (its F-curve by index: path, index, keys and
  modifiers that map the driver's value; type, expression, `use_self`; variables with their type and targets: id,
  data path, bone, transform type and space, rotation mode, and for a single property the value it resolved to when
  dumped).
- `objects` (every object of the file, `in_scene` for the scene's): type, data's name, parent, `parent_type`,
  `parent_bone`, `parent_vertices`, `matrix_parent_inverse`, rotation mode, location, every rotation, scale, the
  deltas, `hide_render`, `hide_viewport`, `matrix_world` as saved, collections, constraints and modifiers in order,
  ID properties (`custom`, and beside every `custom` the hard ranges a write to a numeric one clamps to:
  `custom_ranges: {name: [min, max]}` from its UI data, and its UI default, which the NLA takes for a channel nothing
  plays: `custom_defaults: {name: value}`, a scalar or an array), every simple property (`props`), and an armature
  object's `pose`: `ik_solver`,
  `ik_param`, per pose bone its rotation mode, channels, `lock_ik_*`, `use_ik_limit_*`, `ik_min/max_*`,
  `ik_stiffness_*`, `ik_stretch`, the iTaSC weights, constraints in order and ID properties.
- `armatures`: `pose_position` and per bone (parents first) its parent, head and tail (parent-relative and
  armature space), length, `matrix` (3x3) and `matrix_local`, `use_connect`, `use_inherit_rotation`,
  `inherit_scale`, `use_local_location`, `use_relative_parent`, `use_deform`, `bbone_segments`.
- `shape_keys`: per key datablock its user, `use_relative`, reference key, `eval_time` and blocks (name, value, slider
  range, `relative_key`, mute, interpolation, vertex group); `meshes`: name, shape keys, vertex count.
- `curves`: settings generically (`bevel_depth`, `extrude`, `dimensions`, resolution, twist...), splines (type,
  generic settings, points `(x, y, z, w)` with radius, tilt and weight, Bezier points with handles and their types);
  `cameras` and `lights` generically (a camera's `dof` nested).
- `scene`: frame range and step, current frame, fps and `fps_base`, time remapping, preview range, camera, markers
  (frame, camera); `collections` with their children, objects and hide flags; view layers' layer collections.
- Generic (a constraint, a modifier, an F-curve modifier, a camera, curve settings, an object's `props`): every
  property in `bl_rna.properties` with a simple value: booleans, integers, floats, strings, enums (a flag enum a
  list), arrays flattened (a matrix row-major), a datablock `{"id_type", "name"}` or `null`, a nested settings struct
  as an object (to a depth of 2: 3 for modifiers, 1 for curve and light settings, none for an object's `props`), and
  the collections `targets`, `control_points`, `curves`, `points` (an Armature constraint's targets, an envelope's
  points, a falloff curve's maps). A float that is not finite is
  the string `"inf"`, `"-inf"` or `"nan"`. Rust reads these through `scene::Generic` (`f64`, `bool`, `str`, `mat4`,
  `id`, `nested`...), whose `Err` names the thing and the missing key.

Not dumped: geometry (mesh vertices, shape key blocks' vertex data, a mesh cache's frames: the file is named), the
file's other scenes, materials' and node trees' static values (only their animation and drivers; a driver's target
value is dumped), physics and particles, bone collections and custom shapes, B-Bone shape settings past
`bbone_segments`, a bevel profile's points, keyframe types and selection. Names are assumed unique per datablock kind
(the dump fails on linked duplicates).

The bench (`~/mk-scratch/native/scenes/bench13/`): 306 MB (`scene.json` 30 MB; 31.2 M keys, 288 k with handles,
15189 F-curves, 481 animation data); the dump takes 4 to 6 s once the file is open (10 s to 56 s with Blender's start
and the file's load, as the cache has it); `Scene::read` 0.2 s (release, warm cache). Its counts equal the inventory's
(`cargo test --release -p
mkr-rig --no-default-features --features scene --test scene -- --ignored`).

## The evaluator

`mkr-rig`'s modules, each a pure piece proved alone against cases recorded from Blender (`tests/blender/<module>_cases.py`
writes `tests/data/<module>/`), then wired:

| Module | What | Largest difference from Blender in its cases |
|---|---|---|
| `fcurve` | an F-curve at a frame: constant, linear and Bezier keys, both extrapolations, the rounding flags | 3.4e-6 of the value range |
| `nla` | NLA tracks: which strip plays, its time, influence and blend, the action on top, the defaults | 9.5e-7 |
| `anim` | the property store: every animated or driven property as a slot; curves, the NLA, property drivers and their expressions; the value as Blender's setter stores it (clamped, 32-bit, truncated integers) | 4.2e-7 |
| `bone`, `conspace` | a pose bone's matrix from its parent and channels; the constraint spaces; the influence blend | 1.7e-6 |
| `object` | an object's matrix: channels, deltas, object and bone parents; cameras' projections | 4.7e-6 |
| `con_copy`, `con_track` | Copy Transforms, Rotation, Location, Transformation; Limit Rotation, Damped, Locked Track, Track To | 4.7e-6, 1.1e-5 |
| `ik` | Blender's standard IK (selectively damped least squares, its stopping rule, locks, limits, the pole, the influence inside the solve) | 1.4e-4 a matrix entry near the origin; Blender's own answer moves 4.2e-4 when a rig is moved 430 m out |
| `shapes`, `curve`, `values` | drivers' variables and shape key values; curve points and hooks; the outputs that are not matrices | 4.6e-6; the bench's every value within 1.2e-7 |
| `eval` | the evaluator: a dependency order at bone granularity (objects, bones, IK trees), built once; a frame allocates nothing | the small cases 1.8e-6 |

`mkr-rig check SCENE TRUTH [--frames A:B[:STEP]] [--worst N]` evaluates a scene file on all cores and compares every
value with a truth dump, by family (bones, objects, each split by whether IK moves them and by distance from the origin,
`hide_render`, shape keys, cameras, curve points, influences), lists the worst and every `Unsupported`, and exits 1
beyond tolerance. `mkr-rig time SCENE` evaluates only. The bench (624 objects, 4893 bones, 31 M keys, 3101 frames):
reading the scene 0.19 s, building the evaluator 0.08 s, evaluating 1.5 s on 12 cores (8.5 s on one: half of it the 130
IK trees); Blender's frame change is 23 to 26 ms, 69 s for the bake's walk and 186 s over a build's 78,569 frame changes.

What differs from Blender and why: beyond 50 m from the origin a constrained bone passes through world space in
Blender's 32-bit floats (the bench's rigs at 100, 400 and 430 m: at most 6.3 float steps); an iterative IK solve stops
where its last step fell under a threshold, so two correct solvers part by up to that step, and a constraint near its
degenerate line downstream multiplies it (the bench's worst: a forearm 1e-4 off, a Locked Track near its locked line, a
Limit Rotation, the wrist 8.2e-3 off on one rig 100 m out).

## Layer 2: the bake's per-frame rows (`mkr-rig`'s `bakerows`)

Every row the bake stage's frame walk writes into bake.bin, and the records of bake.json that come from the walk,
computed from a scene's values frame by frame instead of Blender's frame changes (specs/bake.md (b)): `joints/*`,
`nodes/*`, `shown/*`, `morphs/*`, `cameras/*`, `camera_clip/*`, `tints/*`, the lit section's `meshes/*/matrix`,
`/shown`, `/morph_values`, `/object_attrs/*`, `lit.cameras/*`, `lit.lights/*`, `lit.anim/*`, `lit.points/*`,
`lit.objects/*`; `objects[].shows`, `blocks[].shows`, `lit.left_out[].shows`, the `per_frame` marks, every
`frames: 1 | n`, which meshes have a `shown` row, `lit.points[].errors`.

- **Frames** (`bakerows::Frames`): where the values come from, per thread a `Frame` and a scratch state
  (`new_frame`, `state`, `frame(state, frame, out)`): Blender's truth dump (`TruthFrames`: matrices, bones,
  `hide_render`, shape keys, cameras, curve points from the dump; the slots, custom properties, node sockets and a
  camera's depth of field, from `anim::Animation` on the scene) or the evaluator (`Evaluator::new_frame`, `state`,
  `eval_with`: the same shape; its `impl` is to be added once `eval` lands).
- **Plan** (`bakerows::Plan`): which rows, and where each value comes from in the scene. `Plan::from_bake(dir,
  scene, anim, bone_names)` reads it off an existing bake by the names bake.json gives (Blender still writes the
  static part and the names): armatures and their bones in the bake's order with `matrix_local⁻¹`; meshes of the glb
  (world-space vertices or not, shape keys by the mesh DATA's key datablock); cameras; the lit meshes (by-frame or
  not, `always` = `mk_aspect` and no `hide_render` keys, the shape keys that move them, their OBJECT attributes);
  points (`Vector((x, y, z))`, `obj(NAME).loc`, `bone(NAME, ARMATURE).head|tail`, a curve's
  `splines[s].points[i]`); lights; lit cameras with a focus object; animated sockets (the F-curve path among the
  owner's animation: the one naming the socket, else the node's only animated one); lit objects; tints. A value is
  `Src::Const` (the scene's stored value), `Src::Slot` (`Frame::slots`) or, when the plan is made without the property
  store and the property is animated, `Src::Unfed` (its rows are copied from the source bake and the report names
  them). `bone_names`: the semantic and PMX names of mk's query namespace resolved by the caller
  (`mkmmd.core.bonemap`). A plan can also be made by hand (`tests/bakerows.rs`).
- **Writer** (`bakerows::write(plan, scene, frames, src_bake, out_bake) -> Report`): every row in float64 as
  bake.py and bake_lit.py compute it (`gl`, `affine`, the joints `gl(W P B⁻¹ W⁻¹)`, a world-space mesh's
  `gl(W_k) gl(W_0)⁻¹`, a by-frame mesh's lit matrix on a hidden frame the last shown frame's (the first shown
  one's before it), `1 − hide_render` or `always`, the shape keys `[1:]` or the moving ones times not muted, lights'
  axes and sizes, the focus distance `|z·(camera − target)|`, points `A p` with NaN off their frames), stored as
  float32. The held-once calls are the bake's: `allclose(m, m[:1], atol=1e-7)` on the float64 matrices (nodes, lit
  matrices, lit objects), `allclose` with its defaults on the float32 rows of lights, sockets and object attributes;
  a `shown` row of a mesh shown on every frame is left out. Frames in parallel (rayon, blocks of 32 frames): the
  joints (two thirds of bake.bin) are written straight to their offsets as they come, the rest into a scratch row a
  frame, then laid out in the source bake's order (so a bake from the same values is byte-for-byte Blender's
  bake.json). The static files (lit.bin, scene.glb, the LUTs, images; reflinked on btrfs) and the by-frame geometry
  of bake.bin (`bakerows::by_frame_geometry`, where the `curvemesh` and `meshcache` pieces will be called; lit.bin's
  by-frame geometry and both `frames` lists likewise) are copied from the source bake and named in the report.
- **What is an `Err`**: freezes, point rings, screen type, instances; a node's `vertices` other than `world`/`local`;
  a lit mesh kind other than static, skinned, by-frame; an Attribute node of type other than OBJECT, or an attribute
  found neither in the object's nor its data's custom properties or properties (a mesh's own RNA properties are not
  dumped); a light type other than point, sun, spot, area; a point expression of another form, a `bone()` without its
  armature, a bone name neither the bone's own nor resolved by `bone_names` nor a PMX name, a Bezier spline's
  `points`; an animated socket the scene's paths cannot single out; a value not animated whose stored value the
  scene file lacks (a socket's); a name the scene lacks; the frames lacking an object the plan reads (layout, slots);
  a plan of another clip than the source bake's.
- **Proof** (the bench, 2741 frames, frames from the truth dump, slots from `anim`): `python -m mkmmd.bakediff`
  against Blender's bake: SAME within 1e-5, 31652 entries (31630 equal, 22 within); bake.json byte-for-byte
  Blender's (every offset, `frames`, `per_frame` mark, `shows`, `shown` row the same); bake.bin the same size
  (990,764,764 bytes). Largest differences: `joints/N_space_arm` 3.8e-6 (frame 801, `m[2][3]` at 33.2 m: one float32
  step; 1.9 % of joint floats differ by a step: numpy's inverse and product against glam's), `nodes/R_skip_mesh0`
  1.2e-7 (a world-space mesh's motion since frame0, one step), `lit.points/x39a` 1.2e-7 (a bone's tail: mathutils
  computes it in float32); every other family bit-for-bit equal (`shown`, `morphs`, `cameras`, `camera_clip`, lit
  `matrix`, `shown`, `morph_values`, `object_attrs`, `lit.cameras`, `lit.anim`).
- **Speed** (12 cores, other jobs running): the plan from bake.json 0.19 s; the rows of 2741 frames 0.71 s (summed
  over the threads: the frame source 5.1 s, of which nearly all `anim`'s property store; the formulas 1.2 s; the
  joints' writes 1.6 s); laying out and writing the other 348 MB of bake.bin and bake.json 0.42 s. Reading the proof's
  inputs: the scene file 0.2 s, the truth dump 1.0 s.
- Rerun: `cd mkr && cargo test --release -p mkr-rig --no-default-features --features bakerows --offline --test
  bakerows -- --ignored --nocapture` (writes `~/mk-scratch/native/rows/bench.bake`; the points' semantic bone names
  from `~/mk-scratch/native/rows/bone_names.json`, made by `rows/bone_names.py`), then `uv run python -m
  mkmmd.bakediff ~/mk-scratch/perf/bench13/proj/build/stars_calling.bake ~/mk-scratch/native/rows/bench.bake`.

## Layer 3: the stages on a scene interface

Measured (`~/mk-scratch/native/specs/api_by_stage.md`, a traced whole build of the bench: 591 s, of them sets 23,
pose 30, perform 46, sim 140, stepped 46, marionette 13, yarn 52, bake 225; 78,569 frame changes, 186 s inside them):
the stages' code touches Blender in a few ways, and each gets one answer that two backends give.

**The scene** (`sc`, the stages' only door to the scene; `ctx.sc`). Two backends with one behaviour:
- **Blender's** (`mkmmd/blender/scn_bpy.py`): the handles ARE Blender's own objects (`sc.objects` is
  `bpy.data.objects`), the verbs call Blender as the stages do today. A build through it is the build as it was, to the
  byte: this is the proof of a port, and it stays as the reference the native build is compared with.
- **The native one** (`mkmmd/native/`): the scene is plain data in this process (the scene file's model: objects,
  armatures, constraints, actions' keys as arrays), its handles answer the same names from that data, its verbs compute
  with `mkr-rig` (the evaluator, the meshes) and numpy. No Blender process.

**Handles are data, verbs compute.** A stage may read and write a handle's stored properties by Blender's own names
(`ob.name`, `ob.parent`, `ob.rotation_mode`, `arm.data.bones[b].matrix_local`, `con.influence = 0.3`, `ob["mk_x"]`,
`ob.constraints.new("IK")`): they are the scene file's fields, and a new thing takes Blender's defaults (a table dumped
from Blender's RNA once and kept in the repository). Everything that COMPUTES goes through a verb of `sc`, never through
a handle:

| Verb | What it answers | In Blender's backend | In the native backend |
|---|---|---|---|
| `sample` | evaluated values on a list of frames, all at once: objects' world matrices, bones' matrices, heads and tails, shape key values, visibility | `scope.only` + `frame_set` + reads, as the walks do today | the evaluator, scoped to what is asked |
| `mesh` | an object's evaluated mesh on a frame: vertices, bounds, a BVH, a ray cast | `evaluated_get` + `to_mesh` | the asset's rest mesh, its shape keys and skin |
| `geometry` | an asset's rest mesh: vertices, polygons, triangles, weights, shape keys, UVs | the mesh data | the asset cache |
| `key`, `keys`, `curve` | write an F-curve's keys; read them back; evaluate a curve on frames | `keys.set_fcurve`, `keyframe_points`, `FCurve.evaluate` | arrays; `mkr-rig`'s `fcurve` |
| `make`, `remove` | an object, empty, camera, light, curve, mesh, collection, marker, action; unique names as Blender gives them | `bpy.data.*.new` | the data model |
| `drive` | a driver: expression and variables | `driver_add` | the data model; the property store evaluates it |
| `asset` | a set, a prop, a model, a converted motion, from the cache (made in Blender once, when its table or its code changes) | append from the cache | load from the cache |
| `save` | the scene as the build leaves it | the `.blend` | the scene file |

**Rules of a port.** A ported module imports no `bpy`, `bmesh` or `mathutils` (vectors and matrices come from
`mkmmd.scn.xf`, which is `mathutils` itself in Blender and a module of the same names and behaviour outside it). It
changes no behaviour: through Blender's backend the build's bake is the bake before the port (`python -m
mkmmd.bakediff`), and the scene after each stage is the scene before it (`mkr-rig diff`). A walk becomes ONE `sample`
call for all its frames; a loop over frames or keys in Python that remains is moved into numpy or `mkr-rig` in the
same change where it is hot (stepped's holds, the yarns' frames). What a stage only does for Blender's sake (selection,
mode changes, view layer updates) goes into the backend.

**The assets.** What stays Blender's work is modelling, done once: a set, a prop and a model are each a function of
their table and the library's code; Blender builds one when that changes and writes it as an asset (its objects,
armature, constraints and drivers as a scene-file fragment; each mesh's geometry; its materials and the bake's static
capture of it), and every build after takes it from the cache.

**The order of work**: the interface and its Blender backend proved on one stage; every stage ported to it, each
proved through Blender's backend; the native backend; the native bake's static part from the assets; then stage by
stage the native scene against Blender's (`mkr-rig diff`), the bake (`bakediff`), mkr's frames; the cutover.
