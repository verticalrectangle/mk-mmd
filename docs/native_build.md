# The native build: `mk build` without Blender

`mk build` runs its stages inside Blender and then walks every frame to bake what mkr draws. After the solvers moved to
the card (docs/build_speed.md) all that is left of a build's time is Blender's Python posing and keying the cast and
Blender's dependency graph evaluating the scene frame by frame (15 to 23 ms a frame change, several walks a build): a
change to one cast member is 438 s on the bench. This is the plan to take Blender out of that, layer by layer, each
layer proved against Blender before anything switches to it. Update the status of each layer as it lands.

## What stays in Blender

Modelling: sets, props, text geometry and the import of a model are made with Blender's tools, once, and kept as
PARTS (the registry already owns the word asset). Blender's own cloth simulation (`[cloth.<cast>]`). Everything else
of a build is to run without it.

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
- Nothing is copied or translated from Blender's source code (mk-mmd is not GPL): nobody working on this reads it.
  Blender's behaviour is found from its numbers alone, by cases recorded from a running Blender, and written from the
  maths.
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
- **By-frame meshes** (`bakerows::ByFrame`, `Make::{Tube, Cache, Copy}`; `mkr-rig bake .. --meshes DIR --remap OLD=NEW`):
  made per frame by `curvemesh` (curves: control points from the frame, a keyed bevel depth from its slot) and
  `meshcache` (meshes played from a point cache: the base mesh's dump by object name, the cache file from the
  modifier's path, remapped; `eval_frame` and the other animated settings from their slots), stored as bake.py's
  `Flex` and bake_lit.py's `_Flex` store them (world `[v, 6]` and `[t, 4]` in bake.bin; object-space position,
  normal and triangles in lit.bin with `_geom`'s vertex split; each one's dedup of equal frames; lit.bin's by-frame
  parts appended after its static part). Over a cap: `Err`. Neither piece: copied with its frames and named. Bench:
  every frames list and geometry count Blender's, positions within 4 float32 steps, normals as curvemesh and
  meshcache measured (5e-2 on thin threads' caps, 1.2e-4 on the straps), triangles equal but caps at height ties,
  which bakediff accepts as another triangulation of the same polygon (same boundary edges).

## Layer 2: a bevelled curve's mesh (`curvemesh`)

`mkr_rig::curvemesh::Tube::new(&CurveData)` holds a curve object's static settings; `eval(points, bevel_depth, &mut Work,
positions, normals, triangles) -> Shape {vertices, triangles, cap_triangles, ties}` gives Blender's evaluated `to_mesh()`
on a frame (object space, Blender's axes; the bake turns it into glTF's), no allocation (one `Work` per thread,
buffers of `max_vertices()` / `max_triangles()`). The rules Blender 4.2's numbers show are in the module's doc:
NURBS sampled at float32-accumulated parameters, rational radius and tilt, points closer than 8.34e-7 per axis merged
(the topology can change per frame), bisector tangents (NURBS ends from the control legs), minimum twist with
Blender's closed-loop spread, rings `4 + 2r`, caps first (splines last to first, end then start), quads split on
Blender's flip test, caps swept (scanfill) across the end tangent / the second point's tangent, vertex normals as
Blender's float32 Newell sums times its polynomial `acos`.

Proof: `tests/blender/curvemesh_cases.py` (64 cases, 7 families): positions within 2e-6, normals within 7e-5 (6.8e-4
at fold vertices, where Blender's float32 Newell sums are noise), triangles equal but one cap at an exact height tie.
Err: text/surface, 2D, Bezier, bevel object/profile, taper, extrude, offset, fill modes but FULL, tangent twist,
twist smoothing, bevel factors, flat shading, NURBS Bezier knots, closed endpoint NURBS, fill caps on several open
splines (Blender fills them together), bevel_depth <= 0.

## Meshes: the mesh dump and the mesh cache (layer 2, `mkr-rig` `meshcache`)

### The mesh dump (`mkmmd/blender/mesh_dump.py`)

`bl -b SCENE.blend --python mkmmd/blender/mesh_dump.py -- OBJECT OUT` (or `mesh_dump.dump(object, OUT)` inside
Blender) writes a mesh's static data, from `object.data` (no modifier, no shape key), into the folder OUT:
`mesh.json` (the structure) and `mesh.bin` (raw little-endian arrays, each at a 16-byte aligned byte offset, named in
`arrays` as `{offset, dtype, shape}`, numpy dtypes `<f4 <u4 <i4 |u1 |i1`):

- `position` f32 [V,3]; `edge_verts` u32 [E,2]; `corner_vert`, `corner_edge` u32 [L]; `face_offsets` u32 [F+1];
- `tri_corners` u32 [T,3], `tri_face` u32 [T]: Blender's `loop_triangles` of the rest shape;
- `corner_normal` f32 [L,3]: Blender's corner normals at rest (custom included);
- with custom normals, `probe_position` f32 [K,V,3] and `probe_corner_normal` f32 [K,L,3]: K=2 seeded shapes (each
  vertex moved a tenth of its shortest edge) with Blender's corner normals on them (custom normals cannot be read
  from Python in 4.2; a reader recovers their stored values from these);
- `vertex_group_weight` f32 [G,V] (0 off a group);
- every non-internal attribute as `attr:NAME` (listed in `attributes` with domain and data type: FLOAT, INT, INT8,
  BOOLEAN, FLOAT2, INT32_2D, FLOAT_VECTOR, FLOAT_COLOR/BYTE_COLOR as linear f32 4, QUATERNION, FLOAT4X4; a string
  attribute is an error): `sharp_edge`, `sharp_face`, `material_index`, UV maps...;
- JSON: counts, `normals_domain`, `has_custom_normals`, texture space, material slots, UV maps (active, active
  render), colour attribute names, shape key block names (null without), vertex group names, `format` 1.

`meshcache::Mesh::read(dir)` reads it. The bench's six straps dump in under a second each (1762 vertices, 477 KB).

### The mesh cache (`mkr-rig/src/meshcache.rs`)

A Mesh Cache modifier's playback and the normals the bake stores, from Blender's numbers
(`tests/blender/meshcache_cases.py`, 45 cases):

- Time: `SCENE` play: `frame·frame_scale − frame_start` (`FRAME`), `frame/fps·frame_scale − frame_start` (`TIME`,
  `FACTOR`: seconds); `CUSTOM`: `eval_frame` / `eval_time` / `eval_factor` as they are. Index: `FRAME` the time (a
  PC2's start and sampling unused); `TIME` PC2 `(t/fps − start)/sampling` (Blender divides seconds by the fps), MDD the
  time placed among the file's times; `FACTOR` `t·samples`. Clamped to the samples; `NONE` `⌊i+½⌋`; `LINEAR` blends
  `(1−t)a + tb`. All in 32-bit floats: positions are Blender's to the bit.
- Axes: the turn taking +Y, +Z to `forward_axis`, `up_axis`; `flip_axis` negates output components. `factor` × the
  group weight (`1 − w` inverted) blends from the mesh; `INTEGRATE` equals `OVERWRITE` when nothing deformed before.
- Normals: face normals are Newell's sums in 32-bit floats (a sliver face of the straps is 3e-4 rad off the exact
  normal that way); corner angles use Blender's polynomial `acos` (`acos_approx`, 4.5e-5 rad off the exact one); fan
  sums in 32-bit floats; `POINT`, `FACE`, `CORNER` domains; fans split at sharp edges, flat faces, edges of other than
  two faces, opposite windings. Custom normals: per fan `lnor`, `ra` (mean edge angle), reference edge (closed fan:
  to the next vertex from its first corner; open fan: a boundary edge), span; per corner α, β in 1/32767 steps with
  the negative branches `2π + α(2π − ra)`, `2π + β(2π − span)`.
- Triangles: a quad splits 0-2 unless its two halves face apart (then 1-3, as `(0,1,3),(1,2,3)`); n-gons: `Err`.

Bench: the six straps over every shown frame (2741) against lit.bin: positions equal to the bit, corner normals within
2.8e-6, triangles identical. Time: 16446 strap meshes (6 × 2741 frames) 0.86-1.2 s on 12 threads (load 13-17),
5.9-8.4 s on one; positions alone 24-44 ms.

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
| `mesh` | an object's evaluated mesh on a frame: vertices, bounds, a BVH, a ray cast | `evaluated_get` + `to_mesh` | the part's rest mesh, its shape keys and skin (`mkr-rig`'s `skin`) |
| `geometry` | a part's rest mesh: vertices, polygons, triangles, weights, shape keys, UVs | the mesh data | the part cache |
| `key`, `keys`, `curve` | write an F-curve's keys; read them back; evaluate a curve on frames | `keys.set_fcurve`, `keyframe_points`, `FCurve.evaluate` | arrays; `mkr-rig`'s `fcurve` |
| `make`, `remove` | an object, empty, camera, light, curve, mesh, collection, marker, action; unique names as Blender gives them | `bpy.data.*.new` | the data model |
| `drive` | a driver: expression and variables | `driver_add` | the data model; the property store evaluates it |
| `part` | a set, a prop, a model, a converted motion, from the part cache (made in Blender once, when its table or its code changes) | built as today (and written as a part) | loaded from the cache |
| `save` | the scene as the build leaves it | the `.blend` | the scene file |

**Rules of a port.** A ported module imports no `bpy`, `bmesh` or `mathutils` (vectors and matrices come from
`mkmmd.scn.xf`, which is `mathutils` itself in Blender and a module of the same names and behaviour outside it). It
changes no behaviour: through Blender's backend the build's bake is the bake before the port (`python -m
mkmmd.bakediff`), and the scene after each stage is the scene before it (`mkr-rig diff`). A walk becomes ONE `sample`
call for all its frames; a loop over frames or keys in Python that remains is moved into numpy or `mkr-rig` in the
same change where it is hot (stepped's holds, the yarns' frames). What a stage only does for Blender's sake (selection,
mode changes, view layer updates) goes into the backend.

**The parts.** What stays Blender's work is modelling, done once: a set, a prop and a model are each a function of
their table and the library's code; Blender builds one when that changes and writes it as a part (its objects,
armature, constraints and drivers as a scene-file fragment; each mesh's geometry; its materials and the bake's static
capture of it), and every build after takes it from the cache ("Layer 3: the parts" below).

**The order of work**: the interface and its Blender backend proved on one stage; every stage ported to it, each
proved through Blender's backend; the native backend; the native bake's static part from the parts; then stage by
stage the native scene against Blender's (`mkr-rig diff`), the bake (`bakediff`), mkr's frames; the cutover.


**The interface as it stands** (`mkmmd/scn/__init__.py`, the contract of every verb; Blender's backend
`mkmmd/blender/scn_bpy.py`; `ctx.sc` in every build, `scn.current()` for helpers without a context). Collections by
Blender's names (`sc.objects` ... `sc.node_groups`, `sc.scene`); verbs `sample` (a `Request` of world matrices, pose
bones' armature-space matrices, heads and tails, shape key values, `hide_render`, custom properties; float32 `[F, ...]`
arrays; `memo` keeps a walk's readings for a member build; `then` the frame left on), `world`, `place`, `mesh`,
`geometry`, `key`, `keys`, `curve`, `make`, `remove`, `drive`, `part`, `save`. Arithmetic a port moves from mathutils
into numpy uses `xf.matvec`, `xf.matmul`, `xf.normalized3`: mathutils' float32 arithmetic to the bit (each product
rounded to 32 bits, summed in 64 in index order, rounded; a column normalised in 32 bits).

**The pilot**: `build/yarn.py` ported whole (no `bpy`, `bmesh`, `mathutils`), its walk one `sample` a yarn, its
per-frame arithmetic numpy (`targets.ask` + `targets.points`: the sampled form of `targets.point`); `keys.py` keys
through `sc.key`. Proof: the bed (`bed/check.sh`, bed_a) PASS, every stage's scene file and the bake the golden's; on
the bench's saved scene all six yarns rebuilt (13,548 frame changes) give the 840 F-curves byte for byte, 47-49 s
before and 37-39 s after on a loaded machine (the frame changes stay: 26 s inside `sample`). The other 45 modules are
split in ten groups in `~/mk-scratch/native/notes/port_groups.md`; the porting guide is this file.

### The bed: proving a port (`~/mk-scratch/native/bed/`)

Two small projects built with a port's code and compared with what baf7a77 built, stage by stage and the bake.
`check.sh [CODE_DIR]` (default the live worktree) builds a fresh reflink copy of each bed and prints each stage's seconds
beside the golden's, then PASS or the first stage whose scene differs and what (SceneDiff's `mkr-rig diff`, exact, and
the JSON fields), or the bake's differences; `--stage NAME` stops the builds after that stage; `--bed NAME` one bed.
At most three builds at once on the machine (three `flock` slots). README.md there has the rest; STAGES.md says which
tests and beds run every stage and module.

- **The stage dumps** (`mkmmd/blender/build/stagedump.py`): `MK_STAGE_DUMPS=DIR mk build` writes the scene file after
  every stage into `DIR/<nn>_<stage>/` and a line a stage into `DIR/stages.jsonl` (the stage's seconds, the dump's,
  the keys of its report, the `mkmmd` Blender ran). Without the variable nothing is imported (two lines in the stage
  loop). `MK_STAGE_DUMPER=FILE` dumps with that `scene_dump.py` (the bed pins the golden's), `MK_STAGE_DUMPS_SCENES=0`
  writes the lines only. Cost: bed_a 14.5 s for 25 dumps, bed_b 7 s; the bench's scene 4 to 6 s a dump.
- **bed_a**: the bench cut to 4 s and two members (a marionette wearing a guitar with its strap and lead; a seated
  member holding the yarn's ball), 300 frames: sets, props, cast, pose, perform, shots, lights, keys, sim (hair, strap,
  cord), stepped, marionette, yarn, clip, save, bake. 75 to 100 s a build (468 s cold: the grips' solves).
- **bed_b**: a cut of a dance project, 120 frames: VMDs on NLA strips (`motion`), `text`, `vehicles`, `ribbons`,
  `flight` and `wire`, a `[[light]]` rig, `breathe` (with its probe Blender), sim. 30 to 50 s a build.
- **What counts as the same**: every stage's `scene.json` byte for byte and every key array byte for byte, the bake's
  files byte for byte (bake.json after the normaliser) and `bakediff`. The normaliser takes out what two builds of the
  same code differ in, measured: the project's folder (each build runs in its own copy) and mmd_tools' per-run
  `mmd_bind<integer>` node names (numbered in the order they come). Nothing else differed between two golden builds.
- **Not run by any bed or test**: `folds` (and `cloth` but for two tests): they come with models whose rig.json declares
  them (carly, faithfully); `~/Videos/mkmmd_cover` and `playing_possum*` use them.

### The native scene model (`mkmmd/native/model*.py`)

The native backend's scene: a scene file (above) held as plain data in the process, navigated and written by
Blender's own names, written back as a scene file `mkr-rig` reads.

- **Files**: `Scene.read(dir)` parses `scene.json` and memory-maps the five key arrays read-only; `scene.write(dir)`
  (not the folder read) writes it back. A curve not written keeps its keys in the maps (`fcurve.key_arrays()` are
  views); the first write to a curve (`keyframe_points.add / foreach_set / clear`, a keyframe's field) gives it its
  own small arrays. The F-curve table is written in the dump's order (actions, then each animation data's strips and
  drivers), unreferenced curves dropped; when no curve changed the arrays are reflinked (FICLONE), else streamed from
  the maps in contiguous runs with the written curves' own rows between. `scene.json` is written compact (`indent=1`
  gives the dump's bytes). The bench: read 0.34 to 0.46 s (Python's `json` is all of it: 0.3 to 0.4 s for 30 MB, the
  collector off while parsing); write 0.26 s unchanged (json 0.23 s), 0.6 s with curves rewritten (the arrays
  streamed 0.16 s). Lossless: the small scene byte for byte (`indent=1`), the bench record for record and key for key.
- **Handles**: `sc.objects`, `meshes`, `armatures`, `curves`, `cameras`, `lights`, `actions`, `collections`,
  `shape_keys` are `bpy.data`'s (Blender's order: by name, letters folded to lower case; `[name]`, `[i]`, `get`, `in`,
  `keys`, `new`, `remove`); `sc.scene` the scene datablock (frames, camera, markers, its collection and objects,
  `render.fps`, custom properties). The same record is the same handle object (`is` holds). Names a handle class
  defines answer first (an object's `parent`, `children` from an index, `data`, `constraints`, `modifiers`, `pose`,
  `users_collection`, `animation_data`, `driver_add`, `shape_key_add`; a pose bone's `bone`, `parent`; a bone's
  `parent`, `children`; a constraint's `target`; strips, tracks, drivers, variables, targets, key blocks, splines and
  points); every other property comes from the RNA table: read from the record (an object's or constraint's
  top-level fields and its `props`, kept in step on a write), written checked. Vectors, quaternions, Eulers (with the
  rotation mode's order) and matrices are `mkmmd.scn.xf` values wrapped over float64 arrays the handle keeps:
  in-place writes go through, as Blender's owned values; they are stored in 32 bits on `write`.
- **Blender's defaults and rules** (`mkmmd/blender/rna_dump.py`, run once:
  `bl -b --factory-startup --python mkmmd/blender/rna_dump.py -- mkmmd/native/rna_defaults.json
  tests/data/native_model.json`): per RNA struct every property's type, length, read-only flag, hard range, enum
  items, pointer type and its value on a NEW instance; per kind made new the scene-file record a new one has
  (objects of each type, every constraint type on an object and on a pose bone, the modifiers the build makes, cameras,
  lights of each type, curves, splines and points, actions, F-curves, keyframes, F-curve modifiers, animation data,
  NLA tracks and strips, drivers and variables, markers, collections, armatures, bones, pose bones, shape keys); the
  enum items an instance takes where fewer than its type lists (an object constraint's owner space). A write: floats
  and integers clamped to the hard range, floats stored in 32 bits, integers refuse floats, booleans take
  True/False/0/1, enums checked (TypeError naming the items), arrays their length (ValueError), unknown names an
  AttributeError naming the type, read-only ones refused, datablock pointers their type. Recorded and followed:
  shape key `value` inside `[slider_min, slider_max]` with the sliders 0.001 apart and within ±10; a key block's
  `frame` 10 per block in 32-bit steps; an action's `frame_range` from its keys (handles out; (0, 0) empty; one key
  (5, 5)); a strip named after its action, unique in the animation data, refused where it overlaps; `driver_add`'s
  expression the property's value (`"0.25"`), all indices for an array; a driver variable `var`, `var_001`; a target's
  `id` of its `id_type`; an action rooted on another ID kind is left unassigned; an ID property's write is not
  clamped; a number property's type change keeps its UI range converted; a removed parent leaves its children
  unparented with their parent inverse, a removed target leaves constraints targetless.
- **Names**: at most 63 bytes, cut at a character boundary; a taken name becomes `base.NNN` with the lowest number
  from 1 no name of that base holds (`a.5` holds 5, `a.0001` holds 1), past 999 (`b.1000`); when the number does not
  fit, the base is cut and taken as it is if free; per kind of datablock (an object and a mesh may share a name); per
  stack for constraints, modifiers, NLA tracks, key blocks; per animation data for strips; markers may share names.
  A rename follows every reference (parents, targets, collections, the scene camera, markers, animation owners,
  datablock pointers in properties and driver targets).
- **Computed reads are refused** (`Computed`, naming the verb): an object's `matrix_world`, `matrix_basis`,
  `matrix_local`, `bound_box`, `dimensions`, `to_mesh`, `ray_cast`, `evaluated_get`, `visible_get`; a pose bone's
  `matrix`, `matrix_channel`, `head`, `tail`, `length`; `FCurve.evaluate` (`sc.curve`); a mesh's geometry and a key
  block's `data` (`sc.geometry`); `Scene.frame_set`. Writing `matrix_world` or `matrix_basis` is refused likewise.
  What the scene file does not keep is `NotInScene` on a thing read from it (a pose bone's B-Bone and custom shape
  settings, ID bookkeeping) and settable (kept from then on); what the model does not hold is `NotModelled`
  (materials, node trees, images, libraries, the view layer's selection, colour management, mmd_tools' data,
  `keyframe_points.insert`, an NLA strip's frame writes: Blender moves its other frames, not recorded yet).
- **Proof**: `tests/test_native_model.py` (21 tests, 7 s): the round trips; every recorded rule and default replayed
  against `tests/data/native_model.json`; navigation and writes for each handle kind; computed reads refused.

## mkr-rig in-process (`mkr-rig`'s `cabi`, `mkmmd/native/rig.py`)

Python calls the evaluator in its own process: `cargo build --release -p mkr-rig --features cabi` builds
`libmkr_rig.so`; `mkmmd.native.rig` loads it with ctypes (found by `MK_RIG_LIB`, else the repository's
`mkr/target/release/`), numpy only, so it loads in Blender 4.2's Python too. Every C function returns a status; the
calling thread's last message is `mkr_rig_last_error`; a Rust panic is caught at the boundary; Python raises
`RigError(message)`. The library refuses a binding of another `ABI_VERSION`.

- **Scenes**: `rig.open(dir)` reads a scene file; `rig.open_parts(scene_json, keys)` makes one from the structure's
  text and the five key arrays in memory (`key_frame`, `key_value`, `key_interp`, `key_ext_f32`, `key_ext_u8`), which
  it borrows without a copy (the Python object keeps them alive; they must not change while it lives).
  `scene::Scene::from_json(dir, text, keys)` is that constructor; a scene's key arrays are `scene::Shared` (its own
  `Vec`, or another owner's memory).
- **Sampling**: `sc.sampler(objects=, armatures={name: None | [bones]}, shape_keys=, hide_render=, slots=,
  strict=)` builds the evaluator once (scoped to what is asked when only matrices and slots are asked; the whole
  evaluator when shape keys or `hide_render` are), `s.unsupported` lists what it leaves as saved;
  `s.sample(frames)` evaluates the frames on all cores into numpy arrays: `objects` `[F, N, 4, 4]` (`matrix_world`),
  `bones[arm]` `[F, B, 4, 4]` (`pose_bone.matrix`, armature space), `shape_keys[datablock]` `[F, K]`, `hide_render`
  `[F, N]` bool, `slots` `[F, S]` (an animated or driven property: `(collection, name, data path, index[,
  embedded])`; one nothing animates is an error: its stored value is the scene's). `s.outputs` names every axis and
  marks what IK moves. `sc.sample(frames, **request)` is both at once.
- **F-curves without a scene**: `rig.curve_eval(frames, values, interpolation, at, handles=, extrapolation=,
  discrete=, integer=)` and `rig.curves_eval(key_start, ..., at, sample_start=)` for many curves at once (in
  parallel; every curve at the same frames, or each at its own): `fcurve`'s numbers, Blender's codes (constant,
  linear, Bezier; an easing is an error).
- **Proof**: the little scenes of `tests/data/eval` through the binding against their truth dumps (every non-IK
  matrix and shape key within 2e-5, `hide_render` equal; the armatures outside the depsgraph that the evaluator names
  unsupported left out, as `tests/eval.rs` does), the scoped evaluator bit-for-bit the whole one, a keyed influence
  read as a slot; every `tests/data/fcurve` case within 2e-5 of the value range, the batch form bit-for-bit the
  single; inside Blender 4.2.3 (`bl -b --factory-startup --python-expr`) a curve against `FCurve.evaluate` within
  4.6e-7. The bench: one armature's 383 bones on all 3101 frames through `sample` bit-for-bit the whole evaluator's
  (`mkr-rig check`'s), within check's tolerances of Blender's truth dump.
- **Speed** (12 cores, loaded): `open` of the bench 0.15 s (`open_parts` from arrays in memory 0.15 s: the JSON);
  a sampler 0.08 s; one armature's 383 bones on 3101 frames 0.13 to 0.26 s; 60,000 curves at 30 frames each:
  Bezier 90 ms, linear or constant 7 ms (Blender's `FCurve.evaluate` per point: the stepped stage's 1.7 M points take
  45 s).
- Rerun: `cargo test -p mkr-rig --no-default-features --features cabi`; `MK_RIG_LIB=.../libmkr_rig.so pytest
  tests/test_native_rig.py -s` (prints the times).

### Two scenes compared (`mkr-rig diff`, `mkr-rig`'s `scenediff`)

How a port is proved through Blender's backend (the scene after a stage is the scene before the port) and, later,
the native scene against Blender's, stage by stage.

`mkr-rig diff A B [--tol 1e-6] [--ignore GLOB]... [--only KIND]... [--map 'PREFIX*']... [--worst 20] [--json OUT]`
reads two scene files (`Scene::read`, for its checks and the keys; `scene.json` as a JSON tree, so every field the
dump writes is compared, today's and the ones it gains) and compares them datablock by datablock, by name:

- `file` (format, Blender version, the key codes; not the `.blend`'s path nor the arrays' layout); `scene` (settings,
  custom properties) with its `marker`s; `collection`s (children and objects as sets); `view_layer`s;
- `object`s: every field and generic property, parent, parent inverse, stored matrices, custom properties with ranges
  and defaults, collections (a set); `constraint`s and `modifier`s by name in stack order; `pose_bone`s in the
  armature's order with their channels, IK settings and constraints;
- `armature`s with their rest `bone`s, `mesh`es, `shape_keys` with their `block`s, `curve`s (splines, points),
  `camera`s, `light`s;
- `action`s and their `fcurve`s by `data_path[array_index]`: flags, modifiers, and the KEYS (frames, values, handles,
  back, amplitude, period within the tolerance; interpolation, handle types, easing exactly);
- `anim` by owner: action and blend settings, NLA `track`s and `strip`s in order (a strip's own curves, a meta strip's
  strips), `driver`s by their curve (type, expression, `variable`s and targets, the driver's curve and keys).

An order that is not meaning does not count (datablocks in the file, curves in an action, collection members,
drivers); one that is does (stacks, pose and rest bones, blocks, tracks and strips, variables, keys, splines, points,
arrays): a changed one is one line, `object 'Rig' pose_bone 'tip': constraints order from 0: 'IK', 'IK2' against
'IK2', 'IK'`. Numbers agree when `|a - b| <= tol * max(1, |a|, |b|)` (absolute below 1, relative above); NaN equals
NaN. `--map 'mmd_bind*'` numbers names that differ only by a per-run hash (`*`: an optional `-` and a run of letters
and digits holding a digit) in the order they first come in each `scene.json`'s text, as `mkmmd/bakediff.py` does for
bake.json (the objects and their custom properties come before the actions, so a model's hashed nodes are numbered
by the order its custom properties hold them).

The report: per kind how many are only in A, only in B, differ, the same; the worst N numeric differences (by the
scaled difference); every other difference as one line (`object 'x': rotation_mode 'XYZ' against 'QUATERNION'`,
`action 'a' fcurve pose.bones["b"].rotation_quaternion[2]: 812 keys against 811 (frames 1..3101 against 1..3100)`,
`... key 37 (frame 120): value 0.5012 against 0.5 (1.2e-3); 1 of 812 keys apart`); `SAME` and exit 0, or exit 1.
Each difference has a path for `--ignore` (`object/Rig/pose_bone/upper/constraint/IK/props.pole_angle`,
`action/A/fcurve/location[0]/keys`; a glob matching a datablock leaves all of it out; `*` crosses `/`); `--only`
takes the top-level kinds; `--json` writes the counts and every difference with its path and numbers.

Speed (12 cores, warm cache): the bench against itself 0.6 to 0.8 s (reading both 0.3 s, comparing 0.13 s: identical keys
found by their bits); against a copy with every key and handle one bit off (every one of the 31 M keys walked) 1.3 s
(reading 0.75 s, comparing 0.24 s). Tests: `cargo test -p mkr-rig --no-default-features --features scenediff`
(the small scene against itself, a copy in another order, copies with one change each: a key's value, a key's count,
a constraint's order, a missing object, a hashed name, a custom property; `--ignored`: the bench against itself).

## Layer 3: a mesh's evaluated vertices (`mkr-rig`'s `skin`)

What `object.evaluated_get(depsgraph).to_mesh()` gives for a mesh with relative shape keys and Armature modifiers
(the bake's self-check, the clip stage's depth search, `_world_mesh`, `_collider_items`, `_prop_points`,
`body_clearance`, `local_bounds`, `simulate_straps`), without Blender, and a BVH over a deformed mesh.

- **Input**: the mesh dump (`mkmmd/blender/mesh_dump.py`, format 2: besides format 1's arrays the vertex groups'
  weights as stored, `deform_offsets` u32 [V+1], `deform_group` u32 [N], `deform_weight` f32 [N], in each vertex's
  own order, and every shape key block's positions `shape_key_position` f32 [K, V, 3]; `meshcache::Mesh::read` reads
  formats 1 and 2) and the settings (`skin::Spec`: the blocks' `relative_key`, `mute`, `vertex_group`, the reference
  key, `show_only_shape_key` and the active block, the modifiers' `show_viewport`, `object`, `use_vertex_groups`,
  `use_bone_envelopes`, `use_deform_preserve_volume`, `use_multi_modifier`, `vertex_group`, `invert_vertex_group`,
  the armatures' `pose_position` and bones' `use_deform`, `bbone_segments`, `matrix_local`), by hand or
  `Spec::from_scene(scene, object)` from the scene file (which already holds them all).
- **API**: `Skin::new(&mesh, &spec)` once (shape key blocks kept sparse: only the vertices a block moves; per
  modifier the vertex entries on deforming bones with weight > 0); `skin.deform(key_values, &world, |i| (armature
  world, &pose matrices), &mut work, &mut out)` a frame, nothing allocated; `Evaluated { positions: [f32; 3] object
  space, world: DVec3, bound_box: [[f32; 3]; 8] }`. `SceneSkin::new(scene, layout, object, &mesh)` takes the inputs
  from the evaluator's `Frame` (`deform_frame`, and `deform_frames(&frames, each)` on all cores). Corner normals:
  `meshcache::Normals::corner_normals(&out.positions, ...)`.
- **Blender's rules** (found from its numbers, `tests/blender/skin_cases.py`): the shape keys start from the
  REFERENCE KEY's data (not the mesh's vertices), add `(block − relative) · value · group weight` for each block not
  muted; `show_only_shape_key`: `reference + (active − reference) · group weight` whatever its `relative_key` and
  value, the reference when the active block is the reference or muted. Armature, in the armature's space: a vertex
  takes its entries naming a bone with `use_deform` and weight > 0, in stored order; if their sum is ≤ 1e-4 the
  vertex stays (sums of 7e-5 stay, 1.3e-4 move), else `Σ wᵢ Dᵢ p / Σ wᵢ`, `Dᵢ = pose · matrix_local⁻¹`; preserve
  volume: dual quaternions, each flipped when its rotation's dot with the running sum is negative, normalised by the
  rotation part; the modifier's vertex group (inverted: `1 − w`, 0 off the group) blends from the input to the
  result; modifiers in stack order; hidden in the viewport, without an object or under `pose_position` REST: none.
  `bound_box`: the min/max corners in Blender's order.
- **`Err`**: absolute keys; envelopes; multi modifier; a weighed bone with B-Bone segments; preserve volume where a
  weighed bone's deform scales or mirrors (Blender splits the scale off in a way its numbers did not show: five
  decompositions tried, 0.17 m off); any other visible modifier; a missing vertex group; blocks not the dump's.
- **BVH** (`skin::bvh::Bvh::from_polygons(verts, face_offsets, corner_verts)`, `from_triangles` for
  `all_triangles=True`; `find_nearest(p, limit)`, `ray_cast(o, d, limit)` → `Hit { location, normal, index,
  distance }`): vertices held in 32-bit; the normal is the POLYGON's (Newell), the index the polygon's; quads cut
  along corners 1–3 (0–2 when 1–3 lies outside, a concave quad), larger polygons by ear clipping (planar: Blender's
  surface; a non-planar n-gon's triangles are not Blender's); rays hit both sides, direction normalised, the
  watertight test in 32-bit (which is what Blender's hits on rays grazing edges agree with); strict limits. Among
  exactly equal hits (a ray through a shared edge or vertex, doubled faces) Blender's choice follows its tree's
  order, ours is the lowest polygon index: same location and distance, another index.
- **Proof**: cases (`tests/data/skin`, 36 skin cases on three meshes at awkward weights, keys and settings, 30
  evaluated within 9.6e-7 of Blender's, 6 refused as expected; BVH 3 meshes, 194 nearest and 270 rays, within
  9.5e-6, 41 ties on another polygon at the same distance, 4 rays grazing an edge decided by rounding). The bench
  (three cast members' bodies, 23 k, 48 k and 129 k vertices, 327–349 groups, 35–38 shape keys; poses and key
  values from the truth dump; 12 frames against Blender's `to_mesh` on the bench scene): every vertex within
  4.8e-7 m, `bound_box` within 3.6e-7, the same through `SceneSkin::deform_frames` on the evaluator's frames.
  Corner normals of the skinned meshes (`meshcache::Normals`, custom normals): 1–1.6 % of corners off by > 1e-4
  (0.04–0.2 % by > 1e-2, some flipped), 0.04–0.13 % already at rest: open in `meshcache`.
- **Speed** (release, other jobs running): one frame on one core 0.40 ms (23 k vertices), 0.85 ms (48 k), 1.9–2.7
  ms (129 k): about 1.1 ms for 60 k; 3101 frames on 12 threads 0.21 / 0.65 / 2.7 s including turning the truth
  dump's rows into inputs by name; `Skin::new` 5–19 ms. BVH over 232 k triangles: build 110 ms, 1000 `find_nearest`
  13 ms, 1000 `ray_cast` 0.7 ms.
- Rerun: `cargo test -p mkr-rig --no-default-features --features skin --offline --test skin`; the bench:
  `bl -b stars_calling.blend --python ~/mk-scratch/native/skin/bench_dump.py -- ~/mk-scratch/native/skin/bench
  Rin_mesh0 Reisen_mesh0 Patchouli_mesh0`, then `cargo test --release ... --features skin,truth --test skin --
  --ignored --nocapture`.

## Layer 3: the parts (sets, props, cast models made once)

What stays Blender's work is modelling, done once. A set, a prop or a cast model is a PART: a folder Blender writes
when its key changes (`mkmmd/blender/part_dump.py`), which every other build loads and merges into its scene without
Blender (`mkmmd/native/parts.py`). The full spec, with the proof's numbers: `~/mk-scratch/native/specs/parts.md`.

- **The folder.** `part.json` (kind, name, key and the code it reached, the clock and versions, the table, the root
  and its world matrix when dumped, objects, the set's or prop's card as the stage holds it, `measure`: the prop's
  `place.local_bounds` and `local_layers`, the stage's report, how its materials are named, the names it was given
  back); `scene/`, a scene-file fragment of its objects only with the data, shape keys, materials' and node groups'
  names, actions, drivers and collections they use (scene_dump's own functions); `meshes/<i>/`, each mesh's mesh file
  (`mesh_dump`); `lit.json`, `lit.bin`, `images/`, the bake's static capture made by bake_lit's own functions
  (`_kind`, `_reads`, `_geom` with the fans of a mesh that bends, `_write_geom`, `_skin`, `_morphs` of every key,
  `_material_doc`, `graph`, `_interface`, `_keyed`, `_image`).
- **The key.** `parts.key`: the table less what places the part, the contents of the files it names, the palette, the
  scene's clock (frame range, fps, `mk_frame0`: the library keys motion on it), Blender's and mmd_tools' versions,
  and the code: Blender follows `mkmmd.cache.reach` from the part's makers and the dump and keeps what it reached
  (`code_reach`); `parts.code_of` hashes those definitions again from the source (`ast.unparse`, no import, no
  Blender). `parts.fresh` checks a part: 0.08 s for the bench's 29 with the build's memo of file hashes, 0.7 s
  without.
- **The merge.** `parts.merge(scene, part, name_map, placement)` (on the scene file's JSON and arrays until the native
  data model lands): names unique as Blender 4.2.3 gives them (the lowest free `.NNN` of the base, measured), node
  groups and images shared by name, a library part's materials shared by name and a model's made unique, every
  reference renamed with its owner; the stage's placement of the root moves every object of the part; F-curves and
  keys appended; collections linked as the stages link them.
- **Proof** (the bench: one build stopped after the cast stage, every set, prop and cast model dumped as it was made;
  the scene after the scene stage, then the 29 parts merged in the build's order, roots placed as the stages placed
  them, compared with Blender's scene after each stage): after sets the same; after props the same but 2 armature
  datablocks the PMX props leave without a user; after cast besides those only `select` on 4 cast roots (mmd_tools'
  operator selects each bound root in turn). Every name as Blender gave it (`Key.023`, `miy_reisen_fixed.005`,
  `paper_star.001`...), every object, armature, constraint, driver and key the same; matrices within 1e-6. The static
  capture against the bench's own bake: 246 of the 270 parts' lit meshes bit for bit, the 24 others the guitar strings
  the perform stage changes afterwards; 530 of 542 material records the same but for mmd_tools' per-run node names, 8
  others differing in a socket a material morph drives (read on the export frame: per build), 4 perform's strings;
  node groups and images all the same.
- **Speed.** Blender's three stages: 33.6 s (sets 22.6, props 3.5, cast 7.5; cold 51). Reading the 29 parts 0.20 to
  0.64 s, merging 0.08 to 0.24 s (runs with the machine's load at 15 on 12 cores); checking every key 0.07 to 0.25 s
  with the memo. Making them once: the builders and imports as before, plus the dump (set 5.6 s,
  15 props 9 s, 13 cast models 49 s, mostly the capture's per-vertex group reads). 1.2 GB on disk, 541 MB distinct.
- **What a part cannot hold.** A prop reading another part (`cafe_kit.scene_source`: a mug's steam driven from the
  set marked `mk_set`), a builder writing the scene's own settings (`cafe`, `bedroom`, `night_sky`, `space`:
  world, EEVEE, view settings; `cafe_ipod`: a view layer AOV), materials shared under a generic name (the later
  builder's values win for both), numbering after what came before (`cast._append`'s `material_id`), and what later
  stages do to a part (`_ride`, perform's strings, the sim's strap caches, breathe): those stay a stage's.
- **Open.** The build does not take parts yet (the `sc.part` verb); the part's glTF piece and the native assembly of
  lit.bin and scene.glb from parts (the plan in the spec: per part the arrays, per build the live morph rows, the bend
  fit, the materials later stages change, frame0's transforms).

## The stepped stage's holds (`mkr-rig`'s `held`)

The stepped stage (`mkmmd/blender/build/stepped.py`) rewrites every F-curve under a stepped member's root: 66,000
curves on the bench, 1.7 million `FCurve.evaluate` calls, 45 s of a build. `held` does the same on key arrays.

- **The rule** (mk's Python): a window (its steps, its end `to`) writes a key at `step - 0.5` holding the curve's value
  at each step, and a closing key at `to - 0.5` holding the value there; the window's keys are CONSTANT but the closing
  one, which takes the interpolation of the last old key at or before it (LINEAR if none); AUTO_CLAMPED handle types,
  easing AUTO. Old keys within the window (1e-6 slack) go; the others keep frame, value, interpolation, easing, handles
  and types; every key's back, amplitude and period become 0 (the cases). Several windows: a curve with no BEZIER key
  reads every window off the curve as it was and is written once, unless a window reads inside an earlier window's
  moved span (`_moved`); otherwise one window after another, each reading the curve as the last one wrote it. An NLA
  strip is held through its clock (`held::clock`: `_clock`'s two linear keys), a strap through its cache's clock.
- **API**: `hold(keys, setting, windows, scratch) -> &[KeyRow]` (one curve), `held_len` (its count, frames only);
  the batch `held_counts(curves)` then `hold_batch(curves, counts, KeysMut)` (both rayon, writing into the caller's
  columns: the scene file's `key_frame`, `key_value`, `key_interp`, `key_ext.f32`, `key_ext.u8`; nothing allocated per
  key; one `fcurve::Curve` per curve evaluated). `Err`: an easing interpolation on a curve a window reads, windows
  whose steps do not increase or reach `to - 0.5`, unsorted keys, unknown codes.
- **Pending**: the handles Blender's `FCurve.update` sets after each write are `handles::recalc_handles`'s (another
  module, from Blender's numbers), one marked call site (`held::after_write`). Until it lands handles stay as `_held`
  writes them, and the values a later window reads on a Bezier segment (a BEZIER curve, several windows) can differ.
- **Proof** (`tests/blender/held_cases.py` runs the stage's own `hold_all` in Blender 4.2.3; 458 cases: constant,
  linear, Bezier, mixed curves with every handle type, both extrapolations, integer and boolean curves, windows on a
  key, between keys, over either end, touching, apart, past every key, re-phased; strip clocks): every case's key
  count, frames, interpolation, handle types, easing, back/amplitude/period exact; values within 2.2e-6 of the
  curve's value range (fcurve's 64-bit evaluation against Blender's 32-bit), except the pending class above (44 of
  537 such keys off, up to 0.91 of the range). Handle coordinates: reported only (pending).
- **Speed**: 66,000 curves of 30 keys (one in ten Bezier), two windows: 54 to 65 ms on 12 cores warm (count 13 ms,
  fill 40 to 46 ms; 284 ms the first time, fresh buffers faulting in). The stage's Python on the same curves in
  Blender: 3.0 s for 6,600 curves (0.46 ms a curve), 30 s for 66,000 (45 s on the bench's real curves): about 500
  times faster.
- Rerun: `cd mkr && cargo test -p mkr-rig --no-default-features --features held --offline --test held -- --nocapture`;
  `--release ... bench -- --ignored --nocapture`; `bl -b --factory-startup --python
  mkr/mkr-rig/tests/blender/held_cases.py -- --bench 6600`.

