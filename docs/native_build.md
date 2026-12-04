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
| 1 | **The evaluator** (`mkr/mkr-rig`): a saved scene's bones, objects, shape keys, cameras and curve points on every frame, from a scene file | every value of the bench scene on every frame against Blender's own evaluation (the truth dump) | in work |
| 2 | **The walks**: the bake's per-frame rows and by-frame meshes, the sim's sampling, the cameras' searches, the checks, read from the evaluator instead of from Blender's frame changes | the bake's arrays against a Blender bake's; mkr's frames against the reference frames | open |
| 3 | **The stages**: pose, perform, moves, motion, marionette, stepped, shots and the rest keying a native scene, the assets taken from a cache | the native scene against the one Blender's stages make, stage by stage; frames | open |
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
