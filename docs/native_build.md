# The native build: `mk build` without Blender

`mk build` used to run every stage inside Blender and then walk every frame in Blender to bake what mkr draws. After
the solvers moved to the card ([build_speed.md](build_speed.md)) most of a build's time was Blender's Python posing and
keying the cast and Blender's dependency graph evaluating the scene frame by frame: 15 to 31 ms a frame change, tens of
thousands of frame changes a build. The native build takes Blender out of that. The stages run in mk's own process on
a scene held as plain data; a Rust crate, `mkr/mkr-rig`, evaluates it (bones, objects, constraints, IK, drivers, shape
keys, curves, skinned and cached meshes) the way Blender 4.2 does; the bake folder is written from that scene by
`mkmmd/native/bake.py` and `mkr-rig bake`. Blender stays for modelling, done once and kept as PARTS, and as the
reference every native result is compared with.

This document is for whoever builds with it, writes a stage for it or changes it: when `mk build` uses it, how a
stage is written so that it runs on both backends, what each native piece does and how close it is to Blender, how a
change is proved, what it costs and what it cannot do yet.

**Measurements.** Every time below was measured between 2026-12-02 and 2026-12-05 on one 12-core machine shared with
other jobs. Each says its load average where it was recorded, and whether it is wall-clock or CPU seconds (on a loaded
machine CPU seconds are the figure to read). [Measured speeds](#measured-speeds) gathers them in one table.

**The test scenes.** *The bench* is a whole production build: 624 objects, 19 armatures with 4,893 bones, 31 million
keys, 25 cameras, frames 1 to 3101 at 60 fps; Blender built it in 591 s on 3 Dec (wall, quiet machine) and in 444 s on
5 Dec beside other jobs. *The small test projects* (A to E, [The bed](#the-bed-every-stage-against-blenders-golden))
are cut from real projects to run every stage in a minute or two; *project H* is a whole clip of 1,975 frames. All of
them were kept beside the repository until 2026-12-05 ([How a change is proved](#how-a-change-is-proved)).

## Contents

- [When `mk build` builds natively](#when-mk-build-builds-natively)
- [The layers and their state](#the-layers-and-their-state)
- [Writing a stage: the scene interface](#writing-a-stage-the-scene-interface)
- [The native backend](#the-native-backend)
- [Parts and the part maker](#parts-and-the-part-maker)
- [The evaluator](#the-evaluator)
- [The bake](#the-bake)
- [The stages natively](#the-stages-natively)
- [Exactness: what is Blender's to the bit, and what is not](#exactness-what-is-blenders-to-the-bit-and-what-is-not)
- [The transform maths natively (`mkmmd.scn.xf`)](#the-transform-maths-natively-mkmmdscnxf)
- [`mk check`, `mk q` and `mk grip` natively](#mk-check-mk-q-and-mk-grip-natively)
- [How a change is proved](#how-a-change-is-proved)
- [Measured speeds](#measured-speeds)
- [Known limits](#known-limits)

## When `mk build` builds natively

- `mk build` builds natively where it can: in mk's process with no Blender (`mkmmd/native/build.py`), and in Blender,
  saying why in one line, when the native side refuses the project or is not built on the machine. That is `build =
  "auto"`, the default of the user config (`~/.config/mk/config.toml`, or `MK_BUILD`); `"native"` there is as
  `--native`, `"blender"` as `--blender`.
- `mk build --native` builds natively or not at all: a stage the native side refuses fails the build.
- `mk build --blender` builds in Blender, as before: the reference, and what saves a .blend.
- In auto, before anything is built, `mkmmd.native.build.unready()` asks for the native binaries (`mkr-rig`'s library
  and the binary beside it: missing, or of another interface version, gives `mk build: Blender builds this project:
  the native build is not built here: <why>`), then `mkmmd.native.build.refusal(job)` asks every stage the job runs for
  `native_refuses(ctx) -> str | None` (a function of the stage's module; `mkmmd.native.bake`'s for the bake) on the
  build's context over the empty start scene: tables only, about a second for a small project. An answer makes `mk
  build` print one line (`mk build: Blender builds this project: native refuses <stage>: <why>`) and build in Blender.
  A refusal no table foretold (the native model's `ModelError`, a stage that reaches `bpy`, `NotImplementedError`)
  makes it print the stage and why and build in Blender from the start. A table's or a solver's error is not a
  refusal: it fails on both backends.

What is refused today, each from its module's `native_refuses`:

| Stage | Refused when | Why |
|---|---|---|
| cloth | a cast member has a `[cloth.<cast>]` table switched on | Blender's cloth simulation, and the garment bound to the cloth by Surface Deform, which only Blender evaluates |
| text | a word drips (`kinetic.drip`, or `leave = "drip"` on lyrics or calls) | its letters fall by Blender's Random Value numbers, which nothing records |
| text | a `[[text]]` with both `value` and `reveal` | their states are captured apart, not as a product |
| text | a screen word whose orbit tracks an object; a bent word with tracking, wobble or weight; an outline on a wobbling word or on a keyed Tracking (a lyric's spread included) | [Screen type](#screen-type): bent letters moving apart are no longer one shape; Blender grows an outline round each frame's turned or spaced letters, so on a very short rim edge a band turns with that frame's float32 rounding and the welds change with the letters' places: a letter and its outline are no rigid piece, which a record of rigid pieces cannot hold |
| bake | a `[[ring]]` centred on a point | point rings are not baked natively |

Native since the first cut of this page: `[look] breathe` (its probe is a second NATIVE build of the stages that make
materials, with the other palette, started beside the main build and joined at the breathe stage:
`mkmmd/native/breathe_records.py`), `[[freeze]]` windows, `[[ribbon]]`s, screen type and world-placed text with
per-frame words (kinetic, lyrics, calls, outline, backing, `value`, `reveal`, keyed Weight with an outline).

Falling back costs a project that refuses nothing it did not cost before: the dry check is a second. A refusal that
only shows while building costs the native stages already run, then a whole Blender build.

**What a native build writes.** The stages run in `mkmmd.blender.build.STAGES`' order, each
`mkmmd.blender.build.<stage>.run(ctx)` with Blender's `Ctx` on the native scene, from the job Blender's build would be
given (`--until`, `--skip` alike). The report is Blender's (`stages` with seconds, `log`, `frames`, `frame0`) plus
`native`, `cpu` (CPU seconds per stage, children included) and `parts` (the part maker's record). A stage that raises
stops the build: `failed: {stage, error}`, the traceback on stderr, exit 1. Instead of the .blend the build saves a
scene file, `<[project] blend minus .blend>.scene/`, with `build.json` beside it (`native`, `saved`, `blend`, the
parts merged with their names, the mesh dumps). `mkmmd.native.build.last_build(out)` is the one rule for whatever
reads a built scene (`mk check`, `mk q`, `mk grip`, `mk render`, `mk build --bake`): the scene file when its record is
newer than the .blend or there is no .blend, else the .blend. `mk build --native --bake` bakes the saved scene file
again.

**What still needs Blender after a native build.** Modelling a part that is missing or stale (one Blender for the
whole build, [the part maker](#the-part-maker)); frames or layers mkr does not draw (`mk render` hands those to
Blender, which draws from a .blend); a Blender render engine (`mk render` or `mk look` with `--engine eevee`,
`cycles` or `workbench`); `mk serve`; the parity lab's cases from a project. Each says that the scene was built
natively and asks for `mk build --blender`, rather than open the .blend an earlier build left. With no engine named
(`--engine`, `[render] engine`), `mk render` draws a natively built scene with mkr: a scene file has no Blender
engine of its own.

**The native build's stamp** (`mkmmd/native/stamps.py`) is on by default (`native_stamps = false` in the user config,
or `MK_NATIVE_STAMPS=0`, turns it off; `MK_NATIVE_STAMPS=1` turns it on whatever the config says): per stage it records
what the stage read (the mk.toml paths, files, code) and keeps some stages' results, so the next build runs the first
stage whose reads changed and the stages after it, and nothing when nothing changed; `mk build --native
--verify-stamps` builds whole beside it and compares at tolerance 0. Off, a native build always builds every stage.

**The short paths natively** (`mkmmd/native/shortpath.py`, stamps on): a change to some shots' cameras alone, or to a
look alone, is made on the build the last native build kept after `save`, by Blender's rule (`buildstamp.camera_change`,
`buildstamp.look_change`, on the record the stamp keeps: the top-level tables each stage read but through the cut's
plan, which `reads.derived` marks and the rule makes again, what the shots stage read in `<stamp>/shots.json`, what
reads a shot camera on the finished scene by `recamera.facts`, the cast's materials as the shots stage found them),
every other read of every stage as it was. Cameras: the changed shots' cameras made again (`shots.replay`), then
clip and save run as in a whole build, and the bake holds them by a camera-only bake (`mkmmd/native/camerabake.py`):
`mkr-rig bake --cameras A,B --clip` walks the plan of those cameras alone (`Plan::only_cameras`: their `cameras/`,
`camera_clip/` and `lit.cameras/` rows; each frame evaluated only as far as those cameras and their focus need, but
the frames the cameras are live on, which the clip search draws as the whole walk does: `ShownCuts::lean`) and searches
their clip ranges on their live frames alone (`Searcher::new_for`), on the walk inputs the last whole bake kept
(`walk.json` beside the bake). Their rows go into a reflink copy of the bake at the bake's own offsets, with their
records and bake.json's cut and shot table made as the assembler makes them, each patched into bake.json's text in
place when its text keeps its length (else the file is written again); every other byte is the last bake's.
clip.json takes their keys and what the search saw on their frames (its report made again over every camera's keys;
clip.reach.npz, the objects' reach over the live frames, stays), every shot camera's `clip_start` is keyed from it
and the scene file saved. The path's saves append to the scene file: the model, read from the save's keep, knows
the out folder's copy of it as the file it last wrote (`Scene.written_at`), so only the curves changed are written
again (the remade cameras', the clip keys). Without `walk.json`, with other shot cameras than the bake's, or when a camera's lit row is
laid out otherwise, the whole bake runs (the log says why). Looks: every look normalised again (`shots.relook`), bake.json's records
of the looks written (`bake.relook`), then the save as in a whole build (what it keeps is what a whole build keeps
after `save`, so a camera path can start from it), then every shot camera's clip keys from the last search's
`clip.json` put on and the scene file saved again, as the bake keys and saves it (the bake's rows stand). Each
condition under which Blender's path builds whole has the stamp's rule decide instead; the report's `stamps.short`
then names, for each rule, the condition that failed or the read that was not as it was (`cameras: the tables
changed are not [[shot]] alone: pose; looks: …`, `looks: a read is not as it was (bake: file …)`). The keeps after
shots are dropped (they hold the old cameras or looks). The report's `stamps.short`, `cameras` or `looks` say which
path ran; `--verify-stamps` compares it with a whole build.

**What the stamp records after a path** is what it records after a whole build of the same mk.toml, not the path's
history: per stage, the same files, tables and folders, each as it is now. The stages the path ran (clip and save,
or save) are traced as a build's. The stages it kept or restored keep the traces of the build that made them, with
their reads of the tables the rule judged taken at today's values and their stamps of every file the path wrote (the
camera path's `clip.json`) taken as the path left it (`Build.short_finish`): their results are a whole build's
reading those files, which `--verify-stamps` proves. What the path makes in place of a kept stage (the cameras' rows,
the look path's clip keys: `stamps.behalf`) writes as the build, and its reads are none of the stage running then.
So the next build compares as after a whole build: nothing changed is `unchanged`, an edit after a path takes its
own path, and a file a kept stage read from outside the build, changed, runs that stage. Two kinds of watched file
may still differ from a whole build's: a cache the bake reads under the tables' hash (`<cache>/points/<hash>.json`,
read through the cut's plan: the kept trace names the file of the tables it was built from, with the same points),
and the Python library's own files, which go to the stage that first imports them. Measured on the bench (load 3 to
5): a lens, 9.5 s wall, 14 CPU-s (replay 1.7, save 2.1, the camera-only bake 2.6; the stamp's restore, check and
record the rest); a tone's colour, 7.7 s wall, 9 CPU-s (relook 1.3, the save 3.0, bake.json 0.9, then the clip keys
and the second save), against the stages from shots on.

**Blender's backend bakes through the same assembler.** `mk build` in Blender writes its bake with the native bake
too (`mkmmd/blender/build/bake_native.py`, `--baker native`, the CLI's default): Blender captures the built scene as
one whole-scene part, then `mkmmd.native.bake.assemble` and `mkr-rig bake --clip` write the folder in a subprocess on
mk's Python, and the clip search's keys are put on the cameras before the .blend is saved. `--baker blender` keeps
Blender's own frame walk (`bake.py`): the reference, and what the stage falls back to, saying why, when the native bake
refuses the scene (screen type, point rings, `[[look.span]]`s, a world graph using groups or images no material
uses, and every `AssembleError`). A job that does not say gets Blender's walk.

### Environment

| Variable | What |
|---|---|
| `MK_RIG_LIB` | the `libmkr_rig.so` `mkmmd.native.rig` loads (else the repository's `mkr/target/release/`); the `mkr-rig` binary beside it is the one the bake runs: one build of both |
| `MK_PARTS` | the part cache (else the project's `.mk/cache/parts/`) |
| `MK_PART_TIMEOUT` | the part maker's wait for one part |
| `MK_NATIVE_BORROW` | a Blender bake of the same scene to borrow from for what the native bake does not make yet ([The assembler](#the-assembler)) |
| `MK_NATIVE_STAMPS` | `1` or `0`: the native build's stamp on or off, over the user config's `native_stamps` (on by default) |
| `MK_NATIVE_KEEP` | `all`: a kept result after every stage (each restore boundary); `check`: each keep restored at once into a fresh scene and compared (`--verify-stamps` sets it) |
| `MK_NATIVE_FROM` | a stage: run from it as if its reads changed, restored from the keep before it |
| `MK_STAGE_DUMPS=DIR` | the scene file after every stage into `DIR/<NN>_<stage>/`, a line a stage into `DIR/stages.jsonl` (both backends); `MK_STAGE_DUMPS_SCENES=0` the lines only; `MK_STAGE_DUMPER=FILE` dumps with that `scene_dump.py` |
| `MK_STAGE_PROFILE=DIR` | each native stage under cProfile on the CPU clock: `<stage>.prof` and its top 25 in `<stage>.txt` |

## The layers and their state

| Layer | What | Proof | State |
|---|---|---|---|
| 1 | **The evaluator** (`mkr/mkr-rig`): a saved scene's bones, objects, shape keys, cameras and curve points on every frame, from a scene file | every value of the bench on every frame against Blender's own evaluation (the truth dump) | done: every bone and object is Blender's to the bit on the bench's 3101 frames, those IK moves included |
| 2 | **The walks**: the bake's rows and by-frame meshes, the clip search, the bend fit, the checks, read from the evaluator instead of Blender's frame changes | the bake's arrays against a Blender bake's (`bakediff`); mkr's frames | done for every kind but those [refused](#when-mk-build-builds-natively): one walk a bake (`mkr-rig bake --clip`) |
| 3 | **The stages** on a scene interface with two backends, the assets taken from a part cache | each stage's scene against the one Blender's stages make (`mkr-rig diff`), the bake, frames | every stage ported; every stage runs natively but cloth; project A and the bench build end to end with no Blender |
| 4 | **The cutover**: the native build is `mk build`, Blender's the reference a parity bed runs | the beds; the bench's times | done on 5 Dec: `build` is `"auto"` by default (native unless the native side refuses the project or is not built), `--blender` and `build = "blender"` keep Blender's |

The rules every piece of `mkr-rig` follows:

- **Blender 4.2.3 is the reference.** A case is whatever that Blender computes; where its documentation and its
  numbers disagree, the numbers win. One Blender runs at a time (memory).
- **Nothing is copied or translated from Blender's source code** (mk-mmd is not GPL): nobody working on this reads
  it. Behaviour is found from Blender's numbers alone, by cases recorded from a running Blender, and written from the
  maths.
- 64-bit floats in the evaluator where an iterative solve needs them, 32-bit where Blender's bits are matched; glam's
  types through `crate::math`. A matrix is Blender's: column vectors, the translation in the last column; files and
  cases hold it as 16 numbers row-major; a quaternion is Blender's `(w, x, y, z)` at the boundary. Angles in radians;
  frames are Blender's frame numbers (floats).
- A module is pure: functions of their arguments, no I/O (but `scene` and `truth`, which read files), no globals, no
  `unsafe` (but `cabi`). An input it does not implement is an `Err` naming it, never a silent guess.
- A case agrees when every matrix entry is within 2e-5 of Blender's (metres and unit vectors; 1e-4 where a module
  says why). Each module's doc comment says where it differs from Blender and by how much.
- Tests: `mkr/mkr-rig/tests/<module>.rs` (`#![cfg(feature = "<module>")]`) reads cases from
  `mkr/mkr-rig/tests/data/<module>/` (each file under 300 KB), written by `mkr/mkr-rig/tests/blender/<module>_cases.py`
  inside Blender (`blender -b --factory-startup --python THAT.py -- OUTDIR`; seeded, so it writes the same cases
  again). Cases cover every option a module takes at awkward values (negative scale, 180 degree turns, an influence
  of 0.3), not only one project's settings. One module alone: `cd mkr && cargo test -p mkr-rig --no-default-features
  --features <module> --offline`. Only crates already in `mkr/Cargo.lock`.
- No project, character or product names in code, tests or docs; bone names in test data are made up.

## Writing a stage: the scene interface

A stage reaches the scene through ONE door, `ctx.sc` (`scn.current()` for a helper without a context): the interface
of `mkmmd/scn/__init__.py`, whose docstrings are the contract of every verb. Two backends answer it with one
behaviour:

- **Blender's** (`mkmmd/blender/scn_bpy.py`): the handles ARE Blender's objects (`sc.objects` is `bpy.data.objects`),
  the verbs call Blender as the stages always did. A build through it is the build before the port, to the byte: the
  proof of a port, and the reference the native build is compared with.
- **The native one** (`mkmmd/native/scn_native.py`): the scene is plain data in this process, its handles answer the
  same names from that data, its verbs compute with `mkr-rig` and numpy ([The native backend](#the-native-backend)).

### The rules

1. **No `bpy`, `bmesh` or `mathutils` import** in a stage module. Vectors and matrices come from `from mkmmd.scn
   import xf` (`xf.Vector`, `Matrix`, `Quaternion`, `Euler`, `BVHTree`, `KDTree`): inside Blender these are
   mathutils' own, so nothing changes by a bit; outside it they give mathutils' bits ([xf](#the-transform-maths-natively-mkmmdscnxf)).
2. **Handles are data, verbs compute.** Read and write a handle's STORED properties by Blender's own names
   (`ob.name`, `ob.parent`, `ob.rotation_mode = "QUATERNION"`, `arm.data.bones[b].matrix_local`, `ob["mk_x"] = 1`,
   `ob.constraints.new("IK")` and its settings, `cu.bevel_depth = r`). Everything that COMPUTES goes through a verb:
   never `ob.matrix_world` read on a frame, `pb.matrix`, `pb.head`, `pb.tail`, `evaluated_get`, `to_mesh`,
   `bound_box`, `FCurve.evaluate`, `keyframe_points` writes, `driver_add`, `bpy.data.*.new`, `frame_set`,
   `view_layer.update`.
3. **A walk is ONE `sample`** for all its frames: build a `scn.Request`, ask once, then do the per-frame arithmetic as
   numpy over the `[F, ...]` arrays. Where the old code did that arithmetic in mathutils (`M @ v`, `A @ B`,
   `M.to_3x3().normalized()`), use `xf.matvec`, `xf.matmul`, `xf.normalized3` and float32 numpy: mathutils' float32
   arithmetic to the bit. Never compute in float64 numpy what mathutils computed in float32: the build's bytes change.
   A float64 product that feeds a stored value, a key frame or a discrete choice goes through `mkmmd.core.exact`
   (`mm`, `mv`, `inv`, `norm`): Blender's numpy (1.24, no BLAS) and the CLI's (2.x, OpenBLAS, fused multiply-adds)
   differ in the last bits of `@` and `np.linalg.inv`; `exact` gives Blender's bits in both.
4. **No behaviour change.** Through Blender's backend the scene after the stage and the bake are the bytes before the
   port (but mmd_tools' per-run `mmd_bind<id>` node names). [How a change is proved](#how-a-change-is-proved).
5. **Hold to the order of making and walking.** In Blender's backend a `sample` updates the view layer and changes
   frames: whatever exists then is evaluated (bounds, `dimensions`, evaluated meshes are saved with the file); an
   object made after the stage's last evaluation is saved unevaluated. Make before the `sample` what the stage made
   before its walk.
6. **Blender's chores belong to the backend**: selection, `mode_set`, `view_layer.update`, `scope.only`, `walkmemo`,
   going back to the frame you came from, purging an old object before a rebuild. A stage drops them; if it depended
   on one, the verb that needs it does it.
7. **A shared helper** that touches Blender keeps its old signature for unported callers and gains the ported form
   beside it (`targets.point`; `targets.ask` + `targets.points`); the last caller's port deletes the old form.
8. **Speed**: nothing per frame, per key or per vertex in a Python loop where it can be numpy; a heavy inner loop over
   a whole clip belongs in `mkr-rig`. A stage that keys and samples takes tenths of a second.
9. **Where the native side cannot do something yet**, the stage module declares it in its `native_refuses(ctx)`, from
   the tables alone, as one sentence ([When `mk build` builds natively](#when-mk-build-builds-natively)).

### `sc`: the collections and the verbs

- Collections by Blender's names: `sc.objects`, `armatures`, `actions`, `collections`, `materials`, `meshes`,
  `curves`, `cameras`, `lights`, `node_groups`; `sc.scene` (custom properties, `camera`, `timeline_markers`, `render`,
  `view_settings`); `sc.frame_start`, `frame_end`, `fps`, `frame_current`.
- `sc.sample(req, frames, memo=None, then=None, scoped=True) -> Sample`: `req.world(ob)`, `req.bones(arm,
  names|None, matrix=, head=, tail=)`, `req.shapes(ob, names|None)`, `req.hidden(ob)`, `req.prop(ob, "mk_x")`,
  `req.basis(ob)`; results `got.matrix_world(ob)` `[F,4,4]`, `got.bones(arm)` (`.names`, `.index(name)`, `.matrix
  [F,B,4,4]`, `.head`, `.tail [F,B,3]`, armature space), `got.shapes(ob).value [F,K]`, `got.hide_render(ob) [F]`,
  `got.prop(ob, name) [F]`, float32; `got.take(rows)` a subset of frames. `memo="<walk>"` keeps the readings for a
  build of one member's change; a frame like 12.5 is `frame_set(12, subframe=0.5)`; `then` the frame the scene is
  left on (default where it was; `"last"` for a walk that ended inside its scope with no frame change after it);
  `scoped=False` for a walk that was a plain `frame_set` loop (a scoped walk drops the selection of what it hid).
- `sc.goto(f)`: the scene on frame `f` for the static reads and writes after it. `sc.update()`: Blender's view-layer
  update (natively the write-back of stored matrices, bounds and dimensions).
- `sc.world(ob)`: a world matrix where the scene stands. `sc.place(ob, M)`: `ob.matrix_world = M`.
- `sc.mesh(ob, frame=None) -> Mesh` (`vertices` object space, `triangles`, `polygon`, `matrix_world`, `.world()`,
  `.bounds()`); `sc.geometry(ob) -> Geometry` (rest vertices, polygons, loops, triangles, weights in Blender's own
  order, shape keys, UVs, `group_names`); `sc.bounds(ob)`.
- `sc.key(owner, path, index, frames, values, interp, replace, group, extrapolation)` → the F-curve handle;
  `sc.key_insert` (the keys and action `keyframe_insert` makes); `sc.keys(owner, path, index)`; `sc.curve(owner,
  path, index, frames)`; `sc.key_columns` / `sc.put_columns` (many curves' keys as arrays); `sc.key_many`.
- `sc.make(kind, name, collection, parent, **kw)`: `"collection"`, `"empty"`, `"mesh"` (a `core.shell.Mesh`),
  `"mesh_data"` (vertices, faces, `edges=`, `attributes=`, `materials=`), `"curve"`, `"camera"`, `"light"`,
  `"material"`, `"marker"`, `"action"`, `"strip"`; `sc.remove(thing)`.
- `sc.drive(owner, path, index, kind, expression, variables=[(name, id, data_path)])`.
- `sc.shape_key(ob, name, co, slider_max)`, `sc.attribute(ob, name, values)`: a stage's own geometry on a part's mesh
  (the hand-over below).
- `sc.view(camera, points)`: points through a camera, as `world_to_camera_view`.
- `sc.part(kind, name, "module:function", *args, table=, files=, palette=, makers=)`: a set, prop, model, motion,
  material, node group or type through the part cache ([Parts](#parts-and-the-part-maker)).
- `sc.ext("<group>")`: the group's extension module (below). `sc.save(path)`.

### The idioms and their replacements

| bpy idiom | replacement |
|---|---|
| `frame_set(f)` + `ob.matrix_world` in a loop over frames | `req.world(ob)`; `got.matrix_world(ob)` |
| `pb.matrix`, `pb.head`, `pb.tail` per frame; `pose.bones.foreach_get("matrix")` | `req.bones(arm, names, matrix/head/tail=True)`; `got.bones(arm)` (armature space: `xf.matvec(W, head)` for world) |
| `key_blocks.foreach_get("value")` per frame | `req.shapes(ob)`; `got.shapes(ob).value` |
| `ob.hide_render` per frame; an animated custom property per frame | `req.hidden(ob)`; `req.prop(ob, name)` |
| `scope.only(objs)` + `walkmemo` around a walk | gone: `sample` does both |
| `ob.matrix_world` read once where the scene stands | `sc.world(ob)` |
| `ob.matrix_world = M` | `sc.place(ob, M)` |
| `ob.evaluated_get(dg).to_mesh()` + `foreach_get`, `bound_box` | `sc.mesh(ob, frame)` |
| `BVHTree.FromPolygons` over an evaluated mesh | `xf.BVHTree.FromPolygons(sc.mesh(ob).world(), tris)` |
| `me.vertices` / `polygons` / `loops` / `loop_triangles`, `vertex_groups`, `key_blocks[k].data`, `uv_layers` | `sc.geometry(ob)` |
| `keys.set_fcurve`, `fcurves.new/find`, `keyframe_points.add/foreach_set`, `fc.update()` | `sc.key(...)` (the `keys.*` helpers call it) |
| `keyframe_points.foreach_get`, `fc.extrapolation`, `ad.action` read to get keys | `sc.keys(owner, path, index)` |
| `fc.evaluate(f)` in a loop | `sc.curve(owner, path, index, frames)` |
| `keyframe_points.insert(f, v, options={"FAST"})` | `sc.key(...)`, then the key type MOVING_HOLD written on the returned curve's keys (what `insert` leaves) |
| `bpy.data.objects.new` + `link` + `parent`, `SH.purge` | `sc.make("empty"/"curve"/"camera"/"light", name, coll, parent)` |
| `SH.mesh_object(name, mesh, coll, parent, mat_of)` | `sc.make("mesh", name, coll, parent, mesh=, materials=)` |
| `build.collection(name)` | `sc.make("collection", name)` |
| `bpy.data.actions.new`, `ensure_action` | `sc.make("action", name, owner=)` |
| `scene.timeline_markers.new(name, frame=)` | `sc.make("marker", name, frame=, camera=)` |
| `bpy.data.*.remove`, `SH.purge` alone | `sc.remove(thing)` |
| `driver_add` + `variables.new` + `targets[0].id/data_path` + `expression` | `sc.drive(...)` |
| `bpy.ops.mmd_tools.import_model`, the set and prop builders, a VMD import | `sc.part(...)` |
| `bpy.ops.wm.save_as_mainfile` | `sc.save(path)` |

Belongs in the backend (drop it from the stage): `Scene.frame_set` outside a walk, `ViewLayer.update`,
`evaluated_depsgraph_get`, `Object.evaluated_get`, `Object.original`, `hide_viewport=` (scope's), `select_set`,
`objects.active=`, `select_all`, `mode_set`, `FCurve.update`, `Mesh.update`, `calc_loop_triangles`,
`animation_data_create`, `rigidbody.world_remove`. Reflection (`bl_rna.properties`, `path_resolve`, `as_pointer`)
belongs only in code that walks Blender's types.

### A walk, ported

Before: a frame change a pose, mathutils on each.

```python
with SCOPE.only(watch):
    for i, f in enumerate(shown_f):
        sc.frame_set(int(f))
        tied[i] = _point(ctx, P["from"], f"{where} from")
        tie[i] = _frame(ctx, P["from"]) @ turn
        A[i] = tied[i] + tie[i] @ knot
sc.frame_set(was)
```

After: what the walk reads is asked first (helpers add to one `Request`), one call reads it, the per-frame
arithmetic is numpy over the arrays (`targets.points` is `targets.point` over `[F, ...]` arrays with `xf.matvec`;
`_frame` is `xf.normalized3(xf.matmul(W, P)[:, :3, :3])`).

```python
req = Request()
W = _walk(ctx, P, req)                                   # targets.ask(ctx, ref, req) for each thing read
got = sc.sample(req, W["frames"], memo="yarn")           # every frame at once
tied = targets.points(ctx, P["from"], got)
tie = _frame(ctx, P["from"], got) @ turn
A = tied + tie @ knot
```

Several walks of one stage over the same frames may share a `sample` (`got.take(rows)`), but only when they read the
same objects: a sample evaluates every object asked on every frame asked. Making things: `make` creates (and replaces
an old one of the name); the settings are handle writes:

```python
o = ctx.sc.make("curve", name, coll, parent, splines=[("POLY", pts)], materials=[mat])
o.data.dimensions = "3D"
```

`keys.set_fcurve(owner, path, index, frames, values, interp=, replace=, group=)` keeps its signature and calls
`sc.key`; a caller that used the returned F-curve keeps it (`fc.extrapolation = "LINEAR"` is a handle write).

### What is not a verb: the extension modules and the three kinds

A verb is CORE: something every backend must answer (evaluation in any form, keys and curves, making and removing
scene things, drivers, parts, saving, the collections). Anything else a stage does that is Blender tooling or
modelling (node groups and node settings, typed mesh attributes, images, a probe build, linking, RNA helpers,
material graphs) lives in the group's EXTENSION MODULE `mkmmd/blender/scn_ext_<group>.py` (plain functions taking
`sc` first, each docstring its contract), called as `ctx.sc.ext("<group>").fn(ctx.sc, ...)`. Each function is one of
three kinds, written down in the module's docstring:

- **It computes on the scene** (reads, keys, arithmetic): its native twin is in `mkmmd/native/scn_ext_<group>.py`,
  same signature and results, numpy and `mkmmd.native.rig`, one `sample` and arrays, never a Python loop per frame.
- **It models something that depends only on tables, files, the palette and code** (a set, a prop, a model, an
  imported motion, a material or node group made by library code, a font's text mesh): that is a PART, asked for with
  `sc.part(...)` on both backends. No twin.
- **It changes a part's mesh or material in place, or makes a mesh from the scene's state** (shape keys and an
  attribute on a guitar string, a strap fitted to the body, a rebuilt material graph): a HAND-OVER. The arrays go
  through `sc` (`sc.make("mesh_data")`, `sc.shape_key`, `sc.attribute`, a material's lit record `mat.lit`), the native
  model keeps them, and the save writes them under `<scene file>/handover/` (`meshes/<object>/` mesh dumps,
  `materials.json`, `handover.json`; `mkmmd/native/scn_handover.py`), where the bake's assembler reads them.

### A stage outside Blender

`python -m mkmmd.native.build PROJECT SCENE OUT --stage S[,S...] [--parts DIR] [--make-parts] [--dumps DIR] [--out
BLEND] [--state-out FILE] [--state-in FILE] [--remap OLD=NEW] [--meshes DIR] [--profile DIR]` runs stages from a scene
file (`-`: the start scene) with no Blender: a `bpy` that raises on any attribute (a stage that reaches it is not
finished), Blender's `Ctx` on the native scene. Its context is what the stages before leave, made by the stages' own
helpers from the scene file and the parts (`cast.member`, `sets.Set`, `props.held` with the part's `measure`). What
lives only in memory (pose's base, IK and hands, wear's `worn` and strap colliders, flight's `flights`) comes from
running those stages in the same run, or from `--state-out` of an earlier one (every attribute the stages left on
`ctx`, the scene's datablocks pickled by collection and name). Without `--make-parts` a missing part is refused by
name. This is how one stage is proved alone, from Blender's scene after the stage before it, and how a build is
resumed from any stage's dump; `python -m cProfile -o X.prof -m mkmmd.native.build ...` profiles one.

## The native backend

`scn_native.Scene` answers the interface with no Blender: its handles are the native scene model's
(`mkmmd/native/model*.py`), its verbs compute with `mkr-rig` in the process (`mkmmd.native.rig`) and numpy, and
`scn_sync.Sync` keeps the evaluator in step with the model.

### The scene file

Everything of a saved scene the evaluator needs to compute every bone, object, shape key value, camera and curve point
on every frame without Blender, and what the stages and the bake read of it. `blender -b SCENE.blend --python
mkmmd/blender/scene_dump.py -- OUTDIR` (or `scene_dump.dump(OUTDIR)` inside Blender) writes `scene.json` (the
structure) and the raw little-endian arrays it names under `arrays` (`{file, dtype, shape}`). `mkr-rig`'s `scene`
module reads it (`Scene::read`); the native model reads and writes it; the native build saves one.

- **Keys**: every F-curve's keys (actions', NLA strips' own, drivers') in `key_frame.f32`, `key_value.f32`,
  `key_interp.u8` `[N]` (Blender's codes, the table in `enums`); a curve's keys are `keys: [start, count]`. A curve with
  a key neither constant nor linear also has rows from its `ext` start in `key_ext.f32` `[M, 7]` (handles, back,
  amplitude, period) and `key_ext.u8` `[M, 3]` (handle types, easing). Values are Blender's 32-bit floats as stored.
- **`fcurves`**: data path, array index, extrapolation, mute, group, keys, modifiers, and `discrete`, `integer`: the
  DISCRETE_VALUES and INT_VALUES flags RNA does not show but which change values (`keyframe_insert` sets INT on an
  integer property, both on a boolean or enum; `fcurves.new` sets none), measured with `FCurve.evaluate` inside a
  segment where they show; `null` where they make no difference. `actions`: name, `id_root`, frame range, cyclic, curves.
- **`anim`** per datablock with animation data (a material's or world's node tree `embedded`): action and its blend,
  extrapolation and influence, NLA tracks bottom to top with their strips (every timing, blend and influence setting,
  their own curves, meta strips' strips), drivers (type, expression, variables and targets, a single property's value
  when dumped).
- **`objects`** (every object, `in_scene` for the scene's): type, data, parent and its type, bone and vertices,
  `matrix_parent_inverse`, channels and deltas, `hide_render`, `hide_viewport`, `matrix_world` as saved, collections,
  constraints and modifiers in order (a Geometry Nodes modifier's inputs), ID properties with their hard ranges
  (`custom_ranges`) and UI defaults (`custom_defaults`, which the NLA takes for a channel nothing plays), every simple
  property (`props`), `material_slots`, and an armature's `pose` (IK solver, per bone its rotation mode, channels, IK
  locks, limits, stiffness and stretch, constraints, ID properties).
- **`armatures`**: `pose_position` and per bone (parents first) parent, head, tail, length, `matrix`, `matrix_local`,
  the connect, inherit, local-location, relative-parent and deform flags, `bbone_segments`.
- **`shape_keys`** (user, relative, reference key, `eval_time`, blocks with value, slider range, `relative_key`, mute,
  interpolation, vertex group); **`meshes`** (vertex count, shape keys, `materials`); **`curves`** (settings, splines,
  points with radius, tilt, weight, Bezier handles); **`cameras`**, **`lights`**.
- **`scene`**: frame range and step, current frame, fps, time remapping, camera, markers, the rigid body world;
  `collections` with children, objects and hide flags; view layers and the objects hidden by the outliner's eye.
- **The scene's settings**: `render` (every RenderSettings value, `image_settings`, `ffmpeg`, nested), `view_settings`
  (with its curve mapping), `display_settings`, `sequencer_colorspace_settings`, `eevee`, `display` (`shading`),
  `unit_settings`, `studio_light` (the preferences' studio light the shading names); `worlds` (settings and the node
  graph in the bake's GRAPH format with the groups, images and objects it uses); `materials` (name, `use_nodes`,
  custom properties: settings and graphs are the parts'). `mkmmd/native/settings.py: records(doc)` makes from them the
  bake's `lit.view` (but its LUT and spans), `lit.film`, `lit.render`, `lit.eevee`, `lit.world` and `workbench`,
  equal to Blender's on project A, the bench and a project with a 213 KB world graph; a scene file dumped before the
  settings is refused (`SettingsError`). They are about 15 KB of `scene.json`.
- **Generic values** (a constraint, modifier, F-curve modifier, camera, curve settings, an object's `props`): every
  property in `bl_rna.properties` with a simple value (enums as strings, a flag enum a list, arrays flattened, a
  datablock `{"id_type", "name"}`, nested structs to a set depth, non-finite floats as `"inf"`, `"-inf"`, `"nan"`).
  Rust reads them through `scene::Generic`, whose `Err` names the thing and the missing key.
- **Not dumped**: mesh geometry (the mesh dump's), the file's other scenes, materials' settings and node trees (the
  parts'), physics and particles, bone collections' contents and custom shapes, B-Bone shape settings past
  `bbone_segments`, keyframe types and selection. Names are unique per datablock kind.

The bench's scene file is 306 MB (`scene.json` 30 MB; 31.2 M keys, 15,189 F-curves); the dump takes 4 to 6 s inside
a Blender that has the file open.

**The truth dump** (`mkr-rig`'s `truth` module) is what Blender evaluates on every frame, for checking the evaluator:
`truth.json` and raw float32 arrays: frames; per armature `pose_bone.matrix` `[F, B, 16]`; every object's
`matrix_world` `[F, N, 16]` and `hide_render`; shape-key values; cameras' lens, shifts, sensor and clip; curves'
evaluated points.

**The mesh dump** (`mkmmd/blender/mesh_dump.py`, format 2): a mesh's static data from `object.data` (no modifier) as
`mesh.json` and `mesh.bin` (arrays at 16-byte aligned offsets): positions, edges, corners, faces, Blender's loop
triangles, rest corner normals (custom included), vertex group weights dense and in each vertex's own order
(`deform_offsets`, `deform_group`, `deform_weight`), every shape key block's positions, every non-internal attribute
(`attr:NAME`), UV maps, colour attributes, material slots. A NODES-modified object's evaluated mesh is dumped the same
way with `"evaluated": true`. `meshcache::Mesh::read` reads it.

### The native scene model (`mkmmd/native/model*.py`)

- **Files**: `Scene.read(dir)` parses `scene.json` and memory-maps the key arrays read-only; a curve not written keeps
  its keys in the maps, the first write gives it its own small arrays. `scene.write(dir)` writes the F-curve table in
  the dump's order; unchanged arrays are reflinked, changed ones streamed in runs (written curves a run at once).
  Written again into the folder it last wrote (the bake's save after the clip keys), or into a copy of the folder it
  was read from that `written_at` names (a short path's saves: the stamp's keep of the save copied to the out
  folder), the curves not changed since keep their place in the key files and only the others are appended (the
  format places a curve's keys by its `keys` and `ext`); `scene.json` is written whole each time. A key file whose
  replaced, dead rows pass half its live ones (`DEAD_SHARE`), or that is not the length the last write left, is
  written whole instead. The key files are written on a thread of their own while `scene.json` is encoded (`_KeyWriter`; the write
  waits for it before it returns); `scene.json` indented as the dump writes it is the C encoder's compact text with
  the newlines and indents put in by `mkr-rig`'s `cabi_json` in one pass (`model_json.py`). Lossless: a small scene
  byte for byte, the bench record for record and key for key. The hand-over's computed corner normals are kept in
  the process by a digest of their inputs: a mesh saved again costs none.
- **Handles**: `sc.objects`, `meshes`, `armatures`, ... are `bpy.data`'s (Blender's order: by name, case-folded;
  `[name]`, `[i]`, `get`, `in`, `new`, `remove`); `scene.objects` in Blender's collection-walk order; the same record
  is the same handle (`is` holds). Names a handle class defines answer first (parents, children, data, constraints,
  modifiers, pose, animation data, strips, drivers, key blocks, splines); every other property comes from the RNA
  table, read from the record and written checked. Vectors, quaternions, Eulers and matrices are `xf` values over
  storage the handle keeps (in-place writes go through), stored in 32 bits.
- **Blender's defaults and rules** (`mkmmd/blender/rna_dump.py`, run once into `mkmmd/native/rna_defaults.json` and
  `tests/data/native_model*.json`): per RNA struct every property's type, length, read-only flag, hard range, enum
  items (run-time enums such as view transforms, looks per transform, units, display devices, read off Blender's
  refusal of a bad item: `dynamic_enums`), pointer type and new-instance value; per kind made new the record a new
  one has. A write clamps to the hard range, stores floats in 32 bits, refuses a float for an integer, checks enums,
  array lengths, read-only and pointer types, and names the type of an unknown name. Recorded and followed: shape key
  slider ranges, a key block's `frame`, an action's `frame_range`, strip naming and overlap, `driver_add`'s default
  expression, driver variable names, an action rooted on another ID kind, ID property writes unclamped, removed parents
  and targets, a colour look mapped by name when the view transform changes, NLA strip frame coupling, constraint
  `is_valid`, spline resolutions, `rotation_mode` conversion (Blender's bits), material slots and `active_material`,
  modifier ID properties and their drivers.
- **Names**: at most 63 bytes; a taken name becomes `base.NNN` with the lowest free number from 1 (past 999:
  `b.1000`); per datablock kind, per stack for constraints, modifiers, tracks and key blocks, per animation data for
  strips. A rename follows every reference.
- **Computed reads are refused** (`Computed`, naming the verb to use): an object's `matrix_world`, `matrix_basis`,
  `matrix_local`, `bound_box`, `dimensions`, `to_mesh`, `ray_cast`, `evaluated_get`, `visible_get`; a pose bone's
  `matrix`, `head`, `tail`, `length`; `FCurve.evaluate`; a mesh's geometry; `Scene.frame_set`. `matrix_world =` goes
  through the backend's `place`, `matrix_basis =` is decomposed with Blender's bits. What the scene file does not hold
  is `NotInScene` (settable, kept from then on); what the model does not hold is `NotModelled` (node trees as
  writable graphs, images, libraries, the selection, mmd_tools' data).
- **Changes**: `sc.generation` counts every change (handle writes, keys, new, remove, link, rename; in-place writes
  into handed-out values found by comparing bytes); `sc.mark()` / `changes_since(mark)` / `keys_changed_since` say
  which curves and datablocks moved; `sc.store_values(slots, values)` is the frame change's write-back;
  `sc.before_read(who)` is called before the first read of a stored value (the lazy frame change);
  `absorb_keys` and `reindex` after a part is merged. `FCurve.update()` is Blender's: keys sorted, those nearer than
  0.01 merged, handles recalculated by `mkr-rig`.
- Tests: `tests/test_native_model.py`.

### The verbs natively (`mkmmd/native/scn_native.py`)

- **`sample`**: objects' world matrices, bones (`matrix`; `head` its translation, `tail` head + y axis × length in
  float32, Blender's bits), shape keys, `hide_render`, custom properties (a slot when animated, else the stored
  value), `basis` (the channels' slots composed); float32 out. An object the evaluator leaves unsupported is refused,
  not guessed. A scoped sample deselects every visible object outside what it depends on, as Blender's `scope.only`.
- **The frame change is lazy.** `sample`, `goto`, `update` and a merged part OWE a frame change (the evaluator's
  version pinned, nothing computed). A stored read of datablock `who` evaluates only what it needs on each owed frame
  change (`rig.Scene.settle_part`: those objects' matrices and the slots wanted, bit for bit the whole frame's) and
  decides object by object, in Blender's order, whether the change moved it; the save evaluates each owed change whole
  once. Each frame change binds the scene camera to the last marker with a camera at or before the frame. Leaving a
  scoped walk (`then="last"`), as recorded in Blender: objects outside the walk untouched since their last evaluation
  retain their values and matrices; those changed since are evaluated at the frame. A stage that keys and samples never
  pays a frame change.
- **Saved bounds** are rules run lazily on the frame change: a made mesh's box, curves' boxes (the bevel mesh's,
  `curvemesh`), an auto texture space, `dimensions` (the box's extent times the world matrix's float32 column lengths,
  Blender's bits), an armature's box (the heads and tails of its visible pose bones taken to world space, the two
  corners of their box carried back by the world matrix's inverse: Blender's float32 order and its 4×4 inverse, so its
  bits 300 m from the origin too).
- **`world(ob)`** pays that object's owed frame change, then returns its stored `matrix_world` (the evaluator's
  float32 result, or the matrix `place` gave). **`place(ob, M)`** stores `M` as `matrix_world` (Blender keeps it) and
  writes the channels, `matrix_basis` and `matrix_local` from it with Blender's object code (`rig.apply_world`, 4,200
  recorded cases bit for bit); the save rewrites every object child's `matrix_local` from the stored worlds by Blender's
  rule.
- **`key`**: sorted and normalised as `FCurve.update`, Bezier handles recalculated (`rig.recalc_handles`), the dump's
  `discrete`/`integer` on a new curve; `key_many` in one pass (merging writes too, `key`'s merge per curve). The
  keying helpers (`blender/keys.py`: a bone's rotation or location curves, `key_vec`, `key_morph`) and the stages'
  per-hand and per-string loops write through `key_many`. **`curve`**: `rig.curve_eval`. **`drive`**,
  **`make`** (Blender's purge of a name before), **`remove`**, **`geometry`**, **`save`** (the scene file and the
  hand-over).
- **`mesh`**: a made mesh from its vertices; a scene mesh through `rig.Scene.skin` and its mesh dump.
- **`part`**: `<cache>/<kind>_<name>/` merged (placed from the table for sets and models) when fresh, made by the
  part maker when not; the maker's `returns` decoded to this scene's handles; handles held stay valid. Materials get
  `mat.lit` from the part's capture; node groups their interface from it; the part's `effects` (an action a maker
  assigned, the selection) applied after the merge.
- **Refused, naming what is missing**: a missing or stale part without a maker, `files()` (the scene file keeps no
  images or fonts), an enum `key_insert`, node materials as writable graphs, fonts, node groups beyond their interface.

### The evaluator kept in step (`mkmmd/native/scn_sync.py`)

The evaluator runs on a parsed copy of the model's scene in `mkr-rig`; `Sync` sends it only what changed:

- nothing changed: the evaluator and its samplers as they are;
- keys of existing curves: `rig.Scene.set_keys`, a new version of the scene with those curves' key ranges in new
  arrays (no scene text);
- anything structural (a new object, curve, constraint, collection link, a merged part): a PATCH of the parsed scene
  (`rig.Scene.patch`, below): the records marked changed, every datablock the evaluator was not sent, the new or
  written curves with their keys;
- the whole text again only for a remove or rename, or when the read key arrays changed otherwise than by a part
  merged. A merge (`Scene.part`) first brings the evaluator in step (`Sync.merging`), so the merge alone lies between
  them: its records go as a patch with every collection and the view layers, and its curves' read keys are copied
  after the keys already handed over (`_append_read`), not the whole text encoded and parsed again.

Which objects a frame change or `update` evaluates for keys written (`keyed_objects`) comes from the curves made or
written since the mark alone (`model.Scene.fcurves_touched_since`), with no map of every record to its datablock: a
model read back from a keep pays for what changed since, not for a walk of the whole scene.

Every lazy and every patched path is checked against the eager one: a run that pays every frame change at once saves
the same bytes, and patch on or off gives identical trees on every stage of three projects. Counts and times are in
`sc.sync.counts` and `sc.sync.times`; tests `tests/test_scn_speed.py`.

**What a walk leaves.** A `sample` first updates the view layer where the scene stands, as Blender's backend does
(`update`): what was keyed or changed since its last evaluation is evaluated there, so an object the walk leaves out
keeps that, not one of the walk's frames. A `sample(..., then="last")` ends inside Blender's `scope.only`: every
visible object outside what the walk reads and depends on was hidden for the walk and is put back on leaving, then
the view layer is updated on the walk's last frame. Putting back animates nothing again (recorded through Blender on
a sim stage: no stored value changes at a scope's exit). So the exit writes that frame's values into the walk's
objects, those changed since the frame change before (keys written: Blender keeps their update while they are
hidden), the objects whose hide_viewport is keyed and what the scene's cameras read; what depends on any of those (an
armature's meshes, a parent's children, a bone's child) gets matrices and bounds only, and its own keyed values
(`hide_render`, shape keys, its own channels) stay those of the frame change before it: a keyed object put back keeps
its stored channels and its unanimated child follows them. An `update` works the same way: the keyed objects'
animation is evaluated, what depends on them gets its matrices and its drivers' results. An object its keyed
hide_viewport hides on the frame is left out of all of it and keeps what it had, unless an evaluated object needs it
(its parent, a constraint's or a bone constraint's target, a transform variable of its drivers): Blender evaluates
that one all the same. Bounds follow: a mesh that deforms by its shape keys alone keeps the box of its stored key
values (the last frame change that wrote them), whatever the walk's last frame would give. Removing a modifier frees
an object's evaluated geometry in Blender: until a frame change evaluates it again, a curve's saved box is that of its
stored control points, each widened by its radius on every axis (a Bezier point's handles as they stand, a NURBS
point's weight left out), read when the scene is saved (recorded through Blender 5.2; bed_a sim's cable, keyed after
its hook is removed).

**What a look costs.** Preparing the document for a patch costs what changed since the last look: a kept array (a
value handed out that writes through) is flushed into its record when first seen or when its record was logged since
(`Scene.generation` logs in-place writes), an action's frame range is recomputed only when it or one of its written
curves changed. A changed armature object's armature data goes with it only when the data was written (its writes are
marked) or the evaluator may lack it (the object entered the scene, or points at other data). A walk's keyed hides
(`_walk_debts`: where a hidden object keeps the last walk frame showing it) are one sample of the walk's frames, not
one evaluation a frame. A part's mesh dump gives `weights` and polygon areas and centres on first access.

**A structural patch** (`mkr-rig`'s `scene::Scene::patch`). A scene's record lists are `Vec<Arc<T>>`, so versions
share every record they do not change and a version costs a copy of the pointer lists (under 1 ms on the bench); a
record is changed by making a new one, never in place. The patch (JSON, records in `scene.json`'s form): `records`
by kind, `removed`, `anim`, `anim_removed`, `fcurves` by index, `scene`, `view_layers`, optionally new key arrays.
Removals first; a record whose name the scene has replaces it in place, another is appended; checked as
`Scene::read` checks a file; an `Err` starting `patch:` makes the caller send the whole text. What a curve compiles
to (flags, first and last frames, Bezier with handles) is made once per record and shared by every version that
shares it, so a new version reads only the curves it changes. The derived tables (slots, per-object nodes, IK trees,
the dependency order, about 30 ms on the bench) are built again whole: their indices are global. Proof
(`tests/scene_patch.rs`): seeded chains of changes as the model makes them, each sent as a patch AND written whole
and read again: the same records, name index, `unsupported`, slot list and bits on five frames, or the same refusal;
200 patches on four small scenes and 100 on the bench, all equal.
A sampler moved to a new version derives its evaluator from the one before (the nodes, the IK trees and the tables
shared) where the patch allows: an object whose record changed in what its node reads is built again, and so is an
old object given its first animation data (an armature with every bone), which would else keep evaluating its stored
channels; a dependency cut of the old evaluator is kept only when no node was built again.

### `mkr-rig` in-process (`mkr-rig`'s `cabi`, `mkmmd/native/rig.py`)

`cargo build --release -p mkr-rig --features cabi` builds `libmkr_rig.so`; `mkmmd.native.rig` loads it with ctypes
(numpy only, so it loads in Blender's Python too). Every C function returns a status (0, error, or a caught panic);
the thread's message is `mkr_rig_last_error`; Python raises `RigError`. Handles are opaque and freed by their
`_free`; arrays are the caller's, C-contiguous. The library refuses a binding of another `ABI_VERSION`. `rig.py`
binds each symbol at its first call, so a library older than `rig.py` fails only the call that needs the newer
symbol, saying so. A binding change goes Rust first, the library rebuilt, then the Python side that calls it; the
library and the `mkr-rig` binary beside it are one build.

- **Scenes**: `rig.open(dir)`; `rig.open_parts(scene_json, keys)` from the text and the five key arrays in memory,
  borrowed without a copy. A scene handle holds versions: `set_keys` and `patch` push a new one; samplers and skins
  move to the current version on their next call; `pin()` holds one version as a scene of its own;
  `settle_info()` (every slot and object) and `settle(frame)` (the whole evaluator on one frame), `settle_part(frame,
  objects, slots)` (only their dependency cut, bit for bit `settle`'s).
- **Sampling**: `sc.sampler(objects=, armatures={name: None | [bones]}, shape_keys=, hide_render=, slots=)` builds an
  evaluator once (scoped to what is asked); `s.sample(frames)` evaluates on all cores into arrays (`objects` `[F, N,
  4, 4]`, `bones[arm]` `[F, B, 4, 4]` armature space, `shape_keys` `[F, K]`, `hide_render`, `slots`); `s.unsupported`
  lists what it leaves as saved; `s.outputs` marks what IK moves.
- **F-curves without a scene**: `rig.curve_eval`, `rig.curves_eval` (many curves in parallel); `rig.normalise_keys`,
  `rig.recalc_handles(_many)` (`FCurve.update()`); `rig.hold`, `rig.windows`, `rig.clock` (the stepped stage);
  `rig.recalc_handles_many(init=)` (new keys' handles set on the computing threads: `write_keys_many`, whose new keys'
  back, amplitude and period are one read-only row until written); `rig.world_frames`, `rig.sim_quats`, `rig.sim_far`
  (the sim stage);
  `rig.Scene.settle_scan` (each slot's last frame with value 0).
- **Meshes**: `sc.skin(object, mesh_dir)` → `evaluate(frames, positions=, world=, bound_box=, corner_normals=)` in
  one parallel pass, `bvh(frame)`; `sc.skin_points` (the Armature modifier on loose points); `rig.Bvh` with
  `find_nearest`, `ray_cast` and their batched forms; `sc.curve_bounds` / `curves_bounds` (a curve's bevel-mesh box,
  or its points widened by their radius); `sc.curve_mesh(obj, frames)` (the bevel mesh per frame); `rig.mesh_counts`.
- **Objects**: `rig.apply_world(_many)`, `rig.inverse_f32` (Blender's object code and 32-bit inverse).
- Tests: `cargo test -p mkr-rig --no-default-features --features cabi`; `MK_RIG_LIB=... pytest
  tests/test_native_rig.py -s` (prints times): the small evaluator scenes against their truth dumps, the scoped
  evaluator bit for bit the whole one, every F-curve, handle, hold, BVH and skin case through the binding, one bench
  armature on all 3101 frames bit for bit `mkr-rig check`'s.

### The native driver (`mkmmd/native/build.py`)

- **Start**: `mkmmd/native/start/`, the scene file of mk's empty start file, recorded once with the repository's
  `scene_dump.py` (`start/README` has the command); made again whenever the scene file's fields change.
- **Parts**: `parts.folder(ctx.cache)`; a `partmaker.Maker` for the misses ([The part maker](#the-part-maker)).
- **The last three stages**: `clip` leaves the search to the bake (as Blender's does when it bakes; clip without
  bake is refused natively); `save` writes the scene file on frame0; `bake` runs `bake_folder` on it (the assembler
  with the parts merged, `mkr-rig bake --clip`, the bend fit's store `<cache>/bend_native`), keys the cameras'
  `clip_start` from the search's `clip.json` and saves the scene file again. `bake_folder` is the one invocation of
  the assembler and `mkr-rig bake` (the bake stage, `--native --bake`, and Blender's `--baker native`).
- **Stage dumps**: under `MK_STAGE_DUMPS` the native build writes the same `<NN>_<stage>/` scene files and
  `stages.jsonl` lines as Blender's (`stagedump.after`), plus `native: true` and `cpu`.

## Parts and the part maker

What stays Blender's work is modelling, done once. A set, a prop, a cast model, an imported motion, a material or
node group made by library code, a font's text: each is a function of its table, its files, the palette and the
library's code. Blender builds it when that changes and writes it as a PART; every build after takes it from the
cache and merges it into its scene without Blender.

### A part

A folder `<cache>/<kind>_<name>/` written by `mkmmd/blender/part_dump.py`, read and merged by `mkmmd/native/parts.py`:

- `part.json`: kind, name, key and the code it reached, the clock and versions, the table, the root and its world
  matrix, the objects in Blender's creation order, `orphans` (datablocks made that no object uses), the set's or
  prop's card, `measure` (a prop's `local_bounds` and `local_layers`), the stage's report, how its materials are
  named, `returns` (the maker's value, encoded), `effects` (what the maker did to other datablocks: an action it
  assigned, the selection);
- `scene/`: a scene-file fragment of its objects with their data, shape keys, actions, drivers and collections
  (`scene_dump`'s own functions); `meshes/<i>/`: each mesh's dump; `meshes_eval/<i>/`: a NODES-modified mesh's
  evaluated mesh;
- `lit.json`, `lit.bin`, `images/`: the bake's static capture of the part, made by `bake_lit`'s own functions (the
  geometry with the fans of a mesh that bends, skins, morphs, material records and graphs, node groups, images);
- `states/<entry>/<i>/`: when the maker's value holds `{"mk_states": [...]}`, each state's evaluated mesh (a
  `value` text's mesh per string, a `reveal` text's per prefix); `captures/<i>/`: when it holds `{"mk_capture":
  "module:function", "args"}`, that function's output (a kinetic word's prototypes for [screen type](#screen-type)).

**The key** (`part_dump.key`, checked natively by `parts.fresh`): the table less what places the part, the contents of
the files it names, the palette, the clock (frame range, fps, `mk_frame0`, the frame it was made on), Blender's and
mmd_tools' versions, the code `mkmmd.cache.reach` finds from the makers and from the dump (hashed again from the source
natively with `ast.unparse`: no import, no Blender), and its dependencies' keys. An edit to the dump's code
(`scene_dump`'s fragment, `mesh_dump`, `bake_lit`) makes every part stale once. Limit `makers=` to the maker itself: a
stage module in `makers` puts the whole stage in the key, and the part goes stale at every edit of the stage.

**The merge** (`parts.merge`): names unique as Blender 4.2.3 gives them (the lowest free `.NNN`; a record's stored
`props.name` follows), node groups and
images shared by name, a library part's materials shared by name and a model's made unique, every reference renamed
with its owner; the placement of the root moves every object of the part; F-curves and keys appended; collections
linked as the stages link them, their objects in link order. Proof (the bench's 29 parts merged in the build's order
onto the scene after the scene stage): after sets the same scene as Blender's; after props and cast the same but two
armature datablocks PMX props leave without a user and the `select` flag mmd_tools' import sets; every name as
Blender gave it, matrices within 1e-6; the static capture bit for bit the bench's own bake but what later stages
change (the guitar strings) and mmd_tools' per-run node names.

| kind | its key holds (besides clock, versions, code) | the builder returns | asked by |
|---|---|---|---|
| set | the set's table less `at`/`yaw`; its files | (root, sub, card): objects | sets |
| prop | the prop's table less `at`/`yaw`/`rot`/`place`/`parent`; its files | (root, card, ...): objects, plus `measure` | props |
| model | the cast table less `at`/`yaw`/`parent`/`shows`; the PMX and its textures | (root, arm, meshes, report) | cast |
| motion | the motion's table; the VMD, the model's PMX; its model part | actions | motion |
| material | the maker and its arguments; the ink's or block's table | a material | ribbons, ink, block type |
| node_group | the ribbon's settings and its materials' names; the material parts | a geometry node tree, its graph in `lit.json` | ribbons |
| text | the text's table and placement, the font file | the text object, its state meshes, its kinetic capture | text |
| measure | the words, the font, the settings | a value (`part.json` alone) | text |
| glyph | the glyph's table, the font | a character's filled outline | block type |
| lut | the view settings, the LUT file | files and their record | the bake's assembler |

**What a part cannot hold** stays a stage's: a prop that reads another part (a driver on the set), a builder that
writes the scene's own settings (world, EEVEE, view settings, a view layer AOV), materials shared under a generic name,
numbering after what came before (cast's `material_id`), and what later stages do to a part (riding, perform's
strings, the sim's strap caches, breathe).

### The part maker

A native build runs no Blender while its parts are in the cache and fresh. Those missing or stale are made by ONE
Blender, started at the first miss and kept until the build ends (`mkmmd/native/partmaker.py`; Blender side
`mkmmd/blender/ops_parts.py`):

- **Who calls it**: `sc.part` reads `<folder>/<kind>_<name>/part.json`; missing, without `returns`, or stale, it
  calls `ctx.part_maker.make(...)` and merges the result. `mk build --native` and `--make-parts` hold a maker.
- **The process**: started as mk starts every Blender (the empty file, a systemd scope, the serve loop on a Unix
  socket), with `--python-use-system-env` and `PYTHONHASHSEED=0` (the caller's other `PYTHON*` variables dropped), so a
  part made twice is the same bytes; it dies with its parent (no Blender left behind a killed build). It ends and
  starts again when one of mk's modules changed on disk after it loaded, so no part is made by old code under a key of
  the new.
- **A request** carries the kind, name, builder, the encoded arguments (the scene, the context, a datablock by
  collection and name, which brings its own part's request along as a dependency when it came from a part), the
  table, palette, files, makers, dependencies and the build's current frame. Blender opens the empty file, runs the
  scene stage, sets the frame, runs the dependencies' makers, then the maker, and `part_dump.make` replaces the folder
  whole. mmd_tools' address-based `mmd_bind<n>` node names are renamed `mmd_bind.<i>`, so two makes are the same bytes.
- **Byte equality**: two cold makes of the same parts are the same bytes but `times.json`; parts made by
  `part_dump.make` in a plain Blender are the same bytes as the maker's.
- **Parts are made one after another**, each when its stage asks, because the stage needs the value at once. A
  prefetch is the way to make a cold build faster (not built): the tables give every set, prop and model part's key
  before the stages run, so the driver could send the misses to two makers at the build's start; parts that take
  another part's handle stay on demand.
- `maker.stats`: `processes` (0 or 1), `start`, `start_cpu`, `restarts`, per part its `seconds` and Blender `cpu`.

## The evaluator

`mkr-rig`'s modules, each a pure piece proved alone against cases recorded from Blender, then wired into one
evaluator:

| Module | What | Largest difference from Blender in its cases |
|---|---|---|
| `fcurve` | an F-curve at a frame: constant, linear and Bezier keys, both extrapolations, the rounding flags | bit for bit in 32 bits; 3.4e-6 of the value range in the 64-bit form |
| `nla` | which strip plays, its time, influence and blend, the action on top, the defaults | 9.5e-7 |
| `anim` | the property store: every animated or driven property as a slot; curves, the NLA, drivers and their expressions; the value as Blender's setter stores it (clamped, 32-bit, truncated integers) | 4.2e-7 |
| `bone`, `conspace` | a pose bone's matrix from its parent and channels; constraint spaces; the influence blend | bit for bit |
| `object` | an object's matrix: channels, deltas, object and bone parents; the write direction of an assigned world matrix; cameras' projections | bit for bit |
| `con_copy`, `con_track` | Copy Transforms, Rotation, Location, Transformation; Limit Rotation, Damped, Locked Track, Track To | bit for bit (52,600 cases) |
| `ik` | Blender's standard IK (selectively damped least squares, its stopping rule, locks, limits, the pole, the influence inside the solve), in Blender's operation order | bit for bit (five productions) |
| `shapes`, `curve`, `values` | drivers' variables and shape key values; curve points and hooks; outputs that are not matrices | 4.6e-6 |
| `handles` | `FCurve.update()`'s handle recalculation (every handle type, auto smoothing), Blender's own steps in its 32-bit floats | bit for bit |
| `eval` | the evaluator: a dependency order at bone granularity (objects, bones, IK trees) built once; a frame allocates nothing; scoped to a cut of what is asked | 1.8e-6 |

**Blender's bits.** Blender computes a frame in 32-bit floats in an order of its own; the evaluator follows it
operation by operation wherever the result is not iterative: an F-curve's value (a linear segment multiplied before
divided, extrapolation slope first, the Bezier value in 32 bits with only its parameter solved in 64), an object's
matrix, a bone's rest and pose matrices, the constraint spaces (a bone with any constraint, muted too, goes to world
space and back), the copy and track constraints. On the bench (3101 frames, 15.2 M bone matrices) every bone and
object is Blender's bit for bit, and so are cameras, `hide_render`, shape keys and influences; on four other
productions every bone is (11.7 M matrices).

**IK too.** An iterative solve stops where its last step fell under a threshold, so two solvers agree to the bit only
when every operation of every iteration does. `ik` runs Blender's solve in Blender's order: its 32-bit steps around
the solve and its 64-bit core, Eigen's sums and Jacobi SVD as Blender's x86-64 build computes them
([Exactness](#exactness-what-is-blenders-to-the-bit-and-what-is-not)). What is not Blender's on those productions
is named by the check: F-curve noise modifiers (one production; `Unsupported`), and on one production 1 % of the
values of the objects riding bones under IK, one float32 step (3e-7) off with every bone equal (cause not found).

`mkr-rig check SCENE TRUTH [--frames A:B[:STEP]] [--worst N]` evaluates a scene file on all cores and compares every
value with a truth dump by family (bones and objects split by whether IK moves them and by distance from the origin,
`hide_render`, shape keys, cameras, curve points, influences), lists the worst and every `Unsupported`, and exits 1
beyond tolerance. `mkr-rig time SCENE [--scope NAMES]` evaluates only.

### A mesh's evaluated vertices (`skin`)

What `evaluated_get(depsgraph).to_mesh()` gives for a mesh with relative shape keys and Armature modifiers, and a BVH
over it. `Skin::new(&mesh, &spec)` once (shape key blocks kept sparse; per modifier the entries on deforming bones);
`skin.deform(...)` a frame, nothing allocated; `SceneSkin` takes its inputs from the evaluator's frame, on all cores.
`Spec::from_scene` reads every setting from the scene file.

- **Blender's rules**, found from its numbers: shape keys start from the REFERENCE key's data and add `(block −
  relative) · value · group weight` per block not muted (`show_only_shape_key`: the active block alone); the
  Armature modifier in 32-bit floats in Blender's order: `post = inverse(object world) · armature world`, per bone
  `D = pose · inverse(matrix_local)`, per vertex `a += (D x − x)·w`, `c += w` in the mesh's entry order, `y = a·(m/c) +
  x` when `c > 1e-4` else `x`; a vertex the modifier's group weighs 0 is not touched; modifiers in stack order; hidden
  in the viewport, without an object or under `pose_position` REST: none.
- **Proof**: 84 seeded configurations (4,766 vertices and their boxes) bit for bit; the bench's 36 bending meshes and
  project A's 12 on 8 frames each, inputs from truth dumps: every vertex bit for bit; whole bodies of 23 k to 129 k
  vertices against Blender's `to_mesh` within 4.8e-7 m.
- **`Err`**: absolute keys; envelopes; multi modifier; a weighed bone with B-Bone segments; preserve volume (not
  bit-exact); any other visible modifier; a missing vertex group.
- **The BVH** (`skin::bvh`): polygons or triangles, nearest point and ray cast; for mathutils' own tree see
  [xf](#the-transform-maths-natively-mkmmdscnxf).

## The bake

The bake folder (docs/design.md: The bake) is written natively in two steps: `mkmmd/native/bake.py`'s assembler
writes everything static (bake.json, lit.bin's static part, the LUTs) from the scene file, the parts and the stages'
hand-over; `mkr-rig bake` walks the clip once and writes every per-frame row, the by-frame meshes, the clip search
and which records ever show.

### The assembler

`assemble(scene_dir, parts, out_dir, project=, borrow=None, maker=None, luts=None, bend=True, ...)`:

- **Records from parts**: each part's captured lit meshes, materials, node groups and images, merged for their names
  in the build's order (the vector look seeds its noise by a material's index, so the order is Blender's).
- **Scene-level records**: `settings.records` gives `lit.view`, `film`, `render`, `eevee`, `world` and `workbench`;
  a world's keyed or driven sockets get `lit.world.anim` rows. The view LUTs come from parts of kind `lut` (made once by
  the part maker, keyed by the view settings and file). Node vertex spaces follow the glTF exporter's rule; a mesh
  Blender's glTF export skips (disabled in viewports on frame0) is "not exported", as there.
- **A stage's meshes and materials** come from the hand-over (`<scene>/handover/`): `_geom` is `bake_lit._geom` in
  numpy on a mesh dump (attributes from the graph records, corners split by normals, faces by slot, Blender's corner
  fans for a bending mesh, Generated from the texspace, morph rows from the shape key positions), byte for byte the
  golden's arrays for the guitar strings (with `mk_u` and their morphs), the yarn's ball and bow. A stage mesh in no
  part and no hand-over takes its slots from the scene file's mesh data. Tangents of a stage mesh are refused.
- **The bend fit**: one `mkr-rig bend` call for every bending lit mesh ([The bend fit](#the-bend-fit)), started
  before the walk and taken after it (its tables and `lit.check`'s meshes are written with the members).
- **Membership**: the assembler writes `members_in.json` (every object and shape-key datablock that may show, and
  the ribbons' constants read off their node group's graph); the walk answers `members.json` (each object's shown
  frames, each datablock's blocks that are ever non-zero; a by-frame lit mesh with no geometry on any frame is left
  out, as Blender's bake leaves it: a ribbon that never grows); the assembler then writes the members' static lit.bin
  in front of the walk's by-frame part and prunes records, materials, groups and images to what is kept.
- **Borrowing**: what is not native yet is taken from a Blender bake of the same scene (`borrow=`,
  `MK_NATIVE_BORROW`) and named in `report["borrowed"]` by kind; with `borrow=None` the first thing still needed is an
  `AssembleError` naming it. Still borrowed: view spans of `[[look.span]]` (keyed view LUTs), the materials of a stage's
  made objects whose `mat.lit` the native side does not set yet.
- **scene.glb** (read by the site's scene viewer, `mk export web` and mk render's engine "mk"):
  `mkmmd.scene_glb.scene_glb(bake_dir)` writes it lazily when it is missing: from a .blend beside the bake no newer
  than it (Blender exports), else natively from the bake folder (`write_native`: the bake's nodes from their lit
  meshes, as Blender's glTF exporter writes them, materials by the exporter's reading of the material records; only
  the fields the readers read). Against Blender's on bed_a and bed_e: positions, UVs, joints, weighted morph targets
  and materials (colour, image bytes, blend, cutoff, double-sided) equal; normals and weights equal but where lit
  merged corners Blender kept apart (within 1e-4); a morph target the bake never weights is zeros.
- Tests: `tests/test_native_bake.py`, `tests/test_bake_join.py`.

### The walk (`mkr-rig bake`, `bakerows`)

`mkr-rig bake SCENE SRC OUT [--meshes DIR] [--clip]` reads its plan off the static bake.json the assembler wrote
(names, kinds, placeholder offsets in Blender's layout order) and evaluates every frame of the clip ONCE, feeding
everything that reads it from the same frame on the same thread: the rows, the by-frame meshes, the clip search, the
membership columns. Blocks of 32 frames go out in order; a finished block's by-frame meshes wait until the blocks
before it are stored, so few are held at once.

- **The rows**: every row of bake.bin and every record of bake.json that comes from the walk (`joints`, `nodes`,
  `shown`, `morphs`, `cameras`, `camera_clip`, `tints`, the lit section's matrices, shown rows, morph values and object
  attributes, `lit.cameras`, `lit.lights`, `lit.anim`, `lit.points`, `shows`, the `per_frame` marks), in float64 as
  `bake.py` and `bake_lit.py` compute them and stored as float32; the held-once tests are the bake's
  (`allclose(m, m[:1], atol=1e-7)` on matrices); the joints written straight to their offsets. A bake from the same
  values is Blender's bake.json byte for byte.
- **What is an `Err`**: a node's vertices other than world or local; a lit mesh kind other than static, skinned,
  by-frame; an Attribute node of a type other than OBJECT, or an attribute found nowhere; a light type other than
  point, sun, spot, area; a point expression of another form; a name the scene lacks.
- **Proof** (the bench, 2741 frames, from the truth dump): `bakediff` SAME within 1e-5 on 31,652 entries (31,630
  equal); bake.json byte for byte; bake.bin the same size; the largest differences one float32 step (a joint's
  translation at 33 m, numpy's inverse against glam's).

### By-frame meshes

A mesh Blender evaluates per frame is made per frame in the walk by one of these pieces and stored as `bake.py`'s
`Flex` and `bake_lit.py`'s `_Flex` store it (world positions and triangles in bake.bin; object-space position,
normal and triangles in lit.bin with `_geom`'s vertex split; equal frames stored once); over a cap is an `Err`.

**A bevelled curve** (`curvemesh::Tube`): Blender's evaluated `to_mesh()` of a curve object on a frame, no allocation.
NURBS sampled at float32-accumulated parameters, rational radius and tilt, points closer than 8.34e-7 per axis merged
(the topology can change per frame; a spline collapsed to one point is Blender's single ring of `4 + 2r` vertices,
no faces), bisector tangents, minimum twist, rings `4 + 2r`, caps first (the start cap swept across its second point's
tangent turned back), quads split on Blender's flip test, vertex normals as Blender's float32 Newell sums times its
polynomial `acos`. Proof (`tests/blender/curvemesh_cases.py`): positions within 2e-6, normals within 7e-5 (6.8e-4 at
fold vertices, where Blender's float32 sums are noise), triangles equal but caps at exact height ties (which `bakediff`
accepts as another triangulation of the same polygon). `Err`: text and surfaces, 2D, Bezier splines, a bevel object
or profile, taper, extrude, offset, fill modes but FULL, tangent twist, bevel factors, flat shading, Bezier-knot and
closed endpoint NURBS, caps on several open splines, `bevel_depth <= 0`.

**A Mesh Cache modifier** (`meshcache`): Blender's playback of a point cache: the time (`SCENE`, `CUSTOM`; `FRAME`,
`TIME`, `FACTOR`), PC2 and MDD indexing, `NONE` and `LINEAR` interpolation, axes and flips, the factor and vertex
group, all in 32-bit floats: positions Blender's to the bit (45 cases; the bench's six straps on 2741 frames).

**Corner normals** (`meshcache::Normals`): Blender 4.2's corner normals of any shape of a mesh dump: face normals as
Newell's sums in 32 bits, corner angles by Blender's approximate `acos` (within 4.5e-5 rad of the exact), fans round a
vertex across edges of two smooth faces wound alike and not sharp; custom normals in each fan's space (the fan normal,
the mean edge angle, a reference edge, the span; per corner α and β, negative beyond the range), read unrounded from
Blender's rest normals. Proof: at rest every corner within 1e-6; on 8 frames of the bench's 36 bending meshes 0.013 %
of corners above 1e-4, none flipped. What is left lies in open fans: a boundary running straight (Blender's span
carries its 32-bit rounding) and fans closed but for one sharp edge (cause not found).

**A ribbon's surface** (`ribbonmesh::Ribbon`): the mesh a ribbon's node group makes from the object's edge-only centre
line and the constants its nodes store (resolution, half width, aspect, spacing, the cut distance near the ends, caps,
materials; read off the group's graph, from its part in a native build and from the whole-scene capture after a
Blender build): float32 arc lengths, Trim, Resample and Subdivide as Blender's nodes place points, bisector tangents,
minimum twist, tilt, rings, faces ring by ring, a toothpaste's stripe by the face's mean `mk_pv`, Blender's float32
vertex normals. Proof (`tests/blender/ribbonmesh_cases.py`, each node alone and the whole tree in its four styles; two
test projects' golden bakes over 330 frames): counts, triangles, slots and `mk_pv` equal; positions within 1.5e-7 (89
to 97 % bit for bit); normals within 5.1e-4. On a production whose ribbons lie 40 m from their origin (318 ribbons,
2838 frames, against Blender's walk): positions within one float32 step (3.8e-6), normals within 1.5e-3 (Blender's
float32 Newell sums there are noise of that size: 2e-4 to 1.3e-3 at the worst vertices against float64), but on the
first grown frame of two ribbons, whose trimmed curve was 2.2e-4 m long (segments of 3.8e-5 m): there Blender's
rings lie square to an axis, not to the curve (a 1.6 mm blob, normals turned; no recorded case holds a curve that
short). `Err`: a centre line under 2 points or with a zero-length segment, a profile under 3 points.

**Text states**: a `value` or `reveal` text is a static mesh per string (per prefix) the keys reach, captured by the
part maker (`mk_states`); natively a frame picks its state's mesh (a by-frame record whose geometry index per frame is
the state). Not wired into the walk yet.

### Screen type

A screen-type word is a kinetic text whose keyed channels only move RIGID pieces: each island of the drawn mesh (a
letter or a piece of one, a weight-ring copy, an outline piece, the backing strip) keeps its shape. The bake's SCREEN
encoding (`bake_lit.py`, `core/fitgeo.py`) stores exactly that: prototypes, and per frame one 4×4 map per island
plus the island values. Blender's bake evaluates every word on every frame and FITS those maps; the native bake
COMPUTES them from the channels (`mkmmd/native/screentype.py`).

- **The part**: the text part's maker runs `mkmmd.blender.screentype_capture:capture` once per word (the
  `mk_capture` hook): the word evaluated with every Value node neutral and drawn as the bake draws a screen word,
  written as `kinetic.npz` (the drawn arrays, each vertex's letter and weight-ring copy, each letter's slope over
  Character Spacing and its middle). The build never runs it.
- **The maps** (`frame_maps`, numpy over all frames): `W F W⁻¹` in the decoder's form, F in the tree's order:
  tracking (each letter along x by its slope, exactly linear in Blender), wobble, the weight ring, the motion about
  the pivot (Pop, Squash, Rot), Yaw and Pitch as a projective map, the shift, Orbit. Each frame also gets `mk_alpha`,
  `mk_tint` and Show (the Switch and mk_show's window). `word_record` writes exactly `fitgeo.Word.record`'s layout;
  mkr decodes it unchanged. Only lit.bin is written; bake.bin's `shown` and `matrix` rows are a by-frame mesh's.
- **The assembler's call** (`words(sc, S, parts, frame0, n, put)`): per screen object its part's capture, its world
  matrix and every keyed Value node from the evaluator in one sampler, the other nodes' defaults, the show window:
  one record per word, and `left_out` with the reason.
- **Refused by name** (`refuses(...)` from the text's tables alone, so a build sends the word to Blender before
  building; `ScreenTypeError` at bake time): Drip; an orbit that tracks an object; bend with tracking, wobble or
  weight; an outline on a wobbling word or on a keyed Tracking (a lyric's spread keys Tracking unless `spread = false`);
  at bake time a keyed Weight whose outline's welds change over its range, letters welded into one piece at rest that
  move apart, a world matrix that moves in the window or mixes the depth into the plane.
- **An outline on a wobbling word** stays refused: Blender grows the outline round each frame's turned letters. Its
  round corners are discs that keep their own axes (the native maps move each as a piece of its own, `_unwelded`), but
  a band on a very short rim edge (a font's curve points some 4e-5 em apart, as in one heavy sans's "m") points where that
  frame's float32 rounding of the turned rim sends it, and the welds (1e-5 em) change with the letters' places. On
  eight recorded words (outlined, wobbling, 33 frames each) Blender's own letter-and-outline pieces are up to 2.5e-4 em
  off any rigid motion, one band quad split the other way (0.14 em), and one word's triangle count changes from frame to
  frame; the native maps hold four of the words within 1e-5 em of Blender's every corner, not the other four. Which
  words have such edges is the font's curves, not the text's tables, so no table rule tells them apart.
- **An outline on a keyed Tracking** is refused for the same reason: Blender grows the outline round each frame's
  spaced letters, so the same short rim edges' bands follow that frame's float32 rounding of the moved rim and the
  welds change with the letters' places, though the letters only slide. Six recorded words (outlined, Tracking keyed
  0.8 to 1.4 to 1.0 of the text's, no wobble, 33 frames each): only the wide-spaced one is held within 1e-5 em; a heavy
  sans's "m" is off by up to 4.7e-4 em with its letters spaced 1.2 to 2.1 times its own, and Blender's own pieces are
  as far from any rigid slide; a small word and an italic serif by 1.5e-5 em; a script's triangle count changes from
  frame to frame. A constant Tracking stays native.
- **Proof**: three productions' words (336 words, 13,545 frames): native maps against the golden fit within the
  fit's own tolerance (1e-5) and against Blender's vertices within 1.7e-7, show and alpha equal; project E's 20 words
  through `words` from the golden scene: within 1.0006e-5 of the golden fit, none left out. Unit cases
  (`tests/test_native_screentype.py`, recorded with mk's own tree) cover every channel: every vertex within 2e-6 of
  Blender's; island values equal but an outline's welded points (a last bit Blender's weld mixes in).
- **Into the bake**: the assembler writes `bake_lit`'s screen record (the looks' Standard LUT as `screen_lut.bin`, an
  orthographic camera per output, the pass and format), each word's arrays first in lit.bin with its slots compacted
  to those holding triangles, and after the walk its bake.bin rows (`shown` on the frames with a geometry, one
  identity `matrix`, the per-frame marks). Project E's bake: SAME within 1e-5 of the golden's. The bake's
  `native_refuses` still sends screen type to Blender until that is the build's default.

### The clip search (`clip`, `bakerows::clipwalk`)

The clip stage keys every shot camera's `clip_start` on every frame to half the depth of the nearest geometry in its
view widened by a tenth (1 mm at least, 1 m where it sees none; a fisheye by bounding spheres in its cone). `clip` is
`mkmmd/core/clip.py`'s search step for step in numpy's order of arithmetic (chunks of 256 triangles split at the
median, objects by their boxes' nearest corner, until no box left can be nearer): every result equal to the bit on
seeded cases at every scale (`tests/clip_cases.py`). `clip::walk` is the stage over the frames.

`mkr-rig bake --clip` runs it on the walk and writes the `camera_clip` rows from its keys, and beside OUT `clip.json`
(the keys as `Clip.key` writes them, the stage's report, `Clip.seen`) and `clip.reach.npz` (`Reach`). The scene it
sees is Blender's viewport depsgraph, probed in Blender: objects not hidden in the viewport, not eye-hidden, in drawn
collections, in the view layer's order; a bevelled curve also as an instance of its mesh on every frame, which the
stage takes as a solid box. Geometry: static meshes from their dumps, skinned by `skin`, cached by `meshcache`,
curves by `curvemesh`, a NODES-modified mesh from its evaluated dump (a part's `meshes_eval`, given under
`--meshes`). Proof (the bench): every `camera_clip` row of 25 cameras on 2741 frames within 3.0e-6
relative, the same object seen on all 4,134 searches, the report Blender's. `Err`: an unknown camera or panorama type
or sensor fit; two keys of one camera on one frame with different values. Not ported: the partial bake's reuse of the
last searches and `inside` (a re-made camera searched with only what its view reaches).

### The bend fit

The bake stores, per bending mesh, the tables from which the renderer rebuilds Blender's corner normals on every
frame (`lit.meshes[].bend`; `mkmmd/core/bend.py`). `mkr-rig`'s `bend` is `core/bend.py` in Rust (`fans`, `Topology`,
`fit`, `normals`, numpy's arithmetic, threaded over fans), and `mkr-rig bend SCENE JOB.json OUT` gathers its inputs
for a whole build: the evaluator gives the fit frames (`frame0` plus eight spread over the clip, as `bake_lit.Lit`
picks them), `skin` the positions, `Normals` the corner normals, then the fit and its self-check on three check
frames (`[max, p99, p99.9]` degrees, `lit.check`'s `normal_deg`). A fit is kept in the store under a hash of
`FIT_CODE` (the fit's, the normals' and the skin's version, bumped by whoever changes what they compute: a rebuilt
binary reuses the store), the part's key, the skin's settings and the rows it read on each fit frame (not the frame numbers), with
`last/<name>` as the prior of the next fit: a build whose members did not move fits nothing (0.6 CPU s on the bench,
most of its wall the scene file's read, hidden beside the walk). The assembler composes each fit with the bake's
vertices (`_bend_tables`: the fan, bend and table arrays) on a thread while the walk runs; membership only writes
them into lit.bin.

The tables are a fit, not Blender's bits: `bakediff` shows them "over", and the self-check is the measure. Proof:
Rust against numpy on Blender's own inputs: the same fans and edges everywhere but rounding-step ties (two candidate
edges within 1 to 2 µrad); native against Blender's tables on the bench (41.6 M corner-frames): 0.0100 % over 1
degree, p99 per mesh at most 0.022 degrees; the self-checks of the same order as Blender's own. A fan whose normal
sum vanishes on a frame costs every candidate alike and changes no choice. The self-check measures the encoding
against `Normals`, not the rows against Blender: that stays `bakediff`'s.

## The stages natively

Every stage runs on the native backend from its port to the interface unless it is [refused](#when-mk-build-builds-natively).
What each needed:

- **scene, sets, props, cast**: `scene` writes the clock and render settings and clears the scene (`sc.clear()`);
  `sets`, `props` and `cast` ask for parts (`sc.part(kind, name, "mkmmd.blender.scn_ext_parts:make_<kind>", ...)`);
  what placement reads is native (`sc.bounds`, `sc.geometry`, `sc.world`, `sc.place`); each ends with `sc.update()`.
  `cast.member`, `props.held` and `sets.Set` rebuild what they leave for a run that starts after them.
- **vehicles**: the wheels' quaternions one `xf` value a frame (mathutils' bits); the hidden-off-road keys through
  `sc.key_insert`.
- **pose** (`build/pose.py`, `moves.py`, `wear.py`, `ops_hand.py`): its walks are `sample`s, its rest meshes
  `sc.geometry`, its evaluated meshes `sc.mesh`, the strap `sc.make("mesh")`. The grip solver is cached by a hash of
  its inputs (the hand's rest arrays, the arm in the grip's frame, a pick hand's prop points gridded per 12 mm): a
  native build hits Blender's cached solves only when every one of those is Blender's bits, so every operation on the
  way is mathutils' float32 (`xf`) and the samples off IK the evaluator's own 32-bit results; one ulp anywhere moves the
  key. Project A's 33 grip solves all hit natively. `_grip_pole` scores elbow turns with `armtwist.twists_many`, all
  goals at once, the same numbers to the bit. The strap's surface tree comes from flat corner and offset arrays
  (`xf.polygons_tree`: natively the arrays as they are, in Blender mathutils on lists made from them). Each member's
  arms are rigged together (`_arm_ik`: goal empties and constraints, no keys), then its rest hands (`hand_rest`,
  `_hand_arrays`) and both shoulders' settled heads are read, in one sample, before either hand is keyed: one change
  of the scene's objects a member instead of one an arm, and the reads the hands' writes cannot move made together.
- **motion**: each VMD becomes actions through a `motion` part (mmd_tools' import, `near_rest`, `follow_legs`,
  `mask_action` in the maker); strips are `sc.make("strip")` and handle writes; influence keys MOVING_HOLD as
  `insert` leaves them.
- **perform**: the gaze walk one `sample` a member (`then="last"`), in the member loop: it is also a frame change
  inside Blender's scope (it deselects what lies outside the member's scope and owes the last frame's values after
  the member's own turn, walk and marionette keys), and a member's targets may be another member's head or the
  guitar it wears, which that member's keys move; so the members' walks are not one sample. One-frame reads
  one-frame samples reading `basis`. The guitar strings' shape keys (`sc.shape_key`), `mk_u` attribute
  (`sc.attribute`) and rebuilt ring material (`ring_material`, natively an edit of the material's lit record replaying
  a recorded graph) are handed over;
  the handed-over strings' record equals the golden bake's in every key. The string material's part capture is found
  by its name's bytes before any part's `lit.json` is parsed (each read once a run).
- **ribbons**: materials and node group are parts; the centre line `sc.make("mesh_data", ..., edges=, attributes=)`,
  handed over; the modifier's drivers `sc.drive`. The push that clears the cast's bodies (`solvers.geom.penetration`)
  is the hot spot on both backends.
- **shots**: the cameras read their mounts and targets on every frame in ONE `sample`, asking every object the old
  walk read (a member's armature beside its root) so its scope is unchanged; the walk ends where the old one ended
  (`then="last"`). Per-camera arithmetic stays on `xf` values (`to_track_quat`, `inverted`).
- **lights**: `goto(frame0)`, a one-frame `sample`, `sc.world`, `sc.place`; the look spans keyed with `sc.key_insert`.
  A ring centre given as an expression is evaluated by Blender only (refused natively); `looks_build.py` holds what the
  build reads of the looks.
- **text, keys**: what Blender's tools make for type from tables, palette and font is a part (`text`, `measure`,
  `glyph`, `material`, `mkmmd/blender/scn_ext_type.py`); a font's text mesh is a part because no library of the tool
  environment lays glyphs out as String to Curves and Fill Curve do. Native in the stage: placement, parenting, block
  type's plan and meshes, ink's ribbon, the lyric bullets' marks, the place in the picture (`sc.view`), the `[[key]]`
  stage. Float64 products feeding stored keys go through `mkmmd/core/exact.py`.
- **sim**: its walks are `sample`s (`sc.ext("cloth").skin_walk`: the strap's skinned points through
  `rig.Scene.skin_points`), its keys `sc.key`; the solvers run as they are, cached by a hash of their inputs; the
  stage's own `@` and inverses go through `mkmmd.core.exact`. Every solver input is Blender's bits but the sampled
  sources of bones under IK (3.6e-6 to 6.1e-4 on project A) and the strap's points weighted to an arm under IK.
  What the stage computes over the sampled frames is `sc.ext("sim")` (`mkmmd/blender/scn_ext_sim.py` runs the stage's
  numpy; the native twin one `mkr-rig` call each, on all cores, the same operations in the same order: the same
  bits): `world_frames` (a bone's world frame, mathutils' 32-bit product, unscaled), `quats` (the sources'
  quaternions, sign-continuous) and `far` (the collider items a pass never reaches). The cords are sampled in the
  hair's first walk when the hair's keys do not move what they read, else in the straps' walk. `solve_all` hashes the
  calls' inputs and reads their cached results on threads. A strap's band frames are kept under
  `<cache>/strap_frames` by the strap solve's key and its frames, and linked into the build's `.wear` folder.
- **folds**: keys equal to the golden's on project C.
- **stepped, marionette**: `sc.ext("stepped").hold(sc, curves)` holds every curve under a stepped member (with its NLA
  strips' clocks and its strap's cache clock) in one call: natively one `sc.key_columns`, one `rig.hold` (`held`,
  below), one `sc.put_columns`. A strip's clock is its own curve `strip_time`: the native model's `NlaStrip` makes it
  when `use_animated_time` is set, as it makes `influence` for `use_animated_influence` (Blender's curves, recorded in
  `tests/data/native_model_nla_curves.json`), and mkr-rig plays the strip by it. The marionette's threads are arrays
  (`core.marionette.sags`, `points_at`, `twangs`: the one-at-a-time numbers bit for bit).
- **flight, wire**: the wire's film keys live in `library/props/dragonfly_films.py` (no Blender); `wire` needs
  `flight`'s `ctx.flights` from the same run or `--state-in`.
- **yarn**: the pilot of the port; one `sample` a yarn; every F-curve it leaves is Blender's bit for bit on project A
  (at tolerance 0 the stage's scene differs in stored bound boxes alone, 1.8e-7 at most).
- **breathe**: native. The probe is not a measurement but a second build of the stages before breathe with the other
  palette (sets, props, cast, perform, ribbons, shots, lights, text, keys; pose and motion only when the project has a
  `[perform]` table), run as a subprocess from the build's start and joined at breathe; the stage compares the two
  builds' material, world, light and node-group records and the mesh attributes materials read. On project B the
  stage passes against Blender's golden at tolerance 0; the probe costs 5.5 CPU-s and no wall time.
- **cloth**: refused ([why](#when-mk-build-builds-natively)). It could be one Blender job (the skinned copy and the
  body as point caches), but the stage also cuts the garment's faces out of the model's mesh and binds them to the
  cloth by Surface Deform, which neither the native model nor the bake holds.
- **clip, save, bake**: [The native driver](#the-native-driver-mkmmdnativebuildpy).

### The stepped stage's holds (`held`)

A window (its steps, its end `to`) writes a key at `step − 0.5` holding the curve's value at each step and a closing
key at `to − 0.5`; the window's keys are CONSTANT but the closing one, which takes the interpolation of the last old
key at or before it; AUTO_CLAMPED handles, easing AUTO; old keys inside the window go; every key's back, amplitude and
period become 0. Several windows on a curve with no Bezier key read every window off the curve as it was; otherwise
one window after another. After each write Blender's update runs (`handles`: keys normalised, handles recalculated
with the curve's extrapolation and auto smoothing; keys already in order and the merge gap apart are left as they are
without the normalising). Several windows read off the curve as it was are written in one pass, each old key copied
once. `hold_rows` holds every curve in one parallel pass, each curve's keys kept until the caller has sized the scene
file's key columns by their counts, then `write_rows` writes them in (`mkr_rig_hold_rows`, `mkr_rig_held_take`: the
library owns the rows between the two calls). The handles' solve reuses its buffers per thread.
Proof (`tests/blender/held_cases.py` runs the stage's own `hold_all` in Blender; constant, linear, Bezier and mixed
curves, every handle type, integer and boolean curves,
windows on, between, over and past keys, strip clocks): counts, frames, interpolation, handle types, easing exact;
values and handles Blender's numbers (within the cases' printed decimals), 115 cases.

## Exactness: what is Blender's to the bit, and what is not

The aim is Blender's bits: a stage's solver inputs are cache keys, so one last bit lost re-solves a grip (12 to 33 s)
or moves a chaotic solve. Every solve of the bench gets Blender's key, and the beds' hair is Blender's. What still
differs has a named cause:

| What | Against Blender | Why |
|---|---|---|
| bones and objects IK does not move, cameras, `hide_render`, shape keys, influences | bit for bit (the bench, 3101 frames) | the evaluator follows Blender's 32-bit order |
| skinned and shape-keyed vertices | bit for bit | `skin` in Blender's order |
| Mesh Cache positions, the bake's rows and bake.json | bit for bit; a row within one float32 step (numpy's inverse against glam's) | |
| xf values and their array forms (inverse, products, normalisation, every rotation operation, BVH and KD queries) | bit for bit on recorded cases | `mkmmd/scn/_xf32.py`, `_xf_bvh.py` |
| bones under IK | bit for bit on the bench (3101 frames, 130 trees) and four test projects (every IK'd bone value, members 400 m out too) | Blender's 32-bit steps around the solve (setup, the goal from world space, the influence's blends, the write-back) and its 64-bit solve in its own operation order: Eigen's fixed-size 3x3 sums as its x86-64-v2 build sums them (no fused multiply-add) and Eigen's `JacobiSVD` ported; proved iteration by iteration against Blender's solver sources built standalone |
| what rides IK bones | bit for bit on the bench and three productions; on a fourth 155 of 15,523 values one float32 step (3e-7) off, the bones equal | cause not found |
| **hair, cables, straps (the solves)** | Blender's: every solve gets Blender's input key, so its result is the same cached result | A solve is chaotic and cached under a hash of its input arrays: one float32 step (3e-7 m) on one knee moved the guitarist's hair up to 0.78 m, 500 frames on. On the bench the 25 solves (17 strand passes, 2 cables, 6 straps) and the 98 grips of a native build have the keys of Blender's build of the same code, and the bake's joints are Blender's within 2.3e-10 on every frame a member shows (project A's within 1.8e-15). What kept them apart until both were Blender's bits: the bones under IK, and Bezier handles one float32 step off on 351 keys of the bench |
| the strap's point cache | bit for bit; its normals in the bake within 3.2e-6 | the solve gets Blender's key |
| key handles | bit for bit (every key of every curve of the bench's Blender build, 29.7 M, and of another production, 4.4 M) | `handles` follows Blender's computation step for step |
| curve meshes' normals | within 7e-5 (1.6e-3 at fold vertices; the bench: 2.2e-3 near the origin, 3.9e-2 on a thread 400 m out, where a tube's vertices are within three float32 steps, 9.2e-5); caps at height ties triangulated otherwise | Blender's float32 Newell sums are noise there; the ring's float32 bits |
| deformed custom normals | 0.013 % of corners above 1e-4 | open fans (span rounding; one-sharp-edge fans) |
| bend tables | a fit, not Blender's tables; 0.01 % of corner-frames over 1 degree on the bench | fans with candidate edges about as good: rounding-step ties |
| `sc.view` (`world_to_camera_view`) | within 9.5e-7 | the order of Blender's float32 arithmetic not recorded |
| mmd_tools' material-morph node names | `mmd_bind<n>` against `mmd_bind.<i>` | per-run addresses in Blender; numbered alike by `bakediff` and `mkr-rig diff --map` |

## The transform maths natively (`mkmmd.scn.xf`)

A stage imports `from mkmmd.scn import xf`. In Blender `xf.Vector`, `Matrix`, `Quaternion`, `Euler`, `BVHTree`,
`KDTree` are mathutils' own; outside it they are `mkmmd/scn/_xf.py`'s, with the same names, argument forms, errors
and results, and mathutils' 32-bit bits: a value's array holds float32 values (rounded when made, as Blender stores
them) and each operation computes in mathutils' order (`mkmmd/scn/_xf32.py`), every rule found from Blender's numbers
(`tests/blender_scn_xf_cases.py`, `tests/blender_scn_xf_bits.py` record them; `tests/test_scn_xf.py`,
`tests/test_scn_xf_bits.py` replay them in seconds). A matrix's rows, columns and translation are views;
`Vector.wrap`, `Matrix.wrap`, `Quaternion.wrap`, `Euler.wrap` make values over storage the native scene keeps.
The C library's `sinf`/`cosf` over eight values or more are one call for the array through `mkr-rig`'s
`cabi_libm` (the same libm function the one-value ctypes path calls); without the library, as in Blender, one
value at a time (`tests/test_fast_bits.py`).

- **Inverse**: the adjugate by cofactor expansion, the determinant from the first column summed left to right, each
  entry divided by it; singular where that 32-bit determinant is 0.
- **Products** (`Matrix @ Matrix`, `Matrix @ Vector`): 32-bit products summed in 64 bits in index order, rounded once.
  `Vector.dot` 64-bit; `length` its square root; scalar `+ - * /` with the scalar taken as float32 first, `/ n` as
  `* float32(1/n)`; `normalized` from the squared length of exact 64-bit products.
- **Rotations**: `Matrix.to_quaternion`, `to_euler` (each order, with `euler_compat`), `decompose`, `normalized`,
  `Rotation`; `Quaternion(axis, angle)` (the angle wrapped in 32 bits), `@` a quaternion or a vector, `slerp` (linear
  when the cosine ≥ 0.9999), `normalized`, `inverted`, `to_euler`, `to_axis_angle`, `rotation_difference`,
  `to_exponential_map`; `Vector.lerp`, `angle`, `rotation_difference`, `to_track_quat` (but a direction whose twist is
  exactly a half turn, or shorter than 1e-4); `Euler.make_compatible`. The sine and cosine are the C library's
  single-precision ones (numpy's float32 sine differs); at import `_xf32` checks this machine's against Blender's
  recorded bits and warns when they differ. A single value takes a plain-float path, the same bits.
- **Array forms**, both backends, float32 in and out, the same bits: `xf.matvec`, `matmul`, `normalized3`,
  `inverted`, `normalized`, `decompose`, `to_quaternion`, `to_euler`, `quat_mul`, `quat_vec`, `quat_slerp`,
  `axis_angle_quat`, `euler_to_quat`, `lerp`, `angle`, `rotation_difference`, `rotation`, ...: a stage's per-frame loop
  becomes one call.
- **BVH and KD trees** (`mkmmd/scn/_xf_bvh.py` on `mkr-rig`'s `xfbvh`): Blender's own tree (leaf boxes widened by
  FLT_EPSILON, a 4-ary heap, longest-axis median splits), walked in Blender's order in its 32-bit arithmetic, so
  `ray_cast`, `find_nearest` and `find_nearest_range` are mathutils' answers bit for bit, including which polygon wins
  a tie; the KD tree's `find` and `find_n` bit for bit and in order. Batched: `xf.ray_cast_many`,
  `xf.find_nearest_many`, `xf.find_n_many`.
- **Not matched yet** (no stage calls them): `Matrix.Scale` about an axis, `Vector.slerp`, `Euler.rotate_axis`; an axis-parallel ray
  exactly through a vertex coordinate; `KDTree.find_range`'s order among equal distances; in-place `+=` on wrapped
  storage is not re-rounded. `BVHTree.overlap`, `FromBMesh`, `FromObject` and `ray_cast` with `epsilon > 0` raise.

## `mk check`, `mk q` and `mk grip` natively

`mk check`, `mk q` and `mk grip` read the scene the last build left (`last_build`), or the one named (a .blend, a
scene file, a folder with `scene.json`). On a .blend they run through Blender as before; on a scene file they run in
this process on `scn_native` with no Blender (`mkmmd/native/checks.py`). The ops are written once on the scene
interface (`mkmmd/blender/ops_core.py`, `ops_sample.py`, `ops_hand.py`: no `bpy` at import). `mk serve` is not needed
natively: a scene file is read in a fraction of a second.

- **The namespace** (`ops_core.Space`): an expression's names with constant arguments (`bone`, `obj`, `morph`, `cam`,
  `screen`) are found in its text and read in ONE `sc.sample`; the expression is then evaluated once over all frames
  on columns whose arithmetic is mathutils' float32 to the bit (recorded: `tests/data/native_checks_vecops.json`).
  Other forms (`angle`, `normalized`, `quat`, `euler`, `math.*`, conditionals) are evaluated frame by frame over the
  same rows; `scene`, `bpy`, `arm()`, `local_quat`, `dims`, `bbox` put the scene on each frame. The cut's camera is the
  last marker's with a camera at or before the frame.
- **`sample`**: bones, objects, cameras, skins' evaluated vertices and expressions in one `sc.sample`.
- **`visibility`**: natively `mkr-rig`'s BVH: still objects in one world tree, rigid moving ones in a tree of their
  own space, deformed ones in a tree of the frame's mesh only on frames a ray crosses their bounds. Objects with no
  native mesh cannot stop a ray and are named per row (`left_out`).
- **Proof** (project A, nine `[[check]]`s and fifteen `mk q` expressions over 240 frames): natively the same nine
  verdicts and values, the contacts on bones under IK too, and fourteen of the expressions' values; `screen` within
  9.5e-7 (`sc.view`).
- Tests: `tests/test_native_checks.py`.

## How a change is proved

**The references are not kept any more.** The beds, the bench and Blender's dumps described below were deleted on
2026-12-05, once the native build was the default, to free the disk (about 70 GB beside the repository). Every number
on this page was measured on them before that. What still runs is the repository's own tests (the ones that read
those references skip); `mk build --blender` remains the reference backend, and `--verify-stamps` the check of a
stamped build against a whole one. To prove a change against Blender again the references have to be made again: the
scripts that made and compared them, each bed's `mk.toml` and accepted list, the Blender recordings and the work
notes are kept in `~/mk-scratch/native` (`notes/README_scratch.md` says how).

A change to a stage, a verb or a native piece is proved against Blender, not against itself:

1. **Through Blender's backend** a stage change keeps the build byte for byte: every stage's scene file and the bake
   the golden's. This is the first proof of every port and of every change to a stage module afterwards.
2. **Natively**, each stage alone from the golden's scene after the stage before it, so that a difference is charged
   to its own stage: PASS is the same collections, objects, data, actions, F-curves and keys, every value within
   1e-5. A difference that is left is PROVEN to come from a named cause (feed Blender's values in at the suspected
   cause and see it go: the yarn's ball comes within 9.6e-7 with Blender's wrist matrices), never waved through.
3. **The whole build**: `mk build --native` on the test project, every stage's dump against the golden's, the bake by
   `bakediff`, and mkr's frames.
4. **The bench**: no Blender process, timed per stage, `bakediff`, mkr's frames beside Blender's.

### The bed: every stage against Blender's golden

The parity bed (kept beside the repository, not in it) holds the small test projects, each with a GOLDEN: two builds
by the committed code with `MK_STAGE_DUMPS`, the scene file after every stage and the bake. Its check builds a fresh
reflink copy of each with a given code folder and compares stage by stage, printing each stage's seconds beside the
golden's, then PASS or the first stage whose scene differs and what, or the bake's differences. Its native form runs
every stage by the one-stage form from the golden's scene before it (or chained, as `mk build --native`), diffs it with
`mkr-rig diff --tol 1e-5 --map 'mmd_bind*'` and prints PASS, `PASS, N accepted`, FAIL with the first differences,
`ERROR` with the exception (`NotModelled`: what the native side lacks; `BLENDER`: the stage reached `bpy`), or SKIP.
**Accepted differences** are a list per project (`stage`, a path glob of `mkr-rig diff`, the largest difference
tolerated or "structure", the proven cause, who proved and who approved it): nothing else is tolerated.

| Project | What | Frames |
|---|---|---|
| A | the bench cut to 4 s and two members: a marionette wearing a guitar with its strap and lead, a seated member holding the yarn's ball; a set, six props, four shots, effects, eight `[[key]]`s; pose with wear and grips, perform, sim (hair, strap, cord), stepped, marionette, yarn | 300 (60 pre-roll) |
| B | a dance cut to 3 s: a highway set and its gantry's text, a truck, a sun light and `[look] breathe`, a dancer on two VMDs on NLA strips with hair sim, a crayon ribbon, a dragonfly on its wire | 120 |
| C | vehicles (a car leaving the road), a model with rig.json folds on a motion strip, three ribbons, fractional start frames | 2 s at 30 fps |
| D | B without `[look] breathe`: the native gate for motion, ribbons, text, the truck and the dragonfly | 120 |
| E | screen-type words (lyric lines and calls, slam, flow, torn backing, glow), two outputs | 180 |
| H | a whole clip: one model on six takes, each with strand hair (six solves), three marionettes on strings, gaze and hand-keyed lip shapes on drivers, paper props parented in a folding chain and one worn on the head, a set, twenty shots, picture effects with footage, stepped holds; pose, perform, sim, stepped, marionette | 1975 (360 pre-roll) |

Natively (2026-12-05): every stage of the six passes from the golden's scene before it, with one accepted class
(projects A and H: stored values of hidden meshes' shape keys and of their drivers' variables after a stage's walks,
which Blender evaluates through an add-on pointer the scene file does not carry: twelve lines on A after the sim
stage, fifteen and forty-two on H after the shots and sim stages); at tolerance 0 project A's stages differ from the
golden's in that class and in stored bound boxes alone (5.1e-6 at most), project H's in that class, in stored boxes
of round-bevel curves (4.7e-10 at most: Blender builds the bevel's ring in float32) and in three `matrix_basis`
values after the cast stage (2.9e-8); every key and handle the same. Built whole natively, C and E pass every stage
and the bake (`bakediff` SAME within 1e-5); A, B, D and H pass every stage and differ in the bake alone, in curve
tubes' normals (on H its twelve marionette threads, 2.9e-3 at most;
[Exactness](#exactness-what-is-blenders-to-the-bit-and-what-is-not)). H's six strand solves get Blender's keys, so
its hair is the cached solves Blender's build made.

**What counts as the same**: every stage's `scene.json` and every key array byte for byte, the bake's files byte for
byte (bake.json after the normaliser) and `bakediff`. The normaliser takes out what two golden builds of the same code
differ in, measured: the project's folder and mmd_tools' per-run `mmd_bind<n>` node names. The dumper is pinned: every
build is dumped by the `scene_dump.py` the golden was written with (`MK_STAGE_DUMPER`).

No test project runs `cloth` (it comes with models whose rig.json declares it); `tests/test_build_stages.py` covers it.

### Two scenes compared (`mkr-rig diff`)

`mkr-rig diff A B [--tol 1e-6] [--ignore GLOB]... [--only KIND]... [--map 'PREFIX*']... [--worst 20] [--json OUT]`
compares two scene files datablock by datablock, by name: `file`, `scene` (settings, custom properties, markers),
`collection`s, `view_layer`s, `object`s (every field and generic property, constraints and modifiers in stack order,
pose bones with channels, IK settings and constraints, material slots), `armature`s, `mesh`es, `shape_keys`,
`curve`s, `camera`s, `light`s, `action`s and their `fcurve`s with every key, `anim` (NLA, drivers). An order that is
not meaning does not count (datablocks, curves in an action, collection members); one that is does (stacks, bones,
blocks, tracks, strips, variables, keys, points). Numbers agree when `|a − b| <= tol · max(1, |a|, |b|)`; NaN equals
NaN. `--map 'mmd_bind*'` numbers names that differ only by a per-run hash in the order they first come. The report:
per kind how many are only in A, only in B, differ, the same; the worst N numeric differences; every other difference
as one line with a path for `--ignore` (`object/Rig/pose_bone/upper/constraint/IK/props.pole_angle`); `SAME` and exit
0, or exit 1. It does not compare the `worlds` and `materials` lists yet.

### Two bakes compared (`python -m mkmmd.bakediff`)

`python -m mkmmd.bakediff GOLDEN OURS` compares two bake folders entry by entry: equal, within 1e-5, over, a JSON
difference, missing, marks. It accepts another triangulation of the same polygon (same boundary edges), numbers
`mmd_bind` node names within each material, group or world in order of appearance, and does not compare a scene.glb
only one bake has. An object's matrix on frames where both bakes hide it is its own class, "hidden", printed apart and
not failing: Blender leaves an object disabled in viewports out of its evaluation, so its matrix there is whatever it
last held (a by-product of walk order, never drawn), where the native walk writes the evaluated one; a difference on a
frame either bake shows stays "over".
The other named classes, also printed apart and not failing: "ribbon normals" (within 6e-4 where the ribbon's
positions are within 2.4e-7), "points" (`lit.points` within 1e-3: world positions far out), and "image: same pixels,
other encoding" (an image file whose bytes differ but whose decoded pixels are equal; the bake copies images as is).
"bend fit: same normals": a mesh's bend tables (`bend/ref`, `bend/other`, `attributes/bend`, ...) are a fit whose
reference edges are discrete choices among about-as-good candidates, so their numbers are not compared; bakediff
rebuilds the corner normals each bake's own tables give (`mkmmd.core.bend.normals`, numpy over the frames) on bake
A's posed vertices on 64 frames evenly over those A shows the mesh (all when fewer: the bench's bodies in 14 CPU-s),
rebuilding only the vertices whose fan or alpha/beta differ (the
others are bounded: a change d of alpha or beta turns a normal by at most 2 pi d), and counts the mesh as this class
when at most 0.1 % of its vertex-frames are over 1 degree apart and the 99th percentile is within 0.05 degree; else
its entries stay "over". Each such entry's note gives the numbers (over 1 degree, p99, max and where) and the cause:
the fit's inputs that differ on its fit frames (a skinned mesh's joints or matrix, morph values: IK, a strand
solve), else "the fit's own ties". Measured (2026-12-04, golden or Blender bake against native): every bend entry of
bed_a (25), bed_c (6) and the bench (73) is in the class; the most, 0.0129 % over 1 degree with p99 3e-4 degree
(the bench's bodies; a few fans per body reach 110-176 degrees on some frames, where Blender's own tables are as far
from Blender's normals: the fit's self-check reaches 154 degrees). A table bending a fan the wrong way on every
frame is "over" unless it is a few fans of a large mesh: the max is printed for that.

### Frames

mkr's frames of a native build against Blender's build of the same code: `mk render --engine mkr --no-blender` in each
copy, compared pixel by pixel. On the bench, six frames at 1080x1920: five the same in every pixel, one pixel of the
sixth apart.

## Measured speeds

All on one 12-core machine, 2026-12-02 to 2026-12-05. "Load" is the load average while measured; CPU is summed over
threads and children. The bench's whole-build row and the builds after an edit were measured on the QUIET machine; the
other native numbers on a loaded one.

| What | Native | Blender | Condition |
|---|---|---|---|
| **the bench, whole `mk build --native`** (no Blender process, parts and solver caches warm, stamps off) | **39-43 s wall, 81-88 CPU s.** Wall per stage: props 1.0, cast 1.8, pose 8.0, perform 4.6, shots 0.5, keys 0.7, sim 6.1-7.1, stepped 1.4-1.7, marionette 1.5, yarn 1.2-1.6, save 3.3-3.9, bake 5.9-9.5 | 591 s wall on 3 Dec: sets 23, props 4, cast 8, pose 30, perform 46, sim 140, stepped 46, marionette 13, yarn 52, bake 225; 444 s on 5 Dec with other jobs beside it (the stages' Python both backends run got faster): pose 19, perform 42, sim 79, stepped 36, yarn 30, bake 186 | native and Blender's 591 s: wall, quiet machine. Eleven to fifteen times, not a hundred: what is left is the stages' own Python and the scene kept in step after each of their writes (pose, perform), the solves' sampling and key writes (sim) and the walk with its assembler (bake) |
| the bench after an edit, stamps on | in order: the first build of the project with stamps on 50 s; nothing changed 1.1 s; one shot's lens 9.4 s (the camera path); nothing changed 0.9 s; a tone's colour 7.7 s (the look path); nothing changed 0.9 s; the lens again 9.1 s (the camera path); nothing changed 0.9 s; a yarn's bow 26 s (no short path: every stage from the last kept state before the yarn stage, sim to bake); nothing changed 2.5 s | | wall, load 3 to 5, frozen binaries; after the lens, the tone, the lens again and the bow, the scene and the bake the same as a whole build of the same mk.toml (`--verify-stamps`: tolerance 0). Of a build with nothing changed, 0.3 s is the interpreter's start, 0.2 s reading mk.toml, 0.2 to 0.3 s the stamp's check. The path's saves append to the scene file (the changed curves' keys alone) and the camera bake patches bake.json in place: 0.55 to 0.6 s a scene write (one curve changed), two writes a path |
| project A, whole native build, nothing fed | CPU pose 13.0, perform 3.2, sim 6.4, bake 8.2; ≈34 CPU s for all stages but sets | pose 12.5, perform 3.6, sim 9.7, bake 23.4 (wall) | load 30-50; grip solves all cache hits |
| project A, the last three stages | bake 8.0 s wall | bake stage 23.4 s | loaded |
| the evaluator, the bench's 3101 frames | 1.5 s on 12 cores (9.5 s on one, the 130 IK trees in Blender's operation order) | 69 s for the bake's walk; 186 s in a build's 78,569 frame changes | wall, quiet |
| reading the bench's scene file (`Scene::read`) | 0.2 s | | wall, warm cache |
| the bake's rows, the bench's 2741 frames | 0.71 s, layout and write 0.42 s | | wall, 12 cores, other jobs running |
| `mkr-rig bake --clip` (one walk), the bench | 4.1 s wall, 19 CPU s: frame evaluations 6.3, the clip's searches 5.1 (its skins 1.75, curves 0.9), by-frame meshes 3.2, rows 0.8; the write after the walk 0.18 s | the clip search alone 25.7 s on top of its frame changes | load 7-8 |
| one camera's clip search, 600 objects of 2 M triangles | 0.6-1.2 ms (fisheye 1.3-1.9 ms) | `mkmmd.core.clip` 5.6-21 ms | wall, load from other jobs |
| the assembler's static part, the bench | 0.8-1.3 s wall (the bend fit runs beside the walk: 0.03 s of waiting); membership 1.1-1.7 s (bake.json read and written 0.3, lit.bin's 227 MB of static arrays 0.3-0.75) | Blender's static part 34-90 s | load 5-8 |
| the save, the bench | the save stage 3.25 s wall; in it `scene.json` 0.29 s (its indent 0.05 s), the key files 0.14 s of wall (written beside the JSON's encoding), the hand-over's corner normals 0.6; the bake's second save (the clip keys) 1.35 s wall | | whole build, quiet; the parts one-stage at load 10-15 |
| Blender's backend baking through the assembler, the bench | bake stage 134 s wall (capture 4 + mesh dumps 15.5 + lit 31.9 + fit 50 (a store miss) + assembler 19.9) | Blender's own walk 394 s at the same load (225 s quiet) | load 32-65 |
| the bend fit, the bench's 36 meshes | `mkr-rig bend` first build 15.4 CPU s, second 0.74 CPU s | numpy's fit on Blender's inputs 34 CPU s | load 48-58 |
| corner normals, the bench's 36 meshes × 8 frames | 1.3-1.45 s one core | | load not recorded |
| skinning, the bench's bending meshes | 0.12-0.18 s CPU | | load 30-50 |
| one skinned frame, one core | 0.40 ms (23 k vertices), 0.85 ms (48 k), 1.9-2.7 ms (129 k) | | other jobs running |
| Mesh Cache, 16,446 strap meshes | 0.86-1.2 s on 12 threads | | load 13-17 |
| ribbon surfaces, 240 meshes | 0.16 CPU s one thread | | |
| screen-type maps, one production's 150 words | 0.83 CPU s | ≈350 CPU s (evaluating 216, drawing 76, fitting 58) | loaded |
| screen type through the assembler, project E's 20 words | 0.19 CPU s | the golden's bake stage 31.5 of its 32.3 s on the words (wall) | loaded |
| `held`, 66,000 curves of 30 keys, two windows | 113-131 ms on 12 cores | the stage's Python 30 s (45 s on the bench's real curves) | wall, warm |
| key handles, 60,000 curves of 30 keys | 29-31 ms on 12 cores, 143 ms on one thread | | wall, loaded |
| the stepped stage, the bench's 11,389 curves | 1.0 s wall in the build; one stage alone 5.4 CPU s, 1.1-1.2 s wall | 38-84 s | the build quiet; one stage at load 15-20 |
| the sim stage, the bench (every solve a cache hit) | 5.8 s wall, 18.9 CPU s in the build: sampling about 3.1, key writes 1.5 (26 M keys and their handles), straps 2.4 | 140 s | the build quiet; the parts at load 6-12 |
| the bench's pose and perform, where their time goes | pose 8.8 s, perform 4.5 s wall in the build; waiting for the scene after writes about a quarter of pose (the per-call cost of keeping it in step: 9,000 reads, not the changes; a member's arms rigged before its reads: 280 samplers built 1.0 s -> 247 0.4 s, samples 2.2 -> 1.3 s, pose 14.6 -> 13.4 inclusive); a hand's finger keys 1.5 s and perform's bone keys 0.7 s inclusive (one `key_many` each); perform's gaze samples 1.9 s over 13 calls (a frame change each: see perform above) | 30 s, 46 s | the build quiet; the parts by `timed.py` on a loaded machine (inclusive CPU, inflated) |
| a structural patch, the bench | 0.4-0.6 ms; the evaluator after it 0.036-0.05 s | (the whole text and open 0.12-0.18 s) | CPU, one thread, load 25-40 |
| the backend after a frame change, the bench: `world` / a stored read | 0.2-0.25 / 0.4-0.5 ms | | CPU, load 30-50 |
| the backend, the bench: a frame after a key write / after a new object | 70-87 / 100-113 ms (most of it the sampler's evaluator rebuilt) | | CPU, load 30-50 |
| the backend, the bench: `sample` of 383 bones × 3101 frames / the save | 1.1-1.5 s / 2.1-2.7 s | | CPU, load 30-50 |
| the native model, the bench: read / write | 0.34-0.46 s / 0.26 s (0.6 s with curves rewritten) | | wall |
| the evaluator after a part merged, the bench (cast, props) | one patch a merge: cast 1 whole open in 6 merges, props 1 in 15; one-stage CPU cast 2.8 s, props 2.0 s (timed run) | (the whole text opened: 0.07-0.14 s) | CPU, one-stage timed runs, load not recorded |
| the parts, the bench's 29: read / merge / check every key | 0.20-0.64 / 0.08-0.24 / 0.07-0.25 s | sets, props, cast stages 33.6 s | load 15 |
| project A's set, props, cast stages, parts warm | 0.8, 2.5, 0.35 s | 48.4, 4.9, 1.3 s | wall, load 30-50 |
| making parts cold (one Blender), project A | the set 40-46 CPU s, props 0.1-2.0, models 1.2-3.3; start 0.6-0.9 | | CPU, load 30-50 |
| `mk q`, fifteen expressions over 240 frames | 4.9 CPU s together | 5-7 CPU s each, plus loading the file | load 30-50 |
| `mk check`, nine checks | 30-32 CPU s (the two ray checks 12 s each) | 39-43 CPU s with loading | load 30-50 |
| xf BVH over a 60 k-triangle body | build milliseconds, a query microseconds | | |

## Known limits

- **Refused stages and bake kinds** ([the table](#when-mk-build-builds-natively)): cloth, dripping words, a `value`
  with a `reveal`, three screen-type cases, point rings.
- **What is not Blender's to the bit** ([Exactness](#exactness-what-is-blenders-to-the-bit-and-what-is-not)): curve
  tubes' normals, deformed custom normals, the bend tables (a fit), `sc.view`, and what the bake places 100 m and more
  from the origin (within three float32 steps). A solve stays chaotic: a project whose native inputs were one float32
  step from Blender's would get another run of its hair; the bench's and the beds' are Blender's.
- **A breathing project gains nothing from the native stamp**: the breathe stage's probe build (`ctx.breath_probe`, a
  handle of the native scene) cannot be kept, so no stage's result is kept and every build that finds a change runs
  from the start; and the probe's scratch file (`.mk/cache/breathe/result.json`, read before the stages) is not as the
  last build left it, so even a build with nothing changed runs every stage. The result is a whole build's.
- **A member build under the native bake join bakes whole** (`"member": {"name", "bake": "whole (native)"}`);
  Blender's walk (`--baker blender`) keeps its per-member partial. A real per-member native bake would be the same
  rule of live objects computed on the scene file, a scoped `mkr-rig bake --scope NAMES --from LAST_BAKE`
  (`mkr-rig time --scope` evaluates one member's objects in 3 to 10 % of a frame's cost), the clip search scoped with
  the last `clip.reach.npz`, and the static part assembled whole.
- **State left after a walk**: the native frame change follows Blender's recorded rules (what a walk leaves, in the
  evaluator's section), but some saved values differ after the last walk of a stage: datablocks an add-on's registered
  pointer properties pull into Blender's evaluation (not in the scene file: a model root's morph mesh, its shape keys
  and their drivers' targets, evaluated on every walk frame while their objects are hidden); the bounds of an object put
  back that both an armature and keyed shape keys deform (Blender: the armature on the walk's frame over the stored key
  values; natively both on the walk's frame); a mesh whose modifier is removed with no frame change after (Blender:
  its stored vertices' box; natively its earlier box); driven slots excluded from the write-back, material node-tree
  driven values, an armature's saved box in cases not yet recorded.
- **The native model holds no writable node graphs**: materials and node groups are the parts' records; a stage that
  edits a graph does it on the lit record (`mat.lit`) and hands it over.
- **xf**: `Matrix.Scale` about an axis, `Vector.slerp` and `Euler.rotate_axis` are not mathutils' bits yet (no stage
  calls them).
- **Parts are made one at a time**: a cold build waits for each part as its stage asks (a project's set can take 40
  CPU s in Blender); the prefetch is designed, not built.
- **`curvemesh`, `skin`, `meshcache`** refuse what their `Err` lists name; a scene that needs one is refused, never
  guessed.
