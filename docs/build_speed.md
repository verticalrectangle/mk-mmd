# Making `mk build` fast

Rendering a finished video went from about 90 minutes to under 4 (mkr and mkr-post, docs/design.md: mkr, Post), so
`mk build` and its bake are now the slowest part of a change. This is the plan to make them fast, in order. Update each
step's status and its numbers as the work lands.

## Where the time goes (2026-11-01)

The bake reports its parts (`mk build --bake`'s JSON: `setup_seconds`, `loop_seconds`, `export_seconds`, and
`lit.seconds` with `frames_by_part`, `lit.screen.seconds`, `lit.screen.cache`). Seconds:

| | Crimson and Clover, cold | Crimson, warm | jwin_mv, cold (3 runs, 10-31) |
|---|---|---|---|
| whole bake | 220 | 28 | 4,746-6,775 |
| Blender evaluating each frame (`frame_set`) | 16.2 | 3.8 | to measure |
| screen words, reading meshes out of Blender | 84.5 | 0 | 1,334-1,779 |
| screen words, fitting (`fitgeo`) | 91.2 | 0 | 3,117-4,660 |
| lit meshes by frame | 6.6 | 6.5 | |
| capture, export, write, check | 10.6 | 6.7 | 81-89 |
| everything else | 11 | 11 | |

jwin_mv's 918 frames carry 180 screen words, and nearly all its bake is theirs: fitting is two thirds of it. With the
cache (step 2) a rebake that changes no word takes the rest, about 300 s. The scene's own stages (`sim`, `clip`,
`shots`, ...) take 92 s on Crimson.

**Cabin Essence (2026-11-01, warm screen cache): 405 s → 180 s.** A profile of its whole build showed most of it was
Blender evaluating every frame again and again: the sampling passes of `perform`, `shots` and `sim` each change frame
~900 times, and each change cost 13 ms because ~1,000 driver-animated props (confetti, a track) were evaluated too.
Those passes now evaluate only what they read (`mkmmd.blender.scope`, 13 → 4 ms a frame); the bake reads every object's
matrix and visibility with one `foreach_get` a frame instead of one object at a time (its transforms 37.6 → 1.9 s, the
lit tracks 8.8 → 0.1 s); the clip ranges keep static boxes and take the objects as arrays. The bake's files are the same
bytes as before (but for mmd_tools' run-specific node names).

| stage | before | after |
|---|---|---|
| sim | 88-147 | 33 |
| clip | 56 | 42 |
| bake (warm) | 91-125 | 47 |
| shots | 46 | 7 |
| perform | 38-40 | 3 |
| cast | 20 | 20 |
| everything else | ~38 | ~28 |
| **total** | **405-427** | **180** |

Found on the way: a bake whose screen words came from the cache, or a stretch with no word shown, froze the breathing
colours of the words' materials (a material no shown object wears is not evaluated); `Lit` now shows an empty mesh
wearing them for the loop, and the colours match the drivers exactly on every frame.

What is left on Cabin Essence: `bake` 47 (Blender's frame changes 13, the glTF export 8, capture 8, check 4), `clip` 42
(Blender's frame changes and the depth search of ~1,400 objects a frame), `sim` 33 (five levels of chains, each sampled
over every frame). `cast` 20 -> 4 s: each model's mmd_tools import is kept in `<project>/.mk/cache/cast/` as a
.blend (keyed by the model file, the import's settings, mmd_tools' version and the code) and appended on later builds,
its shared node groups and images and its materials' mmd ids as a fresh import leaves them: the bake the same bytes.
The whole build: 165 s.

**Stars Calling (2026-12-01): 13 cast members, 3101 frames, every solve cached.** The c2 build took 2,626 s, 2,056 of
them in the sim (the hair, `FastBuild`'s work since: one sampling pass, colliders within reach, solves side by side).
Blender's own share, paid by every build even when every solve comes from the cache, was about 500 s: the bake 190
(frame changes 53, the lit meshes' capture 36, glTF export 21, by-frame meshes 38, check 12), the clip stage 76 (4,134
camera-frames, each a whole-scene frame change of ~15 ms and a depth search of ~10 ms), stepped 137 (`FastBuild`: 45),
perform 41, sets 31, yarn 28, pose 27, cast 15, marionette 12, and in the sim the cords' and straps' own passes over the
frames and the straps' band meshes, ~65 s. A frame change costs 25-31 ms (120 ms of CPU, four cores) on the built scene;
the 13 skinned meshes' Armature modifiers are a quarter of that CPU (`--python` profile with them switched off: 21 ms,
95 ms), but the clip's depth search needs the skinned bodies, so the bake's loop keeps them.

- A build with nothing changed starts no Blender (docs/design.md: Building; `mkmmd/core/buildstamp.py`): ~1 s.
- Nor does a change to a table of mk.toml no stage reads: the stamp keys on the tables the build looked at (its
  `ctx.data` notes them; on Stars Calling its stages looked for 29 table names, present or not, and never at `[[fx]]`,
  `[post]`, `[audio]`, `[[check]]` or `[project]`, whose fps, frame0, duration and blend are in the job) and on what it
  takes from the cut's plan (each shot's lent frames, the layers' points), made again from today's mk.toml. On the
  bench copy of Stars Calling (`FastBuild3`): one `[[fx]]` number changed (a melt's `level`) 1.0 s wall, 1.8 s CPU,
  where it was a full build (646 s wall, 1,403 s CPU on the same machine at load 3-16, every solve cached).
- A change to some shots' cameras alone (a lens, a move key, a cut's time) is made on the saved scene
  (docs/design.md: Building; `mkmmd/blender/build/recamera.py`): those cameras made again from what the shots stage
  read, their clip ranges searched on their frames, their rows of the bake written, the scene saved. It was a full
  build: 884 s wall, 1,565 s CPU at load 14-40 (`FastBuild3`'s c1, rin2's end lens 42 -> 43, all 124 solves cached).
  The same change made on FastBuild2's saved scene of the base (`FastBuild4`, load 5-12): 15.4 s wall and 49 s CPU for
  the whole Blender run (starting Blender and opening the 600 MB scene ~6.5 s; the op 8.7 s: shots 0.5, the clip
  search of rin2's 112 frames 3.9 with the whole scene evaluated, the bake's rows 2.6, the save 1.8), and the result
  against c1, the same mk.toml built whole: bake.bin (990 MB), lit.bin, scene.glb, the LUTs and images byte for byte
  the same, bake.json the same but for mmd_tools' per-run node names, all 228 camera curves, the markers, the scene
  camera and the shot table the same. With the reach a full build now keeps (where the clip search saw each object),
  the search evaluates only the objects that can come into the camera's view: 1.2 s instead of 3.9 on that shot.
- A change to a look alone (a `[[vector.materials]]` rule's `match`, `group` or `nearer`, a tone's colour, a key of a
  shot's `cutout`, `[[medium]]`) is made on the saved scene too (docs/design.md: Building; `relook.py`): every look
  normalised again, bake.json's shot table, windows and screen samples written, the scene saved. Nothing else of the
  bake follows from a look (a vector look's material ids, groups and `nearer` are made at render time). On the bench
  copy of Stars Calling (`FastBuild6`, the machine shared, load 9-27): production's two `nearer` rules added 41.6 s
  wall / 29.5 s CPU, `lift = 2.5` in all 25 shots' `cutout` 23.4 s / 25.9 s, a tone's colour 43.8 s / 25.7 s; the op
  inside Blender 6.9-8.1 s of it (shots 0.4-0.6, bake.json 1.2-3.5, save 2.9-6.4), the rest starting Blender and
  opening the 600 MB scene (6.4 s at load 6). A whole build of the same change: 595 s wall / 1,453 s CPU at load 8-9
  (1,573 s wall at load 14-49).
- The bake's two frame-by-frame passes (bake.bin's geometry and the lit section's) read one evaluated mesh an object a
  frame (`bake_lit.Meshes`). Measured on the saved scene (43 such objects, every 40th frame, load 2-8): Blender making
  them was 0.9 ms a frame of it, bake.bin's pass 6.5 ms, the lit section's 44 ms: the lit capture (`_geom`: corner
  data, attributes, the split, in numpy per object per frame) is what costs, not the evaluation.
- The clip stage's depth search rides the bake's frame loop (docs/design.md: Clip ranges): on the same saved scene,
  clip + save + bake went from 325 s wall / 904 s CPU to 291 s / 612 s (the machine at load 6-13), the bake's files
  and the cameras' clip keys the same bytes.
- The cords' sources and the straps are sampled in one pass each and solved side by side; a strap whose band did not
  move keeps its point cache (`.pc2.key`).
- Grip, cord and strap results solved under the keys before `solver_code` are adopted when the solver's code is the
  same as at that commit: the first build after the change of keys took 99 results from the cache instead of solving
  them (~100 grips at 20-30 s each, two cords at ~140 s, six straps at ~40 s).

What is left, per stage, is what every changed build but a camera change still pays: the bake (the lit meshes'
capture, the glTF export and the check are the same work for a pose change as for a new scene), the sim's sampling and
keying, perform, pose, stepped, yarn, sets. Step 6 below is the way to make a change cost what it touches.

## Steps

1. **Measure.** Done: the bake's report has the parts above (jwin_mv's from its earlier reports; its `frame_set`
   share shows on its next bake).
2. **A cache key that follows the code that makes the word.** Done. A screen word's key holds what makes its geometry
   and the fingerprint of the code that bakes it (`mkmmd.cache.code`: `_ScreenWord`, the `Lit` methods that drive it
   and all they reach, `fitgeo` included, as syntax trees without docstrings) instead of two modules' whole source.
   On Crimson, an edit to a comment and to code no word uses kept all 297 words cached (28 s instead of 220); an edit
   inside `_geom` rebaked them all; the bake's files were byte-identical throughout. Tests: `tests/test_cache_code.py`.
3. **Several Blender processes per bake**, each over a share of the frames (as `mk render --jobs`): reading meshes out
   of Blender is single-threaded Python, and the bake does not need the GPU. The limit is memory: each process holds
   the whole scene. Status: open, after 1.
4. **The fitting in compiled code** (numba in `mkmmd/solvers`, or Rust beside mkr): two thirds of jwin_mv's cold bake
   (3,100-4,700 s), 90 s of Crimson's. The next step. Status: open.
5. **Read less from Blender.** mkr skins and morphs from the rest pose, the bones and the shape keys itself; only the
   meshes modifiers or geometry nodes make need baking frame by frame. List them per project and draw what mkr can;
   skip frames that do not change; read with `foreach_get`. Status: open, after 1.
6. **Rebuild only what changed.** Each build stage and each part of the bake keyed by a hash of its inputs, so a change
   to one shot or one light does not redo the rest (`--until` and `--skip` do it by hand today). Status: a build with
   nothing changed is skipped whole (its job, every file it read, the code it ran and what it made, stamped); a change
   to a table no stage reads builds nothing; a change to some shots' cameras alone is made on the saved scene from what
   the shots stage read (the stamp notes which stage read each table), and so is a change to a look alone. Next: one
   cast member's change (a pose, a perform or a sim key; the design below): the stamp notes which stage read which
   member's entries, a checkpoint of the scene after the
   stages before the first that reads them, that member's stages run again on it, its solve, its rows of the bake; the
   lit meshes' capture, the glTF export and the self-check kept per mesh (its data, skin, shape keys and fit frames)
   when the mesh did not change; the rules of what one member's change reaches written and checked (a collider within
   the solver's reach, a gaze target, a grip on a prop another holds, a thread or yarn between two, a camera following
   a bone), a full build where a rule cannot tell.
7. **Bake and render together.** mkr draws the frames the bake has written, as `mk post --follow` finishes the video
   while the render draws. Worth it once the bake is the slowest part of a run. Status: later.
8. **No Blender in the build.** The stages on a scene held in mk's process, evaluated by `mkr/mkr-rig` as Blender
   evaluates it, the bake written by the native assembler and one walk of `mkr-rig bake`, every piece proved against
   Blender ([native_build.md](native_build.md)). Status: `mk build --native` builds a project end to end with no
   Blender process, the bench included (below); the cutover (`BACKEND`) is open.

## The native build (2026-12-04; measured on a LOADED machine)

These rows were measured with the machine shared at a load average of 30 to 50 (wall seconds are noise there; the
report's `cpu` is the figure to read) and stand until quiet numbers replace them. Every other native time, with its
condition: [native_build.md: Measured speeds](native_build.md#measured-speeds).

| | native (`mk build --native`, parts warm, no Blender process) | Blender (the bench's whole build, quiet) |
|---|---|---|
| the bench, whole build | 676 s wall, ≈376 CPU s | 591 s wall |
| sets / props / cast | 0.4 / 2.2 / 4.4 CPU s | 23 / 4 / 8 |
| pose | 29.8 CPU s | 30 |
| perform | 91.4 CPU s | 46 |
| shots | 3.1 CPU s | |
| sim (every solve cached) | 121.5 CPU s | 140 |
| stepped | 17.3 CPU s | 46 |
| marionette | 7.2 CPU s | 13 |
| yarn | 10.3 CPU s | 52 |
| save | 5.3 CPU s | |
| bake (with the clip search) | 82.2 CPU s | 225 |
| one camera's clip search (600 objects) | 0.6-1.2 ms | 5.6-21 ms (`mkmmd.core.clip`) |
| the evaluator, 3101 frames | 1.5 s wall on 12 cores | 69 s (the bake's walk of frame changes) |

## One cast member changed: the design (2026-12-02; the bake for her alone landed, FastBuild7)

A pose, perform or sim key of one member is a whole build today: 595 s wall, 1,453 s CPU on the bench copy of Stars
Calling with every solve cached (FastBuild4's f3, load 8-9). Its stages: bake 288 (the loop's frame changes 73, the clip
search 31, the lit meshes' capture 60, glTF export 26, the self-check 13, by-frame meshes 19, the lit section's frames
34, transforms 11), sim 77, perform 49, stepped 44, pose 43, yarn 34, sets 23, marionette 13, cast 10, the rest ~10.
The real case it must cut (the video's candidate 5, 2026-12-01): one member's `[[stepped]]` window changed in the
first 5.5 s, a whole build of 1,561 s on a loaded machine (sim 427, bake 383, perform 174, yarn 161, stepped 113, sets
97, pose 93, marionette 42); the next is one hand's pose table of one member (`[pose.<take>.hands.L]`). On the bench
the stamp says `[[stepped]]` is read by perform, stepped and marionette, `[pose]` by perform and pose, `[[cast]]` by
eight stages: so the per-member tracking below has to follow a member's entry through each of them, and a stepped
window replays that member's perform, sim (its hair samples the held pose), stepped and marionette.
The aim is under 60 s plus the member's own solve. The parts, in the order they must land:

1. **Which member's entries each stage read.** The stamp's table tracker notes top-level tables per stage
   (`buildstamp.Tables.by`). The member tables (`[pose.<m>]`, `[perform.<m>]`, `[[move.<m>]]`, `[[motion.<m>]]`, a
   `[[stepped]]`, `[[sim]]`, `[[yarn]]` or `[[marionette]]` entry's `cast`) need the same one level down, and a stage's
   per-member work must say whom it works for (`RD.member(name)` around its loop body): almost every stage iterates
   `ctx.data["cast"]` whole, so a tracker that only watched the entries would find every stage reading every member.
   A read outside a member's scope counts as a read for all of them.
2. **The rules of dependence**, each a reason the change reaches another member or a shared thing, written in
   docs/design.md (Building) and checked from what the build kept, a whole build where one cannot tell: a collider of
   the member within another's solver reach (the sim's colliders-within-reach list, kept per solve); a gaze target, a
   grip goal or an `at = { cast = ... }` naming the member (targets.py's reads, kept per stage and member); a grip on a
   prop another member holds or wears; a thread, cord or yarn between two members (both are replayed, or a whole
   build); a camera reading the member (the shots stage's Sampler: the points and mounts it kept name their cast; those
   cameras are made again as recamera does, from samples read again on the replayed member); a light, layer point or
   ring centre whose expression may read the member (`buildstamp.camera_free`'s test with the member's objects).
3. **Replay on the saved scene.** The member's armature and meshes are removed and appended again from the cast cache
   (`.mk/cache/cast/`: ~1 s a model), and its stages run for it alone in build order (pose, motion, perform, sim,
   stepped, marionette, yarn: about 1/13 of each stage, 15-20 s, plus its solve when its key changed it); the shared
   stages between them (shots, lights, text, keys) are not run again but for what rule 2 sends. A checkpoint of the
   scene before the cast stage (after scene, sets, props, vehicles: 27 s) is the fallback when the removal cannot be
   made clean (a prop worn by the member: wear.py parents it).
4. **The member's rows of the bake** (as `bake.recamera` writes a camera's): its armature's bones and morphs on every
   frame, read with only it evaluated (`SCOPE.only`: ~3 ms a frame instead of 24, 3101 frames ~10 s), its by-frame
   meshes, the lit section's tracks of its objects, the clip ranges of the cameras its body can come into (the clip
   Reach the build keeps says which), the shown/visibility rows of its objects.
5. **The capture, the export and the self-check kept per mesh.** A key per mesh of what the capture reads (its data's
   vertices, corners, attributes, shape keys, materials and their node graphs, its modifiers' settings, its skin): a
   mesh whose key is the build's keeps its part of lit.bin and its check. scene.glb is exported at frame0
   (`export_current_frame`): its nodes hold every object's and joint's transform there, so its key adds those; a key
   that leaves the member's frame0 alone keeps it whole, any other writes it again (26 s; per-node patching of the GLB's
   JSON chunk is the next step). This also speeds every whole build after the first (60 + 26 + 13 s of the bake's 288).
   Profiled (`mk build --bake` on the bench's saved scene under cProfile, 231 s, load 5-8): the loop's frame changes
   64 s (2,741 frames, 23 ms each), the lit section's per-frame sampling 39 (`_geom` of the by-frame meshes), the
   capture 34 (of it the bend fit, `core/bend.py: fit`, 22 s on the 36 meshes whose normals bend), the glTF export 33,
   bake.bin's by-frame meshes 18 (`_mesh_arrays`), the self-check 16. **Landed: the bend fit kept per mesh**
   (`Lit._fit`): its result is kept in the project's cache under a hash of every input (the rest positions and corner
   normals, the fans, every fitted shape, the last bake's fans of that mesh it starts from) and of the code of `fit`
   and of the prior (mkmmd.cache.code); a mesh whose inputs are the same takes it from there. On the bench: the capture
   43.9 -> 22.8 s (34 fits from the cache), the bake byte for byte the same as before, both with the cache filled and
   taken (`FastBuild6`'s k1, k2 against the bake before). A pose change misses only the changed member's meshes.
   **Landed: the self-check kept per mesh** (`Lit._check_key`): a mesh's measure is kept in the project's cache under
   a hash of all it reads (its rest arrays in lit.bin, bend arrays, morph deltas, joints and weights, each check
   frame's truth, morph values, matrix and joint rows in bake.bin) and of the code of `check`. On the bench the check
   went 17.8 -> 3.4 s (282 meshes from the cache), the bake byte for byte the same both when it filled the cache and
   when it took from it (`FastBuild6`'s k3, k4).

Estimated: open 6.5 s + replay 15-20 s + its rows 10-15 s + the clip re-search of the cameras it enters (≤ 31 s,
typically a few) + save 3 s: 35-75 s, plus its solve.

**Landed: the bake for one member's change** (`mkmmd/blender/build/partial.py`, commit 120e08a; docs/design.md:
Building). The stamp puts a change of the member tables to one member (`buildstamp.member`); every stage still runs
whole, and the bake walks the frames with only what she reaches evaluated (her objects, the objects whose fingerprint
is not the last bake's record, what hangs on them), the other objects' readings from the frames record the last bake
kept in `.mk/cache/bake_frames/`. On the bench (FastBuild7's `runs/`, the machine shared with the video, load 7-16;
every bake byte for byte the `--force` build's of the same mk.toml, `same_bake.py` on every file):

| run | change | wall s | CPU s | bake s | bake loop s (frame changes) | live / evaluated objects |
|---|---|---|---|---|---|---|
| r1, r3, r5 | `--force` (base, stepped, pole) | 650.6, 571.3, 613.3 | 1408, 1391, 1391 | 312.6, 255.9, 274.9 | 229 (107) | all 624 |
| r6 | the pole of r_space's left hand removed | 467.4 | 1073 | 131.2 | 47 (25.2) | 59 / 85 |
| r7 | reisen's first `[[stepped]]` window | 572.2 | 1024 | 142.8 | 46 (15.1) | 84 / 111 |

The export (29-30 s), bake.bin and lit.bin, the capture and the self-check run whole. What r7 still paid by stage:
sim 150, perform 59, stepped 56, yarn 50, pose 39, sets 26, marionette 17, cast 9, props 5, save 8, bake 143. Every
bake now spends 5-9 s fingerprinting the scene's 624 objects and 0.5 s writing the record (170 MB).

**Landed: the other members' walks kept** (`mkmmd/blender/build/walkmemo.py`, docs/design.md: Building). In a member
build the stages run as a whole build runs them, but every frame walk (the sim's sampling per armature and object,
perform's pass per member, each yarn's ends) whose hash (its frames and reads, mk's code, the fingerprints of all it
evaluates) the last build kept is taken instead of walked. The video's candidate 8 change (`[sim.reisen]`: props and
fingers off, her colliders written out) on the bench, beside a `--force` build of the same mk.toml (load 6-15; the bake
byte for byte the forced one's, `runs/r9_vs_r10.txt`):

| stage s | sets | cast | pose | perform | sim | stepped | marionette | yarn | bake | wall | CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r10 `--force` | 34.5 | 7.1 | 28.6 | 44.0 | 105.6 | 44.2 | 15.3 | 35.5 | 219.2 | 546.8 | 1419 |
| r9 member build | 27.1 | 8.6 | 33.9 | 21.8 | 276.4 | 44.0 | 14.1 | 11.9 | 137.0 | 592.2 | 1104 |

71 of 82 walks taken, 11 walked; the keys cost 9 s a build, the kept walks 204 MB. r9's sim is reisen's own new
solve (her colliders changed: no cache entry; r10 took it from the cache r9 left), which is what her change costs.
Still run whole on every member build: stepped (44 s: per-curve holds), pose (30), sets (27), marionette (14), and in
the bake the glTF export (30), the capture and the self-check. Next by that measure: stepped's holds kept per curve by
a hash of the curve's keys and windows; the export patched per node; then the checkpoint after cast (sets, props,
cast: 40 s).

### The replay: a work order (2026-12-02)

What each stage leaves for one member `m` (its root, armature `m.arm`, meshes, and `ctx.cast[m]`), so what a replay
must put back before running the member's stages again, and who reads it after:

| stage | leaves on the member | read after by |
|---|---|---|
| cast | the model appended (root, armature, meshes, materials; the cast cache's .blend), placed | everything |
| pose (`[pose.<m>]`, `[[move.<m>]]` through moves.apply, which rewrites the pose and perform tables) | keys on the armature's bones (`key_bone_quats`, `_arm`, `_locs`), the hands' goal empties `<m>_hand.L/R`, `_elbow`, `_wrist`, `_twist`, `_sight` with their keys, the IK / copy / limit / locked-track constraints on the arm bones, worn props parented and keyed (wear.py), `m.seat`, `m.base`; its grip solves (cached by their inputs) | perform (the base pose, seat, goals), shots (targets on her bones, a camera's follow), sim (the hair samples the posed bones), stepped, marionette, yarn (its ends on hands), the bake |
| motion (`[[motion.<m>]]`) | NLA strips on the armature | perform, stepped (the strip's clock), the bake |
| perform (`[perform.<m>]`, `[[stepped]]`, `[pose.<m>]`) | more keys on the same bones and goals, shape-key (morph) keys, prop keys | shots, sim, stepped, the bake |
| sim (`[[sim]]`, `[[colliders]]`, `[[cast]]`) | keys on the hair chain bones (from the solve), strap point caches (`mk_strap_points`, modifiers), cords | stepped, the bake; another member's sim when its colliders are within reach |
| stepped (`[[stepped]]`) | **every** fcurve under the member's root rewritten in place to held steps (hold_all), the motion strips' clocks keyed, straps' cache clocks | marionette, yarn, the bake |
| marionette | keys on its strings' and controller's objects, the member's bones | the bake |
| yarn | yarn curve objects and their keys, between two members' hands | the bake |

Stepped is the one that destroys what it reads: a replay of a member whose stepped window or anything before it
changed needs the member's curves as they were before stepped. So the full build keeps, per member, its actions as
they stand before stepped (a copy of each action in the saved scene, or in a side .blend), and a replay starts from
those: remove the member's goal empties and constraints and its yarn, restore its actions to the pre-pose state (the
cast stage leaves no keys: clear them) or to the pre-stepped copy, then run moves/pose/perform/sim/stepped/marionette for
it alone with `ctx.cast` holding only it (each stage's loop already goes member by member), the other members' state
as saved. The shared stages in between (shots, lights, text, keys) run again only where the rules of dependence
(above) send them: a camera reading the member is made again from samples read on the replayed scene, not from the
kept ones.

The cheapest partial wins short of the replay, in order of value:
1. The bake's frame walk with the untouched members left out (SCOPE.only, as the camera path does). Measured on the
   bench's saved scene (`FastBuild6`'s `scripts/cast_walk.py`, 400 frames mid-clip, load 14-17): a frame change with
   everything 20-27 ms, with no member (the sets, props, cameras: 4.4 ms), with one member (Reisen, 54 objects) and
   the rest 5.4 ms. The 13 members are four fifths of the walk: for one member's change the bake's walk would go from
   55-74 s (2,741 frames) to about 15 s.
2. The bake's rows of the members nothing touched kept from the last bake (their bones, morphs, by-frame meshes and
   lit tracks are byte ranges of bake.bin and lit.bin at offsets bake.json records); only the replayed member's
   rows and the cameras' clip ranges written (as `bake.recamera` writes a camera's rows into a reflinked copy).
3. A checkpoint of the scene saved after the last stage no member table reaches (scene, sets, props, vehicles, cast:
   on candidate 5's machine sets alone was 97 s), so a member's change starts a whole-stage rerun from there; on
   its own this saves only those stages, 30-100 s of a 525-1561 s build.

### The frame walks, counted (2026-12-02)

A whole `--force` build of the bench under cProfile (`FastBuild6`'s `runs/build.prof`, 688 s wall, load 8-16; a
frame change is Blender's C call, counted inside its caller): the bake's walk 70.8 s (2,743 frame changes, 26 ms
each); the sim's sampling 60.3 s in 3 walks (`sample_sources`: one per level of chains; a level reads the keys the one
before wrote, so they cannot be one); the yarn stage 47.2 s in 6 walks (`build_one`: one per yarn, ~2,260 frames each);
perform 36.0 s in 13 walks (`_sample_pass`: one per member, each after the member's own turn, walk and marionette
cross are keyed, and `marionette.prepare` reads the scene too); stepped 45 s with no walk (`_held`, 66,000 curves
held in Python); setting up `scope.only` 13.2 s over 52 calls; the guitars' `delaunay` (sets) 24.9 s.

- **Tried and not kept: the yarns' six walks folded into one** (every yarn's objects prepared, all sampled in one walk
  with the union of what they read evaluated; a yarn that reads another yarn's objects kept its own walk). The bake of
  a whole build with it was the bytes of one without, and the stage took 27.1 s at load 13-18 against 27.7-30.4 s at
  load 7-20 before: within the noise. A walk's frame costs what it evaluates (the members its reads hang on, ~1.5 ms
  a member a frame), so six walks over one member each cost about one walk over the six: folding walks gains little
  where each is already scoped (yarn, perform, the sim's levels). The lever is what a frame evaluates, not how often
  the frames are walked.
- Next, by measured cost: the bake's walk with only the changed member evaluated (one member's change, above);
  stepped's `_held` in compiled code (per-key Python over 66,000 curves, 45 s of the stage); the guitars' `delaunay`
  (25 s under the profiler, every build makes the same mesh) cached by its points; the glTF export (23 s) kept whole
  when no node and no mesh changed.

### The sim's solves on the card, a run a level (2026-12-02)

`[sim.<cast>] engine = "auto"` (every table without the key) now solves on the card where `mkr-solve` is built, and the
build hands every solve of a level to one run of it (one process: `python -m mkmmd.solvers.strands_gpu IN OUT IN OUT
...`) instead of a process a solve, each of which waited for the GPU lock in turn (docs/design.md: Sim, `engine`). The
bench copy of Stars Calling (2741 frames, 17 solves: 11 trunks at level 0, 6 branches at level 1), whole builds (their
other stages differ: c3 was cold); a level is timed from its first solve's launch to its last `solved in`:

| seconds | strands L0 | strands L1 | sim stage | build |
|---|---|---|---|---|
| numba, side by side on 12 cores (c3) | 510 | 21 | 825 | 1478 |
| the card, a process a solve (every table `"gpu"`, fastc13) | 299 | 47 | 571 | 985 |
| the card, a run a level (no `engine` key, GpuDefault's b1) | 71 | 14 | 295 | 702 |

The level-0 run is 59 s of the card and ~10 s of Python around it (the 11 setups, then their finishes on 8 threads).
Of b1's 295 s of sim the strands' solves are now 85; the two cords' solves (`mkmmd.solvers.cable`, on the CPU after the
strands, 138 s as in fastc13) and the sampling and keying (~72 s) are the rest.

### The cords on the card (2026-12-02)

The worn props' cords are stepped by `mkr-solve` where it is built (`mkmmd.solvers.cable_gpu`, docs/design.md: Sim):
every cord of the build in one run, a workgroup a cord, a dispatch covering thousands of substeps (the bench's two
cords: 25,768 substeps each, 21 submissions). The same bench, cold builds of fresh copies (Cords1's b0 and b2, load 2-7
with the test suite beside them):

| seconds | cords (launch to last `solved in`) | sim stage | build |
|---|---|---|---|
| numpy, two processes side by side (b0; b1: 138, 295, 702) | 145 | 310 | 763 |
| the card, one run (b2) | 3.6 | 176 | 597 |

The run is ~3 s of the card and ~0.6 s of Python around it. The card works in 64-bit floats as numpy does (they agree to
0.002 mm on every frame, where a 1e-7 m nudge of the plug parts numpy from itself by up to 0.55 m), and this card runs
them at 1/32 of its 32-bit rate: the 16 constraint rounds of a substep are ~1.8 s of the 3, the taut pass's walk down the
cord (one thread) most of the rest. On the bench the cords wait for the hair (their bodies ride the simulated skirt's
bones), so they now solve while the straps are sampled; a cord that reads nothing the hair keys starts before the hair.

### The straps on the card (2026-12-02)

The worn props' straps are stepped by `mkr-solve` where it is built (`mkmmd.solvers.strap_gpu`, docs/design.md: Playing
a worn guitar): every strap of the build in one run, a workgroup a strap, a dispatch covering thousands of substeps (the
bench's six straps: 96 points, 58 of them free, 25,288 substeps each, 10 submissions). The same bench copy with its
straps' cache removed (Straps1's b0, cold, and b2, `--force` with the card's caches moved aside: the hair, the cords
and the straps all solve in both; load 2-7 with the test suite beside them):

| seconds | straps (launch to last `solved in`) | sim stage | build |
|---|---|---|---|
| numpy, six processes side by side (b0) | 47.4 | 209 | 663 |
| the card, one run (b2; b1: 2.5) | 2.0 | 169 | 564 |

The run is ~0.94 s of the card and ~1 s of Python and process start around it (reading the six inputs, planning,
the facings and the reports over every frame). The card keeps the points in 64-bit floats: three of the bench's sets
stand 100 to 430 m from the origin, where a 32-bit float resolves 30 um and a substep's fall is 43 um (numpy's model
stepped in 32-bit floats strays 10 mm from its 64-bit self there, 0.08 mm near the origin). The length rounds' shares
are worked in 32-bit floats from the 64-bit lengths, as for the cords. The card's points lie within 1e-9 m of numpy's on
every frame, where a 1e-7 m nudge of the prop parts numpy from itself by up to 6e-6 m; the reports are equal.
A strap that solves again also writes its point cache again (`band_mesh` frame by frame in Blender's Python): ~5 s a
strap, 30 s for the six in b1, now the larger part of a changed strap's cost.
