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
   the shots stage read (the stamp notes which stage read each table). Next: one cast member's change (a pose, a
   perform or a sim key): the stamp notes which stage read which member's entries, a checkpoint of the scene after the
   stages before the first that reads them, that member's stages run again on it, its solve, its rows of the bake; the
   lit meshes' capture, the glTF export and the self-check kept per mesh (its data, skin, shape keys and fit frames)
   when the mesh did not change; the rules of what one member's change reaches written and checked (a collider within
   the solver's reach, a gaze target, a grip on a prop another holds, a thread or yarn between two, a camera following
   a bone), a full build where a rule cannot tell.
7. **Bake and render together.** mkr draws the frames the bake has written, as `mk post --follow` finishes the video
   while the render draws. Worth it once the bake is the slowest part of a run. Status: later.
8. **No Blender in the build for MMD models.** The rig, the physics and the shape keys evaluated in Rust from the PMX and
   VMD files, with parity tests against Blender's evaluation as mkr has against its frames. The largest gain and the
   largest job. Status: later.
