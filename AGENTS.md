# Notes for agents working on or with mk-mmd

- Read [docs/design.md](docs/design.md) first: layers, the Blender bridge, conventions, the data contracts and every `mk.toml` key.
  [docs/AGENTS.md](docs/AGENTS.md) is the playbook for making a video, [docs/modelling.md](docs/modelling.md) the rules for modelling props,
  [docs/model_base.md](docs/model_base.md) how to make a character from a model base (`mk model new`),
  [docs/look_paper_dawn.md](docs/look_paper_dawn.md) the rules of the paper-dawn look (a video in it starts there; its
  settings are `mkmmd/looks/paper-dawn.toml`, a character's own colours are not the library's).
- `mkmmd/core` and `mkmmd/blender` run inside Blender 4.2 (Python 3.11, numpy 1.24): no 3.12-only syntax, no
  numpy-2-only API, no scipy there. scipy and numba belong in `mkmmd/solvers`.
- Hardware-facing work is native, never Python: everything that touches the GPU, pixels, image or video files, decoding,
  encoding or a per-frame loop lives in the Rust crates under `mkr/`. Python reads the config, plans, writes one plan and
  starts one native process that does the whole job and reports. Heavy computing (a solver's inner loop, per-frame or
  per-vertex work over a whole clip) does not live in Python either. Nobody writes a rendering engine in Python.
- No model, prop or project names in library code; use semantic bone names and prop cards. Characters live as spec files in
  `mkmmd/model/bases/` (the girl base and the rin example) and in projects.
- Lyric text lives in a project's local files (lyrics, timelines, mk.toml): the tools may read, align and render it, and it
  may show in logs and work notes. Keep it out of the repository (code, tests, docs examples, commit messages): refer to
  words there by `(line, word)`.
- Never commit models, motions, audio, lyrics, reference clips or renders (`.gitignore` enforces most of it). The committed
  meshes are the girl base's CC0 hand and body, `mkmmd/model/bases/girl/hand.npz` and `body.npz` (their `make_hand.py` and
  `make_body.py` rebuild them).
- One GPU job at a time. mk's own GPU work (mk render, mk post, Blender render jobs, mkr, mkr-post) takes the GPU lock;
  run anything else that touches the GPU (a Blender script of your own, GPU tests, a scratch build of mkr) as
  `mk gpu run -- CMD`, and check `mk gpu status` before a big job. Several jobs at once fill the card and spill into RAM.
- Keep test outputs on disk (a work folder of your own), not in `/tmp` or `/dev/shm`: both are RAM here. Delete your big
  scratch when you are done with it.
- The build runs on two backends ([docs/native_build.md](docs/native_build.md)): Blender's, the reference, and the
  native one (`mk build --native`: the stages in mk's process on a scene file, `mkr/mkr-rig` evaluating it, no Blender).
  - Stage code (`mkmmd/blender/build/`, its helpers, `ops_core.py`, `ops_sample.py`) is written against `mkmmd/scn`'s
    verbs through `ctx.sc`, never `bpy`, `bmesh` or `mathutils` (`from mkmmd.scn import xf` for vectors and matrices).
    Handles are data, verbs compute: a walk over frames is one `sc.sample`, then numpy over the arrays; keys go through
    `sc.key`; sets, props, models, motions and type through `sc.part`. Blender tooling lives in the group's
    `mkmmd/blender/scn_ext_<group>.py`, with a native twin in `mkmmd/native/scn_ext_<group>.py` for what computes.
  - Float32 arithmetic that mathutils did is done with `xf` (`xf.matvec`, `xf.matmul`, ...), never float64 numpy;
    a float64 product that feeds a stored value or a choice goes through `mkmmd.core.exact`. One last bit lost
    changes the build's bytes and misses the solvers' caches.
  - What the native side cannot do for a project is declared in the stage module's `native_refuses(ctx)` (the bake's
    in `mkmmd/native/bake.py`), from the tables alone, as one sentence; never a silent fallback or guess.
  - Proving a stage change: through Blender's backend every stage's scene file and the bake stay byte for byte
    (`MK_STAGE_DUMPS=DIR mk build`, then `mkr-rig diff` per stage and `python -m mkmmd.bakediff OLD.bake NEW.bake`);
    natively the stage alone from Blender's scene before it (`python -m mkmmd.native.build PROJECT SCENE OUT --stage
    NAME`) within 1e-5 of Blender's by `mkr-rig diff --tol 1e-5`, every difference left proven to a named cause (bones
    under IK, the chaotic hair solve). Rust in `mkr/mkr-rig` follows docs/native_build.md's rules: Blender's behaviour
    is learned from its numbers, as recorded cases, never from its source.
- `mk check` and `mk q` read the scene the last build left: after a native build its scene file
  (`build/<name>.scene/`), answered in this process with no Blender in seconds (`mk serve` is not needed); after a
  Blender build the .blend. `mk check SCENE` / `mk q SCENE EXPR` name either explicitly.
- Run `uv run --with pytest pytest -q` (or `pytest -q` in the tool env) before pushing.
