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
- Run `uv run --with pytest pytest -q` (or `pytest -q` in the tool env) before pushing.
