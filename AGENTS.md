# Notes for agents working on or with mk-mmd

- Read [docs/design.md](docs/design.md) first: layers, conventions, the data contracts and every `mk.toml` key.
  [docs/AGENTS.md](docs/AGENTS.md) is the playbook for making a video, [docs/modelling.md](docs/modelling.md) the rules for modelling props,
  [docs/model_base.md](docs/model_base.md) how to make a character from a model base (`mk model new`),
  [docs/look_paper_dawn.md](docs/look_paper_dawn.md) the rules of the paper-dawn look (a video in it starts there; its
  settings are `mkr/mk-base/looks/paper-dawn.toml`, a character's own colours are not the library's).
- Everything is Rust, in the workspace `mkr/`; the one program is `mk` (`mkr/mk`), and the crates' borders are in
  [docs/native_build.md](docs/native_build.md). No second language and no second program: what mk starts is ffmpeg, espeak-ng,
  the player and the browser.
- Props, sets and the parts of characters are shape files: `mkr/mk-shape/library/*.shape` and `mkr/mk-model-make/parts/*.shape`,
  taken into the program when it is built. A project's own lie in its `shapes/` (`card = "shapes/NAME.shape"`) and need no
  build. A new prop is a shape file, not a Rust function; a loop too slow for the language becomes a word of it
  (`mkr/mk-shape/src/host`).
- No model, prop or project names in library code; use semantic bone names and prop cards. Characters live as spec files in
  `mkr/mk-model-core/bases/` (the girl base and the rin example) and in projects.
- Lyric text lives in a project's local files (lyrics, timelines, mk.toml): the tools may read, align and render it, and it
  may show in logs and work notes. Keep it out of the repository (code, tests, docs examples, commit messages): refer to
  words there by `(line, word)`.
- Never commit models, motions, audio, lyrics, reference clips or renders (`.gitignore` enforces most of it). The committed
  meshes are the girl base's CC0 hand and body, `mkr/mk-model-core/bases/girl/hand.npz` and `body.npz`.
- One GPU job at a time. mk's own GPU work (mk render, mk post, mk look) takes the GPU lock; run anything else that touches the
  GPU (GPU tests, a scratch build of the renderer) as `mk gpu run -- CMD`, and check `mk gpu status` before a big job. Several
  jobs at once fill the card and spill into RAM.
- Keep test outputs on disk (a work folder of your own), not in `/tmp` or `/dev/shm`: both are RAM here. Delete your big
  scratch when you are done with it.
- A key a stage reads is in that stage's list of keys, and a key in no list is refused with the ones there are: a typo is
  never read past. What mk cannot do for a project is refused in one sentence that says what to change; never a silent
  fallback or guess.
- A build is the same to the last bit every time: no clock, no hash order, no sum whose order the threads choose. Cached
  solves hang on it. Every file a stage reads goes through `mk_base::reads`, or a change to it is not seen.
- Proving a change to a stage: build a project before and after (`mk build --out build/before.blend`, then `after`), then
  `cargo run --release -p mkr-rig --example scene -- diff build/before.scene build/after.scene` and
  `cargo run --release -p mk-tools --example tools -- bakediff build/before.bake build/after.bake`: what moved has a cause you
  can name.
- Run `cargo test --release --workspace` in `mkr/` before pushing.
