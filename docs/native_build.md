# The crates and the build

Everything is in the workspace `mkr/`: one program, `mk` (`mkr/mk`), and the crates it is made of ([Layers](design.md#layers)). This
page is for changing them; what a project can ask for is in [design.md](design.md).

```sh
cd mkr
cargo test --release --workspace        # everything; GPU tests skip without a card: put `mk gpu run --` before it
cargo test --release -p mk-build        # one crate
cargo install --path mk                 # the new mk on your PATH
```

## The scene

`mk-scene` holds a scene as records (objects, meshes, bones, materials, lights, cameras, actions) and `mkr-rig` evaluates it on a
frame: parents, constraints, IK, drivers, keys and strips, shape keys, armatures, curves. A stage reads and writes it through
`ctx.sc`:

- handles are data (`Object`, `MaterialId`), verbs compute: `sc.sample` for a walk over frames, `sc.key`, `sc.place`,
  `sc.drive`, `sc.edit`. A walk over frames is one `sample` over all of them, never a frame at a time;
- an object is evaluated when something reads it, with what it depends on and nothing else;
- stored transforms are 32-bit, sums that feed a choice or a stored value are 64-bit (`mk_base::exact`, `mk_base::xf`): one last bit
  lost changes the build and misses the solvers' caches.

`build/<name>.scene/` is the saved scene: `scene.json` (the records) and one file an array beside it, little-endian. Positions
are metres, Z up, quaternions `w x y z`.

## The stages

`mk-run` runs them in order ([Stages](design.md#stages)) over one `mk_ctx::Ctx`. A stage is a function of the context that returns its
report. What holds for each:

- the keys it reads are its list of keys (`mk-build/src/tables.rs` for the tables of cast members, a `KEYS` beside each other
  reader): a new key goes there, and any other is refused;
- a file it reads goes through `mk_base::reads`, or a change to it leaves the last build standing;
- it draws no random number but from a seed of the project's, reads no clock and iterates no hash map into the scene;
- a solve is cached by a hash of its inputs and of the solver (`mk_base::code!` over its source files), so a change to a solver solves
  anew and a change to anything else does not.

Sets, props and models are made as parts (`mk-kit`: meshes, materials, a card) on every core beside the first stages and merged
where their stage stands.

## The bake and the renderer

`mk-bake` turns the finished scene into what the renderer takes, in memory, and writes it beside the scene
([The bake](design.md#the-bake)). `mkr` draws it, `mkr-post` makes the effects and the grade, `mk-film` runs both and the encoder on
one device ([Rendering](design.md#rendering), [Post](design.md#post)). An `[[fx]]` kind is a planner in `mk-film/src/fx/` (its keys, its
numbers on a frame) and a drawer in `mkr-post/src/fx/` with its shader. A new effect of one project is a formula file, not a new kind
([Formulas](design.md#formulas-an-effect-of-your-own-as-a-file)).

## Proving a change

Build a project before and after and compare; a build is the same to the last bit, so every difference is the change's:

```sh
mk build --project P --out build/before.blend
mk build --project P --out build/after.blend                      # with the new mk
cd mkr
cargo run --release -p mkr-rig --example scene -- diff P/build/before.scene P/build/after.scene --tol 1e-5
cargo run --release -p mk-tools --example tools -- bakediff P/build/before.bake P/build/after.bake
```

Then look: `mk round` draws what changed and shows before and after ([The round](design.md#the-round)).
