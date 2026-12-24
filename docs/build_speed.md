# Where the time goes

Measured on 12 threads and an RX 7700 XT, machine busy with other work unless it says otherwise.

| What | Time |
|---|---|
| `mk --version` | 3 ms |
| `mk build`, nothing changed | 23 to 110 ms |
| `mk build` from nothing: one room, one figure, a minute at 60 frames a second | 28 s: sim 11.0, bake 9.7, props 3.4, pose 1.1 |
| the same for five other films | 17 to 84 s |
| `mk q` | 0.4 s, most of it reading the scene |
| 118 checks | 13 s |
| `mk render --preset draft --post`, 3585 frames | 81 s |
| a frame at `final`, 1920 x 1080 | 50 ms for a scene of 79 materials, 260 to 280 ms with ray tracing and many lights |
| `mk model build`, nine parts | 20 s, 1.4 s from the cache |

What makes a build slow, in the order it is worth looking at:

- **Secondary motion.** The solves of a cast grow with frames, chains and bodies. `mk build --skip sim` leaves them out while you
  pose. A solve is kept until something it reads changes: a figure moved by a millimetre is solved anew.
- **Cloth** (`[cloth.<cast>]`): `--skip cloth` while you light and frame.
- **Meshes that change on every frame** (long ribbons, straps, cloth) are written into the bake whole.
- **A prop's file.** `mk shape FILE` says how long it took. Loops over single numbers are slow, arrays are fast.

`mk build` prints the seconds of every stage in its report. A change to a camera or a look alone does not run the stages again
([Building](design.md#building)).
