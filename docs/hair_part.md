# The hair part (`mkmmd/model/parts/hair*.py`)

One part, `hair`, built by `mk model build` after the body and head (`needs = ["body", "head"]`). It makes the head hair in one of two
hairdos (`[hair] style`): `clumps` (default; a scalp cap, bangs, side locks and back hair as a few big clumps, what the bases wear) or
`locks` (groups of locks combed over the head from guides: [the lock hairdo](#the-lock-hairdo-hair-style--locks)); then twin braids with
bows and tufts, black cat ears and two cat tails, with their bones, dynamic chains, rigid bodies and joints. Everything is bpy-free (numpy
only) and driven by `[hair]` in `hair.toml` ([Characters in design.md](design.md#characters-mk-model) has the spec and the builder
framework).

| Module | What |
|---|---|
| `hair.py` | the builder: `HeadFit` from the head part's info, palette from `[colors.hair]`, head hair, then the slices below, merged into one `Part` (materials de-duplicated, display frames 髪 三つ編 猫耳 尻尾) |
| `hair_fit.py` | `Skull` (radial skin surface about the head centre, ray-cast from the head part's closed `info["skin"]` shell), `HeadFit` (hairline, lower cap boundary `cap_phi(theta)`, eyes, ears, cat-ear anchors), `Volume` (how far the hair stands off the skin) |
| `hair_geo.py` | swept clumps (`sweep`: lens-shaped closed shells with pointed / round / blunt tips; `place` lays a clump's rings on a surface), polylines, `MeshAccum`, `strip_normals`, `split_shell` and `shell_normals` (a thin shell whose two sides are shaded apart), `Piece` |
| `hair_rig.py` | `Rig.chain`: connected bones, one dynamic capsule per bone, joints, collision groups; `Chain.weights` (smooth partition of unity along a chain) |
| `hair_tex.py` | hair atlas (height gradient + fibre tiles), warm toon ramp, additive sphere ring, palette |
| `hair_head.py` | the clump hairdo: scalp cap, crown clumps, bangs (two staggered layers + long strands), side locks, back hair; `HeadHair`, what both hairdos share (the hull, the cap, chains, the shading proxy) |
| `hair_locks.py` | the lock hairdo: partings, guides, the surface a group lies in, widths, free ends, chains (`LockHair`) |
| `hair_paint.py` | the lock hairdo's texture: an atlas with a cell per lock (`Atlas`, `Cell`), painted by where each point is on the head (`paint_lock`), the sheen as one band (`Sheen`) |
| `hair_clear.py` | `Surround`: the body's skin and the garments built before the hair as one field falling locks slide over and keep off |
| `hair_braids*.py` | braids: three-strand weave, bows (band, knot, wings, notched tails), tuft, gather clumps |
| `ears.py`, `tails.py`, `cat_*.py` | cat ears (twitch bone + chain) and tails |

Conventions: model space metres, Z up, the character faces -Y, her left is +X; `theta` = azimuth from the front towards +X, `phi` = polar
angle from +Z. Hair surfaces are the skin plus `fit.vol(theta, phi)` (about 28 mm at the crown, 34 mm at the temples, 27 mm at the back) plus a
layer delta: cap -14 mm, crown clumps -7 mm, main clumps 0, front clumps +4..6 mm. Head-hair vertices take the texture's v from their height, so
one ring of highlight crosses every clump. mmd_tools indexes the toon texture by the view-space normal (top row lit, bottom row shaded) and adds
the sphere map, so `hair_tex.toon_ramp` and `hair_tex.sphere_ring` follow that.

## Look

Head hair is a few big rounded clumps (elliptical cross-section, 7 vertices across; `[hair.*] thick`, `bulge`, `k_outer`) in layers: outer
clumps over inner ones that take the darker texture tiles (`hair_tex.clump_u(dark=True)`). The crown clumps swirl out of a soft whorl
(`[hair.crown] swirl`) in two layers (the inner one half a pitch aside, `inner_delta`) and rise by `[hair.volume] lift` (a bump about `lift_deg`
from the crown, stronger at the back, `lift_back`); crown, side and back clumps vary in width (up to 1.25x), outward offset (a few mm) and
length, so the outline is slightly irregular.

- **Fringe**: `[hair.bangs] count` (11) separate pointed wedges (width 28 mm, 16-26 mm tapers, tips within +-`var` = 5 mm of one cut line, a little
  overlap) over a darker back layer of count - 1 clumps half a pitch aside, plus three thin loose strands (`strands`) in front. It sits at
  `[hair.bangs] above_eye` (0.027) over the lids. Its shadow on the forehead is two cel-shading steps (`hair_shadow` mesh, materials 髪影淡 and 髪影):
  strips 0.6 mm above the skin shaped like the fringe with rounded teeth (`[hair.bangs.shadow] tooth, valley, round, step, tint, tint2`), drawn with
  the head part's own skin material (same texture, toon, UVs and custom normals, darker and warmer, opaque) and bound to the `face` mesh so it carries
  its morph offsets (`HeadFit.on_face`, `face_morphs`, `face_normals`).
- **Back hair and nape**: `[hair.back]` (`hair_head.DEFAULTS`): `end_above_chin` (0) is where the locks end, metres above the chin's height (0: about the
  collar; negative lengthens them, -0.13 reaches the shoulder blades); `count` (8) darker inner clumps hang 2 cm lower under `count - 1` outer ones; `delta`
  (0) moves the hanging part out from the hair volume: a longer fall needs it (about 0.06 to 0.08 for -0.13), or the locks tuck into the back and the
  build warns that their chains are inside the body's colliders; `width` (0.076), `thick` (0.018), `sway` (0.008, the soft S-curve, also `[hair.side] sway`)
  and `turns` (1.5, its half waves: 3 makes long hair wavy). The nape edge is a smooth layered wave ending in moderately pointed locks.
  Long hair (to the middle of the back, `end_above_chin` -0.25): `spread` (74 degrees each side of the back) set to about 96 takes the locks round to
  behind the ears; `behind` (0) combs the side-most ones back while they are on the head, `lean` (0) bends them back as they fall, by |sin| of
  their azimuth, so they pass behind the shoulders instead of lying over them; `tuck` (0.25) pulls the falling locks in towards the back
  (0.10 lets long hair lie on a sweater). The locks keep `BODY_GAP` off the body's skin and off every garment part built before the hair (lifted
  out along the garment's outward normal, so a lock never tucks in under a band's rolled edge), and the
  texture's root-to-tip gradient spans down to the lowest end. `[hair.ahoge] enabled` adds one springy lock standing out of the crown (`at`
  azimuth and polar angle, `toward`, `height`, `reach`, `curl`) on a chain of its own (`アホ毛1..`).
- **A lock in front of the shoulder**: `[hair.side.front] sides` (`["L"]`, `["R"]` or both; none by default) adds a long lock falling from beside
  the face down in front of that shoulder onto the chest (`at` 62 degrees round the head, its end `end_above_chin` -0.22, `x` 0.105 out and
  `forward` 0.10 in front, `width`, `thick`, `sway`, `turns`), kept off the body and the garments like the back hair, on a chain of its own
  (`横髪左2_..` / `横髪右2_..`, `bones` 5).
- **Strand lines**: `[hair.lines] count` (0) draws that many thin dark lines on every clump tile of the atlas, each from its own height down to the
  tips, `strength` (0.5) the darkest (a drawing's strand lines; `hair_tex.strand_lines`, from a random stream of their own, so the rest of the
  atlas is unchanged).
- **Side bow** (part `hair_bow`, listed after the hair): a knot and two loops on the hair's outer surface at `[hair_bow] at` (azimuth and polar
  angle from the head's centre) and two long V-cut tails on chains (`リボン横A1..`, `リボン横B1..`, kind ribbon) that hang outside the hair's
  outline and off the body and garments; `[colors.hair_bow] ribbon`. Its size: `span` (the loops' reach), `loop_h`, `puff`, `knot`, `roll`
  (degrees the bow turns about its face: -60 stands one loop up, one down), `curl` (negative: the loops rise off the hair); the tails'
  `tails.length width notch`, and `tails.turn` (0; degrees each tail's face turns about the vertical toward her front, so a tail on the
  side of her head shows its width from the front instead of its edge).
  `loops = "ring"` makes the loops open rings of ribbon you see through (`ring = {width, thick, face, up, down, tilt, pinch, ratio}`):
  one stands up and out of the knot (`up` degrees from straight up toward out of her head), one hangs out and down (`down` from
  straight down), `span` long and `loop_h` either side of their middles (the lower `ratio` of that), in a plane turned `face`
  degrees from facing her front toward facing out of her side, the ribbon `width` wide with its width `tilt` degrees (80: nearly
  flat, as a washer, its flat side to the front) from the ring's axis toward its middle; they lie over the hair, never in it. A
  ring is a flat band (`band_block`): its front, back and edges share no vertex, so it is shaded flat as a ribbon is, not round as
  a strap or a bent wire; `tails.flat = true` makes the tails such bands too (their V cut kept). With `tails.leave` (degrees below
  level; none: they fall straight down, `splay` apart) the tails stream: they leave the knot that steeply, `tails.part` degrees
  apart round the vertical, heading `tails.aim` degrees from straight out of her head toward her front, and bend down to
  `tails.settle` degrees below level at their ends, a soft curve away from her head and hair (with `sway` an S); that is their
  rest on their chains.
- **Shading**: the normals of every clump (and of the scalp cap) are blended 88 % (78 % at a clump's edges, so a clump has no rim of its own) towards a
  smooth head-shaped proxy (`hair_head.shade_proxy`: the normal of a vertical axis through the head, `[hair] shade z_hi z_lo`), which gives one terminator
  across the head under mmd_tools' view-normal toon and under any light. The toon step is a soft slope (`[hair.toon] edge 0.52, soft 0.20`) into
  `[colors.hair] toon_shadow_multiplier`.
- **Atlas**: soft gradients only: a dark-ish root to the base to a lighter tip over the whole height, inner tiles x 0.90 / 0.88 and the cap x 0.80 of the
  outer tone, clump edges 16 % darker with a smooth falloff, no strand lines. The crown highlight ("angel ring") is baked into the atlas
  (`hair_tex.make_atlas(..., ring_f, ring_w)`, `hair_tex.sheen_alpha`; `[hair.ring] enabled, drop, width`): one wide feathered band with a slightly
  brighter soft core per outer clump tile, wavy and interrupted at clump edges, faint on the inner tiles, none on the cap or lower than 5 cm under the top.
  Its colours are `[colors.hair] ring` and `ring_core`; by default they follow the family: Rin's light pink-coral sheen turned to the hue of the
  family's `highlight` (`highlight_core`) and scaled by its saturation and value, so chestnut hair gets a dusty rose-beige sheen and dark blue a steel
  blue one (`hair_tex.follow`); `[hair.ring] enabled = false` bakes none.
  The braids keep `hair_tex.sphere_ring`.
- **Braids and bows**: the hair part is built before the outfit and cannot see the dress, so `[hair.braids] clearance` (the gap kept to what the outfit will
  be, 0.008 by default) is a spec number: raise it (0.020) for a garment that stands 8-18 mm off the skin around the chest where the braids hang, and re-measure
  when the dress changes (`tests/test_model_hair_real.py::test_braids_hang_clear_of_the_blouse`). Bow tails are branches (`リボン*`).
- **Tails**: `[hair.tails] radius_tip` 6 mm, a soft S-curve (`path`), `spikes` small pointed clumps fanning from the last 5 cm; they rest low (`path.elev`): their apex
  stays below the shoulder line, so they do not frame the face from the front. They anchor on the body's `tail_root.L/R` and `tail_normal` as published (the first
  free bone starts 5 cm behind the root on 下半身; the first 2-4 cm of the tube are buried in the back and hidden by the dress).

## The lock hairdo (`[hair] style = "locks"`)

A hairdo written down the way it is combed (`hair_locks.py`). `[hair.partings]` names lines on the scalp (`part = [[theta, phi], ...]`, a
curve through those points; the head's own `hairline` is always there). `[hair.locks.<name>]` is a group of locks: a few **guides** and
the number of locks laid between them (`count`). A guide is one lock's course:

| Guide key | Meaning |
|---|---|
| `root` | where it is rooted: `[theta, phi]` in degrees, `["hairline", theta]` (on the hairline at theta), or `["part", 0.3]` (0.3 of the way along the parting `part`). Locks between two guides rooted on one line are rooted on it too. `"tail"`, a tie's name: the lock hangs from the tie (below) |
| `to` | where it leaves the head; from the root to here it lies on the head, combed the short way, through `via = [[theta, phi], ...]` if given. `"tail"`, a tie's name: the lock is gathered to the tie and ends in it |
| `length` | metres it falls after that (0: it ends there) |
| `out` | a tail's guide only: `[theta, phi]`, the way it leaves its tie (phi 180 is straight down) |
| a number of the group | `width tuck lean flare stiff thick cup tip_len tip_power free finger swell wavy`: the locks near that guide take it |

How a group lies (the group's keys and their defaults: `hair_locks.GROUP`):

- **One surface.** Where a group's locks lie on the head they lie in one surface (`LockHair.lying`): the hull (`[hair.volume]`) plus
  `lift`, and `layer` steps of 2.5 mm (what lies over what). `lift` is numbers spread from the root to where the lock leaves the head
  (`[-0.012, 0]`: tucked under at the root, the default) or pairs `[[metres from the root, metres off the hull], ...]`, level after the
  last. For a group whose guides are all rooted on one line the metres are measured from that line, at every point of every lock, so
  the locks agree exactly wherever they overlap (no steps, no shadow lines between them) and hair that rises out of a parting
  (`[[0, 0], [0.025, 0.018], [0.09, 0.012]]`) rises as one wave. `swell` (the group's, or a guide's own) scales the lift: a parting
  that rises more at its front than at its back.
- **Roots.** Every root starts 4 mm under the scalp cap and the hair comes out of it over its first 10 mm (`ROOT`), so a row of roots
  shows as one clean line. A lock of a line-rooted group first goes (`LEAVE`, `LockHair.combed`) the way that leads it away from
  the line and toward where it is going, each weighed: across the middle of a parting, leaning toward its goal, and from the
  parting's end straight toward its goal. Two groups rooted on the same parting and combed to either side make the parting.
- **Widths.** Without a `width` of its own a lock is as wide as the room to its neighbours (the nearest points of their paths) times
  `overlap`, all along its way over the head: a fan starts as narrow as its roots are close, and the group is a sheet without holes.
  `rhythm = [1.0, 0.7]` makes wide and narrow locks in turn.
- **Free ends.** Over its last `free` metres a lock parts from the sheet: `finger` of its width, its own thickness (`thick`) and `cup`,
  its point (`tip_len`, `tip_power`), and it is shaded more by its own form (`OWN`). `wave` and `flip` shape the fall (`wave.depth = 0.9`
  a corkscrew), `stiff`, `tuck`, `flare`, `lean` how it hangs. Falling locks slide over the body and the garments built before the hair
  and face as those do under them (`hair_clear.Surround`).
- **Rows under** (`under = {enabled = true}`): a second, darker row half a place aside under the group's own: what shows between its
  locks.
- **Chains** (`chain = {bones, every, radius}`): every `every`-th lock is a chain from where it leaves the head, named by `family`
  (`bangs` 前髪i_k, `side` 横髪左i_k / 横髪右i_k and `braid` 三つ編左i_k / 三つ編右i_k by the side it hangs on, `back` 後髪i_k, `top` and
  `strand` 髪i_k); the locks between ride the nearest. A capsule is as thin as the room to the body's colliders at rest asks.
- **Plaits** (`plait = {enabled = true, pitch, start, ties}`): the group's locks are braids. Each lock's path becomes a three-strand
  plait (`hair_braids`' weave: `LockHair.plait`), woven from where the lock leaves the head (or `start` metres from its root), to a
  band and a tuft of loose locks at its end (`ties`: `"end"`, `"both"` bands its top too, `"none"`; `ribbon` the bands' colour).
  Its crossings are 0.28 of its width apart (`hair_locks.PITCH`; `pitch`, metres, says otherwise): a plait reads as one by its
  crossings being close, further apart it reads as a twist. The plait is the lock's `width` wide and rests its own thickness off
  the body; `hair_braids`' weave keys (`taper`, `strand_wid`, `thick`, `tuft_len` ...) may be given in the table and scale with the
  width. With `[hair.paint] tips` its last `tip_len` metres (the tips' `length` unless given) and its tuft go to the tips' colour.
  The plaits are a mesh of their own (`hair_braid`, materials 三つ編 and 髪リボン).
- **Ties** (`[hair.ties] tail = {at = [theta, phi]}`): hair that is tied back. A group whose guides all go `to = "tail"` is
  **gathered**: its locks lie on the head all their way, run on into the tie and end there (no `length`, no free ends, no points);
  give them `via` points to comb them round the head. A group whose guides are rooted there (`root = "tail"`) is the **tail**: it
  leaves the head at the tie the way `out` points (the guide's, else the tie's `out`; by default out from the head and down in equal
  parts) and falls `length` metres; it has a `width` and no `to`, and with `plait` it is a braid (`ties = "both"` bands it at the
  tie). Two guides with different `out` fan a loose tail's locks. Gathered hair lies close at the back of the head: `[hair.volume]
  nape` (metres) is how far the hull stands off the skin at the hairline behind the ears, and the hull comes in to it over the
  30 degrees above (the ears stay covered; without it the hull keeps its volume down to the neck, as loose hair needs).

  A braided ponytail, low behind her right ear, down to her knees:

  ```toml
  [hair.volume]
  nape = 0.016

  [hair.ties]
  tail = { at = [-128, 102] }

  [hair.locks.gathered]                   # from the part round her head to the tie
  count = 29
  layer = 1
  lift = [[0.0, 0.0], [0.025, 0.018], [0.09, 0.012], [0.17, 0.006]]
  guides = [
      { root = ["part", 0.0], via = [[60, 70], [94, 104], [140, 104], [180, 104]], to = "tail" },   # her left side, the nape
      { root = ["part", 1.0], via = [[150, 58], [178, 86]], to = "tail" },                            # the back
      { root = ["part", 1.0], via = [[-128, 58]], to = "tail" },
      { root = ["part", 0.5], via = [[-72, 46], [-98, 84]], to = "tail" },                            # over the top, her right
  ]

  [hair.locks.braid]
  family = "braid"
  count = 1
  width = 0.085
  guides = [{ root = "tail", length = 0.88 }]
  plait = { enabled = true, ties = "both", ribbon = "#e25ad8", taper = 0.35 }
  chain = { bones = 14, every = 1, radius = 0.030 }
  ```

The texture (`hair_paint.py`) is an atlas with a cell per lock, painted by where each point of the lock is on the head: its colour down
`[hair.paint] ramp` by its height (`[[share of the way down the hair, colour], ...]`, a colour a name of `[colors.hair]`, a mix
`"base:shadow:0.6"` or `"#rrggbb"`), and the crown's sheen as one toothed band round the head (`Sheen`; `[hair.ring]`, `[hair.paint]
sheen sheen_width tooth glow`) of which every lock paints its piece. So locks lying side by side carry one picture. `bands =
[{drop, width, colour, strength, tooth}, ...]` draws more such bands in any colour of the family, `drop` metres below the hair's
top (a toothed band of shade under the sheen, a second sheen: how a cel shades hair). A lock's own marks (shaded edges, a lighter
middle, strand lines, `root` and `tip` shades; `[hair.paint] edge rim form lines line strands`) are drawn only where it hangs
free, and `tips = {colour, length, strength}` turns every lock's last `length` metres to another colour (hair that ends violet,
each lock on its own, whatever its height). `hard` makes the paint crisp like a cel. Strand lines start at random between
`line_from` (`[0.25, 0.75]`: shares of the way down the lock) and show at `line_head` (0.25) of their strength where the lock lies on
the head: `line_from = [0.0, 0.3]` and `line_head = 0.7` draw hair combed from a crown with its lines from the roots along the flow.
`line_width` (0.04: a share of the lock's width, never under 2.6 pixels) draws them wider, to be seen from afar.
`[hair] self_shadow = false` keeps every shadow off the hair (the PMX material's "self shadow" flag; it still casts them): layers
lying millimetres over one another otherwise shadow each other under a soft lamp, a dark smudge where the key light meets the hair
square on, and the inner layers of a full head of hair go dark.

A side parting with a long fringe (on the girl base the hairline is at phi 29 in front and 42 at theta 30):

```toml
[hair]
style = "locks"

[hair.partings]
part = [[30, 41], [44, 31], [64, 24], [100, 18], [150, 13]]

[hair.locks.fringe]                       # rises out of the part, sweeps across her forehead to her right
family = "bangs"
count = 8
layer = 2
lift = [[0.0, 0.0], [0.025, 0.018], [0.09, 0.012], [0.17, 0.006]]
free = 0.05
finger = 0.85
guides = [
    { root = ["part", 0.0], to = [-1, 76], length = 0.04 },
    { root = ["part", 0.27], to = [-60, 84], length = 0.13 },
    { root = ["part", 0.47], to = [-90, 94], length = 0.19, swell = 0.8 },
]
chain = { bones = 3, every = 2, radius = 0.006 }
```

The other side (`root = ["part", ...]` again, `to` on her left), the back (every guide rooted at `["part", 1.0]`, the whorl) and a row
on the hairline under the fringe (`root = ["hairline", theta]`, `layer = 1`) are groups like it.

Hair can be **cut**: `cut` (a height, metres) ends every lock of a group there, level, whether it is still lying on the head (a blunt
fringe) or falling (hair cut straight across below the hips); `tip = "round"` rounds each end off over `tip_len` (its own rings go round
it, `hair_geo.ring_places`, so a short round end is round on any length of lock). A group that hangs as **one heavy mass**
(`mass = {enabled = true, thin}`) keeps its own thickness from where it leaves the head (not paper-flat down to its free ends), thins
to `thin` of it at its ends, is as wide as the room to its neighbours all down its way (no holes), and lies on a **drape**
(`hair_clear.Drape`): the body and the garments built before the hair seen as one smooth surface round a vertical axis through her
neck, the arms left out, folds, frills and seams bridged, receding no faster than a slope going down; each point of the mass moves
straight out from that axis, a whole column at a time, so the mass never slides sideways along a fold or tears on a frill. A group's
`under` row lies `under.lift` closer in the fall too (its upper row rests that much further out). `lean` and `flare` act only until a
falling lock is past her shoulders (they fade out over `SETTLE` down to the shoulder joints); below them it hangs. A lock can be
**tied with a bow** `above` metres over its end (`bow = {enabled, above, span, ribbon, shade, pinch, fan, tails}`): a band round the
lock, a knot, two loops, two short tails (hair_braids_bow's pieces in `BOW_SHAPE`'s proportions of `span`), a material per ribbon colour
(結びリボン1, 2 ...), riding the lock's chain; the lock is gathered to `pinch` at the tie and fans out to `fan` below it. `thick_max`
lets a lock be thicker than 10 mm (a flat oval lock). `[hair] cloth` is the room falling hair leaves over skin that no garment built
before it covers (a hair build without the clothes she wears). `[hair.volume] band = {z, fall, off, ease}` keeps the hull thin
(`off`) above the line a cap is fitted at (z in front, `fall` lower at the back) and full `ease` below it. The sheen can be a **plain
soft band** (`[hair.paint] tooth = 0`: straight, even, fading to nothing `width` off its middle) that comes down by `[hair.ring] fall`
between `turn` degrees round from the front (across a fringe, then round at ear height); `bands` take `fall` and `turn` too. Chains
keep `CLEAR` (5 mm) off the static colliders of every part built before the hair (the body's and the garments'), as far as
`MIN_RADIUS` allows, and the build warns about a chain inside any of them. A `mass` hangs straight under the head: from where a
strand leaves the head down to the shoulder joints' height its distance from the neck's vertical axis never decreases (hair hangs
from the head's widest part onto the shoulders, it does not hug the neck); below the shoulders it lies on the drape.

| Key | Default | Meaning |
|---|---|---|
| `[hair.locks.<g>] tip` | `"point"` | `"round"`: ends rounded off over `tip_len` |
| `[hair.locks.<g>] cut` | none | height (m) every lock of the group ends at, level |
| `[hair.locks.<g>] thick_max` | 0.010 | the thickest a free lock gets (m) |
| `[hair.locks.<g>] mass` | `{enabled = false, thin = 1.0, over = none}` | one heavy mass: own thickness off the head, thinning to `thin` (over its last `over` m), no holes, lies on the drape, its strands shaded by their own form |
| `[hair.locks.<g>] jitter.cut` | 0.0 | metres each lock ends above or below the group's `cut` |
| `[hair.locks.<g>] hug` | none | metres a falling lock is drawn in to off her face, down to her chin |
| `[hair.locks.<g>] bow` | `{enabled = false, above = 0.05, span = 0.055, ribbon = "#d8344a", shade = none, pinch = 0.6, fan = 1.15, tails = 0.024}` | a satin bow tied round each lock |
| `[hair] cloth` | 0.0 | room (m) left over skin no garment built before the hair covers |
| `[hair.volume] band` | `{z = none, fall = 0, off = 0.016, ease = 0.020}` | thin hull above a cap's band line |
| `[hair.ring] fall`, `turn` | 0, `[0, 180]` | the sheen comes down `fall` m between `turn` degrees round |
| `[hair.paint] tooth = 0` | 0.012 | a plain soft sheen band (no teeth, no wander) |
| `[hair.ahoge] enabled` | false | the clump hairdo's springy crown lock (`at toward height reach curl width thick bones radius`), on its chain アホ毛1..N, worn by a lock hairdo too |
| `[hair.ahoge] taper` | 0.35 | the share of the ahoge's length where its point starts: 0.35 a spike, 0.8 a thick lock round its curl that points only at its end |
| `[hair.ahoge] arch` | 1.0 | how far the ahoge bows up and over before its end comes down: 2.5 with a low `height` and a long `reach` is a hooked curl whose end hangs well under its top |
| `[hair] self_shadow` | true | false: the hair receives no shadow (its layers show as painted) |
| `[hair] inner_lit` | false | the lock hairdo: each lock's inner side takes the outer side's normals, so an underside seen through a gap shades as the top does (no dark slits) |
| `[hair] inner_lit_free` | true | with `inner_lit`: false gives the inner side the outer side's normals only where the lock lies on the head (the crown has no dark slits); where it hangs free it keeps its own, so hair that swings up and shows its underside in motion shades as that side faces instead of going dark |
| `[hair] own_form` | 0.6 | the lock hairdo: where a lock hangs free (a `mass` once it leaves the head) its normals are this much less like the head-shaped proxy's than `normal_mix`: with a high `normal_mix` the crown stays calm and 0.85 lets hanging hair shade by its own form (its waves show as bands of shade) |
| `[hair] cast_shadow` | true | false: the material's "self shadow map" flag off, the hair casts no shadow onto her in MMD and in Blender (mmd_tools gives it shadow method NONE); mkr decides what casts shadows by object and does not read the flag, so in mk's own renders the hair still casts |
| `[hair.paint] line_from`, `line_head` | `[0.25, 0.75]`, 0.25 | where down a lock its strand lines start; their strength where it lies on the head |
| `[hair.paint] line_width` | 0.04 | a strand line's width, a share of the lock's |
| `[hair_bow] loops`, `ring`, `tails.flat` | `"wing"`, -, false | open ring loops of flat ribbon; tails of flat ribbon |
| `[hair_bow] tails.leave settle part aim` | none, 75, 30, 0 | streaming tails (degrees) |
| `[hair.locks.<g>] stack` | 0.0002 | metres a group's neighbours lying in one surface stand over one another; 0.2 mm lets a renderer's depth make their edges fight (torn, serrated edges): 0.001 keeps them clean |
| `[hair.locks.<g>] face` | 0.0 | 0 .. 1: how far a falling lock turns its broad side to her front over its first 6 cm after it leaves the head; 1 lets a lock that falls from beside her ear onto her chest show its width, not its edge, from the front |
| `[hair.locks.<g>] own_form` | none | the group's own `[hair] own_form` (none: the hairdo's); 0 shades a short fringe as the head it lies on, so seen from above its free points keep the crown's colour |
| `[hair.locks.<g>] inner_lit` | none | the group's own `[hair] inner_lit` (none: the hairdo's); false keeps its locks' inner side shaded as that side faces: the hair of the nape, whose inner side is what one sees behind her neck from the front, stays lit while the crown keeps `inner_lit` (no dark slits) |
| `[hair.locks.<g>] wavy` | 1.0 | the share of the group's `wave` amplitude a lock waves with; give it in a guide (`wavy = 0.5`) and the locks near it wave less: the sides of one sheet swing more than its back |
| `[hair_bow] painted`, `shade`, `specular`, `shininess` | false, [0.70, 0.62, 0.78], [0.18, 0.16, 0.20], 18 | the ribbon's colour in a small texture (a flat dark colour washes out light under the studio's lamps); its toon shade; its sheen (a high `shininess` keeps it a thin highlight) |

## Chains (what `mk model` hands the sim stage)

| Family | Bones | Notes |
|---|---|---|
| bangs | `前髪i_1..2` x 11 (`[hair.bangs] count`) | each front-layer clump owns a chain; the back-layer clump beside it rides it |
| side_hair | `横髪左1_1..4`, `横髪右1_1..4` | three clumps per side ride one chain |
| back_hair | `後髪i_1..4` x 7 (`[hair.back] count - 1`) | the outer layer's chains; the inner layer's clumps ride the nearest |
| braid | `三つ編左1..N`, `三つ編右1..N` | bow to bow plus the tuft; bow tails are branches `リボン*` (family of the chain root: braid) |
| ears | `猫耳左`/`猫耳右` (static twitch bone, tiny static body) + `猫耳左1..3` | `perform.twitch = [{family = "ears", ...}]` rotates exactly the twitch bones |
| tail | `尻尾1_1..9` (left), `尻尾2_1..9` (right) | parent 下半身 |

Chain bodies sit in groups 4 (hair), 5 (ears), 6 (tails), 7 (ribbons); the first body of each chain is in group 8 and ignores group 0 (the body part's static
colliders), like the solver's `anchor_free` region. At rest every other chain capsule is clear of the body part's `col_*` bodies (on the bases the closest
are a fringe capsule 3.7 mm from `col_head` and a back-hair capsule 4.5 mm from a shoulder); a capsule that overlaps one is ignored by the solver for good and
thrown out by MMD's physics, so the build logs `WARNING hair chain <name>: <bone> is N mm inside <collider> at rest ... ([hair.<table>])` for it.

## Spec (`hair.toml`)

`[hair] seed, dynamic, style`, `[hair.volume] top front side back nape`, `[hair.bangs] count above_eye long_strands ...`, `[hair.side]`
(`[hair.side.front]` the lock in front of a shoulder), `[hair.back] count width thick delta end_above_chin sway`, `[hair.ring] enabled drop
width`, `[hair.lines] count strength`, `[hair.crown]`, `[hair.cap]`, `[hair.braids] enabled ...`, `[hair.ears] enabled ...`, `[hair.tails]
enabled ...` (`false` removes the slice); with `style = "locks"`: `[hair.partings]`, `[hair.ties]`, `[hair.locks.<name>]`, `[hair.paint]`
(and `volume`, `ring`, `cap` as above). Every key has a default in `DEFAULTS` of the module that reads it (`hair_head.py`, `hair_locks.py`
and its `GROUP` and `TIE`,
`hair_paint.PAINT`, `hair_braids.py`, `ears.py`, `tails.py`). Colours: `[colors.hair]` (base shadow deep light highlight highlight_core rim
toon_shadow_multiplier, and ring ring_core, tip), `[colors.ears]`, `[colors.black]`.

## Run and test

```sh
mk model build model.toml --only hair --out /tmp/hair      # PMX + rig.json + review .blend
mk model shoot model.toml --build --views head             # her head from six sides as mk's renderer draws it (~30 s)
mk look /tmp/hair/<name>.blend --view front,3q,left,back --frames 1 --target "bone('head').head" --dist 1.15 --sheet
pytest -q tests/test_model_hair.py tests/test_model_hair_locks.py tests/test_model_hair_braids.py tests/test_model_hair_cats.py \
    tests/test_model_hair_real.py
```

Tests run on stand-in head and body parts (`tests/hair_fixtures.py`) and cover chain families (`mkmmd.core.families.classify`), weight normalisation, scalp
coverage (rays from the head centre meet the hair in the whole hair region), bangs above the eyes, human ears hidden, clearance from the static colliders and
determinism. `tests/test_model_hair_real.py` (and the last tests of `test_model_hair.py`) build a complete model from a local spec instead (about 30 s, skipped
when that spec is missing): braids against the blouse and the skin, tail roots and free length against the dress, every chain capsule against the real `col_*`
bodies, the nape against the neck.
