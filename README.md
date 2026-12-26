# mk-mmd

**MMD music videos from one text file.**

You write down the video in an `mk.toml`: who is in it, where she stands, what she does, the lights, the cameras, the song.
`mk` builds the scene, checks it, draws it and hands you a finished MP4.

It is one program, written in Rust. You don't need Blender, MikuMikuDance or Python.

It is made for AI agents to work with: every command prints JSON, a mistake is answered with what to change, and only what
changed is built again. It works just as well by hand.

```mermaid
flowchart LR
  toml[mk.toml] --> build[mk build] --> check[mk check] --> look[mk look] --> render[mk render --post] --> mp4[MP4]
  look -- change something --> toml
```

## Install

You need Linux, [Rust](https://rustup.rs), ffmpeg and a graphics card with Vulkan.

```sh
git clone https://github.com/verticalrectangle/mk-mmd.git
cargo install --locked --path mk-mmd/mkr/mk
mk doctor
```

Compiling takes a few minutes. `mk doctor` tells you if anything is missing. For lip sync from sung words, install espeak-ng too.

## Your first video

No model, no song, nothing to download. First make a character:

```sh
mkdir hello && cd hello
mk model new mika
mk model build mika/model.toml
```

Ten seconds later she exists, in `~/mk-assets/models/mika`. Her hair, face, colours and clothes are yours to change in
`mika/model.toml`.

Save this beside it as `mk.toml`:

```toml
[project]
name = "hello"
fps = 30
frame0 = 61                     # the video starts here; before it she settles into her pose
duration = 4.0                  # seconds
blend = "build/hello.blend"

[[output]]
name = "9x16"
size = [1080, 1920]

[look]
palette = "rose-pine-moon"

[[set]]
name = "sky"
kind = "night_sky"

[[cast]]
name = "mika"
pmx = "~/mk-assets/models/mika/mika.pmx"
rig = "~/mk-assets/models/mika/mika.rig.json"

[perform.mika]                  # small signs of life
blink = { per_min = 15 }
breath = { per_min = 16 }
sway = { deg = 1.0, period = 2.5 }

[[move.mika]]
name = "rest"                   # her left hand stays by her skirt
hand = "L"
place = "skirt"

[[move.mika]]
name = "peace_eye"              # a peace sign and a wink
t = 1.0
dur = 2.0

[sim.mika]                      # these swing by themselves
families = ["back_hair", "bangs", "side_hair", "skirt"]

[[light]]
name = "key"
kind = "area"
color = "text"                  # a colour of the palette
power = 80
at = [-1.5, -2.5, 2.4]          # metres; she stands at 0, 0 and faces -Y
look = "cast:mika.head"

[[shot]]
name = "front"
from = 0.0
to = 4.0
at = [0.0, -2.2, 1.35]
look = "cast:mika.head"
lens = 70

[[check]]
name = "she stays in frame"
metric = "framing"
args = { cast = "mika" }
min = 0.0
```

Then:

```sh
mk build                            # the scene
mk check                            # is she in frame? exit code 1 if not
mk look --frames 135                # one picture, to see it before you draw it all
mk render --preset draft --post     # out/hello_9x16_draft.mp4
mk play
```

If `mk` says it has no VAAPI device to encode on, let the processor do it:
`mk render --preset draft --post --post-args "--encoder x264"`.

**With a model you already have:** `mk assets add model.pmx --kind model --slug miku --author NAME`, then write
`asset = "miku"` in `[[cast]]` in place of `pmx` and `rig`.

**With a song:** `mk brief new my-video --song song.flac` makes the project and opens a page where you pick the part of the song
and write what you want to see for each line.

## What it can do

- **Characters.** Any PMX model, or one of your own made from a text file. They come out as PMX and VRM.
- **Acting.** Named moves, hands that really hold things, sitting, driving, playing guitar, VMD motions, blinking, looking around,
  singing the words.
- **Hair and clothes** that swing, fall and catch the wind.
- **Places and props.** Over a hundred come with it, from a night highway to a paper theatre. New ones are small text files.
- **Music.** It finds the beats, bars, drum hits, notes and sung words, and things can happen on them.
- **Looks.** Cut paper, pencil, flat colour, film grain, glitches, transitions and type, in the scene or over the picture.
- **Checks.** Feet that slide, props that go through her, hair inside a body, a face out of frame: measured, with the worst frame
  named. `mk video` counts the flashes in the finished file.

## Commands

| To | Use |
|---|---|
| start from a song | `mk brief`, `mk timeline` |
| bring in a character, or make one | `mk assets`, `mk inspect`, `mk model` |
| make props and put them in hands | `mk shape`, `mk part`, `mk grip` |
| build and check | `mk build`, `mk check`, `mk q` |
| look closely | `mk look`, `mk measure`, `mk mark` |
| finish and watch | `mk render`, `mk post`, `mk play`, `mk video` |
| see exactly what a change moved | `mk round` |
| ask a person, or show them | `mk review`, `mk site`, `mk export` |
| learn from real footage | `mk ref`, `mk pintrack` |
| look after the machine and the agents | `mk doctor`, `mk gpu`, `mk mcp` |

`mk COMMAND -h` explains each one with examples.

## Read more

- **[The playbook](docs/AGENTS.md)**: a whole video from the first idea to the credits. Give this one to your agent.
- **[The reference](docs/design.md)**: every key of `mk.toml`.
- **[Making a character](docs/model_base.md)**, with more on [heads](docs/head_part.md) and [hair](docs/hair_part.md).
- **[Making props](docs/modelling.md)**.
- **[The paper-dawn look](docs/look_paper_dawn.md)**: cut paper and stickers on a pale, warm page.
- **[Tern](tern/README.md)**: models and reviews in the terminal beside your agent.

## Models, songs and permission

None are in this repository, and yours should stay out of it too. Read the terms of every model you use:
`mk assets show NAME --terms` finds them in its readme, and `mk assets credits` won't write your credits until each one has been
looked at.

The code has no licence yet, so please ask before you reuse it.

## Thanks to

- [wgpu](https://wgpu.rs), which does the drawing, [ffmpeg](https://ffmpeg.org) and [espeak-ng](https://github.com/espeak-ng/espeak-ng).
- [mmd_tools](https://extensions.blender.org/add-ons/mmd-tools/) and [Blender](https://www.blender.org)'s EEVEE: `mk` reads models
  like the first and lights them like the second.
- Blender Studio's Human Base Meshes (CC0), the body of the built-in character, and the artist of her hands (CC0).
- [Rosé Pine](https://rosepinetheme.com) for the colours, and Sora Sagano for the typeface Aileron (CC0).
- MediaPipe, Segment Anything, Demucs, Whisper and wav2vec 2.0, downloaded only when a command needs them.
- Pexels and Wikimedia Commons, where `mk ref` finds clips and photos.
