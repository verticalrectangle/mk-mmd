//! What mkr-post is told to do with each frame of an output: the picture and its layers in the render's folder, the cut's
//! effects and the frame effects on it (cut/, fx/, render/post.rs), its screen type, its keep mask and its grade. `mk
//! post`, `mk render --post` and `mk look` finish their frames from this one plan. Grade A for what is asked of
//! mkr-post; how it is drawn is mkr-post's.

pub mod clips;
pub mod folder;
pub mod motion;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, anyhow, bail};
use mk_base::palette::{self, Palette};
use mk_base::project::Project;
use mk_base::pyjson;
use mk_base::table::Table;
use mkr_post::engine::{Engine, Files, Layers};
use mkr_post::fx::Op;
use mkr_post::fx::craft::Craft;
use mkr_post::fx::streaks::Streaks;
use mkr_post::job::{self, Job, Setup};
use serde_json::Value;

pub use folder::{Coming, Folder, Of};

use crate::craft::{self, Crafts, Slot};
use crate::cut::{CutPlan, Insert};
use crate::fx::At;
use crate::fx::chk::Map;
use crate::fx::lanes;
use crate::fx::run::{FrameFx, Outputs};
use crate::render::Keep;
use crate::render::onplate::{self, OnPlate};
use crate::render::post::{GRAINS, Gaps, Grades, Grading, Post};

/// What an effect may show from outside the project's folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wanted {
    Font,
    Video,
}

/// A stem of the project's song: its samples, how many a second, and the seconds of it before clip second 0.
pub struct Song {
    pub samples: Vec<f32>,
    pub rate: f64,
    pub before: f64,
}

/// An eye a half of a stereograph is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Eye {
    Left,
    Right,
}

/// What a film asks of the program round it.
pub trait Outside: Sync {
    /// The file of the asset `name`; None: the first font tagged `mono`.
    fn asset(&self, what: Wanted, name: Option<&str>) -> Result<PathBuf>;
    /// The pictures of a sprite source, each once in its order (slugs, files, globs, or every one with some tags; one that
    /// finds nothing is an error), and what its registry entry says of its face (`extra.eyes`).
    fn sprites(&self, proj: &Project, refs: &[crate::cut::portal::Sprite]) -> Result<Vec<(PathBuf, Option<serde_json::Value>)>>;
    /// The other half of the stereograph `half` is one half of, as its registry entry says it (`extra.stereo`), and which eye
    /// that is of.
    fn other_eye(&self, half: &Path) -> Result<Option<(Eye, PathBuf)>> {
        let _ = half;
        Ok(None)
    }
    /// A stem of the window a timeline of the project was analysed on, from what is kept of it: nothing is separated.
    fn stem(&self, proj: &Project, timeline: &str, stem: &str) -> Result<Song>;
}

/// `[look] breathe`: the palette the project's goes to and back from, and how far it is on a frame (0..1).
pub struct Breath {
    pub other: Palette,
    pub mix: Box<dyn Fn(i64) -> f64 + Send + Sync>,
}

impl Breath {
    fn palette(&self, own: &Palette, frame: i64) -> Result<Palette> {
        let m = (self.mix)(frame);
        let mut out = own.clone();
        for (slot, hex) in own.slots() {
            if let Some(to) = self.other.get(slot).filter(|to| *to != hex) {
                out.set(slot, &palette::mix(hex, to, m)?);
            }
        }
        Ok(out)
    }
}

/// The cut's plan with both palettes.
struct Both {
    breath: Breath,
    cut: CutPlan,
}

/// What a project's frames are finished with, checked before anything is drawn, the same for every output.
pub struct Film<'a> {
    pub proj: &'a Project,
    /// None: without the cut's and the frame effects.
    pub cut: Option<CutPlan>,
    pub grades: Grades,
    pub hits: Option<Map>,
    pub keep: Option<Keep>,
    streaks: Option<Streaks>,
    palette: Palette,
    both: Option<Both>,
}

/// `[audio] hits` of a project, with the beats and downbeats of its timeline as lanes of those names; None when it has
/// neither.
pub fn project_hits(proj: &Project) -> Result<Option<Map>> {
    let audio = proj.data.get("audio");
    let word = |k: &str| audio.and_then(|a| a.get(k)).and_then(toml::Value::as_str).filter(|s| !s.is_empty());
    let mut out = word("hits").map(|p| lanes::load(&proj.path(p))).transpose()?;
    let timeline = proj.path(word("timeline").unwrap_or("audio/timeline.json"));
    if timeline.is_file() {
        // one that cannot be read has no beats to give; what needs them says so
        let doc = pyjson::read(&timeline).unwrap_or(Value::Null);
        for lane in ["beats", "downbeats"] {
            if let Some(beats) = doc.get(lane).filter(|b| b.is_array()) {
                out.get_or_insert_default().entry(lane).or_insert_with(|| beats.clone());
            }
        }
    }
    Ok(out)
}

/// `[post] streaks`: what the picture's lights leave on an anamorphic lens; None without.
fn streaks(data: &toml::Table, pal: &Palette) -> Result<Option<Streaks>> {
    const KEYS: [&str; 7] = ["strength", "threshold", "length", "core", "tint", "mix", "cap"];
    let none = toml::Table::new();
    let given = match data.get("post").and_then(|p| p.get("streaks")) {
        Some(toml::Value::Boolean(true)) => &none,
        Some(toml::Value::Table(t)) if !t.is_empty() => t,
        _ => return Ok(None),
    };
    let mut bad: Vec<&str> = given.keys().map(String::as_str).filter(|k| !KEYS.contains(k)).collect();
    bad.sort_unstable();
    if !bad.is_empty() {
        bail!("[post] streaks: unknown key{} {} (have {})", if bad.len() > 1 { "s" } else { "" }, bad.join(", "), KEYS.join(", "));
    }
    let t = Table::new(given, "[post] streaks");
    let s = Streaks {
        strength: t.f64("strength", 0.35)?,
        threshold: t.f64("threshold", 0.88)?,
        length: t.f64("length", 0.15)?,
        core: t.f64("core", 0.02)?,
        tint: palette::srgb(palette::resolve(t.str("tint", "foam")?, pal)?)?.map(|v| v as f32),
        mix: t.f64("mix", 0.75)?,
        cap: t.f64("cap", 1.0)?,
    };
    if !(0.0..1.0).contains(&s.threshold) || s.cap <= 0.0 || s.length <= 0.0 || s.core <= 0.0 {
        bail!("[post] streaks: threshold in [0, 1), cap > 0, length and core > 0");
    }
    Ok(Some(s))
}

/// The frame effects and the cut's effects a folder has the layers of.
pub struct Planner<'a> {
    film: &'a Film<'a>,
    post: Option<Post<'a>>,
    crafts: &'a Crafts,
    folder: &'a Folder<'a>,
}

/// How a frame is finished when something it needs is not there: `gaps` draws it as it can be.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ask {
    /// A missing frame shows the one before it, a missing layer the plain cut.
    pub gaps: bool,
}

impl<'a> Film<'a> {
    /// `effects`: with the cut's effects and the frame effects.
    pub fn new(proj: &'a Project, effects: bool, breath: Option<Breath>) -> Result<Film<'a>> {
        let palette = palette::of(&proj.data)?;
        let of = |pal: &Palette| CutPlan::of(&proj.data, proj.fps, proj.frame0, pal);
        let cut = effects.then(|| of(&palette)).transpose()?;
        let both = match breath {
            Some(breath) => {
                let cut = of(&breath.other).context("[look] breathe: with the other palette")?;
                Some(Both { breath, cut })
            }
            None => None,
        };
        craft::check(proj, &palette, &craft::names(proj)?)?;
        let last = proj.last_frame();
        Ok(Film {
            grades: Grades::of(&proj.data, &palette, proj.fps, proj.frame0, last)?,
            hits: if cut.as_ref().is_some_and(|c| !c.fx.is_empty() || c.inserts.iter().any(Insert::on_a_lane)) { project_hits(proj)? } else { None },
            keep: Keep::of(proj)?,
            streaks: streaks(&proj.data, &palette)?,
            proj,
            cut,
            palette,
            both,
        })
    }

    /// The setup of an output of `size`: its grade, its vignette and its grain written into `scratch`.
    pub fn setup(&self, size: [u32; 2], scratch: &Path) -> Result<Setup> {
        let look = |name: &str, g: &Grading| -> Result<job::Look> {
            Ok(job::Look {
                grade: g.job(),
                vignette: table_file(scratch, &format!("vignette{name}.f32"), &g.vignette(size))?,
                grain: job::Grain {
                    file: table_file(scratch, &format!("grain{name}.f32"), &g.grain.pictures(size))?,
                    count: GRAINS as u32,
                    amount: g.grain.amount as f32,
                },
            })
        };
        let job::Look { grade, vignette, grain } = look("", &self.grades.base)?;
        let spans = self.grades.spans.iter().enumerate().map(|(i, (_, g))| look(&format!("-{i}"), g));
        Ok(Setup {
            size,
            screen: self.grades.screen.to_owned(),
            lut: lut(),
            vignette,
            grain,
            grade,
            spans: spans.collect::<Result<_>>()?,
            plain: false,
            floats: false,
            yuv: false,
        })
    }

    /// Plans the frames of `folder` for as long as `then` runs.
    pub fn with<R>(&self, folder: &Folder, then: impl FnOnce(&Planner) -> Result<R>) -> Result<R> {
        let crafts = Crafts::new(self.proj, &self.palette, folder.output, folder.size, &craft::names(self.proj)?, |n| folder.font_file(Some(n)))?;
        let Some(cut) = &self.cut else { return then(&Planner { film: self, post: None, crafts: &crafts, folder }) };
        let out = || Outputs {
            name: Some(folder.output),
            size: folder.size,
            fps: self.proj.fps,
            frame0: self.proj.frame0,
            first: folder.first,
        };
        let mix = self.both.as_ref().map(|b| (&b.cut.fx, &*b.breath.mix));
        let fx = |reads| -> Result<FrameFx> {
            let fx = FrameFx::new(&cut.fx, out(), self.hits.as_ref(), reads)?;
            match mix {
                Some((others, mix)) => fx.breathing(&cut.fx, others, Some(folder.output), mix),
                None => Ok(fx),
            }
        };
        let plates: Vec<OnPlate> = onplate::plates(cut, folder);
        let on_plates: Vec<(&str, FrameFx)> = plates.iter().map(|p| Ok((p.shot, fx(p)?))).collect::<Result<_>>()?;
        let effects = fx(folder)?;
        let lacks: Vec<std::sync::OnceLock<i64>> = cut.fx.iter().map(|_| Default::default()).collect();
        let post = Post { cut, fx: &effects, crafts: &crafts, reads: folder, on_plates: &on_plates, hits: self.hits.as_ref(), output: folder.output, size: folder.size, lacks: &lacks };
        then(&Planner { film: self, post: Some(post), crafts: &crafts, folder })
    }
}

/// v / 255 of the 256 levels, as numpy works it out in float32.
fn lut() -> Vec<f32> {
    (0..256u16).map(|v| f32::from(v) / 255.0).collect()
}

/// What of a frame's job the report counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Screen type lies on it.
    pub typed: usize,
    /// Its kept materials keep their colour.
    pub kept: usize,
    /// It is shown without an effect: a layer of it is missing.
    pub bare: usize,
}

impl Planner<'_> {
    /// All that is drawn on a frame's picture before its screen type and its grade.
    fn ops(&self, frame: i64, gaps: &mut Gaps) -> Result<Vec<Op>> {
        let Some(post) = &self.post else {
            // under the effects there are none of: on the picture
            let under = self.crafts.groups(frame).into_iter().filter(|g| g.0 != Slot::Over);
            return Ok(under.map(|(_, laid)| Op::Craft(Craft { laid })).collect());
        };
        match &self.film.both {
            // the cut's effect with the colours of this frame's palette
            Some(b) if post.cut.effect(frame).is_some() => {
                let pal = b.breath.palette(&self.film.palette, frame)?;
                let cut = CutPlan::of(&self.film.proj.data, self.film.proj.fps, self.film.proj.frame0, &pal)?;
                Post { cut: &cut, ..*post }.ops(frame, gaps)
            }
            _ => post.ops(frame, gaps),
        }
    }

    /// The pictures planning itself looks into, beside mkr-post: a render that hands its pictures on in memory writes these
    /// as files too.
    pub fn looks_into(&self) -> Result<Vec<PathBuf>> {
        let Some(post) = &self.post else { return Ok(Vec::new()) };
        let mut out = Vec::new();
        for fx in &post.fx.fxs {
            // a figure's first frame says where it turns, how tall it stands and where its middle is; a sheet's hollows are
            // cut as it stood on the frames they are left on
            let at = |frame| At { frame, frame0: post.fx.frame0, fps: post.fx.fps, hits: self.film.hits.as_ref() };
            let mut frames = vec![fx.f0];
            if fx.kind.name() == "sheet" {
                frames.extend(fx.sources(&at(fx.f0))?);
            }
            let plan = fx.plan();
            if plan.measures() {
                for f in fx.f0..fx.f1 {
                    frames.push(f);
                    frames.extend(fx.sources(&at(f))?);
                }
            }
            if let Some((sheet, _)) = plan.follows().and_then(|n| crate::fx::sheet::named(post.fx, n)) {
                let key = post.fx.figure_name(sheet, 0)?;
                out.extend((sheet.f0..sheet.f1).map(|f| self.folder.dir.join(format!("figure/{key}/{f:05}.png"))));
            }
            // a colour is picked off the frame with the entries before on it: all they read there
            for g in plan.looked_at() {
                let mut on = vec![g];
                for e in post.fx.at_frame(g).filter(|e| e.index < fx.index) {
                    on.extend(e.sources(&at(g))?);
                }
                out.extend(self.folder.of_frames(&on));
            }
            for g in 0.. {
                let Ok(key) = post.fx.figure_name(fx, g) else { break };
                out.extend(frames.iter().map(|f| self.folder.dir.join(format!("figure/{key}/{f:05}.png"))));
            }
            // a mosh measures the cut's motion, a smear starts from a picture as it reached it
            if ["mosh", "sky"].contains(&fx.kind.name()) {
                out.extend((fx.f0 - 1..fx.f1).map(|f| self.folder.picture(f)));
            }
        }
        out.retain(|p| self.folder.has(p));
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    /// Whether an effect of the cut or a frame effect is drawn on a frame.
    pub fn drawn(&self, frame: i64) -> bool {
        self.post.as_ref().is_some_and(|p| {
            p.cut.effect(frame).is_some() || p.cut.melt(frame).is_some() || p.fx.at_frame(frame).next().is_some()
                || p.wrap(frame).0.is_some()
        })
    }

    /// The job of a frame, and what of it the report counts.
    pub fn job(&self, frame: i64, ask: Ask) -> Result<(Job, Counts)> {
        let k = u32::try_from(frame - self.film.proj.frame0).map_err(|_| anyhow!("frame {frame} is before the clip"))?;
        let there = &self.folder.frames;
        // over a gap: the last frame before it, or the first there is
        let shown = match there.contains(&frame) {
            true => frame,
            false if ask.gaps => *there.range(..frame).next_back().or_else(|| there.first()).context("no frames")?,
            false => bail!("{}: not rendered", self.folder.picture(frame).display()),
        };
        let mut counts = Counts::default();
        let breathing = self.film.both.as_ref().map(|b| b.breath.palette(&self.film.palette, frame)).transpose()?;
        let mut gaps = Gaps { allowed: ask.gaps, left: 0 };
        let mut ops = self.ops(frame, &mut gaps).with_context(|| format!("frame {frame}"))?;
        counts.bare = usize::from(gaps.left > 0);
        let layer = |kind: &str| {
            let path = self.folder.dir.join(format!("{kind}/{shown:05}.png"));
            self.folder.has(&path).then(|| path.to_string_lossy().into_owned())
        };
        let screen = layer("screen");
        let negative = screen.as_ref().and_then(|_| layer("negative"));
        let craft = self.crafts.groups(frame).pop().filter(|g| g.0 == Slot::Over).map_or_else(Vec::new, |g| g.1);
        let under = ops.iter().any(|op| matches!(op, Op::Craft(_)));
        let covered = !ops.is_empty() && self.post.as_ref().is_some_and(|p| p.cut.effect(frame).is_some() || p.fx.at_frame(frame).next().is_some())
            || under;
        let keep = if self.film.keep.is_some() && !covered { layer("keep") } else { None };
        counts.typed = usize::from(screen.is_some() || under || !craft.is_empty());
        counts.kept = usize::from(keep.is_some());
        let (turn, kept) = self.post.as_ref().map_or((None, None), |p| p.wrap(frame));
        let data = &self.film.proj.data;
        if let Some(own) = &self.film.streaks {
            let mixed = breathing.as_ref().map(|pal| streaks(data, pal)).transpose()?.flatten();
            ops.push(Op::Streaks(mixed.unwrap_or_else(|| own.clone())));
        }
        let none = toml::Table::new();
        let post = data.get("post").and_then(toml::Value::as_table).unwrap_or(&none);
        let graded = |spec: &toml::Table, what: &str| -> Result<Option<job::Grade>> {
            breathing.as_ref().map(|pal| Ok(Grading::of(spec, pal, what)?.job())).transpose()
        };
        let grade = graded(post, "[post]")?;
        let span = match self.film.grades.span(frame) {
            Some((look, weight)) => {
                let s = &self.film.grades.spans[look].0;
                Some(job::Span { look, weight: weight as f32, grade: graded(&s.spec, &s.name)? })
            }
            None => None,
        };
        let png = Some(self.folder.picture(shown).to_string_lossy().into_owned());
        Ok((Job { k, png, raw: None, layer: screen, craft, negative, keep, ops, kept, turn, grade, span, finished: None }, counts))
    }
}

/// A frame's picture with `ops` on it and nothing else.
pub(crate) fn plain_job(k: u32, picture: &Path, ops: Vec<Op>) -> Job {
    let png = Some(picture.to_string_lossy().into_owned());
    Job { k, png, raw: None, layer: None, craft: Vec::new(), negative: None, keep: None, ops, kept: None, turn: None, grade: None, span: None, finished: None }
}

/// A frame's job without its grade: for [`plain`] pictures.
pub fn ungraded(job: Job) -> Job {
    Job { keep: None, grade: None, span: None, ..job }
}

/// The setup of pictures that are not graded: the effects and the screen type on them, and nothing more. `floats`: not
/// the screen type either, the picture's own numbers (float32 RGBA) instead of 8 bits.
pub fn plain(size: [u32; 2], scratch: &Path, floats: bool) -> Result<Setup> {
    let n = size[0] as usize * size[1] as usize;
    let grade = job::Grade { saturation: 1.0, keep_delta: 0.0, pivot: 0.5, contrast: 1.0, split: None, floor: None, halation: None };
    Ok(Setup {
        size,
        screen: "graded".to_owned(),
        lut: lut(),
        vignette: table_file(scratch, "plain-vignette.f32", &vec![1.0; n])?,
        grain: job::Grain { file: table_file(scratch, "plain-grain.f32", &vec![0.0; n])?, count: 1, amount: 0.0 },
        grade,
        spans: Vec::new(),
        plain: floats,
        floats,
        yuv: false,
    })
}

/// `v` in the scratch folder under `name`, whole or not at all: other threads read and write the same file meanwhile.
fn table_file(scratch: &Path, name: &str, v: &[f32]) -> Result<String> {
    static MADE: AtomicUsize = AtomicUsize::new(0);
    let path = scratch.join(name);
    let part = scratch.join(format!("{name}.{}.part", MADE.fetch_add(1, Ordering::Relaxed)));
    let done = std::fs::write(&part, bytemuck::cast_slice(v)).and_then(|()| std::fs::rename(&part, &path));
    done.with_context(|| format!("cannot write {}", path.display()))?;
    Ok(path.to_string_lossy().into_owned())
}

/// The picture a job leaves before its grade: float32 RGBA, row by row. On a card of its own: for the few frames an effect
/// is planned from.
pub(crate) fn still(size: [u32; 2], scratch: &Path, job: Job) -> Result<Vec<f32>> {
    mkr_post::fx::apart(|| {
        let engine = Engine::new(mkr_post::gpu::Gpu::new()?, plain(size, scratch, true)?)?;
        let inputs = Files.inputs(&job, size[0], size[1], &engine.gpu.device)?;
        let pending = engine.submit(&job, inputs)?;
        engine.finish_with(pending, |_, _, bytes| Ok(bytemuck::pod_collect_to_vec(bytes)))
    })
}

/// Every job drawn, one after another, on a card of the caller's (`gpu`): `put` gets each one's clip index, its darkest luma
/// and its picture, RGB.
pub fn draw(gpu: mkr_post::gpu::Gpu, setup: Setup, jobs: impl IntoIterator<Item = Result<Job>>, mut put: impl FnMut(u32, f32, &[u8]) -> Result<()>) -> Result<()> {
    let size = setup.size;
    let engine = Engine::new(gpu, setup)?;
    for job in jobs {
        let job = job?;
        let inputs = Files.inputs(&job, size[0], size[1], &engine.gpu.device)?;
        let pending = engine.submit(&job, inputs)?;
        engine.finish_with(pending, &mut put)?;
    }
    Ok(())
}
