//! Stretches of the clip that are drawn or finished in their own way: `[[freeze]]` (the world held while the cameras go
//! on), `[[look.span]]` (another exposure), `[[post.span]]` (another grade), `[[excerpt]]` (a part of the film as a video
//! of its own); and which frames a spec such as `t=0:5` names. Grade A.

use super::spec::*;
use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::pyjson::{Repr, float, g};
use mk_base::table::{self, Table};
use serde::Serialize;
use toml::Value;

fn seconds(v: Option<&Value>) -> Option<f64> {
    v.and_then(|v| table::number(v, "").ok()).filter(|x| x.is_finite())
}

// ================================================================================================= the freezes
/// The `[f0, f1)` in which the world stands still on `f0`.
pub fn freezes(data: &toml::Table, fps: f64, frame0: i64) -> Result<Vec<[i64; 2]>> {
    let mut out = Vec::new();
    for (i, v) in entries(data, "freeze").into_iter().enumerate() {
        let what = format!("freeze {i}");
        let ends = v.as_table().filter(|t| t.len() == 2).and_then(|t| Some((seconds(t.get("from"))?, seconds(t.get("to"))?)));
        let Some((a, b)) = ends else { bail!("{what} = {}: expected {{from, to}} (clip seconds)", v.repr()) };
        let (f0, f1) = (frame_of(a, fps, frame0), frame_of(b, fps, frame0));
        if f1 <= f0 {
            bail!("{what}: `to` must come at least a frame after `from`");
        }
        out.push([f0, f1]);
    }
    out.sort_unstable();
    for w in out.windows(2) {
        if w[1][0] < w[0][1] {
            bail!("freezes at frames {} and {} overlap", w[0].repr(), w[1].repr());
        }
    }
    Ok(out)
}

/// The frame the world stands on at `frame`.
pub fn frozen(windows: &[[i64; 2]], frame: i64) -> i64 {
    windows.iter().find(|w| w[0] <= frame && frame < w[1]).map_or(frame, |w| w[0])
}

// ================================================================================================= the look's spans
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LookSpan {
    pub index: usize,
    pub from: i64,
    pub to: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gamma: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub contrast: Option<String>,
}

const LOOK: [&str; 3] = ["exposure", "contrast", "gamma"];

/// `[[look.span]]`, by their start.
pub fn look_spans(data: &toml::Table, fps: f64, frame0: i64, last_frame: i64) -> Result<Vec<LookSpan>> {
    let none = toml::Table::new();
    let look = data.get("look").and_then(Value::as_table).unwrap_or(&none);
    let mut out: Vec<LookSpan> = Vec::new();
    for (index, v) in entries(look, "span").into_iter().enumerate() {
        let what = format!("look span {index}");
        let Value::Table(e) = v else { bail!("{what}: expected a table {{from, to, exposure, contrast, gamma}}") };
        if e.contains_key("view") {
            bail!("{what}: view: a project has one view transform ([look] view); a span sets {}", LOOK.join(", "));
        }
        Table::new(e, what.as_str()).only(&["from", "to", "exposure", "contrast", "gamma"])?;
        let at = |k: &str| seconds(e.get(k)).ok_or_else(|| anyhow!("{what}: {k} = {}: clip seconds", e.get(k).repr()));
        let (a, b) = (at("from")?, at("to")?);
        let what = format!("look span {index} ({} .. {} s)", e["from"].repr(), e["to"].repr());
        if a >= b {
            bail!("{what}: from is not before to");
        }
        if !LOOK.iter().any(|k| e.contains_key(*k)) {
            bail!("{what}: sets none of {}: a span is another look", LOOK.join(", "));
        }
        let num = |k: &str| {
            e.get(k).map(|v| table::number(v, "").map_err(|_| anyhow!("{what}: {k} = {}: a number", v.repr()))).transpose()
        };
        let contrast = match e.get("contrast") {
            None => None,
            Some(Value::String(s)) if !s.is_empty() => Some(s.clone()),
            Some(v) => bail!("{what}: contrast = {}: the name of a Blender look", v.repr()),
        };
        let (from, to) = (frame_of(a, fps, frame0), frame_of(b, fps, frame0));
        let span = LookSpan { index, from, to, exposure: num("exposure")?, gamma: num("gamma")?, contrast };
        if to <= from {
            bail!("{what}: under a frame (frame {from} both ends)");
        }
        if from < frame0 || to - 1 > last_frame {
            bail!("{what}: frames {from}..{} reach outside the clip ({frame0}..{last_frame})", to - 1);
        }
        out.push(span);
    }
    out.sort_by_key(|s| s.from);
    for w in out.windows(2) {
        if w[1].from < w[0].to {
            bail!(
                "look span {} and look span {} overlap in frames {}..{}: one look a frame",
                w[0].index,
                w[1].index,
                w[1].from,
                w[0].to.min(w[1].to) - 1
            );
        }
    }
    Ok(out)
}

// ================================================================================================= post's spans
/// A part of the clip under a grade of its own: `[post]` with the span's keys over it.
#[derive(Clone, Debug)]
pub struct PostSpan {
    pub index: usize,
    pub name: String,
    pub from: i64,
    pub to: i64,
    /// Clip seconds, and those it fades in and out over.
    pub at: [f64; 2],
    pub fade: [f64; 2],
    pub spec: toml::Table,
}

const GRADE: [&str; 9] = ["contrast", "pivot", "saturation", "split", "floor", "toe", "halation", "vignette", "grain"];

/// `[[post.span]]`, by their start.
pub fn post_spans(post: &toml::Table, fps: f64, frame0: i64, last_frame: i64) -> Result<Vec<PostSpan>> {
    let Some(v) = post.get("span") else { return Ok(Vec::new()) };
    let tables: Option<Vec<&toml::Table>> = v.as_array().and_then(|a| a.iter().map(Value::as_table).collect());
    let Some(tables) = tables else { bail!("[[post.span]] is an array of tables: one [[post.span]] for each part of the clip") };
    let mut base = post.clone();
    base.remove("span");
    let mut out: Vec<PostSpan> = Vec::new();
    for (index, s) in tables.into_iter().enumerate() {
        let mut name = format!("post span {index}");
        let (a, b) = (seconds(s.get("from")), seconds(s.get("to")));
        if a.is_some() && b.is_some() {
            name += &format!(" ({}-{} s)", s["from"].repr(), s["to"].repr());
        }
        let known: Vec<&str> = ["from", "to", "fade"].into_iter().chain(GRADE).collect();
        let mut extra: Vec<&str> = s.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
        if !extra.is_empty() {
            extra.sort_unstable();
            bail!(
                "{name}: unknown key{} {} (a span gives {}; the rest of [post] is the project's)",
                if extra.len() > 1 { "s" } else { "" },
                extra.join(", "),
                known.join(", ")
            );
        }
        let need = |k: &str, v: Option<f64>| v.ok_or_else(|| anyhow!("{name}: {k} = {}: clip seconds", s.get(k).repr()));
        let (a, b) = (need("from", a)?, need("to", b)?);
        if a >= b {
            bail!("{name}: from is not before to");
        }
        let (from, to) = (frame_of(a, fps, frame0), frame_of(b, fps, frame0));
        if to <= from {
            bail!("{name}: under a frame, it holds none");
        }
        if from < frame0 || to - 1 > last_frame {
            bail!("{name}: frames {from}..{} reach outside the clip ({frame0}..{last_frame})", to - 1);
        }
        let ends = match s.get("fade") {
            None => Some([0.0, 0.0]),
            Some(v @ Value::Array(_)) => table::vector::<2>(v, "").ok(),
            v => seconds(v).map(|x| [x, x]),
        };
        let said = || s.get("fade").map_or("0.0".to_owned(), Repr::repr);
        let Some(fade) = ends.filter(|e| e.iter().all(|x| x.is_finite() && *x >= 0.0)) else {
            bail!("{name}: fade = {}: seconds, 0 or more: one number for both ends, or [in, out]", said());
        };
        if fade[0] + fade[1] > b - a + 1e-9 {
            bail!(
                "{name}: fade = {} is longer than the span ({} s in and out over {} s)",
                said(),
                g(fade[0] + fade[1]),
                g(b - a)
            );
        }
        let mut spec = base.clone();
        spec.extend(s.iter().filter(|(k, _)| GRADE.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())));
        out.push(PostSpan { index, name, from, to, at: [a, b], fade, spec });
    }
    out.sort_by_key(|e| e.from);
    for w in out.windows(2) {
        if w[1].from < w[0].to {
            bail!(
                "{} and {} overlap in frames {}..{}: one grade at a time",
                w[0].name,
                w[1].name,
                w[1].from,
                w[0].to.min(w[1].to) - 1
            );
        }
    }
    Ok(out)
}

impl PostSpan {
    /// How much of its grade a frame has, 0 .. 1.
    pub fn weight(&self, frame: i64, fps: f64, frame0: i64) -> f64 {
        if !(self.from <= frame && frame < self.to) {
            return 0.0;
        }
        let t = (frame - frame0) as f64;
        let ([a, b], [fade_in, fade_out], mut w) = (self.at, self.fade, 1.0f64);
        if fade_in > 0.0 {
            w = w.min((t - a * fps) / (fade_in * fps));
        }
        if fade_out > 0.0 {
            w = w.min((b * fps - t) / (fade_out * fps));
        }
        w.clamp(0.0, 1.0)
    }
}

// ================================================================================================= the excerpts
/// A part of the film as a video of its own, frames of the clip from its first.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Excerpt {
    pub name: String,
    pub first: i64,
    pub frames: i64,
    pub outputs: Vec<String>,
    /// Cut to loop: its sound does not fade.
    #[serde(rename = "loop")]
    pub loops: bool,
}

/// Seconds the sound takes to fade at an excerpt's and the clip's end.
pub const FADE: f64 = 0.06;

pub fn excerpts(data: &toml::Table, duration: f64, fps: f64, outputs: &[String]) -> Result<Vec<Excerpt>> {
    let Some(v) = data.get("excerpt") else { return Ok(Vec::new()) };
    let Value::Array(specs) = v else { bail!("[[excerpt]] is a list of tables") };
    let last = frames(duration, fps);
    let mut out: Vec<Excerpt> = Vec::new();
    for (i, s) in specs.iter().enumerate() {
        let Some((s, name)) = s.as_table().and_then(|t| Some((t, t.get("name")?.as_str().filter(|n| !n.is_empty())?))) else {
            bail!("excerpt {i}: `name` is required (the video is <project>_<output>_<name>.mp4)");
        };
        let t = Table::new(s, format!("excerpt {}", name.repr()));
        let plain = |c: char| c.is_ascii_alphanumeric();
        if !name.starts_with(plain) || !name.chars().all(|c| plain(c) || c == '_' || c == '-') {
            return Err(t.fail("a name is letters, digits, - and _ (it is part of a file's name)"));
        }
        if out.iter().any(|e| e.name == name) {
            return Err(t.fail("two excerpts have this name"));
        }
        t.only(&["name", "from", "to", "outputs", "loop"])?;
        let at = |k: &str| seconds(s.get(k)).ok_or_else(|| t.fail(format_args!("`{k}` is required, in clip seconds")));
        let (first, end) = (frames(at("from")?, fps), frames(at("to")?, fps));
        if !(0 <= first && first < end && end <= last) {
            return Err(t.fail(format_args!(
                "from {} to {} is no span inside the clip (0 to {} s)",
                s["from"].repr(),
                s["to"].repr(),
                float(duration)
            )));
        }
        let names: Option<Vec<String>> = match s.get("outputs") {
            None => Some(outputs.to_vec()),
            Some(Value::String(o)) => Some(vec![o.clone()]),
            Some(v) => v.as_array().and_then(|a| a.iter().map(|o| o.as_str().map(str::to_owned)).collect()),
        };
        let Some(names) = names.filter(|n| !n.is_empty() && n.iter().all(|o| outputs.contains(o))) else {
            return Err(t.fail(format_args!("outputs = {}: one or a list of {}", s.get("outputs").repr(), outputs.join(", "))));
        };
        let loops = match s.get("loop") {
            None => false,
            Some(v) => v.as_bool().ok_or_else(|| t.fail(format_args!("loop is true or false, not {}", v.repr())))?,
        };
        out.push(Excerpt { name: name.to_owned(), first, frames: end - first, outputs: names, loops });
    }
    Ok(out)
}

/// The fades of the clip's sound, as ffmpeg's `-af`.
pub fn clip_sound(duration: f64, audio: &toml::Table) -> Result<String> {
    let fade = |k: &str, d: f64| match audio.get(k) {
        None => Ok(d),
        v => seconds(v).filter(|x| *x >= 0.0).ok_or_else(|| anyhow!("[audio] {k} = {}: seconds, 0 or more", v.repr())),
    };
    let (a, b) = (fade("fade_in", 0.0)?, fade("fade_out", FADE)?);
    if a + b > duration {
        bail!("[audio] fade_in + fade_out = {} s is longer than the clip ({} s)", g(a + b), g(duration));
    }
    let mut parts = Vec::new();
    if a > 0.0 {
        parts.push(format!("afade=t=in:st=0:d={a:.4}"));
    }
    if b > 0.0 {
        parts.push(format!("afade=t=out:st={:.4}:d={b:.4}", duration - b));
    }
    Ok(if parts.is_empty() { "anull".to_owned() } else { parts.join(",") })
}

impl Excerpt {
    /// ffmpeg's filters that cut it out of the clip: the picture's and the sound's.
    pub fn filters(&self, fps: f64) -> (String, String) {
        let (a, b) = (self.first, self.first + self.frames);
        let mut sound = format!("atrim=start={:.6}:end={:.6},asetpts=PTS-STARTPTS", a as f64 / fps, b as f64 / fps);
        if !self.loops {
            sound += &format!(",afade=t=out:st={:.4}:d={FADE}", (self.frames as f64 / fps - FADE).max(0.0));
        }
        (format!("trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS"), sound)
    }
}

/// Whole frames of a list that may name moments between two (`parse_frames`): what a render draws.
pub fn whole_frames(spec: &str, frames: &[f64], fps: f64, frame0: i64) -> Result<Vec<i64>> {
    if let Some(f) = frames.iter().find(|f| f.fract() != 0.0) {
        let near = np::rint(*f) as i64;
        bail!(
            "--frames {spec}: frame {} is between two frames and mk render draws whole ones (frame {near} is t={:.4})",
            g(*f),
            (near - frame0) as f64 / fps
        );
    }
    Ok(frames.iter().map(|f| *f as i64).collect())
}
