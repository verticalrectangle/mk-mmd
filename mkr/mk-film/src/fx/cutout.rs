//! A figure cut out of a video as a sticker, held by a point of it on a place of the frame, a scene point, or a thing 
//! that moves there (a table, a peeling corner, a tear's hands, a playhead).

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np;
use mk_base::pyjson::Repr;
use mkr_post::fx::{Op, vsticker as post};

use super::chk::{self, Any, Chk, In, num};
use super::clip::crop;
use super::laid::{self, Laid};
use super::parts::{self, Edge, MoveKey, Rgb, Shadow, compose, move_at, move_matrix};
use super::run::round;
use super::{FrameFx, Fx, Plan, Point, Spec, f32s, sheet};

#[derive(Debug, Clone, Deserialize)]
pub struct Cutout {
    pub clip: String,
    /// The video's second on the span's first frame.
    #[serde(rename = "in")]
    pub start: f64,
    pub rate: f64,
    #[serde(rename = "loop")]
    pub looped: bool,
    pub mirror: bool,
    pub crop: Option<[f64; 4]>,
    /// Pictures a second it is held at (0: every frame its own).
    pub fps: f64,
    /// `[video second, clip second]`: that moment of the video on that frame.
    pub sync: Option<[f64; 2]>,
    pub anchor: Anchor,
    pub at: Place,
    pub size: f64,
    pub turn: f64,
    pub keys: Vec<MoveKey>,
    pub edge: Option<Edge>,
    pub shadow: Option<Shadow>,
    pub grade: Option<Grade>,
    pub extend: bool,
}

impl Spec for Cutout {
    const KEYS: &'static [&'static str] = &["anchor", "at", "clip", "crop", "edge", "extend", "fps", "grade", "in",
        "keys", "loop", "mirror", "rate", "shadow", "size", "sync", "turn"];

    fn defaults() -> Value {
        json!({"in": 0.0, "rate": 1.0, "loop": false, "focus": [0.5, 0.5], "mirror": false, "crop": null, "fps": 12.0,
              "sync": null, "anchor": [0.5, 0.5], "at": [0.5, 0.5], "size": 1.0, "turn": 0.0, "keys": null, "edge":
              null, "shadow": null, "grade": null, "extend": true})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let rate = c.num("rate", In(-16.0, 16.0))?;
        c.set("rate", rate.abs());
        parts::clip_keys(c)?;
        c.set("rate", rate);
        crop(c)?;
        c.num("fps", In(0.0, 120.0))?;
        if !c.is_none("sync") {
            if c.spec.contains_key("in") {
                return Err(c.fail("give `in` (the video's second on the span's first frame) or `sync` ([video second, clip second]: that moment of \
                                   the video on that frame), not both"));
            }
            let given = c.repr("sync");
            let [v, t] = c.pair("sync")?;
            if v < 0.0 {
                return Err(c.fail(format_args!("sync = {given}: [video second (0 or more), clip second]")));
            }
            let from = c.get("from").as_f64().unwrap_or(0.0);
            c.set("in", v + rate * (from - t));
        }
        let a = anchor(c.get("anchor"), &c.at("anchor"))?;
        c.set("anchor", a);
        let at = place(c.get("at"), &c.at("at"))?;
        c.set("at", at);
        c.flag("extend", "")?;
        c.nums(&[("size", In(0.01, 10.0)), ("turn", Any)])?;
        parts::moves(c)?;
        for (k, own) in [("edge", json!({"color": "#ffffff", "width": 16.0})), ("shadow", sheet::shadow_defaults())] {
            let v = match c.get(k) {
                Value::Bool(false) => Value::Null,
                Value::Null => own,
                Value::Object(m) => chk::over(own, m).into(),
                v => v.clone(),
            };
            c.set(k, v);
        }
        parts::edge(c)?;
        parts::shadow(c)?;
        let g = c.get("grade");
        if g.is_null() || *g == json!(false) {
            c.set("grade", Value::Null);
            return Ok(());
        }
        let m = g.as_object().filter(|m| chk::extra(m, &["gain", "lift", "warm", "saturation", "toward"]).is_none());
        let Some(m) = m else {
            return Err(c.fail(format_args!("grade = {}: expected {{gain, lift, warm, saturation, toward}} ({{}}: the defaults)", g.repr())));
        };
        let mut t = c.sub("grade", json!({"gain": 1.0, "lift": 0.08, "warm": 1.0, "saturation": 0.9, "toward": "base"}), m);
        t.nums(&[("gain", In(0.2, 4.0)), ("lift", In(0.0, 1.0)), ("warm", In(-2.0, 2.0)), ("saturation", In(0.0, 2.0))])?;
        t.colour("toward")?;
        c.set("grade", t.out);
        Ok(())
    }
}

impl Plan for Cutout {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let clip = cx.reads.clip(&self.clip).map_err(|e| anyhow::anyhow!("{}: {e}", fx.what()))?;
        let Some(mut matte) = clip.matte.clone() else {
            anyhow::bail!("{}: {}: no matte beside it (a grey video of its size and length, white where the clip shows)", fx.what(), clip.name);
        };
        let (held, video) = self.clock(fx, t, cx.fps);
        let c = self.crop.unwrap_or([0.0, 0.0, 1.0, 1.0]);
        let whole = clip.size().map(f64::from);
        let own = [(c[2] - c[0]) * whole[0], (c[3] - c[1]) * whole[1]];
        let Some((at, zoom, turn)) = self.held(cx, fx, frame)? else { return Ok(false) };
        let h = cx.wh()[1] * zoom;
        let size = [own[0] / own[1] * (self.size * h), self.size * h];
        let mut mv = move_at(&self.keys, held, 0.0);
        mv.turn += self.turn + turn;
        let a = self.anchor_at(video);
        let a = [(if self.mirror { 1.0 - a[0] } else { a[0] } - 0.5) * size[0], (a[1] - 0.5) * size[1]];
        let map = compose(&move_matrix(mv, at, h), &[[1.0, 0.0, at[0] - a[0]], [0.0, 1.0, at[1] - a[1]]]);
        let k = (mv.scale * size[1]).min(own[1]) / size[1];
        let tile = size.map(|n| round(n * k).max(1) as u32);
        let index = clip.index(video, 0.0, 1.0, self.looped).map_err(|e| anyhow::anyhow!("{}: {e}", fx.what()))?;
        let mut part = laid::part(&clip, index, self.crop, tile, [0.5; 2], self.mirror);
        if !self.extend {
            part.source = clip.untagged();
            matte.loose = false;
        }
        let [x, y] = size.map(|n| n / 2.0);
        let corners = [[-x, -y], [x, -y], [x, y], [-x, y]];
        let laid = Laid { map, size, scale: mv.scale, edge: &self.edge, shadow: &self.shadow, outline: &corners, blend: "over", strength: s };
        let matte = post::Matte { source: matte, index };
        let grade = self.grade.as_ref().map(Grade::drawn);
        if self.extend {
            // where the video cuts it off it goes on, as far as the frame
            let deep = f64::from(part.crop[3] - part.crop[1]);
            let run_on = (SOFT * f64::from(part.size[1]) / deep).ceil().max(1.0) as u32;
            let op = laid.on([0, 0, cx.size[0], cx.size[1]], cx, part, Some(matte), grade, LEAST);
            out.push(Op::Vsticker(post::Vsticker { extend: Some(run_on), ..op }));
        } else {
            out.extend(laid.op(cx, part, Some(matte), grade, LEAST).map(Op::Vsticker));
        }
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        if let Place::Point { expr } = &self.at {
            out.push(Point { tail: String::new(), expr: expr.clone() });
        }
    }
}

/// The point of the video held on its place: one for good, or a track of it by the video's seconds.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Anchor {
    At([f64; 2]),
    Track(Vec<[f64; 3]>),
}

/// Where a cutout is held. `tr` is what carries it, found by [`super::links`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase")]
pub enum Place {
    Frame { at: [f64; 2] },
    Point { expr: String },
    /// A point of the table of entry `tr`.
    Table { at: [f64; 2], tr: Option<usize> },
    /// The playhead of the rewind of entry `tr`.
    Rewind { t: f64, tr: Option<usize> },
    /// The corner peeling from a sheet: the entry and which of its hollows (none: the sticker itself).
    Sticker { t: f64, tr: Option<(usize, Option<usize>)> },
    /// The corner of the cut's peel at `t`, `tr` of its transitions.
    Peel { t: f64, tr: Option<usize> },
    /// A hand of the cut's tear at `t`.
    Tear { t: f64, grip: usize, tr: Option<usize> },
}

/// How a cutout's colours are brought to the picture's.
#[derive(Debug, Clone, Deserialize)]
pub struct Grade {
    pub gain: f64,
    pub lift: f64,
    pub warm: f64,
    pub saturation: f64,
    pub toward: Rgb,
}

fn anchor(v: &Value, what: &str) -> Result<Value> {
    let Some(a) = v.as_array().filter(|a| a.first().is_some_and(Value::is_array)) else {
        return Ok(json!(chk::pair(v, what)?));
    };
    let rows: Option<Vec<&Vec<Value>>> = a.iter().map(|r| r.as_array().filter(|r| r.len() == 3)).collect();
    let Some(rows) = rows.filter(|r| r.len() >= 2) else {
        anyhow::bail!("{what} = {}: a track is [[video second, x, y], ...], two rows or more", v.repr());
    };
    let rows = rows.iter().map(|r| r.iter().map(|x| num(x, what, Any)).collect()).collect::<Result<Vec<Vec<f64>>>>()?;
    if rows.windows(2).any(|w| w[1][0] <= w[0][0]) {
        let seconds: Vec<f64> = rows.iter().map(|r| r[0]).collect();
        anyhow::bail!("{what}: a track's video seconds rise from row to row ({})", json!(seconds).repr());
    }
    Ok(json!(rows))
}

fn place(v: &Value, what: &str) -> Result<Value> {
    const RIDES: [&str; 5] = ["peel", "tear", "sticker", "table", "rewind"];
    let ride = v.as_object().and_then(|m| RIDES.into_iter().find(|k| m.contains_key(*k)).map(|k| (m, k)));
    let Some((m, kind)) = ride else { return chk::center(v, what) };
    let known: &[&str] = if kind == "tear" { &["tear", "grip"] } else { &[kind] };
    if chk::extra(m, known).is_some() {
        anyhow::bail!("{what} = {}: expected {{peel = <second>}}, {{tear = <second>, grip = 0 or 1}} or {{sticker = <second>}} (or {{table = \
                       [x, y]}}: a point of a table, or {{rewind = <second>}}: a rewind's playhead)", v.repr());
    }
    if kind == "table" {
        return Ok(json!({"mode": kind, "at": chk::pair(&m[kind], &format!("{what} table"))?, "tr": null}));
    }
    let grip = m.get("grip").cloned().unwrap_or(json!(0));
    let Some(grip) = grip.as_f64().filter(|g| *g == 0.0 || *g == 1.0) else {
        anyhow::bail!("{what}: grip = {}: 0 or 1, the tear's two hands", grip.repr());
    };
    Ok(json!({"mode": kind, "t": num(&m[kind], &format!("{what} {kind}"), Any)?, "grip": grip as i64, "tr": null}))
}

/// The least 8-bit code of a matte that counts as covered.
const LEAST: u32 = 5;
/// How far in from the edge of a video its matte is still soft, its px.
const SOFT: f64 = 4.0;
/// What warms a clip's red, green and blue at 1.
const WARM: [f32; 3] = [1.06, 1.015, 0.92];
/// Where a clip's own white paper begins, and over how much it goes toward the grade's colour.
const PAPER: [f32; 2] = [0.78, 0.1];

impl Cutout {
    /// The clip second a picture is held from at `t`, and the video's second it shows.
    fn clock(&self, fx: &Fx, t: f64, rate: f64) -> (f64, f64) {
        let (video, t0) = self.sync.map_or((self.start, fx.from), |[v, t]| (v, t));
        let t0 = np::rint(t0 * rate) / rate;
        let held = if self.fps <= 0.0 { t } else { t0 + ((t - t0) * self.fps + 1e-6).floor() / self.fps };
        (held, video + self.rate * (held - t0))
    }

    fn anchor_at(&self, video: f64) -> [f64; 2] {
        match &self.anchor {
            Anchor::At(p) => *p,
            Anchor::Track(rows) => {
                let of = |i: usize| rows.iter().map(|r| r[i]).collect::<Vec<_>>();
                let v = of(0);
                [np::interp1(video, &v, &of(1)), np::interp1(video, &v, &of(2))]
            }
        }
    }

    /// The pixel its anchor is held on, and the zoom and the turn of what carries it; None: something mkr-post draws no
    /// cutout on yet.
    fn held(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> Result<Option<([f64; 2], f64, f64)>> {
        let p = match &self.at {
            Place::Frame { at } => cx.place(*at),
            Place::Point { .. } => cx.point(fx, 0, frame)?.0,
            Place::Peel { tr: Some(i), .. } => cx.place(cx.reads.hold(*i, None, frame)?),
            Place::Tear { tr: Some(i), grip, .. } => cx.place(cx.reads.hold(*i, Some(*grip), frame)?),
            Place::Sticker { tr: Some((i, hollow)), .. } => {
                let of = cx.fxs[*i];
                let super::Body::Sheet(sheet) = &*of.body else { return Ok(None) };
                super::sheetdesk::Draw { cx, fx: of, sheet }.gripped(*hollow, frame)?
            }
            Place::Rewind { tr: Some(i), .. } => {
                let of = cx.fxs[*i];
                let super::Body::Rewind(r) = &*of.body else { return Ok(None) };
                r.grip(of, frame, cx.wh())
            }
            Place::Table { at, tr: Some(i) } => {
                let of = cx.fxs[*i];
                let super::Body::Sheet(sheet) = &*of.body else { return Ok(None) };
                return super::cup::point(cx, of, sheet, *at, frame).map(Some);
            }
            _ => return Ok(None),
        };
        Ok(Some((p, 1.0, 0.0)))
    }
}

impl Grade {
    fn drawn(&self) -> post::Grade {
        let warm = self.warm as f32;
        post::Grade {
            gain: self.gain as f32,
            saturation: self.saturation as f32,
            warm: WARM.map(|w| 1.0 + (w - 1.0) * warm),
            toward: f32s(self.toward),
            lift: self.lift as f32,
            paper: PAPER,
        }
    }
}
