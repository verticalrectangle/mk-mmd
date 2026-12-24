//! A character playing a worn prop (a guitar): `strum`, does the pick (or the finger) meet the strings on the beat, and
//! `prop_body`, does the prop stay out of the body.
//!
//! `strum` replays the project's own strum spec (`[perform.<cast>] strum`) on its timeline and measures the scene against
//! it, in the prop's frame: the pick rides the wrist, so the arm's reach is in the numbers.

use anyhow::{Result, anyhow, bail};
use glam::{DMat4, DVec3};
use mk_base::np::{interp1, linspace, mean, median, percentile, py_round, std};
use mk_base::project::Project;
use mk_base::pyjson::{Repr, from_toml};
use mk_build::fretting::{self as fr, Neck};
use mk_build::strum::{self as sm, PickNote, Pluck, Stroke, Technique};
use mk_build::lanes;
use rayon::prelude::*;
use serde_json::{Value, json};

use super::context::{Context, Table, argmax, list, number, round, text};
use super::hands::bodies_on;
use super::need::{MeshAsk, Need, Region, Skin, posed_shapes};
use super::{Compute, Run};

pub const TRUNK: [&str; 9] = ["upper_body", "upper_body2", "lower_body", "neck", "head", "leg.L", "leg.R", "knee.L", "knee.R"];

/// What plays: the cast member, the strum specs of the hand, the prop.
pub struct Player {
    pub cast: String,
    pub specs: Vec<Table>,
    pub prop: String,
    /// The strum hand, `L` or `R`, and the other.
    pub side: String,
    pub other: &'static str,
    /// `[pose.<cast>.hands.<other>]`: the fretting hand.
    pub fretting: Table,
}

fn table(v: Option<&toml::Value>) -> Table {
    v.map(from_toml).and_then(|v| if let Value::Object(o) = v { Some(o) } else { None }).unwrap_or_default()
}

impl Player {
    pub fn of(p: &Project, args: &Table, metric: &str) -> Result<Player> {
        let cast = match text(args, "cast") {
            Some(c) => c.to_owned(),
            None => {
                let mut all = p.entries("cast").filter_map(|c| c.get("name")?.as_str());
                match (all.next(), all.next()) {
                    (Some(one), None) => one.to_owned(),
                    _ => bail!("strum: say which cast member (cast = \"...\")"),
                }
            }
        };
        let spec = p.data.get("perform").and_then(|t| t.get(&cast)).and_then(|t| t.get("strum"));
        let specs: Vec<Table> = match spec {
            Some(toml::Value::Array(a)) if !a.is_empty() => a.iter().map(|s| table(Some(s))).collect(),
            Some(toml::Value::Table(t)) if !t.is_empty() => vec![table(spec)],
            _ => bail!("strum: [perform.{cast}] has no strum"),
        };
        let side = text(args, "hand").unwrap_or("R").to_owned();
        let specs: Vec<Table> = specs.into_iter().filter(|s| text(s, "hand").unwrap_or("R") == side).collect();
        let Some(first) = specs.first() else { bail!("strum: [perform.{cast}] strums no {side} hand") };
        let prop = text(first, "prop").ok_or_else(|| anyhow!("{metric}: the strum spec names no `prop`"))?.to_owned();
        let other = if side == "R" { "L" } else { "R" };
        let hands = p.data.get("pose").and_then(|t| t.get(&cast)).and_then(|t| t.get("hands"));
        let fretting = table(hands.and_then(|h| h.get(other)));
        Ok(Player { cast, specs, prop, side, other, fretting })
    }

    /// Whether the other hand holds the prop.
    pub fn frets(&self) -> bool {
        text(&self.fretting, "grip").is_some_and(|g| g.split(':').next() == Some(&self.prop))
    }

    pub fn pick<'a>(&self, args: &'a Table) -> String {
        text(args, "pick").map_or_else(|| format!("{}_pick", self.prop), str::to_owned)
    }

    /// The [audio] hits a notes lane reads; `None` for notes written out.
    pub fn lane_hits(&self, p: &Project, metric: &str) -> Result<Option<Table>> {
        if self.fretting.get("notes").and_then(|n| n.get("lane")).is_none_or(Value::is_null) {
            return Ok(None);
        }
        let file = p.data.get("audio").and_then(|a| a.get("hits")).and_then(toml::Value::as_str);
        let file = file.ok_or_else(|| anyhow!("{metric}: the notes lane reads the [audio] hits file, and the project names none"))?;
        lanes::load(&p.path(file)).map(Some).map_err(|e| anyhow!("{metric}: {e:#}"))
    }

    /// The bass line of the other hand's `notes`, each note on the strum axis.
    fn picked(&self, p: &Project, neck: &Neck, entry: &Table) -> Result<Vec<PickNote>> {
        let at = format!("[pose.{}.hands.{}]", self.cast, self.other);
        let Some(spec) = self.fretting.get("notes").filter(|n| !n.is_null()) else {
            bail!("strum: rhythm = \"notes\" picks the bass line of {at} notes, which has none");
        };
        if !self.frets() {
            bail!("strum: the fretting hand {at} does not grip {}", self.prop.repr());
        }
        let hits = self.lane_hits(p, "strum")?;
        let (placed, _, _) = fr::line(spec, neck, hits.as_ref(), fr::MOVE).map_err(|e| anyhow!("strum: {at} {e:#}"))?;
        sm::pick_notes(&placed, neck, entry)
    }

    pub fn picking(&self) -> bool {
        self.specs.iter().any(sm::picking)
    }

    /// Every stroke of the specs, replayed on their timeline, in time order.
    /// The frames its specs play in, a second more on both sides.
    pub fn spans(&self, p: &Project) -> Vec<[i64; 2]> {
        let at = |s: &Table, k: &str, none: f64| s.get(k).and_then(Value::as_f64).map_or(none, |t| p.frame(t));
        let span = |s: &Table| [(at(s, "from", f64::MIN) - p.fps).floor() as i64, (at(s, "to", f64::MAX) + p.fps).ceil() as i64];
        self.specs.iter().map(span).collect()
    }

    pub fn strokes(&self, p: &Project, technique: Technique, neck: &Neck, entry: &Table) -> Result<Vec<Stroke>> {
        let path = p.path(text(&self.specs[0], "timeline").unwrap_or("audio/timeline.json"));
        let timeline = mk_base::pyjson::read(&path).map_err(|e| anyhow!("strum: the timeline {} cannot be read: {e:#}", path.display()))?;
        let picked = if self.picking() { Some(self.picked(p, neck, entry)?) } else { None };
        let mut out = Vec::new();
        for s in &self.specs {
            let own = sm::plan(s, technique, &timeline, Some(p.duration), picked.as_deref(), Some(&self.specs[0]));
            out.extend(own.map_err(|e| anyhow!("strum: {e:#}"))?);
        }
        out.sort_by(|a, b| a.t.total_cmp(&b.t));
        Ok(out)
    }
}

/// The card's grip entries a player needs: the strum's by name, the neck.
pub fn entries<'u>(uses: &'u Value, name: &str) -> Option<(&'u Table, &'u Table)> {
    let all = || uses["grip"].as_array().into_iter().flatten().filter_map(Value::as_object);
    let last = |f: &dyn Fn(&Table) -> bool| all().filter(|g| f(g)).last();
    Some((last(&|g| text(g, "name") == Some(name))?, all().find(|g| text(g, "type") == Some("neck"))?))
}

pub fn vector(t: &Table, key: &str) -> Result<DVec3> {
    let v: Option<Vec<f64>> = t.get(key).and_then(Value::as_array).and_then(|a| a.iter().map(Value::as_f64).collect());
    v.filter(|v| v.len() == 3).map(|v| DVec3::from_slice(&v)).ok_or_else(|| anyhow!("{}", key.repr()))
}

/// Where the pick's tip is in the prop's frame on each frame.
pub fn pick_tips(prop: &[DMat4], pick: &[DMat4], rows: &[usize], tip: f64) -> Vec<DVec3> {
    rows.iter().map(|&r| prop[r].inverse().transform_point3(pick[r].transform_point3(DVec3::new(tip, 0.0, 0.0)))).collect()
}

/// A path of points at a time between frames.
pub fn at_time(t: f64, ts: &[f64], p: &[DVec3]) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|c| interp1(t, ts, &p.iter().map(|p| p[c]).collect::<Vec<_>>())))
}

/// The first time near `t` that `u` passes `level` moving the way `dir`.
pub fn crossing(ts: &[f64], u: impl Fn(usize) -> f64, level: f64, dir: f64, t: f64, span: f64) -> Option<f64> {
    let near: Vec<usize> = (0..ts.len()).filter(|&k| ts[k] >= t - span && ts[k] <= t + span).collect();
    near.split_last()?.1.iter().find_map(|&k| {
        let (a, b) = (u(k), u(k + 1));
        ((a - level) * dir <= 0.0 && 0.0 < (b - level) * dir).then(|| ts[k] + (level - a) / (b - a) * (ts[k + 1] - ts[k]))
    })
}

fn to_segment(p: DVec3, [a, b]: [DVec3; 2]) -> f64 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0);
    (p - (a + t * ab)).length()
}

/// A stroke of the plan as the scene plays it.
struct Played {
    t: f64,
    down: bool,
    accent: bool,
    mm: f64,
    error: Option<f64>,
    string: Option<i64>,
    finger: Option<Pluck>,
}

fn finger_name(f: Pluck) -> &'static str {
    match f {
        Pluck::Index => "index",
        Pluck::Middle => "middle",
    }
}

impl Played {
    fn row(&self) -> Value {
        let mut r = json!({
            "t": self.t, "dir": if self.down { 1 } else { -1 }, "accent": self.accent, "dist_mm": self.mm, "error_ms": self.error,
        });
        if let Some(s) = self.string {
            r["string"] = json!(s);
        }
        if let Some(f) = self.finger {
            r["finger"] = json!(finger_name(f));
        }
        r
    }
}

/// The strokes played with the fingers: on each frame near a stroke the plucking finger's skin nearest the string's axis;
/// the crossing is when that skin passes the axis the stroke's way, the distance its gap to the string then.
fn plucked(sk: &Skin, place: &[DMat4], prop: &[DMat4], rows: &[usize], ts: &[f64], strokes: &[Stroke], neck: &Neck, across: DVec3) -> Result<Vec<Played>> {
    let mut out = Vec::new();
    for s in strokes.iter().filter(|s| ts[0] <= s.t && s.t <= ts[ts.len() - 1]) {
        let (Some(finger), Some(string)) = (s.finger, s.string) else { continue };
        let name = finger_name(finger);
        let region = sk.regions.iter().position(|r| r == name).map_or(-2, |r| r as i32);
        let own: Vec<usize> = (0..sk.region.len()).filter(|&v| sk.region[v] == region).collect();
        if own.is_empty() {
            bail!("strum: no skin of the {name} finger's last phalanx was sampled");
        }
        let g = neck.string(string)?;
        let e = (g.bridge - g.nut).normalize();
        let ux = (across - across.dot(e) * e).normalize();
        let near: Vec<usize> = (0..ts.len()).filter(|&k| ts[k] >= s.t - 0.12 && ts[k] <= s.t + 0.12).collect();
        let at: Vec<(f64, f64)> = near.iter().map(|&k| {
            let m = prop[rows[k]].inverse() * place[rows[k]];
            let posed = sk.posed(rows[k]);
            let mut best = (0.0, f64::INFINITY);
            for &v in &own {
                let p = m.transform_point3(DVec3::from_array(posed[v].map(f64::from))) - g.nut;
                let off = p - p.dot(e) * e;
                let gap = off.length() - g.radius;
                if gap < best.1 {
                    best = (off.dot(ux), gap);
                }
            }
            best
        }).collect();
        let mut cross = None;
        for (m, w) in at.windows(2).enumerate() {
            if w[0].0 * s.dir() <= 0.0 && 0.0 < w[1].0 * s.dir() {
                let x = w[0].0 / (w[0].0 - w[1].0);
                cross = Some((ts[near[m]] + x * (ts[near[m + 1]] - ts[near[m]]), w[0].1 + x * (w[1].1 - w[0].1)));
                break;
            }
        }
        let gap = cross.map_or_else(|| at.iter().map(|a| a.1).fold(f64::INFINITY, f64::min), |c| c.1);
        out.push(Played {
            t: py_round(s.t, 3),
            down: s.down,
            accent: s.accent,
            mm: py_round(gap.max(0.0) * 1000.0, 2),
            error: cross.map(|c| py_round((c.0 - s.t) * 1000.0, 1)),
            string: Some(string),
            finger: Some(finger),
        });
    }
    Ok(out)
}

pub fn strum<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let p = ctx.need("strum: needs a project (its [perform.<cast>] strum spec and timeline)")?;
    let who = Player::of(p, args, "strum")?;
    let pick = who.pick(args);
    need.uses(&who.prop);
    need.object(&who.prop);
    need.object(&pick);
    // The card may play it with the fingers: their last phalanges.
    let skin = if text(&who.specs[0], "technique") == Some("pick") {
        None
    } else {
        let (arm, _) = ctx.cast(&Table::from_iter([("cast".to_owned(), json!(who.cast))]))?;
        let region = |f: &str| Region { name: f.into(), bones: vec![format!("{f}3.{}", who.side)], stop: vec![format!("?{f}_tip.{}", who.side)] };
        need.bones::<&str>(&arm, []);
        Some((need.skin_in(&arm, vec![region("index"), region("middle")], who.spans(p)), arm))
    };
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let Some((entry, neck)) = entries(data.uses(&who.prop)?, text(&who.specs[0], "grip").unwrap_or("strum")) else {
            bail!("strum: prop {} needs use.grip entries `strum` and one of type neck", who.prop.repr());
        };
        let neck = Neck::read(neck)?;
        let technique = sm::technique(&who.specs[0], Some(entry)).map_err(|e| anyhow!("strum: {e:#}"))?;
        let (a, c, n) = (vector(entry, "along")?, vector(entry, "across")?, vector(entry, "normal")?);
        let centre = vector(entry, "center")?;
        let tip = entry.get("pick").and_then(|p| p["tip"].as_f64()).unwrap_or(0.008);
        let tip = number(args, "tip", tip)?;
        let count = neck.strings.len() as i64;
        let along = centre.dot(a);
        let sigma = (neck.string_point(1, along)? - neck.string_point(count, along)?).dot(c).abs() / 2.0;
        let ts: Vec<f64> = run.frames.iter().map(|&f| p.time(f as f64)).collect();
        let prop = data.object(&who.prop)?;
        let tips = pick_tips(prop, data.object(&pick)?, run.rows, tip);
        let u: Vec<f64> = tips.iter().map(|t| (*t - centre).dot(c)).collect();
        let h: Vec<f64> = tips.iter().map(|t| (*t - centre).dot(n)).collect();
        let picking = who.picking();
        let mut strokes = who.strokes(p, technique, &neck, entry)?;
        let fingers = technique == Technique::Fingers;
        let times: Vec<f64> = who.specs[0].get("windmill").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect();
        if !times.is_empty() && !fingers {
            // The strokes a windmill goes round instead of: not played.
            let dur = number(&who.specs[0], "windmill_dur", 0.5)?;
            sm::windmilled(&strokes, &times, dur).1.into_iter().for_each(|i| strokes[i].ghost = true);
        }
        if ts.is_empty() {
            bail!("strum: no frames");
        }
        let mut rows: Vec<Played> = Vec::new();
        if fingers {
            let Some((sk, arm)) = &skin else { bail!("strum: the fingers were not sampled (the spec says technique = \"pick\")") };
            rows = plucked(data.skin(*sk)?, &data.arm(arm)?.place, prop, run.rows, &ts, &strokes, &neck, c)?;
        }
        for s in strokes.iter().filter(|s| !fingers && !s.ghost && ts[0] <= s.t && s.t <= ts[ts.len() - 1]) {
            let (c0, w0) = sm::geometry(s, sigma);
            // The first string's near side (a picked string's own).
            let cross = crossing(&ts, |k| u[k], c0 - s.dir() * w0, s.dir(), s.t, 0.12);
            let at = at_time(cross.unwrap_or(s.t), &ts, &tips);
            let ends = |g: &fr::StringLine| [g.nut, g.bridge];
            let d = match s.string {
                None => neck.strings.iter().map(|g| to_segment(at, ends(g))).fold(f64::INFINITY, f64::min),
                Some(own) => {
                    // Of notes sounded together: the string the pick meets first.
                    let first = s.strings.as_ref().and_then(|v| if s.down { v.first() } else { v.last() }).copied().unwrap_or(own);
                    to_segment(at, ends(neck.string(first)?))
                }
            };
            rows.push(Played {
                t: py_round(s.t, 3),
                down: s.down,
                accent: s.accent,
                mm: py_round(d * 1000.0, 2),
                error: cross.map(|x| py_round((x - s.t) * 1000.0, 1)),
                string: s.string,
                finger: None,
            });
        }
        if rows.is_empty() {
            bail!("strum: no stroke of the spec falls inside the checked frames");
        }
        let which = text(args, "strokes").unwrap_or(if picking { "all" } else { "down" });
        let want: Vec<&Played> = rows.iter().filter(|r| which != "down" || r.down).collect();
        if want.is_empty() {
            bail!("strum: strokes = \"down\" selects no stroke (every stroke goes up: give strokes = \"all\")");
        }
        let missed: Vec<f64> = rows.iter().filter(|r| r.error.is_none()).map(|r| r.t).collect();
        let err: Vec<f64> = rows.iter().filter_map(|r| r.error).collect();
        let mut timing = Table::new();
        if !err.is_empty() {
            let far: Vec<f64> = err.iter().map(|e| e.abs()).collect();
            timing.insert("mean_ms".into(), round(mean(&err), 1));
            timing.insert("median_ms".into(), round(median(&err), 1));
            timing.insert("p95_abs_ms".into(), round(percentile(&far, 95.0), 1));
            timing.insert("max_abs_ms".into(), round(far.iter().copied().fold(0.0, f64::max), 1));
            timing.insert("std_ms".into(), round(std(&err), 1));
        }
        let value = |r: &Played| if r.error.is_some() { r.mm } else { r.mm.max(50.0) };
        let k = argmax(want.iter().map(|r| value(r)));
        let mut worst = want.clone();
        worst.sort_by(|a, b| b.mm.total_cmp(&a.mm));
        let range = |v: &[f64]| {
            let (lo, hi) = v.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)));
            json!([py_round(lo * 1000.0, 1), py_round(hi * 1000.0, 1)])
        };
        let mut d = Table::new();
        d.insert("technique".into(), json!(if fingers { "fingers" } else { "pick" }));
        d.insert("at_frame".into(), json!(mk_base::np::rint(p.frame(want[k].t)) as i64));
        d.insert("strokes".into(), json!(rows.len()));
        d.insert("down".into(), json!(rows.iter().filter(|r| r.down).count()));
        d.insert("missed".into(), json!(missed.len()));
        d.insert("timing".into(), Value::Object(timing));
        d.insert("ghost".into(), json!(strokes.iter().filter(|s| s.ghost).count()));
        d.insert("sigma_mm".into(), round(sigma * 1000.0, 1));
        d.insert("worst".into(), json!(worst.iter().take(5).map(|r| r.row()).collect::<Vec<_>>()));
        d.insert("missed_strokes".into(), json!(&missed[..missed.len().min(8)]));
        if fingers {
            let n = |f: Pluck| rows.iter().filter(|r| r.finger == Some(f)).count();
            d.insert("fingers".into(), json!({"index": n(Pluck::Index), "middle": n(Pluck::Middle)}));
        } else {
            d.insert("tip_range_mm".into(), json!({"u": range(&u), "h": range(&h)}));
        }
        if picking {
            let mut s: Vec<i64> = rows.iter().filter_map(|r| r.string).collect();
            s.sort_unstable();
            s.dedup();
            d.insert("picked_strings".into(), json!(s));
        }
        Ok((value(want[k]), d))
    }))
}

pub fn prop_body<'a>(args: &'a Table, ctx: &'a Context<'a>, need: &mut Need) -> Result<Compute<'a>> {
    let (arm, rig) = ctx.cast(args)?;
    let Some(rig) = rig else { bail!("prop_body: needs the model's rig.json (cast with rig/asset, or rig = path)") };
    let prop = text(args, "prop").ok_or_else(|| anyhow!("prop_body: give `prop`"))?;
    let bones = list(args, "bones");
    let bones: Vec<&str> = if bones.is_empty() { TRUNK.to_vec() } else { bones.iter().map(String::as_str).collect() };
    let (shapes, wanted) = bodies_on(&rig, &arm, &bones);
    if shapes.items.is_empty() {
        bail!("prop_body: the model has no collision bodies on {}", wanted.repr());
    }
    need.bones(&arm, shapes.sources.iter().map(|s| s.2.as_str()));
    let frame = args.get("frame").and_then(Value::as_f64).map(|f| f as i64);
    let mesh = need.mesh(MeshAsk { objects: vec![], props: vec![prop.to_owned()], exclude: list(args, "exclude"), frame });
    need.object(prop);
    Ok(Box::new(move |run: &mut Run| {
        let data = run.data();
        let m = data.mesh(mesh)?;
        let all = &m.vertices;
        if all.is_empty() {
            bail!("prop_body: {} has no geometry at the frame it is read at (hidden there, or all of it excluded): give `frame`, \
                   one where it is in the picture", prop.repr());
        }
        let n = (number(args, "samples", 4000.0)? as usize).min(all.len());
        let inv = m.roots[0].1.inverse();
        let own: Vec<DVec3> = linspace(0.0, all.len() as f64 - 1.0, n).into_iter().map(|i| inv.transform_point3(all[i as usize])).collect();
        let place = data.object(prop)?;
        let riders = data.riders(&shapes.sources, run.rows)?;
        let deep: Vec<(f64, usize, usize)> = run.rows.par_iter().enumerate().map(|(k, &row)| {
            let world = posed_shapes(&shapes, &riders, k, row);
            let mut best = (f64::NEG_INFINITY, 0, 0);
            for (i, p) in own.iter().enumerate() {
                let x = place[row].transform_point3(*p).to_array();
                for (s, shape) in world.iter().enumerate() {
                    let d = shape.depth(x, 0.0).0;
                    if d > best.0 {
                        best = (d, i, s);
                    }
                }
            }
            best
        }).collect();
        let k = argmax(deep.iter().map(|d| d.0));
        let mm: Vec<f64> = deep.iter().map(|d| (d.0 * 1000.0).max(0.0)).collect();
        let body = |s: usize| shapes.labels[s].model.and_then(|m| rig.rig.bodies[m].bone.clone()).unwrap_or_default();
        let mut bodies: Vec<String> = (0..shapes.items.len()).map(body).collect();
        bodies.sort_unstable();
        bodies.dedup();
        let mut d = Table::new();
        d.insert("at_frame".into(), json!(run.frames[k]));
        d.insert("into".into(), json!(format!("body:{}", body(deep[k].2))));
        d.insert("vertex".into(), json!(deep[k].1));
        d.insert("p95_mm".into(), round(percentile(&mm, 95.0), 2));
        d.insert("frames_over_3mm".into(), json!(mm.iter().filter(|m| **m > 3.0).count()));
        d.insert("vertices".into(), json!(own.len()));
        d.insert("bodies".into(), json!(bodies));
        Ok((mm[k], d))
    }))
}
