//! A datamosh: a held picture carried along the cut's own motion in blocks, or along a made-up one, smeared over what comes
//! after it.

use std::sync::OnceLock;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::pyjson::{self, Repr};
use mkr_post::fx::pixelsort::Mask as PostMask;
use mkr_post::fx::{Op, mosh as post};

use super::chk::{self, Any, Chk, Ge, In, Map, num, whole};
use super::{FrameFx, Fx, Plan, Spec, At, Clock, Mask};
use super::flow::{Flow, Moves};
use super::run::{Film, Setup, once};

#[derive(Debug, Clone, Deserialize)]
pub struct Mosh {
    pub block: f64,
    pub flow: Option<Flow>,
    pub mask: Option<Mask>,
    pub hold: Option<Hold>,
    /// The cut's frame it holds.
    #[serde(default)]
    pub hold_frame: Option<i64>,
    pub clear: Vec<String>,
}

impl Spec for Mosh {
    const KEYS: &'static [&'static str] = &["block", "clear", "flow", "hold", "mask", "objects"];

    fn defaults() -> Value {
        json!({"block": 16.0, "flow": null, "mask": null, "hold": null, "clear": []})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.num("block", Ge(1.0))?;
        let f = flow(c.get("flow"), &c.what)?;
        c.set("flow", f);
        let v = c.get("clear");
        let one = std::slice::from_ref(v);
        const CLEARS: &[&str] = &["edges", "figure"];
        let items = match v {
            Value::Null | Value::Bool(false) => Some(&[][..]),
            Value::String(_) => Some(one),
            v => v.as_array().map(Vec::as_slice),
        };
        let ok = items.filter(|a| a.iter().all(|c| c.as_str().is_some_and(|c| CLEARS.contains(&c))));
        let Some(items) = ok else {
            return Err(c.fail(format_args!("clear = {}: one of {}, or a list of them", v.repr(), CLEARS.join(", "))));
        };
        let clear: Vec<&str> = CLEARS.iter().copied().filter(|k| items.iter().any(|c| c == k)).collect();
        let also = clear.contains(&"figure");
        c.set("clear", json!(clear));
        c.mask(also)?;
        let hold = c.get("hold");
        let hold = match hold.as_str().map(str::trim) {
            Some(p) if p.to_lowercase().ends_with(".png") => json!(p),
            Some(p) if !p.is_empty() => {
                return Err(c.fail(format_args!("hold = {}: a picture file a mosh holds is a PNG (mkr-post reads no other)", hold.repr())));
            }
            _ if hold.is_null() => Value::Null,
            _ => num(hold, &c.at("hold"), Ge(0.0))?.into(),
        };
        c.set("hold", hold);
        Ok(())
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        if let Some(t) = m["hold"].as_f64() {
            let g = clock.frame(t);
            if g < clock.frame0 || clock.last_frame.is_some_and(|l| g > l) {
                anyhow::bail!("fx {} (mosh): hold = {} s lies outside the clip", m["index"], pyjson::g(t));
            }
            m.insert("hold_frame".into(), g.into());
        }
        Ok(())
    }
}

impl Plan for Mosh {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let pure = self.flow.as_ref().is_some_and(|f| !f.add);
        let mut op = post::Mosh {
            id: fx.index as u32,
            frame,
            start: None,
            before: Vec::new(),
            steps: Vec::new(),
            flow: None,
            gw: 0,
            gh: 0,
            cols: Vec::new(),
            rows: Vec::new(),
            s: fx.share(cx.t(frame)),
            mask: None,
            plate: None,
            alpha: matches!(self.hold, Some(Hold::File(_))) || !self.clear.is_empty(),
            edges: self.clears("edges"),
            add: false,
            sweeps: Vec::new(),
        };
        if !(if pure { self.flowing(cx, fx, frame, &mut op)? } else { self.cut_motion(cx, fx, frame, &mut op)? }) {
            return Ok(false);
        }
        if let Some(m) = self.mask {
            op.mask = Some(PostMask { figure: cx.figure(fx, 0, frame)?, inside: m == Mask::Figure });
        }
        if let Some(Hold::File(p)) = &self.hold {
            op.plate = Some(cx.reads.file(p)?);
        }
        if self.clears("figure") {
            // the figure empties the held picture where it stands: on the frame a run starts on, for every frame since
            let from = if pure || frame > fx.f0.max(cx.first) { frame } else { fx.f0 };
            op.sweeps = (from..=frame).map(|g| Ok((g, cx.figure(fx, 0, g)?))).collect::<Result<_>>()?;
        }
        if pure && self.clears("figure") && self.late(cx, fx, frame) {
            // the figure empties it on every frame on the way
            for g in fx.f0..=frame {
                let mut on = op.clone();
                (on.frame, on.sweeps) = (g, vec![(g, cx.figure(fx, 0, g)?)]);
                if let Some(f) = &mut on.flow {
                    (f.fresh, f.carries) = (g == fx.f0, self.flow.as_ref().map_or(0, |f| f.steps));
                }
                if g > fx.f0 {
                    (on.start, on.before, on.plate) = (None, Vec::new(), None);
                }
                if g < frame {
                    on.s = 0.0;
                }
                out.push(Op::Mosh(on));
            }
            return Ok(true);
        }
        out.push(Op::Mosh(op));
        Ok(true)
    }

    fn sources(&self, fx: &Fx, at: &At, out: &mut Vec<i64>) -> Result<()> {
        let cut = self.flow.as_ref().is_none_or(|f| f.add);
        let sweeps = self.clears("figure");
        let mut add = |g: i64| {
            if !out.contains(&g) {
                out.push(g);
            }
        };
        if self.hold.is_none() {
            if cut {
                (fx.f0 - 1..=at.frame).for_each(add);
            } else {
                add(fx.f0);
                if sweeps {
                    (fx.f0 + 1..=at.frame).for_each(add);
                }
            }
        } else {
            self.hold_frame.into_iter().for_each(&mut add);
            if cut || sweeps {
                (fx.f0..=at.frame).for_each(add);
            } else {
                add(fx.f0);
            }
        }
        Ok(())
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        self.mask.is_some() || self.clears("figure")
    }

    fn holds(&self) -> bool {
        true
    }

    fn held(&self, fx: &Fx, frame: i64) -> bool {
        match self.hold {
            Some(_) => self.hold_frame == Some(frame),
            None => self.flow.is_some() || frame <= fx.f0,
        }
    }

    fn prepare(&self, s: &Setup, fx: &Fx) -> Result<Film> {
        let Some(f) = &self.flow else { return Ok(Film::None) };
        let moves = f.moves(s.out.size, self.block * s.px, s.px, fx.index as i64);
        Ok(Film::Any(Box::new(Carried { moves, set: OnceLock::new() })))
    }
}

/// A made-up motion: `{kind, amount, steps, jitter, stuck, seed, add}` and its kind's own key; none: the cut's own motion.
pub fn flow(v: &Value, what: &str) -> Result<Value> {
    if v.is_null() {
        return Ok(Value::Null);
    }
    const FLOWS: &[&str] = &["drift", "zoom", "swirl", "noise"];
    let kind = v.get("kind").and_then(Value::as_str).filter(|k| FLOWS.contains(k));
    let (Some(m), Some(kind)) = (v.as_object(), kind) else {
        anyhow::bail!("{what}: flow = {}: expected a table whose `kind` is one of {}", v.repr(), FLOWS.join(", "));
    };
    let mut defaults = json!({"kind": kind, "amount": 6.0, "steps": 12, "jitter": 0.25, "stuck": 0.3, "seed": 1, "add": false});
    let own = match kind {
        "drift" => ("angle", json!(0.0)),
        "noise" => ("size", json!(0.3)),
        _ => ("center", json!([0.5, 0.5])),
    };
    defaults[own.0] = own.1;
    let known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    if let Some(e) = chk::extra(m, &known) {
        anyhow::bail!("{what}: flow ({kind}): unknown keys {e} (known: {})", pyjson::sorted(&known));
    }
    let mut f = chk::over(defaults.clone(), m);
    let at = |k: &str| format!("{what} flow {k}");
    for (k, lim) in [("amount", In(-1080.0, 1080.0)), ("jitter", In(0.0, 4.0)), ("stuck", In(0.0, 1.0))] {
        f[k] = num(&f[k], &at(k), lim)?.into();
    }
    f["steps"] = whole(&f["steps"], &at("steps"), In(1.0, 500.0))?.into();
    f["seed"] = whole(&f["seed"], &at("seed"), Ge(0.0))?.into();
    if !f["add"].is_boolean() {
        anyhow::bail!("{what}: flow add = {}: true (the flow carried on top of the cut's own motion) or false", f["add"].repr());
    }
    match kind {
        "drift" => f["angle"] = num(&f["angle"], &at("angle"), Any)?.into(),
        "noise" => f["size"] = num(&f["size"], &at("size"), In(0.02, 4.0))?.into(),
        _ => f["center"] = json!(chk::pair(&f["center"], &at("center"))?),
    }
    Ok(f.into())
}

/// What a mosh holds, where it is not the frame before its span: the cut's frame at a second, or a picture file.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum Hold {
    At(f64),
    File(String),
}

/// A made-up motion as it is laid out, and once the mask has set it.
struct Carried {
    moves: Moves,
    set: OnceLock<(Moves, String)>,
}

fn unseen(fx: &Fx, g: i64) -> anyhow::Error {
    super::missing(format!("{}: frame {g} is not rendered", fx.what()))
}

impl Mosh {
    fn clears(&self, what: &str) -> bool {
        self.clear.iter().any(|c| c == what)
    }

    /// The made-up motion, its blocks off the mask's side at rest, and its file: a mask is read on the first frame drawn.
    fn moves<'a>(&self, cx: &'a FrameFx, fx: &Fx) -> Result<Option<&'a (Moves, String)>> {
        let Film::Any(kept) = cx.film(fx) else { return Ok(None) };
        let Some(kept) = kept.downcast_ref::<Carried>() else { return Ok(None) };
        once(&kept.set, || {
            let mut moves = kept.moves.clone();
            if let Some(m) = self.mask {
                moves.stay(&cx.reads.cover(cx.figure_name(fx, 0)?, fx.f0)?, m == Mask::Figure);
            }
            let path = cx.put(format_args!("moshflow-{}", fx.index), moves.floats())?;
            Ok((moves, path))
        }).map(Some)
    }

    /// Whether a run starts on `frame`, within its span.
    fn late(&self, cx: &FrameFx, fx: &Fx, frame: i64) -> bool {
        frame > fx.f0 && frame == cx.first
    }

    /// It starts from the cut's frame `g` as the effects before it leave it.
    fn starts(&self, cx: &FrameFx, fx: &Fx, g: i64, op: &mut post::Mosh) -> Result<()> {
        let (of, before) = cx.reached(fx, g)?;
        (op.start, op.before) = (cx.frame(of), before);
        Ok(())
    }

    /// The span's first frame (or the held one) carried along the made-up motion.
    fn flowing(&self, cx: &FrameFx, fx: &Fx, frame: i64, op: &mut post::Mosh) -> Result<bool> {
        // a run that starts later carries it all the way at once
        let late = self.late(cx, fx, frame);
        if (frame == fx.f0 || late) && !matches!(self.hold, Some(Hold::File(_))) && let Some(g) = self.hold_frame.or(late.then_some(fx.f0)) {
            self.starts(cx, fx, g, op)?;
            if op.start.is_none() {
                return Err(unseen(fx, g));
            }
        }
        let Some((moves, path)) = self.moves(cx, fx)? else { return Ok(false) };
        let carries = self.flow.as_ref().map_or(0, |f| f.steps) * if late { (frame - fx.f0 + 1) as u32 } else { 1 };
        op.flow = Some(post::Flow { moves: path.clone(), fresh: frame == fx.f0 || late, carries });
        (op.gw, op.gh, op.cols, op.rows) = (moves.gw, moves.gh, moves.cols.clone(), moves.rows.clone());
        Ok(true)
    }

    /// The held picture carried along the cut's own motion, frame by frame since the span's first.
    fn cut_motion(&self, cx: &FrameFx, fx: &Fx, frame: i64, op: &mut post::Mosh) -> Result<bool> {
        if cx.frame(frame).is_none() {
            return Err(unseen(fx, frame));
        }
        let mut taken = matches!(self.hold, Some(Hold::File(_)));
        if !taken {
            let g0 = match self.hold_frame {
                Some(g) => g,
                None if cx.frame(fx.f0 - 1).is_some() => fx.f0 - 1,
                None => fx.f0,
            };
            if g0 >= fx.f0 && cx.at_frame(g0).any(|e| e.index < fx.index) {
                // it holds that frame as the effects before it drew it: mkr-post takes it there and carries it on
                taken = frame >= g0 && (frame == g0 || g0 >= cx.first);
            }
            if !taken {
                self.starts(cx, fx, g0, op)?;
            }
        }
        let held = taken || op.start.is_some() || frame == fx.f0;
        let mut shape = None;
        if held {
            for g in fx.f0 + 1..=frame {
                if cx.frame(g - 1).is_some() && cx.frame(g).is_some() {
                    let m = cx.reads.motion(g, self.block * cx.px)?;
                    op.steps.push((g, m.path));
                    shape = Some((m.block, m.small, m.grid));
                }
            }
        }
        // before a step is taken the frame is one block
        let (block, small, [gw, gh]) = shape.unwrap_or((u32::MAX, cx.size, [1, 1]));
        // the block of each of the frame's columns and rows, on the small picture the motion is measured on
        let of = |n: u32, s: u32| (0..n).map(|x| ((f64::from(x) * (1.0 / (f64::from(n) / f64::from(s)))) as u32).min(s - 1) / block).collect::<Vec<_>>();
        (op.gw, op.gh) = (gw, gh);
        (op.cols, op.rows) = (of(cx.size[0], small[0]), of(cx.size[1], small[1]));
        if let Some((moves, path)) = self.moves(cx, fx)? {
            if op.steps.is_empty() {
                (op.gw, op.gh, op.cols, op.rows) = (moves.gw, moves.gh, moves.cols.clone(), moves.rows.clone());
            } else if (moves.gw, moves.gh) != (gw, gh) || moves.cols != op.cols || moves.rows != op.rows {
                anyhow::bail!("{}: its flow's blocks do not fall on the cut's motion's at this output's size (a `block` of whole \
                               quarter pixels: 16, 20, 32 at 1080)", fx.what());
            }
            let carries = self.flow.as_ref().map_or(0, |f| f.steps);
            op.flow = Some(post::Flow { moves: path.clone(), fresh: false, carries });
            op.add = true;
        }
        Ok(true)
    }
}
