//! `[[ring]]`: discs and bands that sweep out from a point and flip a vector picture to its look's `opposite` inside
//! them; where two overlap they cut back into each other. Grade A.

use super::spec::*;
use super::transition::Centre;
use anyhow::{Result, anyhow, bail};
use mk_base::palette::Palette;
use mk_base::pyjson::{Repr, float};
use mk_base::table::{self, Table};
use mk_base::tween;
use serde::Serialize;
use toml::Value;

#[derive(Clone, Debug, Serialize)]
pub struct Sweep {
    pub index: usize,
    /// Clip seconds it starts at, takes and is over by (a held one stays until the next starts).
    pub at: f64,
    pub dur: f64,
    pub until: f64,
    pub center: Centre,
    /// The band's width in frame heights.
    pub width: f64,
    pub hold: bool,
    pub ease: &'static str,
    /// The line along its front.
    pub edge: Option<Ring>,
}

/// A disc (`inner` 0) or a band on a frame, px.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Disc {
    pub c: [f64; 2],
    pub outer: f64,
    pub inner: f64,
    pub edge: Option<Ring>,
}

fn centre(v: &Value, what: &str) -> Result<Centre> {
    let floats: Option<Vec<f64>> = v.as_array().and_then(|a| a.iter().map(|x| table::number(x, "").ok()).collect());
    match (v, floats.as_deref()) {
        (Value::String(s), _) => Ok(Centre::Point { expr: s.clone() }),
        (_, Some(&[x, y])) => Ok(Centre::Frame { at: [x, y] }),
        (_, Some(&[x, y, z])) => Ok(Centre::Point { expr: format!("({}, {}, {})", float(x), float(y), float(z)) }),
        _ => bail!(
            "{what}: center = {}: expected [x, y] (frame fractions from the top left), [x, y, z] (a world point) or an \
             expression such as 'obj(\"boombox\").matrix_world.translation'",
            v.repr()
        ),
    }
}

fn edge(v: Option<&Value>, pal: &Palette, what: &str) -> Result<Option<Ring>> {
    let none = toml::Table::new();
    let tab = match v {
        Some(Value::Boolean(false)) => return Ok(None),
        None | Some(Value::Boolean(true)) => &none,
        Some(Value::Table(t)) if t.keys().all(|k| k == "color" || k == "width") => t,
        Some(v) => bail!("{what}: edge = {}: expected {{color, width}} or false", v.repr()),
    };
    let t = Table::new(tab, format!("{what}: edge"));
    let width = t.f64("width", 3.0)?;
    if width <= 0.0 {
        bail!("{what}: edge width must be positive");
    }
    let color = match t.get("color") {
        None => [1.0; 3],
        Some(v) => mk_base::colour::resolve_colour(v, pal).map(six).map_err(|e| anyhow!("{what}: edge {e}"))?,
    };
    Ok(Some(Ring { color, width }))
}

pub fn normalize(data: &toml::Table, pal: &Palette) -> Result<Vec<Sweep>> {
    let mut out = Vec::new();
    for (index, v) in entries(data, "ring").into_iter().enumerate() {
        let what = format!("ring {index}");
        let t = Table::of(v, what.as_str())?;
        t.only_sorted(&["at", "center", "dur", "width", "hold", "edge", "ease"])?;
        super::insert::needs(&t, &["at", "center"])?;
        let (dur, width) = (t.f64("dur", 0.6)?, t.f64("width", 0.25)?);
        if dur <= 0.0 || width <= 0.0 {
            return Err(t.fail("dur and width must be positive"));
        }
        let eases = ["out", "linear", "inout"];
        let ease = match t.get("ease") {
            None => "out",
            Some(v) => v.as_str().and_then(|s| eases.into_iter().find(|e| *e == s)).ok_or_else(|| {
                t.fail(format_args!("ease = {}: one of {}", v.repr(), eases.join(", ")))
            })?,
        };
        let at = t.f64_req("at")?;
        let center = centre(t.need("center")?, &what)?;
        let edge = edge(t.get("edge"), pal, &what)?;
        out.push(Sweep { index, at, dur, until: at + dur, center, width, hold: t.truthy("hold"), ease, edge });
    }
    out.sort_by(|a, b| a.at.total_cmp(&b.at));
    for k in 0..out.len() {
        if out[k].hold {
            out[k].until = out.get(k + 1).map_or(f64::INFINITY, |n| n.at);
        }
    }
    Ok(out)
}

/// The rings on the picture at clip second `t`.
pub fn live(rings: &[Sweep], t: f64) -> impl Iterator<Item = &Sweep> {
    rings.iter().filter(move |r| r.at <= t && t < r.until)
}

impl Sweep {
    fn eased(&self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self.ease {
            "linear" => u,
            "inout" => u * u * (3.0 - 2.0 * u),
            _ => 1.0 - tween::pow(1.0 - u, 2.0),
        }
    }

    /// What it covers at `t` on a `size` picture, its centre at `at` (shares of the frame).
    pub fn disc(&self, t: f64, at: [f64; 2], [w, h]: [f64; 2]) -> Disc {
        let c = [at[0] * w, at[1] * h];
        let far = [[0.0, 0.0], [0.0, h], [w, 0.0], [w, h]].iter().map(|p| (c[0] - p[0]).hypot(c[1] - p[1])).fold(0.0, f64::max);
        let band = self.width * h;
        let u = (t - self.at) / self.dur;
        if self.hold {
            let edge = self.edge.filter(|_| u < 1.0);
            return Disc { c, outer: self.eased(u) * far, inner: 0.0, edge };
        }
        let outer = self.eased(u) * (far + band);
        Disc { c, outer, inner: (outer - band).max(0.0), edge: self.edge }
    }
}
