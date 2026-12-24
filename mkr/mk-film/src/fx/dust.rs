//! A floor under dust that strokes are written in: the bands they clear, the banked edges, the specks they throw.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::np;
use mk_base::pyjson::{self, Repr};
use mk_base::rng::Rng;
use mkr_post::fx::{Op, dust as post};

use super::chk::{self, Any, Chk, Ge, In, num};
use super::{FrameFx, Fx, Plan, Spec, Point, f32s};
use super::parts::Rgb;
use super::run::{Film, Setup};

#[derive(Debug, Clone, Deserialize)]
pub struct Dust {
    pub floor: Floor,
    /// Each stroke's pieces: x0, y0, x1, y1, the clip second laid, whether it was ruled.
    pub segs: Vec<[f64; 6]>,
    pub band: f64,
    pub bank: f64,
    pub ridge: f64,
    pub ridge_band: f64,
    pub dust: Grain,
    pub boards: Boards,
    pub throw: Throw,
    pub breaths: Vec<Breath>,
    pub paper: Rgb,
    pub ink: Rgb,
    pub seed: i64,
}

impl Spec for Dust {
    const KEYS: &'static [&'static str] = &["band", "bank", "boards", "breaths", "dust", "floor", "ink", "objects",
        "paper", "ridge", "ridge_band", "seed", "strokes", "throw"];

    fn defaults() -> Value {
        json!({"band": 0.017, "bank": 0.0018, "ridge": 0.0042, "ridge_band": 0.008, "dust": {}, "boards": {}, "throw":
              {}, "breaths": [], "paper": "surface", "ink": "text", "seed": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        if !c.given("objects") {
            return Err(c.fail("`objects` is required: the figure the dust is kept off (object patterns)"));
        }
        c.objects("object patterns, a list or one")?;
        let none = Value::Null;
        let fl = table(c.spec.get("floor").unwrap_or(&none), &c.at("floor"), &["at", "size"])?;
        let (Some(at), Some(size)) = (fl.get("at"), fl.get("size")) else {
            return Err(c.fail("floor = {at = [x, y, z], size = [w, d]}: its middle and size (m, level)"));
        };
        let list = |v: &Value, what: &str, lim| v.as_array().into_iter().flatten().map(|v| num(v, what, lim)).collect::<Result<Vec<_>>>();
        let (at, size) = (list(at, &c.at("floor.at"), Any)?, list(size, &c.at("floor.size"), In(0.01, 1000.0))?);
        if at.len() != 3 || size.len() != 2 {
            return Err(c.fail("floor.at is [x, y, z] and floor.size [w, d]"));
        }
        c.set("floor", json!({"at": at, "size": size}));
        let segs = strokes(c)?;
        c.set("segs", json!(segs));
        c.out.shift_remove("strokes");
        c.nums(&[("band", In(0.0005, 0.2)), ("bank", In(0.0001, 0.05)), ("ridge", In(0.0001, 0.05)), ("ridge_band", In(0.0, 0.1))])?;
        part(c, "dust", json!({"density": 0.42, "vary": 0.6, "drift": 0.4, "cell": 0.0026, "speck": [0.0005, 0.0011]}), |d| {
            d.dotted(&[("density", In(0.0, 1.0)), ("vary", In(0.0, 1.0)), ("drift", In(0.01, 100.0)), ("cell", In(0.0002, 0.1))])?;
            let v = list(d.get("speck"), &d.at_dot("speck"), In(0.00005, 0.05))?;
            d.set("speck", json!(v));
            Ok(())
        })?;
        part(c, "boards", json!({"width": 0.33, "length": 1.7, "seam": 0.0021, "x0": null, "clear": [], "dim": 0.4}), |b| {
            b.dotted(&[("width", In(0.02, 10.0)), ("length", In(0.1, 100.0)), ("seam", In(0.0, 0.05))])?;
            if !b.is_none("x0") {
                b.dotted(&[("x0", Any)])?;
            }
            let what = b.at_dot("clear");
            let v = b.get("clear").as_array().into_iter().flatten().map(|p| list(p, &what, Any)).collect::<Result<Vec<_>>>()?;
            b.set("clear", json!(v));
            b.dotted(&[("dim", In(0.0, 1.0))])
        })?;
        part(c, "throw", json!({"every": 3, "reach": 0.05, "life": 0.3, "spread": 50.0}), |t| {
            let every = chk::whole(t.get("every"), &t.at_dot("every"), In(0.0, 1000.0))?;
            t.set("every", every);
            t.dotted(&[("reach", In(0.0, 1.0)), ("life", In(0.01, 5.0)), ("spread", In(0.0, 180.0))])
        })?;
        let br = c.get("breaths").as_array().cloned().unwrap_or_else(|| vec![Value::Null]);
        let mut out = Vec::with_capacity(br.len());
        for (i, e) in br.iter().enumerate() {
            let what = format!("{} breaths[{i}]", c.what);
            let alone = json!({"t": e});
            let m = table(if chk::is_num(e) { &alone } else { e }, &what, &["t", "rise", "fall", "keep", "drift"])?;
            if !m.contains_key("t") {
                return Err(c.fail(format_args!("breaths[{i}]: its clip second `t`")));
            }
            let mut b = c.sub(&format!("breaths[{i}]"), json!({"rise": 0.08, "fall": 0.35, "keep": 0.35, "drift": 0.3}), &m);
            b.dotted(&[("t", Ge(0.0)), ("rise", Ge(0.0)), ("fall", Ge(0.0)), ("keep", Ge(0.0)), ("drift", Ge(0.0))])?;
            out.push(Value::Object(b.out));
        }
        c.set("breaths", out);
        c.colour("paper")?;
        c.colour("ink")?;
        c.int("seed", In(0.0, f64::from(1 << 30))).map(drop)
    }
}

impl Plan for Dust {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s <= 0.0 {
            return Ok(true);
        }
        let mid = [self.floor.at[0], self.floor.at[1]];
        let world = self.corners().map(|c| [c[0] - mid[0], c[1] - mid[1]]);
        let mut seen = [[0.0; 2]; 4];
        for (j, p) in seen.iter_mut().enumerate() {
            *p = cx.point(fx, j, frame)?.0;
        }
        let inv = homography(&seen, &world);
        let laid = self.segs.iter().filter(|s| s[4] <= t + 1e-6);
        let segs: Vec<[f64; 6]> = laid.map(|s| [s[0] - mid[0], s[1] - mid[1], s[2] - mid[0], s[3] - mid[1], t - s[4], s[5]]).collect();
        let (mut lo, mut hi) = ([0.0; 2], [0.0; 2]);
        if !segs.is_empty() {
            let ends = |k: usize| segs.iter().flat_map(move |s| [s[k], s[k + 2]]);
            lo = std::array::from_fn(|k| ends(k).fold(f64::MAX, f64::min));
            hi = std::array::from_fn(|k| ends(k).fold(f64::MIN, f64::max));
        }
        let Film::Any(kept) = cx.film(fx) else { return Ok(false) };
        let Some(floor) = kept.downcast_ref::<Laid>() else { return Ok(false) };
        let (soft, blown) = self.softness(t);
        let (d, b) = (&self.dust, &self.boards);
        out.push(Op::Dust(post::Dust {
            layer: cx.figure(fx, 0, frame)?,
            inv: f32s(inv),
            half: f32s(self.floor.size.map(|v| v / 2.0)),
            segs: segs.into_iter().map(f32s).collect(),
            lo: f32s(lo),
            hi: f32s(hi),
            seams: floor.seams.clone(),
            specks: self.thrown(t, &floor.draws, mid),
            band: self.band as f32,
            bank: self.bank as f32,
            ridge: self.ridge as f32,
            ridge_band: self.ridge_band as f32,
            seam: b.seam as f32,
            dim: b.dim as f32,
            density: d.density as f32,
            vary: d.vary as f32,
            drift: d.drift as f32,
            cell: d.cell as f32,
            speck: f32s(d.speck),
            soft: soft as f32,
            blown: blown as f32,
            paper: f32s(self.paper),
            ink: f32s(self.ink),
            seed: (self.seed * 31 + fx.index as i64) as u32,
            s: s as f32,
        }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        let f = pyjson::float;
        let v = |[x, y, z]: [f64; 3]| format!("Vector(({}, {}, {}))", f(x), f(y), f(z));
        out.extend(self.corners().into_iter().enumerate().map(|(j, c)| Point { tail: format!("c{j}"), expr: v(c) }));
    }

    fn uses_figure(&self, _: &Fx) -> bool {
        true
    }

    fn prepare(&self, _: &Setup, _: &Fx) -> Result<Film> {
        let draws = if self.throw.every > 0 { Rng::new(self.seed * 7919 + 17).randoms(self.segs.len() * 2) } else { Vec::new() };
        Ok(Film::Any(Box::new(Laid { seams: self.seams(), draws })))
    }
}

const MOST_STROKES: usize = 4000;

#[derive(Debug, Clone, Deserialize)]
pub struct Floor {
    pub at: [f64; 3],
    pub size: [f64; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct Grain {
    pub density: f64,
    pub vary: f64,
    pub drift: f64,
    pub cell: f64,
    pub speck: [f64; 2],
}

#[derive(Debug, Clone, Deserialize)]
pub struct Boards {
    pub width: f64,
    pub length: f64,
    pub seam: f64,
    pub x0: Option<f64>,
    pub clear: Vec<[f64; 2]>,
    pub dim: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Throw {
    pub every: usize,
    pub reach: f64,
    pub life: f64,
    pub spread: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Breath {
    pub t: f64,
    pub rise: f64,
    pub fall: f64,
    pub keep: f64,
    pub drift: f64,
}

/// What of the floor is the same on every frame: the boards' seams about its middle, the random numbers of its specks.
struct Laid {
    seams: Vec<[f32; 4]>,
    draws: Vec<f64>,
}

impl chk::Table<'_> {
    /// How this kind's messages name a key of a table: `boards.width`.
    fn at_dot(&self, key: &str) -> String {
        format!("{}.{key}", self.what)
    }

    fn dotted(&mut self, keys: &[(&str, chk::Lim)]) -> Result<()> {
        for (k, lim) in keys {
            let v = num(self.get(k), &self.at_dot(k), *lim)?;
            self.set(k, v);
        }
        Ok(())
    }
}

fn table(v: &Value, what: &str, known: &[&str]) -> Result<chk::Map> {
    let Some(m) = v.as_object() else { anyhow::bail!("{what} = {}: a table", v.repr()) };
    let mut bad: Vec<&str> = m.keys().map(String::as_str).filter(|k| !known.contains(k)).collect();
    if !bad.is_empty() {
        let mut known = known.to_vec();
        bad.sort_unstable();
        known.sort_unstable();
        anyhow::bail!("{what}: unknown key(s) {} (known: {})", bad.join(", "), known.join(", "));
    }
    Ok(m.clone())
}

/// The table `key` over its defaults, checked by `f`.
fn part(c: &mut Chk, key: &str, defaults: Value, f: impl FnOnce(&mut chk::Table) -> Result<()>) -> Result<()> {
    let known: Vec<&str> = defaults.as_object().into_iter().flatten().map(|(k, _)| k.as_str()).collect();
    let m = table(c.get(key), &c.at(key), &known)?;
    let mut t = c.sub(key, defaults.clone(), &m);
    f(&mut t)?;
    c.set(key, t.out);
    Ok(())
}

fn strokes(c: &Chk) -> Result<Vec<[f64; 6]>> {
    let none = Value::Null;
    let v = c.spec.get("strokes").unwrap_or(&none);
    if v.is_string() {
        return Err(c.fail(format_args!("strokes {} was not read (a dust entry's strokes file is read by the project)", v.repr())));
    }
    let Some(list) = v.as_array().filter(|a| !a.is_empty() && a.len() <= MOST_STROKES) else {
        return Err(c.fail(format_args!("strokes: a list of {{t, p, rule}}, 1 to {MOST_STROKES}")));
    };
    let mut segs = Vec::new();
    for (i, s) in list.iter().enumerate() {
        let (Some(t), Some(p)) = (s.get("t"), s.get("p")) else {
            return Err(c.fail(format_args!("strokes[{i}]: a table {{t, p, rule}}")));
        };
        let nums = |v: &Value| v.as_array().and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>());
        let ts = nums(t).unwrap_or_default();
        let ps = p.as_array().and_then(|p| p.iter().map(|q| nums(q).filter(|q| q.len() >= 2)).collect::<Option<Vec<_>>>());
        let ps = ps.unwrap_or_default();
        if ps.len() != ts.len() || ps.len() < 2 {
            return Err(c.fail(format_args!("strokes[{i}]: as many times as points, at least two")));
        }
        if ts.windows(2).any(|w| w[1] - w[0] < -1e-9) {
            return Err(c.fail(format_args!("strokes[{i}]: its times go back")));
        }
        let rule = f64::from(s.get("rule").is_some_and(chk::truthy));
        for (p, t) in ps.windows(2).zip(ts.windows(2)) {
            let (a, b) = (&p[0], &p[1]);
            if (b[0] - a[0]).hypot(b[1] - a[1]) > 1e-7 {
                segs.push([a[0], a[1], b[0], b[1], t[0].max(t[1]), rule]);
            }
        }
    }
    Ok(segs)
}

/// The map that takes four points `src` to `dst`, its last number 1.
fn homography(src: &[[f64; 2]; 4], dst: &[[f64; 2]; 4]) -> [f64; 9] {
    let mut a = [[0.0; 9]; 8];
    for (j, ([x, y], [u, v])) in src.iter().zip(dst).enumerate() {
        a[2 * j] = [*x, *y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, *u];
        a[2 * j + 1] = [0.0, 0.0, 0.0, *x, *y, 1.0, -v * x, -v * y, *v];
    }
    for i in 0..8 {
        let p = (i..8).fold(i, |p, r| if a[r][i].abs() > a[p][i].abs() { r } else { p });
        a.swap(i, p);
        let row = a[i];
        for (r, other) in a.iter_mut().enumerate() {
            if r != i && row[i] != 0.0 {
                let k = other[i] / row[i];
                for c in i..9 {
                    other[c] -= k * row[c];
                }
            }
        }
    }
    std::array::from_fn(|i| if i == 8 { 1.0 } else { a[i][8] / a[i][i] })
}

impl Dust {
    fn corners(&self) -> [[f64; 3]; 4] {
        let ([x, y, z], [w, d]) = (self.floor.at, self.floor.size);
        let (l, r, f, b) = (x - w / 2.0, x + w / 2.0, y - d / 2.0, y + d / 2.0);
        [[l, f, z], [r, f, z], [r, b, z], [l, b, z]]
    }

    /// The boards' long seams, then their ends.
    fn seams(&self) -> Vec<[f32; 4]> {
        let b = &self.boards;
        let ([x, y, _], [w, d]) = (self.floor.at, self.floor.size);
        let x0 = b.x0.unwrap_or(x - w / 2.0);
        let first = x0 - b.width * ((x0 - (x - w / 2.0)) / b.width).ceil();
        let xs = np::arange(first, x + w / 2.0 + 1e-9, b.width);
        let (y0, y1) = (y - d / 2.0, y + d / 2.0);
        let mut rng = Rng::new(self.seed);
        let mut out: Vec<[f64; 4]> = xs.iter().map(|sx| [*sx, y0, *sx, y1]).collect();
        for sx in &xs[..xs.len().saturating_sub(1)] {
            let mut yy = y0 + rng.uniform(0.0, b.length) - b.length;
            while yy < y1 {
                if yy > y0 && !b.clear.iter().any(|[a, c]| *a <= yy && yy <= *c) {
                    out.push([*sx, yy, sx + b.width, yy]);
                }
                yy += b.length;
            }
        }
        out.into_iter().map(|[a, b, c, d]| f32s([a - x, b - y, c - x, d - y])).collect()
    }

    /// How far breaths have softened the bands by `t`, and how far they have blown the dust.
    fn softness(&self, t: f64) -> (f64, f64) {
        let (mut soft, mut drift) = (0.0, 0.0);
        for b in &self.breaths {
            let u = t - b.t;
            if u < -b.rise {
                continue;
            }
            let v = if u < 0.0 {
                if b.rise > 0.0 { 1.0 + u / b.rise } else { 1.0 }
            } else if u < b.fall {
                1.0 - (1.0 - b.keep) * u / b.fall
            } else {
                b.keep
            };
            soft += v;
            drift += v * b.drift;
        }
        (f64::min(soft, 1.0), f64::min(drift, 1.0))
    }

    /// The specks thrown from the strokes laid by `t`: where they are about the floor's middle, and what is left of each.
    fn thrown(&self, t: f64, draws: &[f64], mid: [f64; 2]) -> Vec<[f32; 3]> {
        let th = &self.throw;
        if th.every == 0 {
            return Vec::new();
        }
        let every = self.segs.iter().enumerate().step_by(th.every).filter(|(_, s)| s[4] <= t);
        every
            .map(|(i, s)| {
                let way = if s[5] > 0.0 { -1.0 } else { 1.0 };
                let a = ((draws[2 * i] * 2.0 - 1.0) * th.spread).to_radians();
                let dist = th.reach * (0.35 + 0.65 * draws[2 * i + 1]);
                let u = ((t - s[4]) / th.life).clamp(0.0, 1.0);
                let go = 1.0 - mk_base::tween::pow(1.0 - u, 3.0);
                f32s([s[2] + way * a.cos() * dist * go - mid[0], s[3] + a.sin() * dist * go - mid[1], 1.0 - u])
            })
            .collect()
    }
}
