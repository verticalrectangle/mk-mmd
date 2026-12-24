//! craft: lines of lyrics made by hand and laid on the picture (docs/design.md: Text, Craft type): label tape, masking
//! tape written on, a die-cut sticker, cut paper, a brush (crafttype). A [`Unit`] is painted once at rest and kept;
//! each frame lays it by one map with its soft shadow under it, its ink as far as the pen has come, a corner of it peeled
//! back, or smeared off by a thumb. The planner (mk-film's `craft`) says which units, where and how.

mod mask;
mod paint;
pub mod unit;

use std::sync::Arc;

use anyhow::Result;
use mk_base::rng::Rng;
use serde::{Deserialize, Deserializer};

use super::figure::{self, Shadow, plane_bytes};
use super::plan::{Plan, values};
use super::recipe::{self, Past, Step};
use super::{Ctx, Decoded, Drawn, Effect, masked, pieces};
use unit::Unit;

#[derive(Debug, Clone, Deserialize)]
pub struct Craft {
    /// Laid one over another, in order.
    pub laid: Vec<Laid>,
}

/// A unit as a frame shows it.
#[derive(Debug, Clone, Deserialize)]
pub struct Laid {
    #[serde(deserialize_with = "shared")]
    pub unit: Arc<Unit>,
    /// The map [a, b, x, c, d, y] from px round the unit's middle to the frame's.
    pub m: [f64; 6],
    pub alpha: f64,
    #[serde(default)]
    pub shadow: Option<Shadow>,
    /// How far its ink is laid: words whole and the share of the next.
    pub reveal: f64,
    #[serde(default)]
    pub peel: Option<Peel>,
    /// How far across a thumb has smeared it off, 0..1.
    #[serde(default)]
    pub wipe: Option<f64>,
}

/// A corner peeled back `fold` of the way along the diagonal (which corner: 0 or 1 across and down).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct Peel {
    pub fold: f64,
    pub corner: [f64; 2],
}

fn shared<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<Unit>, D::Error> {
    Unit::deserialize(d).map(Arc::new)
}

/// How wide the pen's or the brush's front is, in the order's units.
const SOFT: f64 = 0.025;
/// The coverage from which a px counts as the unit's.
const THERE: f32 = 0.02;
/// The roll's radius, a share of the unit's shorter side.
const ROLL: f64 = 0.18;

impl Unit {
    /// The kept planes of the unit at rest, painted when they are not there yet.
    fn rest(&self, p: &mut Plan, cx: &Ctx) -> Result<()> {
        let size = self.shown();
        let planes = [("rest", size), ("ink", size), ("order", size)];
        p.keep_all(cx, &planes[..if self.written() { 3 } else { 1 }], &self.key, |p| self.paint(p))
    }

    /// The unit with its ink laid as far as `reveal`; the plane it is in.
    fn revealed(&self, p: &mut Plan, reveal: f64) -> &'static str {
        if !self.written() || reveal <= 0.0 {
            return "rest";
        }
        let marks = self.marks();
        let i = reveal as usize;
        // up to where it is laid: `share` of the way from the last word's mark (none: where the order begins) to the next's
        let (from, to, share) = match marks.get(i) {
            Some(to) => (if i > 0 { marks[i - 1] } else { -1.0 }, *to, reveal.fract()),
            None => (-1.0, 1e6, 1.0),
        };
        p.plane("shown", self.shown(), &["rest", "ink", "order"], values([("last", from), ("next", to), ("share", share), ("soft", SOFT)]),
                "let o = order(p);
                 let begin = select(o.y, last, last >= 0.0);
                 let k = ink(p) * clamp((begin + share * (next - begin) - o.x) / soft + 0.5, 0.0, 1.0);
                 return k + rest(p) * (1.0 - k.w);");
        "shown"
    }

    /// The box of what it covers, all of it laid; None: nothing.
    fn bounds(&self, cx: &mut Ctx) -> Result<Option<[u32; 4]>> {
        if let Some(b) = cx.res.boxes.lock().unwrap().get(&self.key) {
            return Ok(*b);
        }
        let size @ [w, h] = self.shown();
        let mut p = Plan::default();
        self.rest(&mut p, cx)?;
        let all = self.revealed(&mut p, f64::MAX);
        let cover = cx.scratch("craft.cover", plane_bytes(w, h));
        p.give("cover", cover.clone(), size);
        p.plane("cover", size, &[all], Vec::new(), format!("return vec4<f32>({all}(p).w);"));
        p.run_aside(cx, &[], &[])?;
        let b = cx.scratch("craft.box", 16);
        let mut sub = Ctx { gpu: cx.gpu, enc: &mut *cx.enc, w, h, src: cx.src, dst: cx.dst, lut: cx.lut, levels: cx.levels, res: cx.res,
                            stamps: None, staged: cx.staged };
        masked::bbox_into(&mut sub, &cover, THERE, &b);
        let got: Vec<u32> = bytemuck::pod_collect_to_vec(&sub.read_back(&b, 16)?);
        let found = (got[2] > 0).then(|| [w - got[0], h - got[1], got[2], got[3]]);
        cx.res.boxes.lock().unwrap().insert(self.key.clone(), found);
        Ok(found)
    }

    /// The plane `tile` with a corner peeled back: the lifted part rolls over a cylinder whose axis lies on the line it
    /// has come to, its face turning away into the roll, its back coming over the top and lying over the rest.
    fn peeled(&self, p: &mut Plan, tile: &'static str, [x0, y0, x1, y1]: [u32; 4], peel: Peel) -> &'static str {
        let (size, fold) = (self.shown(), peel.fold);
        let (wide, tall) = ((x1 - x0) as f64, (y1 - y0) as f64);
        let [fx, fy] = peel.corner;
        let long = wide.hypot(tall);
        // toward the corner
        let (nx, ny) = ((2.0 * fx - 1.0) * wide / long, (2.0 * fy - 1.0) * tall / long);
        let corner = [x0 as f64 + fx * wide, y0 as f64 + fy * tall];
        let r = (ROLL * wide.min(tall)).max(3.0) * (0.4 + fold * 3.0).min(1.0);
        let axis = nx * corner[0] + ny * corner[1] - fold * long;
        let on = || vec![("nx".into(), nx as f32), ("ny".into(), ny as f32), ("axis".into(), axis as f32), ("r".into(), r as f32)];
        p.plane("face", size, &[tile], on(), format!(
            "let q = vec2<f32>(p);
             let t = nx * q.x + ny * q.y - axis;
             if (t < 0.0 || t >= r) {{ return vec4<f32>(0.0); }}
             let turn = asin(min(t, r * 0.9999) / r);
             let f = {tile}_in(q + (r * turn - t) * vec2<f32>(nx, ny));
             let away = turn / 1.5707964;
             return vec4<f32>(f.rgb * (1.0 - 0.55 * away * away), f.w);"));
        p.plane("back", size, &[tile, "face"], on(), format!(
            "let q = vec2<f32>(p);
             let n = vec2<f32>(nx, ny);
             let t = dot(q, n) - axis;
             var a = 0.0;
             if (t < 0.0) {{
                 a = {tile}_in(q + (3.1415927 * r - 2.0 * t) * n).w;
             }} else if (t < r) {{
                 a = {tile}_in(q + (r * (3.1415927 - asin(min(t, r * 0.9999) / r)) - t) * n).w;
             }}
             return vec4<f32>(clamp(a, 0.0, 1.0), clamp(face(p).w + a, 0.0, 1.0), 0.0, 0.0);"));
        p.plane("under", size, &["back"], values([("r", r)]), "return vec4<f32>(back_in(vec2<f32>(p) - vec2<f32>(0.25, 0.45) * r).y);");
        p.steps.push(Step::Blur { plane: "under".into(), sigma: [0.6 * r; 2], past: Past::MirrorOnce });
        let c = self.back();
        let mut with = on();
        with.extend([("cr".into(), c[0]), ("cg".into(), c[1]), ("cb".into(), c[2])]);
        p.plane("peeled", size, &[tile, "face", "back", "under"], with, format!(
            "let t = nx * f32(p.x) + ny * f32(p.y) - axis;
             var o = {tile}(p) * clamp(0.5 - t, 0.0, 1.0);
             o = vec4<f32>(o.rgb * (1.0 - 0.45 * under(p).x), o.w);
             let f = face(p);
             o = f + o * (1.0 - f.w);
             // lit at the top of the roll, deeper round it
             let lit = select(0.9 + 0.1 * clamp(-t / (2.0 * r), 0.0, 1.0), 0.7 + 0.3 * sin(asin(clamp(t, 0.0, r * 0.9999) / r)), t >= 0.0);
             return over(o, unit3(vec3<f32>(cr, cg, cb) * lit), back(p).x);"));
        "peeled"
    }

    /// The plane `tile` smeared off sideways by a thumb that has come `share` of the way: a thin streak behind it, the
    /// paint dragged along at it, ahead of it the letters as they were.
    fn wiped(&self, p: &mut Plan, tile: &'static str, [x0, _, x1, _]: [u32; 4], share: f64) -> &'static str {
        let size = self.shown();
        let long = ((0.3 * (x1 - x0) as f64) as i64).max(3) as f64;
        let front = x0 as f64 + share * ((x1 - x0) as f64 + long);
        p.plane("dragged", size, &[tile], values([("long", long)]), format!(
            "var s = vec4<f32>(0.0);
             let mid = i32(long) / 2;
             for (var v = -1; v <= 1; v += 1) {{
                 for (var u = -mid; u < i32(long) - mid; u += 1) {{ s += {tile}(mirrored(p + vec2<i32>(u, v), {tile}_size())); }}
             }}
             return s / (3.0 * long);"));
        pieces::put(p, "left", [1, size[1]], Rng::new(x1 as u64).uniforms(0.0, 0.25, size[1] as usize).into_iter().map(|v| v as f32));
        p.plane("wiped", size, &[tile, "dragged", "left"], values([("long", long), ("front", front)]), format!(
            "let x = f32(p.x);
             let ahead = clamp((x - front) / 3.0 + 0.5, 0.0, 1.0);
             let band = clamp(1.0 - (front - x) / long, 0.0, 1.0) * (1.0 - ahead);
             let thin = left(vec2<i32>(0, p.y)).x * (1.0 - band) * (1.0 - ahead);
             return {tile}(p) * ahead + dragged_in(vec2<f32>(p) - vec2<f32>(0.5 * long, 0.0)) * (0.9 * band + thin);"));
        "wiped"
    }
}

/// `laid` over what `cx.dst` holds; `layer`: that is a layer, its colours multiplied by its coverage.
fn lay(cx: &mut Ctx, laid: &[Laid], layer: bool) -> Result<()> {
    for l in laid {
        let unit = &*l.unit;
        let size = unit.shown();
        let bounds = if l.peel.is_some_and(|p| p.fold > 0.0) || l.wipe.is_some_and(|w| w > 0.0) { unit.bounds(cx)? } else { None };
        let mut p = Plan::default();
        unit.rest(&mut p, cx)?;
        let mut tile = unit.revealed(&mut p, l.reveal);
        if let Some(b) = bounds {
            if let Some(peel) = l.peel {
                tile = unit.peeled(&mut p, tile, b, peel);
            }
            if let Some(share) = l.wipe {
                tile = unit.wiped(&mut p, tile, b, share);
            }
        }
        if l.alpha < 1.0 {
            p.plane("faint", size, &[tile], values([("alpha", l.alpha)]), format!("return {tile}(p) * alpha;"));
            tile = "faint";
        }
        let (m, [x, y]) = (l.m, size.map(|v| v as f64 / 2.0));
        let m = [m[0], m[1], m[2] - m[0] * x - m[1] * y, m[3], m[4], m[5] - m[3] * x - m[4] * y];
        pieces::lay(&mut p, (cx.w, cx.h), tile, None, size, m, l.shadow.as_ref(), layer);
        let painted = p.paints();
        p.run_aside(cx, &[], &[])?;
        if painted {
            // its sheets were `FINE` times larger, and no frame after needs them
            cx.let_go(recipe::PLANES[0]);
        }
    }
    Ok(())
}

/// `laid` over the layer `cx.dst` (its colours not multiplied; none of it there: cleared).
pub fn on_layer(cx: &mut Ctx, laid: &[Laid]) -> Result<()> {
    let every = |cx: &mut Ctx, code: &'static str| {
        let mut p = Plan::default();
        p.formula("out", None, &[], Vec::new(), code);
        p.run_aside(cx, &[], &[])
    };
    every(cx, "return vec4<f32>(old.rgb * old.w, old.w);")?;
    lay(cx, laid, true)?;
    every(cx, "return vec4<f32>(select(vec3<f32>(0.0), old.rgb / max(old.w, 1e-6), old.w > 1e-6), old.w);")
}

impl Effect for Craft {
    fn draw(&self, cx: &mut Ctx, _files: &[Arc<Decoded>]) -> Result<Drawn> {
        let (src, dst) = (cx.src.clone(), cx.dst.clone());
        figure::copy(cx, &src, &dst, cx.w, cx.h);
        lay(cx, &self.laid, false)?;
        Ok(Drawn::Dst)
    }
}
