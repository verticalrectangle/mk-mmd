//! Writing a recipe (fx/recipe.rs): the steps an effect puts down for one frame, its planes kept from frame to frame, and
//! what several of them say the same way.

use anyhow::Result;
use std::sync::Arc;

use super::figure::plane_bytes;
use super::recipe::{self, File, Form, Given, Name, Past, Step};
use super::{Ctx, Decoded, Drawn};

/// The box (x0, y0, x1, y1) of the frame `points` lie in, `margin` px round them.
pub fn around(points: &[[f64; 2]], margin: f64, (w, h): (u32, u32)) -> Option<[i32; 4]> {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for p in points {
        b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
    }
    let b = [((b[0] - margin).floor() as i32).max(0), ((b[1] - margin).floor() as i32).max(0),
             ((b[2] + margin).ceil() as i32 + 1).min(w as i32), ((b[3] + margin).ceil() as i32 + 1).min(h as i32)];
    (b[2] > b[0] && b[3] > b[1]).then_some(b)
}

pub fn size([x0, y0, x1, y1]: [i32; 4]) -> [u32; 2] {
    [(x1 - x0) as u32, (y1 - y0) as u32]
}

/// `values` by name, for a formula.
pub fn values<const N: usize>(v: [(&'static str, f64); N]) -> Vec<(Name, f32)> {
    v.map(|(n, v)| (Name::Borrowed(n), v as f32)).to_vec()
}

#[derive(Default)]
pub struct Plan {
    pub steps: Vec<Step>,
    given: Vec<Given>,
    fresh: Vec<String>,
}

impl Plan {
    /// A buffer as the plane `name`.
    pub fn give(&mut self, name: impl Into<Name>, b: wgpu::Buffer, size: [u32; 2]) {
        self.steps.push(Step::Given(self.given.len()));
        self.given.push((name.into(), b, size));
    }

    /// The plane `name` kept for the frames after under `key`, which says all it depends on: `make` puts down the steps that
    /// draw it, when it is not there yet.
    pub fn keep(&mut self, cx: &Ctx, name: impl Into<Name>, size: [u32; 2], key: String, make: impl FnOnce(&mut Plan, Name)) {
        let name = name.into();
        let (b, done) = cx.held(&key, plane_bytes(size[0], size[1]));
        self.give(name.clone(), b, size);
        if done.is_none() {
            self.fresh.push(key);
            make(self, name);
        }
    }

    /// Several planes kept so under one `key`, drawn together.
    pub fn keep_all(&mut self, cx: &Ctx, planes: &[(&'static str, [u32; 2])], key: &str, make: impl FnOnce(&mut Plan) -> Result<()>) -> Result<()> {
        let mut missing = false;
        for (name, size) in planes {
            let key = format!("{key} {name}");
            let (b, done) = cx.held(&key, plane_bytes(size[0], size[1]));
            self.give(*name, b, *size);
            if done.is_none() {
                self.fresh.push(key);
                missing = true;
            }
        }
        if missing { make(self) } else { Ok(()) }
    }

    /// Whether it draws a kept plane that was not there.
    pub fn paints(&self) -> bool {
        !self.fresh.is_empty()
    }

    /// A formula over the box `area` of `to` (None: all of it), whose text is `code`.
    pub fn formula(&mut self, to: impl Into<Name>, area: Option<[i32; 4]>, reads: &[&'static str], values: Vec<(Name, f32)>,
                   code: impl Into<Name>) {
        self.steps.push(Step::Formula { to: to.into(), size: None, area: area.map(|a| a.map(|v| v.max(0) as u32)),
                                        reads: reads.iter().map(|n| (*n).into()).collect(), values, code: code.into() });
    }

    /// The same into a plane of its own, `size` large.
    pub fn plane(&mut self, to: impl Into<Name>, size: [u32; 2], reads: &[&'static str], values: Vec<(Name, f32)>, code: impl Into<Name>) {
        self.steps.push(Step::Formula { to: to.into(), size: Some(size), area: None, reads: reads.iter().map(|n| (*n).into()).collect(),
                                        values, code: code.into() });
    }

    /// `forms` as a coverage over the box `area` of the frame.
    pub fn draw(&mut self, to: impl Into<Name>, area: [i32; 4], forms: Vec<Form>) {
        self.steps.push(Step::Draw { to: to.into(), size: Some(size(area)), at: [area[0], area[1]], forms });
    }

    /// `color` laid on `on` by the coverage `cover` of the box `area`.
    pub fn ink(&mut self, on: impl Into<Name>, cover: &'static str, area: [i32; 4], color: [f32; 3], alpha: f64) {
        self.steps.push(recipe::ink(on, cover, color, alpha, [area[0], area[1]], Some(size(area))));
    }

    pub fn warp(&mut self, from: &'static str, to: &'static str, area: [i32; 4], m: [f64; 6]) {
        let m = [m[0], m[1], m[2] - area[0] as f64, m[3], m[4], m[5] - area[1] as f64];
        self.steps.push(Step::Warp { from: from.into(), to: to.into(), size: Some(size(area)), m, past: Past::Nothing });
    }

    /// `plane` (`size` large) averaged over 2r + 1 pixels each way, twice, its edge repeated.
    pub fn box_blur(&mut self, plane: &'static str, spare: &'static str, size: [u32; 2], r: i64) {
        if r < 1 {
            return;
        }
        for k in 0..4 {
            let (from, to) = if k % 2 == 0 { (plane, spare) } else { (spare, plane) };
            let (dx, dy) = if k % 2 == 0 { (0.0, 1.0) } else { (1.0, 0.0) };
            self.plane(to, size, &[from], values([("r", r as f64), ("dx", dx), ("dy", dy)]), format!(
                "var s = vec4<f32>(0.0);
                 let n = i32(r);
                 let d = vec2<i32>(i32(dx), i32(dy));
                 for (var k = -n; k <= n; k += 1) {{ s += {from}(p + k * d); }}
                 return s / (2.0 * r + 1.0);"));
        }
    }

    /// All of it run; the strength `s` mixes what it made with the picture it had.
    pub fn run(mut self, cx: &mut Ctx, files: &[File], inputs: &[Arc<Decoded>], s: f64) -> Result<Drawn> {
        self.steps.extend(recipe::strength(s));
        self.run_aside(cx, files, inputs)?;
        Ok(Drawn::Dst)
    }

    /// All of it run, for planes of the caller's own (`give`).
    pub fn run_aside(self, cx: &mut Ctx, files: &[File], inputs: &[Arc<Decoded>]) -> Result<()> {
        recipe::run(cx, files, &self.steps, inputs, &self.given)?;
        self.fresh.iter().for_each(|k| cx.hold(k, 0));
        Ok(())
    }
}

/// The figure layer's bytes on the CPU (one the renderer holds on the GPU is read back).
pub fn luma(cx: &mut Ctx, layer: &Decoded) -> Result<Vec<u8>> {
    match layer {
        Decoded::Held(b, _) => {
            let b = b.clone();
            let n = cx.w as u64 * cx.h as u64 * 4;
            Ok(cx.read_back(&b, n)?.as_chunks::<4>().0.iter().map(|c| c[0]).collect())
        }
        d => Ok(d.bytes().to_vec()),
    }
}
