//! A point mass bends the picture round a point: an Einstein ring, the far side folded in.

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mkr_post::fx::{Op, lens as post};

use super::chk::{Chk, Ge, In};
use super::{FrameFx, Fx, Plan, Spec, Point};
use super::parts::Center;

#[derive(Debug, Clone, Deserialize)]
pub struct Lens {
    pub center: Center,
    #[serde(flatten)]
    pub radius: Radius,
    pub shadow: f64,
}

impl Spec for Lens {
    const KEYS: &'static [&'static str] = &["center", "radius", "radius_m", "shadow"];

    fn defaults() -> Value {
        json!({"radius": 0.1, "shadow": 0.0})
    }

    fn check(c: &mut Chk) -> Result<()> {
        center_radius(c)?;
        c.num("shadow", In(0.0, 1.0)).map(drop)
    }
}

impl Plan for Lens {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let (c, r) = self.radius.at(cx, fx, &self.center, frame)?;
        let theta = r * fx.level(cx.t(frame)).max(0.0).sqrt();
        if theta <= 0.0 {
            return Ok(true);
        }
        let shadow = (self.shadow > 0.0).then(|| below((self.shadow * theta).powi(2)));
        out.push(Op::Lens(post::Lens { c: c.map(|v| v as f32), theta2: (theta * theta) as f32, shadow }));
        Ok(true)
    }

    fn points(&self, _: &Fx, out: &mut Vec<Point>) {
        out.extend(Point::of("", &self.center));
    }
}

/// How large a disc about a point is.
#[derive(Debug, Clone, Deserialize)]
pub struct Radius {
    /// Frame heights.
    radius: Option<f64>,
    /// Metres at the point's depth.
    radius_m: Option<f64>,
}

impl Radius {
    /// Its centre and radius on `frame`, px.
    pub fn at(&self, cx: &FrameFx, fx: &Fx, center: &Center, frame: i64) -> Result<([f64; 2], f64)> {
        let (c, m) = cx.at(fx, center, frame)?;
        let h = f64::from(cx.size[1]);
        Ok((c, match self.radius_m {
            Some(r) => r * m * h,
            None => self.radius.unwrap_or(0.0) * h,
        }))
    }
}

/// `center` (required) and its `radius` or `radius_m`.
pub fn center_radius(c: &mut Chk) -> Result<()> {
    if !c.given("center") {
        return Err(c.fail("`center` is required ([x, y] of the frame or {point = \"<expression>\"})"));
    }
    c.center("center")?;
    if !c.given("radius_m") {
        return c.num("radius", Ge(1e-6)).map(drop);
    }
    if c.given("radius") {
        return Err(c.fail("give `radius` (a share of the frame height) or `radius_m` (metres), not both"));
    }
    if c.get("center")["mode"] != "point" {
        return Err(c.fail("`radius_m` measures at a scene point's depth: give center = {point = ...}"));
    }
    c.num("radius_m", Ge(1e-6))?;
    c.out.shift_remove("radius");
    Ok(())
}

/// The largest float32 below which a float32 is below `x`: what `r2 < x` compares against in float32.
fn below(x: f64) -> f32 {
    let v = x as f32;
    if f64::from(v) < x { v.next_up() } else { v }
}
