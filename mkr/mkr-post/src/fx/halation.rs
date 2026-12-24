//! The glow of what is bright over the whole picture, tinted, as film spreads it: the grade's first part
//! (post.Grade.__call__), laid before the rest of it.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;

use super::{Ctx, Decoded, Drawn, Effect, Input};
use super::plan::{Plan, values};
use super::recipe::{By, Past, Step};

#[derive(Debug, Clone, Deserialize)]
pub struct Halation {
    pub strength: f64,
    /// A share of the frame's height.
    pub radius: f64,
    pub threshold: f64,
    pub tint: [f32; 3],
}

impl Effect for Halation {
    fn inputs(&self) -> Vec<Input> {
        Vec::new()
    }

    fn draw(&self, cx: &mut Ctx, _: &[Arc<Decoded>]) -> Result<Drawn> {
        let size = [cx.w, cx.h];
        let less = size.map(|v| v / 4);
        let radius = (self.radius * cx.h as f64).max(1.0);
        let mut p = Plan::default();
        p.plane("bright", size, &["in"], values([("low", self.threshold), ("range", (1.0 - self.threshold).max(1e-3))]),
                "let c = in_(p); return c * clamp((luma_of(c.rgb) - low) / range, 0.0, 1.0);");
        p.steps.push(Step::Resize { from: "bright".into(), to: "less".into(), size: less, by: By::Area });
        p.steps.push(Step::Blur { plane: "less".into(), sigma: [radius / 4.0; 2], past: Past::MirrorOnce });
        p.steps.push(Step::Resize { from: "less".into(), to: "glow".into(), size, by: By::Linear });
        let [r, g, b] = self.tint.map(f64::from);
        p.formula("out", None, &["in", "glow"], values([("s", self.strength), ("r", r), ("g_", g), ("b", b)]),
                  "let c = in_(p).rgb;
                   let g = glow(p).rgb;
                   let lit = luma_of(g) * vec3<f32>(r, g_, b) * 0.6 + g * 0.4;
                   return vec4<f32>(1.0 - (1.0 - c) * (1.0 - s * lit), 1.0);");
        p.run_aside(cx, &[], &[])?;
        Ok(Drawn::Dst)
    }
}
