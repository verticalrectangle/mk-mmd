//! A figure taken out of the picture and the place it is seen in filled from round it (KeyFx.key_under, key_back's
//! `mend`): a key's back and the mask it works in.

use std::sync::Arc;

use anyhow::Result;
use serde::Deserialize;

use super::figure::plane_bytes;
use super::plan::{Plan, values};
use super::recipe::{File, Step};
use super::{Ctx, Decoded, Input};

/// A pixel the figure changes by more than this (any plane) is where it is seen.
const SEEN: f64 = 1.5 / 255.0;
/// A pixel left as drawn this near the drawn colours round it that were keyed is mended too.
const KEPT: f64 = 0.08;
/// The figure layer's coverage past which it is there.
const THERE: f64 = 0.02;

/// `frame` the cut's frame, `bare` the same without the figure (its objects hidden from the camera and the shadows);
/// `sweep` px, each a way from where the figure is drawn to where its shadow may fall, `reach` px round it the look may
/// draw it; `radius` px round a hole it is filled from.
#[derive(Debug, Clone, Deserialize)]
pub struct Mend {
    pub frame: String,
    pub bare: String,
    pub sweep: Vec<[i32; 2]>,
    pub reach: u32,
    pub radius: f64,
}

impl Mend {
    fn files(&self, figure: &str) -> [File; 3] {
        [File::Picture(self.frame.clone()), File::Picture(self.bare.clone()), File::Cover(figure.to_owned())]
    }

    /// The frame and the bare one.
    pub fn inputs(&self) -> Vec<Input> {
        self.files("")[..2].iter().map(File::input).collect()
    }

    /// The picture mended (a plane), and where: a figure layer's packed words, whole or nothing. `inputs` the frame, the
    /// bare one and the figure's layer `figure`.
    pub fn draw(&self, cx: &mut Ctx, figure: &str, inputs: &[Arc<Decoded>]) -> Result<(wgpu::Buffer, wgpu::Buffer)> {
        let size = [cx.w, cx.h];
        let (w, h) = (cx.w as i32, cx.h as i32);
        let back = cx.scratch("key.back", plane_bytes(cx.w, cx.h));
        let under = cx.scratch("mend.under", plane_bytes(cx.w, cx.h));
        let mut p = Plan::default();
        p.give("back", back.clone(), size);
        p.give("under", under.clone(), size);
        p.steps.push(Step::Copy { from: "in".into(), to: "back".into() });
        p.steps.push(Step::Fill { to: "under".into(), size: None, color: [0.0; 4] });
        // the box of the figure, and of where it may be drawn
        let there = (THERE * 255.0).floor() as u8 + 1;
        if let Some([x0, y0, x1, y1]) = inputs[2].cover().map_or(Some([0, 0, cx.w, cx.h]), |c| c.bbox(there)) {
            let r = self.reach as i32;
            let far = |k: usize| self.sweep.iter().map(|s| s[k]).fold((0, 0), |a, v| (a.0.min(v), a.1.max(v)));
            let (sx, sy) = (far(0), far(1));
            let grown = |g: i32| [(x0 as i32 + sx.0 - r - g).max(0), (y0 as i32 + sy.0 - r - g).max(0), (x1 as i32 + sx.1 + r + g).min(w),
                                  (y1 as i32 + sy.1 + r + g).min(h)];
            let area = Some(grown(0));
            p.steps.extend((0..3).map(|i| Step::Read { file: i, to: ["raw", "bare", "fig"][i].into() }));
            let sweep: Vec<[f32; 4]> = self.sweep.iter().map(|s| [s[0] as f32, s[1] as f32, 0.0, 0.0]).chain([[0.0; 4]]).collect();
            p.steps.push(Step::Put { to: "sweep".into(), size: [sweep.len() as u32, 1], data: sweep });
            // .x drawn there, .y the picture changed since, over a pixel
            p.formula("spot", Some(grown(r)), &["in", "raw", "fig", "sweep"], values([("there", THERE), ("seen", SEEN)]),
                      "var on = 0.0;
                       for (var k = 0; k < sweep_size().x; k += 1) {
                           if (fig_or(p - vec2<i32>(sweep(vec2<i32>(k, 0)).xy)).x > there) { on = 1.0; break; }
                       }
                       let d = abs(in_(p).xyz - raw(p).xyz);
                       return vec4<f32>(on, select(0.0, 1.0, max(d.x, max(d.y, d.z)) > seen), 0.0, 0.0);");
            // where it may be drawn, `r` each way of those
            for (to, from, d, g) in [("row", "spot", [1.0, 0.0], r), ("grown", "row", [0.0, 1.0], 0)] {
                p.formula(to, Some(grown(g)), &[from], values([("r", r as f64), ("dx", d[0]), ("dy", d[1])]), format!(
                    "let n = i32(r);
                     let d = vec2<i32>(i32(dx), i32(dy));
                     for (var k = -n; k <= n; k += 1) {{ if ({from}_or(p + k * d).x > 0.0) {{ return vec4<f32>(1.0); }} }}
                     return vec4<f32>(0.0);"));
            }
            // the frame's colours summed where it changed, over as much
            p.formula("own", Some(grown(r)), &["in", "raw"], values([("seen", SEEN)]),
                      "let c = raw(p).xyz;
                       let d = abs(in_(p).xyz - c);
                       return select(vec4<f32>(0.0), vec4<f32>(c, 1.0), max(d.x, max(d.y, d.z)) > seen);");
            for (to, from, d, g) in [("sum_row", "own", [1.0, 0.0], r), ("sum", "sum_row", [0.0, 1.0], 0)] {
                p.formula(to, Some(grown(g)), &[from], values([("r", r as f64), ("dx", d[0]), ("dy", d[1])]), format!(
                    "let n = i32(r);
                     let d = vec2<i32>(i32(dx), i32(dy));
                     var s = vec4<f32>(0.0);
                     for (var k = -n; k <= n; k += 1) {{ s += {from}_or(p + k * d); }}
                     return s;"));
            }
            p.formula("under", area, &["raw", "bare", "fig", "spot", "grown", "sum"], values([("there", THERE), ("seen", SEEN), ("kept", KEPT)]),
                      "let c = raw(p).xyz;
                       let d = abs(c - bare(p).xyz);
                       let s = sum(p);
                       let e = c - s.xyz / max(s.w, 1.0);
                       let like = s.w > 0.5 && sqrt(dot(e, e) * (1.0 / 3.0)) < kept;
                       let shown = max(d.x, max(d.y, d.z)) > seen && grown(p).x > 0.0;
                       return vec4<f32>(select(0.0, 1.0, shown || (fig(p).x > there && (spot(p).y > 0.0 || like))));");
            let g = 2 * self.radius.ceil() as i32 + 4;
            p.steps.push(Step::Heal { on: "back".into(), hole: "under".into(), area: grown(g).map(|v| v as u32), radius: self.radius });
        }
        p.run_aside(cx, &self.files(figure), inputs)?;
        const PACK: &str = "@group(0) @binding(0) var<uniform> P: vec4<u32>;
            @group(0) @binding(1) var<storage, read> a: array<vec4<f32>>;
            @group(0) @binding(2) var<storage, read_write> b: array<u32>;
            @compute @workgroup_size(16, 16)
            fn mend_words(@builtin(global_invocation_id) id: vec3<u32>) {
                if (id.x < P.x && id.y < P.y) {
                    let i = id.y * P.x + id.x;
                    b[i] = select(0xff000000u, 0xffffffffu, a[i].x > 0.0);
                }
            }";
        let words = cx.scratch("mend.words", cx.w as u64 * cx.h as u64 * 4);
        super::kit::pass(cx, ("mend_words", PACK), "mend_words", &[cx.w, cx.h, 0u32, 0], &[(1, &under), (2, &words)], (cx.w, cx.h));
        Ok((back, words))
    }
}
