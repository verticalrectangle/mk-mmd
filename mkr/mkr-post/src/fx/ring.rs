//! ring: what stands round an iris (portal): a record turning, a plate with a painted rim and pictures seated on it,
//! or chrome tubes that mirror the picture inside. Drawn before the iris, which is laid in its middle.

use std::f64::consts::TAU;
use std::sync::Arc;

use anyhow::Result;
use mk_base::np::{self, Mode};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::kit::{self, Plate};
use super::plan::{Plan, values};
use super::recipe::{Name, Step};
use super::{Ctx, Decoded, Drawn, Effect, Input, Op, sheet3d};

/// Where the light comes from, degrees round.
const LIGHT_AT: f64 = 129.289_406_862_500_38;
const GROOVES: usize = 160;
/// A record across its band (1 to its size): where its label, its bare wax and its grooves end, and the gaps between tracks.
const LABEL: f64 = 0.25;
const WAX: f64 = 0.33;
const GROOVED: f64 = 0.975;
const TRACKS: [f64; 5] = [0.17, 0.35, 0.52, 0.68, 0.84];
/// A plate across its band: where the slope up from its well ends, and its rim.
const SLOPE: f64 = 0.22;
const FLANGE: f64 = 0.88;
const SHEEN_WIDTH: f64 = 13.0;
const SHEEN_SWING: [f64; 2] = [6.0, 1.7];
const GLOW: [f64; 3] = [0.1, 0.16, 0.5];

/// The ring (its normalised keys) `size` times the iris's radius.
#[derive(Debug, Clone, Deserialize)]
pub struct Look {
    pub size: f64,
    pub light: [f32; 3],
    pub shade: [f32; 3],
    #[serde(flatten)]
    pub kind: Kind,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Kind {
    Vinyl { rpm: f64, color: [f32; 3], label: [[f32; 3]; 3], sheen: f64 },
    Plate { color: [f32; 3], band: Option<[f32; 3]> },
    Lens { chroma: f64, tint: [f32; 3], bands: Vec<Tube> },
}

/// A chrome ring from `a` to `b` (times the radius), turning `turn` degrees a second from `phase`, with gaps (degrees from,
/// across), and how it shows what it mirrors.
#[derive(Debug, Clone, Deserialize)]
pub struct Tube {
    pub a: f64,
    pub b: f64,
    pub turn: f64,
    pub phase: f64,
    pub breaks: Vec<[f64; 2]>,
    pub zoom: f64,
    pub flip: f64,
}

/// Round the iris of `radius` px at `centre`, at clip second `t`; `plate`, scaled by `k` with its middle at `at`, is what the
/// tubes mirror; `seated` lays the pictures on a plate's rim.
#[derive(Debug, Clone, Deserialize)]
pub struct Ring {
    pub ring: Look,
    pub centre: [f64; 2],
    pub radius: f64,
    pub t: f64,
    #[serde(default)]
    pub k: f64,
    #[serde(default)]
    pub at: [f64; 2],
    #[serde(default)]
    pub plate: Plate,
    #[serde(default)]
    pub seated: Vec<Op>,
}

const HEAD: &str = "let d = vec2<f32>(p) - vec2<f32>(cx, cy);
    let rho = length(d);
    let q = rho / r;
    let phi = atan2(-d.y, d.x);
    let light = vec3<f32>(lr, lg, lb);
";

/// WGSL: how much of the light runs along the grooves here.
const SHEEN: &str = "let sheen_at = bell(wrapped(phi - lit) / wide) + bell(wrapped(phi - lit - 3.141592654) / wide);
";

impl Ring {
    /// A formula over the part of the frame `hi` px round the centre.
    fn pass(&self, p: &mut Plan, size: [u32; 2], hi: f64, reads: &[&'static str], own: Vec<(Name, f32)>, code: String) {
        let [cx, cy] = self.centre;
        let area = [(cx - hi - 1.0).floor().max(0.0) as i32, (cy - hi - 1.0).floor().max(0.0) as i32,
                    ((cx + hi + 1.0).ceil() + 1.0).min(size[0] as f64) as i32, ((cy + hi + 1.0).ceil() + 1.0).min(size[1] as f64) as i32];
        if area[2] <= area[0] || area[3] <= area[1] {
            return;
        }
        let l = self.ring.light.map(f64::from);
        let mut v = values([("cx", cx), ("cy", cy), ("r", self.radius), ("size", self.ring.size), ("lr", l[0]), ("lg", l[1]), ("lb", l[2])]);
        v.extend(own);
        p.formula("out", Some(area), reads, v, format!("{HEAD}{code}"));
    }

    fn shadow(&self, p: &mut Plan, size: [u32; 2], [sx, sy, soft, alpha]: [f64; 4]) {
        let big = self.radius * self.ring.size;
        let c = self.ring.shade.map(f64::from);
        let v = values([("sx", sx * big), ("sy", sy * big), ("big", big), ("soft", 2.0 * soft * big), ("alpha", alpha), ("sr", c[0]), ("sg", c[1]), ("sb", c[2])]);
        self.pass(p, size, big * (1.0 + sx.hypot(sy) + 2.0 * soft) + 1.0, &[], v,
                  "let far = length(d - vec2<f32>(sx, sy));
                   return vec4<f32>(mix(old.xyz, vec3<f32>(sr, sg, sb), alpha * (1.0 - smoothstep(big - soft, big + soft, far))), old.w);".into());
    }

    fn vinyl(&self, p: &mut Plan, size: [u32; 2], rpm: f64, color: [f32; 3], label: &[[f32; 3]; 3], sheen: f64) {
        let (r, s) = (self.radius, self.ring.size - 1.0);
        let (l1, g0, g1) = (1.0 + LABEL * s, 1.0 + WAX * s, 1.0 + GROOVED * s);
        let turn = rpm / 60.0 * 360.0 * self.t;
        let lit = (LIGHT_AT + SHEEN_SWING[0] * (TAU * self.t / SHEEN_SWING[1]).sin()).to_radians();
        let shine = [("lit", lit), ("wide", SHEEN_WIDTH.to_radians()), ("sheen", sheen), ("turn", turn)];
        // the grooves, a little uneven
        let v: Vec<f64> = Rng::new(5).standard_normals(GROOVES + 8).into_iter().map(|v| v as f32 as f64).collect();
        let v = np::convolve(&v, &[0.25, 0.5, 0.25], Mode::Same);
        let v = &v[4..GROOVES + 4];
        let most = v.iter().fold(1e-6f64, |a, v| a.max(v.abs()));
        p.steps.push(Step::Put { to: "uneven".into(), size: [GROOVES as u32, 1], data: v.iter().map(|v| [(v / most) as f32; 4]).collect() });
        let band = (g1 - g0) * r;
        let c = color.map(f64::from);
        let mut v = values(shine);
        v.extend(values([("g0", g0), ("g1", g1), ("amp", ((band / GROOVES as f64 - 0.7) / 1.3).clamp(0.0, 1.0)), ("gap", (0.004 * band).max(1.2) / r),
                         ("br", c[0]), ("bg", c[1]), ("bb", c[2]), ("lamp", LIGHT_AT.to_radians())]));
        let gaps: String = TRACKS.iter().map(|f| format!("gaps = max(gaps, bell((q - (g0 + {f:?} * (g1 - g0))) / gap));\n")).collect();
        self.pass(p, size, r * self.ring.size + 1.0, &["uneven"], v, format!(
            "if (rho < {:?} * r - 2.0) {{ return old; }}
             let black = vec3<f32>(br, bg, bb);
             let o = phi + radians(turn);
             {SHEEN}let shimmer = 1.0 + 0.16 * (sin(3.0 * o + 0.7) + 0.6 * sin(7.0 * o + 2.1) + 0.4 * sin(13.0 * o + 4.0));
             let u = clamp((q - g0) / (g1 - g0), 0.0, 1.0) * {:?};
             let grooved = between(rho, g0 * r, g1 * r);
             var gaps = 0.0;
             {gaps}let rough = uneven_at(vec2<f32>(u, 0.0)).x * amp * grooved * (1.0 - gaps);
             let shine = sheen * (0.05 + sheen_at * shimmer * (0.6 + 0.3 * rough - 0.22 * gaps * grooved));
             var c = black * (1.0 + 0.35 * rough) + light * shine;
             let v = clamp((q - g1) / (size - g1), 0.0, 1.0);
             c = mix(c, light, (0.28 * max(cos(phi - lamp), 0.0) + 0.06) * sin(3.141592654 * v) * between(rho, g1 * r, size * r));
             return vec4<f32>(mix(old.xyz, c, within(rho, size * r)), old.w);", l1, (GROOVES - 1) as f64));
        // the paper in its middle: an arch, a dot, two printed lines, a ring
        const N: usize = 2048;
        let mut rng = Rng::new(11);
        let mut sums = vec![[0f32; 4]; 3 * N + 1];
        for (i, (lo, hi)) in [(208.0, 332.0), (236.0, 304.0)].into_iter().enumerate() {
            let (mut line, mut a) = (vec![0f32; N], lo);
            while a < hi {
                let b = f64::min(a + rng.uniform(4.0, 13.0), hi);
                line[(a / 360.0 * N as f64) as usize..(b / 360.0 * N as f64) as usize].fill(1.0);
                a = b + rng.uniform(2.5, 4.5);
            }
            (0..3 * N).for_each(|k| sums[k + 1][i] = sums[k][i] + line[k % N]);
        }
        p.steps.push(Step::Put { to: "prints".into(), size: [3 * N as u32 + 1, 1], data: sums });
        let [ground, arch, ink] = label.map(|c| c.map(f64::from));
        let mut v = values(shine);
        v.extend(values([("l1", l1), ("gr", ground[0]), ("gg", ground[1]), ("gb", ground[2]), ("ar", arch[0]), ("ag", arch[1]), ("ab", arch[2]),
                         ("ir", ink[0]), ("ig", ink[1]), ("ib", ink[2])]));
        self.pass(p, size, l1 * r + 1.0, &["prints"], v, format!(
            "if (rho > l1 * r + 1.0) {{ return old; }}
             let span = (l1 - 1.0) * r;
             let arch = vec3<f32>(ar, ag, ab);
             let deg = degrees(phi) + turn;
             let own = deg - 360.0 * floor(deg / 360.0);
             let at = vec4<f32>(0.56, 0.8, 0.2, 0.31) * span + r;
             let more = vec4<f32>(0.37, 0.45, 0.88, 0.93) * span + r;
             var c = mix(vec3<f32>(gr, gg, gb), arch, between(rho, at.x, at.y) * arc_of(own, 32.0, 148.0, rho));
             let spot = radians(270.0 - turn);
             let out = r + 0.68 * span;
             c = mix(c, arch, clamp(0.1 * span + 0.5 - length(d - vec2<f32>(out * cos(spot), -out * sin(spot))), 0.0, 1.0));
             // the printed lines averaged over a pixel's way round
             let wide_ = clamp({:?} / max(rho, 1.0), 1.0, {:?});
             let x = own * {:?} + {:?};
             let print = (prints_at(vec2<f32>(x + wide_ / 2.0, 0.0)).xy - prints_at(vec2<f32>(x - wide_ / 2.0, 0.0)).xy) / wide_;
             let cover = max(max(between(rho, at.z, at.w) * print.x, between(rho, more.x, more.y) * print.y), between(rho, more.z, more.w));
             c = mix(c, vec3<f32>(ir, ig, ib), cover);
             {SHEEN}c = c * (0.95 + 0.05 * (1.0 - clamp((rho - r) / span, 0.0, 1.0))) + light * (0.05 * sheen * sheen_at);
             return vec4<f32>(mix(old.xyz, c, within(rho, l1 * r)), old.w);", N as f64 / TAU, N as f64 / 8.0, N as f64 / 360.0, N as f64));
    }

    fn plate(&self, p: &mut Plan, size: [u32; 2], color: [f32; 3], band: Option<[f32; 3]>) {
        let s = self.ring.size - 1.0;
        let (slope, flange) = (1.0 + SLOPE * s, 1.0 + FLANGE * s);
        let (c, b) = (color.map(f64::from), band.unwrap_or(color).map(f64::from));
        let (l, h) = (sheet3d::light(), sheet3d::half());
        let v = values([("s1", slope), ("f1", flange), ("gr", c[0]), ("gg", c[1]), ("gb", c[2]), ("br", b[0]), ("bg", b[1]), ("bb", b[2]),
                        ("lx", l[0]), ("ly", l[1]), ("lz", l[2]), ("hx", h[0]), ("hy", h[1]), ("hz", h[2])]);
        self.pass(p, size, self.radius * self.ring.size + 1.0, &[], v,
                  "if (rho < r - 2.0) { return old; }
                   let us = clamp((q - 1.0) / (s1 - 1.0), 0.0, 1.0);
                   let uf = clamp((q - s1) / (f1 - s1), 0.0, 1.0);
                   let ub = clamp((q - f1) / (size - f1), 0.0, 1.0);
                   let pi = 3.141592654;
                   let tilt = select(select(0.45 * sin(pi * 0.8 * ub) - 2.0 * ub * ub * ub, 0.08 * sin(2.0 * pi * uf), q < f1), 0.85 * sin(pi * us), q < s1);
                   let n = normalize(vec3<f32>(-tilt * d / max(rho, 1e-3), 1.0));
                   let diffuse = max(dot(n, vec3<f32>(lx, ly, lz)), 0.0) / lz;
                   let nh = max(dot(n, vec3<f32>(hx, hy, hz)), 0.0);
                   var c = vec3<f32>(gr, gg, gb);
                   let w = f1 - s1;
                   for (var i = 0; i < 2; i += 1) {
                       let b = select(vec2<f32>(0.78, 0.03), vec2<f32>(0.2, 0.045), i == 0);
                       c = mix(c, vec3<f32>(br, bg, bb), between(rho, (s1 + (b.x - b.y / 2.0) * w) * r, (s1 + (b.x + b.y / 2.0) * w) * r));
                   }
                   c = c * (0.52 + 0.4 * diffuse);
                   var streak = 0.42 * bell(wrapped(phi - radians(126.0)) / radians(24.0)) + 0.14 * bell(wrapped(phi + radians(54.0)) / radians(18.0));
                   streak = streak * bell((q - (s1 + f1) / 2.0) / (0.24 * w));
                   c = min(c + light * (0.85 * pow(nh, 140.0) + 0.1 * pow(nh, 12.0) + streak), vec3<f32>(1.0));
                   return vec4<f32>(mix(old.xyz, c, within(rho, size * r)), old.w);".into());
    }

    fn glow(&self, p: &mut Plan, size: [u32; 2], tint: [f32; 3]) {
        let c = tint.map(f64::from);
        self.pass(p, size, self.radius * (self.ring.size + GLOW[2]) + 1.0, &[], values([("tr", c[0]), ("tg", c[1]), ("tb", c[2])]), format!(
            "if (rho < r - 2.5) {{ return old; }}
             let glow = {:?} * (1.0 - smoothstep(size, size + {:?}, q)) + {:?} * bell((q - size) / 0.1);
             return vec4<f32>(mix(old.xyz, vec3<f32>(tr, tg, tb), glow), old.w);", GLOW[0], GLOW[2], GLOW[1]));
    }

    fn tube(&self, p: &mut Plan, size: [u32; 2], chroma: f64, tint: [f32; 3], b: &Tube, mirrored: &'static str) {
        let (t, c, s, h) = (self.t, tint.map(f64::from), self.ring.shade.map(f64::from), sheet3d::half());
        let gaps: Vec<[f32; 4]> = b.breaks.iter().map(|g| [g[0] as f32, (g[0] + g[1]) as f32, 0.0, 0.0]).chain([[0.0; 4]]).collect();
        p.steps.push(Step::Put { to: "gaps".into(), size: [gaps.len() as u32, 1], data: gaps });
        let mut v = values([("a", b.a * self.radius), ("b", b.b * self.radius), ("phase", (b.phase + b.turn * t).rem_euclid(360.0)),
                            ("half_turn", (0.5 * b.turn * t).to_radians().rem_euclid(TAU)), ("zoom", b.zoom), ("flip", b.flip), ("chroma", chroma),
                            ("tr", c[0]), ("tg", c[1]), ("tb", c[2]), ("sr", s[0]), ("sg", s[1]), ("sb", s[2]), ("hx", h[0]), ("hy", h[1]), ("hz", h[2])]);
        v.extend(values([("k", self.k), ("ax", self.at[0]), ("ay", self.at[1])]));
        self.pass(p, size, b.b * self.radius + 1.0, &[mirrored, "gaps"], v, format!(
            "var cover = clamp(min(rho - a, b - rho) + 0.5, 0.0, 1.0);
             if (cover <= 0.0) {{ return old; }}
             let deg = degrees(phi) - phase;
             for (var i = 0; i < gaps_size().x - 1; i += 1) {{
                 let g = gaps(vec2<i32>(i, 0)).xy;
                 cover = cover * (1.0 - arc_of(deg, g.x, g.y, rho));
             }}
             let mid = (a + b) * 0.5;
             let half = max((b - a) * 0.5, 0.5);
             let u = clamp((rho - mid) / half, -1.0, 1.0);
             let rs = mid * zoom - u * half * flip;
             let way = vec2<f32>(cos(phi + half_turn), -sin(phi + half_turn));
             var pic = vec3<f32>(0.0);
             let n = {mirrored}_size();
             for (var i = 0; i < 3; i += 1) {{
                 let at = vec2<f32>(cx, cy) + (rs + chroma * u * f32(1 - i)) * way;
                 let m = (at - vec2<f32>(ax, ay)) / k + vec2<f32>(n - 1) * 0.5;
                 let f = floor(m);
                 let w = m - f;
                 let j = vec2<i32>(f);
                 let c = mix(mix({mirrored}(mirrored(j, n)), {mirrored}(mirrored(j + vec2<i32>(1, 0), n)), w.x),
                             mix({mirrored}(mirrored(j + vec2<i32>(0, 1), n)), {mirrored}(mirrored(j + 1, n)), w.x), w.y);
                 pic[i] = c[i];
             }}
             let nz = sqrt(max(1.0 - u * u, 0.0));
             let nd = u * d / max(rho, 1e-3);
             let up = -(2.0 * nz * nd.y);
             var env = mix(vec3<f32>(sr, sg, sb), light, smoothstep(-0.45, 0.35, up));
             env = (env + light * (0.45 * bell((up + 0.04) / 0.07))) * 0.8 + vec3<f32>(tr, tg, tb) * 0.2;
             let nh = max(nd.x * hx + nd.y * hy + nz * hz, 0.0);
             let c = (pic + (env - pic) * 0.3) * (0.55 + 0.45 * nz) + light * (0.75 * pow(nh, 60.0));
             return vec4<f32>(mix(old.xyz, unit3(c), cover), old.w);"));
    }
}

impl Effect for Ring {
    fn inputs(&self) -> Vec<Input> {
        let mut v = if matches!(self.ring.kind, Kind::Lens { .. }) { self.plate.inputs() } else { Vec::new() };
        self.seated.iter().for_each(|o| v.extend(o.effect().inputs()));
        v
    }

    fn draw(&self, cx: &mut Ctx, files: &[Arc<Decoded>]) -> Result<Drawn> {
        if self.radius < 0.5 {
            return Ok(Drawn::Src);
        }
        let size = [cx.w, cx.h];
        let mut p = Plan::default();
        p.steps.push(Step::Copy { from: "in".into(), to: "out".into() });
        let mut first = 0;
        match &self.ring.kind {
            Kind::Vinyl { rpm, color, label, sheen } => {
                self.shadow(&mut p, size, [0.03, 0.045, 0.04, 0.4]);
                self.vinyl(&mut p, size, *rpm, *color, label, *sheen);
            }
            Kind::Plate { color, band } => {
                self.shadow(&mut p, size, [0.025, 0.04, 0.035, 0.32]);
                self.plate(&mut p, size, *color, *band);
            }
            Kind::Lens { chroma, tint, bands } => {
                first = self.plate.inputs().len();
                let pic = self.plate.draw(cx, &files[..first])?;
                let (small, wh, k) = kit::halved(cx, &pic, self.k, 1);
                p.give("inside", small, wh);
                self.glow(&mut p, size, *tint);
                let own = Ring { k, ..self.clone() };
                let px = cx.w.min(cx.h) as f64 / 1080.0;
                bands.iter().for_each(|b| own.tube(&mut p, size, chroma * px, *tint, b, "inside"));
            }
        }
        if !self.seated.is_empty() {
            p.steps.push(Step::Ops { on: "out".into(), ops: self.seated.clone(), first: Some(first) });
        }
        p.run(cx, &[], files, 1.0)
    }
}
