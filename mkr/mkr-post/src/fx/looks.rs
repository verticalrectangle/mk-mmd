//! The looks a cut-out figure's copy is printed in (stack's LOOKS): a newspaper's dots, flat colours with a line round
//! each, a home video tape, a game's blocks, polished metal. Each is a few general steps on the copy's box.

use anyhow::Result;
use mk_base::np::{self, Mode};
use mk_base::rng::Rng;
use serde::Deserialize;

use super::digicam::Normals;
use super::figure::plane_bytes;
use super::plan::{Plan, values};
use super::plane::Area;
use super::recipe::{By, Past, Step};
use super::{Ctx, kit};

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Look {
    Halftone,
    Flat,
    Vhs,
    Pixel,
    Chrome,
}

/// px at 1080 a look reaches out of its copy, times the copy's size; no copy is printed as if smaller than this share.
pub const REACH: f64 = 20.0;
pub const SHARE: f64 = 0.3;

/// The metal's light by the way it faces.
const ENV: [[f32; 2]; 8] = [[0.0, 1.0], [0.22, 0.92], [0.38, 0.7], [0.46, 0.25], [0.5, 0.1], [0.56, 0.35], [0.75, 0.72], [1.0, 1.0]];
const DOME: f64 = 60.0;
const RELIEF: f64 = 28.0;

/// How a sheet of metal shines.
pub struct Sheen<'a> {
    pub phase: f64,
    pub colors: &'a [[f32; 3]],
    pub sheen: f64,
    pub iris: f64,
    pub bands: f64,
}

fn ramp(colors: &[[f32; 3]], u: f32) -> [f32; 3] {
    let n = colors.len();
    if n == 1 {
        return colors[0];
    }
    let v = u.rem_euclid(1.0) * n as f32;
    let (i, f) = (v.floor() as usize % n, v - v.floor());
    std::array::from_fn(|c| colors[i][c] * (1.0 - f) + colors[(i + 1) % n][c] * f)
}

/// The plane `pic` as polished metal in the plane `metal` (eralook.chrome_sheen), domed where `cov` (its first) covers.
pub fn sheen(p: &mut Plan, pic: &'static str, cov: Option<&'static str>, size: [u32; 2], px: f64, how: &Sheen) {
    p.plane("light", size, &[pic], Vec::new(), format!("return vec4<f32>(luma_of(unit3({pic}(p).xyz)));"));
    p.steps.push(Step::Blur { plane: "light".into(), sigma: [(1.2 * px).max(0.3); 2], past: Past::MirrorOnce });
    match cov {
        Some(cov) => {
            // how far the nearest pixel outside is, by OpenCV's steps of 1, 1.4 and 2.1969: along the row, then over the rows
            let dome = DOME * px;
            let v = || values([("far", dome.ceil() + 1.0)]);
            p.plane("along", size, &[cov], v(), format!(
                "let n = i32(far);
                 if (!({cov}(p).x > 0.5)) {{ return vec4<f32>(0.0); }}
                 for (var k = 1; k <= n; k += 1) {{
                     let a = p + vec2<i32>(k, 0);
                     let b = p - vec2<i32>(k, 0);
                     if ((a.x < {cov}_size().x && !({cov}(a).x > 0.5)) || (b.x >= 0 && !({cov}(b).x > 0.5))) {{ return vec4<f32>(f32(k)); }}
                 }}
                 return vec4<f32>(1e6);"));
            let mut v = v();
            v.extend(values([("dome", dome)]));
            p.plane("relief", size, &["along", "light"], v,
                    "let n = i32(far);
                     var d = 1e6;
                     for (var k = -n; k <= n; k += 1) {
                         let q = p + vec2<i32>(0, k);
                         if (q.y < 0 || q.y >= along_size().y) { continue; }
                         let x = along(q).x;
                         let a = max(x, f32(abs(k)));
                         let b = min(x, f32(abs(k)));
                         d = min(d, select((a - b) * 2.19689941 + (2.0 * b - a) * 1.39999390, (a - 2.0 * b) + b * 2.19689941, a >= 2.0 * b));
                     }
                     if (d > 1e5) { d = 8191.0; }
                     return vec4<f32>(0.65 * sqrt(clamp(d / dome, 0.0, 1.0)) + 0.35 * light(p).x);");
        }
        None => {
            p.steps.push(Step::Copy { from: "light".into(), to: "relief".into() });
            p.steps.push(Step::Blur { plane: "relief".into(), sigma: [(6.0 * px).max(0.5); 2], past: Past::MirrorOnce });
        }
    }
    let foil = (0..1024).map(|i| {
        let c = ramp(how.colors, i as f32 / 1024.0);
        let m = c[0].max(c[1]).max(c[2]).max(1e-3);
        [c[0] / m, c[1] / m, c[2] / m, 0.0]
    });
    p.steps.push(Step::Put { to: "foil".into(), size: [1024, 1], data: foil.collect() });
    let env: Vec<String> = ENV.iter().map(|e| format!("vec2<f32>({:?}, {:?})", e[0], e[1])).collect();
    let v = values([("k", RELIEF * px / 8.0), ("phase", how.phase), ("bands", how.bands * 0.3), ("iris", how.iris), ("sheen", how.sheen),
                    ("side", 0.9 / size[0].max(size[1]) as f64)]);
    p.plane("metal", size, &[pic, "light", "relief", "foil"], v, format!(
        "let n = relief_size();
         var e: array<f32, 9>;
         for (var i = 0; i < 9; i += 1) {{ e[i] = relief(mirrored(p + vec2<i32>(i % 3 - 1, i / 3 - 1), n)).x; }}
         let gx = ((e[2] - e[0]) + 2.0 * (e[5] - e[3]) + (e[8] - e[6])) * k;
         let gy = ((e[6] - e[0]) + 2.0 * (e[7] - e[1]) + (e[8] - e[2])) * k;
         let l = sqrt(gx * gx + gy * gy + 1.0);
         let up = gy / l;
         let right = -gx / l;
         let q = 0.05 + phase - 0.5 * up + bands * (1.0 - light(p).x);
         var table = array<vec2<f32>, 8>({env});
         let at = q - floor(q);
         var lit = 1.0;
         for (var i = 0; i < 7; i += 1) {{
             if (at >= table[i].x && at < table[i + 1].x) {{
                 lit = table[i].y + (table[i + 1].y - table[i].y) * (at - table[i].x) / (table[i + 1].x - table[i].x);
             }}
         }}
         // OpenCV's own arc tangent, in turns
         let ax = abs(right);
         let ay = abs(up);
         let c = min(ax, ay) / (max(ax, ay) + 2.220446e-16);
         let s = c * c;
         var turn = (((-0.04432655554792128 * s + 0.1555786518463281) * s - 0.3258083974640975) * s + 0.9997878412794807) * c / 6.283185307;
         if (ax < ay) {{ turn = 0.25 - turn; }}
         if (right < 0.0) {{ turn = 0.5 - turn; }}
         if (up < 0.0) {{ turn = 1.0 - turn; }}
         let u = 0.8 * q + 0.35 * turn + (f32(p.x) * side + f32(p.y) * side) + 0.5 * phase;
         let tint = foil(vec2<i32>(i32(floor(fract(u) * 1024.0)) % 1024, 0)).xyz;
         let hot = clamp((lit - 0.85) / 0.15, 0.0, 1.0);
         let metal = (lit * ((1.0 - iris) + iris * tint)) * (1.0 - hot) + lit * hot;
         return vec4<f32>(unit3(unit3({pic}(p).xyz) * (1.0 - sheen) + metal * sheen), 1.0);", env = env.join(", ")));
}

/// The colours of the plane `laid` (times their coverage, its fourth) run out past its rim, in the plane `ink`.
fn colours(p: &mut Plan, size: [u32; 2]) {
    p.steps.push(Step::Copy { from: "laid".into(), to: "near".into() });
    p.steps.push(Step::Blur { plane: "near".into(), sigma: [3.0; 2], past: Past::MirrorOnce });
    p.plane("ink", size, &["laid", "near"], Vec::new(),
            "let c = laid(p);
             let n = near(p);
             return vec4<f32>(unit3(select(n.xyz / (n.w + 1e-6), c.xyz / max(c.w, 1e-6), c.w > 1e-3)), c.w);");
}

/// A mask's box a row at a time: `n` pixels from `n / 2` before, seen in a mirror past the edge.
fn along(p: &mut Plan, from: &'static str, to: &'static str, size: [u32; 2], n: i64) {
    p.plane(to, size, &[from], values([("n", n as f64)]), format!(
        "var s = vec4<f32>(0.0);
         let w = {from}_size();
         for (var k = 0; k < i32(n); k += 1) {{ s += {from}(mirrored(p + vec2<i32>(k - i32(n) / 2, 0), w)); }}
         return s / n;"));
}

/// A home video tape (picturefx.tape with the look's own settings) of `ink` into `out_ink`.
fn tape(p: &mut Plan, size: [u32; 2], t: f64, k: f64) {
    const CHROMA: f64 = 7.0;
    const SOFT: f64 = 1.4;
    const NOISE: f64 = 0.05;
    let [w, h] = size;
    let mut rng = Rng::new(&[7u64, 0, 21, (t * 1000.0).round_ties_even() as i64 as u64][..]);
    let streak = ((3.0 * k).round_ties_even() as u32).max(1);
    let (ny, nc) = ([(w / streak).max(2), h], [(w / (4 * streak)).max(2), (h / 2).max(2)]);
    let mut normals = Normals::new(rng);
    let y: Vec<[f32; 4]> = (0..ny[0] * ny[1]).map(|_| [normals.next(), 0.0, 0.0, 0.0]).collect();
    let c: Vec<[f32; 4]> = (0..nc[0] * nc[1]).map(|_| [normals.next(), normals.next(), 0.0, 0.0]).collect();
    rng = normals.done();
    let torn = np::convolve(&rng.standard_normals(h as usize), &[1.0 / 3.0; 3], Mode::Same);
    let period = (4.0 * k) as f32;
    let rows = torn.iter().enumerate().map(|(y, v)| {
        [(1.2 * k) as f32 * *v as f32, 1.0 - 0.35 * (0.5 - 0.5 * (std::f32::consts::TAU * y as f32 / period).cos()), 0.0, 0.0]
    });
    p.steps.push(Step::Put { to: "rows".into(), size: [1, h], data: rows.collect() });
    for (to, n, data) in [("grain_y", ny, y), ("grain_c", nc, c)] {
        p.steps.push(Step::Put { to: "grain_small".into(), size: n, data });
        p.steps.push(Step::Resize { from: "grain_small".into(), to: to.into(), size, by: By::Linear });
    }
    p.plane("tone", size, &["ink"], Vec::new(),
            "let c = ink(p).xyz;
             let y = 0.299 * c.x + 0.587 * c.y + 0.114 * c.z;
             return vec4<f32>(y, (c.x - y) * 0.713, (c.z - y) * 0.564, 0.0);");
    let (s, r) = (SOFT * k, CHROMA * k);
    along(p, "tone", "bled", size, ((2.0 * r).round_ties_even() as i64).max(1));
    p.steps.push(Step::Blur { plane: "tone".into(), sigma: [s, (0.35 * s).max(0.3)], past: Past::MirrorOnce });
    p.steps.push(Step::Blur { plane: "bled".into(), sigma: [(0.5 * r).max(0.3), (0.6 * k).max(0.3)], past: Past::MirrorOnce });
    p.plane("played", size, &["tone", "bled", "grain_y", "grain_c"], values([("shift", 0.6 * r), ("noise", NOISE)]),
            "let y = tone(p).x + noise * grain_y(p).x;
             let c = bled_at(vec2<f32>(f32(p.x) - shift, f32(p.y))).yz * 0.85 + 0.5 * noise * grain_c(p).xy;
             return vec4<f32>(y + 1.403 * c.x, y - 0.714 * c.x - 0.344 * c.y, y + 1.773 * c.y, 0.0);");
    p.plane("ink", size, &["played", "rows"], Vec::new(),
            "let r = rows(vec2<i32>(0, p.y));
             let x = f32(p.x) + r.x;
             let i = i32(floor(x));
             let n = played_size();
             let c = mix(played(mirrored(vec2<i32>(i, p.y), n)).xyz, played(mirrored(vec2<i32>(i + 1, p.y), n)).xyz, x - floor(x));
             return vec4<f32>(unit3(c * r.y), old.w);");
}

/// A copy printed in `look`: `rgb` its colours times its coverage and `cov` its coverage (single floats), both over a box
/// `area`, `k` px at 1080 on it, its own first pixel at `origin`, the clip's second `t`.
#[allow(clippy::too_many_arguments)]
pub fn print(cx: &mut Ctx, look: Look, rgb: &wgpu::Buffer, cov: &wgpu::Buffer, area: &Area, k: f64, origin: [f64; 2], t: f64) -> Result<()> {
    const SRC: &str = "@group(0) @binding(0) var<uniform> P: vec4<u32>;
        @group(0) @binding(1) var<storage, read_write> rgb: array<vec4<f32>>;
        @group(0) @binding(2) var<storage, read_write> cov: array<f32>;
        @group(0) @binding(3) var<storage, read_write> laid: array<vec4<f32>>;
        @compute @workgroup_size(16, 16)
        fn print_in(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.y * P.x + id.x;
            if (id.x < P.x && id.y < P.y) { laid[i] = vec4<f32>(rgb[i].xyz, cov[i]); }
        }
        @compute @workgroup_size(16, 16)
        fn print_out(@builtin(global_invocation_id) id: vec3<u32>) {
            let i = id.y * P.x + id.x;
            if (id.x < P.x && id.y < P.y) { rgb[i] = laid[i]; cov[i] = laid[i].w; }
        }";
    let size = [area.w, area.h];
    let laid = cx.scratch("look.laid", plane_bytes(area.w, area.h));
    let bind = [(1, rgb), (2, cov), (3, &laid)];
    kit::pass(cx, ("fx_print", SRC), "print_in", &[area.w, area.h, 0u32, 0], &bind, (area.w, area.h));
    let mut p = Plan::default();
    p.give("laid", laid.clone(), size);
    if look != Look::Pixel {
        colours(&mut p, size);
    }
    let place = [("ox", origin[0]), ("oy", origin[1])];
    match look {
        Look::Halftone => {
            let a = 15f64.to_radians();
            let cell = (10.0 * k).max(3.0);
            let mut v = values(place);
            v.extend(values([("cell", cell), ("cs", a.cos()), ("sn", a.sin())]));
            p.formula("laid", None, &["ink"], v,
                      "let c = ink(p);
                       var h = to_hsv(c.xyz);
                       h.y = clamp(h.y * 1.6 + 0.2, 0.0, 1.0);
                       h.z = h.z * 0.88;
                       let dark = from_hsv(h);
                       let paper = vec3<f32>(0.97, 0.94, 0.86);
                       let w = vec3<f32>(0.2126, 0.7152, 0.0722);
                       let lp = dot(paper, w);
                       let d = clamp((lp - dot(c.xyz, w)) / max(lp - dot(dark, w), 1e-3), 0.1, 0.72);
                       let q = vec2<f32>(p) - vec2<f32>(ox, oy);
                       let g = vec2<f32>(q.x * cs + q.y * sn, q.y * cs - q.x * sn) / cell;
                       let r = sqrt(d / 3.14159265) * cell;
                       let dot_ = clamp(r - length(g - round(g)) * cell + 0.5, 0.0, 1.0);
                       return vec4<f32>((paper * (1.0 - dot_) + dark * dot_) * c.w, c.w);");
        }
        Look::Flat => {
            let n = ((9.0 * k).round_ties_even() as i64 | 1).max(3);
            p.plane("even", size, &["ink"], values([("n", n as f64)]),
                    "let r = i32(n) / 2;
                     let need = u32(i32(n) * i32(n) / 2 + 1);
                     var lo = vec3<u32>(0u);
                     for (var b = 7u; b < 8u; b -= 1u) {
                         let mid = lo + vec3<u32>(1u << b);
                         var under = vec3<u32>(0u);
                         for (var y = -r; y <= r; y += 1) {
                             for (var x = -r; x <= r; x += 1) {
                                 let v = vec3<u32>(ink(p + vec2<i32>(x, y)).xyz * 255.0 + 0.5);
                                 under += select(vec3<u32>(0u), vec3<u32>(1u), v < mid);
                             }
                         }
                         lo = select(lo, mid, under < vec3<u32>(need));
                         if (b == 0u) { break; }
                     }
                     var h = to_hsv(vec3<f32>(lo) / 255.0);
                     h.x = (round(h.x / 30.0) * 30.0) % 360.0;
                     h.y = select(0.85, 0.0, h.y < 0.12);
                     h.z = select(select(0.95, 0.62, h.z <= (0.62 + 0.95) / 2.0), 0.3, h.z <= (0.3 + 0.62) / 2.0);
                     return vec4<f32>(from_hsv(h), ink(p).w);");
            p.plane("seam", size, &["even"], Vec::new(),
                    "let c = vec3<i32>(even(p).xyz * 255.0 + 0.5);
                     let a = vec3<i32>(even(p - vec2<i32>(1, 0)).xyz * 255.0 + 0.5);
                     let b = vec3<i32>(even(p - vec2<i32>(0, 1)).xyz * 255.0 + 0.5);
                     return vec4<f32>(select(0.0, 1.0, any(c != a) || any(c != b)), select(0.0, 1.0, even(p).w < 0.5), 0.0, 0.0);");
            let (rim, inner) = ((7.0 * k).max(1.5) + 0.5, (3.0 * k).max(1.0) * 0.5 + 0.5);
            p.formula("laid", None, &["even", "seam"], values([("rim", rim), ("inner", inner)]),
                      "let r = i32(ceil(max(rim, inner)));
                       var d = vec2<f32>(1e6);
                       for (var y = -r; y <= r; y += 1) {
                           for (var x = -r; x <= r; x += 1) {
                               let s = seam_or(p + vec2<i32>(x, y)).xy;
                               d = min(d, select(vec2<f32>(1e6), vec2<f32>(length(vec2<f32>(f32(x), f32(y)))), s > vec2<f32>(0.5)));
                           }
                       }
                       let line = max(clamp(rim - d.y, 0.0, 1.0), clamp(inner - d.x, 0.0, 1.0));
                       let c = even(p);
                       return vec4<f32>((c.xyz * (1.0 - line) + vec3<f32>(0.13, 0.07, 0.2) * line) * c.w, c.w);");
        }
        Look::Vhs => {
            tape(&mut p, size, t, k);
            let r = 7.0 * k;
            along(&mut p, "laid", "ghost", size, ((2.0 * r).round_ties_even() as i64).max(1));
            p.formula("laid", None, &["ink", "ghost"], values([("shift", 0.6 * r)]),
                      "let a = max(old.w, 0.55 * ghost_in(vec2<f32>(f32(p.x) - shift, f32(p.y))).w);
                       return vec4<f32>(ink(p).xyz * a, a);");
        }
        Look::Pixel => {
            let b = ((12.0 * k).round_ties_even() as i64).max(2);
            let o = origin.map(|v| (-(v.round_ties_even() as i64)).rem_euclid(b));
            let n = [0, 1].map(|i| (size[i] as i64 + o[i] + b - 1) as u32 / b as u32);
            let v = || values([("b", b as f64), ("ox", o[0] as f64), ("oy", o[1] as f64)]);
            p.plane("blocks", n, &["laid"], v(),
                    "var s = vec4<f32>(0.0);
                     let n = i32(b);
                     for (var y = 0; y < n; y += 1) {
                         for (var x = 0; x < n; x += 1) { s += laid_or(p * n + vec2<i32>(x - i32(ox), y - i32(oy))); }
                     }
                     s = s / (b * b);
                     if (s.w < 0.5) { return vec4<f32>(0.0); }
                     return vec4<f32>(round(unit3(s.xyz / max(s.w, 1e-6)) * 3.0) / 3.0, 1.0);");
            p.formula("laid", None, &["blocks"], v(), "return blocks((p + vec2<i32>(i32(ox), i32(oy))) / i32(b));");
        }
        Look::Chrome => {
            p.plane("whole", size, &["laid"], Vec::new(), "return laid(p).wwww;");
            let how = Sheen { phase: 0.15 * t, colors: &[[1.0, 0.8, 0.95], [0.75, 0.95, 1.0]], sheen: 1.0, iris: 0.65, bands: 2.5 };
            sheen(&mut p, "ink", Some("whole"), size, k, &how);
            p.formula("laid", None, &["metal"], Vec::new(), "return vec4<f32>(metal(p).xyz * old.w, old.w);");
        }
    }
    p.run_aside(cx, &[], &[])?;
    kit::pass(cx, ("fx_print", SRC), "print_out", &[area.w, area.h, 0u32, 0], &bind, (area.w, area.h));
    Ok(())
}
