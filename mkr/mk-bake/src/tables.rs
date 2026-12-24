//! Blender 4.2's view transforms (its OpenColorIO configuration for an sRGB display) as the look-up tables mkr reads.
//! Grade A against Blender's own output saved in 16 bits: at most 3 steps of 65535 apart (7 for `AgX - Punchy`).

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::{Result, anyhow, ensure};
use glam::{DMat3, DVec3};
use rayon::prelude::*;
use serde_json::{Value, json};

/// A view transform as a table: its record (`n`, `lo`, `hi`, `zero`, `floor`) and its values.
#[derive(Clone)]
pub struct Table {
    pub rec: Value,
    pub values: Arc<Vec<u8>>,
}

/// The table's side, and the stops its axes span: value `i` of an axis is `2^(LO + (HI - LO) i / (N - 1))`.
const N: usize = 65;
const LO: f64 = -12.5;
const HI: f64 = 12.5;

/// A cube of colours, red the fastest.
struct Cube {
    n: usize,
    v: Vec<DVec3>,
}

fn u16s(b: &[u8]) -> impl Iterator<Item = f64> + '_ {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f64 / 65535.0)
}

impl Cube {
    fn of(v: impl Iterator<Item = f64>) -> Cube {
        let v: Vec<f64> = v.collect();
        let v: Vec<DVec3> = v.chunks_exact(3).map(DVec3::from_slice).collect();
        Cube { n: (v.len() as f64).cbrt().round() as usize, v }
    }

    /// The colour at `x` in the unit cube, between the corners of the tetrahedron it is in.
    fn at(&self, x: DVec3) -> DVec3 {
        let x = x.clamp(DVec3::ZERO, DVec3::ONE) * (self.n - 1) as f64;
        let base = x.floor().min(DVec3::splat((self.n - 2) as f64));
        let f = (x - base).to_array();
        let step = [1, self.n, self.n * self.n];
        let mut at = base.to_array().iter().zip(step).map(|(&b, s)| b as usize * s).sum::<usize>();
        let mut axes = [0, 1, 2];
        axes.sort_by(|&a, &b| f[b].total_cmp(&f[a]));
        let mut out = self.v[at] * (1.0 - f[axes[0]]);
        for (k, &a) in axes.iter().enumerate() {
            at += step[a];
            out += self.v[at] * (f[a] - axes.get(k + 1).map_or(0.0, |&b| f[b]));
        }
        out
    }
}

/// AgX's image formation; the colours outside Rec.2020 brought in; Filmic's desaturation; Filmic's contrast curves.
static AGX: LazyLock<Cube> = LazyLock::new(|| Cube::of(u16s(include_bytes!("../data/agx.u16"))));
static LUMINANCE: LazyLock<Cube> = LazyLock::new(|| {
    Cube::of(include_bytes!("../data/luminance.f32").chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64))
});
static FILMIC: LazyLock<Cube> = LazyLock::new(|| Cube::of(u16s(include_bytes!("../data/filmic.u16"))));
static CONTRAST: LazyLock<Vec<Vec<f64>>> =
    LazyLock::new(|| include_bytes!("../data/filmic_contrast.u16").chunks_exact(2 * 4096).map(|c| u16s(c).collect()).collect());
/// The looks of [`CONTRAST`]'s curves; the fourth is Filmic's own.
const CONTRASTS: [&str; 7] = [
    "Very High Contrast", "High Contrast", "Medium High Contrast", "Medium Contrast", "Medium Low Contrast", "Low Contrast",
    "Very Low Contrast",
];

/// A matrix by its rows.
const fn rows(m: [[f64; 3]; 3]) -> DMat3 {
    let [a, b, c] = m;
    DMat3::from_cols_array(&[a[0], b[0], c[0], a[1], b[1], c[1], a[2], b[2], c[2]])
}
/// CIE XYZ (D65) to linear Rec.709 and Rec.2020; FilmLight's E-Gamut to XYZ; AgX's inset of the primaries.
const REC709: DMat3 = rows([
    [3.2404373564920070, -1.5371305409000549, -0.4985288240756933], [-0.9692674982687597, 1.8760136862977035, 0.0415560804587997],
    [0.0556434463874256, -0.2040259700872272, 1.0572254813610864],
]);
const REC2020: DMat3 = rows([
    [1.7166634277958805, -0.3556733197301399, -0.2533680878902478], [-0.6666738361988869, 1.6164557398246981, 0.0157682970961337],
    [0.0176424817849772, -0.0427769763827532, 0.9422432810184308],
]);
const E_GAMUT: DMat3 = rows([
    [0.7053968501, 0.1640413283, 0.08101774865], [0.2801307241, 0.8202066415, -0.1003373656],
    [-0.1037815116, -0.07290725703, 1.265746519],
]);
const INSET: DMat3 = rows([
    [0.856627153315983, 0.0951212405381588, 0.0482516061458583], [0.137318972929847, 0.761241990602591, 0.101439036467562],
    [0.11189821299995, 0.0767994186031903, 0.811302368396859],
]);
const GREY: DVec3 = DVec3::new(0.2658180370250449, 0.59846986045365, 0.1357121025213052);

/// Scene light as stops, 0 to 1 over 25 of them.
const FIRST: f64 = -12.47393;
fn stops(x: DVec3) -> DVec3 {
    x.max(DVec3::splat(f32::MIN_POSITIVE as f64)).map(|v| (v.log2() - FIRST) / 25.0)
}
fn light(y: DVec3) -> DVec3 {
    y.map(|v| (v * 25.0 + FIRST).exp2())
}

fn encoded(x: f64) -> f64 {
    if x <= 0.0030399346397784323 { x * 12.923210180787855 } else { 1.055 * x.powf(1.0 / 2.4) - 0.055 }
}

/// AgX's picture of light in E-Gamut.
fn agx(e: DVec3) -> DVec3 {
    AGX.at(stops(e)).map(|v| encoded(v.max(0.0).powf(2.4)))
}

/// What an AgX look does to the picture's log colours.
#[derive(Clone, Copy)]
enum Grade {
    Contrast { contrast: f64, saturation: f64 },
    Greyscale,
    Punchy,
}

/// A curve that darkens below `END`: slope `m` up to `START`, 1 from `END` on, both kept in their place.
fn shadows(l: f64, m: f64) -> f64 {
    const START: f64 = 0.1;
    const END: f64 = 0.4;
    let h = (END - START) / 2.0;
    let mid = START + h;
    let slope = 2.0 - (m + 1.0) / 2.0;
    let d = l - START;
    match l {
        l if l >= END => l,
        l if l >= mid => START + (m + slope) / 2.0 * h + slope * (l - mid) + (1.0 - slope) / (2.0 * h) * (l - mid).powi(2),
        l if l >= START => START + m * d + (slope - m) / (2.0 * h) * d * d,
        _ => START + m * d,
    }
}

impl Grade {
    fn of(look: &str) -> Option<Grade> {
        let c = |contrast, saturation| Some(Grade::Contrast { contrast, saturation });
        match look {
            "Very High Contrast" => c(1.57, 0.9),
            "High Contrast" => c(1.4, 0.95),
            "Medium High Contrast" => c(1.2, 1.0),
            "Base Contrast" => c(1.0, 1.0),
            "Medium Low Contrast" => c(0.9, 1.05),
            "Low Contrast" => c(0.8, 1.1),
            "Very Low Contrast" => c(0.7, 1.15),
            "Greyscale" => Some(Grade::Greyscale),
            "Punchy" => Some(Grade::Punchy),
            _ => None,
        }
    }

    fn on(self, l: DVec3) -> DVec3 {
        match self {
            Grade::Contrast { contrast, saturation } => {
                let l = (l - 0.4) * contrast + 0.4;
                let y = DVec3::splat(l.dot(DVec3::new(0.2126, 0.7152, 0.0722)));
                y + (l - y) * saturation
            }
            Grade::Greyscale => stops(DVec3::splat(light(l).dot(GREY))),
            Grade::Punchy => l.map(|v| shadows(shadows(v, 0.2), 0.35).max(0.0).powf(1.0912)),
        }
    }
}

fn along(c: &[f64], x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0) * (c.len() - 1) as f64;
    let i = (x as usize).min(c.len() - 2);
    c[i] + (c[i + 1] - c[i]) * (x - i as f64)
}
/// Where a rising curve reaches `y`.
fn back(c: &[f64], y: f64) -> f64 {
    let i = c.partition_point(|&v| v <= y).clamp(1, c.len() - 1);
    let (a, b) = (c[i - 1], c[i]);
    let f = if b > a { ((y - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
    ((i - 1) as f64 + f) / (c.len() - 1) as f64
}

/// A view transform and its look, on linear Rec.709 light.
#[derive(Clone, Copy)]
enum View {
    Standard,
    Agx(Option<Grade>),
    /// The look's curve, when it has one of its own.
    Filmic(Option<usize>),
}

impl View {
    fn of(transform: &str, look: &str) -> Result<View> {
        let plain = look == "None" || look.is_empty();
        let unknown = || anyhow!("the look '{look}' of the view transform '{transform}' is not one mkr has");
        match transform {
            "Standard" if plain => Ok(View::Standard),
            "AgX" if plain => Ok(View::Agx(None)),
            "AgX" => look.strip_prefix("AgX - ").and_then(Grade::of).map(|g| View::Agx(Some(g))).ok_or_else(unknown),
            "Filmic" if plain => Ok(View::Filmic(None)),
            "Filmic" => CONTRASTS.iter().position(|c| *c == look).map(|c| View::Filmic(Some(c))).ok_or_else(unknown),
            _ => Err(anyhow!("the view transform '{transform}' with look '{look}' is not one mkr has (Standard, AgX, Filmic)")),
        }
    }

    fn see(self, x: DVec3, to_e: &DMat3) -> DVec3 {
        match self {
            View::Standard => x.map(encoded),
            View::Agx(None) => agx(*to_e * x),
            View::Agx(Some(g)) => {
                let wide = light(LUMINANCE.at(stops(*to_e * x)));
                let log = stops(INSET * (REC2020 * E_GAMUT * wide));
                let graded = REC2020.inverse() * (INSET.inverse() * light(g.on(log)));
                agx(E_GAMUT.inverse() * graded)
            }
            View::Filmic(look) => {
                let log = |x: DVec3| FILMIC.at(stops(x)) / 0.66;
                let own = &CONTRAST[3];
                let x = match look {
                    None => x,
                    // the look's space goes back to light by a shorter range than it came
                    Some(c) => {
                        let y = log(x);
                        let y = if c == 3 { y } else { y.map(|v| back(own, along(&CONTRAST[c], v))) };
                        y.map(|v| (v * 16.5 + FIRST).exp2())
                    }
                };
                log(x).map(|v| along(own, v))
            }
        }
    }
}

type Asked = (String, String, u64, u64);
static MADE: LazyLock<Mutex<HashMap<Asked, Table>>> = LazyLock::new(Mutex::default);

/// The table of a view transform with its look, exposure (stops) and gamma.
pub fn table(transform: &str, look: &str, exposure: f64, gamma: f64) -> Result<Table> {
    let asked = (transform.to_owned(), look.to_owned(), exposure.to_bits(), gamma.to_bits());
    if let Some(t) = MADE.lock().expect("no maker panics").get(&asked) {
        return Ok(t.clone());
    }
    let view = View::of(transform, look)?;
    let to_e = E_GAMUT.inverse() * REC709.inverse();
    let gain = exposure.exp2();
    let see = |x: DVec3| -> [f32; 3] {
        let y = view.see(x * gain, &to_e);
        let y = if gamma == 1.0 { y } else { y.map(|v| v.max(0.0).powf(1.0 / gamma)) };
        y.to_array().map(|v| ((v.clamp(0.0, 1.0) * 65535.0).round() / 65535.0) as f32)
    };
    let axis: Vec<f64> = (0..N).map(|i| (LO + (HI - LO) * i as f64 / (N - 1) as f64).exp2()).collect();
    let values: Vec<[f32; 3]> = (0..N * N * N).into_par_iter().with_min_len(4096)
        .map(|i| see(DVec3::new(axis[i % N], axis[i / N % N], axis[i / N / N]))).collect();
    let rec = json!({"n": N, "lo": LO, "hi": HI, "zero": see(DVec3::ZERO), "floor": see(DVec3::splat(axis[0]))});
    let t = Table { rec, values: Arc::new(bytemuck::cast_slice(&values).to_vec()) };
    MADE.lock().expect("no maker panics").insert(asked, t.clone());
    Ok(t)
}

/// The table of a view record.
pub fn of(view: &Value) -> Result<Table> {
    ensure!(view["curve"] != true, "a view with a curve mapping is not baked");
    ensure!(view["display"] == "sRGB", "the display {} is not one mkr has (sRGB)", view["display"]);
    let f = |k: &str, or: f64| view[k].as_f64().unwrap_or(or);
    table(view["transform"].as_str().unwrap_or(""), view["look"].as_str().unwrap_or("None"), f("exposure", 0.0), f("gamma", 1.0))
}

/// The table flat looks are drawn through.
pub fn looks() -> Result<Table> {
    table("Standard", "None", 0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Blender 4.2.3's own values (16 bits) of three lights through a transform.
    #[test]
    fn as_blender_shows_them() {
        let lights = CASES_LIGHTS.map(|[r, g, b]| r + N * (g + N * b));
        for (transform, look, exposure, gamma, want) in CASES {
            let t = table(transform, look, exposure, gamma).unwrap();
            let v: &[[f32; 3]] = bytemuck::cast_slice(&t.values);
            for (&i, want) in lights.iter().zip(want) {
                for (x, w) in v[i].iter().zip(want) {
                    let d = (x * 65535.0 - w as f32).abs();
                    assert!(d <= 7.5, "{transform}, {look}, light {i}: {} for {w}", x * 65535.0);
                }
            }
        }
        assert!(table("AgX", "Medium High Contrast", 0.0, 1.0).is_err(), "Blender's name has the transform before it");
    }

    /// Places on the table's axes.
    const CASES_LIGHTS: [[usize; 3]; 3] = [[32, 34, 30], [20, 30, 26], [40, 28, 36]];
    #[rustfmt::skip]
    const CASES: [(&str, &str, f64, f64, [[u32; 3]; 3]); 15] = [
        ("Standard", "None", 0.0, 1.0, [[65535, 65535, 51570], [14251, 51570, 31531], [65535, 40425, 65535]]),
        ("AgX", "None", 0.0, 1.0, [[50868, 54394, 46839], [25895, 44926, 32570], [65345, 53046, 57779]]),
        ("AgX", "AgX - Punchy", 0.0, 1.0, [[45822, 50218, 40684], [13927, 38213, 24319], [64585, 48463, 54503]]),
        ("AgX", "AgX - Greyscale", 0.0, 1.0, [[52911, 52911, 52911], [40371, 40371, 40371], [58006, 58006, 58006]]),
        ("AgX", "AgX - Very High Contrast", 0.0, 1.0, [[58122, 61544, 54461], [26411, 50854, 35383], [65535, 60817, 64468]]),
        ("AgX", "AgX - Medium Low Contrast", 0.0, 1.0, [[49247, 52771, 45075], [25647, 43833, 31945], [64560, 51150, 56199]]),
        ("AgX", "AgX - Very Low Contrast", 0.0, 1.0, [[45581, 49090, 41515], [25494, 41415, 31022], [61177, 47038, 52451]]),
        ("Filmic", "None", 0.0, 1.0, [[52902, 57418, 47285], [15535, 47285, 33931], [64621, 40814, 60791]]),
        ("Filmic", "Very High Contrast", 0.0, 1.0, [[58321, 61683, 52808], [8945, 52808, 34569], [65207, 44770, 63599]]),
        ("Filmic", "Medium Contrast", 0.0, 1.0, [[52902, 57418, 47285], [15535, 47285, 33931], [64621, 40814, 60791]]),
        ("Filmic", "Very Low Contrast", 0.0, 1.0, [[47856, 52464, 43044], [20006, 43044, 33533], [63195, 38215, 56669]]),
        ("AgX", "AgX - Medium High Contrast", -0.05, 1.0, [[53248, 57093, 49115], [23954, 46948, 32409], [65535, 55751, 60409]]),
        ("AgX", "None", 0.7, 1.2, [[56392, 58855, 53484], [38033, 52176, 42824], [65535, 57907, 61241]]),
        ("Standard", "None", -0.5, 0.8, [[54128, 65535, 40000], [7728, 40000, 21438], [65535, 29391, 65535]]),
        ("Filmic", "None", 0.3, 1.0, [[54773, 58844, 49562], [17456, 49562, 36589], [65008, 43408, 61804]]),
    ];
}
