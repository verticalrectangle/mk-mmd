//! Palette-slot colours of the café and bedroom props and sets (`props/cafe_colors.py`): every colour is a blend of
//! palette slots mixed in linear light, so a prop follows the project's palette.
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use anyhow::{Result, anyhow, bail};
use mk_base::palette::{self, Palette};

const NEUTRAL: [&str; 4] = ["base", "surface", "overlay", "text"];

fn to_oklab([r, g, b]: [f64; 3]) -> [f64; 3] {
    let l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
    let m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
    let s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
    let [l, m, s] = [l, m, s].map(|v| v.max(0.0).powf(1.0 / 3.0));
    [
        0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
        1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
        0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s,
    ]
}

fn from_oklab([l, a, b]: [f64; 3]) -> [f64; 3] {
    let [l, m, s] = [
        l + 0.3963377774 * a + 0.2158037573 * b,
        l - 0.1055613458 * a - 0.0638541728 * b,
        l - 0.0894841775 * a - 1.2914855480 * b,
    ]
    .map(|v| v.powi(3));
    [
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    ]
}

/// How a blend is turned after mixing: `k` scales the brightness, `hue` (degrees) and `chroma` tilt it in OKLab.
#[derive(Clone, Copy, Debug)]
pub struct Tilt {
    pub k: f64,
    pub hue: f64,
    pub chroma: f64,
    pub a: f64,
}

pub const TILT: Tilt = Tilt { k: 1.0, hue: 0.0, chroma: 1.0, a: 1.0 };

/// Palette slots as linear RGBA. The default is the Dawn palette; a prop's slots go over it.
#[derive(Debug)]
pub struct Colors {
    p: Palette,
    /// The slots read so far, a bit each by their place in the palette.
    used: AtomicU32,
}

impl Clone for Colors {
    fn clone(&self) -> Colors {
        Colors { p: self.p.clone(), used: AtomicU32::new(self.used.load(Relaxed)) }
    }
}

impl Colors {
    /// `slots`: a palette's (or a prop's) slot colours; names that are no palette slot are left out.
    pub fn new<'a>(slots: impl IntoIterator<Item = (&'a str, &'a str)>) -> Result<Colors> {
        let mut p = palette::get("rose-pine-dawn", [])?;
        for (k, v) in slots {
            if p.get(k).is_some() {
                p.set(k, v);
            }
        }
        Ok(Colors { p, used: AtomicU32::new(0) })
    }

    /// Every slot with its colour.
    pub fn slots(&self) -> impl Iterator<Item = (&str, &str)> {
        self.p.slots()
    }

    /// {slot: '#rrggbb'} of the slots read so far, by name (a card's `slots`).
    pub fn resolved(&self) -> serde_json::Map<String, serde_json::Value> {
        let used = self.used.load(Relaxed);
        let mut slots: Vec<_> = self.p.slots().enumerate().filter(|(i, _)| used >> i & 1 == 1).map(|x| x.1).collect();
        slots.sort();
        slots.into_iter().map(|(k, v)| (k.to_owned(), v.into())).collect()
    }

    fn read(&self, name: &str) -> [f64; 3] {
        if let Some(i) = self.p.slots().position(|s| s.0 == name) {
            self.used.fetch_or(1 << i, Relaxed);
        }
        self.linear(name)
    }

    fn linear(&self, name: &str) -> [f64; 3] {
        let hex = self.p.get(name).unwrap_or_else(|| panic!("no palette slot {name:?}"));
        palette::linear(hex).unwrap_or_else(|e| panic!("palette slot {name:?}: {e}"))
    }

    pub fn slot(&self, name: &str) -> [f64; 4] {
        self.slot_a(name, 1.0)
    }

    pub fn slot_a(&self, name: &str, a: f64) -> [f64; 4] {
        let [r, g, b] = self.read(name);
        [r, g, b, a]
    }

    /// Slots mixed by weight (normalised).
    pub fn blend(&self, w: &[(&str, f64)]) -> [f64; 4] {
        self.blend_with(w, TILT)
    }

    pub fn blend_with(&self, w: &[(&str, f64)], t: Tilt) -> [f64; 4] {
        let sum: f64 = w.iter().map(|x| x.1).sum();
        let total = if sum == 0.0 { 1.0 } else { sum };
        let mut rgb = [0.0; 3];
        for &(name, wt) in w {
            let c = self.read(name);
            for i in 0..3 {
                rgb[i] += c[i] * wt / total;
            }
        }
        if t.hue != 0.0 || t.chroma != 1.0 {
            let [l, a, b] = to_oklab(rgb);
            let (ch, h) = (a.hypot(b) * t.chroma, b.atan2(a) + t.hue.to_radians());
            rgb = from_oklab([l, ch * h.cos(), ch * h.sin()]);
        }
        let [r, g, b] = rgb.map(|v| (v * t.k).clamp(0.0, 1.0));
        [r, g, b, t.a]
    }

    /// The tint of a light: the blend scaled so its brightest channel is `k`.
    pub fn light(&self, w: &[(&str, f64)], k: f64) -> [f64; 4] {
        self.light_with(w, Tilt { k, ..TILT })
    }

    /// The same with the blend tilted first; its `k` scales the tint.
    pub fn light_with(&self, w: &[(&str, f64)], t: Tilt) -> [f64; 4] {
        let k = t.k;
        let [r, g, b, _] = self.blend_with(w, Tilt { k: 1.0, ..t });
        let top = r.max(g).max(b);
        let m = if top == 0.0 { 1.0 } else { top };
        [r / m * k, g / m * k, b / m * k, 1.0]
    }

    /// The slot that `paper` (the lightest neutral) or `ink` (the darkest) names in this palette.
    pub fn neutral(&self, which: &str) -> &'static str {
        let lum = |n: &str| mk_base::colour::luminance(self.linear(n));
        let mut best = NEUTRAL[0];
        for n in &NEUTRAL[1..] {
            if if which == "paper" { lum(n) > lum(best) } else { lum(n) < lum(best) } {
                best = n;
            }
        }
        best
    }

    /// `#rrggbb` of a colour spec: a palette slot, `paper` / `ink`, a `#hex` or a mix `a:b:t` of two such.
    pub fn hex(&self, spec: &str) -> Result<String> {
        let parts: Vec<&str> = spec.split(':').collect();
        match parts[..] {
            [a, b, t] => {
                let t: f64 = t.trim().parse().map_err(|_| anyhow!("colour '{spec}': bad mix weight"))?;
                if !(0.0..=1.0).contains(&t) {
                    bail!("colour '{spec}': the mix weight must be in 0..1");
                }
                palette::mix(&self.hex(a)?, &self.hex(b)?, t)
            }
            [name] if !name.is_empty() => {
                if name.starts_with('#') {
                    return Ok(name.to_owned());
                }
                let name = if matches!(name, "paper" | "ink") { self.neutral(name) } else { name };
                let have = self.p.get(name).ok_or_else(|| {
                    let mut slots: Vec<_> = self.p.slots().map(|(k, _)| format!("'{k}'")).collect();
                    slots.sort();
                    anyhow!("palette slot '{name}' (have [{}])", slots.join(", "))
                })?;
                self.read(name);
                Ok(have.to_owned())
            }
            _ => {
                bail!("colour '{spec}': expected a palette slot, 'paper', 'ink', '#hex' or 'a:b:t'")
            }
        }
    }
}

/// Two colours mixed in linear light.
pub fn mix(a: [f64; 4], b: [f64; 4], t: f64) -> [f64; 4] {
    std::array::from_fn(|i| a[i] * (1.0 - t) + b[i] * t)
}

/// A colour's brightness scaled, its alpha kept.
pub fn shade([r, g, b, a]: [f64; 4], k: f64) -> [f64; 4] {
    let [r, g, b] = [r, g, b].map(|v| (v * k).clamp(0.0, 1.0));
    [r, g, b, a]
}
