//! Colour roles of the vehicles and instruments (`props/convertible_palette.py`): a role's colour is a palette slot, a
//! `#rrggbb`, a blend `slot:weight,slot:weight` mixed in linear light, or a mix `a:b:t` (the second weighs t, mixed in
//! sRGB) as a part of such a blend. A project recolours a prop by a role's name or by a palette slot in its `slots`.
//! Grade A.

use anyhow::{Result, anyhow};
use mk_base::palette::{self, Palette};
use mk_base::pyjson::{self, Repr};
use mk_base::table::Table;

/// Role -> colour, of the 1980s convertible.
pub const ROLES: &[(&str, &str)] = &[
    ("body", "love"),    // paint above the two-tone line
    ("lower", "muted"),  // paint below it
    ("stripe", "gold"),  // the pinstripe, cassette stripes
    ("trim", "text"),    // bright metal: bumper caps, window frame, mirrors, handles
    ("rubber", "base"),  // black rubber: the darkest slot, never pure black
    ("interior", "gold:5,rose:3,overlay:2"), // upholstery: a warm tan
    ("display", "foam"), // the digital cluster and radio displays
    ("headlamp", "text"),
    ("taillamp", "love"),
    ("glass", "foam"),
    ("wheel", "subtle"),
    ("boot", "overlay:3,base:2"), // padded top boot
];

/// Role colours from the palette slots and the prop's own, as linear RGB.
#[derive(Clone, Debug)]
pub struct Pal {
    pub palette: Palette,
    pub specs: Vec<(String, String)>,
}

/// A colour given by name (a role, a slot, a hex, a blend) or in linear RGB.
#[derive(Clone, Copy, Debug)]
pub enum Of<'a> {
    Named(&'a str),
    Linear([f64; 3]),
}
impl<'a> From<&'a str> for Of<'a> {
    fn from(s: &'a str) -> Of<'a> {
        Of::Named(s)
    }
}
impl From<[f64; 3]> for Of<'_> {
    fn from(c: [f64; 3]) -> Self {
        Of::Linear(c)
    }
}

/// `slot` is `(slot, 1)`, `slot:3` or `#rrggbb:3` its name and weight.
pub fn parse(part: &str) -> (&str, f64) {
    let part = part.trim();
    match part.rsplit_once(':').map(|(n, w)| (n, w.trim().parse())) {
        Some((name, Ok(w))) => (name, w),
        _ => (part, 1.0),
    }
}

impl Pal {
    /// `roles`: the prop's own table (the convertible's is [`ROLES`]).
    pub fn new(slots: &Table, roles: &[(&str, &str)]) -> Pal {
        let mut palette = palette::get("rose-pine-moon", []).expect("a palette of ours");
        let names: Vec<String> = palette.slots().map(|(k, _)| k.to_owned()).collect();
        let given = |k: &str| slots.get(k).map(|v| v.as_str().map_or_else(|| v.repr(), str::to_owned));
        for k in names {
            if let Some(v) = given(&k) {
                palette.set(&k, &v);
            }
        }
        let specs = roles.iter().map(|(r, d)| ((*r).to_owned(), given(r).unwrap_or_else(|| (*d).to_owned()))).collect();
        Pal { palette, specs }
    }

    pub fn slot_hex<'a>(&'a self, name: &'a str) -> Result<&'a str> {
        if name.starts_with('#') {
            return Ok(name);
        }
        self.palette.get(name).ok_or_else(|| {
            let have = pyjson::sorted(self.palette.slots().map(|(k, _)| k));
            anyhow!("colour {} is neither a hex value nor a palette slot ({have})", name.repr())
        })
    }

    pub fn slot_lin(&self, name: &str) -> Result<[f64; 3]> {
        palette::linear(self.slot_hex(name)?)
    }

    /// Linear RGB of a role, a slot, a hex or a blend (its weights are normalised).
    pub fn lin(&self, spec: &str) -> Result<[f64; 3]> {
        let spec = self.specs.iter().find(|r| r.0 == spec).map_or(spec, |r| &r.1);
        let mut sum = Sum::default();
        for part in spec.split(',') {
            let bits: Vec<&str> = part.trim().split(':').collect();
            if let [a, b, t] = bits[..] {
                let t = t.trim().parse().map_err(|_| anyhow!("could not convert string to float: {}", t.repr()))?;
                sum.add(palette::linear(&palette::mix(self.slot_hex(a)?, self.slot_hex(b)?, t)?)?, 1.0);
            } else {
                let (name, w) = parse(part);
                sum.add(self.slot_lin(name)?, w);
            }
        }
        Ok(sum.mean())
    }

    /// A linear blend of colours by weight, times `k`, held to 0..1.
    pub fn mix(&self, parts: &[(Of, f64)], k: f64) -> Result<[f64; 3]> {
        let mut sum = Sum::default();
        for &(c, w) in parts {
            let c = match c {
                Of::Named(s) => self.lin(s)?,
                Of::Linear(c) => c,
            };
            sum.add(c, w);
        }
        Ok(sum.mean().map(|v| (v * k).max(0.0).min(1.0)))
    }

    /// `{role: colour}` for the card's `slots`: what a project can override.
    pub fn roles(&self) -> serde_json::Value {
        let all: serde_json::Map<_, _> = self.specs.iter().map(|(k, v)| (k.clone(), v.as_str().into())).collect();
        all.into()
    }
}

#[derive(Default)]
struct Sum([f64; 3], f64);

impl Sum {
    fn add(&mut self, c: [f64; 3], w: f64) {
        (0..3).for_each(|i| self.0[i] += c[i] * w);
        self.1 += w;
    }
    fn mean(&self) -> [f64; 3] {
        self.0.map(|v| v / self.1)
    }
}
