//! Role colours of the convertible, the truck and the props that share their palette rules (`convertible_palette.py`).
use anyhow::{Result, anyhow};
use mk_base::palette::{self, Palette};

/// A prop's colour roles over the palette slots.
#[derive(Clone, Debug)]
pub struct Pal {
    palette: Palette,
    specs: Vec<(String, String)>,
}

/// 'slot' -> ("slot", 1.0); 'slot:3' or '#rrggbb:3' -> (name, 3.0).
fn parse(part: &str) -> (&str, f64) {
    let part = part.trim();
    part.rsplit_once(':').and_then(|(n, w)| Some((n, w.trim().parse().ok()?))).unwrap_or((part, 1.0))
}

impl Pal {
    /// `slots`: palette slots and roles as a prop was given them; `roles`: the prop's own roles and default specs.
    pub fn new<'a>(slots: &[(&'a str, &'a str)], roles: &[(&'a str, &'a str)]) -> Result<Pal> {
        let mut palette = palette::get(palette::DEFAULT, [])?;
        for (k, v) in slots {
            if palette.get(k).is_some() {
                palette.set(k, v);
            }
        }
        let given = |r: &str| slots.iter().find(|s| s.0 == r).map(|s| s.1);
        let specs = roles.iter().map(|(r, d)| (r.to_string(), given(r).unwrap_or(d).to_owned())).collect();
        Ok(Pal { palette, specs })
    }

    fn hex<'a>(&'a self, name: &'a str) -> Result<&'a str> {
        if name.starts_with('#') {
            return Ok(name);
        }
        self.palette.get(name).ok_or_else(|| {
            let mut have: Vec<_> = self.palette.slots().map(|(k, _)| format!("'{k}'")).collect();
            have.sort();
            anyhow!("colour '{name}' is neither a hex value nor a palette slot ([{}])", have.join(", "))
        })
    }

    /// Linear RGB of a role, a slot, a hex or a `slot:weight,slot:weight` blend, whose parts may be `a:b:t` mixes.
    pub fn try_lin(&self, spec: &str) -> Result<[f64; 3]> {
        let spec = self.specs.iter().find(|s| s.0 == spec).map_or(spec, |s| &s.1);
        let (mut rgb, mut total) = ([0.0; 3], 0.0);
        for part in spec.split(',') {
            let bits: Vec<&str> = part.trim().split(':').collect();
            let (c, w) = if let [a, b, t] = bits[..] {
                (palette::linear(&palette::mix(self.hex(a)?, self.hex(b)?, t.trim().parse()?)?)?, 1.0)
            } else {
                let (name, w) = parse(part);
                (palette::linear(self.hex(name)?)?, w)
            };
            for i in 0..3 {
                rgb[i] += c[i] * w;
            }
            total += w;
        }
        Ok(rgb.map(|v| v / total))
    }

    /// [`Pal::try_lin`] of a colour the prop has checked.
    pub fn lin(&self, spec: &str) -> [f64; 3] {
        self.try_lin(spec).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Colours mixed by weight.
    pub fn mix(&self, parts: &[(&str, f64)]) -> [f64; 3] {
        self.sum([0.0; 3], 0.0, parts)
    }

    /// The same with a colour of its own, weight 1, first.
    pub fn mix_from(&self, colour: [f64; 3], parts: &[(&str, f64)]) -> [f64; 3] {
        self.sum(colour, 1.0, parts)
    }

    fn sum(&self, mut rgb: [f64; 3], mut total: f64, parts: &[(&str, f64)]) -> [f64; 3] {
        for (name, w) in parts {
            let c = self.lin(name);
            for i in 0..3 {
                rgb[i] += c[i] * w;
            }
            total += w;
        }
        rgb.map(|v| (v / total).clamp(0.0, 1.0))
    }
}
