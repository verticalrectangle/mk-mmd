//! The skin's colours and materials (`body.py`'s `skin_look` and `skin_materials`).

use crate::tex::hex;
use anyhow::Result;
use glam::DVec3;
use mk_base::table::{Table, deep_merge};
use mk_model_core::body::Look;
use mk_model_core::part::Material;
use mk_model_core::spec::Spec;
use toml::Value;

/// The nails' ambient as a share of their colour. The lit colour is the ambient and 0.6 of the diffuse (MMD's default
/// light): this much shows the colour itself instead of washing it out to white.
const NAIL_AMBIENT: f64 = 0.42;

/// `[colors.skin]` under `[body] skin` and `neck_shadow`.
pub fn read(spec: &Spec) -> Result<Look> {
    let own = spec.table("body.skin");
    let colours = deep_merge(&spec.table("colors.skin"), Some(&own));
    let shadow = spec.table("body.neck_shadow");
    let (own, colours, shadow) =
        (Table::new(&own, "[body.skin]"), Table::new(&colours, "[colors.skin]"), Table::new(&shadow, "[body.neck_shadow]"));
    let colour = |key: &str, default: &'static str| {
        let c = colours.str(key, default)?;
        hex(if c.is_empty() { default } else { c })
    };
    let band = shadow.str("color", "")?;
    Ok(Look {
        base: colour("base", "#fffefc")?,
        blush: colour("blush", "#f0a09a")?,
        blush_knee: colour("blush_knee", "#eba79c")?,
        nail: hex(colours.str("nail", "#f0b3ab")?)?,
        crease: colour("crease", "#e29a92")?,
        neck_shadow: if band.is_empty() { colour("neck_shadow", "#e3aa95")? } else { hex(band)? },
        outline: hex(colours.str("outline", "#8a6a62")?)?,
        shade: own.vec3("toon_shadow_multiplier", DVec3::new(0.96, 0.84, 0.81))?,
        toon_edge: own.f64("toon_edge", 0.5)?,
        toon_soft: own.f64("toon_soft", 0.10)?,
        ambient: own.vec3("ambient", DVec3::splat(0.5))?,
        specular: own.vec3("specular", DVec3::ZERO)?,
        shininess: own.f64("shininess", 0.0)?,
        flush: own.f64("flush", 0.0)?,
        shadow_height: shadow.f64("height", 0.045)?,
        shadow_strength: shadow.f64("strength", 0.9)?,
    })
}

/// `[body] nails`: the plates' colour; None leaves them off.
pub fn nails(spec: &Spec, look: &Look) -> Result<Option<DVec3>> {
    Ok(match spec.get("body.nails") {
        None | Some(Value::Boolean(true)) => Some(look.nail),
        Some(Value::Boolean(false)) => None,
        Some(Value::String(s)) if s.eq_ignore_ascii_case("red") => {
            Some(hex(Table::new(&spec.table("colors.accent"), "[colors.accent]").str("nail_red", "#c9262d")?)?)
        }
        Some(Value::String(s)) if s.is_empty() => None,
        Some(Value::String(s)) => Some(hex(s)?),
        Some(v) => anyhow::bail!("[body] nails = {v}: expected true, false or a colour"),
    })
}

/// The skin's material, and the nails' own, so that their colour can change.
pub fn materials(look: &Look, nails: Option<DVec3>, texture: &str, toon: &str) -> Vec<Material> {
    let mut out = vec![Material {
        name: "skin".into(),
        name_en: "skin".into(),
        specular: look.specular.to_array(),
        shininess: look.shininess,
        ambient: look.ambient.to_array(),
        texture: texture.into(),
        toon: toon.into(),
        edge_color: look.outline.extend(1.0).to_array(),
        edge_size: 0.6,
        comment: "body skin: generated atlas + toon ramp".into(),
        ..Default::default()
    }];
    out.extend(nails.map(|c| Material {
        name: "nail".into(),
        name_en: "nails".into(),
        diffuse: c.extend(1.0).to_array(),
        specular: [0.20, 0.17, 0.17],
        shininess: 30.0,
        ambient: (NAIL_AMBIENT * c).to_array(),
        toon: toon.into(),
        edge: false,
        comment: "fingernail plates, a separate material so the colour can change".into(),
        ..Default::default()
    }));
    out
}
