//! MMD's materials as MToon's.

use super::{SPEC_VERSION, f64s, list, r6};
use crate::glb::{Bin, Images};
use crate::pmx_take::texture_file;
use anyhow::Result;
use glam::DVec3;
use mk_base::np::{interp1, py_round};
use mk_model::pmx::{self, MaterialOffset};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// MMD's default light.
pub(super) const MMD_LIGHT: f64 = 154.0 / 255.0;

/// sRGB (0..1) as glTF and MToon take colours.
pub(super) fn linear(c: DVec3) -> DVec3 {
    DVec3::from(c.to_array().map(|c| {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }))
}

/// A toon ramp: its lit and its darkest colour, how far up from the bottom its step is half way, and how wide the step is
/// between a tenth and nine tenths. MMD reads the row 0.5 - 0.5 N.L from the top.
#[derive(Clone, Copy)]
struct Ramp {
    lit: DVec3,
    shade: DVec3,
    step: f64,
    width: f64,
}

/// No toon at all.
const FLAT: Ramp = Ramp { lit: DVec3::ONE, shade: DVec3::ONE, step: 0.5, width: 0.0 };
/// One of MMD's own ten.
const SHARED: Ramp = Ramp { shade: DVec3::splat(0.80), step: 0.50, width: 0.08, ..FLAT };

fn ramp(path: &Path) -> Result<Ramp> {
    let im = crate::picture::open(path)?.into_rgb8();
    let x = im.width() / 2;
    let col: Vec<DVec3> = (0..im.height()).map(|y| DVec3::from(im.get_pixel(x, y).0.map(f64::from)) / 255.0).collect();
    let (lit, shade) = (col[0], col[col.len() - 1]);
    let d = lit - shade;
    if d.length_squared() < 1e-6 {
        return Ok(Ramp { lit, shade, ..FLAT });
    }
    // from the bottom row up, never falling; ties broken upwards
    let mut most = 0.0f64;
    let rise = col.iter().rev().enumerate().map(|(i, c)| {
        most = most.max(((*c - shade).dot(d) / d.length_squared()).clamp(0.0, 1.0));
        most + i as f64 * 1e-9
    });
    let rise: Vec<f64> = rise.collect();
    let at: Vec<f64> = (0..col.len()).map(|i| (i as f64 + 0.5) / col.len() as f64).collect();
    let place = |t: f64| interp1(t, &rise, &at);
    Ok(Ramp { lit, shade, step: place(0.5), width: (place(0.9) - place(0.1)).max(0.0) })
}

pub(super) struct Mats {
    /// glTF's materials, a PMX one each.
    pub gltf: Vec<Value>,
    /// What `MK_rig` keeps of each.
    pub kept: Vec<Value>,
    /// The materials with triangles, and the accessor of each one's.
    pub indices: Vec<(usize, usize)>,
    base: Vec<[f64; 4]>,
    outline: Vec<DVec3>,
}

impl Mats {
    /// `tris` writes a material's triangles and gives their accessor; None for none.
    pub fn new(
        m: &pmx::Model, root: &Path, outline: f64, bin: &mut Bin, images: &mut Images, warn: &mut Vec<String>,
        tris: impl Fn(&mut Bin, usize) -> Option<usize>,
    ) -> Result<Mats> {
        let mut out = Mats { gltf: Vec::new(), kept: Vec::new(), indices: Vec::new(), base: Vec::new(), outline: Vec::new() };
        let mut ramps: HashMap<PathBuf, Ramp> = HashMap::new();
        for (i, mat) in m.materials.iter().enumerate() {
            let (mut r, mut toon) = (FLAT, "none".to_owned());
            if mat.toon_shared {
                (r, toon) = (SHARED, format!("shared {:02}", mat.toon + 1));
            } else if let Some(named) = usize::try_from(mat.toon).ok().and_then(|t| m.textures.get(t)) {
                match texture_file(m, root, mat.toon) {
                    Some(f) => {
                        toon = f.file_name().unwrap_or_default().to_string_lossy().into_owned();
                        r = match ramps.get(&f) {
                            Some(r) => *r,
                            None => *ramps.entry(f.clone()).or_insert(ramp(&f)?),
                        };
                    }
                    None => warn.push(format!("material {}: toon {named} not found: drawn flat", mat.name)),
                }
            }
            let [red, green, blue, alpha] = f64s(mat.diffuse);
            let lit = lit(DVec3::from(f64s(mat.ambient)), DVec3::new(red, green, blue));
            let base = linear(lit * r.lit).extend(alpha.clamp(0.0, 1.0)).to_array().map(r6);
            let drawn = toon != "none";
            let mut toony = json!({
                "specVersion": SPEC_VERSION, "shadeColorFactor": list(linear(lit * r.shade).to_array()),
                "shadingShiftFactor": if drawn { py_round(1.0 - 2.0 * r.step, 4) } else { 0.0 },
                "shadingToonyFactor": if drawn { py_round((1.0 - 1.25 * r.width).clamp(0.0, 1.0), 4) } else { 0.9 },
                "giEqualizationFactor": 0.9,
            });
            let mut pbr = json!({"baseColorFactor": base, "metallicFactor": 0.0, "roughnessFactor": 1.0});
            let mut see = alpha < 0.999;
            if let Some(f) = texture_file(m, root, mat.texture) {
                let (t, through) = images.of(bin, &f)?;
                see |= through;
                pbr["baseColorTexture"] = json!({"index": t});
                toony["shadeMultiplyTexture"] = json!({"index": t});
            }
            if mat.sphere_mode == 2
                && let Some(f) = texture_file(m, root, mat.sphere_texture)
            {
                toony["matcapTexture"] = json!({"index": images.of(bin, &f)?.0});
                toony["matcapFactor"] = json!([1.0, 1.0, 1.0]);
            }
            let [er, eg, eb, _] = f64s(mat.edge_color);
            let size = f64::from(mat.edge_size);
            let mut edge = DVec3::ZERO;
            if mat.edge && size > 0.0 {
                edge = DVec3::from(linear(DVec3::new(er, eg, eb)).to_array().map(r6));
                toony["outlineWidthMode"] = "screenCoordinates".into();
                toony["outlineWidthFactor"] = r6(size * outline).into();
                toony["outlineColorFactor"] = list(edge.to_array());
                toony["outlineLightingMixFactor"] = 0.0.into();
            }
            if see {
                toony["transparentWithZWrite"] = true.into();
            }
            out.gltf.push(json!({
                "name": mat.name, "pbrMetallicRoughness": pbr, "alphaMode": if see { "BLEND" } else { "OPAQUE" },
                "doubleSided": mat.double_sided, "extensions": {"VRMC_materials_mtoon": toony},
            }));
            let sphere = usize::try_from(mat.sphere_texture).ok().and_then(|s| m.textures.get(s)).filter(|_| mat.sphere_mode != 0);
            out.kept.push(json!({
                "material": i, "jp": mat.name, "en": mat.name_en, "diffuse": list(f64s(mat.diffuse)), "ambient": list(f64s(mat.ambient)),
                "specular": list(f64s(mat.specular)), "shininess": py_round(mat.shininess.into(), 4), "toon": toon,
                "toon_step": py_round(r.step, 4), "toon_width": py_round(r.width, 4),
                "sphere": sphere.map(|t| json!({"texture": t, "mode": mat.sphere_mode})),
                "edge": {"on": mat.edge, "size": py_round(size, 4), "color": list(f64s(mat.edge_color))},
                "flags": {"ground_shadow": mat.ground_shadow, "self_shadow_map": mat.self_shadow_map, "self_shadow": mat.self_shadow},
            }));
            out.base.push(base);
            out.outline.push(edge);
            out.indices.extend(tris(bin, i).map(|t| (i, t)));
        }
        Ok(out)
    }

    /// A material morph at a share: its colours as the lit colour's and the outline's.
    pub fn binds(&self, m: &pmx::Model, offsets: &[MaterialOffset], share: f64) -> Vec<Value> {
        let mut out = Vec::new();
        for o in offsets {
            let which = usize::try_from(o.index).map_or(0..m.materials.len(), |i| i..(i + 1).min(m.materials.len()));
            for i in which {
                let mat = &m.materials[i];
                let mix = |a: f32, b: f32| if o.add { f64::from(a) + f64::from(b) } else { f64::from(a) * f64::from(b) };
                let d: [f64; 4] = std::array::from_fn(|c| mix(mat.diffuse[c], o.diffuse[c]));
                let a: [f64; 3] = std::array::from_fn(|c| mix(mat.ambient[c], o.ambient[c]));
                let e: [f64; 3] = std::array::from_fn(|c| mix(mat.edge_color[c], o.edge_color[c]));
                let to = linear(lit(a.into(), DVec3::new(d[0], d[1], d[2]))).extend(d[3].clamp(0.0, 1.0)).to_array();
                let base = self.base[i];
                let to: [f64; 4] = std::array::from_fn(|c| base[c] + share * (to[c] - base[c]));
                out.push(json!({"material": i, "type": "color", "targetValue": list(to)}));
                if mat.edge {
                    let from = self.outline[i];
                    let to = from + share * (linear(e.into()) - from);
                    out.push(json!({"material": i, "type": "outlineColor", "targetValue": list(to.extend(1.0).to_array())}));
                }
            }
        }
        out
    }
}

/// The colour in MMD's light.
fn lit(ambient: DVec3, diffuse: DVec3) -> DVec3 {
    (ambient + MMD_LIGHT * diffuse).clamp(DVec3::ZERO, DVec3::ONE)
}
