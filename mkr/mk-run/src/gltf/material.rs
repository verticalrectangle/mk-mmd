//! glTF's materials as node graphs: base colour, roughness, metal, emission, alpha and normals, each a number, a picture or
//! both, over the colours of the mesh.

use super::file::{File, at, numbers};
use super::mesh::{COLOURS, map_name};
use super::{Left, Names, name_of};
use anyhow::{Context, Result};
use glam::DVec2;
use mk_base::pyjson::Repr;
use mk_kit::Kit;
use mk_kit::kit::Mat;
use mk_mat::graph::{In, Out};
use serde_json::{Value, json};
use std::collections::HashMap;

/// `KHR_texture_transform`: turned, scaled and moved on its UV map, v downwards as glTF has it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moved {
    offset: DVec2,
    scale: DVec2,
    turn: f64,
}

impl Moved {
    pub fn of(&self, uv: [f64; 2]) -> [f64; 2] {
        let (sin, cos) = self.turn.sin_cos();
        let p = DVec2::from(uv) * self.scale;
        (DVec2::new(cos * p.x + sin * p.y, cos * p.y - sin * p.x) + self.offset).to_array()
    }
}

/// What a picture of a material is laid by: the number of the file's UV map, and its place on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UvOf {
    pub set: usize,
    pub moved: Moved,
}

/// The pictures of a material that are taken.
fn pictures(m: &Value) -> [&Value; 4] {
    let p = &m["pbrMetallicRoughness"];
    [&p["baseColorTexture"], &p["metallicRoughnessTexture"], &m["emissiveTexture"], &m["normalTexture"]]
}

fn laid(t: &Value) -> UvOf {
    let x = &t["extensions"]["KHR_texture_transform"];
    let pair = |k: &str, or: f64| numbers(&x[k]).map_or(DVec2::splat(or), DVec2::from);
    UvOf {
        set: at(&x["texCoord"]).or(at(&t["texCoord"])).unwrap_or(0),
        moved: Moved { offset: pair("offset", 0.0), scale: pair("scale", 1.0), turn: x["rotation"].as_f64().unwrap_or(0.0) },
    }
}

/// The UV maps a material's pictures read, each once: a mesh gets one for each, in this order.
pub fn maps(m: &Value) -> Vec<UvOf> {
    let mut out = Vec::new();
    for u in pictures(m).into_iter().filter(|t| t.is_object()).map(laid) {
        if !out.contains(&u) {
            out.push(u);
        }
    }
    out
}

/// The materials made so far, by their number in the file and whether their mesh has colours.
pub struct Paints<'f> {
    f: &'f File,
    made: HashMap<(Option<usize>, bool), Mat>,
    /// The images, by number, whether they show colours, and whether their alpha cuts.
    images: HashMap<(usize, bool, bool), String>,
    names: Vec<String>,
}

impl<'f> Paints<'f> {
    pub fn new(f: &'f File) -> Paints<'f> {
        Paints { f, made: HashMap::new(), images: HashMap::new(), names: Vec::new() }
    }

    /// The names of the materials, sorted.
    pub fn names(&self) -> Vec<String> {
        let mut n = self.names.clone();
        n.sort();
        n
    }

    pub fn material(&mut self, kit: &mut Kit, i: Option<usize>, coloured: bool, names: &mut Names, left: &mut Left) -> Result<Mat> {
        if let Some(m) = self.made.get(&(i, coloured)) {
            return Ok(*m);
        }
        // what glTF says of a mesh without one, but no metal: nobody means a mirror by it
        let bare = json!({"name": "plain", "pbrMetallicRoughness": {"metallicFactor": 0.0}});
        let of = i.map_or(&bare, |i| &self.f.doc["materials"][i]);
        let called = name_of(of, "material", i.unwrap_or(0));
        let name = names.of(&called);
        let m = self.graph(kit, of, &called, &name, coloured, names, left).with_context(|| format!("material {}", called.repr()))?;
        self.names.push(name);
        self.made.insert((i, coloured), m);
        Ok(m)
    }

    #[expect(clippy::too_many_arguments, reason = "what the whole model shares")]
    fn graph(&mut self, kit: &mut Kit, of: &Value, called: &str, name: &str, coloured: bool, names: &mut Names, left: &mut Left) -> Result<Mat> {
        let pbr = &of["pbrMetallicRoughness"];
        let [base, metal, glow, bumps] = pictures(of);
        let maps = maps(of);
        let see = match of["alphaMode"].as_str() {
            Some("BLEND") => See::Through,
            Some("MASK") => See::Cut(of["alphaCutoff"].as_f64().unwrap_or(0.5)),
            _ => See::Not,
        };
        let m = mk_mat::material::Mat::new(name);
        let mut picture = |t: &Value, colours: bool, cuts: bool| -> Result<Option<(Out, Out)>> {
            let Some(i) = at(&t["index"]) else { return Ok(None) };
            let Some(image) = self.image(kit, i, colours, cuts, called, names, left)? else { return Ok(None) };
            let map = maps.iter().position(|u| *u == laid(t)).expect("listed from the same pictures");
            let sampler = &self.f.doc["samplers"][at(&self.f.doc["textures"][i]["sampler"]).unwrap_or(usize::MAX)];
            let wrap = |k: &str| sampler[k].as_u64().unwrap_or(10497);
            if wrap("wrapS") != wrap("wrapT") {
                left.say(format!("material {}: a picture that goes on otherwise upwards than sideways; it goes on as it does sideways", called.repr()));
            }
            let n = m.node("ShaderNodeTexImage").image(&image)
                .prop("interpolation", if sampler["magFilter"] == 9728 { "Closest" } else { "Linear" })
                .prop("extension", match wrap("wrapS") { 33071 => "EXTEND", 33648 => "MIRROR", _ => "REPEAT" })
                .set(0, m.node("ShaderNodeUVMap").prop("uv_map", map_name(map)).out(0));
            Ok(Some((n.out(0), n.out(1))))
        };
        let base = picture(base, true, !matches!(see, See::Not))?;
        let metal = picture(metal, false, false)?;
        let glow = picture(glow, true, false)?;
        let bumped = picture(bumps, false, false)?;
        if of["occlusionTexture"].is_object() {
            left.say(format!("material {}: its picture of shaded corners (occlusion); mk's light finds them itself", called.repr()));
        }

        let times = |a: In, b: [f64; 3]| -> In {
            let white = b == [1.0; 3];
            match a {
                In::V4([x, y, z, w]) => In::V4([x * b[0], y * b[1], z * b[2], w]),
                a if white => a,
                a => m.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", "MULTIPLY").set(0, 1.0).set(6, a)
                    .set(7, [b[0], b[1], b[2], 1.0]).out(2).into(),
            }
        };
        let share = |a: Option<Out>, b: f64| -> In {
            match a {
                None => In::Num(b),
                Some(a) if b == 1.0 => a.into(),
                Some(a) => m.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(0, a).set(1, b).out(0).into(),
            }
        };
        let [r, g, b, alpha] = numbers(&pbr["baseColorFactor"]).unwrap_or([1.0; 4]);
        let mut colour = times(base.map_or(In::V4([1.0; 4]), |t| t.0.into()), [r, g, b]);
        let mut cover = share(base.map(|t| t.1), alpha);
        if coloured {
            let c = m.node("ShaderNodeVertexColor").prop("layer_name", COLOURS);
            colour = m.node("ShaderNodeMix").prop("data_type", "RGBA").prop("blend_type", "MULTIPLY").set(0, 1.0).set(6, colour).set(7, c.out(0)).out(2).into();
            cover = m.node("ShaderNodeMath").prop("operation", "MULTIPLY").set(0, cover).set(1, c.out(1)).out(0).into();
        }
        let cover = match see {
            See::Not => In::Num(1.0),
            See::Through => cover,
            // covered from the cutoff on
            See::Cut(at) => m.node("ShaderNodeMath").prop("operation", "GREATER_THAN").set(0, cover).set(1, at - 1e-6).out(0).into(),
        };

        let shader = if of["extensions"]["KHR_materials_unlit"].is_object() {
            let light = m.node("ShaderNodeEmission").set(0, colour).set(1, 1.0);
            match see {
                See::Not => light.out(0),
                _ => m.node("ShaderNodeMixShader").set(0, cover).set(1, m.node("ShaderNodeBsdfTransparent")).set(2, light).out(0),
            }
        } else {
            let n = m.node("ShaderNodeBsdfPrincipled").set("Base Color", colour).set("Alpha", cover);
            let split = metal.map(|t| m.node("ShaderNodeSeparateColor").set(0, t.0));
            n.set("Roughness", share(split.map(|s| s.out("Green")), pbr["roughnessFactor"].as_f64().unwrap_or(1.0)));
            n.set("Metallic", share(split.map(|s| s.out("Blue")), pbr["metallicFactor"].as_f64().unwrap_or(1.0)));
            let shine: [f64; 3] = numbers(&of["emissiveFactor"]).unwrap_or_default();
            if shine != [0.0; 3] {
                let power = of["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"].as_f64().unwrap_or(1.0);
                n.set("Emission Color", times(glow.map_or(In::V4([1.0; 4]), |t| t.0.into()), shine)).set("Emission Strength", power);
            }
            if let Some((c, _)) = bumped {
                let map = maps.iter().position(|u| *u == laid(bumps)).expect("listed from the same pictures");
                let bump = m.node("ShaderNodeNormalMap").prop("uv_map", map_name(map)).set("Strength", bumps["scale"].as_f64().unwrap_or(1.0)).set("Color", c);
                n.set("Normal", bump);
            }
            n.out(0)
        };
        m.node("ShaderNodeOutputMaterial").set("Surface", shader);
        m.setting("surface_render_method", if matches!(see, See::Through) { "BLENDED" } else { "DITHERED" });
        m.setting("use_backface_culling", of["doubleSided"] != true);
        m.viewport([r, g, b]);
        Ok(kit.material(m))
    }

    /// The image of texture `t` in the part, its name there.
    #[expect(clippy::too_many_arguments, reason = "what the whole model shares")]
    fn image(&mut self, kit: &mut Kit, t: usize, colours: bool, cuts: bool, called: &str, names: &mut Names, left: &mut Left) -> Result<Option<String>> {
        let Some(i) = at(&self.f.doc["textures"][t]["source"]) else {
            left.say(format!("material {}: a picture that is neither a PNG nor a JPEG", called.repr()));
            return Ok(None);
        };
        if let Some(n) = self.images.get(&(i, colours, cuts)) {
            return Ok(Some(n.clone()));
        }
        let bytes = self.f.image(i)?;
        let name = names.of(&name_of(&self.f.doc["images"][i], "image", i));
        kit.image_file(&name, bytes, if colours { "sRGB" } else { "Non-Color" })?;
        if !cuts {
            kit.channel_packed(&name);
        }
        self.images.insert((i, colours, cuts), name.clone());
        Ok(Some(name))
    }
}

/// How a material is seen through.
enum See {
    Not,
    Through,
    /// Where its alpha is below this.
    Cut(f64),
}
