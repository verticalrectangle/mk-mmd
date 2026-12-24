//! One photo as the scene's world (`core/photoworld.py`): what a `photo_world` set is asked for, the photo's file, and
//! where every direction of the world falls on it. The nodes that draw it (`mk_mat::sets::photo_world`) follow
//! [`photo_xy`] and [`uv`] step by step. Grade A.
//!
//! The photo's frame ([`frame`]): f, the unit `toward` (the world direction of the photo's centre); u, the world's +Z
//! made perpendicular to f (+Y when f is vertical), the photo's up; r = f x u, its right; then r and u turned clockwise
//! by `roll` degrees about f, as a camera looking along f sees it.
//!
//! A world direction makes the angle theta with f and the azimuth phi about it (from r toward u). The photo shows it at
//! the true angle alpha = theta * fov / spread, at (x, y) = tan(alpha) / tan(fov / 2) * (cos phi, sin phi), in units of
//! half the photo's long side from its centre. With spread = fov the photo is the picture a pinhole camera took of the
//! world; a larger spread stretches it evenly about its centre, so a modest photo fills a fisheye's 180 degrees. Where
//! alpha reaches 90 degrees or (x, y) falls outside the photo the world is `fill`. Texture coordinates (s, t) are
//! Blender's: (0, 0) the photo's bottom-left corner.

use std::f64::consts::PI;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::pyjson::{self, Repr};
use mk_base::table::Table;
use mk_mat::material::World;
use mk_mat::sets::photo_world::{Photo, tree};
use toml::Value;

use crate::kit::Kit;
use crate::nightkit::rgb;

const KEYS: [&str; 9] = ["image", "toward", "roll", "fov", "spread", "fill", "strength", "light", "saturation"];
/// The keys of the build stage itself.
const BUILD_KEYS: [&str; 4] = ["name", "kind", "at", "yaw"];
const IMAGE_EXT: [&str; 6] = [".jpg", ".jpeg", ".png", ".webp", ".exr", ".hdr"];
const KINDS: &str = "jpg, jpeg, png, webp, exr, hdr";
/// Radians short of 90 degrees where tan(alpha) is cut (the fill shows from 90 on).
pub const EDGE: f64 = 1e-4;

/// A `photo_world` set's table, checked, every default filled in.
#[derive(Clone, Debug)]
pub struct Config {
    pub image: String,
    /// A unit vector.
    pub toward: DVec3,
    pub roll: f64,
    /// Degrees across the photo's long side; what they span in the world.
    pub fov: f64,
    pub spread: f64,
    pub fill: String,
    /// The photo's brightness for the camera, and for every other ray.
    pub strength: f64,
    pub light: f64,
    pub saturation: f64,
}

fn finite(v: &Value) -> Option<f64> {
    match v {
        Value::Integer(i) => Some(*i as f64),
        Value::Float(x) if x.is_finite() => Some(*x),
        _ => None,
    }
}

/// The table with every default filled in: `spread` defaults to `fov`, `light` to `strength`. Unknown keys, a missing
/// `image` or `fov` and values out of range are errors that say what to change.
pub fn parse(spec: &Table) -> Result<Config> {
    let bad: Vec<&String> = spec.tab().keys().filter(|k| !KEYS.contains(&k.as_str()) && !BUILD_KEYS.contains(&k.as_str())).collect();
    if !bad.is_empty() {
        bail!("photo_world: unknown keys {} (have {})", pyjson::sorted(bad), pyjson::sorted(KEYS));
    }
    let number = |key: &str, default: f64, ok: &dyn Fn(f64) -> bool, want: &str| -> Result<f64> {
        let Some(v) = spec.get(key) else { return Ok(default) };
        finite(v).filter(|x| ok(*x)).ok_or_else(|| anyhow!("photo_world: {key} is {want}, not {}", v.repr()))
    };
    let image = match spec.get("image") {
        None => bail!("photo_world: give `image`, an image file or an asset slug"),
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(v) => bail!("photo_world: image is an image file or an asset slug, not {}", v.repr()),
    };
    if spec.get("fov").is_none() {
        bail!(
            "photo_world: give `fov`, the degrees across the photo's long side (2 atan(18 / f) for a 35 mm-equivalent focal length f)"
        );
    }
    let toward = match spec.get("toward") {
        None => DVec3::Y,
        Some(v) => {
            let p: Option<Vec<f64>> = v.as_array().filter(|a| a.len() == 3).and_then(|a| a.iter().map(finite).collect());
            match p.map(|p| DVec3::from_slice(&p)) {
                Some(p) if p.length() > 1e-9 => p / p.length(),
                _ => bail!("photo_world: toward is a world direction [x, y, z], not {}", v.repr()),
            }
        }
    };
    let roll = number("roll", 0.0, &|_| true, "degrees")?;
    let fov = number("fov", 0.0, &|x| 0.0 < x && x < 180.0, "the degrees across the photo's long side, 0 < fov < 180")?;
    let spread = number(
        "spread", fov, &|x| 0.0 < x && x <= 360.0, "the degrees the photo's long side spans in the world, 0 < spread <= 360",
    )?;
    let fill = match spec.get("fill") {
        None => "#080808".to_owned(),
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        Some(v) => bail!("photo_world: fill is a palette slot or '#hex', not {}", v.repr()),
    };
    let bright = |x: f64| (0.0..=1000.0).contains(&x);
    let strength = number("strength", 1.0, &bright, "0 .. 1000")?;
    let light = number("light", strength, &bright, "0 .. 1000")?;
    let saturation = number("saturation", 1.0, &|x| (0.0..=10.0).contains(&x), "0 .. 10 (1 the photo's own)")?;
    Ok(Config { image, toward, roll, fov, spread, fill, strength, light, saturation })
}

// ---------------------------------------------------------------------------------------------------- the image

fn is_image(p: &Path) -> bool {
    let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy().to_lowercase()));
    ext.is_some_and(|e| IMAGE_EXT.contains(&e.as_str()))
}

/// Whether `image` names a file (a path separator, `~` or an image extension) rather than an asset's slug.
pub fn is_file(image: &str) -> bool {
    image.contains(['/', '\\', '~']) || is_image(Path::new(image))
}

fn expand(p: &str) -> PathBuf {
    match (p.strip_prefix('~'), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with('/') => PathBuf::from(home).join(rest.trim_start_matches('/')),
        _ => p.into(),
    }
}

/// The path of the photo: a file (in the project's folder `root`, absolute or `~/...`) or the slug of an entry of the
/// asset registry in `assets` (`~/mk-assets` when not given) whose path is an image.
pub fn resolve(image: &str, root: Option<&Path>, assets: Option<&Path>) -> Result<PathBuf> {
    let s = image.trim();
    let name = s.repr();
    if is_file(s) {
        let p = expand(s);
        let p = match root {
            _ if p.is_absolute() => p,
            Some(r) => r.join(p),
            None => std::env::current_dir()?.join(p),
        };
        if !is_image(&p) {
            bail!("photo_world: image {name} is not an image ({KINDS})");
        }
        if !mk_base::reads::is_file(&p) {
            bail!("photo_world: image {name}: {} does not exist", p.display());
        }
        return Ok(p);
    }
    let base = assets.map_or_else(|| expand("~/mk-assets"), |a| expand(&a.to_string_lossy()));
    let reg = base.join("registry.json");
    let entries = if mk_base::reads::is_file(&reg) { pyjson::read(&reg)? } else { serde_json::json!([]) };
    let entries = entries.as_array().map(Vec::as_slice).unwrap_or_default();
    let path_of = |e: &serde_json::Value| expand(e["path"].as_str().unwrap_or_default());
    let Some(e) = entries.iter().find(|e| e["slug"] == s) else {
        let mut images: Vec<&str> = entries.iter().filter(|e| is_image(&path_of(e))).filter_map(|e| e["slug"].as_str()).collect();
        images.sort_unstable();
        let images = if images.is_empty() { "none".to_owned() } else { images.join(", ") };
        bail!(
            "photo_world: image {name} is not an image file and not an asset in {} (the images there: {images}; `mk assets add \
             FILE --kind texture` registers one)", reg.display()
        );
    };
    let p = base.join(path_of(e));
    if !is_image(&p) {
        bail!("photo_world: image {name}: the asset's path {} is not an image ({KINDS})", p.display());
    }
    if !mk_base::reads::is_file(&p) {
        bail!("photo_world: image {name}: the asset's file {} does not exist", p.display());
    }
    Ok(p)
}

/// Width and height of the photo in pixels.
pub fn size(photo: &Path) -> Result<[f64; 2]> {
    let [w, h] = mk_base::picture::head(photo)?.size;
    Ok([w as f64, h as f64])
}

// ---------------------------------------------------------------------------------------------------- the mapping

/// (f, r, u): the photo's axis, right and up as unit world vectors.
pub fn frame(toward: DVec3, roll: f64) -> [DVec3; 3] {
    let f = toward / toward.length();
    let mut u = DVec3::Z - f.z * f;
    if u.length() < 1e-9 {
        // looking straight up or down: +Y is the photo's up
        u = DVec3::Y - f.y * f;
    }
    let u = u / u.length();
    let r = f.cross(u);
    let (sin, cos) = roll.to_radians().sin_cos();
    [f, r * cos - u * sin, u * cos + r * sin]
}

/// (x, y, seen) of the world direction `d` (any length): where it falls on the photo, in units of half its long side from
/// its centre, and whether its true angle alpha is under 90 degrees.
pub fn photo_xy(d: DVec3, cfg: &Config) -> (f64, f64, bool) {
    let [f, r, u] = frame(cfg.toward, cfg.roll);
    let (a, b, c) = (d.dot(r), d.dot(u), d.dot(f));
    let h = a.hypot(b);
    let alpha = h.atan2(c) * (cfg.fov / cfg.spread);
    let rho = alpha.min(0.5 * PI - EDGE).tan() / (cfg.fov.to_radians() / 2.0).tan();
    let g = rho / h.max(1e-12);
    (a * g, b * g, alpha < 0.5 * PI)
}

/// (s, t, inside) of the world direction `d` on a photo of `size` pixels: Blender's texture coordinates, and whether the
/// photo shows there.
pub fn uv(d: DVec3, cfg: &Config, [w, h]: [f64; 2]) -> (f64, f64, bool) {
    let l = w.max(h);
    let (x, y, seen) = photo_xy(d, cfg);
    let (s, t) = (0.5 + 0.5 * x * l / w, 0.5 + 0.5 * y * l / h);
    (s, t, seen && (s - 0.5).abs() < 0.5 && (t - 0.5).abs() < 0.5)
}

/// The unit world direction where the point (s, t) of a photo of `size` pixels shows: the inverse of [`uv`].
pub fn direction(s: f64, t: f64, cfg: &Config, [w, h]: [f64; 2]) -> DVec3 {
    let l = w.max(h);
    let (x, y) = ((s - 0.5) * 2.0 * w / l, (t - 0.5) * 2.0 * h / l);
    let alpha = (x.hypot(y) * (cfg.fov.to_radians() / 2.0).tan()).atan();
    let theta = alpha * cfg.spread / cfg.fov;
    let phi = y.atan2(x);
    let [f, r, u] = frame(cfg.toward, cfg.roll);
    theta.cos() * f + theta.sin() * (phi.cos() * r + phi.sin() * u)
}

/// The photo of `spec` becomes the kit's world. -> the way it is seen: its middle, a unit vector.
pub fn hang(k: &mut Kit, spec: &Table) -> Result<DVec3> {
    let c = parse(spec)?;
    let who = format!("photo_world {}", k.name.repr());
    let path = resolve(&c.image, k.project.as_deref(), k.assets.as_deref())?;
    let wide = size(&path).map_err(|e| anyhow!("{who}: cannot read {}: {e}", path.display()))?;
    if wide[0].min(wide[1]) < 1.0 {
        bail!("{who}: {} has no pixels", path.display());
    }
    let fill = rgb(&k.palette, &c.fill, 1.0).map_err(|e| anyhow!("{who}: fill {}: {e}", c.fill.repr()))?;
    let linear = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("exr") || e.eq_ignore_ascii_case("hdr"));
    let space = if linear { "Linear Rec.709" } else { "sRGB" };
    let image = k.load_image(&path, space).ok_or_else(|| anyhow!("{who}: cannot read {}", path.display()))?;
    let axes = frame(c.toward, c.roll).map(|v| v.to_array());
    let photo = Photo {
        frame: axes, fov: c.fov, spread: c.spread, saturation: c.saturation, strength: c.strength, light: c.light, fill,
    };
    let world = World::new(&k.name);
    tree(&world, &photo, &image, wide);
    // a sharp probe for mirrors, and no sun made of the photo's bright spots
    world.setting("sun_threshold", 0.0).setting("probe_resolution", "2048");
    k.world_of(world, &[]);
    Ok(frame(c.toward, 0.0)[0])
}
