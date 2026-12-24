//! A quad insert's opening, as far as the project file needs it: where the shot's own frame lies in it, and the plate shot
//! that sees more of the scene where the opening is larger than that frame.

use crate::pyjson::Repr;
use crate::table::{Table, number, truthy, vector};
use anyhow::{Result, anyhow, bail, ensure};
use glam::{DMat3, DVec3};
use toml::Value;

/// The widened view's plate shot is the shot's name and this.
pub const WIDE: &str = "__wide";
/// The keys of a prop whose root is not where `at`, `rot` and `scale` put it.
const PLACED: [&str; 6] = ["place", "parent", "wear", "attach", "anchor_to", "mount"];

/// The plate shot of `shot`'s view widened to a quad's opening.
pub fn wide_name(shot: &str) -> String {
    format!("{shot}{WIDE}")
}

/// An opening's frame: its axes, the normal toward whoever sees it the right way round, and its size in metres (the means
/// of opposite sides).
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub centre: DVec3,
    pub right: DVec3,
    pub up: DVec3,
    pub normal: DVec3,
    pub width: f64,
    pub height: f64,
}

fn unit(a: DVec3) -> Result<DVec3> {
    let n = a.dot(a).sqrt();
    ensure!(n >= 1e-12, "corners: the quad has no area or crosses itself");
    Ok(a * (1.0 / n))
}

/// The frame of the opening with corners top left, top right, bottom right, bottom left.
pub fn frame_of([tl, tr, br, bl]: [DVec3; 4]) -> Result<Frame> {
    let right = unit((tr + br) - (tl + bl))?;
    let up = (tl + tr) - (bl + br);
    let up = unit(up - right * up.dot(right))?;
    let len = |a: DVec3| a.dot(a).sqrt();
    Ok(Frame {
        centre: ((tl + tr) + (br + bl)) * 0.25,
        right,
        up,
        normal: right.cross(up),
        width: 0.5 * (len(tr - tl) + len(br - bl)),
        height: 0.5 * (len(tl - bl) + len(tr - br)),
    })
}

/// Where the shot's own frame lies in the opening, in its (u, v), 0..1 from its top left.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub c: [f64; 2],
    pub h: [f64; 2],
    /// How much wider the view has to be to reach the opening's farthest edge on each axis.
    pub s: f64,
}

/// Where the frame of a `size` (w, h) output lies in the opening: `inset` of its height down from the top.
pub fn layout(corners: [DVec3; 4], inset: f64, size: [f64; 2]) -> Result<Layout> {
    let fr = frame_of(corners)?;
    let (a, f) = (fr.width / fr.height, size[0] / size[1]);
    // the clear part's half height in v, and a frame that tall in u
    let mut hv = (1.0 - inset) / 2.0;
    let mut hu = hv * f / a;
    if hu > 0.5 {
        // an opening narrower than the frame: as wide as it
        (hu, hv) = (0.5, 0.5 * a / f);
    }
    let cv = inset + (1.0 - inset) / 2.0;
    Ok(Layout { c: [0.5, cv], h: [hu, hv], s: (0.5 / hu).max(cv.max(1.0 - cv) / hv) })
}

/// The rotation of a prop's root: `rot` (degrees, Euler XYZ) or `yaw` (about Z).
fn rotation(prop: &Table) -> Result<DMat3> {
    let [rx, ry, rz] = match prop.vec_opt::<3>("rot")? {
        Some(r) => r.map(f64::to_radians),
        None => [0.0, 0.0, prop.f64("yaw", 0.0)?.to_radians()],
    };
    let ((sx, cx), (sy, cy), (sz, cz)) = (rx.sin_cos(), ry.sin_cos(), rz.sin_cos());
    // Rz @ Ry @ Rx, by columns
    Ok(DMat3::from_cols(
        DVec3::new(cy * cz, cy * sz, -sy),
        DVec3::new(sx * sy * cz - cx * sz, sx * sy * sz + cx * cz, sx * cy),
        DVec3::new(cx * sy * cz + sx * sz, cx * sy * sz - sx * cz, cx * cy),
    ))
}

/// The tables of the list `data[key]`.
fn entries<'a>(data: &'a toml::Table, key: &str) -> impl DoubleEndedIterator<Item = &'a toml::Table> {
    data.get(key).and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_table)
}

/// A quad's four corners as world points: `[x, y, z]`, or `{prop, point}` through the prop's root as `mk.toml` places it,
/// so a move of the prop moves the opening with it.
pub fn world_corners(corners: &[Value], data: &toml::Table, what: &str) -> Result<Vec<DVec3>> {
    let one = |(i, v): (usize, &Value)| -> Result<DVec3> {
        let Some(c) = v.as_table() else { return Ok(vector::<3>(v, what)?.into()) };
        let (Some(name), Some(point), 2) = (c.get("prop").and_then(Value::as_str), c.get("point"), c.len()) else {
            bail!("{what} = {}: expected [x, y, z] or {{prop, point}}", v.repr());
        };
        let q = vector::<3>(point, format_args!("{what}.point"))?;
        let p = entries(data, "prop").rev().find(|p| p.get("name").and_then(Value::as_str) == Some(name));
        let p = p.ok_or_else(|| anyhow!("{what}[{i}]: no [[prop]] named {}", name.repr()))?;
        let moved = PLACED.iter().find(|k| p.contains_key(**k)).copied();
        if moved.is_some() || p.get("at").is_some_and(|a| !a.is_array()) {
            bail!(
                "{what}[{i}]: prop {} is placed by {}, not by `at`, `yaw` / `rot` and `scale`: give the corners as world \
                 points",
                name.repr(),
                moved.unwrap_or("a path")
            );
        }
        let p = Table::new(p, format!("[[prop]] {name}"));
        let (at, k, r) = (p.vec("at", [0.0; 3])?, p.f64("scale", 1.0)?, rotation(&p)?);
        Ok(DVec3::from_array(std::array::from_fn(|j| {
            at[j] + k * (r.x_axis[j] * q[0] + r.y_axis[j] * q[1] + r.z_axis[j] * q[2])
        })))
    };
    corners.iter().enumerate().map(one).collect()
}

/// Each quad insert's widened view as a plate shot (`wide_name`), added to `data["shot"]` once per shot and widening. A
/// shot that cannot be widened so (a fisheye, a framing solved by moving the camera) is left for the plan to refuse.
/// Outputs of another shape widen by their own factor: the plate shot's `aspect.<output>` holds each one's lens.
pub fn add_wide_shots(data: &mut toml::Table) -> Result<()> {
    if !entries(data, "insert").any(|i| i.get("shape").and_then(Value::as_str) == Some("quad")) {
        return Ok(());
    }
    let Some(shots) = data.get("shot").and_then(Value::as_array) else { return Ok(()) };
    let named = |s: &Value, name: &str| s.get("name").and_then(Value::as_str) == Some(name);
    let size = |v: Option<&Value>| v.and_then(|v| vector::<2>(v, "size").ok());
    let mut outs: Vec<(&str, [f64; 2])> = entries(data, "output")
        .filter_map(|o| Some((o.get("name").and_then(Value::as_str)?, size(o.get("size"))?)))
        .collect();
    if !data.get("output").is_some_and(truthy) {
        let scene = data.get("scene").and_then(|s| s.get("resolution"));
        outs = vec![("main", if scene.is_some() { size(scene).unwrap_or([0.0; 2]) } else { [1920.0, 1080.0] })];
        outs.retain(|(_, s)| s[1] > 0.0);
    }
    let mut added: Vec<Value> = Vec::new();
    for ins in entries(data, "insert").filter(|i| i.get("shape").and_then(Value::as_str) == Some("quad")) {
        let Some(name) = ins.get("shot").and_then(Value::as_str) else { continue };
        let Some(sp) = shots.iter().rev().find(|s| named(s, name)).and_then(Value::as_table) else { continue };
        let wide_as = wide_name(name);
        if shots.iter().chain(&added).any(|s| named(s, &wide_as)) {
            continue;
        }
        // what is wrong with the insert is for the plan to name
        let corners = ins.get("corners").and_then(Value::as_array).map_or(&[][..], Vec::as_slice);
        let Ok(c) = world_corners(corners, data, "corners") else { continue };
        let Ok(c) = <[DVec3; 4]>::try_from(c) else { continue };
        if !frame_of(c).is_ok_and(|f| f.height > 0.0) || sp.get("fisheye").is_some_and(truthy) {
            continue;
        }
        let solve = sp.get("frame").and_then(|f| f.get("solve"));
        if solve.is_some_and(|s| s.as_str() != Some("lens")) {
            continue;
        }
        let ins = Table::new(ins, "[[insert]]");
        let inset = ins.f64("inset", 0.0)?;
        if !needs_wide(c, inset, outs.iter().map(|o| o.1), &ins, data)? {
            continue;
        }
        let mut wide: toml::Table = sp
            .iter()
            .filter(|(k, _)| !["aspect", "name", "plate"].contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        wide.insert("name".into(), Value::String(wide_as));
        wide.insert("plate".into(), Value::Boolean(true));
        let mut aspects = toml::Table::new();
        for (out, size) in &outs {
            let s = layout(c, inset, *size)?.s;
            let none = toml::Table::new();
            let over = sp.get("aspect").and_then(|a| a.get(out)).and_then(Value::as_table).unwrap_or(&none);
            let mut merged = sp.clone();
            for (k, v) in over {
                match (merged.get_mut(k), v) {
                    (Some(Value::Table(was)), Value::Table(v)) => was.extend(v.clone()),
                    _ => {
                        merged.insert(k.clone(), v.clone());
                    }
                }
            }
            let mut a = scaled_lens(&merged, s)?;
            for (k, v) in over {
                if !a.contains_key(k) {
                    a.insert(k.clone(), v.clone());
                }
            }
            aspects.insert(out.to_string(), Value::Table(a));
        }
        if !aspects.is_empty() {
            wide.insert("aspect".into(), Value::Table(aspects));
        }
        added.push(Value::Table(wide));
    }
    if let Some(Value::Array(shots)) = data.get_mut("shot") {
        shots.append(&mut added);
    }
    Ok(())
}

/// What of a shot's camera changes when its focal length is divided by `s`: its lens, its keys' lens and shift, a solved
/// frame's fill, its shift.
fn scaled_lens(sp: &toml::Table, s: f64) -> Result<toml::Table> {
    let by = |v: &Value| Ok::<_, anyhow::Error>(Value::Float(number(v, "lens")? / s));
    let all = |v: &Value| {
        let a = v.as_array().ok_or_else(|| anyhow!("shift = {}: expected [x, y]", v.repr()))?;
        Ok::<_, anyhow::Error>(Value::Array(a.iter().map(by).collect::<Result<_>>()?))
    };
    let mut out = toml::Table::new();
    out.insert("lens".into(), sp.get("lens").map_or(Ok(Value::Float(35.0 / s)), by)?);
    match sp.get("keys") {
        Some(Value::Array(keys)) => {
            let mut keys = keys.clone();
            for k in keys.iter_mut().filter_map(Value::as_table_mut) {
                if let Some(v) = k.get_mut("lens") {
                    *v = by(v)?;
                }
                if let Some(v) = k.get_mut("shift") {
                    *v = all(v)?;
                }
            }
            out.insert("keys".into(), Value::Array(keys));
        }
        Some(v) => {
            out.insert("keys".into(), v.clone());
        }
        None => {}
    }
    if let Some(frame) = sp.get("frame") {
        let mut frame = frame.clone();
        if let Value::Table(f) = &mut frame
            && f.contains_key("subject")
        {
            let fill = f.get("fill").map_or(Ok(Value::Float(0.45 / s)), by)?;
            f.insert("fill".into(), fill);
        }
        out.insert("frame".into(), frame);
    }
    if let Some(v) = sp.get("shift") {
        out.insert("shift".into(), all(v)?);
    }
    Ok(out)
}

/// Whether a quad insert shows a widened view anywhere: the shot's own frame is smaller than the opening in some output,
/// and some of the insert's window has no frame effect on the shot's plate (with effects the plate is the whole picture).
pub fn needs_wide(
    corners: [DVec3; 4],
    inset: f64,
    mut sizes: impl Iterator<Item = [f64; 2]>,
    ins: &Table,
    data: &toml::Table,
) -> Result<bool> {
    let large = sizes.try_fold(false, |any, size| Ok::<_, anyhow::Error>(any || layout(corners, inset, size)?.s > 1.0 + 1e-3))?;
    if !large {
        return Ok(false);
    }
    let shot = ins.str("shot", "")?;
    let mut spans = Vec::new();
    for fx in entries(data, "fx") {
        let fx = Table::new(fx, "[[fx]]");
        let on = match fx.get("shots") {
            Some(Value::String(s)) => s == shot,
            Some(Value::Array(a)) => a.iter().any(|s| s.as_str() == Some(shot)),
            _ => false,
        };
        if on {
            spans.push([fx.f64("from", 0.0)?, fx.f64("to", 0.0)?]);
        }
    }
    spans.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    let (mut t, end) = (ins.f64("from", 0.0)?, ins.f64("to", 0.0)?);
    for [a, b] in spans {
        if a > t {
            break;
        }
        t = t.max(b);
    }
    Ok(t < end)
}
