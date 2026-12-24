//! Wearing a prop on a standing character: where a worn prop (a guitar on its strap) sits against the body, and the strap
//! that holds it.
//!
//! Character axes are the armature's at rest: x the character's left, y behind her, z up (she faces -y). A card's
//! `use.wear` entry (one of the prop's ways of being worn, found by `name`) says
//!
//! ```text
//! bone     the semantic bone the prop rides on (the chest: `upper_body2`)
//! pivot    the point of the prop (its frame, metres) that is put at `at`: the back of a guitar at its saddle line
//! ref      the reference body the numbers were made for: {measure name: value} (rig.json `measure`)
//! at       [x, y, z] metres from the bone's head in character axes for the reference body; every coordinate is multiplied
//!          by the wearer's measure / the reference's measure named in `scale` (one measure name per coordinate)
//! neck_deg, yaw_deg, roll_deg   how the prop is turned from its upright pose: its +z axis (a guitar's neck) is brought to
//!          the character's left and raised by neck_deg above horizontal, swung toward the front by yaw_deg, and the prop
//!          is rolled about that axis by roll_deg (positive turns the prop's -y face up toward the sky)
//! strap, cable   see [`strap_path`] and the cable
//! ```
//!
//! The prop's own frame needs the convention of a guitar: z along the neck, its face looking along -y, x across it. The
//! project overrides any of the numbers with `[[prop]] wear = {neck_deg = 20, at = [..], ...}`. Grade A for the placement
//! (its bits feed the solvers' cache keys), B for the strap.

pub mod strap;

use crate::nums::{Table, float, full, lengths, rotation, smooth, unknown_keys, vec3};
use anyhow::{Result, anyhow, bail};
use glam::{DMat3, DMat4, DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::{Repr, sorted};
use rayon::prelude::*;
use serde_json::Value;

pub const NUMBERS: [&str; 6] = ["at", "neck_deg", "yaw_deg", "roll_deg", "pivot", "scale"];
pub const STRAP: [&str; 9] = ["top", "bottom", "over", "width", "thickness", "material", "standoff", "slack", "sim"];
pub const CABLE: [&str; 11] =
    ["object", "anchor", "radius", "trail", "out", "sway", "reach", "tail_len", "slack", "follow", "sim"];

/// The rotation about `axis` (any length) by `deg` (right-handed).
fn rot(axis: DVec3, deg: f64) -> DMat3 {
    rotation(axis / axis.length(), deg.to_radians())
}

/// The card's `use.wear` entry called `name` (the only one when None).
pub fn entry<'a>(card_use: Option<&'a Table>, name: Option<&str>) -> Result<&'a Table> {
    let items: Vec<&Table> = card_use
        .and_then(|u| full(u, "wear"))
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |a| a.iter().filter_map(Value::as_object).collect());
    let called = |t: &'a Table| t.get("name").and_then(Value::as_str).unwrap_or("");
    let names = || items.iter().map(|t| called(t)).collect::<Vec<_>>().repr();
    match name {
        _ if items.is_empty() => bail!("the card has no use.wear entry"),
        None if items.len() > 1 => bail!("the card has several wear entries ({}): name one", names()),
        None => Ok(items[0]),
        Some(name) => items
            .iter()
            .find(|t| called(t) == name)
            .copied()
            .ok_or_else(|| anyhow!("the card has no wear entry {} ({})", name.repr(), names())),
    }
}

/// How a prop is worn: the entry's numbers with the project's on top.
#[derive(Clone, Debug)]
pub struct Params {
    pub at: DVec3,
    pub pivot: DVec3,
    /// The measure each coordinate of `at` grows with.
    pub scale: [Option<String>; 3],
    pub neck_deg: f64,
    pub yaw_deg: f64,
    pub roll_deg: f64,
}

/// The entry's numbers with the project's overrides on top (`at`, `pivot`, `scale`, `neck_deg`, `yaw_deg`, `roll_deg`);
/// the `strap` and `cable` tables of an override are [`table`]'s, its `bone` is [`bone`]'s.
pub fn params(e: &Table, over: Option<&Table>) -> Result<Params> {
    for k in over.into_iter().flat_map(Table::keys) {
        if !NUMBERS.contains(&k.as_str()) && !["strap", "cable", "bone"].contains(&k.as_str()) {
            bail!("wear: unknown key {} (have {}, strap, cable, bone, and use / cast)", k.repr(), NUMBERS.join(", "));
        }
    }
    let get = |k: &str| over.and_then(|o| o.get(k)).or_else(|| e.get(k));
    let point = |k: &str| get(k).map(|v| vec3(v).map_err(|e| anyhow!("wear {k} = {e}"))).transpose();
    let deg = |k: &str| get(k).map_or(Ok(0.0), |v| float(v).map_err(|e| anyhow!("wear {k} = {e}")));
    let mut scale = [None, None, None];
    if let Some(names) = get("scale").and_then(Value::as_array) {
        for (slot, n) in scale.iter_mut().zip(names) {
            *slot = n.as_str().map(str::to_owned);
        }
    }
    Ok(Params {
        at: point("at")?.ok_or_else(|| anyhow!("wear: needs `at`"))?,
        pivot: point("pivot")?.unwrap_or(DVec3::ZERO),
        scale,
        neck_deg: deg("neck_deg")?,
        yaw_deg: deg("yaw_deg")?,
        roll_deg: deg("roll_deg")?,
    })
}

/// The semantic bone the prop rides on: the entry's, or the project's `bone` (a guitar on the lap of a seated player rides
/// her pelvis, `lower_body`, not her chest).
pub fn bone<'a>(e: &'a Table, over: Option<&'a Table>) -> Result<&'a str> {
    let b = over.and_then(|o| o.get("bone")).or_else(|| e.get("bone")).unwrap_or(&Value::Null);
    b.as_str().filter(|s| !s.is_empty()).ok_or_else(|| anyhow!("wear: bone = {}: a semantic bone name", b.repr()))
}

/// The entry's `strap` or `cable` table with the project's `key = {...}` laid over it, key by key (None when neither the
/// card nor the project has one, or the project's is `false`: a seated player without a strap, a guitar unplugged). The
/// project's keys must be ones the table has, and the card's entry must have the table: a project changes where a strap or
/// a cord goes, it does not invent one.
pub fn table(e: &Table, over: Option<&Table>, key: &str) -> Result<Option<Table>> {
    let known: &[&str] = if key == "strap" { &STRAP } else { &CABLE };
    let base = e.get(key).and_then(Value::as_object);
    match over.and_then(|o| o.get(key)) {
        None | Some(Value::Null) => Ok(base.cloned()),
        Some(Value::Bool(false)) => Ok(None),
        Some(Value::Object(over)) => {
            let unknown = unknown_keys(over, known);
            if !unknown.is_empty() {
                let list: Vec<String> = unknown.iter().map(|k| k.repr()).collect();
                let s = if unknown.len() > 1 { "s" } else { "" };
                bail!("wear {key}: unknown key{s} {} (known: {})", list.join(", "), known.join(", "));
            }
            let Some(base) = base.filter(|b| !b.is_empty()) else {
                let name = e.get("name").unwrap_or(&Value::Null).repr();
                bail!("wear: the card's entry {name} has no `{key}` to change");
            };
            let mut out = base.clone();
            out.extend(over.iter().map(|(k, v)| (k.clone(), v.clone())));
            Ok(Some(out))
        }
        Some(_) => bail!("wear: `{key}` is a table of {}", known.join(", ")),
    }
}

/// The prop's axes in character axes: the upright prop's neck (+z) to the character's left and raised by neck_deg, swung
/// toward her front by yaw_deg, then rolled by roll_deg about the neck.
pub fn orientation(neck_deg: f64, yaw_deg: f64, roll_deg: f64) -> DMat3 {
    let base = DMat3::from_cols(DVec3::NEG_Z, DVec3::Y, DVec3::X); // prop x -> down, y -> back, z -> left
    let roll = rot(DVec3::Z, -roll_deg); // about the prop's own neck axis: positive turns -y (the face) up
    rot(DVec3::Z, -yaw_deg) * rot(DVec3::Y, -neck_deg) * base * roll
}

/// `at` for this wearer: each coordinate times its measure over the reference's (no scale: as given).
pub fn scaled_at(p: &Params, measure: &Table, reference: &Table) -> Result<DVec3> {
    let mut out = p.at;
    for (i, name) in p.scale.iter().enumerate() {
        let Some(name) = name else { continue };
        let (Some(own), Some(of)) = (measure.get(name), reference.get(name)) else {
            bail!(
                "wear scale {}: the wearer's measure has {}, the reference {}",
                name.repr(),
                sorted(measure.keys()),
                sorted(reference.keys())
            );
        };
        out[i] = p.at[i] * float(own)? / float(of)?;
    }
    Ok(out)
}

/// Where a worn prop is.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    /// The prop's axes in character axes.
    pub axes: DMat3,
    /// Where its pivot sits: metres from the bone's head, character axes.
    pub pivot: DVec3,
    /// Where its origin sits.
    pub root: DVec3,
}

pub fn placement(e: &Table, measure: &Table, over: Option<&Table>) -> Result<Placement> {
    let p = params(e, over)?;
    let none = Table::new();
    let reference = e.get("ref").and_then(Value::as_object).unwrap_or(&none);
    let at = scaled_at(&p, measure, reference)?;
    let axes = orientation(p.neck_deg, p.yaw_deg, p.roll_deg);
    Ok(Placement { axes, pivot: at, root: at - axes * p.pivot })
}

/// The prop root's matrix in the armature's frame (the character axes at rest).
pub fn matrix(e: &Table, measure: &Table, bone_head: DVec3, over: Option<&Table>) -> Result<DMat4> {
    let p = placement(e, measure, over)?;
    Ok(DMat4::from_mat3_translation(p.axes, bone_head + p.root))
}

// ========================================================================================================= the strap

/// The torso's centre line from spine bone heads: the strap goes round the torso about it.
#[derive(Clone, Debug)]
pub struct Spine {
    z: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
}

pub fn spine_axis(points: &[DVec3]) -> Spine {
    let mut p = points.to_vec();
    p.sort_by(|a, b| a.z.total_cmp(&b.z));
    Spine { z: p.iter().map(|p| p.z).collect(), x: p.iter().map(|p| p.x).collect(), y: p.iter().map(|p| p.y).collect() }
}

impl Spine {
    fn at(&self, z: f64) -> DVec2 {
        DVec2::new(np::interp1(z, &self.z, &self.x), np::interp1(z, &self.z, &self.y))
    }
}

/// m: a band that would turn back over the prop first runs this far across its button's pin.
pub const STRAP_LEAD: f64 = 0.03;
/// m: the wearer's surface is looked for this far outside the strap's first line.
pub const STRAP_REACH: f64 = 0.12;
/// m: the grid across the first line her surface is mapped on; how far the band may move to a side.
pub const STRAP_SIDE: (f64, f64) = (0.005, 0.08);
/// The band rolls with what it lies on up to this slope across it (45 degrees).
pub const STRAP_TILT: f64 = 1.0;

/// What a strap is laid over and between.
#[derive(Clone, Copy, Debug)]
pub struct Strap {
    /// The prop's upper button and the way its pin points.
    pub top: (DVec3, DVec3),
    /// The lower one.
    pub bottom: (DVec3, DVec3),
    /// The shoulder joint it goes over; on the character's left when `left`.
    pub shoulder: DVec3,
    pub left: bool,
    /// The torso's half depth at the chest.
    pub radius: f64,
    pub standoff: f64,
    pub width: f64,
    /// Points along the line.
    pub n: usize,
}

/// What a point of the strap lies on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum On {
    /// The prop's: a button, a run across its pin.
    Prop,
    /// Lying on her.
    Her,
    /// Clear of her.
    Air,
}

/// A point of a strap's inner face, the way the band faces there, and what it lies on.
#[derive(Clone, Copy, Debug)]
pub struct StrapPoint {
    pub at: DVec3,
    pub normal: DVec3,
    pub on: On,
}

/// The line of a strap's inner face in character axes, from the prop's upper button over the wearer's shoulder, across her
/// back and round her other side to the lower button.
///
/// `surface(point, direction, far)` is the wearer herself: None, or (distance, facing) where a ray first meets her, facing
/// false when it meets her from within (her skin and clothes without what hangs or swings, her arms and her head).
///
/// The band is pulled taut, as the prop's weight does: straight where nothing is under it, on her where she is in the way,
/// `standoff` off her surface under its whole `width` and rolled to the slope of what it lies on. A first line is drawn
/// without her surface (straight from the upper button to the top of the shoulder, then round the torso's ellipse seen from
/// above, falling evenly, to where it runs straight to the lower button: a straight line on the unrolled torso); her
/// surface is mapped under it and to either side ([`STRAP_SIDE`]); then every point of the line takes the place across the
/// line and the height off her that make the band shortest, so it lies against the neck's foot, passes beside what stands
/// out of her back and bridges her hollows. Over the shoulder it never moves toward the arm (a taut string would slide
/// down a sloping shoulder; a strap's grip holds it). A band that would turn back over the prop from a button (the tail of
/// a body worn across her) first runs [`STRAP_LEAD`] across the pin: a tab lies flat round its pin, and the band comes to
/// the button from behind the prop.
pub fn strap_path(
    strap: &Strap,
    spine: &Spine,
    surface: impl Fn(DVec3, DVec3, f64) -> Option<(f64, bool)> + Sync,
) -> Vec<StrapPoint> {
    let flip = DVec3::new(if strap.left { 1.0 } else { -1.0 }, 1.0, 1.0); // a right shoulder: solved as its mirror image
    let end = |(p, d): (DVec3, DVec3)| (p * flip, d * flip / d.length());
    let ((p0, d0), (p1, d1)) = (end(strap.top), end(strap.bottom));
    let s = strap.shoulder * flip;
    let axis = |z: f64| spine.at(z) * flip.truncate();
    let hit = |p: DVec3, d: DVec3| surface(p * flip, d * flip, 3.0);
    // a point within her that the band at p faces away from: on the torso's axis at p's height; over the shoulder, under
    // p (the band faces up there, forward before it and backward after)
    let inside = |p: DVec3| {
        let k = smooth((p.z - (s.z - 0.10)) / 0.08);
        let z = p.z - 0.07 * k;
        let c = axis(z);
        DVec3::new(c.x + k * (p.x - c.x), c.y, z)
    };
    let r = strap.radius + strap.standoff;
    let crest = DVec3::new(s.x.abs() * 0.95, axis(s.z).y - 0.004, s.z + 0.05);
    let c = axis(0.5 * (s.z + p1.z));
    // the torso seen from above, from behind the shoulder, round her back to her other side and her front
    let from = (0.9 * crest.x / (1.6 * r)).min(1.0).acos().to_degrees();
    let ring: Vec<(DVec2, DVec2)> = np::arange(from, 270.0, 1.0)
        .iter()
        .map(|deg| {
            let (sin, cos) = deg.to_radians().sin_cos();
            (DVec2::new(c.x + 1.6 * r * cos, c.y + r * sin), DVec2::new(-1.6 * r * sin, r * cos))
        })
        .collect();
    // the first line from behind the shoulder round the torso to where it runs straight to `end`
    let round_her = |end: DVec3| -> Vec<DVec3> {
        let side = |&(e, d): &(DVec2, DVec2)| {
            let v = d.x * (end.y - e.y) - d.y * (end.x - e.x);
            if v == 0.0 { 0.0 } else { v.signum() }
        };
        let first = side(&ring[0]);
        let k = ring.iter().position(|e| side(e) != first).unwrap_or(ring.len() - 1);
        let mut line: Vec<DVec3> = (0..k).step_by(12).chain([k]).map(|i| ring[i].0.extend(0.0)).collect();
        line.push(DVec3::new(end.x, end.y, 0.0));
        let run = lengths(&line);
        let top = s.z - 0.035;
        let whole = run[run.len() - 1];
        for (p, run) in line.iter_mut().zip(&run) {
            p.z = top + (end.z - top) * run / whole;
        }
        line
    };
    // where the band turns after running across the pin at p, None when it leaves the button freely
    let lead = |p: DVec3, d: DVec3, toward: DVec3| {
        let v = toward - p;
        let across = v - v.dot(d) * d;
        (v.dot(d) < 0.0).then(|| p + STRAP_LEAD * across / across.length().max(1e-9))
    };
    let first = lead(p0, d0, crest);
    let last = {
        let line = round_her(p1);
        lead(p1, d1, line[line.len() - 2])
    };
    let (a, b) = (first.unwrap_or(p0), last.unwrap_or(p1));
    let mut way = vec![a, a + (crest - a) / 3.0, a + (crest - a) * 2.0 / 3.0, crest];
    way.extend(round_her(b));
    let mut t = lengths(&way);
    let whole = t[t.len() - 1];
    t.iter_mut().for_each(|t| *t /= whole);
    let mut g = resample(&cubic(&way, &t, &np::linspace(0.0, 1.0, 2 * strap.n)), strap.n, &[]).0;
    let m = g.len();
    let along: Vec<DVec3> = (0..m)
        .map(|i| match i {
            0 => g[1] - g[0],
            i if i == m - 1 => g[m - 1] - g[m - 2],
            i => (g[i + 1] - g[i - 1]) / 2.0,
        })
        .map(|t| t / t.length())
        .collect();
    let normal: Vec<DVec3> = g
        .iter()
        .zip(&along)
        .map(|(&p, &t)| {
            let n = p - inside(p);
            let n = n - n.dot(t) * t;
            n / n.length()
        })
        .collect();
    let across: Vec<DVec3> = along.iter().zip(&normal).map(|(t, n)| t.cross(*n)).collect(); // toward the arm
    let under = Floor::new(&g, &normal, &across, hit, strap.standoff, strap.width);
    let most: Vec<f64> = g.iter().map(|p| if p.z > s.z - 0.06 { 0.0 } else { f64::INFINITY }).collect();
    let side = strap_side(&g, &normal, &across, &under, &most);
    for i in 0..m {
        g[i] += side[i] * across[i];
    }
    let floor: Vec<f64> = (0..m).map(|i| under.at(&under.height, i, side[i] / under.step)).collect();
    let h = taut(&g, &normal, &floor);
    let on: Vec<usize> = (0..m).filter(|&i| h[i] - floor[i] < 0.002).collect();
    let mut roll = vec![0.0; m]; // where it lies on her it rolls with her slope, and keeps that roll where it hangs free
    if !on.is_empty() {
        let at: Vec<f64> = on.iter().map(|&i| i as f64).collect();
        let slope: Vec<f64> = on.iter().map(|&i| under.at(&under.slope, i, side[i] / under.step)).collect();
        for (i, r) in roll.iter_mut().enumerate() {
            *r = np::interp1(i as f64, &at, &slope);
        }
    }
    for _ in 0..3 {
        soften(&mut roll);
    }
    let mut lies = vec![0.0; m];
    on.iter().for_each(|&i| lies[i] = 1.0);
    let mut line: Vec<DVec3> = (0..m).map(|i| g[i] + h[i] * normal[i]).collect();
    let mut face: Vec<(DVec3, f64)> = (0..m).map(|i| (normal[i] - roll[i] * across[i], lies[i])).collect();
    let mut held = (0.0, 0.0); // the band's length held by the prop at each end
    if first.is_some() {
        line.insert(0, p0);
        face.insert(0, face[0]);
        held.0 = STRAP_LEAD;
    }
    if last.is_some() {
        line.push(p1);
        face.push(face[face.len() - 1]);
        held.1 = STRAP_LEAD;
    }
    let (points, faces, run) = resample(&line, strap.n, &face);
    let whole = run[run.len() - 1];
    points
        .iter()
        .zip(&faces)
        .zip(&run)
        .map(|((&p, &(n, lies)), &d)| StrapPoint {
            at: p * flip,
            normal: n / n.length() * flip,
            on: if d <= held.0 + 1e-9 || d >= whole - held.1 - 1e-9 {
                On::Prop
            } else if lies > 0.5 {
                On::Her
            } else {
                On::Air
            },
        })
        .collect()
}

fn soften(v: &mut [f64]) {
    let mut before = v[0];
    for i in 1..v.len() - 1 {
        let own = v[i];
        v[i] = 0.25 * before + 0.5 * own + 0.25 * v[i + 1];
        before = own;
    }
}

/// `n` points evenly along the polyline `p`, `also` read at the same places, and the metres to each.
fn resample(p: &[DVec3], n: usize, also: &[(DVec3, f64)]) -> (Vec<DVec3>, Vec<(DVec3, f64)>, Vec<f64>) {
    let d = lengths(p);
    let q = np::linspace(0.0, d[d.len() - 1], n);
    let (mut points, mut rows) = (Vec::with_capacity(n), Vec::with_capacity(if also.is_empty() { 0 } else { n }));
    for &q in &q {
        let k = (np::searchsorted_right(&d, q).max(1) - 1).min(p.len() - 2);
        let seg = d[k + 1] - d[k];
        let f = if seg > 0.0 { (q - d[k]) / seg } else { 0.0 };
        points.push(p[k] + f * (p[k + 1] - p[k]));
        if !also.is_empty() {
            let (a, b) = (also[k], also[k + 1]);
            rows.push((a.0 + f * (b.0 - a.0), a.1 + f * (b.1 - a.1)));
        }
    }
    (points, rows, q)
}

/// Her surface under and beside the first line: for the band centred at each point of the line and each offset k * step
/// across it, the slope across it of what lies under its width (a line fitted through her surface there, [`STRAP_TILT`]
/// at most) and the height along the normal its centre line must keep for the band, rolled to that slope, to clear her by
/// the standoff: -1 where nothing is under it, [`STRAP_REACH`] where the ray meets her from within (the foot of her neck: a
/// wall). The ends are left free.
struct Floor {
    height: Vec<f64>,
    slope: Vec<f64>,
    step: f64,
    /// Columns: 2 `half` + 1, the middle one on the line.
    half: usize,
}

impl Floor {
    fn new(
        g: &[DVec3],
        normal: &[DVec3],
        across: &[DVec3],
        hit: impl Fn(DVec3, DVec3) -> Option<(f64, bool)> + Sync,
        standoff: f64,
        width: f64,
    ) -> Floor {
        let (step, reach) = STRAP_SIDE;
        let wide = (np::rint(0.4 * width / step) as usize).max(1);
        let half = np::rint(reach / step) as usize;
        let cols = 2 * half + 1;
        let m = g.len();
        let (mut height, mut slope) = (vec![-1.0; m * cols], vec![0.0; m * cols]);
        let edge = (half + wide) as f64;
        height.par_chunks_mut(cols).zip(slope.par_chunks_mut(cols)).enumerate().for_each(|(i, (height, slope))| {
            let row: Vec<Option<f64>> = (0..2 * (half + wide) + 1)
                .map(|j| {
                    if i == 0 || i == m - 1 {
                        return None;
                    }
                    let off = (j as f64 - edge) * step;
                    match hit(g[i] + off * across[i] + STRAP_REACH * normal[i], -normal[i])? {
                        (_, false) => Some(STRAP_REACH),
                        (d, true) => (d < STRAP_REACH + 0.25).then_some(STRAP_REACH - d),
                    }
                })
                .collect();
            let u = |j: usize| (j as f64 - wide as f64) * step;
            for k in 0..cols {
                let under = || row[k..k + 2 * wide + 1].iter().enumerate().filter_map(|(j, w)| w.map(|w| (u(j), w)));
                let count = under().count();
                if count == 0 {
                    continue;
                }
                let n = count as f64;
                let (su, sw) = under().fold((0.0, 0.0), |(a, b), (u, w)| (a + u, b + w));
                let (mu, mw) = (su / n, sw / n);
                let (var, cov) =
                    under().fold((0.0, 0.0), |(v, c), (u, w)| (v + (u - mu) * (u - mu), c + (u - mu) * (w - mw)));
                if count >= 3 && var > 1e-12 {
                    slope[k] = (cov / var).clamp(-STRAP_TILT, STRAP_TILT);
                }
                height[k] = under().fold(f64::NEG_INFINITY, |top, (u, w)| top.max(w - slope[k] * u)) + standoff;
            }
        });
        Floor { height, slope, step, half }
    }

    fn row<'a>(&self, map: &'a [f64], i: usize) -> &'a [f64] {
        let cols = 2 * self.half + 1;
        &map[i * cols..(i + 1) * cols]
    }

    /// The map read at row `i`, `f` steps from its middle column.
    fn at(&self, map: &[f64], i: usize, f: f64) -> f64 {
        let row = self.row(map, i);
        let f = (f + self.half as f64).clamp(0.0, 2.0 * self.half as f64 - 1e-9);
        let k = f.floor();
        let x = f - k;
        row[k as usize] * (1.0 - x) + row[k as usize + 1] * x
    }
}

/// The height h >= floor along the unit normal, from a base point whose neighbours lie at `a` and `b` from it, at which
/// the way from one neighbour to the other through the point is shortest.
#[inline(always)]
fn best_height(a: DVec3, b: DVec3, n: DVec3, floor: f64) -> f64 {
    let (aa, ab) = (a.dot(n), b.dot(n));
    let ra = (a.dot(a) - aa * aa).max(0.0).sqrt();
    let rb = (b.dot(b) - ab * ab).max(0.0).sqrt();
    floor.max((aa * rb + ab * ra) / (ra + rb).max(1e-12))
}

/// The inner rows one half sweep moves, odd then even: each reads only its neighbours of the other half.
fn halves(m: usize) -> impl Iterator<Item = usize> {
    (1..m - 1).step_by(2).chain((2..m - 1).step_by(2))
}

/// The offset across the first line, `most` at most, at which each point of the band lies when the band is at its shortest
/// over the floor map: each point in turn takes the best place between its neighbours (every offset of the map tried with
/// the best height over it, refined between the grid's lines), until none moves; the offsets are then smoothed.
///
/// A place's cost changes by no more than its neighbours have moved, so a row's costs are worked out in full once and then
/// only where they can still be the least ([`Tried`]).
fn strap_side(g: &[DVec3], normal: &[DVec3], across: &[DVec3], under: &Floor, most: &[f64]) -> Vec<f64> {
    let (m, half, step) = (g.len(), under.half, under.step);
    let mut side = vec![0.0; m];
    let mut h: Vec<f64> = (0..m).map(|i| under.row(&under.height, i)[half].max(0.0)).collect();
    (h[0], h[m - 1]) = (0.0, 0.0);
    let mut place: Vec<DVec3> = (0..m).map(|i| g[i] + h[i] * normal[i]).collect();
    let mut tried: Vec<Tried> = (0..m).map(|_| Tried::new(2 * half + 1)).collect();
    let mut stirred = vec![true; m]; // whether a row's last visit changed it: one between two still ones stays as it is
    for _ in 0..4000 {
        let mut moved: f64 = 0.0;
        for i in halves(m) {
            if !(stirred[i - 1] || stirred[i] || stirred[i + 1]) {
                continue;
            }
            let (before, after) = (place[i - 1], place[i + 1]);
            let floor = under.row(&under.height, i);
            let from = Between::new(before - g[i], after - g[i], normal[i], across[i]);
            let off = |j: usize| (j as f64 - half as f64) * step;
            let k = tried[i].least(before, after, |j| from.way(off(j), floor[j])).clamp(1, 2 * half - 1);
            let [c0, c1, c2] = from.ways([k - 1, k, k + 1].map(off), [floor[k - 1], floor[k], floor[k + 1]]);
            let bend = c0 - 2.0 * c1 + c2;
            let sub = if bend > 1e-12 { (0.5 * (c0 - c2) / bend).clamp(-0.5, 0.5) } else { 0.0 };
            let new = (side[i] + 0.7 * ((k as f64 - half as f64 + sub) * step - side[i])).min(most[i]);
            let base = g[i] + new * across[i];
            let floor = under.at(&under.height, i, new / step);
            let nh = best_height(before - base, after - base, normal[i], floor);
            moved = moved.max((nh - h[i]).abs()).max((new - side[i]).abs());
            stirred[i] = (new, nh) != (side[i], h[i]);
            (side[i], h[i]) = (new, nh);
            place[i] = base + nh * normal[i];
        }
        if moved < 5e-6 {
            break;
        }
    }
    for _ in 0..2 {
        soften(&mut side);
    }
    side.iter_mut().zip(most).for_each(|(s, m)| *s = s.min(*m));
    side
}

/// A row's two neighbours as an offset across the band sees them: how far along the normal, and the distance squared, both
/// as polynomials of the offset.
struct Between {
    along: [[f64; 2]; 2],
    square: [[f64; 2]; 2],
    wide: f64,
}

impl Between {
    #[inline(always)]
    fn new(a: DVec3, b: DVec3, normal: DVec3, across: DVec3) -> Between {
        let turn = across.dot(normal);
        Between {
            along: [a, b].map(|v| [v.dot(normal), turn]),
            square: [a, b].map(|v| [v.dot(v), 2.0 * v.dot(across)]),
            wide: across.dot(across),
        }
    }

    /// The shortest way from one neighbour to the other over each place `off` across, `floor` high at least.
    #[inline(always)]
    fn ways<const N: usize>(&self, off: [f64; N], floor: [f64; N]) -> [f64; N] {
        let (mut along, mut aside) = ([[0.0; N]; 2], [[0.0; N]; 2]);
        for e in 0..2 {
            for l in 0..N {
                let o = off[l];
                along[e][l] = self.along[e][0] - o * self.along[e][1];
                let square = self.square[e][0] - o * (self.square[e][1] - o * self.wide);
                aside[e][l] = (square - along[e][l] * along[e][l]).max(0.0).sqrt();
            }
        }
        std::array::from_fn(|l| {
            let (aa, ab, ra, rb) = (along[0][l], along[1][l], aside[0][l], aside[1][l]);
            let h = floor[l].max((aa * rb + ab * ra) / (ra + rb).max(1e-12));
            ((h - aa) * (h - aa) + ra * ra).sqrt() + ((h - ab) * (h - ab) + rb * rb).sqrt()
        })
    }

    #[inline(always)]
    fn way(&self, off: f64, floor: f64) -> f64 {
        self.ways([off], [floor])[0]
    }
}

/// The costs of a row's offsets as they were when its neighbours last had all of them worked out.
struct Tried {
    before: DVec3,
    after: DVec3,
    cost: Vec<f64>,
    at: usize,
    /// The least cost, and the least of the others.
    least: [f64; 2],
}

impl Tried {
    fn new(cols: usize) -> Tried {
        Tried { before: DVec3::INFINITY, after: DVec3::INFINITY, cost: vec![0.0; cols], at: 0, least: [0.0; 2] }
    }

    /// The first offset of the least cost with the neighbours at `before` and `after`.
    #[inline(always)]
    fn least(&mut self, before: DVec3, after: DVec3, cost: impl Fn(usize) -> f64) -> usize {
        // both neighbours' moves together, at most
        let drift = (2.0 * (before.distance_squared(self.before) + after.distance_squared(self.after))).sqrt();
        let bound = self.least[0] + 2.0 * drift + 1e-12;
        if self.least[1] > bound {
            return self.at;
        }
        if bound.is_finite() && self.cost.iter().filter(|&&c| c <= bound).count() <= 4 {
            let (mut best, mut at) = (f64::INFINITY, 0);
            for j in (0..self.cost.len()).filter(|&j| self.cost[j] <= bound) {
                let c = cost(j);
                if c < best {
                    (best, at) = (c, j);
                }
            }
            return at;
        }
        (self.before, self.after) = (before, after);
        self.cost.iter_mut().enumerate().for_each(|(j, c)| *c = cost(j));
        self.at = (0..self.cost.len()).fold(0, |k, j| if self.cost[j] < self.cost[k] { j } else { k });
        let others = self.cost.iter().enumerate().filter(|(j, _)| *j != self.at);
        self.least = [self.cost[self.at], others.fold(f64::INFINITY, |m, (_, c)| m.min(*c))];
        self.at
    }
}

/// A point's neighbour as the height it stands at moves it: along the point's own normal, and its distance squared.
#[derive(Clone, Copy, Default)]
struct Leg {
    along: [f64; 2],
    square: [f64; 2],
}

impl Leg {
    /// The neighbour `to` standing `h` along `own`, seen from `from` whose normal is `normal`.
    fn new(from: DVec3, normal: DVec3, to: DVec3, own: DVec3) -> Leg {
        let d = to - from;
        Leg { along: [d.dot(normal), own.dot(normal)], square: [d.dot(d), 2.0 * d.dot(own)] }
    }

    /// (how far along the normal the neighbour stands, how far off its line)
    #[inline(always)]
    fn at(&self, h: f64) -> (f64, f64) {
        let along = self.along[0] + h * self.along[1];
        (along, (self.square[0] + h * (self.square[1] + h) - along * along).max(0.0).sqrt())
    }
}

/// The heights >= floor along the normals, zero at both ends, at which the line is shortest (a convex problem: each point
/// in turn takes its best height between its neighbours, until none moves).
fn taut(g: &[DVec3], normal: &[DVec3], floor: &[f64]) -> Vec<f64> {
    let m = g.len();
    let mut h: Vec<f64> = floor.iter().map(|f| f.max(0.0)).collect();
    (h[0], h[m - 1]) = (0.0, 0.0);
    let legs: Vec<[Leg; 2]> = (0..m)
        .map(|i| match i {
            0 => Default::default(),
            i if i == m - 1 => Default::default(),
            i => [i - 1, i + 1].map(|k| Leg::new(g[i], normal[i], g[k], normal[k])),
        })
        .collect();
    for _ in 0..12000 {
        let mut moved: f64 = 0.0;
        for i in halves(m) {
            let ((aa, ra), (ab, rb)) = (legs[i][0].at(h[i - 1]), legs[i][1].at(h[i + 1]));
            let new = floor[i].max((aa * rb + ab * ra) / (ra + rb).max(1e-12));
            moved = moved.max((new - h[i]).abs());
            h[i] = new;
        }
        if moved < 2e-6 {
            break;
        }
    }
    h
}

/// A smooth curve through the points `v` at the rising parameters `t`, sampled at `q` (each point's slope from its
/// neighbours').
fn cubic(v: &[DVec3], t: &[f64], q: &[f64]) -> Vec<DVec3> {
    let n = v.len();
    let slope: Vec<DVec3> = (0..n)
        .map(|i| {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(n - 1));
            (v[b] - v[a]) / (t[b] - t[a])
        })
        .collect();
    q.iter()
        .map(|&q| {
            let k = (np::searchsorted_right(t, q).max(1) - 1).min(n - 2);
            let h = t[k + 1] - t[k];
            let s = (q - t[k]) / h;
            let (s2, s3) = (s * s, s * s * s);
            (2.0 * s3 - 3.0 * s2 + 1.0) * v[k]
                + (s3 - 2.0 * s2 + s) * h * slope[k]
                + (-2.0 * s3 + 3.0 * s2) * v[k + 1]
                + (s3 - s2) * h * slope[k + 1]
        })
        .collect()
}

