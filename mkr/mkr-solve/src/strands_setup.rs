//! What a strands solve starts from (strands: `resolve_params`, `ring_neighbours`, `_Model`): the
//! parameters of each family, the ties between neighbouring chains and their colours, which shapes each bone meets, the
//! first frame's state, the air and gravity on every substep. The model of the solver is described in that module's
//! doc comment (docs/design.md: Sim).
//!
//! Grade A for what feeds a choice (ties, enables, order), B for the rest. `Input` holds the caller's arrays: read from
//! a file, or filled in by a caller in the same process.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use mk_base::{np, npz, pyjson};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value};

use crate::geom::{self, Chains, Item, M3, Rig, Shape, Shapes, Source, V3, add, cross, dot, mul, mul_v, norm, scale, sub, tmul_v, transpose};
use crate::wind::{Wind, names};

/// The `lateral` of chains the rig ties, when their family sets none.
const TIE_LATERAL: f64 = 0.5;
/// Neighbouring chains stand at most this many times the median gap apart ...
const RING_GAP: f64 = 2.5;
/// ... and at most this many radians.
const RING_MAX_GAP: f64 = 2.2;

const PARAM_KEYS: [&str; 13] = [
    "sag", "drag", "zeta", "radius", "radius_max", "friction", "wind_drag", "lateral", "lateral_collide", "shear",
    "anchor_free", "inertia", "bend_max",
];

/// A family's parameters (docs/design.md: Sim, `params.<family>`).
#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub sag: [f64; 2],
    pub drag: f64,
    pub zeta: f64,
    pub radius: f64,
    pub radius_max: f64,
    pub friction: f64,
    pub wind_drag: f64,
    pub lateral: f64,
    pub lateral_collide: f64,
    pub shear: f64,
    pub anchor_free: Option<f64>,
    pub inertia: f64,
    pub bend_max: Option<f64>,
    /// Whether the user set `lateral` and `anchor_free`: a tie of the rig's sets them otherwise.
    set_lateral: bool,
    set_free: bool,
}

/// (family, sag root and tip in degrees, drag, zeta, radius, radius_max, friction).
#[rustfmt::skip]
const FAMILIES: [(&str, [f64; 2], f64, f64, f64, f64, f64); 15] = [
    ("ears",      [0.6, 1.2],   5.0, 1.0,  0.45, 0.020, 10.0),
    ("bangs",     [3.0, 8.0],   5.0, 1.0,  0.5,  0.012, 10.0),
    ("side_hair", [12.0, 60.0], 5.0, 0.7,  0.35, 0.010, 20.0),
    ("back_hair", [22.0, 90.0], 8.0, 0.8,  0.5,  0.022, 25.0),
    ("twintail",  [18.0, 85.0], 7.0, 0.75, 0.5,  0.022, 22.0),
    ("braid",     [15.0, 60.0], 8.0, 0.9,  0.5,  0.022, 25.0),
    ("hair",      [15.0, 70.0], 6.0, 0.8,  0.5,  0.020, 20.0),
    ("tail",      [10.0, 45.0], 4.0, 0.6,  0.5,  0.040, 15.0),
    ("skirt",     [1.5, 5.0],   0.2, 3.0,  0.5,  0.030, 12.0),
    ("ribbon",    [20.0, 80.0], 3.5, 0.5,  0.5,  0.010, 10.0),
    ("breasts",   [1.0, 2.0],   8.0, 1.0,  0.5,  0.050, 10.0),
    ("sleeve",    [6.0, 25.0],  5.0, 0.8,  0.5,  0.030, 15.0),
    ("coat",      [8.0, 30.0],  5.0, 0.9,  0.5,  0.040, 15.0),
    ("accessory", [15.0, 45.0], 5.0, 0.8,  0.5,  0.020, 15.0),
    ("other",     [10.0, 45.0], 5.0, 0.8,  0.5,  0.020, 15.0),
];

pub type UserParams = BTreeMap<String, Option<BTreeMap<String, Value>>>;

/// The parameters of `family`: its defaults (an unknown family: `other`'s) under the user's.
pub fn resolve_params(family: &str, user: &UserParams) -> Result<Params> {
    let row = FAMILIES.iter().find(|f| f.0 == family).unwrap_or(&FAMILIES[14]);
    let skirt = row.0 == "skirt";
    let empty = BTreeMap::new();
    let user = user.get(family).and_then(Option::as_ref).unwrap_or(&empty);
    let bad: Vec<&String> = user.keys().filter(|k| !PARAM_KEYS.contains(&k.as_str())).collect();
    ensure!(bad.is_empty(), "strands: unknown parameter(s) {} for {family} (have {})", names(bad), names(PARAM_KEYS));
    let get = |key: &str| user.get(key).filter(|v| !v.is_null());
    let num = |key: &str, default: f64| match get(key) {
        None => Ok(default),
        Some(v) => v.as_f64().with_context(|| format!("strands: {family}: {key} is a number, not {v}")),
    };
    let maybe = |key: &str, default: Option<f64>| -> Result<Option<f64>> {
        // a null given takes the default away
        if user.contains_key(key) { get(key).map(|_| num(key, 0.0)).transpose() } else { Ok(default) }
    };
    let sag = match get("sag") {
        None => row.1,
        Some(Value::Array(a)) if a.len() == 2 && a.iter().all(Value::is_number) => [a[0].as_f64().unwrap(), a[1].as_f64().unwrap()],
        Some(v) => [v.as_f64().or(v.as_array().filter(|a| a.len() == 1).and_then(|a| a[0].as_f64()))
            .with_context(|| format!("strands: {family}: sag is [root, tip] degrees or one number, not {v}"))?; 2],
    };
    let drag = num("drag", row.2)?;
    let lateral = num("lateral", if skirt { 0.5 } else { 0.0 })?;
    let p = Params {
        sag,
        drag,
        zeta: num("zeta", row.3)?,
        radius: num("radius", row.4)?,
        radius_max: num("radius_max", row.5)?,
        friction: num("friction", row.6)?,
        wind_drag: num("wind_drag", drag)?,
        lateral,
        lateral_collide: num("lateral_collide", 1.0)?,
        shear: num("shear", 0.0)?,
        anchor_free: maybe("anchor_free", None)?.or((lateral > 0.0).then_some(0.0)), // a sheet meets what it hangs from
        inertia: num("inertia", if skirt { 0.5 } else { 1.0 })?,
        bend_max: maybe("bend_max", skirt.then_some(30.0))?,
        set_lateral: get("lateral").is_some(),
        set_free: get("anchor_free").is_some(),
    };
    let unit = 0.0..=1.0;
    ensure!(
        p.sag[0].min(p.sag[1]) >= 0.0
            && p.drag.min(p.zeta).min(p.friction).min(p.wind_drag) >= 0.0
            && p.radius.min(p.radius_max) > 0.0
            && unit.contains(&p.lateral)
            && (p.lateral_collide == 0.0 || p.lateral_collide == 1.0)
            && unit.contains(&p.shear)
            && p.anchor_free.is_none_or(|v| v >= 0.0)
            && unit.contains(&p.inertia)
            && p.bend_max.is_none_or(|v| v > 0.0 && v < 180.0),
        "strands: {family}: sag, drag, zeta, friction, wind_drag must be >= 0, radius, radius_max > 0, lateral, shear and \
         inertia within 0..1, lateral_collide 0 or 1 and bend_max between 0 and 180 deg, got {p:?}"
    );
    Ok(p)
}

/// Pairs of neighbouring chains (a < b) of a sheet, from the rest places of their roots and tips: the chains of a group
/// in the order of the angle of their roots around the group's axis (its mean root-to-tip direction) through the centre
/// of the circle the roots lie on (their middle when no sane circle fits); two in a row are neighbours unless the gap
/// between them is a slit's. A full skirt closes into a ring. Fewer than three chains have no neighbours.
pub fn ring_neighbours(root: &[V3], tip: &[V3], group: &[usize]) -> Vec<(usize, usize)> {
    let mut pairs = BTreeSet::new();
    for g in group.iter().copied().collect::<BTreeSet<_>>() {
        let ids: Vec<usize> = (0..root.len()).filter(|&i| group[i] == g).collect();
        if ids.len() < 3 {
            continue;
        }
        let n = ids.len() as f64;
        let mean = |v: &mut dyn Iterator<Item = V3>| scale(v.fold([0.0; 3], add), 1.0 / n);
        let axis = mean(&mut ids.iter().map(|&i| geom::unit(sub(tip[i], root[i]))));
        let axis = if norm(axis) > 1e-6 { scale(axis, 1.0 / norm(axis)) } else { [0.0, 0.0, -1.0] };
        let u = geom::unit(cross(axis, if axis[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] }));
        let w = cross(axis, u);
        let centre = mean(&mut ids.iter().map(|&i| root[i]));
        let pts: Vec<[f64; 2]> = ids.iter().map(|&i| [dot(sub(root[i], centre), u), dot(sub(root[i], centre), w)]).collect();
        let mid = circle(&pts).unwrap_or([0.0; 2]); // the circle's centre: a slit must not shift the angles
        let ang: Vec<f64> = pts.iter().map(|p| (p[1] - mid[1]).atan2(p[0] - mid[0])).collect();
        let order = np::argsort(&ang);
        let gaps: Vec<f64> = (0..ids.len())
            .map(|k| if k + 1 < ids.len() { ang[order[k + 1]] - ang[order[k]] } else { ang[order[0]] + 2.0 * std::f64::consts::PI - ang[order[k]] })
            .collect();
        let limit = (RING_GAP * np::median(&gaps)).min(RING_MAX_GAP);
        for k in 0..ids.len() {
            if gaps[k] <= limit + 1e-9 {
                let (i, j) = (ids[order[k]], ids[order[(k + 1) % ids.len()]]);
                pairs.insert((i.min(j), i.max(j)));
            }
        }
    }
    pairs.into_iter().collect()
}

/// The centre of the circle that fits the points best (least squares), None where they fit no sane one: in a line, or
/// its centre far outside them. Points about their own middle.
fn circle(pts: &[[f64; 2]]) -> Option<[f64; 2]> {
    // the constant column is orthogonal to the others (the points are centred), so the normal equations are 2 x 2
    let (mut a, mut b, mut c, mut p, mut q) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut most = 1e-9f64;
    for &[x, y] in pts {
        let s = x * x + y * y;
        a += x * x;
        b += x * y;
        c += y * y;
        p += x * s;
        q += y * s;
        most = most.max(x.abs()).max(y.abs());
    }
    let det = a * c - b * b;
    if det <= 1e-14 * (a + c) * (a + c) {
        return None;
    }
    let mid = [0.5 * (p * c - q * b) / det, 0.5 * (q * a - p * b) / det];
    ((mid[0] * mid[0] + mid[1] * mid[1]).sqrt() <= 3.0 * most).then_some(mid)
}

/// The order that sorts ties by their greedy colour (no particle twice in a colour), each colour's in the order given.
fn edge_colours(ties: &[(i64, i64)]) -> Vec<usize> {
    let mut used: HashMap<i64, BTreeSet<usize>> = HashMap::new();
    let colour: Vec<usize> = ties
        .iter()
        .map(|&(a, b)| {
            let taken: BTreeSet<usize> = [a, b].iter().filter_map(|e| used.get(e)).flatten().copied().collect();
            let c = (0..).find(|c| !taken.contains(c)).unwrap();
            used.entry(a).or_default().insert(c);
            used.entry(b).or_default().insert(c);
            c
        })
        .collect();
    let mut order: Vec<usize> = (0..ties.len()).collect();
    order.sort_by_key(|&i| colour[i]);
    order
}

// ---------------------------------------------------------------- the input
fn sources<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Source>, D::Error> {
    Ok(Vec::<Vec<String>>::deserialize(d)?.into_iter().map(geom::source).collect())
}

fn yes() -> bool {
    true
}
fn d_fps() -> f64 {
    30.0
}
fn d_substeps() -> usize {
    10
}
fn d_settle() -> f64 {
    1.5
}
fn d_free() -> f64 {
    geom::ANCHOR_FREE
}
fn d_engine() -> String {
    "auto".into()
}

/// The settings of a solve (strands.py's doc comment: `spec`).
#[derive(Clone, Debug, Deserialize)]
pub struct Spec {
    pub rig: Rig,
    #[serde(default)]
    pub families: Option<Vec<String>>,
    #[serde(default)]
    pub armature: String,
    pub frames: [i64; 2],
    #[serde(default = "d_fps")]
    pub fps: f64,
    #[serde(default = "d_substeps")]
    pub substeps: usize,
    #[serde(default = "d_settle")]
    pub settle_s: f64,
    #[serde(deserialize_with = "sources")]
    pub sources: Vec<Source>,
    #[serde(default = "yes")]
    pub model_bodies: bool,
    #[serde(default)]
    pub colliders: Vec<Item>,
    #[serde(default)]
    pub params: Option<UserParams>,
    #[serde(default)]
    pub wind: Option<Map<String, Value>>,
    #[serde(default)]
    pub use_masks: bool,
    #[serde(default = "d_free")]
    pub anchor_free: f64,
    #[serde(default)]
    pub window: Option<[i64; 2]>,
    #[serde(default = "d_engine")]
    pub engine: String,
    #[serde(default, rename = "loop")]
    pub loop_frame: Option<i64>,
    #[serde(default)]
    pub shapes_total: Option<i64>,
}

/// A solve's input: its settings and what the build sampled. Arrays over frames are rows of sources, frame by frame.
pub struct Input {
    pub spec: Spec,
    /// The chain bones' segments at rest in world space, in the order of the rig's chains.
    pub head: Vec<V3>,
    pub end: Vec<V3>,
    pub bone_rest: Vec<M3>,
    pub src_pos: Vec<V3>,
    pub src_quat: Vec<[f64; 4]>,
    pub rest_rot: Vec<M3>,
    pub rest_pos: Vec<V3>,
    pub carrier: Option<Vec<V3>>,
    pub gravity: Option<Vec<f64>>,
}

/// An array of `file` as rows of N numbers.
pub(crate) fn rows<const N: usize>(file: &BTreeMap<String, npz::Array>, name: &str) -> Result<Vec<[f64; N]>> {
    let a = file.get(name).with_context(|| format!("no array {name:?}"))?;
    ensure!(a.shape.iter().rev().scan(1, |p, &n| { *p *= n; Some(*p) }).any(|p| p == N), "{name} has shape {:?}", a.shape);
    Ok(a.f64()?.as_chunks::<N>().0.to_vec())
}

pub(crate) fn spec_text(file: &BTreeMap<String, npz::Array>) -> Result<&str> {
    match file.get("spec").map(|a| &a.data) {
        Some(npz::Data::Text(t)) if t.len() == 1 => Ok(&t[0]),
        _ => bail!("no text \"spec\""),
    }
}

impl Input {
    pub fn read(path: &Path) -> Result<Input> {
        let z = npz::read_npz(path)?;
        let s = |name: &str| z.get(name).map(|a| a.shape.clone()).unwrap_or_default();
        ensure!(s("src_pos").len() == 3 && s("src_quat").len() == 3, "src_pos and src_quat are (frames, sources, 3 and 4)");
        Ok(Input {
            spec: serde_json::from_str(spec_text(&z)?).context("spec")?,
            head: rows(&z, "head")?,
            end: rows(&z, "end")?,
            bone_rest: rows(&z, "bone_rest_R")?,
            src_pos: rows(&z, "src_pos")?,
            src_quat: rows(&z, "src_quat")?,
            rest_rot: rows(&z, "rest_R")?,
            rest_pos: rows(&z, "rest_p")?,
            carrier: z.contains_key("carrier_vel").then(|| rows(&z, "carrier_vel")).transpose()?,
            gravity: z.get("gravity").map(|a| a.f64()).transpose()?,
        })
    }
}

// ---------------------------------------------------------------- the model
/// Two particles held at a distance: removing `k` of the error a round.
#[derive(Clone, Copy, Debug)]
pub struct Tie {
    pub a: usize,
    pub b: usize,
    pub d0: f64,
    pub k: f64,
}

/// A bone's constants.
#[derive(Clone, Copy, Debug)]
pub struct Bone {
    pub len: f64,
    /// Its segment's direction at rest.
    pub dir: V3,
    /// The share of the way to its rest shape a substep pulls it.
    pub alpha: f64,
    /// Velocity kept a substep in the air, what the air gives, and velocity kept while touching.
    pub decay: f64,
    pub wgain: f64,
    pub stick: f64,
    /// Velocity relative to the rest shape kept a substep.
    pub sdecay: f64,
    /// Its collision radius.
    pub radius: f64,
    /// The cosine of its `bend_max` (-2: no limit).
    pub bend_cos: f64,
}

/// The air and gravity on one substep.
#[derive(Clone, Copy, Debug, Default)]
pub struct Air {
    /// The air's velocity but its turbulence, the turbulence's drift, the clock, and the carrier's velocity.
    pub mean: V3,
    pub drift: V3,
    pub t: f64,
    pub carrier: V3,
    /// What gravity adds to a fall this substep (m).
    pub fall: f64,
}

/// The constants of one solve. Bones are in the order of the rig's chains; `chains` lists each chain's, root first.
pub struct Model {
    pub input: Input,
    pub frames: usize,
    pub sources: usize,
    pub dt: f64,
    pub settle_steps: usize,
    pub chain: Chains,
    pub chains: Vec<Vec<usize>>,
    /// A chain's anchor: its source, the chain's root in that source's rest frame, and that frame's inverse turn.
    pub anchor: Vec<(usize, V3, M3)>,
    /// The share of its anchor's motion that carries a chain along.
    pub carry: Vec<f64>,
    pub bones: Vec<Bone>,
    pub bends: bool,
    pub shapes: Shapes,
    /// How many shapes the scene had: the soft union's reach follows the count.
    pub shapes_total: usize,
    /// (bones x shapes).
    pub enable: Vec<bool>,
    /// Ties of neighbouring chains' particles, by colour; the cloth between them meets the shapes where `mid`.
    pub links: Vec<Tie>,
    pub link_mid: Vec<bool>,
    pub link_radius: Vec<f64>,
    /// (links x shapes).
    pub link_enable: Vec<bool>,
    /// Shear ties between particles, and of a first particle `a` to the root head of chain `b`.
    pub shear: Vec<Tie>,
    pub shear_heads: Vec<Tie>,
    /// The first frame's state: particles and bone frames.
    pub x0: Vec<V3>,
    pub d0: Vec<M3>,
    pub wind: Option<Wind>,
    /// The settle's air first, then every substep's.
    pub air: Vec<Air>,
    /// The frame (from the first) a loop's second run goes on from.
    pub loop_at: Option<usize>,
}

impl Model {
    pub fn new(mut input: Input) -> Result<Model> {
        let spec = &mut input.spec;
        let mut chain = Chains::new(&spec.rig, spec.families.as_deref())?;
        let n = chain.len();
        ensure!(
            input.head.len() == n && input.end.len() == n && input.bone_rest.len() == n,
            "head / end must be ({n}, 3) for the chains of families {}",
            spec.families.as_ref().map_or("None".into(), names)
        );
        chain.head = std::mem::take(&mut input.head);
        chain.end = std::mem::take(&mut input.end);
        let mut shapes = Shapes::default();
        for s in &spec.sources {
            shapes.src(s);
        }
        let given = shapes.sources.len();
        if spec.model_bodies {
            let own: BTreeSet<&str> = chain.bones.iter().map(String::as_str).collect();
            shapes.add_model(&spec.rig.bodies, &spec.armature, &own);
        }
        for it in &spec.colliders {
            shapes.add_item(it);
        }
        let a_src: Vec<usize> = chain.anchor.iter().map(|a| shapes.src(&("bone".into(), spec.armature.clone(), a.clone()))).collect();
        shapes.check_sources(given)?;
        shapes.finish();
        let user = spec.params.take().unwrap_or_default();
        let bad: Vec<&String> = user.keys().filter(|k| !FAMILIES.iter().any(|f| f.0 == k.as_str())).collect();
        if !bad.is_empty() {
            let mut have: Vec<&str> = FAMILIES.iter().map(|f| f.0).collect();
            have.sort();
            bail!("strands: params for unknown families {} (have {})", names(bad), names(have));
        }

        // ---- what was sampled
        let (fps, substeps) = (spec.fps, spec.substeps);
        ensure!(n > 0, "strands: no chain bones to simulate");
        ensure!(
            spec.frames[1] >= spec.frames[0] && substeps >= 1 && fps > 0.0,
            "strands: need f0 <= f1, substeps >= 1 and fps > 0 (got {:?}, {substeps}, {})",
            spec.frames,
            pyjson::float(fps)
        );
        let f = (spec.frames[1] - spec.frames[0] + 1) as usize;
        let s = given;
        let gravity = input.gravity.take().unwrap_or_else(|| vec![1.0; f]);
        ensure!(
            gravity.len() == f && gravity.iter().all(|g| g.is_finite()),
            "strands: gravity is one finite scale per frame ({f}), got ({},)",
            gravity.len()
        );
        let finite = |name: &str, len: usize, want: usize, ok: bool| {
            ensure!(len == want, "strands: {name} has {len} rows, expected {want} for {f} frames, {s} sources, {n} chain bones");
            ensure!(ok, "strands: {name} has non-finite values");
            Ok(())
        };
        finite("src_pos", input.src_pos.len(), f * s, input.src_pos.iter().flatten().all(|v| v.is_finite()))?;
        finite("src_quat", input.src_quat.len(), f * s, input.src_quat.iter().flatten().all(|v| v.is_finite()))?;
        finite("rest_R", input.rest_rot.len(), s, input.rest_rot.iter().flatten().all(|v| v.is_finite()))?;
        finite("rest_p", input.rest_pos.len(), s, input.rest_pos.iter().flatten().all(|v| v.is_finite()))?;
        let qdot = |a: &[f64; 4], b: &[f64; 4]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
        ensure!(
            input.src_quat.iter().all(|q| (qdot(q, q).sqrt() - 1.0).abs() <= 1e-3),
            "strands: src_quat must be unit quaternions (w x y z)"
        );
        ensure!(
            input.src_quat[s..].iter().zip(&input.src_quat).all(|(a, b)| qdot(a, b) >= 0.0),
            "strands: src_quat must be sign-continuous (negate q where it flips from the last frame)"
        );
        let loop_at = match spec.loop_frame {
            None => None,
            Some(l) => {
                let k = l - spec.frames[0];
                ensure!(
                    k >= 0 && k < f as i64 - 1,
                    "strands: loop = {k}: the frame before clip time 0, inside the frames and before the last"
                );
                Some(k as usize)
            }
        };
        let dt = 1.0 / (fps * substeps as f64);
        let k = shapes.items.len();
        let shapes_total = spec.shapes_total.unwrap_or(k as i64);
        ensure!(shapes_total >= k as i64, "strands: shapes_total = {shapes_total}, fewer than the {k} shapes given");

        // ---- the chains
        let mut child = vec![usize::MAX; n];
        for (i, &p) in chain.parent.iter().enumerate() {
            if p >= 0 {
                let c = &mut child[p as usize];
                ensure!(*c == usize::MAX, "strands: branching chains are not supported (bone {})", chain.bones[p as usize]);
                *c = i;
            }
        }
        let chains: Vec<Vec<usize>> = (0..n)
            .filter(|&i| chain.parent[i] < 0)
            .map(|r| std::iter::successors(Some(r), |&b| Some(child[b]).filter(|&c| c != usize::MAX)).collect())
            .collect();
        let root_row: HashMap<&str, usize> = chains.iter().enumerate().map(|(c, b)| (chain.bones[b[0]].as_str(), c)).collect();
        // chains the rig ties sideways
        let mut tie_pairs = BTreeSet::new();
        for c in &spec.rig.chains {
            let Some(&a) = c.root.as_deref().and_then(|r| root_row.get(r)) else { continue };
            for &b in c.ties.iter().filter_map(|t| root_row.get(t.as_str())) {
                if a != b {
                    tie_pairs.insert((a.min(b), a.max(b)));
                }
            }
        }
        let mut tied = vec![false; chains.len()];
        for &(a, b) in &tie_pairs {
            tied[a] = true;
            tied[b] = true;
        }
        let mut families: BTreeMap<&str, Params> = BTreeMap::new();
        for fam in &chain.family {
            if !families.contains_key(fam.as_str()) {
                families.insert(fam, resolve_params(fam, &user)?);
            }
        }
        let par: Vec<Params> = chain.family.iter().map(|f| families[f.as_str()]).collect();

        // ---- per bone
        let mut bones = Vec::with_capacity(n);
        let (mut free, mut lat) = (vec![0.0; n], vec![0.0; n]);
        for (i, p) in par.iter().enumerate() {
            let seg = sub(chain.end[i], chain.head[i]);
            let len = norm(seg);
            ensure!(len.is_finite() && len > 1e-9, "strands: chain segments must be finite and longer than 1 nm (head != end)");
            bones.push(Bone {
                len,
                dir: seg.map(|v| v / len),
                alpha: 0.0,
                decay: (-p.drag * dt).exp(),
                wgain: 1.0 - (-p.wind_drag * dt).exp(),
                stick: (-p.friction * dt).exp(),
                sdecay: 0.0,
                radius: (chain.radius[i] * p.radius).min(p.radius_max),
                bend_cos: p.bend_max.map_or(-2.0, |b| b.to_radians().cos()),
            });
        }
        for (c, list) in chains.iter().enumerate() {
            for (row, &i) in list.iter().enumerate() {
                let p = &par[i];
                let share = row as f64 / (list.len() - 1).max(1) as f64;
                let sag = (p.sag[0] + (p.sag[1] - p.sag[0]) * share).to_radians();
                let b = &mut bones[i];
                b.alpha = (9.81 * dt * dt / (b.len * sag)).clamp(0.0, 1.0);
                b.sdecay = (-2.0 * p.zeta * b.alpha.sqrt()).exp();
                free[i] = if tied[c] && !p.set_free { 0.0 } else { p.anchor_free.unwrap_or(spec.anchor_free) };
                lat[i] = if tied[c] && !p.set_lateral { TIE_LATERAL } else { p.lateral };
            }
        }
        let radius: Vec<f64> = bones.iter().map(|b| b.radius).collect();
        let rest: Vec<Shape> = shapes.items.iter().map(|s| s.world(&input.rest_rot[s.src], input.rest_pos[s.src])).collect();
        let enable = geom::enables(&chain, &shapes, &rest, &spec.rig.bodies, &radius, spec.use_masks, &free);

        // ---- sheets: particles of the same row of neighbouring chains are tied
        let ids: Vec<usize> = (0..chains.len()).filter(|&c| lat[chains[c][0]] > 0.0 && !tied[c]).collect();
        let codes: BTreeSet<&str> = chain.family.iter().map(String::as_str).collect();
        let code = |c: usize| codes.iter().position(|f| *f == chain.family[chains[c][0]]).unwrap();
        let mut pairs: Vec<(usize, usize)> = ring_neighbours(
            &ids.iter().map(|&c| chain.head[chains[c][0]]).collect::<Vec<_>>(),
            &ids.iter().map(|&c| chain.end[*chains[c].last().unwrap()]).collect::<Vec<_>>(),
            &ids.iter().map(|&c| code(c)).collect::<Vec<_>>(),
        )
        .into_iter()
        .map(|(a, b)| (ids[a], ids[b]))
        .collect();
        pairs.extend(tie_pairs.iter().filter(|p| lat[chains[p.0][0]] > 0.0));
        let ordered = |ties: Vec<(usize, usize)>, heads: bool| -> Vec<(usize, usize)> {
            // a tie to a root head moves one particle: only that one may not come twice in a colour
            let keys: Vec<(i64, i64)> =
                ties.iter().enumerate().map(|(i, t)| (t.0 as i64, if heads { -1 - i as i64 } else { t.1 as i64 })).collect();
            edge_colours(&keys).into_iter().map(|i| ties[i]).collect()
        };
        let mut ties = Vec::new();
        for &(a, b) in &pairs {
            ties.extend(chains[a].iter().zip(&chains[b]).map(|(&a, &b)| (a, b)));
        }
        let ties = ordered(ties, false);
        let apart = |a: usize, b: usize| norm(sub(chain.end[a], chain.end[b]));
        let links: Vec<Tie> = ties.iter().map(|&(a, b)| Tie { a, b, d0: apart(a, b), k: lat[a].min(lat[b]) }).collect();
        let link_mid: Vec<bool> = links.iter().map(|t| par[t.a].lateral_collide.min(par[t.b].lateral_collide) > 0.0).collect();
        let link_radius: Vec<f64> = links.iter().map(|t| 0.5 * (radius[t.a] + radius[t.b])).collect();
        // the cloth between two particles skips what either skips, and what it overlaps at rest
        let mut link_enable = Vec::with_capacity(links.len() * k);
        for (t, &r) in links.iter().zip(&link_radius) {
            let head = scale(add(chain.head[t.a], chain.head[t.b]), 0.5);
            let end = scale(add(chain.end[t.a], chain.end[t.b]), 0.5);
            link_enable.extend((0..k).map(|j| {
                enable[t.a * k + j]
                    && enable[t.b * k + j]
                    && !(shapes.labels[j].model.is_some() && geom::overlaps(&rest[j], head, end, r))
            }));
        }

        // ---- shear: each particle to the one a row up in the neighbouring chain, the first to its root's head
        let (mut sh, mut shh) = (Vec::new(), Vec::new());
        for &(ca, cb) in &pairs {
            for (x, y, cy) in [(ca, cb, cb), (cb, ca, ca)] {
                let (x, y) = (&chains[x], &chains[y]);
                for i in 0..x.len().min(y.len()) {
                    if par[x[i]].shear.min(par[y[i.saturating_sub(1)]].shear) <= 0.0 {
                        continue;
                    }
                    if i > 0 { sh.push((x[i], y[i - 1])) } else { shh.push((x[0], cy)) }
                }
            }
        }
        let shear = ordered(sh, false)
            .into_iter()
            .map(|(a, b)| Tie { a, b, d0: apart(a, b), k: par[a].shear.min(par[b].shear) })
            .collect();
        let shear_heads = ordered(shh, true)
            .into_iter()
            .map(|(a, c)| {
                let r = chains[c][0];
                Tie { a, b: c, d0: norm(sub(chain.end[a], chain.head[r])), k: par[a].shear.min(par[r].shear) }
            })
            .collect();

        // ---- the first frame: the rest shape carried rigidly by each chain's anchor
        let anchor: Vec<(usize, V3, M3)> = chains
            .iter()
            .map(|c| {
                let s = a_src[c[0]];
                let r = &input.rest_rot[s];
                (s, tmul_v(r, sub(chain.head[c[0]], input.rest_pos[s])), transpose(r))
            })
            .collect();
        let (mut x0, mut d0) = (vec![[0.0; 3]; n], vec![geom::EYE; n]);
        for (list, (s, local, back)) in chains.iter().zip(&anchor) {
            let q = input.src_quat[*s];
            let l = qdot(&q, &q).sqrt();
            let r = geom::quat_to_mat(q.map(|v| v / l));
            let d = mul(&r, back);
            let mut at = add(input.src_pos[*s], mul_v(&r, *local));
            for &i in list {
                at = add(at, mul_v(&d, sub(chain.end[i], chain.head[i])));
                x0[i] = at;
                d0[i] = d;
            }
        }

        // ---- the air and gravity on every substep
        let wind = match (&spec.wind, input.carrier.take()) {
            (None, None) => None,
            (w, c) => Some(Wind::new(&w.clone().unwrap_or_default(), c, fps)?),
        };
        let grid = np::arange(0.0, f as f64, 1.0);
        let row = |at: f64| {
            let t = at / fps;
            let fall = ((-9.81 * dt) * dt) * np::interp1(at.min((f - 1) as f64), &grid, &gravity);
            match &wind {
                None => Air { t, fall, ..Air::default() },
                Some(w) => Air { mean: w.mean_at(t), drift: w.displacement_at(t), t, carrier: w.carrier_at(t), fall },
            }
        };
        let mut still = row(0.0);
        still.mean = sub(still.mean, still.carrier); // the settle rides with the carrier: it is at rest there
        still.carrier = [0.0; 3];
        let mut air = Vec::with_capacity((f - 1) * substeps + 1);
        air.push(still);
        for k in 0..f - 1 {
            air.extend((1..=substeps).map(|i| row(k as f64 + i as f64 / substeps as f64)));
        }
        Ok(Model {
            frames: f,
            sources: s,
            dt,
            settle_steps: (spec.settle_s / dt) as usize,
            carry: chains.iter().map(|c| 1.0 - par[c[0]].inertia).collect(),
            bends: bones.iter().any(|b| b.bend_cos > -1.5),
            chain, chains, anchor, bones, shapes, shapes_total: shapes_total as usize, enable, links, link_mid, link_radius,
            link_enable, shear, shear_heads, x0, d0, wind, air, loop_at, input,
        })
    }

    /// The name of shape `k` (the floor is the last).
    pub fn label(&self, k: usize) -> String {
        let Some(l) = self.shapes.labels.get(k) else { return "floor".into() };
        match l.model {
            None => l.tag.clone(),
            Some(m) => format!("{}:{}", l.tag, self.input.spec.rig.bodies[m].bone.as_deref().unwrap_or("None")),
        }
    }
}
