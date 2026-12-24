//! The hands made from a mesh asset, `[body.hand] mesh` (`body_hand_mesh.py`, and what it uses of `body_hand.py`): a left
//! hand drawn by an artist, in its own placement and scale, open at the wrist. It is turned into the hand's frame by its own
//! joints, scaled so its middle finger, straight, reaches `length` from the wrist, subdivided, and its wrist end eased onto
//! the forearm's last ring. Its joints become the skeleton's finger joints (each tip moved out to the end of the skin its
//! last bone drives), its weights the hand's, and nail plates are cast on its fingertips.
//!
//! The asset, an .npz: `verts`, `face_flat`, `face_sizes` (the Catmull-Clark cage, one open boundary at the wrist),
//! `levels`, `joint_names`, `joints`, `bones` and `weights` (per cage vertex, over names of [`BONES`]).
//!
//! UVs: the palm's tile takes the back of the hand from the thumb's edge (u 0) to the little finger's (0.5) and the palm back
//! to the thumb's (1), v along the hand; a finger's tile u round the finger, v along its chain to the tip.

use crate::geom::{Chain, Ends, across, argmax, smoothstep, unit};
use crate::shape::hand_frame;
use crate::shell::{Kind, Shell, TILES, Wrist, fan, hit_first, open_loop, turned, vertex_normals};
use anyhow::{Context, Result, anyhow, bail, ensure};
use glam::{DMat3, DVec2, DVec3, dvec2};
use mk_base::np::{argsort, interp1, linspace, unwrap};
use mk_base::npz::{Data, parse_npz};
use mk_base::table::Table;
use mk_geo::geo::Faces;
use mk_geo::subdiv::{SubdivOpts, subdivide};
use mk_model_core::skeleton::{Landmarks, landmark};
use mk_model_core::spec::{Source, Spec};
use std::f64::consts::{PI, TAU};

pub const BONES: [&str; 17] = [
    "forearm", "wrist", "thumb0", "thumb1", "thumb2", "index1", "index2", "index3", "middle1", "middle2", "middle3", "ring1",
    "ring2", "ring3", "little1", "little2", "little3",
];
/// The parts of a hand, the palm first; a digit k (0..5) is part k + 1.
pub const PARTS: [&str; 6] = ["palm", "index", "middle", "ring", "little", "thumb"];
pub const DIGITS: usize = 5;
pub const THUMB: usize = 4;
/// The bones of each part, as a range of [`BONES`].
const PART_BONES: [std::ops::Range<usize>; 6] = [0..2, 5..8, 8..11, 11..14, 14..17, 2..5];
/// The wrist end eases onto the forearm's last ring over this distance along the hand.
const BLEND: f64 = 0.030;
/// u of the back and of the pad on a finger's tile.
pub const BACK_U: f64 = 0.125;
pub const FRONT_U: f64 = 0.625;
/// The forearm ends this far along the hand from the wrist joint.
pub const SEAM: f64 = -0.014;
/// The length the designed hand's shape numbers were drawn for.
const REF_LENGTH: f64 = 0.146;

/// A digit's joints, root to tip.
fn joints(digit: usize) -> [String; 4] {
    mk_model_core::skeleton::finger_joint_names(PARTS[digit + 1])
}

/// Where a nail plate lies.
#[derive(Clone, Copy, Debug)]
pub struct Nail {
    /// Along the last phalanx (share of its length).
    pub start: f64,
    pub end: f64,
    /// Its half width over the finger's.
    pub width: f64,
    /// Off the skin (m).
    pub lift: f64,
}

/// `[body.hand]`.
#[derive(Clone, Debug)]
pub struct Design {
    pub mesh: Source,
    /// Wrist joint to middle fingertip, the fingers straight.
    pub length: f64,
    /// The hand turns down this many degrees from the forearm's direction at rest.
    pub bend: f64,
    pub nail: Nail,
}

impl Design {
    pub fn read(spec: &Spec) -> Result<Design> {
        const KEYS: [&str; 15] = [
            "length", "palm", "bend", "mesh", "knuckles", "fingers", "width", "taper", "depth", "palm_depth", "split", "splay",
            "curl", "thumb", "nail",
        ];
        const MESH_KEYS: [&str; 4] = ["mesh", "length", "bend", "nail"];
        const NAIL_KEYS: [&str; 4] = ["start", "end", "width", "lift"];
        let tab = spec.table("body.hand");
        if let Some(k) = tab.keys().find(|k| !KEYS.contains(&k.as_str())) {
            bail!("[body.hand] has no key '{k}'; keys: {}", KEYS.join(", "));
        }
        let t = Table::new(&tab, "[body.hand]");
        let mesh = t.str("mesh", "")?;
        if mesh.is_empty() {
            bail!("[body.hand] without `mesh`: the hand drawn from its design keys is not ported yet");
        }
        let mut extra: Vec<&str> = tab.keys().map(String::as_str).filter(|k| !MESH_KEYS.contains(k)).collect();
        if !extra.is_empty() {
            extra.sort_unstable();
            bail!("[body.hand] {}: a mesh hand takes only {}", extra.join(", "), MESH_KEYS.join(", "));
        }
        let nail = spec.table("body.hand.nail");
        if let Some(k) = nail.keys().find(|k| !NAIL_KEYS.contains(&k.as_str())) {
            bail!("[body.hand.nail] has no key '{k}'; keys: {}", NAIL_KEYS.join(", "));
        }
        let n = Table::new(&nail, "[body.hand.nail]");
        Ok(Design {
            mesh: spec.source(mesh)?,
            length: t.f64("length", 0.140)?,
            bend: t.f64("bend", 6.0)?,
            nail: Nail { start: n.f64("start", 0.40)?, end: n.f64("end", 0.91)?, width: n.f64("width", 0.64)?, lift: n.f64("lift", 0.0003)? },
        })
    }
}

/// A row of weights over [`BONES`].
pub type Row = [f64; BONES.len()];

/// The hand's mesh in model space at the left wrist.
#[derive(Clone, Debug)]
pub struct Placed {
    pub verts: Vec<DVec3>,
    pub faces: Faces,
    pub weights: Vec<Row>,
    /// The open boundary's vertices in order round it.
    pub seam: Vec<u32>,
    /// Every digit's joints, root to tip.
    pub chains: [[DVec3; 4]; DIGITS],
    /// Along the hand, across it towards the little finger, out of the palm.
    pub frame: [DVec3; 3],
    pub wrist: DVec3,
}

impl Placed {
    pub fn landmarks(&self) -> Vec<(String, DVec3)> {
        self.chains.iter().enumerate().flat_map(|(d, c)| joints(d).map(|j| j + ".L").into_iter().zip(*c)).collect()
    }
}

/// An asset's text column.
pub fn names(a: &mk_base::npz::Array) -> Result<&[String]> {
    match &a.data {
        Data::Text(v) => Ok(v),
        _ => bail!("the array does not hold names"),
    }
}

/// Places the asset at the left wrist of `land`.
pub fn place(land: &Landmarks, design: &Design) -> Result<Placed> {
    let path = &design.mesh;
    let bytes = path.read()?.ok_or_else(|| anyhow!("[body.hand] mesh: {path} does not exist"))?;
    let file = parse_npz(&bytes).with_context(|| format!("hand mesh {path}"))?;
    let get = |k: &str| file.get(k).ok_or_else(|| anyhow!("hand mesh {path}: missing {k}"));

    let at = |name: &str| -> Result<DVec3> {
        let i = names(get("joint_names")?)?.iter().position(|n| n == name);
        let i = i.ok_or_else(|| anyhow!("hand mesh {path}: joints missing: {name}"))?;
        Ok(DVec3::from_array(get("joints")?.rows::<3>()?[i]))
    };
    let wrist = at("wrist")?;
    let mut chains = [[DVec3::ZERO; 4]; DIGITS];
    for (d, chain) in chains.iter_mut().enumerate() {
        for (p, j) in chain.iter_mut().zip(joints(d)) {
            *p = at(&j)?;
        }
    }
    let cage: Vec<DVec3> = get("verts")?.rows::<3>()?.into_iter().map(DVec3::from_array).collect();
    let columns = names(get("bones")?)?;
    let columns: Vec<usize> = columns
        .iter()
        .map(|b| BONES.iter().position(|x| x == b).ok_or_else(|| anyhow!("hand mesh {path}: unknown bones {b} (bones: {})", BONES.join(", "))))
        .collect::<Result<_>>()?;
    let w = get("weights")?;
    let given = w.f64()?;
    let rows = given.chunks_exact(columns.len().max(1));
    ensure!(
        w.shape == [cage.len(), columns.len()] && rows.clone().all(|r| (r.iter().sum::<f64>() - 1.0).abs() < 1e-4),
        "hand mesh {path}: weights must be (verts, bones), every row summing to one"
    );
    let faces = faces(get("face_flat")?, get("face_sizes")?)?;
    let levels = get("levels")?.i64()?[0] as usize;
    let fine = subdivide(&cage, &faces, levels, SubdivOpts::default())?;
    let mut weights = vec![[0.0; BONES.len()]; fine.verts.len()];
    for (c, &bone) in columns.iter().enumerate() {
        let column: Vec<f64> = rows.clone().map(|r| r[c]).collect();
        for (row, w) in weights.iter_mut().zip(fine.apply(&column, true)?) {
            row[bone] = w;
        }
    }

    // every tip moved along its last bone to the farthest point of the skin that bone drives
    let owner: Vec<usize> = weights.iter().map(|w| argmax(*w).unwrap()).collect();
    for (d, chain) in chains.iter_mut().enumerate() {
        let last = PART_BONES[d + 1].end - 1;
        let dir = unit(chain[3] - chain[2]);
        let reach = owner.iter().zip(&fine.verts).filter(|(o, _)| **o == last).map(|(_, v)| (*v - chain[2]).dot(dir));
        let reach = reach.reduce(f64::max).ok_or_else(|| anyhow!("hand mesh: no skin follows {}", BONES[last]))?;
        chain[3] = chain[2] + dir * reach;
    }
    let along = unit(chains[1][0] - wrist);
    let side = across(chains[3][0] - chains[0][0], along);
    let palm = -along.cross(side);
    ensure!(
        chains.iter().map(|c| (c[3] - c[0]).dot(palm)).sum::<f64>() > 0.0,
        "the hand mesh is not a left hand resting with its digits a little curled: they lean away from its palm"
    );
    let middle = chains[1];
    let straight = middle[0].distance(wrist) + middle.windows(2).map(|w| w[1].distance(w[0])).sum::<f64>();
    let scale = design.length / straight;
    let frame = hand_frame(land, design.bend)?;
    let turn = DMat3::from_cols_array_2d(&frame.map(|v| v.to_array())) * DMat3::from_cols(along, side, palm).transpose();
    let to = landmark(land, "wrist.L")?;
    let put = |p: DVec3| to + turn * (p - wrist) * scale;
    let seam = open_loop(&fine.faces)?;
    Ok(Placed {
        verts: fine.verts.into_iter().map(put).collect(), faces: fine.faces, weights, seam, chains: chains.map(|c| c.map(put)), frame,
        wrist: to,
    })
}

/// Faces from an asset's flat list and sizes.
pub fn faces(flat: &mk_base::npz::Array, sizes: &mk_base::npz::Array) -> Result<Faces> {
    let mut end = 0;
    let ends = sizes.i64()?.into_iter().map(|n| {
        end += n as u32;
        end
    });
    let ends: Vec<u32> = ends.collect();
    let flat: Vec<u32> = flat.i64()?.into_iter().map(|v| v as u32).collect();
    ensure!(ends.last().copied().unwrap_or(0) as usize == flat.len(), "face_sizes do not add up to face_flat");
    Ok(Faces { flat, ends })
}

/// What the weights and the texture need of the hand's skin.
#[derive(Clone, Debug)]
pub struct Info {
    pub weights: Vec<Row>,
    /// Every vertex's place along the hand from the wrist joint.
    pub along: Vec<f64>,
    /// The palm's tile: v runs from `palm.0` to `palm.1` along the hand.
    pub palm: (f64, f64),
    /// u of the four fingers' knuckles on the palm's side.
    pub knuckle_u: [f64; 4],
    /// The knuckles' places along the hand.
    pub knuckle: [f64; 4],
    /// Lengths of every digit's three bones, and of its tile.
    pub bones: [[f64; 3]; DIGITS],
    pub length: [f64; DIGITS],
}

/// Values round the forearm, by angle.
struct Round {
    order: Vec<usize>,
    knots: Vec<f64>,
}

impl Round {
    fn new(angles: &[f64]) -> Round {
        let order = argsort(angles);
        let first = angles[order[0]];
        let last = angles[order[order.len() - 1]];
        let knots = [last - TAU].into_iter().chain(order.iter().map(|&i| angles[i])).chain([first + TAU]).collect();
        Round { order, knots }
    }

    /// The values of the knots, the first and the last again beyond the turn.
    fn values(&self, of: impl Fn(usize) -> f64) -> Vec<f64> {
        let (first, last) = (self.order[0], self.order[self.order.len() - 1]);
        [last].iter().chain(&self.order).chain([&first]).map(|&i| of(i)).collect()
    }

    fn at(&self, values: &[f64], angle: f64) -> f64 {
        interp1(angle, &self.knots, values)
    }
}

/// Eases the wrist end onto the forearm's ring: the seam's points move onto the ring's (paired in order round the forearm,
/// the turn that moves them least), every vertex by the seam's move at its angle, fading out along the hand. Gives the seam
/// in the ring's order.
fn ease_onto(verts: &mut [DVec3], seam: &[u32], along: &[f64], wrist: &Wrist) -> Result<Vec<u32>> {
    let ring = &wrist.ring;
    let m = ring.len();
    ensure!(seam.len() == m, "the hand mesh's seam has {} points, the forearm's last ring {m}", seam.len());
    let mut seam = seam.to_vec();
    let angles = |seam: &[u32], verts: &[DVec3]| -> Vec<f64> { seam.iter().map(|&v| wrist.angle(verts[v as usize])).collect() };
    // the ring's points grow with the angle: turn the same way
    if unwrap(&angles(&seam, verts)).windows(2).map(|w| (w[1] - w[0]).sin()).sum::<f64>() < 0.0 {
        seam.reverse();
    }
    let off = |k: usize| (0..m).map(|i| ring[i].distance(verts[seam[(i + k) % m] as usize])).sum::<f64>();
    let turn = argmax((0..m).map(|k| -off(k))).unwrap();
    seam.rotate_left(turn);
    let gap = ring.iter().zip(&seam).map(|(r, &v)| r.distance(verts[v as usize])).fold(0.0, f64::max);
    ensure!(
        gap <= 0.015,
        "the hand mesh's wrist is {:.0} mm off the forearm's last ring: check its joints and [body.hand] length",
        gap * 1000.0
    );
    let round = Round::new(&angles(&seam, verts));
    let moves = [0, 1, 2].map(|c| round.values(|i| ring[i][c] - verts[seam[i] as usize][c]));
    let start = round.values(|i| along[seam[i] as usize]);
    for (v, along) in verts.iter_mut().zip(along) {
        let a = wrist.angle(*v);
        let fade = 1.0 - smoothstep((along - round.at(&start, a)) / BLEND);
        if fade > 0.0 {
            *v += fade * DVec3::from_array([0, 1, 2].map(|c| round.at(&moves[c], a)));
        }
    }
    for (r, &v) in ring.iter().zip(&seam) {
        verts[v as usize] = *r;
    }
    Ok(seam)
}

/// The palm's width and middle by slices along the hand.
#[derive(Default)]
struct Palm {
    at: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    middle: Vec<f64>,
}

impl Palm {
    fn new(local: &[DVec3], part: &[usize], (start, end): (f64, f64)) -> Palm {
        const STEP: f64 = 0.002;
        let n = ((end - start) / STEP).ceil().max(0.0) as usize;
        let delta = (start + STEP) - start;
        let mut out = Palm::default();
        let palm: Vec<DVec3> = local.iter().zip(part).filter(|(_, p)| **p == 0).map(|(l, _)| *l).collect();
        for e in (0..n).map(|i| start + i as f64 * delta) {
            let slice = palm.iter().filter(|l| l.x >= e && l.x < e + STEP);
            let none = (0, DVec3::INFINITY, DVec3::NEG_INFINITY);
            let (count, lo, hi) = slice.fold(none, |(n, lo, hi), l| (n + 1, lo.min(*l), hi.max(*l)));
            if count >= 4 {
                out.at.push(e + 0.001);
                out.lo.push(lo.y);
                out.hi.push(hi.y);
                out.middle.push(0.5 * (lo.z + hi.z));
            }
        }
        out
    }

    /// The u columns of a place on the back and on the palm's side.
    fn columns(&self, along: f64, across: f64) -> [f64; 2] {
        let (lo, hi) = (interp1(along, &self.at, &self.lo), interp1(along, &self.at, &self.hi));
        let t = ((across - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
        [0.5 * t, 1.0 - 0.5 * t]
    }
}

/// u round a digit's chain at a point: [`BACK_U`] on the back, [`FRONT_U`] on the pad.
fn digit_u(p: DVec3, path: &Chain, s: f64, [_, r, n]: [DVec3; 3], thumb: bool) -> f64 {
    let t = unit(path.tangent(s));
    let q = p - path.point(s);
    let (eu, ev) = if thumb { thumb_axes(t, r, n) } else { across_out(t, r, n) };
    let phi = (-q.dot(ev)).atan2(-q.dot(eu));
    ((phi - 0.25 * PI) / TAU).rem_euclid(1.0)
}

/// Across a finger towards the little one, and out of the palm, both across its tangent.
fn across_out(t: DVec3, r: DVec3, n: DVec3) -> (DVec3, DVec3) {
    let eu = across(r, t);
    (eu, unit(n - t.dot(n) * t - n.dot(eu) * eu))
}

/// The same for the thumb, whose pad faces the palm and the fingers.
fn thumb_axes(t: DVec3, r: DVec3, n: DVec3) -> (DVec3, DVec3) {
    let ev = across(unit(r + n), t);
    (ev.cross(t), ev)
}

/// The fingertips drawn out into claws (`[body] claws.point`): over the end of a digit's last bone the skin comes in towards
/// the bone line and runs on `point` metres past the tip, curling a little towards the palm.
fn claw_points(verts: &mut [DVec3], chains: &[[DVec3; 4]; DIGITS], member: &[[f64; 6]], s: &[[f64; DIGITS]], out: DVec3, point: f64) {
    const START: f64 = 0.45;
    const THIN: f64 = 0.85;
    for (d, c) in chains.iter().enumerate() {
        let length = c[3].distance(c[2]);
        let dir = (c[3] - c[2]) / length;
        let s3 = c[0].distance(c[1]) + c[1].distance(c[2]);
        for (v, (m, s)) in verts.iter_mut().zip(member.iter().zip(s)) {
            let t = (s[d] - s3) / length;
            if m[d + 1] > 0.5 && t > START {
                let w = smoothstep((t - START) / (1.0 - START));
                let q = *v - c[2];
                let along = q.dot(dir);
                let radial = q - along * dir;
                *v = c[2] + (along + point * w * w) * dir + radial * (1.0 - THIN * w) + unit(out) * (0.3 * point * w * w * w);
            }
        }
    }
}

/// The left hand on the forearm's end, and its nail plates (index, middle, ring, little, thumb).
pub fn shells(placed: &Placed, design: &Design, wrist: &Wrist, nails: bool, claw: f64) -> Result<(Shell, Info, Vec<Shell>)> {
    let Placed { faces, weights, chains, frame, .. } = placed;
    let [a, r, n] = *frame;
    let mut verts = placed.verts.clone();
    let along: Vec<f64> = verts.iter().map(|v| (*v - placed.wrist).dot(a)).collect();
    let seam = ease_onto(&mut verts, &placed.seam, &along, wrist)?;

    let local: Vec<DVec3> = verts.iter().map(|v| *v - placed.wrist).map(|q| DVec3::new(q.dot(a), q.dot(r), q.dot(n))).collect();
    let member: Vec<[f64; 6]> = weights.iter().map(|w| PART_BONES.map(|b| w[b].iter().sum())).collect();
    let part: Vec<usize> = member.iter().map(|m| argmax(*m).unwrap()).collect();
    let paths = chains.map(|c| Chain::new(c.to_vec(), 0.004));
    let s: Vec<[f64; DIGITS]> = verts.iter().map(|v| std::array::from_fn(|d| paths[d].nearest(*v, Ends::Open))).collect();
    let length: [f64; DIGITS] = std::array::from_fn(|d| {
        part.iter().zip(&s).filter(|(p, _)| **p == d + 1).map(|(_, s)| s[d]).fold(f64::NEG_INFINITY, f64::max)
    });

    // ---- the tiles' coordinates
    let start = seam.iter().map(|&v| local[v as usize].x).sum::<f64>() / seam.len() as f64;
    let end = local.iter().zip(&part).filter(|(_, p)| **p == 0).map(|(l, _)| l.x).fold(f64::NEG_INFINITY, f64::max);
    let palm = Palm::new(&local, &part, (start, end));
    let on_tile = |v: usize, p: usize| -> DVec2 {
        let l = local[v];
        if p == 0 {
            let [back, front] = palm.columns(l.x, l.y);
            let u = if l.z < interp1(l.x, &palm.at, &palm.middle) { back } else { front };
            return dvec2(u, ((l.x - start) / (end - start)).clamp(0.0, 1.0));
        }
        let d = p - 1;
        dvec2(digit_u(verts[v], &paths[d], s[v][d], *frame, d == THUMB), (s[v][d] / length[d]).clamp(0.0, 1.0))
    };
    let mut uv = Vec::with_capacity(faces.flat.len());
    for f in faces.iter() {
        let share: [f64; 6] = std::array::from_fn(|p| f.iter().map(|&v| member[v as usize][p]).sum());
        let p = argmax(share).unwrap();
        let first = uv.len();
        uv.extend(f.iter().map(|&v| on_tile(v as usize, p)));
        let face = &mut uv[first..];
        let (lo, hi) = face.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), t| (lo.min(t.x), hi.max(t.x)));
        // a face across the tile's seam holds its far corners at the seam
        for t in face {
            if hi - lo > 0.5 && t.x < 0.5 {
                t.x = 1.0;
            }
            *t = TILES[p].place(*t);
        }
    }
    let knuckle: [f64; 4] = std::array::from_fn(|f| (chains[f][0] - placed.wrist).dot(a));
    // the palm is whole just before the knuckles
    let whole = knuckle.into_iter().fold(f64::INFINITY, f64::min) - 0.004;
    let knuckle_u = std::array::from_fn(|f| palm.columns(whole, (chains[f][0] - placed.wrist).dot(r))[1]);
    if claw > 0.0 {
        claw_points(&mut verts, chains, &member, &s, n, claw);
    }

    let info = Info {
        weights: weights.clone(),
        along: local.iter().map(|l| l.x).collect(),
        palm: (start, end),
        knuckle_u,
        knuckle,
        bones: std::array::from_fn(|d| [0, 1, 2].map(|i| paths[d].lengths[i])),
        length,
    };
    let mut plates = Vec::new();
    if nails {
        let normals = vertex_normals(&verts, faces);
        let owner: Vec<usize> = weights.iter().map(|w| argmax(*w).unwrap()).collect();
        let behind = 0.03 * design.length / REF_LENGTH;
        for (d, path) in paths.iter().enumerate() {
            let last = PART_BONES[d + 1].end - 1;
            let mine = faces.iter().filter(|f| f.iter().any(|&v| owner[v as usize] == last));
            let tris: Vec<[u32; 3]> = mine.flat_map(fan).collect();
            let axes = |t| if d == THUMB { thumb_axes(t, r, n) } else { across_out(t, r, n) };
            plates.push(nail_plate(d, path, axes, &verts, &normals, &tris, &design.nail, behind)?);
        }
    }
    let ext = seam.iter().zip(&wrist.ids).map(|(&v, &j)| (v, wrist.shell, j)).collect();
    Ok((Shell { kind: Kind::Hand, verts, faces: faces.clone(), uv, ext, material: 0 }, info, plates))
}

const NAIL_ROWS: [f64; 10] = [0.0, 0.04, 0.10, 0.20, 0.35, 0.55, 0.72, 0.85, 0.94, 1.0];
/// The plate's outline: a rounded cuticle, an almond tip.
const NAIL_SHAPE: [f64; 10] = [0.50, 0.74, 0.88, 0.96, 1.0, 1.0, 0.95, 0.84, 0.64, 0.34];
const NAIL_COLUMNS: usize = 7;

/// A nail plate on the back of a fingertip: rows from the cuticle to the free edge along the last phalanx, each a row of
/// points cast onto the skin from `behind` metres off the chain and lifted off it; its faces look away from the finger.
#[allow(clippy::too_many_arguments)]
fn nail_plate(
    digit: usize, path: &Chain, axes: impl Fn(DVec3) -> (DVec3, DVec3), verts: &[DVec3], normals: &[DVec3], tris: &[[u32; 3]],
    nail: &Nail, behind: f64,
) -> Result<Shell> {
    let part = PARTS[digit + 1];
    let (s3, l3) = (path.s[2], path.lengths[2]);
    let mut out = Vec::with_capacity(NAIL_ROWS.len() * NAIL_COLUMNS);
    for (t, shape) in NAIL_ROWS.into_iter().zip(NAIL_SHAPE) {
        let s = s3 + l3 * (nail.start + (nail.end - nail.start) * t);
        let c = path.point(s);
        let (eu, ev) = axes(unit(path.tangent(s)));
        let reach = |dir: DVec3| hit_first(c, dir, verts, tris).map(|h| h.t);
        let (Some(one), Some(other)) = (reach(eu), reach(-eu)) else {
            bail!("hand mesh: the {part}'s last bone does not run inside its skin")
        };
        let half = 0.5 * (one + other) * nail.width * shape;
        for x in linspace(-1.0, 1.0, NAIL_COLUMNS) {
            let from = c + x * half * eu - behind * ev;
            let h = hit_first(from, ev, verts, tris).ok_or_else(|| anyhow!("the {part} nail does not land on the fingertip"))?;
            let normal: DVec3 = tris[h.tri].iter().zip(h.at).map(|(&v, w)| normals[v as usize] * w).sum();
            out.push(from + h.t * ev + unit(normal) * nail.lift);
        }
    }
    let w = NAIL_COLUMNS as u32;
    let mut faces: Faces = (0..NAIL_ROWS.len() as u32 - 1)
        .flat_map(|r| (0..w - 1).map(move |c| r * w + c).map(move |i| [i, i + 1, i + w + 1, i + w]))
        .collect();
    let f = &faces[faces.len() / 2];
    let at = |i: usize| out[f[i] as usize];
    let normal = (at(1) - at(0)).cross(at(3) - at(0));
    if normal.dot(-axes(unit(path.tangent(s3 + 0.5 * l3))).1) < 0.0 {
        faces = turned(&faces, &vec![DVec2::ZERO; faces.flat.len()]).0;
    }
    let uv = vec![DVec2::splat(0.5); faces.flat.len()];
    Ok(Shell { kind: Kind::Nail(digit), verts: out, faces, uv, ext: Vec::new(), material: 1 })
}
