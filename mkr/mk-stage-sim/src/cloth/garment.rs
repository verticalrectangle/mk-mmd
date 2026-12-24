//! The garment on its simulated cloth: which of the cloth each of its points follows, where that takes it on every frame, and
//! its faces moved out of the model into a mesh of their own that plays those frames.

use super::solve::{Faces, Frames, normals};
use anyhow::{Result, ensure};
use glam::{DMat3, DVec3};
use mk_base::xf::{BVHTree, KDTree, Vector3};
use mk_build::garment::{bound_colours, lap_colours, laps};
use mk_scene::{AttributeData, Domain, MeshData};
use rayon::prelude::*;

/// Where a point of the garment is held: a triangle of the cloth, its shares of the corners, and how much it follows.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    pub corners: [u32; 3],
    pub shares: [f64; 3],
    pub follow: f64,
}

/// The cloth copy at rest, to bind to.
pub struct Rest {
    pub points: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    /// Each triangle's face, and each face's and vertex's side where the copy laps over itself (0 where it does not).
    faces: Vec<u32>,
    side: Vec<i64>,
    colours: Vec<i64>,
    pins: Vec<f32>,
    pub laps: usize,
}

fn small(p: DVec3) -> Vector3 {
    p.into()
}

fn tree(points: &[DVec3], t: &[[u32; 3]]) -> Result<BVHTree> {
    BVHTree::from_polygons(&points.iter().map(|p| small(*p)).collect::<Vec<_>>(), t, 0.0)
}

/// `p`, on the plane of a triangle, as shares of its corners.
fn shares(p: DVec3, t: [DVec3; 3]) -> [f64; 3] {
    let (u, v, w) = (t[1] - t[0], t[2] - t[0], p - t[0]);
    let (uu, uv, vv, wu, wv) = (u.dot(u), u.dot(v), v.dot(v), w.dot(u), w.dot(v));
    let k = uu * vv - uv * uv;
    if k.abs() < 1e-24 {
        return [1.0, 0.0, 0.0];
    }
    let (b, c) = ((vv * wu - uv * wv) / k, (uu * wv - uv * wu) / k);
    [1.0 - b - c, b, c]
}

/// The axes of a triangle.
fn axes(t: [DVec3; 3]) -> DMat3 {
    let x = (t[1] - t[0]).normalize_or_zero();
    let z = (t[1] - t[0]).cross(t[2] - t[0]).normalize_or_zero();
    DMat3::from_cols(x, z.cross(x), z)
}

impl Rest {
    pub fn new(points: Vec<DVec3>, faces: &Faces, pins: &[f32]) -> Rest {
        let free: Vec<bool> = pins.iter().map(|p| *p < 1.0).collect();
        let (pairs, colours) = match faces.k {
            4 => over::<4>(&points, faces, &free),
            _ => over::<3>(&points, faces, &free),
        };
        let most = |f: &[u32]| -> i64 {
            let of: Vec<i64> = f.iter().map(|&i| colours[i as usize]).collect();
            let count = |c: i64| of.iter().filter(|x| **x == c).count();
            of.iter().copied().fold(of[0], |m, c| if (count(c), -c) > (count(m), -m) { c } else { m })
        };
        let side = faces.iter().map(most).collect();
        let per = faces.k - 2;
        let triangles = faces.triangles();
        let of = (0..triangles.len()).map(|t| (t / per) as u32).collect();
        Rest { points, triangles, faces: of, side, colours, pins: pins.to_vec(), laps: pairs }
    }

    /// Binds a mesh's points (rest space of the copy) and its edges over them. On a copy that laps over itself each point
    /// follows its own side.
    pub fn bind(&self, points: &[DVec3], edges: &[[u32; 2]]) -> Result<Vec<Bound>> {
        let whole = tree(&self.points, &self.triangles)?;
        let hits: Vec<_> = points.par_iter().map(|p| whole.find_nearest(small(*p), None)).collect();
        ensure!(hits.iter().all(Option::is_some), "the cloth copy has no face to bind to");
        let mut hits: Vec<(u32, [f32; 3])> = hits.into_iter().flatten().map(|h| (h.index, h.location)).collect();
        let sides = self.colours.iter().copied().max().unwrap_or(0);
        if sides > 0 {
            let near = |(p, h): (&DVec3, &(u32, [f32; 3]))| p.distance(DVec3::from(h.1.map(f64::from))) < 0.002;
            let on: Vec<bool> = points.iter().zip(&hits).map(near).collect();
            let at: Vec<i64> = hits.iter().map(|h| self.side[self.faces[h.0 as usize] as usize]).collect();
            let own = bound_colours(points, edges, &on, &at);
            for side in 0..=sides {
                let here = |t: &usize| self.triangles[*t].iter().any(|&i| self.colours[i as usize] == side);
                let mine: Vec<usize> = (0..self.triangles.len()).filter(here).collect();
                if mine.is_empty() {
                    continue;
                }
                let part = tree(&self.points, &mine.iter().map(|&t| self.triangles[t]).collect::<Vec<_>>())?;
                hits.par_iter_mut().enumerate().filter(|(i, _)| own[*i] == side).for_each(|(i, h)| {
                    if let Some(hit) = part.find_nearest(small(points[i]), None) {
                        *h = (mine[hit.index as usize] as u32, hit.location);
                    }
                });
            }
        }
        // what a band holds keeps its skin's motion, the free cloth's share goes with the cloth
        let kd = KDTree::of_points(&self.points.iter().map(|p| small(*p)).collect::<Vec<_>>());
        let follow = |p: DVec3| {
            let near = kd.find_n(small(p), 3);
            let w: Vec<f64> = near.iter().map(|h| 1.0 / f64::from(h.distance).max(1e-6)).collect();
            let held: f64 = near.iter().zip(&w).map(|(h, w)| f64::from(self.pins[h.index as usize]) * w).sum();
            1.0 - held / w.iter().sum::<f64>()
        };
        let one = |(p, h): (&DVec3, &(u32, [f32; 3]))| {
            let corners = self.triangles[h.0 as usize];
            let at = shares(DVec3::from(h.1.map(f64::from)), corners.map(|i| self.points[i as usize]));
            Bound { corners, shares: at, follow: follow(*p) }
        };
        Ok(points.par_iter().zip(&hits).map(one).collect())
    }

    /// The triangle whose middle a piece rides: the nearest to its own middle.
    pub fn ride(&self, points: &[DVec3]) -> Result<[u32; 3]> {
        let middle = points.iter().sum::<DVec3>() / points.len().max(1) as f64;
        let hit = tree(&self.points, &self.triangles)?.find_nearest(small(middle), None);
        Ok(self.triangles[hit.map_or(0, |h| h.index as usize)])
    }

    /// A riding piece's points on a frame of the cloth: whole, as its triangle turned.
    pub fn ridden(&self, points: &[DVec3], corners: [u32; 3], cloth: &[DVec3], out: &mut Vec<DVec3>) {
        let (was, now) = (corners.map(|i| self.points[i as usize]), corners.map(|i| cloth[i as usize]));
        let turn = axes(now) * axes(was).transpose();
        let middle = |t: [DVec3; 3]| (t[0] + t[1] + t[2]) / 3.0;
        out.extend(points.iter().map(|p| middle(now) + turn * (*p - middle(was))));
    }
}

/// How many laps the copy has, and the colour of each of its vertices.
fn over<const K: usize>(points: &[DVec3], faces: &Faces, free: &[bool]) -> (usize, Vec<i64>) {
    let f: Vec<[i32; K]> = faces.iter().map(|f| std::array::from_fn(|k| f[k] as i32)).collect();
    let pairs = laps(points, &f, free, 0.02, 0.15);
    let colours = lap_colours(points, &f, &pairs);
    (pairs.len(), colours)
}

/// How much each vertex of the cloth is turned from its goal: its normal and the side it leads to its lowest neighbour.
fn turned(goal: &[DVec3], cloth: &[DVec3], t: &[[u32; 3]], to: &[u32]) -> Vec<DMat3> {
    let (a, b) = (normals(goal, t), normals(cloth, t));
    let stand = |p: &[DVec3], n: DVec3, i: usize| {
        let d = p[to[i] as usize] - p[i];
        let x = (d - n * d.dot(n)).normalize_or_zero();
        DMat3::from_cols(x, n.cross(x), n)
    };
    (0..goal.len())
        .map(|i| {
            let (was, now) = (stand(goal, a[i], i), stand(cloth, b[i], i));
            let sound = |m: &DMat3| m.determinant() > 0.5;
            if sound(&was) && sound(&now) { now * was.transpose() } else { DMat3::IDENTITY }
        })
        .collect()
}

/// The garment's points on each of `frames` of the cloth, from where the armature alone takes them (`carried`, a frame of
/// points for each): the cloth's own way from its goal, what stands off the cloth turned with it.
pub fn follow(bound: &[Bound], t: &[[u32; 3]], goal: &Frames, cloth: &Frames, frames: std::ops::Range<usize>, carried: &mut [Vec<DVec3>]) {
    let mut to = vec![u32::MAX; goal.n];
    for t in t {
        for k in 0..3 {
            let (i, j) = (t[k] as usize, t[(k + 1) % 3].min(t[(k + 2) % 3]));
            to[i] = to[i].min(j);
        }
    }
    to.iter_mut().zip(0..).filter(|(t, _)| **t == u32::MAX).for_each(|(t, i)| *t = i);
    carried.par_iter_mut().zip(frames).for_each(|(points, f)| {
        let (g, x) = (goal.frame(f), cloth.frame(f));
        let turns = turned(g, x, t, &to);
        for (p, b) in points.iter_mut().zip(bound).filter(|(_, b)| b.follow > 0.0) {
            let mut at = DVec3::ZERO;
            let mut foot = DVec3::ZERO;
            let mut turn = DMat3::ZERO;
            for (&i, w) in b.corners.iter().zip(b.shares) {
                at += x[i as usize] * w;
                foot += g[i as usize] * w;
                turn += turns[i as usize] * w;
            }
            *p = p.lerp(at + turn * (*p - foot), b.follow);
        }
    });
}

/// The faces `keep` picks as a mesh of their own, and which vertices of the whole they use. Shape keys go along when `keys`.
pub fn part(d: &MeshData, keep: &[bool], keys: bool) -> (MeshData, Vec<u32>) {
    let faces: Vec<usize> = (0..keep.len()).filter(|&f| keep[f]).collect();
    let corners: Vec<usize> = faces.iter().flat_map(|&f| d.face_offsets[f] as usize..d.face_offsets[f + 1] as usize).collect();
    let numbered = |n: usize, used: &mut dyn Iterator<Item = u32>| {
        let mut at = vec![u32::MAX; n];
        used.for_each(|i| at[i as usize] = 0);
        let mut ids = Vec::new();
        for (i, a) in at.iter_mut().enumerate().filter(|(_, a)| **a == 0) {
            *a = ids.len() as u32;
            ids.push(i as u32);
        }
        (at, ids)
    };
    let (vert, verts) = numbered(d.positions.len(), &mut corners.iter().map(|&c| d.corner_verts[c]));
    let (edge, edges) = numbered(d.edges.len(), &mut corners.iter().map(|&c| d.corner_edges[c]));
    let mut corner = vec![u32::MAX; d.corner_verts.len()];
    corners.iter().zip(0..).for_each(|(&c, i)| corner[c] = i);
    let mut face = vec![u32::MAX; keep.len()];
    faces.iter().zip(0..).for_each(|(&f, i)| face[f] = i);

    let mut face_offsets = vec![0u32];
    for &f in &faces {
        face_offsets.push(face_offsets[face_offsets.len() - 1] + d.face_offsets[f + 1] - d.face_offsets[f]);
    }
    let mut out = MeshData {
        positions: verts.iter().map(|&v| d.positions[v as usize]).collect(),
        edges: edges.iter().map(|&e| d.edges[e as usize].map(|v| vert[v as usize])).collect(),
        corner_verts: corners.iter().map(|&c| vert[d.corner_verts[c] as usize]).collect(),
        corner_edges: corners.iter().map(|&c| edge[d.corner_edges[c] as usize]).collect(),
        face_offsets,
        material_index: faces.iter().map(|&f| d.material_index[f]).collect(),
        corner_normals: corners.iter().filter_map(|&c| d.corner_normals.get(c).copied()).collect(),
        custom_normals: d.custom_normals,
        vertex_groups: d.vertex_groups.clone(),
        deform_offsets: vec![0],
        uv: d.uv.iter().map(|(n, uv)| (n.clone(), corners.iter().map(|&c| uv[c]).collect())).collect(),
        materials: d.materials.clone(),
        ..MeshData::default()
    };
    for (t, f) in d.triangles.iter().zip(&d.triangle_faces).filter(|(_, f)| keep[**f as usize]) {
        out.triangles.push(t.map(|c| corner[c as usize]));
        out.triangle_faces.push(face[*f as usize]);
    }
    for &v in &verts {
        let held = d.deform_offsets[v as usize] as usize..d.deform_offsets[v as usize + 1] as usize;
        out.deform_groups.extend_from_slice(&d.deform_groups[held.clone()]);
        out.deform_weights.extend_from_slice(&d.deform_weights[held]);
        out.deform_offsets.push(out.deform_groups.len() as u32);
    }
    if keys {
        out.shape_keys = d.shape_keys.iter().map(|(n, p)| (n.clone(), verts.iter().map(|&v| p[v as usize]).collect())).collect();
    }
    out.attributes = d.attributes.clone();
    for a in &mut out.attributes {
        let of: Vec<usize> = match a.domain {
            Domain::Point => verts.iter().map(|&v| v as usize).collect(),
            Domain::Edge => edges.iter().map(|&e| e as usize).collect(),
            Domain::Face => faces.clone(),
            Domain::Corner => corners.clone(),
        };
        fn take<T: Copy>(v: &mut Vec<T>, of: &[usize]) {
            *v = of.iter().map(|&i| v[i]).collect();
        }
        match &mut a.data {
            AttributeData::Float(v) => take(v, &of),
            AttributeData::Vector(v) => take(v, &of),
            AttributeData::Color(v) => take(v, &of),
            AttributeData::Pair(v) => take(v, &of),
            AttributeData::Int(v) => take(v, &of),
            AttributeData::Bool(v) => take(v, &of),
        }
    }
    (out, verts)
}

/// The number of the loose piece each picked face belongs to (joined over a vertex), and how many there are.
pub fn loose(d: &MeshData, keep: &[bool]) -> (Vec<u32>, usize) {
    let mut up: Vec<u32> = (0..d.positions.len() as u32).collect();
    fn top(up: &mut [u32], mut i: u32) -> u32 {
        while up[i as usize] != i {
            up[i as usize] = up[up[i as usize] as usize];
            i = up[i as usize];
        }
        i
    }
    let corners = |f: usize| &d.corner_verts[d.face_offsets[f] as usize..d.face_offsets[f + 1] as usize];
    let picked: Vec<usize> = (0..keep.len()).filter(|&f| keep[f]).collect();
    for &f in &picked {
        let a = top(&mut up, corners(f)[0]);
        for &v in &corners(f)[1..] {
            let b = top(&mut up, v);
            up[b as usize] = a;
        }
    }
    let (mut number, mut count) = (vec![u32::MAX; up.len()], 0);
    let mut out = vec![u32::MAX; keep.len()];
    for f in picked {
        let r = top(&mut up, corners(f)[0]) as usize;
        if number[r] == u32::MAX {
            number[r] = count;
            count += 1;
        }
        out[f] = number[r];
    }
    (out, count as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip of `n` quads along x, 0.1 m each.
    fn strip(n: u32) -> (Vec<DVec3>, Faces) {
        let points = (0..=n).flat_map(|i| [0.0, 0.1].map(|y| DVec3::new(f64::from(i) * 0.1, y, 0.0))).collect();
        (points, Faces { k: 4, corners: (0..n).flat_map(|i| [2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1]).collect() })
    }

    #[test]
    fn a_garment_goes_with_its_cloth_and_stays_where_the_cloth_stays() {
        let (points, faces) = strip(4);
        let rest = Rest::new(points.clone(), &faces, &vec![0.0; points.len()]);
        let garment = vec![DVec3::new(0.17, 0.04, 0.005), DVec3::new(0.31, 0.09, -0.002)];
        let bound = rest.bind(&garment, &[]).unwrap();
        let turn = DMat3::from_rotation_y(0.7);
        let moved: Vec<DVec3> = points.iter().map(|p| turn * *p + DVec3::Z).collect();
        let goal = Frames { n: points.len(), at: [points.clone(), points.clone()].concat() };
        let cloth = Frames { n: points.len(), at: [points, moved].concat() };
        let mut out = vec![garment.clone(), garment.clone()];
        follow(&bound, &rest.triangles, &goal, &cloth, 0..2, &mut out);
        for (i, p) in garment.iter().enumerate() {
            assert!(out[0][i].distance(*p) < 1e-6);
            assert!(out[1][i].distance(turn * *p + DVec3::Z) < 1e-6);
        }
    }

    #[test]
    fn a_split_mesh_keeps_every_face_once() {
        let at = |i: usize| [i as f32, (i * i) as f32, 0.0];
        let mut d = MeshData::from_faces((0..6).map(at).collect(), &[4, 3], vec![0, 1, 2, 3, 3, 4, 5]).unwrap();
        d.material_index = vec![0, 1];
        d.deform_offsets = vec![0; 7];
        let (a, of_a) = part(&d, &[true, false], false);
        let (b, of_b) = part(&d, &[false, true], false);
        assert_eq!((of_a, of_b), (vec![0, 1, 2, 3], vec![3, 4, 5]));
        assert_eq!((a.material_index, b.material_index), (vec![0], vec![1]));
        assert_eq!((a.triangles.len(), b.triangles.len()), (2, 1));
        assert_eq!(b.corner_verts, vec![0, 1, 2]);
        assert_eq!(b.positions[0], d.positions[3]);
        assert_eq!(b.edges.len(), 3);
    }
}
