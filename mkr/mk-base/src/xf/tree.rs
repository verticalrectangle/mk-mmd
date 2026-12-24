//! `BVHTree` and `KDTree` with mathutils' answers bit for bit, over mkr-rig's trees (`mkr_rig::xfbvh` states the rules).

use super::vector::Vector3;
use anyhow::{Result, bail, ensure};
use mkr_rig::xfbvh::{Bvh, FLT_MAX, Kd};

pub use mkr_rig::xfbvh::Hit;

/// Points and polygons to cast rays at and find the nearest surface of.
pub struct BVHTree {
    tree: Bvh,
    epsilon: f32,
}

impl BVHTree {
    /// Of polygons given as lists of vertex indices.
    pub fn from_polygons<P: AsRef<[u32]>>(vertices: &[Vector3], polygons: &[P], epsilon: f32) -> Result<Self> {
        let mut corners = Vec::with_capacity(polygons.iter().map(|p| p.as_ref().len()).sum());
        let mut offsets = Vec::with_capacity(polygons.len() + 1);
        offsets.push(0);
        for p in polygons {
            corners.extend_from_slice(p.as_ref());
            offsets.push(corners.len() as u32);
        }
        Self::from_flat(vertices, &corners, &offsets, epsilon)
    }

    /// Of polygons given flat (`polygons_tree`): `corners` every polygon's vertices in turn, `offsets` where each
    /// starts and, last, their count.
    pub fn from_flat(vertices: &[Vector3], corners: &[u32], offsets: &[u32], epsilon: f32) -> Result<Self> {
        ensure!(
            corners.iter().all(|&c| (c as usize) < vertices.len()),
            "BVHTree.FromPolygons: a polygon's vertex index out of range"
        );
        let triangles = offsets.windows(2).all(|w| w[1] - w[0] == 3);
        let tree = Bvh::from_polygons(bytemuck::cast_slice(vertices), (!triangles).then_some(offsets), corners, epsilon)?;
        Ok(BVHTree { tree, epsilon })
    }

    /// The first crossing of a ray within `distance` (None: however far).
    pub fn ray_cast(&self, origin: Vector3, direction: Vector3, distance: Option<f32>) -> Result<Option<Hit>> {
        self.no_sphere_cast()?;
        Ok(self.tree.ray_cast(origin.0, direction.0, distance.unwrap_or(FLT_MAX)))
    }

    /// The nearest point of the surface within `distance`.
    pub fn find_nearest(&self, point: Vector3, distance: Option<f32>) -> Option<Hit> {
        self.tree.find_nearest(point.0, distance.unwrap_or(FLT_MAX))
    }

    /// Every TRIANGLE within `distance` (a polygon's several each give a hit), in Blender's order.
    pub fn find_nearest_range(&self, point: Vector3, distance: f32) -> Vec<Hit> {
        let mut out = Vec::new();
        self.tree.find_nearest_range(point.0, distance, &mut out);
        out
    }

    /// Each ray's [`ray_cast`](Self::ray_cast), over the threads; `distance` one for all or one a ray.
    pub fn ray_cast_many(&self, origins: &[Vector3], directions: &[Vector3], distance: &[f32]) -> Result<Vec<Option<Hit>>> {
        self.no_sphere_cast()?;
        ensure!(origins.len() == directions.len(), "{} origins, {} directions", origins.len(), directions.len());
        per_query(distance, origins.len())?;
        Ok(self.tree.ray_cast_many(bytemuck::cast_slice(origins), bytemuck::cast_slice(directions), distance))
    }

    /// Each point's [`find_nearest`](Self::find_nearest), over the threads; `distance` one for all or one a point.
    pub fn find_nearest_many(&self, points: &[Vector3], distance: &[f32]) -> Result<Vec<Option<Hit>>> {
        per_query(distance, points.len())?;
        Ok(self.tree.find_nearest_many(bytemuck::cast_slice(points), distance))
    }

    fn no_sphere_cast(&self) -> Result<()> {
        if self.epsilon > 0.0 {
            bail!("BVHTree.ray_cast with epsilon > 0 (Blender's sphere cast) is not reproduced");
        }
        Ok(())
    }
}

fn per_query(distance: &[f32], n: usize) -> Result<()> {
    ensure!(distance.len() == 1 || distance.len() == n, "{} distances for {n} queries", distance.len());
    Ok(())
}

/// A point a [`KDTree`] found: its place, the index it was given, its distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KdHit {
    pub co: Vector3,
    pub index: i64,
    pub distance: f32,
}

/// Points to find the nearest of. Built whole (mathutils' `insert` one by one, then `balance`).
pub struct KDTree {
    tree: Kd,
    points: Vec<(Vector3, i64)>,
}

impl KDTree {
    /// Of points with the index each answers by.
    pub fn new(points: Vec<(Vector3, i64)>) -> Self {
        KDTree { tree: Kd::new(points.iter().map(|p| p.0.0).collect()), points }
    }

    /// Of points whose index is their place in the slice.
    pub fn of_points(points: &[Vector3]) -> Self {
        Self::new(points.iter().zip(0..).map(|(&p, i)| (p, i)).collect())
    }

    fn hit(&self, (slot, d2): (u32, f32)) -> KdHit {
        let (co, index) = self.points[slot as usize];
        KdHit { co, index, distance: d2.sqrt() }
    }

    pub fn find(&self, q: Vector3) -> Option<KdHit> {
        let mut out = Vec::with_capacity(1);
        self.tree.find_n(q.0, 1, &mut out);
        out.first().map(|&h| self.hit(h))
    }

    /// The nearest whose index `keep` takes.
    pub fn find_filtered(&self, q: Vector3, keep: impl Fn(i64) -> bool) -> Option<KdHit> {
        let mut out = Vec::new();
        let mut n = 1;
        loop {
            self.tree.find_n(q.0, n.min(self.points.len()), &mut out);
            if let Some(&h) = out.iter().find(|h| keep(self.points[h.0 as usize].1)) {
                return Some(self.hit(h));
            }
            if n >= self.points.len() {
                return None;
            }
            n *= 4;
        }
    }

    /// The `n` nearest (fewer where there are not so many), nearest first.
    pub fn find_n(&self, q: Vector3, n: usize) -> Vec<KdHit> {
        let mut out = Vec::with_capacity(n.min(self.points.len()));
        self.tree.find_n(q.0, n, &mut out);
        out.into_iter().map(|h| self.hit(h)).collect()
    }

    /// Every point within `radius`, nearest first (Blender's order among equal distances is not reproduced).
    pub fn find_range(&self, q: Vector3, radius: f32) -> Vec<KdHit> {
        let mut out = Vec::new();
        self.tree.find_range(q.0, radius, &mut out);
        out.into_iter().map(|h| self.hit(h)).collect()
    }

    /// Each point's [`find_n`](Self::find_n), over the threads.
    pub fn find_n_many(&self, points: &[Vector3], n: usize) -> Vec<Vec<KdHit>> {
        super::many::map(points, |&p| self.find_n(p, n))
    }
}
