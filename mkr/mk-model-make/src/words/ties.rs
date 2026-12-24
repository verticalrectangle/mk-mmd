//! The nearest point of a surface, as the Python's search picks it among equally near ones.
//!
//! `q, tri, bary, d2 = nearest_on(points, verts, tris)`: as `surface(verts, tris).closest(points)` (near.rs); but where
//! several triangles are as near (a point over an edge they share; the middle of her, with her left and her right as far
//! off) it is the one scipy's trees over the triangles' middles come to first.

use super::near::{Near, Surface, lanes};
use super::*;
use mk_shape::host::maker::Tree;
use std::cell::RefCell;
use std::sync::Arc;

pub const WORDS: &[Word] = &[("nearest_on", nearest_on)];

/// A surface, and in which order scipy's trees come to its triangles.
struct Search {
    surface: Surface,
    middles: Tree,
    /// Larger triangles before smaller ones by classes of a factor of two in size, each class as its own tree has it.
    place: Vec<u32>,
}

/// How many of the nearest middles are looked at first.
const FIRST: usize = 4;

impl Search {
    fn new(all: Vec<[DVec3; 3]>) -> Search {
        let middle: Vec<DVec3> = all.iter().map(|t| (t[0] + t[1] + t[2]) / 3.0).collect();
        // how far its corners reach from its middle
        let size: Vec<f64> = all.iter().zip(&middle).map(|(t, m)| t.iter().map(|v| lanes(v - m, v - m)).fold(0.0, f64::max).sqrt()).collect();
        let mut some: Vec<f64> = size.iter().copied().filter(|r| *r > 0.0).collect();
        some.sort_unstable_by(f64::total_cmp);
        let half = some.len() / 2;
        let scale = match some.len() {
            0 => 1.0,
            n if n % 2 == 1 => some[half],
            _ => (some[half - 1] + some[half]) / 2.0,
        };
        let mut classes = std::collections::BTreeMap::<i32, Vec<u32>>::new();
        for (i, r) in size.iter().enumerate() {
            classes.entry((r.max(scale / 64.0) / scale).log2().floor() as i32).or_default().push(i as u32);
        }
        let mut place = vec![0; all.len()];
        let mut next = 0;
        for class in classes.values().rev() {
            let tree = Tree::new(class.iter().map(|&i| middle[i as usize]).collect());
            for &i in tree.order() {
                place[class[i as usize] as usize] = next;
                next += 1;
            }
        }
        Search { surface: Surface::new(all), middles: Tree::new(middle), place }
    }

    fn nearest(&self, p: DVec3, guess: u32) -> (u32, Near) {
        let mut first = None;
        self.surface.closest(p, guess, lanes, |i, best| {
            let first = first.get_or_insert_with(|| self.middles.nearest(p, self.place.len().min(FIRST)));
            let turn = |i: u32| first.iter().position(|f| f.1 == i).unwrap_or(FIRST + self.place[i as usize] as usize);
            turn(i) < turn(best)
        })
    }
}

/// A surface and its trees.
struct Kept {
    verts: Vec<DVec3>,
    tris: Vec<[u32; 3]>,
    all: Arc<Search>,
}

/// A part asks for the same few surfaces (the body, a sleeve's own) again and again.
const KEEP: usize = 6;
thread_local! { static KEPT: RefCell<Vec<Kept>> = const { RefCell::new(Vec::new()) }; }

fn search_of(verts: Vec<DVec3>, tris: Vec<[u32; 3]>) -> Arc<Search> {
    KEPT.with_borrow_mut(|kept| {
        let k = match kept.iter().position(|k| k.tris == tris && k.verts == verts) {
            Some(i) => kept.remove(i),
            None => {
                let all = Search::new(tris.iter().map(|t| t.map(|v| verts[v as usize])).collect());
                kept.truncate(KEEP - 1);
                Kept { verts, tris, all: Arc::new(all) }
            }
        };
        let all = k.all.clone();
        kept.insert(0, k);
        all
    })
}

fn nearest_on(c: &Call) -> Res<Value> {
    c.only(&["points", "verts", "tris"])?;
    let (p, verts) = (points(c, 0, "points")?, points(c, 1, "verts")?);
    let tris = triangles(c, 2, "tris", verts.len())?;
    if tris.is_empty() {
        return Err(value_error("the surface has no triangles"));
    }
    let all = search_of(verts, tris);
    let near = all.surface.all(&p, |p, guess| all.nearest(p, guess));
    Ok(Value::tuple(vec![
        of_rows(near.iter().map(|n| n.1.q.to_array()).collect()),
        of_ints(near.iter().map(|n| n.0 as i64).collect()),
        of_rows(near.iter().map(|n| n.1.bary).collect()),
        of_floats(near.iter().map(|n| n.1.d2).collect()),
    ]))
}
