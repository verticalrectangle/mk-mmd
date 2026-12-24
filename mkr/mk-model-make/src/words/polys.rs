//! Lists of faces, each the places of its corners among the vertices; what has a row a corner (uv) has them face after face.
//!
//! - `face_normals(v, faces)`: each face's normal, as long as twice its area. `face_means(a, faces)`: the mean of the rows
//!   of `a` at its corners. `corner_sums(n, faces, a)`: for each of `n` vertices the sum of the rows of `a` its faces have.
//! - `n, edges, corners = pseudo_normals(v, tris, flip)`: of triangles the unit normals (turned over with `flip`), for each
//!   the sums of the normals of the faces at the edge opposite each corner (t, 3, 3), for each vertex the sum of the normals
//!   round it, each times its face's angle there.
//! - `e, i, n = edges_of(tris)`: the edges (e, 2) of triangles, each once, lower vertex first and in order; for the edges
//!   01, then 12, then 20 of all triangles which of them it is; how many triangles each has.
//! - `t, ends, at = clipped(f, tris)`: triangles cut along f == 0, the side of f >= 0 kept, winding kept: a new corner c is
//!   number len(f) + c and lies `at[c]` of the way from vertex ends[c, 0] to ends[c, 1].
//! - `places(p)`: for each row of numbers which of the different rows it is, these in order.
//! - `relaxed(p, pairs, passes, lam)`: every pass moves each place `lam` of the way to the mean of those it is paired with.
//! - `t, i = fan_triangles(faces)`: the triangles from each face's first corner, and the face each is of.
//! - `q, n = four_corners(faces)`: (faces, 4) corners, a triangle's last one twice, and how many each has.
//! - `faces, uv, mats = picked(faces, leave, uv, mats)`: the faces with `leave` -1 whole, those of 0 to 3 without that
//!   corner, those of -2 not at all.
//! - `faces, uv, mats = welded(faces, to, uv, mats)`: vertex i is now `to[i]`: a corner that repeats the next one goes, a face
//!   with fewer than three left, or one twice, too.
//! - `renumbered(faces, to)`: corner i is `to[i]`.
//! - `capped(w, k, floor)`: weights (n, bones): of every row the `k` largest, those not under `floor`, brought to a sum of 1.

use super::*;
use mk_geo::geo::Faces;
use rayon::prelude::*;

pub const WORDS: &[Word] = &[
    ("face_normals", face_normals), ("face_means", face_means), ("corner_sums", corner_sums), ("fan_triangles", fan_triangles),
    ("four_corners", four_corners), ("picked", picked), ("welded", welded), ("renumbered", renumbered), ("capped", capped),
    ("pseudo_normals", pseudo_normals), ("edges_of", edges_of), ("relaxed", relaxed), ("clipped", clipped),
    ("places", places),
];

/// Faces whose corners are all under `n`.
fn faces(c: &Call, i: usize, n: usize) -> Res<Faces> {
    let f = value::faces(c.need(i, "faces")?, "faces").map_err(failed)?;
    match f.flat.iter().find(|v| **v as usize >= n) {
        Some(v) => Err(value_error(format!("faces: there is no vertex {v} among {n}"))),
        None => Ok(f),
    }
}

fn listed(f: Faces) -> Value {
    f.iter().map(|f| Value::tuple(f.iter().map(|v| (*v as i64).into()).collect())).collect::<Vec<_>>().into()
}

/// A table's numbers and how many a row has.
fn table(c: &Call, i: usize, name: &str) -> Res<(Vec<f64>, usize)> {
    let a = array(c, i, name)?;
    match *a.shape() {
        [_, k] if k > 0 => Ok((a.to_floats(), k)),
        _ => Err(value_error(format!("{name}: rows are needed, not an array of shape {:?}", a.shape()))),
    }
}

/// In numpy's order: one after the other up to 8, from there on 8 sums side by side; enough for rows under 128.
fn sum(v: impl ExactSizeIterator<Item = f64> + Clone) -> f64 {
    let whole = v.len() / 8 * 8;
    if whole == 0 {
        return v.fold(0.0, |a, b| a + b);
    }
    let mut s = [0.0; 8];
    v.clone().take(whole).enumerate().for_each(|(i, x)| s[i % 8] += x);
    v.skip(whole).fold((s[0] + s[1]) + (s[2] + s[3]) + ((s[4] + s[5]) + (s[6] + s[7])), |a, b| a + b)
}

fn face_normals(c: &Call) -> Res<Value> {
    c.only(&["v", "faces"])?;
    let v = points(c, 0, "v")?;
    let f = faces(c, 1, v.len())?;
    let normal = |f: &[u32]| {
        let n = f.len();
        let of = |a: usize, b: usize| {
            sum((0..n).map(|i| {
                let (p, q) = (v[f[i] as usize], v[f[(i + 1) % n] as usize]);
                (p[a] - q[a]) * (p[b] + q[b])
            }))
        };
        [of(1, 2), of(2, 0), of(0, 1)]
    };
    Ok(of_rows(f.iter().map(normal).collect()))
}

fn face_means(c: &Call) -> Res<Value> {
    c.only(&["a", "faces"])?;
    let (a, k) = table(c, 0, "a")?;
    let f = faces(c, 1, a.len() / k)?;
    let mut out = vec![0.0; f.len() * k];
    for (row, f) in out.chunks_exact_mut(k).zip(f.iter()) {
        for v in f {
            row.iter_mut().zip(&a[*v as usize * k..]).for_each(|(r, x)| *r += x);
        }
        row.iter_mut().for_each(|r| *r /= f.len() as f64);
    }
    Ok(Array::floats(out, &[f.len(), k]).value())
}

fn corner_sums(c: &Call) -> Res<Value> {
    c.only(&["n", "faces", "a"])?;
    let n = c.need(0, "n")?.need_whole("n")?.max(0) as usize;
    let f = faces(c, 1, n)?;
    let (a, k) = table(c, 2, "a")?;
    if a.len() / k != f.len() {
        return Err(value_error(format!("a: {} rows for {} faces", a.len() / k, f.len())));
    }
    let mut out = vec![0.0; n * k];
    for (f, row) in f.iter().zip(a.chunks_exact(k)) {
        for v in f {
            out[*v as usize * k..].iter_mut().zip(row).for_each(|(r, x)| *r += x);
        }
    }
    Ok(Array::floats(out, &[n, k]).value())
}

fn fan_triangles(c: &Call) -> Res<Value> {
    c.only(&["faces"])?;
    let f = faces(c, 0, usize::MAX)?;
    let (mut tris, mut of) = (Vec::new(), Vec::new());
    for (i, f) in f.iter().enumerate() {
        for k in 1..f.len().saturating_sub(1) {
            tris.extend([f[0], f[k], f[k + 1]].map(i64::from));
            of.push(i as i64);
        }
    }
    let n = of.len();
    Ok(Value::tuple(vec![Array::ints(tris, &[n, 3]).value(), of_ints(of)]))
}

fn four_corners(c: &Call) -> Res<Value> {
    c.only(&["faces"])?;
    let f = faces(c, 0, usize::MAX)?;
    if f.iter().any(|f| f.is_empty()) {
        return Err(value_error("faces: one has no corner"));
    }
    let q = f.iter().flat_map(|f| (0..4).map(|k| f[k.min(f.len() - 1)] as i64)).collect();
    Ok(Value::tuple(vec![Array::ints(q, &[f.len(), 4]).value(), of_ints(f.iter().map(|f| f.len() as i64).collect())]))
}

/// Faces with the rows of their corners and their materials, as they come.
struct Pile {
    uv: Vec<[f64; 2]>,
    mats: Vec<i64>,
    faces: Faces,
    out_uv: Vec<[f64; 2]>,
    out_mats: Vec<i64>,
}

impl Pile {
    fn new(c: &Call, f: &Faces) -> Res<Pile> {
        let (uv, mats) = (rows::<2>(c, 2, "uv")?, array(c, 3, "mats")?.to_ints());
        if uv.len() != f.flat.len() || mats.len() != f.len() {
            return Err(value_error(format!("{} corners and {} faces have {} uv and {} materials", f.flat.len(), f.len(), uv.len(), mats.len())));
        }
        Ok(Pile { uv, mats, faces: Faces::default(), out_uv: Vec::new(), out_mats: Vec::new() })
    }
    /// Face `i` with these of its corners (places in the flat list) and vertices.
    fn add(&mut self, i: usize, corners: impl Iterator<Item = (usize, u32)> + Clone) {
        self.faces.push(corners.clone().map(|c| c.1));
        self.out_uv.extend(corners.map(|c| self.uv[c.0]));
        self.out_mats.push(self.mats[i]);
    }
    fn value(self) -> Value {
        Value::tuple(vec![listed(self.faces), of_rows(self.out_uv), of_ints(self.out_mats)])
    }
}

fn picked(c: &Call) -> Res<Value> {
    c.only(&["faces", "leave", "uv", "mats"])?;
    let f = faces(c, 0, usize::MAX)?;
    let leave = array(c, 1, "leave")?.to_ints();
    if leave.len() != f.len() {
        return Err(value_error(format!("leave: {} for {} faces", leave.len(), f.len())));
    }
    let mut pile = Pile::new(c, &f)?;
    for (i, out) in leave.iter().enumerate().filter(|l| *l.1 > -2) {
        let span = f.span(i);
        let from = span.start as i64;
        pile.add(i, span.filter(move |k| *k as i64 - from != *out).map(|k| (k, f.flat[k])));
    }
    Ok(pile.value())
}

fn welded(c: &Call) -> Res<Value> {
    c.only(&["faces", "to", "uv", "mats"])?;
    let to = array(c, 1, "to")?.to_ints();
    let f = faces(c, 0, to.len())?;
    let mut pile = Pile::new(c, &f)?;
    let mut kept: Vec<(usize, u32)> = Vec::new();
    for i in 0..f.len() {
        let span = f.span(i);
        let now = |k: usize| to[f.flat[k] as usize] as u32;
        kept.clear();
        kept.extend(span.clone().filter(|&k| now(k) != now(if k + 1 == span.end { span.start } else { k + 1 })).map(|k| (k, now(k))));
        if kept.len() >= 3 && !(1..kept.len()).any(|a| kept[..a].iter().any(|b| b.1 == kept[a].1)) {
            pile.add(i, kept.iter().copied());
        }
    }
    Ok(pile.value())
}

fn renumbered(c: &Call) -> Res<Value> {
    c.only(&["faces", "to"])?;
    let to = array(c, 1, "to")?.to_ints();
    let mut f = faces(c, 0, to.len())?;
    f.flat.iter_mut().for_each(|v| *v = to[*v as usize] as u32);
    Ok(listed(f))
}

fn capped(c: &Call) -> Res<Value> {
    c.only(&["w", "k", "floor"])?;
    let (mut w, m) = table(c, 0, "w")?;
    let (k, floor) = (c.need(1, "k")?.need_whole("k")?.max(0) as usize, c.need(2, "floor")?.need_number("floor")?);
    w.par_chunks_exact_mut(m).with_min_len(512).for_each_init(Vec::new, |order: &mut Vec<usize>, row| {
        if m > k {
            order.clear();
            order.extend(0..m);
            // of equal ones the first
            order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
            order[k..].iter().for_each(|i| row[*i] = 0.0);
        }
        row.iter_mut().filter(|x| **x < floor).for_each(|x| *x = 0.0);
        let all = sum(row.iter().copied()).max(1e-12);
        row.iter_mut().for_each(|x| *x /= all);
    });
    let n = w.len() / m;
    Ok(Array::floats(w, &[n, m]).value())
}

fn pseudo_normals(c: &Call) -> Res<Value> {
    c.only(&["v", "tris", "flip"])?;
    let v = points(c, 0, "v")?;
    let tris = triangles(c, 1, "tris", v.len())?;
    let side = if flag(c, 2, "flip")? { -1.0 } else { 1.0 };
    let unit = |d: DVec3| d / d.length().max(1e-12);
    let normal = |t: &[u32; 3]| {
        let [a, b, c] = t.map(|i| v[i as usize]);
        unit((b - a).cross(c - a)) * side
    };
    let n: Vec<DVec3> = tris.par_iter().with_min_len(2048).map(normal).collect();
    let mut corner = vec![DVec3::ZERO; v.len()];
    for k in 0..3 {
        let at = |t: &[u32; 3], i: usize| v[t[(k + i) % 3] as usize];
        let wide = |t: &[u32; 3]| near::lanes(unit(at(t, 1) - at(t, 0)), unit(at(t, 2) - at(t, 0))).clamp(-1.0, 1.0).acos();
        let angle: Vec<f64> = tris.par_iter().with_min_len(2048).map(wide).collect();
        tris.iter().zip(&n).zip(angle).for_each(|((t, n), a)| corner[t[k] as usize] += *n * a);
    }
    let ends = |t: &[u32; 3], k: usize| {
        let (a, b) = (t[(k + 1) % 3], t[(k + 2) % 3]);
        (a.min(b), a.max(b))
    };
    let mut order: Vec<(u32, u32, u32)> = tris.iter().enumerate().flat_map(|(i, t)| [0, 1, 2].map(|k| (ends(t, k).0, ends(t, k).1, (3 * i + k) as u32))).collect();
    order.par_sort_unstable();
    let mut edge = vec![[0.0; 3]; order.len()];
    for same in order.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        let sum = same.iter().fold(DVec3::ZERO, |s, e| s + n[e.2 as usize / 3]).to_array();
        same.iter().for_each(|e| edge[e.2 as usize] = sum);
    }
    let rows3 = |v: Vec<DVec3>| of_rows(v.into_iter().map(|v| v.to_array()).collect());
    let count = tris.len();
    Ok(Value::tuple(vec![rows3(n), Array::floats(edge.into_flattened(), &[count, 3, 3]).value(), rows3(corner)]))
}

fn edges_of(c: &Call) -> Res<Value> {
    c.only(&["tris"])?;
    let tris = triangles(c, 0, "tris", usize::MAX)?;
    let m = tris.len();
    let mut all: Vec<(u32, u32, u32)> = (0..3 * m).map(|i| {
        let (t, k) = (tris[i % m], i / m);
        let (a, b) = (t[k], t[(k + 1) % 3]);
        (a.min(b), a.max(b), i as u32)
    }).collect();
    all.par_sort_unstable();
    let (mut edges, mut of, mut count) = (Vec::new(), vec![0; 3 * m], Vec::new());
    for same in all.chunk_by(|a, b| (a.0, a.1) == (b.0, b.1)) {
        same.iter().for_each(|e| of[e.2 as usize] = count.len() as i64);
        edges.extend([same[0].0 as i64, same[0].1 as i64]);
        count.push(same.len() as i64);
    }
    let n = count.len();
    Ok(Value::tuple(vec![Array::ints(edges, &[n, 2]).value(), of_ints(of), of_ints(count)]))
}

fn relaxed(c: &Call) -> Res<Value> {
    c.only(&["p", "pairs", "passes", "lam"])?;
    let mut p = points(c, 0, "p")?;
    let pairs = array(c, 1, "pairs")?.to_ints();
    let (passes, lam) = (c.need(2, "passes")?.need_whole("passes")?, c.need(3, "lam")?.need_number("lam")?);
    if pairs.iter().any(|i| *i < 0 || *i as usize >= p.len()) {
        return Err(value_error(format!("pairs: a place is not among the {}", p.len())));
    }
    let pairs = pairs.as_chunks::<2>().0;
    let mut count = vec![0.0; p.len()];
    pairs.iter().for_each(|i| count[i[0] as usize] += 1.0);
    let mut sums = vec![DVec3::ZERO; p.len()];
    for _ in 0..passes {
        sums.fill(DVec3::ZERO);
        pairs.iter().for_each(|i| sums[i[0] as usize] += p[i[1] as usize]);
        for ((p, s), n) in p.iter_mut().zip(&sums).zip(&count).filter(|x| *x.1 > 0.0) {
            *p += lam * (*s / *n - *p);
        }
    }
    Ok(of_rows(p.into_iter().map(|p| p.to_array()).collect()))
}

fn clipped(c: &Call) -> Res<Value> {
    c.only(&["f", "tris"])?;
    let f = floats(c, 0, "f")?;
    let tris = triangles(c, 1, "tris", f.len())?;
    let inside = |i: u32| f[i as usize] >= 0.0;
    let mut out: Vec<[u32; 3]> = tris.iter().filter(|t| t.iter().all(|i| inside(*i))).copied().collect();
    let (mut ends, mut at) = (Vec::new(), Vec::new());
    let mut known = std::collections::HashMap::new();
    let mut cut = |i: u32, j: u32| {
        *known.entry((i.min(j), i.max(j))).or_insert_with(|| {
            let (a, b) = (f[i as usize], f[j as usize]);
            ends.push([i as i64, j as i64]);
            at.push(a / (a - b));
            (f.len() + at.len() - 1) as u32
        })
    };
    for t in &tris {
        let count = t.iter().filter(|i| inside(**i)).count();
        if count == 0 || count == 3 {
            continue;
        }
        // the corner that is alone on its side first
        let r = (0..3).find(|k| inside(t[*k]) == (count == 1)).expect("one is alone");
        let [a, b, c] = [0, 1, 2].map(|k| t[(r + k) % 3]);
        if count == 1 {
            let (ab, ac) = (cut(a, b), cut(a, c));
            out.push([a, ab, ac]);
        } else {
            let (ca, ab) = (cut(c, a), cut(a, b));
            out.push([b, c, ca]);
            out.push([b, ca, ab]);
        }
    }
    let (n, m) = (out.len(), ends.len());
    Ok(Value::tuple(vec![
        Array::ints(out.into_iter().flatten().map(i64::from).collect(), &[n, 3]).value(),
        Array::ints(ends.into_flattened(), &[m, 2]).value(),
        of_floats(at),
    ]))
}

fn places(c: &Call) -> Res<Value> {
    c.only(&["p"])?;
    let (p, k) = table(c, 0, "p")?;
    let row = |i: u32| &p[i as usize * k..][..k];
    let order = |a: &u32, b: &u32| row(*a).iter().zip(row(*b)).map(|(a, b)| a.total_cmp(b)).find(|o| o.is_ne()).unwrap_or(a.cmp(b));
    let mut all: Vec<u32> = (0..(p.len() / k) as u32).collect();
    all.par_sort_unstable_by(order);
    let mut out = vec![0; all.len()];
    let mut now = 0;
    for w in 0..all.len() {
        now += (w > 0 && row(all[w]) != row(all[w - 1])) as i64;
        out[all[w] as usize] = now;
    }
    Ok(of_ints(out))
}
