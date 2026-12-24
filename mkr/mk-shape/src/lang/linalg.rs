//! Products of arrays, `einsum`, and the small systems shapes need: a few unknowns, solved exactly as well as `f64` can.

use std::rc::Rc;

use super::array::{Array, Kind, RANK, meet, room, said};
use super::blas::{self, Lies};
use super::error::{Res, fail, value_error};

/// Points through a matrix of 4 x 4: turned, scaled, shifted.
pub fn moved(m: &Array, p: &Array) -> Res<Array> {
    if m.shape() != [4, 4] || p.shape().last() != Some(&3) {
        return Err(value_error(format!("moved(m, points): m is of 4 x 4, points of n x 3, not {} and {}", said(m.shape()), said(p.shape()))));
    }
    let (m, v) = (m.to_floats(), p.to_floats());
    let out = v.as_chunks::<3>().0.iter().flat_map(|[x, y, z]| [0, 4, 8].map(|r| m[r] * x + m[r + 1] * y + m[r + 2] * z + m[r + 3])).collect();
    Ok(Array::floats(out, p.shape()))
}
/// How the last two axes of an operand of `@` lie, `r` x `c`.
fn lies(a: &Array, line: bool, [r, c]: [usize; 2]) -> Lies {
    let s = a.steps();
    let last = s[s.len() - 1];
    let one = |step: isize, n: usize| if step == 1 || n <= 1 { Lies::Rows } else if step > 1 { Lies::Gaps } else { Lies::Apart };
    if line {
        return one(last, r * c);
    }
    let first = s[s.len() - 2];
    if r == 1 || c == 1 {
        return if r == 1 { one(last, c) } else { one(first, r) };
    }
    if last == 1 && first >= c as isize {
        Lies::Rows
    } else if first == 1 && last >= r as isize {
        Lies::Columns
    } else {
        Lies::Apart
    }
}
/// `a @ b`
pub fn product(a: &Array, b: &Array) -> Res<Array> {
    multiplied(a, b, false)
}
/// `packed`: numpy copies what has gaps or runs backwards before it multiplies.
fn multiplied(a: &Array, b: &Array, packed: bool) -> Res<Array> {
    if let (Some((x, n)), Some((y, m))) = (a.point(), b.point()) {
        if n == m {
            return Ok(Array::few(&[x[..n].iter().zip(&y[..n]).fold(0.0, |s, (x, y)| s + x * y)], &[]));
        }
    }
    if a.rank() == 0 || b.rank() == 0 {
        return Err(value_error("@ multiplies rows and columns, not a single number: use *"));
    }
    let (row, col) = (a.rank() == 1, b.rank() == 1);
    let x = if row { a.reshaped(&[1, -1])? } else { a.clone() };
    let y = if col { b.reshaped(&[-1, 1])? } else { b.clone() };
    let ([n, k], [k2, m]) = ([x.shape()[x.rank() - 2], x.shape()[x.rank() - 1]], [y.shape()[y.rank() - 2], y.shape()[y.rank() - 1]]);
    if [n, k] == [4, 4] && a.rank() == 2 && col && k2 == 3 {
        return moved(a, b);
    }
    if [n, k] == [4, 4] && a.rank() == 2 && !col && k2 != 4 && m == 3 {
        return Err(value_error(format!("{} @ {}: moved(m, points) moves points", said(a.shape()), said(b.shape()))));
    }
    if k != k2 {
        return Err(value_error(format!("{} @ {}: {k} columns meet {k2} rows", said(a.shape()), said(b.shape()))));
    }
    let lead = meet(&x.shape()[..x.rank() - 2], &y.shape()[..y.rank() - 2])?;
    let full = |t: [usize; 2]| lead.iter().copied().chain(t).collect::<Vec<_>>();
    let mut out_shape = full([n, m]);
    room(&out_shape)?;
    let ints = a.kind() != Kind::Float && b.kind() != Kind::Float;
    let (p, q) = (x.spread(&full([n, k]))?.to_floats(), y.spread(&full([k, m]))?.to_floats());
    let blocks: usize = lead.iter().product();
    let mut out = vec![0.0; blocks * n * m];
    // tables of whole numbers go through numpy's own loop, others through its library
    let pack = |l: Lies| if packed && l == Lies::Apart { Lies::Rows } else { l };
    let lie = [pack(lies(a, row, [n, k])), pack(lies(b, col, [k, m]))];
    let turned = a.rank() == 2 && b.rank() == 2 && a.shares(b) && a.start() == b.start() && a.steps() == [b.steps()[1], b.steps()[0]];
    for z in 0..blocks {
        let (p, q, o) = (&p[z * n * k..], &q[z * k * m..], &mut out[z * n * m..(z + 1) * n * m]);
        if !ints {
            blas::product(&p[..n * k], &q[..k * m], [n, k, m], lie, turned, o);
            continue;
        }
        for i in 0..n {
            for j in 0..k {
                let v = p[i * k + j];
                let r = &q[j * m..(j + 1) * m];
                o[i * m..(i + 1) * m].iter_mut().zip(r).for_each(|(o, r)| *o += v * r);
            }
        }
    }
    let end = out_shape.len();
    if col {
        out_shape.remove(end - 1);
    }
    if row {
        out_shape.remove(end - 2);
    }
    let r = Array::floats(out, &out_shape);
    Ok(if ints { r.cast(Kind::Int) } else { r })
}

/// `np.dot`
pub fn dot(a: &Array, b: &Array) -> Res<Array> {
    if a.rank() == 0 || b.rank() == 0 {
        return super::ops::arrays(super::ast::Bin::Mul, a, b);
    }
    if a.rank() <= 2 && b.rank() <= 2 {
        return multiplied(a, b, true);
    }
    // the last axis of a with the last but one of b, all others side by side
    let k = b.rank().saturating_sub(2);
    let letters = |n: usize, from: u8| (0..n).map(|i| (from + i as u8) as char).collect::<Vec<char>>();
    let (mut x, mut y) = (letters(a.rank(), b'a'), letters(b.rank(), b'n'));
    x[a.rank() - 1] = 'z';
    y[k] = 'z';
    let out: String = x.iter().chain(&y).filter(|c| **c != 'z').collect();
    let spec = format!("{},{}->{out}", x.iter().collect::<String>(), y.iter().collect::<String>());
    einsum(&spec, &[Rc::new(a.clone()), Rc::new(b.clone())])
}

/// A lane numpy's `einsum` adds two numbers at a time: which of the arrays run along it.
#[derive(Clone, Copy)]
enum Lane {
    One,
    Both,
    /// Both, one of them from its end: then one after another, but each lane by itself.
    Back,
    First,
    Second,
}
/// The kind of lane where the last letters are summed and lie one after another in memory, and how many letters it is: the
/// result then hangs, in its last bit, on numpy's own order. None: it is added up one after another.
fn lane_of(terms: &[Vec<char>], v: &[Rc<Array>], summed: &[char], lens: &[usize], steps: &[Vec<usize>]) -> Option<(Lane, usize)> {
    if v.len() > 2 || lens.contains(&0) || terms.iter().any(|t| t.iter().enumerate().any(|(i, c)| t[i + 1..].contains(c))) {
        return None;
    }
    let from = steps[0].len() - summed.len();
    // letters of one place are nothing to numpy
    let real: Vec<usize> = (0..summed.len()).filter(|d| lens[*d] > 1).collect();
    let last = *real.last()?;
    // by array: its letters of more than one place, and how far apart those lie; whole numbers are made floats first, which
    // puts them in a row
    let own: Vec<Vec<(char, isize)>> = (0..v.len()).map(|k| {
        let far: Vec<isize> = if v[k].kind() == Kind::Float { v[k].steps().to_vec() } else { v[k].cast(Kind::Float).steps().to_vec() };
        terms[k].iter().copied().zip(far).zip(v[k].shape()).filter(|x| *x.1 > 1).map(|x| x.0).collect()
    }).collect();
    let runs = |k: usize, by: isize| own[k].last() == Some(&(summed[last], by));
    let still = |k: usize| !terms[k].contains(&summed[last]);
    let lane = match v.len() {
        1 if runs(0, 1) => Lane::One,
        2 if runs(0, 1) && runs(1, 1) => Lane::Both,
        2 if runs(0, 1) && runs(1, -1) || runs(0, -1) && runs(1, 1) => Lane::Back,
        2 if runs(0, 1) && still(1) => Lane::First,
        2 if runs(1, 1) && still(0) => Lane::Second,
        _ => return None,
    };
    // further letters join it where everything lies in a row across them too
    let mut wide = 1;
    let mut long = lens[last] as isize;
    while wide < real.len() && matches!(lane, Lane::One | Lane::Both) {
        let c = summed[real[real.len() - 1 - wide]];
        if !own.iter().all(|o| o.len() > wide && o[o.len() - 1 - wide] == (c, long)) {
            break;
        }
        long *= lens[real[real.len() - 1 - wide]] as isize;
        wide += 1;
    }
    // in the letters as they are counted, those of one place among them
    let first = real[real.len() - wide];
    let whole = (first..summed.len()).all(|d| lens[d] == 1 || own.iter().zip(steps).all(|(o, s)| o.iter().all(|x| x.0 != summed[d]) || s[from + d] > 0));
    whole.then_some((lane, summed.len() - first))
}
/// The sum of `n` numbers as `einsum` adds one array: four pairs at a time, then pair after pair.
fn laned(n: usize, a: impl Fn(usize) -> f64) -> f64 {
    let mut l = [0.0f64; 2];
    let whole = n - n % 8;
    for i in (0..whole).step_by(8) {
        for q in 0..2 {
            l[q] += (a(i + q) + a(i + q + 2)) + (a(i + q + 4) + a(i + q + 6));
        }
    }
    for i in (whole..n).step_by(2) {
        l[0] += a(i);
        l[1] += if i + 1 < n { a(i + 1) } else { 0.0 };
    }
    l[0] + l[1]
}
/// The same of two arrays' products: of four pairs the last comes first.
fn laned_products(a: &[f64], b: &[f64]) -> f64 {
    let mut l = [0.0f64; 2];
    let ((lots, rest), (more, last)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    for (a, b) in lots.iter().zip(more) {
        for k in [6, 4, 2, 0] {
            l[0] += a[k] * b[k];
            l[1] += a[k + 1] * b[k + 1];
        }
    }
    for (a, b) in rest.chunks(2).zip(last.chunks(2)) {
        l[0] += a[0] * b[0];
        l[1] += if a.len() > 1 { a[1] * b[1] } else { 0.0 };
    }
    l[0] + l[1]
}

/// `np.einsum("ij,ij->i", a, b)`
pub fn einsum(spec: &str, v: &[Rc<Array>]) -> Res<Array> {
    let spec: String = spec.chars().filter(|c| !c.is_whitespace()).collect();
    let (left, right) = spec.split_once("->").map_or((&spec[..], None), |(a, b)| (a, Some(b)));
    let terms: Vec<&str> = left.split(',').collect();
    if terms.len() != v.len() {
        return Err(value_error(format!("{spec} names {} arrays, {} are given", terms.len(), v.len())));
    }
    // `...`: the dimensions it stands for get capital letters no one uses
    let extra = terms.iter().zip(v).filter(|(t, _)| t.contains("...")).map(|(t, a)| a.rank().saturating_sub(t.chars().filter(|c| *c != '.').count())).max().unwrap_or(0);
    let rest: Vec<char> = (0..extra).map(|i| char::from_u32(0x100 + i as u32).expect("a letter")).collect();
    let open = |t: &str, n: usize| -> Vec<char> {
        let mut out = Vec::new();
        let mut t = t;
        while let Some(c) = t.chars().next() {
            if let Some(r) = t.strip_prefix("...") {
                out.extend(&rest[extra - n..]);
                t = r;
            } else {
                out.push(c);
                t = &t[c.len_utf8()..];
            }
        }
        out
    };
    let terms: Vec<Vec<char>> = terms.iter().zip(v).map(|(t, a)| open(t, a.rank().saturating_sub(t.chars().filter(|c| *c != '.').count()))).collect();
    let mut sizes: Vec<(char, usize)> = Vec::new();
    for (t, a) in terms.iter().zip(v) {
        if t.len() != a.rank() {
            return Err(value_error(format!("{} letters for an array of {}", t.len(), said(a.shape()))));
        }
        for (c, n) in t.iter().zip(a.shape()) {
            match sizes.iter_mut().find(|s| s.0 == *c) {
                None => sizes.push((*c, *n)),
                Some(s) if s.1 == *n || *n == 1 => {}
                Some(s) if s.1 == 1 => s.1 = *n,
                Some(s) => return Err(value_error(format!("{spec}: {c} is {} in one array and {n} in another", s.1))),
            }
        }
    }
    let out: Vec<char> = match right {
        Some(r) => open(r, extra),
        None => {
            let mut once: Vec<char> = sizes.iter().map(|s| s.0).filter(|c| terms.iter().flatten().filter(|x| *x == c).count() == 1).collect();
            once.sort_unstable();
            once
        }
    };
    if let Some(c) = out.iter().find(|c| !sizes.iter().any(|s| s.0 == **c)) {
        return Err(value_error(format!("{spec}: {c} is in no array")));
    }
    let size = |c: char| sizes.iter().find(|s| s.0 == c).expect("seen above").1;
    let shape: Vec<usize> = out.iter().map(|c| size(*c)).collect();
    if shape.len() > RANK {
        return Err(value_error(format!("an array has at most {RANK} dimensions")));
    }
    let n = room(&shape)?;
    // the letters that stay, then those that are summed
    let order: Vec<char> = out.iter().copied().chain(sizes.iter().map(|s| s.0).filter(|c| !out.contains(c))).collect();
    let lens: Vec<usize> = order.iter().map(|c| size(*c)).collect();
    let turns = lens.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).filter(|t| *t <= 1 << 32);
    if turns.is_none() {
        return fail("MemoryError", format!("{spec} is too much work"));
    }
    let data: Vec<Vec<f64>> = v.iter().map(|a| a.to_floats()).collect();
    let steps: Vec<Vec<usize>> = terms.iter().zip(v).map(|(t, a)| {
        let mut step = 1;
        let mut own: Vec<(char, usize)> = Vec::new();
        for (c, n) in t.iter().zip(a.shape()).rev() {
            own.push((*c, if *n == 1 { 0 } else { step }));
            step *= n;
        }
        order.iter().map(|c| own.iter().filter(|o| o.0 == *c).map(|o| o.1).sum()).collect()
    }).collect();
    let mut result = vec![0.0; n];
    let inner: usize = lens[out.len()..].iter().product();
    if let Some((lane, wide)) = lane_of(&terms, v, &order[out.len()..], &lens[out.len()..], &steps) {
        // over all letters but those of the lane
        let turn = order.len() - wide;
        let long: usize = lens[turn..].iter().product();
        let each: usize = lens[out.len()..turn].iter().product();
        let mut at = vec![0usize; turn];
        let mut off = vec![0usize; v.len()];
        for r in &mut result {
            for _ in 0..each {
                // one lane alone numpy reads so many at a time
                for from in (0..long).step_by(if n * each == 1 { 8192 } else { long }) {
                    let part = from..long.min(from + 8192);
                    let of = |k: usize| &data[k][off[k] + part.start..off[k] + part.end];
                    *r += match lane {
                        Lane::One => laned(part.len(), |i| of(0)[i]),
                        Lane::Both => {
                            let (a, b) = (of(0), of(1));
                            laned_products(a, b)
                        }
                        Lane::Back => of(0).iter().zip(of(1)).fold(0.0, |s, (a, b)| s + a * b),
                        Lane::First => data[1][off[1]] * laned(part.len(), |i| of(0)[i]),
                        Lane::Second => data[0][off[0]] * laned(part.len(), |i| of(1)[i]),
                    };
                }
                for d in (0..turn).rev() {
                    at[d] += 1;
                    off.iter_mut().zip(&steps).for_each(|(o, s)| *o += s[d]);
                    if at[d] < lens[d] {
                        break;
                    }
                    at[d] = 0;
                    off.iter_mut().zip(&steps).for_each(|(o, s)| *o -= s[d] * lens[d]);
                }
            }
        }
    } else if n > 0 && inner > 0 {
        // the last letter that stays runs innermost, so that whole rows are added; each number still adds up in order
        let last = out.len().checked_sub(1);
        let wide = last.map_or(1, |l| lens[l]);
        let turn: Vec<usize> = (0..order.len()).filter(|d| Some(*d) != last).collect();
        let step: Vec<usize> = steps.iter().map(|s| last.map_or(0, |l| s[l])).collect();
        let mut at = vec![0usize; order.len()];
        let mut off = vec![0usize; v.len()];
        for row in result.chunks_exact_mut(wide) {
            for _ in 0..inner {
                if let [a, b] = &data[..] {
                    let (a, b) = (&a[off[0]..], &b[off[1]..]);
                    match step[..] {
                        [0, s] => row.iter_mut().enumerate().for_each(|(k, r)| *r += a[0] * b[k * s]),
                        [s, 0] => row.iter_mut().enumerate().for_each(|(k, r)| *r += a[k * s] * b[0]),
                        [s, u] => row.iter_mut().enumerate().for_each(|(k, r)| *r += a[k * s] * b[k * u]),
                        _ => unreachable!("a step for each array"),
                    }
                } else {
                    for (k, r) in row.iter_mut().enumerate() {
                        *r += data.iter().zip(off.iter().zip(&step)).fold(1.0, |a, (d, (o, s))| a * d[o + k * s]);
                    }
                }
                for d in turn.iter().rev().copied() {
                    at[d] += 1;
                    off.iter_mut().zip(&steps).for_each(|(o, s)| *o += s[d]);
                    if at[d] < lens[d] {
                        break;
                    }
                    at[d] = 0;
                    off.iter_mut().zip(&steps).for_each(|(o, s)| *o -= s[d] * lens[d]);
                }
            }
        }
    }
    let r = Array::floats(result, &shape);
    Ok(if v.iter().all(|a| a.kind() != Kind::Float) { r.cast(Kind::Int) } else { r })
}

// ------------------------------------------------------------------------------------------------ systems
/// The square tables of an array: how many, how wide.
fn squares(a: &Array) -> Res<(usize, usize)> {
    let s = a.shape();
    if s.len() < 2 || s[s.len() - 1] != s[s.len() - 2] {
        return Err(value_error(format!("a square table is wanted, not {}", said(s))));
    }
    let n = s[s.len() - 1];
    Ok((s[..s.len() - 2].iter().product(), n))
}
/// Gauss with the largest pivot: changes `m` (n x n) and the `k` columns of `b` into the answer; the determinant.
fn eliminate(m: &mut [f64], b: &mut [f64], n: usize, k: usize) -> f64 {
    let mut det = 1.0;
    for i in 0..n {
        let p = (i..n).max_by(|x, y| m[x * n + i].abs().total_cmp(&m[y * n + i].abs())).unwrap_or(i);
        if m[p * n + i] == 0.0 {
            return 0.0;
        }
        if p != i {
            det = -det;
            (0..n).for_each(|j| m.swap(p * n + j, i * n + j));
            (0..k).for_each(|j| b.swap(p * k + j, i * k + j));
        }
        det *= m[i * n + i];
        for r in i + 1..n {
            let f = m[r * n + i] / m[i * n + i];
            if f != 0.0 {
                (i..n).for_each(|j| m[r * n + j] -= f * m[i * n + j]);
                (0..k).for_each(|j| b[r * k + j] -= f * b[i * k + j]);
            }
        }
    }
    for i in (0..n).rev() {
        for j in 0..k {
            let s: f64 = (i + 1..n).map(|c| m[i * n + c] * b[c * k + j]).sum();
            b[i * k + j] = (b[i * k + j] - s) / m[i * n + i];
        }
    }
    det
}
fn singular<T>() -> Res<T> {
    fail("LinAlgError", "this table has no inverse")
}
pub fn inverse(a: &Array) -> Res<Array> {
    let (count, n) = squares(a)?;
    let mut m = a.to_floats();
    let mut out = vec![0.0; m.len()];
    for z in 0..count {
        let (m, o) = (&mut m[z * n * n..(z + 1) * n * n], &mut out[z * n * n..(z + 1) * n * n]);
        (0..n).for_each(|i| o[i * n + i] = 1.0);
        if eliminate(m, o, n, n) == 0.0 {
            return singular();
        }
    }
    Ok(Array::floats(out, a.shape()))
}
pub fn determinant(a: &Array) -> Res<Array> {
    let (count, n) = squares(a)?;
    let mut m = a.to_floats();
    let out = (0..count).map(|z| eliminate(&mut m[z * n * n..(z + 1) * n * n], &mut [], n, 0)).collect();
    Ok(Array::floats(out, &a.shape()[..a.rank() - 2]))
}
pub fn solve(a: &Array, b: &Array) -> Res<Array> {
    let (count, n) = squares(a)?;
    let single = b.rank() + 1 == a.rank() || b.rank() == 1;
    let k = if single { 1 } else { b.shape()[b.rank() - 1] };
    let rows = if single { b.shape()[b.rank() - 1] } else { b.shape()[b.rank() - 2] };
    if rows != n {
        return Err(value_error(format!("{n} equations and {rows} right sides")));
    }
    let mut shape = a.shape()[..a.rank() - 2].to_vec();
    shape.push(n);
    if !single {
        shape.push(k);
    }
    let mut out = b.spread(&shape)?.to_floats();
    let mut m = a.to_floats();
    for z in 0..count {
        if eliminate(&mut m[z * n * n..(z + 1) * n * n], &mut out[z * n * k..(z + 1) * n * k], n, k) == 0.0 {
            return singular();
        }
    }
    Ok(Array::floats(out, &shape))
}

/// Eigenvalues, rising, and eigenvectors (columns) of a symmetric n x n table, by Jacobi's turns.
fn symmetric(mut m: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; n * n];
    (0..n).for_each(|i| v[i * n + i] = 1.0);
    for _ in 0..64 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| m[i * n + j].powi(2)).sum();
        let all: f64 = m.iter().map(|x| x * x).sum();
        if off <= all * 1e-32 {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let g = m[p * n + q];
                if g == 0.0 {
                    continue;
                }
                let h = (m[q * n + q] - m[p * n + p]) / (2.0 * g);
                let t = if h == 0.0 { 1.0 } else { h.signum() / (h.abs() + (h * h + 1.0).sqrt()) };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (a, b) = (m[k * n + p], m[k * n + q]);
                    (m[k * n + p], m[k * n + q]) = (c * a - s * b, s * a + c * b);
                }
                for k in 0..n {
                    let (a, b) = (m[p * n + k], m[q * n + k]);
                    (m[p * n + k], m[q * n + k]) = (c * a - s * b, s * a + c * b);
                    let (a, b) = (v[k * n + p], v[k * n + q]);
                    (v[k * n + p], v[k * n + q]) = (c * a - s * b, s * a + c * b);
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| m[a * n + a].total_cmp(&m[b * n + b]));
    let w = order.iter().map(|i| m[i * n + i]).collect();
    let u = (0..n * n).map(|k| v[k / n * n + order[k % n]]).collect();
    (w, u)
}
pub fn eigh(a: &Array) -> Res<[Array; 2]> {
    let (count, n) = squares(a)?;
    if count != 1 || a.rank() != 2 {
        return Err(value_error("one table at a time"));
    }
    let (w, v) = symmetric(a.to_floats(), n);
    Ok([Array::floats(w, &[n]), Array::floats(v, &[n, n])])
}

/// u, s (falling), v turned: `a = u * s @ v`, for one table of n rows and m columns.
fn values(a: &[f64], n: usize, m: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // one-sided Jacobi on the columns of the taller of the two
    let tall = n >= m;
    let (r, c) = if tall { (n, m) } else { (m, n) };
    let mut u: Vec<Vec<f64>> = (0..c).map(|j| (0..r).map(|i| if tall { a[i * m + j] } else { a[j * m + i] }).collect()).collect();
    let mut v: Vec<Vec<f64>> = (0..c).map(|j| (0..c).map(|i| (i == j) as u8 as f64).collect()).collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
    for _ in 0..64 {
        let mut turned = false;
        for p in 0..c {
            for q in p + 1..c {
                let (x, y, g) = (dot(&u[p], &u[p]), dot(&u[q], &u[q]), dot(&u[p], &u[q]));
                if g.abs() <= 1e-16 * (x * y).sqrt() || g == 0.0 {
                    continue;
                }
                turned = true;
                let h = (y - x) / (2.0 * g);
                let t = if h == 0.0 { 1.0 } else { h.signum() / (h.abs() + (h * h + 1.0).sqrt()) };
                let k = 1.0 / (t * t + 1.0).sqrt();
                let s = t * k;
                for w in [&mut u, &mut v] {
                    let (a, b) = w.split_at_mut(q);
                    a[p].iter_mut().zip(&mut b[0]).for_each(|(a, b)| (*a, *b) = (k * *a - s * *b, s * *a + k * *b));
                }
            }
        }
        if !turned {
            break;
        }
    }
    let s: Vec<f64> = u.iter().map(|u| dot(u, u).sqrt()).collect();
    let mut order: Vec<usize> = (0..c).collect();
    order.sort_by(|a, b| s[*b].total_cmp(&s[*a]));
    let least = s.iter().copied().fold(0.0, f64::max) * 1e-15;
    // columns without length get a direction of their own
    let mut left: Vec<Vec<f64>> = Vec::with_capacity(c);
    for j in &order {
        let mut w = if s[*j] > least { u[*j].iter().map(|x| x / s[*j]).collect() } else { vec![0.0; r] };
        if s[*j] <= least {
            for e in 0..r {
                let mut d: Vec<f64> = (0..r).map(|i| (i == e) as u8 as f64).collect();
                for _ in 0..2 {
                    for l in &left {
                        let k = dot(l, &d);
                        d.iter_mut().zip(l).for_each(|(d, l)| *d -= k * l);
                    }
                }
                let n = dot(&d, &d).sqrt();
                if n > 0.5 / r as f64 {
                    w = d.iter().map(|x| x / n).collect();
                    break;
                }
            }
        }
        left.push(w);
    }
    let right: Vec<&Vec<f64>> = order.iter().map(|j| &v[*j]).collect();
    let s = order.iter().map(|j| s[*j]).collect();
    // n x c, and c x m
    let (us, vs): (Vec<&[f64]>, Vec<&[f64]>) =
        if tall { (left.iter().map(|x| &x[..]).collect(), right.iter().map(|x| &x[..]).collect()) } else { (right.iter().map(|x| &x[..]).collect(), left.iter().map(|x| &x[..]).collect()) };
    let u = (0..n * c).map(|k| us[k % c][k / c]).collect();
    let v = (0..c * m).map(|k| vs[k / m][k % m]).collect();
    (u, s, v)
}
/// Rows added to orthogonal ones until there are `n` of them.
fn completed(rows: &mut Vec<Vec<f64>>, n: usize) {
    for e in 0..n {
        if rows.len() == n {
            return;
        }
        let mut d: Vec<f64> = (0..n).map(|i| (i == e) as u8 as f64).collect();
        for _ in 0..2 {
            for l in rows.iter() {
                let k: f64 = l.iter().zip(&d).map(|(a, b)| a * b).sum();
                d.iter_mut().zip(l).for_each(|(d, l)| *d -= k * l);
            }
        }
        let len = d.iter().map(|x| x * x).sum::<f64>().sqrt();
        if len > 1e-6 {
            rows.push(d.iter().map(|x| x / len).collect());
        }
    }
}
pub fn svd(a: &Array, full: bool) -> Res<[Array; 3]> {
    let r = a.rank();
    if r < 2 {
        return Err(value_error("a table of rows and columns is wanted"));
    }
    let (n, m) = (a.shape()[r - 2], a.shape()[r - 1]);
    let lead = a.shape()[..r - 2].to_vec();
    let c = n.min(m);
    let (wide_u, tall_v) = if full { (n, m) } else { (c, c) };
    let data = a.to_floats();
    let (mut us, mut ss, mut vs) = (Vec::new(), Vec::new(), Vec::new());
    for z in 0..lead.iter().product() {
        let (u, s, v) = values(&data[z * n * m..(z + 1) * n * m], n, m);
        let mut cols: Vec<Vec<f64>> = (0..c).map(|j| (0..n).map(|i| u[i * c + j]).collect()).collect();
        let mut rows: Vec<Vec<f64>> = v.chunks(m).map(<[f64]>::to_vec).collect();
        completed(&mut cols, wide_u);
        completed(&mut rows, tall_v);
        us.extend((0..n * wide_u).map(|k| cols[k % wide_u][k / wide_u]));
        ss.extend(s);
        rows.iter().for_each(|r| vs.extend_from_slice(r));
    }
    let shape = |t: &[usize]| lead.iter().chain(t).copied().collect::<Vec<_>>();
    Ok([Array::floats(us, &shape(&[n, wide_u])), Array::floats(ss, &shape(&[c])), Array::floats(vs, &shape(&[tall_v, m]))])
}
pub fn pseudo(a: &Array) -> Res<Array> {
    let &[n, m] = a.shape() else { return Err(value_error("one table of rows and columns is wanted")) };
    let c = n.min(m);
    let (u, s, v) = values(&a.to_floats(), n, m);
    let least = s.iter().copied().fold(0.0, f64::max) * 1e-15;
    let mut out = vec![0.0; m * n];
    for k in (0..c).filter(|k| s[*k] > least) {
        for i in 0..m {
            for j in 0..n {
                out[i * n + j] += v[k * m + i] / s[k] * u[j * c + k];
            }
        }
    }
    Ok(Array::floats(out, &[m, n]))
}
/// The answer, what is left over, the rank, the singular values.
pub fn least_squares(a: &Array, b: &Array) -> Res<[Array; 4]> {
    let &[n, m] = a.shape() else { return Err(value_error("one table of rows and columns is wanted")) };
    let x = product(&pseudo(a)?, b)?;
    let (_, s, _) = values(&a.to_floats(), n, m);
    let least = s.iter().copied().fold(0.0, f64::max) * f64::EPSILON * n.max(m) as f64;
    let rank = s.iter().filter(|s| **s > least).count();
    let k = if b.rank() == 1 { 1 } else { b.shape()[1] };
    let (p, q) = (product(a, &x)?.to_floats(), b.to_floats());
    let mut left = vec![0.0; k];
    p.iter().zip(&q).enumerate().for_each(|(i, (p, q))| left[i % k] += (p - q) * (p - q));
    let left = if rank == m && n > m { Array::floats(left, &[k]) } else { Array::floats(vec![], &[0]) };
    let c = s.len();
    Ok([x, left, Array::ints(vec![rank as i64], &[]), Array::floats(s, &[c])])
}
