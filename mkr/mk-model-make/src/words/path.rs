//! Lines of points.
//!
//! `smoothed(P, times)`: a line (n, c) rounded off: `times` over, each point but the ends goes half of the way to the middle
//! of its two neighbours.
//! `ring_faces(rings, around)`: the four-cornered faces between rings of `around` points each, one ring after the other.

use super::*;

pub const WORDS: &[Word] = &[("ring_faces", ring_faces), ("smoothed", smoothed)];

fn smoothed(c: &Call) -> Res<Value> {
    c.only(&["points", "times"])?;
    let a = array(c, 0, "points")?;
    let &[n, wide] = a.shape() else { return Err(value_error(format!("points: rows are needed, not {:?}", a.shape()))) };
    let mut now = a.to_floats();
    let mut next = now.clone();
    if n > 2 {
        for _ in 0..c.need(1, "times")?.need_whole("times")? {
            for (i, to) in next[wide..(n - 1) * wide].iter_mut().enumerate() {
                *to = 0.25 * now[i] + 0.5 * now[i + wide] + 0.25 * now[i + 2 * wide];
            }
            std::mem::swap(&mut now, &mut next);
        }
    }
    Ok(Array::floats(now, &[n, wide]).value())
}

fn ring_faces(c: &Call) -> Res<Value> {
    c.only(&["rings", "around"])?;
    let [rings, n] = [(0, "rings"), (1, "around")].map(|(i, name)| c.need(i, name).and_then(|v| v.need_whole(name)));
    let (rings, n) = (rings?, n?);
    let mut out: Vec<Value> = Vec::with_capacity(((rings - 1).max(0) * n.max(0)) as usize);
    for at in (1..rings).map(|i| (i - 1) * n) {
        for a in 0..n {
            let b = (a + 1) % n;
            out.push([at + a, at + b, at + n + b, at + n + a].map(Value::Int).to_vec().into());
        }
    }
    Ok(out.into())
}
