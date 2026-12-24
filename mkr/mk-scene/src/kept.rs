//! Walks kept: an object's or an armature's matrices on the frames of a walk asked before are read again only where a
//! write since may have changed them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use mk_base::xf::Matrix4;
use mkr_rig::eval::{Cut, Evaluator, Scope, Walk};
use mkr_rig::frame::Frame;
use rayon::prelude::*;

use crate::sample::narrow;
use crate::stand::Version;

/// Walks of fewer frames are not kept.
const SHORT: usize = 32;
/// The matrices kept, at most (bytes); the walks asked longest ago go first.
const ROOM: usize = 1 << 30;

/// What a walk reads of one thing: an object's world matrices, or bones' of an armature (by its place in the
/// evaluator's layout), frame after frame.
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum Column {
    World(usize),
    Bones(usize, Arc<[usize]>),
}
impl Column {
    fn width(&self) -> usize {
        match self {
            Column::World(_) => 1,
            Column::Bones(_, b) => b.len(),
        }
    }
    fn read(&self, fr: &Frame, out: &mut [Matrix4]) {
        match self {
            Column::World(o) => out[0] = narrow(&fr.matrix_world[*o]),
            Column::Bones(a, b) => out.iter_mut().zip(b.iter()).for_each(|(m, &b)| *m = narrow(&fr.bones[*a][b])),
        }
    }
}

struct Walked {
    v: Arc<Version>,
    frames: Vec<f64>,
    columns: HashMap<Column, Arc<Vec<Matrix4>>>,
}
impl Walked {
    fn size(&self) -> usize {
        self.columns.values().map(|c| c.len() * size_of::<Matrix4>()).sum()
    }
}

#[derive(Default)]
pub(crate) struct Kept(Vec<Walked>);

/// Rows of an array that threads write apart.
struct Rows(*mut Matrix4, usize);
unsafe impl Sync for Rows {}
impl Rows {
    /// # Safety
    /// No two threads take one row at once.
    #[allow(clippy::mut_from_ref)]
    unsafe fn row(&self, f: usize) -> &mut [Matrix4] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(f * self.1), self.1) }
    }
}

/// Walks `cut` over the frames `at` (places in `frames`): `take` gets each.
pub(crate) fn walk(ev: &Evaluator, cut: &Cut, frames: &[f64], at: &[usize], take: &(impl Fn(usize, &Frame) + Sync)) -> Result<()> {
    let run = at.len().div_ceil(rayon::current_num_threads() * 4).clamp(1, 64);
    let walks = Mutex::new(Vec::new());
    at.par_chunks(run).try_for_each(|fs| -> Result<()> {
        let kept = walks.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let mut w = kept.unwrap_or_else(|| Walk::new(ev));
        for &f in fs {
            ev.walk(cut, &mut w, frames[f])?;
            take(f, w.frame());
        }
        walks.lock().unwrap_or_else(|e| e.into_inner()).push(w);
        Ok(())
    })
}

impl Kept {
    /// The columns `want` on `frames`; `scope(columns)`: what the evaluator is to compute for some of them.
    pub fn read(
        &mut self,
        v: &Arc<Version>,
        frames: &[f64],
        want: &[Column],
        scope: impl Fn(&[&Column]) -> Scope,
    ) -> Result<Vec<Arc<Vec<Matrix4>>>> {
        let n = frames.len();
        let ev = v.ev()?;
        let keep = n >= SHORT && !want.is_empty();
        let mut was = None;
        if keep && let Some(i) = self.0.iter().position(|w| w.frames.len() == n && w.frames.iter().zip(frames).all(|(a, b)| a.to_bits() == b.to_bits())) {
            was = Some(self.0.remove(i));
        }
        let mut had: HashMap<Column, Arc<Vec<Matrix4>>> = HashMap::new();
        // The columns to read on some frames, and on all.
        let mut some: Vec<(&Column, Arc<Vec<Matrix4>>)> = Vec::new();
        let mut at: Vec<usize> = Vec::new();
        if let Some(w) = was {
            let same = Arc::ptr_eq(&w.v, v);
            let changes = if same { None } else { w.v.ev().ok().and_then(|old| ev.changes(old, frames)) };
            if same || changes.is_some() {
                let moved = |c: &Column| changes.as_ref().is_some_and(|x| match c {
                    Column::World(o) => x.objects[*o],
                    Column::Bones(a, b) => b.iter().any(|&b| x.bones[*a][b]),
                });
                let few = changes.as_ref().and_then(|c| c.frames.as_ref());
                for (c, m) in w.columns {
                    if !moved(&c) {
                        had.insert(c, m);
                    } else if few.is_some() && let Some(c) = want.iter().find(|w| **w == c) {
                        some.push((c, m));
                    }
                }
                at = few.map_or(vec![], |f| (0..n).filter(|&i| f[i]).collect());
            }
        }
        let mut all: Vec<&Column> = Vec::new();
        for c in want {
            if !had.contains_key(c) && !some.iter().any(|(k, _)| *k == c) && !all.contains(&c) {
                all.push(c);
            }
        }
        if !some.is_empty() && !at.is_empty() {
            let asked: Vec<&Column> = some.iter().map(|x| x.0).collect();
            let cut = ev.cut(&scope(&asked))?;
            some.par_iter_mut().for_each(|(_, m)| {
                Arc::make_mut(m);
            });
            let rows: Vec<(&Column, Rows)> =
                some.iter_mut().map(|(c, m)| (*c, Rows(Arc::get_mut(m).expect("just made its own").as_mut_ptr(), c.width()))).collect();
            walk(ev, &cut, frames, &at, &|f, fr| {
                // SAFETY: each frame is walked once.
                rows.iter().for_each(|(c, r)| c.read(fr, unsafe { r.row(f) }));
            })?;
        }
        had.extend(some.into_iter().map(|(c, m)| (c.clone(), m)));
        if !all.is_empty() {
            let cut = ev.cut(&scope(&all))?;
            let mut made: Vec<Vec<Matrix4>> = all.iter().map(|c| Vec::with_capacity(n * c.width())).collect();
            let rows: Vec<(&Column, Rows)> = all.iter().zip(&mut made).map(|(c, m)| (*c, Rows(m.as_mut_ptr(), c.width()))).collect();
            let every: Vec<usize> = (0..n).collect();
            walk(ev, &cut, frames, &every, &|f, fr| {
                // SAFETY: each frame is walked once; the memory is the vector's, and a matrix is plain numbers.
                rows.iter().for_each(|(c, r)| c.read(fr, unsafe { r.row(f) }));
            })?;
            for (c, mut m) in all.into_iter().zip(made) {
                // SAFETY: every row was written above.
                unsafe { m.set_len(n * c.width()) };
                had.insert(c.clone(), Arc::new(m));
            }
        }
        let got = want.iter().map(|c| had[c].clone()).collect();
        if keep {
            let new = Walked { v: v.clone(), frames: frames.to_vec(), columns: had };
            let mut room = ROOM;
            self.0.push(new);
            let from = self.0.iter().rposition(|w| {
                let size = w.size();
                let over = size > room;
                room = room.saturating_sub(size);
                over
            });
            self.0.drain(..from.map_or(0, |i| i + 1));
        }
        Ok(got)
    }
}
