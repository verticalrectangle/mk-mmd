//! A scene that was read from a file and changed in a few places, saved again: the key arrays are the file's, copied (the
//! filesystem shares their blocks where it can), with only the keys written since put in.

use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result};
use mkr_rig::scene::Scene as Doc;

/// Where in the key arrays each curve's keys stand, by the curves' order in the file; the same for the handles of those
/// that have them.
pub(crate) struct Places {
    pub keys: Vec<usize>,
    pub ext: Vec<usize>,
    /// The arrays' lengths: keys, handles.
    pub len: [usize; 2],
    /// The curves whose keys the arrays do not hold yet; none: every array is written whole.
    pub fresh: Option<Vec<usize>>,
}

/// The stretches of an array no curve uses.
struct Holes(Vec<[usize; 2]>, usize);

impl Holes {
    fn of(mut used: Vec<[usize; 2]>, len: usize) -> Holes {
        used.sort_unstable();
        let mut at = 0;
        let mut free = Vec::new();
        for [s, n] in used.into_iter().chain([[len, 0]]) {
            if s > at {
                free.push([at, s - at]);
            }
            at = at.max(s + n);
        }
        Holes(free, len)
    }

    /// The first stretch of `n`, else the array's end.
    fn take(&mut self, n: usize) -> usize {
        if let Some(h) = self.0.iter_mut().find(|h| h[1] >= n) {
            let at = h[0];
            *h = [at + n, h[1] - n];
            return at;
        }
        self.1 += n;
        self.1 - n
    }
}

impl Places {
    /// One after the other, as a whole file has them.
    pub fn whole(d: &Doc, order: &[usize]) -> Places {
        let mut p = Places { keys: Vec::with_capacity(order.len()), ext: Vec::with_capacity(order.len()), len: [0; 2], fresh: None };
        for k in order.iter().map(|&c| d.keys(c)) {
            p.keys.push(p.len[0]);
            p.ext.push(p.len[1]);
            p.len[0] += k.len();
            p.len[1] += if k.ext.is_some() { k.len() } else { 0 };
        }
        p
    }

    /// As in the file the scene was read from; keys written since where it has room, a camera's new ones in the place of
    /// its old. None when most of the keys are new.
    pub fn amended(d: &Doc, order: &[usize]) -> Option<Places> {
        let fresh: Vec<usize> = (0..order.len()).filter(|&i| d.fcurves[order[i]].own.is_some()).collect();
        if fresh.iter().map(|&i| d.keys(order[i]).len()).sum::<usize>() > d.keys.frame.len() / 4 {
            return None;
        }
        let kept = || order.iter().map(|&c| &d.fcurves[c]).filter(|f| f.own.is_none());
        let mut keys = Holes::of(kept().map(|f| f.keys).collect(), d.keys.frame.len());
        let mut ext = Holes::of(kept().filter_map(|f| Some([f.ext?, f.keys[1]])).collect(), d.keys.ext_f32.len());
        let mut p = Places { keys: Vec::with_capacity(order.len()), ext: Vec::with_capacity(order.len()), len: [0; 2], fresh: Some(fresh) };
        for &c in order {
            let f = &d.fcurves[c];
            let k = d.keys(c);
            p.keys.push(if f.own.is_some() { keys.take(k.len()) } else { f.keys[0] });
            p.ext.push(if f.own.is_some() && k.ext.is_some() { ext.take(k.len()) } else { f.ext.unwrap_or(0) });
        }
        p.len = [keys.1, ext.1];
        Some(p)
    }
}

/// The array file `from` copied to `to`, with `pieces` (a place, in bytes, and what stands there) put in.
pub(crate) fn patched<'a>(from: &Path, to: &Path, pieces: impl Iterator<Item = (usize, &'a [u8])>) -> Result<()> {
    let work = || -> std::io::Result<()> {
        std::fs::copy(from, to)?;
        let mut f = File::options().write(true).open(to)?;
        for (at, b) in pieces {
            f.seek(SeekFrom::Start(at as u64))?;
            f.write_all(b)?;
        }
        Ok(())
    };
    work().with_context(|| format!("{}", to.display()))
}
