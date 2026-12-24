//! What a build reads from outside. Every file is noted where it is read, as it stands then, so that the next build can
//! tell whether anything it would read is another: a file by its size and when it was written, and where only the time is
//! another by what is in it; one that is looked for and not there as absent, a folder that is listed by the names in it.
//!
//! Code a build runs names each file it opens, looks for or lists with [`note`] (or reads it with [`read`]); a file only
//! the build itself wrote (its caches, its scene) is not noted.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::UNIX_EPOCH;

/// How a path stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum State {
    Absent,
    /// Its size, and when it was written (nanoseconds since 1970).
    File(u64, u64),
    /// A digest of the names in it.
    Folder(u64),
}

/// Paths as they stood.
pub type Stood = Vec<(PathBuf, State)>;

/// What a finished build read: a path as it stood, a file with the hash of what was in it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Read(PathBuf, State, #[serde(default, skip_serializing_if = "Option::is_none")] Option<String>);

/// `noted` and what `last` knows of other paths; a file `last` knows as it stands is not read for its hash again.
pub fn known(noted: Stood, last: Vec<Read>) -> Vec<Read> {
    let mut all: BTreeMap<PathBuf, (State, Option<String>)> = last.into_iter().map(|Read(p, s, h)| (p, (s, h))).collect();
    for (p, s) in noted {
        if all.get(&p).is_none_or(|l| l.0 != s) {
            all.insert(p, (s, None));
        }
    }
    all.into_par_iter()
        .map(|(p, (s, h))| {
            let h = h.or_else(|| matches!(s, State::File(..)).then(|| content(&p)).flatten());
            Read(p, s, h)
        })
        .collect()
}

/// None when anything is another than it was; else whether a file was only written again with the same in it (its new
/// time is taken).
pub fn still(reads: &mut [Read]) -> Option<bool> {
    let mut again = Vec::new();
    for (i, Read(p, was, hash)) in reads.iter().enumerate() {
        match (*was, state(p)) {
            (was, now) if was == now => {}
            (State::File(a, _), now @ State::File(b, _)) if a == b && hash.is_some() => again.push((i, now)),
            _ => return None,
        }
    }
    if !again.par_iter().all(|(i, _)| content(&reads[*i].0) == reads[*i].2) {
        return None;
    }
    again.iter().for_each(|(i, now)| reads[*i].1 = *now);
    Some(!again.is_empty())
}

/// The hash of a file's bytes; None where it cannot be read.
fn content(path: &Path) -> Option<String> {
    let mut h = blake3::Hasher::new();
    h.update_reader(std::fs::File::open(path).ok()?).ok()?;
    Some(h.finalize().to_hex()[..32].to_owned())
}

/// Whether each is as it was.
pub fn stand(paths: &[(PathBuf, State)]) -> bool {
    paths.iter().all(|(p, s)| state(p) == *s)
}

pub fn state(path: &Path) -> State {
    let Ok(m) = std::fs::metadata(path) else { return State::Absent };
    if m.is_dir() {
        let mut names: Vec<_> = std::fs::read_dir(path).into_iter().flatten().flatten().map(|e| e.file_name()).collect();
        names.sort_unstable();
        let mut h = blake3::Hasher::new();
        names.iter().for_each(|n| {
            h.update(n.as_encoded_bytes()).update(&[0]);
        });
        return State::Folder(h.finalize().as_bytes()[..8].iter().fold(0, |a, b| a << 8 | u64::from(*b)));
    }
    let at = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).unwrap_or_default();
    State::File(m.len(), at.as_nanos() as u64)
}

type Noted = Mutex<BTreeMap<PathBuf, State>>;
static WATCHES: Mutex<Vec<Weak<Noted>>> = Mutex::new(Vec::new());

/// Everything noted by this process while it lives. Two builds at once in one process each see what both read.
pub struct Watch(Arc<Noted>);

impl Watch {
    pub fn start() -> Watch {
        let noted = Arc::new(Noted::default());
        WATCHES.lock().unwrap_or_else(PoisonError::into_inner).push(Arc::downgrade(&noted));
        Watch(noted)
    }

    /// What was noted so far, each path as it stood when it was first noted.
    pub fn noted(&self) -> Stood {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|(p, s)| (p.clone(), *s)).collect()
    }
}

/// Notes a file or folder before it is read, looked for or listed.
pub fn note(path: impl AsRef<Path>) {
    let mut open = WATCHES.lock().unwrap_or_else(PoisonError::into_inner);
    open.retain(|w| w.strong_count() > 0);
    if open.is_empty() {
        return;
    }
    let path = path.as_ref();
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    for w in open.iter().filter_map(Weak::upgrade) {
        if let Entry::Vacant(v) = w.lock().unwrap_or_else(PoisonError::into_inner).entry(path.clone()) {
            v.insert(state(&path));
        }
    }
}

/// [`std::fs::read`] of a noted file.
pub fn read(path: impl AsRef<Path>) -> std::io::Result<Vec<u8>> {
    note(&path);
    std::fs::read(path)
}

/// Whether a noted path is a file that is there.
pub fn is_file(path: impl AsRef<Path>) -> bool {
    note(&path);
    path.as_ref().is_file()
}
