//! Cache folders and keys.
//!
//! A result is kept under a key made of everything it depends on: the inputs, and the code that computes it. The code's
//! part is worked out while compiling, from the source files a module names:
//!
//! ```ignore
//! const CODE: u64 = mk_base::code!("strands.rs", "strands.wgsl");
//! let k = Key::new("strands", CODE).pod(&points).json(&settings)?.file(&model)?.finish();
//! if let Some(bytes) = cache.load("strands", &k, "bin")? { ... }
//! ```
//!
//! so an edit to one of them makes the old results unreachable, with no version number to remember.

use crate::pyjson;
use anyhow::{Context, Result};
use serde::Serialize;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Files above this are known by their ends and their size.
const BIG: u64 = 64 << 20;

/// The digest of source files, worked out while compiling (paths relative to the file that says it): the version of the
/// code that makes a result. Name every file whose change changes the result.
#[macro_export]
macro_rules! code {
    ($($file:literal),+ $(,)?) => {{
        #[allow(long_running_const_eval)]
        const CODE: u64 = {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            $(h = $crate::cache::digest(h, include_bytes!($file));)+
            h
        };
        CODE
    }};
}

/// One more file into a [`code!`] digest, eight bytes a step.
pub const fn digest(mut h: u64, mut b: &[u8]) -> u64 {
    h ^= b.len() as u64;
    while let Some((word, rest)) = b.split_first_chunk::<8>() {
        h = (h ^ u64::from_le_bytes(*word)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 32;
        b = rest;
    }
    while let Some((byte, rest)) = b.split_first() {
        h = (h ^ *byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        b = rest;
    }
    h ^ (h >> 29)
}

/// A cache key in the making: every part goes in with its kind and its length, so no two lists of parts are one key.
pub struct Key(blake3::Hasher);

impl Key {
    /// A key for the results of `op`, made by the code of version `code` ([`code!`]).
    pub fn new(op: &str, code: u64) -> Key {
        let mut k = Key(blake3::Hasher::new());
        k.part(b'o', op.as_bytes());
        k.part(b'v', &code.to_le_bytes());
        k
    }

    fn part(&mut self, kind: u8, bytes: &[u8]) {
        self.0.update(&[kind]);
        self.0.update(&(bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
    }

    pub fn str(mut self, s: &str) -> Key {
        self.part(b's', s.as_bytes());
        self
    }

    /// Numbers by their bits.
    pub fn pod<T: bytemuck::NoUninit>(mut self, v: &[T]) -> Key {
        self.part(b'p', bytemuck::cast_slice(v));
        self
    }

    /// Any data by its JSON text. Tables count in the order they are written.
    pub fn json<T: Serialize + ?Sized>(mut self, v: &T) -> Result<Key> {
        self.part(b'j', pyjson::dumps(v, pyjson::Style::COMPACT.utf8())?.as_bytes());
        Ok(self)
    }

    /// A file by its name and content.
    pub fn file(mut self, path: &Path) -> Result<Key> {
        let name = path.file_name().unwrap_or_default();
        self.part(b'n', name.as_encoded_bytes());
        self.part(b'f', &fingerprint(path)?);
        Ok(self)
    }

    /// The key: 32 hex digits.
    pub fn finish(self) -> String {
        self.0.finalize().to_hex()[..32].to_owned()
    }
}

/// The content hash of a file (its ends and its size over 64 MB).
pub fn fingerprint(path: &Path) -> Result<[u8; 32]> {
    let work = || -> std::io::Result<[u8; 32]> {
        let mut f = File::open(path)?;
        let size = f.metadata()?.len();
        let mut h = blake3::Hasher::new();
        if size <= BIG {
            let mut bytes = Vec::with_capacity(size as usize);
            f.read_to_end(&mut bytes)?;
            h.update(&bytes);
        } else {
            let mut end = vec![0u8; 1 << 20];
            f.read_exact(&mut end)?;
            h.update(&end);
            f.seek(SeekFrom::End(-(1 << 20)))?;
            f.read_exact(&mut end)?;
            h.update(&end).update(&size.to_le_bytes());
        }
        Ok(*h.finalize().as_bytes())
    };
    work().with_context(|| path.display().to_string())
}

/// A folder of results: `<root>/<op>/<key>.<ext>`.
#[derive(Clone, Debug)]
pub struct Cache {
    root: PathBuf,
}

impl Cache {
    pub fn new(root: impl Into<PathBuf>) -> Cache {
        Cache { root: root.into() }
    }

    pub fn path(&self, op: &str, key: &str, ext: &str) -> PathBuf {
        self.root.join(op).join(format!("{key}.{ext}"))
    }

    /// The bytes of a result, or `None` when it is not there.
    pub fn load(&self, op: &str, key: &str, ext: &str) -> Result<Option<Vec<u8>>> {
        let p = self.path(op, key, ext);
        match std::fs::read(&p) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| p.display().to_string()),
        }
    }

    /// Writes a result: into a file of its own first, so a reader finds all of it or nothing.
    pub fn save(
        &self,
        op: &str,
        key: &str,
        ext: &str,
        write: impl FnOnce(&mut BufWriter<File>) -> Result<()>,
    ) -> Result<PathBuf> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let p = self.path(op, key, ext);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let tmp = p.with_extension(format!("{}-{n}.tmp", std::process::id()));
        let work = || -> Result<()> {
            std::fs::create_dir_all(self.root.join(op))?;
            let mut w = BufWriter::new(File::create(&tmp)?);
            write(&mut w)?;
            w.flush()?;
            drop(w);
            Ok(std::fs::rename(&tmp, &p)?)
        };
        work().inspect_err(|_| drop(std::fs::remove_file(&tmp))).with_context(|| p.display().to_string())?;
        Ok(p)
    }

    pub fn load_json<T: serde::de::DeserializeOwned>(&self, op: &str, key: &str) -> Result<Option<T>> {
        let Some(b) = self.load(op, key, "json")? else { return Ok(None) };
        let v = serde_json::from_slice(&b).with_context(|| self.path(op, key, "json").display().to_string())?;
        Ok(Some(v))
    }

    pub fn save_json<T: Serialize + ?Sized>(&self, op: &str, key: &str, data: &T) -> Result<PathBuf> {
        self.save(op, key, "json", |w| pyjson::dump(data, pyjson::Style::UTF8, w))
    }
}
