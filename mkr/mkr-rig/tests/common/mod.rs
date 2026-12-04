//! The recorded cases on disk: a case file `NAME.json` is kept gzipped as `NAME.json.gz`, or as the member `NAME` of
//! its folder's `cases.gz` (gzipped JSON, `{NAME: the file's text}`), by `tests/trim_cases.py`. These read any of the
//! three, and list a folder with each gzipped file and each member under its `.json` name.
#![allow(dead_code)]

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// A folder's `cases.gz`, read once.
fn bundle(dir: &Path) -> Option<Arc<HashMap<String, String>>> {
    static BUNDLES: OnceLock<Mutex<HashMap<PathBuf, Option<Arc<HashMap<String, String>>>>>> = OnceLock::new();
    let mut all = BUNDLES.get_or_init(Default::default).lock().unwrap();
    all.entry(dir.to_path_buf())
        .or_insert_with(|| {
            let file = std::fs::File::open(dir.join("cases.gz")).ok()?;
            let mut text = String::new();
            flate2::read::GzDecoder::new(file).read_to_string(&mut text).unwrap();
            Some(Arc::new(serde_json::from_str(&text).unwrap()))
        })
        .clone()
}

/// The member of its folder's `cases.gz` a `NAME.json` path names.
fn member(path: &Path) -> Option<String> {
    let stem = path.file_name()?.to_str()?.strip_suffix(".json")?;
    bundle(path.parent()?)?.get(stem).cloned()
}

fn gz(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".gz");
    PathBuf::from(s)
}

/// The bytes of `path`, of `path.gz` unzipped, or of its member of the folder's `cases.gz`.
pub fn read(path: impl AsRef<Path>) -> std::io::Result<Vec<u8>> {
    let path = path.as_ref();
    match std::fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && gz(path).is_file() => {
            let mut out = Vec::new();
            flate2::read::GzDecoder::new(std::fs::File::open(gz(path))?).read_to_end(&mut out)?;
            Ok(out)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => member(path).map(String::into_bytes).ok_or(e),
        r => r,
    }
}

/// `read` as text.
pub fn read_to_string(path: impl AsRef<Path>) -> std::io::Result<String> {
    String::from_utf8(read(path)?).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Whether `path`, `path.gz` or its member of the folder's `cases.gz` is there.
pub fn exists(path: impl AsRef<Path>) -> bool {
    let path = path.as_ref();
    path.exists() || gz(path).is_file() || member(path).is_some()
}

/// A folder's entry, a gzipped case under its `.json` name.
pub struct Entry(PathBuf);

impl Entry {
    pub fn path(&self) -> PathBuf {
        self.0.clone()
    }
    pub fn file_name(&self) -> std::ffi::OsString {
        self.0.file_name().unwrap().to_owned()
    }
}

/// `std::fs::read_dir` with `NAME.json.gz` and the members `NAME` of `cases.gz` listed as `NAME.json`.
pub fn read_dir(dir: impl AsRef<Path>) -> std::io::Result<impl Iterator<Item = std::io::Result<Entry>>> {
    let dir = dir.as_ref();
    let members: Vec<std::io::Result<Entry>> = bundle(dir)
        .map(|b| b.keys().map(|k| Ok(Entry(dir.join(format!("{k}.json"))))).collect())
        .unwrap_or_default();
    let files = std::fs::read_dir(dir)?.filter_map(|e| match e {
        Ok(e) => {
            let p = e.path();
            if p.file_name().is_some_and(|n| n == "cases.gz") {
                return None;
            }
            Some(Ok(match p.to_str().and_then(|s| s.strip_suffix(".json.gz")) {
                Some(stem) => Entry(PathBuf::from(format!("{stem}.json"))),
                None => Entry(p),
            }))
        }
        Err(e) => Some(Err(e)),
    });
    Ok(files.chain(members))
}
