//! Files of published weights, mapped into memory and read as they lie there: safetensors, CTranslate2's `model.bin`. And
//! where they are kept: the Hugging Face cache of the user, filled once.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    I32,
    I16,
    I8,
}

impl Dtype {
    pub fn size(self) -> usize {
        match self {
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::I16 => 2,
            Dtype::I8 => 1,
        }
    }
}

#[derive(Clone)]
enum Bytes {
    Map(Arc<Mmap>),
    Own(Arc<Vec<u8>>),
}

/// The values of one weight, in their file or made here.
#[derive(Clone)]
pub struct Weight {
    bytes: Bytes,
    at: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
}

impl std::fmt::Debug for Weight {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{:?} {:?}", self.dtype, self.shape)
    }
}

/// The 16-bit float nearest to a value.
pub fn half(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = (b >> 16 & 0x8000) as u16;
    let exp = (b >> 23 & 0xff) as i32 - 112;
    let man = b & 0x7f_ffff;
    if exp >= 31 {
        let nan = (b >> 23 & 0xff) == 0xff && man != 0;
        return sign | 0x7c00 | (nan as u16) << 9;
    }
    // Rounded to even: `rest` is what is cut off, `tie` half of the last place.
    let round = |kept: u32, rest: u32, tie: u32| kept + (rest > tie || rest == tie && kept & 1 == 1) as u32;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let (man, cut) = (man | 0x80_0000, (14 - exp) as u32);
        return sign | round(man >> cut, man & ((1 << cut) - 1), 1 << (cut - 1)) as u16;
    }
    sign | round((exp as u32) << 10 | man >> 13, man & 0x1fff, 0x1000) as u16
}

/// A 16-bit float's value.
#[inline(always)]
pub fn full(h: u16) -> f32 {
    // The exponent put in the 32-bit float's place, then the bias made up for by a product: it also puts the small numbers
    // that have no leading one right.
    let v = f32::from_bits((h as u32 & 0x7fff) << 13) * f32::from_bits(0x7780_0000);
    let v = if h & 0x7c00 == 0x7c00 { f32::from_bits((h as u32 & 0x3ff) << 13 | 0x7f80_0000) } else { v };
    f32::from_bits(v.to_bits() | (h as u32 & 0x8000) << 16)
}

/// A type weights are read as.
pub trait Real: Copy + Send + Sync + Default + bytemuck::Pod {
    fn of_f32(v: f32) -> Self;
    fn of_f16(v: u16) -> Self;
}

impl Real for f32 {
    #[inline(always)]
    fn of_f32(v: f32) -> f32 {
        v
    }
    #[inline(always)]
    fn of_f16(v: u16) -> f32 {
        full(v)
    }
}

impl Real for u16 {
    #[inline(always)]
    fn of_f32(v: f32) -> u16 {
        half(v)
    }
    #[inline(always)]
    fn of_f16(v: u16) -> u16 {
        v
    }
}

impl Weight {
    pub fn own(shape: Vec<usize>, values: Vec<f32>) -> Weight {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        let bytes = bytemuck::cast_slice(&values).to_vec();
        Weight { bytes: Bytes::Own(Arc::new(bytes)), at: 0, dtype: Dtype::F32, shape }
    }

    pub fn map(file: &Arc<Mmap>, at: usize, dtype: Dtype, shape: Vec<usize>) -> Result<Weight> {
        let end = shape.iter().try_fold(dtype.size(), |n, d| n.checked_mul(*d)).and_then(|n| n.checked_add(at));
        ensure!(end.is_some_and(|e| e <= file.len()), "a weight of shape {shape:?} runs past the end of its file");
        Ok(Weight { bytes: Bytes::Map(file.clone()), at, dtype, shape })
    }

    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn bytes(&self) -> &[u8] {
        let all: &[u8] = match &self.bytes {
            Bytes::Map(m) => m,
            Bytes::Own(v) => v,
        };
        &all[self.at..self.at + self.len() * self.dtype.size()]
    }

    /// What tells this weight from another: its place in memory, which stays while anyone holds it.
    pub fn key(&self) -> usize {
        self.bytes().as_ptr() as usize
    }

    /// The same values under another shape.
    pub fn reshaped(&self, shape: Vec<usize>) -> Weight {
        assert_eq!(shape.iter().product::<usize>(), self.len());
        Weight { shape, ..self.clone() }
    }

    /// The values `offset + sum(index * stride)` for every index of `shape`, in order.
    pub fn read<T: Real>(&self, offset: usize, shape: &[usize], strides: &[usize]) -> Vec<T> {
        match self.dtype {
            Dtype::F32 => gather(self.bytes(), offset, shape, strides, |b: [u8; 4]| T::of_f32(f32::from_le_bytes(b))),
            Dtype::F16 => gather(self.bytes(), offset, shape, strides, |b: [u8; 2]| T::of_f16(u16::from_le_bytes(b))),
            Dtype::I32 => gather(self.bytes(), offset, shape, strides, |b: [u8; 4]| T::of_f32(i32::from_le_bytes(b) as f32)),
            Dtype::I16 => gather(self.bytes(), offset, shape, strides, |b: [u8; 2]| T::of_f32(i16::from_le_bytes(b) as f32)),
            Dtype::I8 => gather(self.bytes(), offset, shape, strides, |b: [u8; 1]| T::of_f32(b[0] as i8 as f32)),
        }
    }

    /// All values, in their order.
    pub fn values(&self) -> Vec<f32> {
        self.read(0, &[self.len()], &[1])
    }
}

/// Values of `N` bytes read through strides, on all cores: columns in blocks, so a transposed matrix does not walk through
/// memory a page a value.
fn gather<const N: usize, T: Real>(
    bytes: &[u8],
    offset: usize,
    shape: &[usize],
    strides: &[usize],
    get: impl Fn([u8; N]) -> T + Sync,
) -> Vec<T> {
    let src = bytes.as_chunks::<N>().0;
    let total: usize = shape.iter().product();
    if total == 0 {
        return Vec::new();
    }
    let rank = shape.len();
    // Rows of the last axis; blocks of 16 rows of the last but one.
    let n = shape.last().copied().unwrap_or(1);
    let s = strides.last().copied().unwrap_or(1);
    let row_at = |mut row: usize| {
        let mut at = offset;
        for a in (0..rank.saturating_sub(1)).rev() {
            at += row % shape[a] * strides[a];
            row /= shape[a];
        }
        at
    };
    let mut out = vec![T::default(); total];
    out.par_chunks_mut(n * 16).enumerate().for_each(|(block, part)| {
        let rows: Vec<usize> = (0..part.len() / n).map(|i| row_at(block * 16 + i)).collect();
        if s == 1 {
            for (row, &at) in part.chunks_exact_mut(n).zip(&rows) {
                for (o, b) in row.iter_mut().zip(&src[at..at + n]) {
                    *o = get(*b);
                }
            }
            return;
        }
        for from in (0..n).step_by(16) {
            for (row, &at) in part.chunks_exact_mut(n).zip(&rows) {
                for (i, o) in row[from..(from + 16).min(n)].iter_mut().enumerate() {
                    *o = get(src[at + (from + i) * s]);
                }
            }
        }
    });
    out
}

/// Named weights.
pub struct Weights {
    path: PathBuf,
    all: HashMap<String, Weight>,
}

pub(super) fn open(path: &Path) -> Result<Arc<Mmap>> {
    let file = File::open(path).with_context(|| path.display().to_string())?;
    // SAFETY: weights are downloaded once and never written again; a file cut short under a running mk would end it, as it
    // would any program that maps its weights.
    Ok(Arc::new(unsafe { Mmap::map(&file) }.with_context(|| path.display().to_string())?))
}

impl Weights {
    pub fn safetensors(path: &Path) -> Result<Weights> {
        let map = open(path)?;
        let bad = || format!("{} is not a safetensors file", path.display());
        let head = map.first_chunk::<8>().with_context(bad)?;
        let n = u64::from_le_bytes(*head) as usize;
        let table: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(map.get(8..8usize.saturating_add(n)).with_context(bad)?).with_context(bad)?;
        let mut all = HashMap::new();
        for (name, t) in table.into_iter().filter(|(k, _)| k != "__metadata__") {
            let dtype = match t["dtype"].as_str() {
                Some("F32") => Dtype::F32,
                Some("F16") => Dtype::F16,
                Some("I32") => Dtype::I32,
                Some(_) => continue,
                None => bail!(bad()),
            };
            let shape = t["shape"].as_array().with_context(bad)?.iter().filter_map(|v| Some(v.as_u64()? as usize)).collect();
            let at = t["data_offsets"][0].as_u64().with_context(bad)? as usize;
            all.insert(name, Weight::map(&map, 8 + n + at, dtype, shape)?);
        }
        Ok(Weights { path: path.into(), all })
    }

    /// CTranslate2's `model.bin`: a version, what the model is, then per weight its name, shape, type and values; then names
    /// that stand for another weight.
    pub fn ctranslate2(path: &Path) -> Result<Weights> {
        let map = open(path)?;
        let mut at = 0usize;
        let mut take = |n: usize| -> Result<&[u8]> {
            let b = map.get(at..at.saturating_add(n)).with_context(|| format!("{} ends early", path.display()))?;
            at += n;
            Ok(b)
        };
        macro_rules! int {
            ($t:ty) => {
                <$t>::from_le_bytes(take(size_of::<$t>())?.try_into()?) as usize
            };
        }
        macro_rules! name {
            () => {{
                let n = int!(u16);
                String::from_utf8_lossy(take(n)?).trim_end_matches('\0').to_owned()
            }};
        }
        let version = int!(u32);
        ensure!((5..=6).contains(&version), "{}: a model.bin of version {version} is not known", path.display());
        let _what = name!();
        int!(u32);
        let mut all = HashMap::new();
        for _ in 0..int!(u32) {
            let name = name!();
            let rank = int!(u8);
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                shape.push(int!(u32));
            }
            let kind = int!(u8);
            let bytes = int!(u32);
            let start = take(bytes)?.as_ptr() as usize - map.as_ptr() as usize;
            let dtype = match kind {
                0 => Dtype::F32,
                1 => Dtype::I8,
                2 => Dtype::I16,
                3 => Dtype::I32,
                4 => Dtype::F16,
                k => bail!("{}: weight {name} has the unknown type {k}", path.display()),
            };
            all.insert(name, Weight::map(&map, start, dtype, shape)?);
        }
        for _ in 0..int!(u32) {
            let (alias, name) = (name!(), name!());
            if let Some(w) = all.get(&name).cloned() {
                all.insert(alias, w);
            }
        }
        Ok(Weights { path: path.into(), all })
    }

    pub fn get(&self, name: &str) -> Result<Weight> {
        self.all.get(name).cloned().with_context(|| format!("{}: no weight {name}", self.path.display()))
    }

    pub fn has(&self, name: &str) -> bool {
        self.all.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = (&String, &Weight)> {
        self.all.iter()
    }
}

/// A file from the web, whole or not at all. `curl` does it.
pub fn download(url: &str, to: &Path) -> Result<()> {
    let folder = to.parent().context("a download needs a folder")?;
    std::fs::create_dir_all(folder).with_context(|| folder.display().to_string())?;
    let part = to.with_extension(format!("part{}", std::process::id()));
    let done = Command::new("curl")
        .args(["--fail", "--location", "--silent", "--show-error", "--retry", "3", "--output"])
        .arg(&part)
        .arg(url)
        .output()
        .context("curl did not start (is it installed?)")?;
    if !done.status.success() {
        let _ = std::fs::remove_file(&part);
        bail!("{url}: {}", String::from_utf8_lossy(&done.stderr).trim());
    }
    std::fs::rename(&part, to).with_context(|| to.display().to_string())
}

/// `file` of a Hugging Face repository (`owner/name`): from the user's cache, or downloaded into it. The cache is the one the
/// Python libraries use, laid out as they do, so what they fetched is found.
pub fn hugging_face(repo: &str, file: &str) -> Result<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let hub = match (var("HF_HUB_CACHE"), var("HF_HOME")) {
        (Some(p), _) => p,
        (None, Some(home)) => home.join("hub"),
        (None, None) => mk_base::config::expand("~/.cache/huggingface/hub"),
    };
    let folder = hub.join(format!("models--{}", repo.replace('/', "--")));
    let head = folder.join("refs/main");
    let mut commits: Vec<String> = std::fs::read_to_string(&head).into_iter().map(|s| s.trim().to_owned()).collect();
    commits.extend(
        std::fs::read_dir(folder.join("snapshots"))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned()),
    );
    let at = |commit: &str| folder.join("snapshots").join(commit).join(file);
    if let Some(p) = commits.iter().map(|c| at(c)).find(|p| p.exists()) {
        return Ok(p);
    }
    eprintln!("  fetching {repo} {file}");
    // The commit `main` stands at names the folder.
    let info = Command::new("curl")
        .args(["--fail", "--location", "--silent", "--show-error"])
        .arg(format!("https://huggingface.co/api/models/{repo}"))
        .output()
        .context("curl did not start (is it installed?)")?;
    ensure!(info.status.success(), "{repo}: {}", String::from_utf8_lossy(&info.stderr).trim());
    let info: serde_json::Value = serde_json::from_slice(&info.stdout)?;
    let commit = info["sha"].as_str().with_context(|| format!("{repo}: Hugging Face names no commit"))?;
    let to = at(commit);
    download(&format!("https://huggingface.co/{repo}/resolve/{commit}/{file}"), &to)?;
    if !head.exists() {
        std::fs::create_dir_all(folder.join("refs"))?;
        std::fs::write(&head, commit)?;
    }
    Ok(to)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixteen_bit_floats_round_trip() {
        for h in 0..=u16::MAX {
            let v = full(h);
            if v.is_nan() {
                assert_eq!(h & 0x7c00, 0x7c00);
            } else {
                assert_eq!(half(v), h, "{v}");
            }
        }
        assert_eq!(half(1.0 + 1.0 / 2048.0), 0x3c00); // a tie goes to the even one
        assert_eq!(half(1.0 + 3.0 / 2048.0), 0x3c02);
        assert_eq!(half(65520.0), 0x7c00);
    }
}
