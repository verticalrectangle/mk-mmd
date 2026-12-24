//! `.npy` and `.npz` files, read and written: recorded cases, solver results, the base bodies' meshes.
//!
//! An array is its shape and its values in C order. Reading converts nothing: ask for the type the file holds, or for
//! `f64` / `i64` through [`Array::f64`] and [`Array::i64`], which widen.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

use crate::zip::{self, Packed, Zip};

#[derive(Clone, Debug, PartialEq)]
pub enum Data {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I16(Vec<i16>),
    I8(Vec<i8>),
    U64(Vec<u64>),
    U32(Vec<u32>),
    U16(Vec<u16>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
    /// Unicode text, an item each.
    Text(Vec<String>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub shape: Vec<usize>,
    pub data: Data,
}

macro_rules! kinds {
    ($m:ident) => {
        $m! {
            F64 f64 "<f8", F32 f32 "<f4", I64 i64 "<i8", I32 i32 "<i4", I16 i16 "<i2", I8 i8 "|i1",
            U64 u64 "<u8", U32 u32 "<u4", U16 u16 "<u2", U8 u8 "|u1"
        }
    };
}

macro_rules! from_vec {
    ($($k:ident $t:ty, $d:literal),*) => {};
    ($($k:ident $t:ident $d:literal),*) => {$(
        impl From<Vec<$t>> for Data {
            fn from(v: Vec<$t>) -> Self {
                Data::$k(v)
            }
        }
    )*};
}
kinds!(from_vec);

impl Array {
    pub fn new(shape: impl Into<Vec<usize>>, data: impl Into<Data>) -> Self {
        let a = Array { shape: shape.into(), data: data.into() };
        assert_eq!(a.shape.iter().product::<usize>(), a.len(), "the values do not fill the shape {:?}", a.shape);
        a
    }

    pub fn len(&self) -> usize {
        macro_rules! len {
            ($($k:ident $t:ident $d:literal),*) => {
                match &self.data { $(Data::$k(v) => v.len(),)* Data::Bool(v) => v.len(), Data::Text(v) => v.len() }
            };
        }
        kinds!(len)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The values as 64-bit floats, whatever number type the file holds.
    pub fn f64(&self) -> Result<Vec<f64>> {
        macro_rules! cast {
            ($($k:ident $t:ident $d:literal),*) => {
                match &self.data {
                    $(Data::$k(v) => v.iter().map(|&x| x as f64).collect(),)*
                    Data::Bool(v) => v.iter().map(|&x| x as u8 as f64).collect(),
                    Data::Text(_) => bail!("the array holds text, not numbers"),
                }
            };
        }
        Ok(kinds!(cast))
    }

    /// The values as 64-bit integers; an error for floats and text.
    pub fn i64(&self) -> Result<Vec<i64>> {
        Ok(match &self.data {
            Data::I64(v) => v.clone(),
            Data::I32(v) => v.iter().map(|&x| x as i64).collect(),
            Data::I16(v) => v.iter().map(|&x| x as i64).collect(),
            Data::I8(v) => v.iter().map(|&x| x as i64).collect(),
            Data::U64(v) => v.iter().map(|&x| i64::try_from(x)).collect::<Result<_, _>>()?,
            Data::U32(v) => v.iter().map(|&x| x as i64).collect(),
            Data::U16(v) => v.iter().map(|&x| x as i64).collect(),
            Data::U8(v) => v.iter().map(|&x| x as i64).collect(),
            Data::Bool(v) => v.iter().map(|&x| x as i64).collect(),
            Data::F64(_) | Data::F32(_) | Data::Text(_) => bail!("the array does not hold integers"),
        })
    }

    /// Rows of `K` 64-bit floats: an array of shape (n, K).
    pub fn rows<const K: usize>(&self) -> Result<Vec<[f64; K]>> {
        ensure!(self.shape.last() == Some(&K), "the array's shape {:?} does not end in {K}", self.shape);
        Ok(self.f64()?.as_chunks::<K>().0.to_vec())
    }
}

/// Fortran-ordered values put in C order.
fn c_order<T: Clone>(v: Vec<T>, shape: &[usize]) -> Vec<T> {
    let mut stride = vec![1; shape.len()];
    for i in 1..shape.len() {
        stride[i] = stride[i - 1] * shape[i - 1];
    }
    let mut at = vec![0; shape.len()];
    (0..v.len())
        .map(|_| {
            let x = v[at.iter().zip(&stride).map(|(a, s)| a * s).sum::<usize>()].clone();
            for d in (0..shape.len()).rev() {
                at[d] += 1;
                if at[d] < shape[d] {
                    break;
                }
                at[d] = 0;
            }
            x
        })
        .collect()
}

/// The value of `key` in a `.npy` header (a Python dict literal with these three keys).
fn field<'a>(head: &'a str, key: &str) -> Result<&'a str> {
    let at = head.find(&format!("'{key}':")).with_context(|| format!("the .npy header has no {key}"))?;
    Ok(head[at + key.len() + 3..].trim_start())
}

/// A `.npy` file's bytes.
pub fn parse_npy(b: &[u8]) -> Result<Array> {
    ensure!(b.len() > 10 && &b[..6] == b"\x93NUMPY", "not a .npy file");
    let (at, n) = match b[6] {
        1 => (10, u16::from_le_bytes([b[8], b[9]]) as usize),
        2 | 3 if b.len() > 12 => (12, u32::from_le_bytes(b[8..12].try_into()?) as usize),
        v => bail!(".npy version {v} is not known"),
    };
    let head = std::str::from_utf8(b.get(at..at + n).context("the .npy header is cut short")?)?;
    let body = &b[at + n..];
    let descr = field(head, "descr")?;
    let descr = descr.strip_prefix('\'').and_then(|d| d.split('\'').next()).context("structured .npy types are not read")?;
    let fortran = field(head, "fortran_order")?.starts_with("True");
    let shape = field(head, "shape")?;
    let shape = shape[1..].split(')').next().context("the .npy header's shape")?;
    let shape: Vec<usize> = shape.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::parse).collect::<Result<_, _>>()?;
    let count: usize = shape.iter().product();
    macro_rules! read {
        ($($k:ident $t:ident $d:literal),*) => {
            match descr {
                $(d if d == $d || (std::mem::size_of::<$t>() == 1 && d[1..] == $d[1..]) => {
                    const S: usize = std::mem::size_of::<$t>();
                    let raw = body.get(..count * S).context("the .npy file is cut short")?;
                    let v: Vec<$t> = raw.as_chunks::<S>().0.iter().map(|c| $t::from_le_bytes(*c)).collect();
                    Data::$k(if fortran { c_order(v, &shape) } else { v })
                })*
                "|b1" => {
                    let v: Vec<bool> = body.get(..count).context("the .npy file is cut short")?.iter().map(|&x| x != 0).collect();
                    Data::Bool(if fortran { c_order(v, &shape) } else { v })
                }
                d if d.starts_with("<U") => {
                    let w: usize = d[2..].parse()?;
                    let raw = body.get(..count * w * 4).context("the .npy file is cut short")?;
                    let item = |i: usize| {
                        raw[i * w * 4..(i + 1) * w * 4].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c))
                            .map(|c| char::from_u32(c).context("not a character")).collect::<Result<String>>()
                            .map(|s| s.trim_end_matches('\0').to_string())
                    };
                    let v = (0..count).map(item).collect::<Result<Vec<_>>>()?;
                    Data::Text(if fortran { c_order(v, &shape) } else { v })
                }
                d => bail!("the .npy type {d} is not read"),
            }
        };
    }
    let data = kinds!(read);
    Ok(Array { shape, data })
}

/// An array as a `.npy` file's bytes.
pub fn npy_bytes(a: &Array) -> Vec<u8> {
    let mut body: Vec<u8> = Vec::new();
    macro_rules! write {
        ($($k:ident $t:ident $d:literal),*) => {
            match &a.data {
                $(Data::$k(v) => { v.iter().for_each(|x| body.extend(x.to_le_bytes())); $d.to_string() })*
                Data::Bool(v) => { body.extend(v.iter().map(|&x| x as u8)); "|b1".into() }
                Data::Text(v) => {
                    let w = v.iter().map(|s| s.chars().count()).max().unwrap_or(0).max(1);
                    for s in v {
                        s.chars().map(u32::from).chain(std::iter::repeat(0)).take(w).for_each(|c| body.extend(c.to_le_bytes()));
                    }
                    format!("<U{w}")
                }
            }
        };
    }
    let descr: String = kinds!(write);
    let dims: Vec<String> = a.shape.iter().map(|d| d.to_string()).collect();
    let shape = if dims.len() == 1 { format!("({},)", dims[0]) } else { format!("({})", dims.join(", ")) };
    let mut head = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    while (10 + head.len() + 1) % 64 != 0 {
        head.push(' ');
    }
    head.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend((head.len() as u16).to_le_bytes());
    out.extend(head.as_bytes());
    out.extend(body);
    out
}

/// Every array of a `.npz` file's bytes by name.
pub fn parse_npz(b: &[u8]) -> Result<BTreeMap<String, Array>> {
    let z = Zip::parse(b)?;
    let array = |name: &'_ str| parse_npy(&z.get(name)?).with_context(|| format!("the .npz entry {name}"));
    z.names().map(|n| Ok((n.trim_end_matches(".npy").to_string(), array(n)?))).collect()
}

pub fn read_npz(path: &Path) -> Result<BTreeMap<String, Array>> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse_npz(&b).with_context(|| format!("reading {}", path.display()))
}

pub fn read_npy(path: &Path) -> Result<Array> {
    let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    parse_npy(&b).with_context(|| format!("reading {}", path.display()))
}

/// Writes a `.npz` file, deflated when `pack` (numpy's `savez_compressed`), else stored (`savez`).
pub fn write_npz<'a>(path: &Path, arrays: impl IntoIterator<Item = (&'a str, &'a Array)>, pack: bool) -> Result<()> {
    let entries = arrays.into_iter().map(|(name, a)| Packed::new(format!("{name}.npy"), npy_bytes(a), pack));
    let out = zip::write(entries.collect::<Result<Vec<_>>>()?)?;
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}
