//! A zip file's entries, read from its bytes and written: `.npz` files and packed parts. Stored and deflated entries;
//! not the 4 GB and larger ZIP64 ones.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{Read, Write};

use anyhow::{Context, Result, bail, ensure};

fn u16_at(b: &[u8], at: usize) -> Result<usize> {
    Ok(u16::from_le_bytes(b.get(at..at + 2).context("the file is cut short")?.try_into()?) as usize)
}

fn u32_at(b: &[u8], at: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(b.get(at..at + 4).context("the file is cut short")?.try_into()?) as usize)
}

struct Entry<'a> {
    method: usize,
    raw: &'a [u8],
    size: usize,
    crc: u32,
}

/// The entries of a zip file by name; one is unpacked when it is asked for.
pub struct Zip<'a>(BTreeMap<&'a str, Entry<'a>>);

impl<'a> Zip<'a> {
    pub fn parse(b: &'a [u8]) -> Result<Zip<'a>> {
        let end = (0..b.len().saturating_sub(21)).rev().find(|&i| b[i..].starts_with(b"PK\x05\x06"));
        let end = end.context("it is no zip file, or it is cut short")?;
        let (count, mut at) = (u16_at(b, end + 10)?, u32_at(b, end + 16)?);
        let mut out = BTreeMap::new();
        for _ in 0..count {
            ensure!(b.get(at..at + 4) == Some(b"PK\x01\x02"), "its directory is damaged");
            let (method, packed, size) = (u16_at(b, at + 10)?, u32_at(b, at + 20)?, u32_at(b, at + 24)?);
            let (name, extra, note) = (u16_at(b, at + 28)?, u16_at(b, at + 30)?, u16_at(b, at + 32)?);
            let local = u32_at(b, at + 42)?;
            ensure!(packed != 0xffff_ffff && local != 0xffff_ffff, "an entry of 4 GB or more is not read");
            let key = std::str::from_utf8(b.get(at + 46..at + 46 + name).context("the file is cut short")?)?;
            let from = local + 30 + u16_at(b, local + 26)? + u16_at(b, local + 28)?;
            let raw = b.get(from..from + packed).context("the file is cut short")?;
            out.insert(key, Entry { method, raw, size, crc: u32_at(b, at + 16)? as u32 });
            at += 46 + name + extra + note;
        }
        Ok(Zip(out))
    }

    pub fn names(&self) -> impl Iterator<Item = &'a str> {
        self.0.keys().copied()
    }

    /// The bytes of the entry `name`, checked against their sum.
    pub fn get(&self, name: &str) -> Result<Cow<'a, [u8]>> {
        let e = self.0.get(name).with_context(|| format!("there is no {name} in it"))?;
        let out = match e.method {
            0 => Cow::Borrowed(e.raw),
            8 => {
                let mut v = Vec::with_capacity(e.size);
                flate2::read::DeflateDecoder::new(e.raw).read_to_end(&mut v).with_context(|| format!("its entry {name} is damaged"))?;
                Cow::Owned(v)
            }
            m => bail!("its entry {name} is packed by method {m}"),
        };
        let mut crc = flate2::Crc::new();
        crc.update(&out);
        ensure!(crc.sum() == e.crc, "its entry {name} is damaged");
        Ok(out)
    }
}

/// An entry ready to be put in a file: its sum, its size and its bytes as they are stored.
pub struct Packed {
    name: String,
    deflated: bool,
    crc: u32,
    size: usize,
    body: Vec<u8>,
}

impl Packed {
    /// `deflate`: pack it (what is packed already, a picture, is stored as it is).
    pub fn new(name: impl Into<String>, raw: Vec<u8>, deflate: bool) -> Result<Packed> {
        let mut crc = flate2::Crc::new();
        crc.update(&raw);
        let size = raw.len();
        let body = if deflate {
            let mut z = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            z.write_all(&raw)?;
            z.finish()?
        } else {
            raw
        };
        Ok(Packed { name: name.into(), deflated: deflate, crc: crc.sum(), size, body })
    }
}

/// The bytes of a zip file of these entries, in their order: the same entries make the same bytes.
pub fn write(entries: impl IntoIterator<Item = Packed>) -> Result<Vec<u8>> {
    let (mut out, mut dir, mut count) = (Vec::new(), Vec::new(), 0u16);
    for e in entries {
        let at = out.len();
        ensure!(at + e.body.len() < u32::MAX as usize && e.size < u32::MAX as usize, "a zip file of 4 GB or more is not written");
        let mut common = Vec::new();
        common.extend([20, 0, 0, 0]);
        common.extend(if e.deflated { [8, 0] } else { [0, 0] });
        common.extend([0, 0, 0x21, 0]); // 1 January 1980
        common.extend(e.crc.to_le_bytes());
        common.extend((e.body.len() as u32).to_le_bytes());
        common.extend((e.size as u32).to_le_bytes());
        common.extend((e.name.len() as u16).to_le_bytes());
        common.extend([0, 0]);
        out.extend(b"PK\x03\x04");
        out.extend(&common);
        out.extend(e.name.as_bytes());
        out.extend(e.body);
        dir.extend(b"PK\x01\x02\x14\x00");
        dir.extend(&common);
        dir.extend([0; 10]);
        dir.extend((at as u32).to_le_bytes());
        dir.extend(e.name.as_bytes());
        count = count.checked_add(1).context("a zip file of more than 65535 entries is not written")?;
    }
    let at = out.len();
    out.extend(&dir);
    out.extend(b"PK\x05\x06\x00\x00\x00\x00");
    out.extend(count.to_le_bytes());
    out.extend(count.to_le_bytes());
    out.extend((dir.len() as u32).to_le_bytes());
    out.extend((at as u32).to_le_bytes());
    out.extend([0, 0]);
    Ok(out)
}
