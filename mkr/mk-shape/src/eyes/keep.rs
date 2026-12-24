//! The last look in a file, so that the next run of a command can say what changed.
use std::io::{Read, Write};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::{DMat3, DVec3};
use mk_geo::Poly;

use super::{Eyes, Item, Look};

const MAGIC: &[u8; 8] = b"mkeyes02";

impl Look {
    /// Writes the forms' shapes and places (a few hundred kilobytes).
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut o = MAGIC.to_vec();
        let count = |o: &mut Vec<u8>, n: usize| o.extend((n as u32).to_le_bytes());
        count(&mut o, self.forms.len());
        for f in &self.forms {
            count(&mut o, f.name.len());
            o.extend(f.name.as_bytes());
            o.extend(f.key);
            o.extend(bytemuck::cast_slice(&f.turn.to_cols_array()));
            o.extend(bytemuck::cast_slice(&f.at.to_array()));
            count(&mut o, f.body.v.len());
            o.extend(bytemuck::cast_slice(&f.body.v));
            count(&mut o, f.body.tri.len());
            o.extend(bytemuck::cast_slice(&f.body.tri));
        }
        // whole or not at all: another run may be reading
        let part = path.with_extension(format!("{}.part", std::process::id()));
        let at = || format!("{}", path.display());
        std::fs::File::create(&part).and_then(|mut f| f.write_all(&o)).with_context(at)?;
        std::fs::rename(&part, path).with_context(at)
    }

    /// Reads a look; `None` when there is none or it is another version's.
    pub fn load(eyes: &mut Eyes, path: &Path) -> Result<Option<Look>> {
        let mut b = Vec::new();
        match std::fs::File::open(path) {
            Ok(mut f) => f.read_to_end(&mut b).with_context(|| format!("{}", path.display()))?,
            Err(_) => return Ok(None),
        };
        if !b.starts_with(MAGIC) {
            return Ok(None);
        }
        let mut rest = &b[MAGIC.len()..];
        let mut take = |n: usize| -> Result<Vec<u8>> {
            ensure!(rest.len() >= n, "{} is cut short", path.display());
            let (a, b) = rest.split_at(n);
            rest = b;
            Ok(a.to_vec())
        };
        let number = |b: Vec<u8>| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        let n = number(take(4)?);
        let mut items = Vec::new();
        let mut keys = Vec::new();
        for _ in 0..n {
            let len = number(take(4)?);
            let name = String::from_utf8(take(len)?)?;
            keys.push(<[u8; 32]>::try_from(take(32)?).expect("32 bytes"));
            let turn: Vec<f64> = bytemuck::pod_collect_to_vec(&take(72)?);
            let at: Vec<f64> = bytemuck::pod_collect_to_vec(&take(24)?);
            let len = number(take(4)?);
            let v: Vec<[f32; 3]> = bytemuck::pod_collect_to_vec(&take(12 * len)?);
            let len = number(take(4)?);
            let tri: Vec<[u32; 3]> = bytemuck::pod_collect_to_vec(&take(12 * len)?);
            ensure!(tri.iter().flatten().all(|&i| (i as usize) < v.len()), "{} is broken", path.display());
            let mesh = Poly::new(v.into_iter().map(|p| DVec3::from(p.map(f64::from))).collect(), tri.into_iter().collect());
            let mut i = Item::new(name, mesh);
            i.turn = DMat3::from_cols_slice(&turn);
            i.at = DVec3::from_slice(&at);
            items.push(i);
        }
        let mut look = eyes.look(&items);
        // a shape is known by what it was made from, not by what was kept of it
        for ((f, key), i) in look.forms.iter_mut().zip(keys).zip(&items) {
            (f.key, f.at) = (key, i.at);
        }
        Ok(Some(look))
    }
}
