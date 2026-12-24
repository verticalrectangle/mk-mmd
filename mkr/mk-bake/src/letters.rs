//! Texts: letters as surfaces the walk makes from their keyed numbers.

use std::collections::BTreeSet;
use std::sync::Arc;

use anyhow::{Result, bail};
use mk_build::typed::{Channel, Word};
use mkr_rig::bakerows::{Maker, Shape, Shaped};
use mkr_rig::scene::Owner;

/// A word as the walk asks for it; `columns`: which of its columns the materials read.
#[derive(Debug)]
struct Letters {
    word: Arc<Word>,
    columns: Vec<String>,
}

impl Letters {
    fn values(&self, v: &[f64]) -> mk_build::typed::Values {
        let n = self.word.values.len();
        let numbers: Vec<f32> = v[..n].iter().map(|&x| x as f32).collect();
        let mut out = self.word.at(&numbers);
        out.track = v.get(n..n + 2).map(|p| [p[0], p[1]]);
        out
    }
}

impl Shaped for Letters {
    fn key(&self, v: &[f64]) -> Vec<u64> {
        self.word.key(&self.values(v))
    }

    fn surface(&self, v: &[f64]) -> Shape {
        let s = self.word.shape(&self.values(v));
        let column = |k: &String| s.columns.iter().find(|c| c.0 == *k).map_or(Vec::new(), |c| c.2.clone());
        Shape { columns: self.columns.iter().map(column).collect(), positions: s.co, normals: s.normal, triangles: s.tris, slots: s.slots }
    }
}

/// The property a channel of a word is.
pub fn channel(word: &Word, c: Channel) -> (Owner, String) {
    let owner = Owner { collection: "node_groups".into(), name: word.tree.clone(), embedded: None };
    (owner, format!("nodes[\"{}\"].outputs[0].default_value", c.name()))
}

/// The maker of a text's surface; `reads`: what its materials read of a mesh.
pub fn maker(name: &str, word: &Arc<Word>, reads: &BTreeSet<String>) -> Result<Maker> {
    let has = word.shape(&word.unkeyed()).columns;
    let mut columns: Vec<(String, usize)> = Vec::new();
    for key in reads {
        if key == "generated" {
            bail!("text '{name}': its materials read Generated, which letters do not carry");
        }
        // a map asked for by no name is the one there is
        let c = has.iter().find(|c| c.0 == key || (key == "uv:" && c.0.starts_with("uv:")));
        columns.extend(c.map(|c| (c.0.to_owned(), c.1)));
    }
    columns.dedup();
    Ok(Maker {
        by: Arc::new(Letters { word: word.clone(), columns: columns.iter().map(|c| c.0.clone()).collect() }),
        values: word.values.iter().map(|(c, v)| { let (o, p) = channel(word, *c); (o, p, f64::from(*v)) }).collect(),
        follows: word.track().map(str::to_owned),
        attrs: columns,
    })
}
