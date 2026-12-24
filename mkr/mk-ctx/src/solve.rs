//! Solves kept: a stage calls `mkr_solve` itself, in this process, and its result is kept in the project's cache under a
//! key over everything the solve reads. The key is a [`mk_base::cache::Key`] (blake3): the solver's name and the version
//! of its code, then every input.

use crate::ctx::Ctx;
use anyhow::{Context, Result, ensure};
use mk_base::cache::Cache;
use mk_base::npz::{Array, Data, parse_npz, write_npz};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// A solve's result: its arrays by name and the numbers it reports.
#[derive(Clone, Debug, Default)]
pub struct Solved {
    pub arrays: BTreeMap<String, Array>,
    pub report: Value,
}

impl Solved {
    /// The array `name`, an error naming it where the solve gave none.
    pub fn array(&self, name: &str) -> Result<&Array> {
        self.arrays.get(name).with_context(|| format!("the solve gave no {name:?}"))
    }
}

/// A solve asked for: what a log line calls it, and its key ([`mk_base::cache::Key::finish`]).
#[derive(Clone, Debug)]
pub struct Job {
    pub tag: String,
    pub key: String,
}

/// A result and where it came from.
#[derive(Clone, Debug)]
pub struct Kept {
    pub solved: Solved,
    pub key: String,
    /// It was in the cache.
    pub hit: bool,
}

/// Where new results go: each is kept as soon as it is given, so a run that fails later keeps those before.
pub struct Keeper<'a> {
    cache: &'a Cache,
    op: &'a str,
    jobs: &'a [Job],
    out: Vec<Option<Kept>>,
}

impl Keeper<'_> {
    /// The result of the job `i` (its place in the jobs asked for).
    pub fn give(&mut self, i: usize, solved: Solved) -> Result<()> {
        let key = &self.jobs[i].key;
        let path = file(self.cache, self.op, key);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let report = Array { shape: Vec::new(), data: Data::Text(vec![serde_json::to_string(&solved.report)?]) };
        // whole or not at all for a build that reads it meanwhile
        let part = path.with_extension(format!("{}.part", std::process::id()));
        let arrays = solved.arrays.iter().map(|(k, a)| (k.as_str(), a)).chain([("report", &report)]);
        write_npz(&part, arrays, false)?;
        std::fs::rename(&part, &path)?;
        self.out[i] = Some(Kept { solved, key: key.clone(), hit: false });
        Ok(())
    }
}

fn file(cache: &Cache, op: &str, key: &str) -> PathBuf {
    cache.path(op, key, "npz")
}

fn load(cache: &Cache, op: &str, key: &str) -> Option<Kept> {
    // a file cut short is solved again
    let mut arrays = parse_npz(&cache.load(op, key, "npz").ok()??).ok()?;
    let report = match arrays.remove("report")?.data {
        Data::Text(t) => serde_json::from_str(t.first()?).ok()?,
        _ => return None,
    };
    Some(Kept { solved: Solved { arrays, report }, key: key.to_owned(), hit: true })
}

impl Ctx {
    /// The results of `jobs` in their order: those in the cache read (side by side), the others solved by one call of
    /// `run` with their places, which gives each to the keeper. `op` names the solver: the cache's folder.
    pub fn solve_all(&mut self, op: &str, jobs: &[Job], run: impl FnOnce(&[usize], &mut Keeper) -> Result<()>) -> Result<Vec<Kept>> {
        let cache = self.cache.clone();
        let mut out: Vec<Option<Kept>> = jobs.par_iter().map(|j| load(&cache, op, &j.key)).collect();
        for (j, _) in jobs.iter().zip(&out).filter(|(_, k)| k.is_some()) {
            self.log(format_args!("{op}: cached {} ({})", j.tag, j.key));
        }
        // two jobs of one key are one solve
        let mut todo: Vec<usize> = Vec::new();
        for i in (0..jobs.len()).filter(|&i| out[i].is_none()) {
            if todo.iter().all(|&t| jobs[t].key != jobs[i].key) {
                todo.push(i);
            }
        }
        if !todo.is_empty() {
            let t = std::time::Instant::now();
            let mut keeper = Keeper { cache: &cache, op, jobs, out };
            run(&todo, &mut keeper)?;
            out = keeper.out;
            let tags: Vec<&str> = todo.iter().map(|&i| jobs[i].tag.as_str()).collect();
            self.log(format_args!("{op}: solved in {:.1}s ({})", t.elapsed().as_secs_f64(), tags.join(", ")));
            for i in 0..jobs.len() {
                if out[i].is_none() {
                    out[i] = todo.iter().find(|&&t| jobs[t].key == jobs[i].key).and_then(|&t| out[t].clone());
                }
            }
        }
        let n = out.iter().flatten().count();
        ensure!(n == jobs.len(), "{op}: {} of {} solves gave no result", jobs.len() - n, jobs.len());
        Ok(out.into_iter().flatten().collect())
    }
}
