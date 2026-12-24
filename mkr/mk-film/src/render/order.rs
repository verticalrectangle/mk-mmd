//! The order a cut-out look laid its pieces in, picture by picture, kept beside an output's frames for `mk check`'s
//! order_flips (mk-tools, checks/order.rs): {"pieces": {key: {group: [materials]}}, "files": {picture: {"frame", "shot",
//! "look", "pieces": key, "order"}}}.

use super::RenderPlan;
use anyhow::{Context, Result};
use serde_json::{Map, Value, json};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub const FILE: &str = "order.json";

/// The pieces of a look's pictures: the materials of each group.
pub(crate) struct Pieces {
    key: String,
    groups: Map<String, Value>,
}

impl Pieces {
    /// `groups`: that of nothing, then each material's.
    pub(crate) fn of(materials: &[&str], groups: &[u32]) -> Pieces {
        let mut out = Map::new();
        for (m, g) in materials.iter().zip(groups.iter().skip(1)) {
            if let Value::Array(of) = out.entry(g.to_string()).or_insert_with(|| json!([])) {
                of.push((*m).into());
            }
        }
        let mut h = blake3::Hasher::new();
        materials.iter().zip(groups.iter().skip(1)).for_each(|(m, g)| _ = h.update(m.as_bytes()).update(&[0]).update(&g.to_le_bytes()));
        Pieces { key: h.finalize().to_hex()[..12].to_owned(), groups: out }
    }
}

/// What a render will say of the order of its pictures' pieces.
pub struct Order {
    log: PathBuf,
    root: PathBuf,
    pieces: Vec<Option<Arc<Pieces>>>,
    /// The pictures of the plan that have pieces, by their path in `root`.
    files: HashSet<String>,
}

impl RenderPlan {
    /// Has mkr write the order down in the file `log`; the plan's pictures are named in the folder `root`.
    pub fn order(&mut self, root: &Path, log: PathBuf) -> Order {
        let pieces = std::mem::take(&mut self.looks.pieces);
        let mut files = HashSet::new();
        if let Some(looks) = self.request.looks.as_mut().and_then(|l| l.outputs.get_mut(&self.output)) {
            for (_, f) in looks.finish.iter().filter(|(id, _)| pieces[**id].is_some()) {
                files.extend(f.files().iter().filter_map(|p| relative(root, p)));
            }
            looks.order = Some(log.clone());
        }
        Order { log, root: root.to_owned(), pieces, files }
    }
}

fn relative(root: &Path, file: &Path) -> Option<String> {
    Some(file.strip_prefix(root).ok()?.to_string_lossy().into_owned())
}

impl Order {
    /// Whether the plan has this picture in a look of pieces.
    pub fn has(&self, picture: &str) -> bool {
        self.files.contains(picture)
    }

    /// Puts what the render said into the folder `home`'s file, without the old records of the pictures that are `gone`.
    pub fn keep(&self, home: &Path, gone: impl Fn(&str) -> bool) -> Result<()> {
        let at = home.join(FILE);
        let old: Option<Value> = std::fs::read(&at).ok().and_then(|b| serde_json::from_slice(&b).ok());
        let was = old.is_some();
        let part = |k: &str| old.as_ref().and_then(|d| d[k].as_object()).cloned().unwrap_or_default();
        let (mut pieces, mut files) = (part("pieces"), part("files"));
        files.retain(|f, _| !gone(f));
        let said = std::fs::read_to_string(&self.log).unwrap_or_default();
        // a render that was stopped may have left half a line
        for mut r in said.lines().filter_map(|l| serde_json::from_str::<Value>(l).ok()) {
            let of = r["job"].as_u64().and_then(|j| self.pieces.get(j as usize)?.as_ref());
            let file = r["file"].as_str().and_then(|f| relative(&self.root, Path::new(f)));
            if let (Some(of), Some(file)) = (of, file) {
                pieces.entry(of.key.clone()).or_insert_with(|| of.groups.clone().into());
                let order = r["pieces"].take();
                files.insert(file, json!({"frame": r["frame"], "shot": r["shot"], "look": r["look"], "pieces": of.key, "order": order}));
            }
        }
        std::fs::remove_file(&self.log).ok();
        if files.is_empty() && !was {
            return Ok(());
        }
        let used: HashSet<&str> = files.values().filter_map(|r| r["pieces"].as_str()).collect();
        pieces.retain(|k, _| used.contains(k.as_str()));
        std::fs::create_dir_all(home).with_context(|| home.display().to_string())?;
        let half = home.join("order.json.part");
        std::fs::write(&half, serde_json::to_vec(&json!({"pieces": pieces, "files": files}))?)
            .and_then(|()| std::fs::rename(&half, &at))
            .with_context(|| at.display().to_string())
    }
}
