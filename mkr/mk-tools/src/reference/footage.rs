//! Pexels' videos fetched into a project as footage for the `footage` frame effect, and described for the asset registry,
//! so that the credits name them.

use std::path::{Path, PathBuf};

use anyhow::Result;
use mk_base::config::resolve;
use serde_json::{Map, Value, json};

use super::pexels::{File, LICENSE, LICENSE_URL, MOST, Pexels, files, largest};
use super::web::download;
use crate::common::{text, usage};

/// In a project.
pub const FOLDER: &str = "footage";
const FORBIDDEN: &str = "identifiable people may not appear in a bad light or in a way that is offensive; do not sell unaltered copies; \
                         do not imply endorsement by the people or brands shown; do not redistribute or sell it on other stock photo or \
                         wallpaper platforms; not as part of a trademark or business name";

/// The shape of a video.
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Shape {
    Landscape,
    Portrait,
    Square,
}

impl Shape {
    pub fn of(w: u64, h: u64) -> Shape {
        match w.cmp(&h) {
            std::cmp::Ordering::Equal => Shape::Square,
            std::cmp::Ordering::Greater => Shape::Landscape,
            std::cmp::Ordering::Less => Shape::Portrait,
        }
    }

    pub fn said(self) -> &'static str {
        match self {
            Shape::Landscape => "landscape",
            Shape::Portrait => "portrait",
            Shape::Square => "square",
        }
    }
}

/// A video's title, from its page's address (`/video/<words>-<id>/`).
fn title(video: &Value) -> String {
    let page = video["url"].as_str().unwrap_or_default().trim_end_matches('/');
    let last = page.rsplit_once("/video/").map_or("", |(_, l)| l);
    let words = last.trim_end_matches(|c: char| c.is_ascii_digit()).replace('-', " ");
    let mut letters = words.trim().chars();
    match letters.next() {
        Some(c) if !last.contains('/') => c.to_uppercase().chain(letters).collect(),
        _ => format!("Pexels video {}", video["id"]),
    }
}

/// The registry's entry of a video that was fetched.
pub fn entry(video: &Value, path: &Path, file: &File) -> Map<String, Value> {
    let (name, author, page) = (title(video), video["user"]["name"].as_str(), video["user"]["url"].as_str());
    let by = match (author, page) {
        (Some(a), Some(p)) => format!(", video by {a} ({p})"),
        (Some(a), None) => format!(", video by {a}"),
        _ => ", video".into(),
    };
    let v = json!({
        "kind": "reference", "slug": format!("pexels_{}", video["id"]), "path": text(&resolve(path)), "name": name,
        "author": author, "author_url": page, "source_url": video["url"], "license": format!("{LICENSE} ({LICENSE_URL})"),
        "restrictions": FORBIDDEN, "credit": format!("\u{201c}{name}\u{201d}{by} on Pexels"), "tags": ["footage", "pexels"],
        "extra": {"pexels_id": video["id"], "rendition": file.said(), "size": [file.w, file.h], "fps": file.fps,
                  "duration_s": video["duration"]},
    });
    v.as_object().cloned().unwrap_or_default()
}

/// A video in the project's folder.
pub struct Got {
    pub path: PathBuf,
    pub video: Value,
    pub file: File,
    pub bytes: u64,
    /// Fetched now, not there already.
    pub fresh: bool,
}

/// The largest file of a video of at least `min_height` in `folder`, kept when one of its size is there.
pub fn fetch(web: &mut Pexels, id: i64, folder: &Path, min_height: u32, shape: Option<Shape>) -> Result<Got> {
    let video = web.video(id)?;
    if let (Some(want), Some(w), Some(h)) = (shape, video["width"].as_u64(), video["height"].as_u64())
        && Shape::of(w, h) != want
    {
        return Err(usage(format!("it is {} ({w}x{h}), not {}", Shape::of(w, h).said(), want.said())));
    }
    let all = files(&video);
    let Some(file) = largest(&all, min_height, MOST).cloned() else {
        let have: Vec<String> = all.iter().map(File::said).collect();
        let have = if have.is_empty() { "none".into() } else { have.join(", ") };
        let cap = MOST / 1_000_000;
        return Err(usage(format!("no rendition with a short side of {min_height} px or more under the {cap} MB cap (it has {have})")));
    };
    let path = folder.join(format!("pexels_{id}.mp4"));
    let there = std::fs::metadata(&path).ok().map(|m| m.len()).filter(|n| *n == file.size);
    let bytes = match there {
        Some(n) => n,
        None => download(&file.link, &path, MOST, Some(file.size).filter(|s| *s > 0))?,
    };
    Ok(Got { path, video, file, bytes, fresh: there.is_none() })
}
