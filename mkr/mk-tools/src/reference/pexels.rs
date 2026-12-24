//! Pexels' videos: search, what is known of one, which of its files to take, and fetching it.
//!
//! The API key comes from the desktop's keyring. It goes to api.pexels.com as a header and nowhere else: not into a command
//! line, a log, a file or an error.

use std::process::Command;

use anyhow::{Context, Result, bail};
use mk_base::pyjson::g;
use serde_json::{Map, Value, json};

use super::store::Set;
use super::web::{Curl, Web, download};
use crate::common::{output, quote, usage, which};

const API: &str = "https://api.pexels.com";
pub const LICENSE: &str = "Pexels License";
pub const LICENSE_URL: &str = "https://www.pexels.com/license/";
/// Bytes of one clip.
pub const MOST: u64 = 150_000_000;
/// Bytes of an answer of the API.
const MOST_SAID: u64 = 20_000_000;
/// Pages of a search.
const PAGES: usize = 10;

/// The API, with the key it wants.
pub struct Pexels {
    web: Web,
    secret: String,
}

impl Pexels {
    pub fn open() -> Result<Pexels> {
        let tool = which("secret-tool").context("secret-tool is not installed: the Pexels API key is in the keyring (libsecret)")?;
        let said = output(Command::new(tool).args(["lookup", "service", "pexels", "key", "api"]))?;
        let key = String::from_utf8_lossy(&said.stdout).trim().to_owned();
        if key.is_empty() || key.contains(['"', '\\', '\n']) {
            bail!("no Pexels API key in the keyring; store it with: secret-tool store --label=Pexels service pexels key api");
        }
        Ok(Pexels { web: Web::new(Curl::new("mk-ref/1.0"), 0.0), secret: format!("Authorization: {key}") })
    }

    fn get(&mut self, path: &str) -> Result<Value> {
        let body = self.web.get(&format!("{API}{path}"), Some(&self.secret), MOST_SAID)?;
        serde_json::from_slice(&body).context("Pexels' answer is not JSON")
    }

    /// What is known of one video.
    pub fn video(&mut self, id: i64) -> Result<Value> {
        self.get(&format!("/videos/videos/{id}")).map_err(|e| {
            if e.is::<crate::common::Usage>() { usage(format!("no Pexels video with id {id}")) } else { e }
        })
    }

    /// At most `n` videos that have a file worth taking, the best match first. `shape`: landscape, portrait, or any.
    pub fn search(&mut self, query: &str, n: usize, min_height: u32, shape: Option<&str>) -> Result<Vec<Value>> {
        if query.trim().is_empty() {
            return Err(usage("empty search query"));
        }
        let mut out: Vec<Value> = Vec::new();
        for page in 1..=PAGES {
            let mut path = format!("/videos/search?query={}&per_page={}&page={page}", quote(query).replace('/', "%2F"), n.clamp(15, 80));
            if let Some(s) = shape {
                path += &format!("&orientation={s}");
            }
            let said = self.get(&path)?;
            let videos = said["videos"].as_array().map_or(&[][..], Vec::as_slice);
            for v in videos {
                if out.len() < n && !out.iter().any(|o| o["id"] == v["id"]) {
                    out.extend(Some(summary(v, min_height)).filter(|s| !s["pick"].is_null()));
                }
            }
            if out.len() >= n || videos.is_empty() || said["next_page"].is_null() {
                break;
            }
        }
        Ok(out)
    }
}

/// One of a video's files.
#[derive(Clone, Debug, PartialEq)]
pub struct File {
    pub quality: Value,
    pub w: u32,
    pub h: u32,
    pub fps: f64,
    /// Bytes; 0: not said.
    pub size: u64,
    pub link: String,
}

impl File {
    fn of(v: &Value) -> Option<File> {
        let side = |k: &str| v[k].as_u64().filter(|n| *n > 0).map(|n| n as u32);
        Some(File {
            quality: v["quality"].clone(),
            w: side("width")?,
            h: side("height")?,
            fps: v["fps"].as_f64().unwrap_or(0.0),
            size: v["size"].as_u64().unwrap_or(0),
            link: v["link"].as_str().filter(|l| !l.is_empty())?.into(),
        })
    }

    pub fn short(&self) -> u32 {
        self.w.min(self.h)
    }

    /// `1280x720@25 2.9MB`.
    pub fn said(&self) -> String {
        let mb = if self.size > 0 { format!("{:.1}MB", self.size as f64 / 1e6) } else { "?MB".into() };
        format!("{}x{}@{} {mb}", self.w, self.h, g(self.fps))
    }

    fn fits(&self, min_height: u32, most: u64) -> bool {
        self.short() >= min_height && self.size <= most
    }

    fn pixels(&self) -> u64 {
        self.w as u64 * self.h as u64
    }
}

/// The MP4 files of a video, the smallest first.
pub fn files(video: &Value) -> Vec<File> {
    let all = video["video_files"].as_array().into_iter().flatten();
    let mut out: Vec<File> = all.filter(|f| f["file_type"] == "video/mp4").filter_map(File::of).collect();
    out.sort_by(|a, b| (a.short(), a.w).cmp(&(b.short(), b.w)).then(a.fps.total_cmp(&b.fps)));
    out
}

/// The smallest file whose short side is at least `min_height` and that is no bigger than `most`; of one size the one
/// with more frames a second (a blink lasts five at 30), up to 60.
pub fn smallest(files: &[File], min_height: u32, most: u64) -> Option<&File> {
    files.iter().filter(|f| f.fits(min_height, most)).min_by(|a, b| {
        (a.short(), a.pixels()).cmp(&(b.short(), b.pixels())).then(b.fps.min(60.0).total_cmp(&a.fps.min(60.0))).then(a.size.cmp(&b.size))
    })
}

/// The largest such file: what footage wants.
pub fn largest(files: &[File], min_height: u32, most: u64) -> Option<&File> {
    files.iter().filter(|f| f.fits(min_height, most)).min_by(|a, b| {
        (b.short(), b.pixels()).cmp(&(a.short(), a.pixels())).then(b.fps.min(60.0).total_cmp(&a.fps.min(60.0))).then(a.size.cmp(&b.size))
    })
}

/// What a set remembers of a video.
pub fn entry(video: &Value) -> Map<String, Value> {
    let files: Vec<Value> = files(video)
        .into_iter()
        .map(|f| json!({"quality": f.quality, "width": f.w, "height": f.h, "fps": f.fps, "size": f.size, "link": f.link}))
        .collect();
    let user = &video["user"];
    let all = json!({
        "id": video["id"], "source": "pexels", "url": video["url"], "author": user["name"], "author_url": user["url"],
        "license": LICENSE, "license_url": LICENSE_URL, "duration_s": video["duration"], "width": video["width"],
        "height": video["height"], "files": files,
    });
    match all {
        Value::Object(m) => m,
        _ => unreachable!("it was just made one"),
    }
}

/// A video as a search shows it; files too small to track are left out.
pub fn summary(video: &Value, min_height: u32) -> Value {
    let files = files(video);
    let pick = smallest(&files, min_height, MOST);
    let near: Vec<String> = files.iter().filter(|f| f.short() as f64 >= 0.75 * min_height as f64).map(File::said).collect();
    json!({
        "id": video["id"], "duration": video["duration"], "size": [video["width"], video["height"]],
        "fps": pick.or(files.last()).map(|f| f.fps), "renditions": near, "pick": pick.map(File::said), "url": video["url"],
        "user": video["user"]["name"], "user_url": video["user"]["url"], "license": LICENSE,
    })
}

/// A clip of a set in its smallest file of at least `min_height`, fetched unless it is there; which file that is.
pub fn fetch_clip(set: &Set, clip: &Value, min_height: u32) -> Result<String> {
    let stored = |c: &Value| -> Vec<File> { c["files"].as_array().into_iter().flatten().filter_map(File::of).collect() };
    let id = clip["id"].as_i64().unwrap_or_default();
    let have = stored(clip);
    let to = set.video(id);
    let Some(pick) = smallest(&have, min_height, MOST) else {
        let all: Vec<String> = have.iter().map(File::said).collect();
        return Err(usage(format!(
            "clip {id}: no mp4 file with a short side of {min_height} px or more and at most {} MB (it has {})",
            MOST / 1_000_000,
            if all.is_empty() { "none".into() } else { all.join(", ") }
        )));
    };
    if to.exists() {
        return Ok(pick.said());
    }
    let size = |f: &File| Some(f.size).filter(|s| *s > 0);
    let Err(old) = download(&pick.link, &to, MOST, size(pick)) else { return Ok(pick.said()) };
    // The link may have run out: the API gives a new one.
    let fresh = entry(&Pexels::open()?.video(id)?);
    let files = stored(&fresh.clone().into());
    set.put(fresh, None)?;
    let pick = smallest(&files, min_height, MOST).ok_or(old)?;
    download(&pick.link, &to, MOST, size(pick))?;
    Ok(pick.said())
}
