//! The published networks that find bodies, hands and faces, fetched once into the cache.

use std::path::PathBuf;

use anyhow::{Result, ensure};

use super::{store, web};

const FROM: &str = "https://storage.googleapis.com/mediapipe-models";
const ALL: [(&str, &str); 3] = [
    ("face_landmarker.task", "face_landmarker/face_landmarker"),
    ("hand_landmarker.task", "hand_landmarker/hand_landmarker"),
    ("pose_landmarker_full.task", "pose_landmarker/pose_landmarker_full"),
];
const MOST: u64 = 50_000_000;

/// The folder they are in, all of them there.
pub fn ensure() -> Result<PathBuf> {
    let folder = store::models()?;
    for (name, at) in ALL {
        let path = folder.join(name);
        let whole = || crate::nn::tflite::Bundle::open(&path).is_ok();
        if !whole() {
            eprintln!("  fetching model {name}");
            let url = format!("{FROM}/{at}/float16/1/{name}");
            web::download(&url, &path, MOST, None)?;
            ensure!(whole(), "{name}: what {url} gives is not a bundle of networks");
        }
    }
    Ok(folder)
}
