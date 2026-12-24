//! The user's config file (`~/.config/mk/config.toml`) and the `MK_*` environment over it.

use crate::table::Table;
use anyhow::{Context, Result, anyhow};
use std::path::{Path, PathBuf};

/// The user's settings.
#[derive(Clone, Debug)]
pub struct Config {
    /// The folder of the asset registry.
    pub assets: PathBuf,
    /// `mk play`'s command line; empty: the system's opener.
    pub player: String,
    /// The GPU the VAAPI encoder runs on.
    pub vaapi_device: String,
}

/// An environment variable that is set to something.
fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

pub fn config_path() -> PathBuf {
    expand(std::env::var("MK_CONFIG").as_deref().unwrap_or("~/.config/mk/config.toml"))
}

pub fn load() -> Result<Config> {
    let path = config_path();
    let named = || path.display().to_string();
    let file: toml::Table = if path.exists() {
        let text = std::fs::read_to_string(&path).with_context(named)?;
        crate::tomllib::loads(&text).map_err(|e| anyhow!("{}: {e}", path.display()))?
    } else {
        toml::Table::new()
    };
    let t = Table::new(&file, named());
    let text = |key: &str, var: &str, default: &str| -> Result<String> {
        env(var).map_or_else(|| Ok(t.str_opt(key)?.unwrap_or(default).to_owned()), Ok)
    };
    Ok(Config {
        assets: expand(&text("assets", "MK_ASSETS", "~/mk-assets")?),
        player: text("player", "MK_PLAYER", "")?,
        vaapi_device: text("vaapi_device", "MK_VAAPI_DEVICE", "/dev/dri/renderD128")?,
    })
}

/// The user's scratch folder (job folders, sockets, logs), made when it is not there.
pub fn cache_dir() -> Result<PathBuf> {
    let path = expand(std::env::var("MK_CACHE").as_deref().unwrap_or("~/.cache/mk"));
    std::fs::create_dir_all(&path).with_context(|| path.display().to_string())?;
    Ok(path)
}

/// A path as written by a person: `~` is the home folder.
pub fn expand(path: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    match (path.strip_prefix("~"), std::env::home_dir()) {
        (Ok(rest), Some(home)) if rest.as_os_str().is_empty() => home,
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path.to_owned(),
    }
}

/// `path` made absolute, its links and `..` followed as far as it exists.
pub fn resolve(path: impl AsRef<Path>) -> PathBuf {
    let path = expand(path);
    if let Ok(p) = path.canonicalize() {
        return p;
    }
    let path = std::path::absolute(&path).unwrap_or(path);
    let mut out = PathBuf::new();
    for c in path.components() {
        match c {
            std::path::Component::ParentDir => {
                out.pop();
            }
            c => {
                out.push(c);
                if let Ok(p) = out.canonicalize() {
                    out = p;
                }
            }
        }
    }
    out
}

/// `rel` in the folder `root` (`~` works; an absolute path stands as it is).
pub fn under(root: &Path, rel: impl AsRef<Path>) -> PathBuf {
    root.join(expand(rel))
}
