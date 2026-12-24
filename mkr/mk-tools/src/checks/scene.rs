//! The built scene a check or a question reads: which one, and opened with its meshes.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use mk_base::config::{expand, resolve};
use mk_base::project::Project;
use mk_scene::{Object, Scene};

/// A scene file: a folder with `scene.json`.
pub fn is_scene(path: &Path) -> bool {
    path.join("scene.json").is_file()
}

/// The scene to read: `arg` when given, else what the project's last build left. `None`: the project names no build.
pub fn scene_for(arg: Option<&Path>, proj: Option<&Project>) -> Result<Option<PathBuf>> {
    let path = match (arg, proj.and_then(|p| p.blend.as_deref())) {
        (Some(a), _) => {
            let a = resolve(expand(a));
            if a.extension().is_some_and(|e| e == "blend") { a.with_extension("scene") } else { a }
        }
        (None, Some(b)) => resolve(b).with_extension("scene"),
        (None, None) => return Ok(None),
    };
    if !is_scene(&path) {
        bail!("{}: no built scene there (mk build makes it)", path.display());
    }
    Ok(Some(path))
}

/// Opens a scene file, each mesh that a part or a stage made found where its build record says.
pub fn open(path: &Path) -> Result<Scene> {
    let mut sc = Scene::read(path)?;
    let record = crate::common::read_json(&path.join("build.json")).unwrap_or_default();
    for (name, dir) in record["mesh_dirs"].as_object().into_iter().flatten() {
        if let (Some(ob), Some(dir)) = (sc.find::<Object>(name), dir.as_str()) {
            sc.mesh_dump(ob, dir.into())?;
        }
    }
    Ok(sc)
}
