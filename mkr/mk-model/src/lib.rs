//! Characters: PMX and VRM files, the model maker, a model as a part of a scene.

use anyhow::Context;

pub mod part;
pub mod pmd;
pub mod pmx;

/// The PMX or PMD file at `path`, by its first bytes.
pub fn read(path: impl AsRef<std::path::Path>) -> anyhow::Result<pmx::Model> {
    let path = path.as_ref();
    let named = || format!("{}", path.display());
    let data = mk_base::reads::read(path).with_context(named)?;
    if data.starts_with(b"Pmd") { pmd::from_bytes(&data) } else { pmx::from_bytes(&data) }.with_context(named)
}
