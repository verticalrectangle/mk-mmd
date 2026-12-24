//! Which text a name means: `library:mug` is a file inside the binary, `shapes/mug.shape` one of the project's, `import mug`
//! one beside the importing file, or the library's.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

include!(concat!(env!("OUT_DIR"), "/library.rs"));

/// Where a file's `import` looks before the library.
#[derive(Clone, Debug, Default)]
pub struct Home(pub Option<PathBuf>);

impl Home {
    /// Text and name of `import NAME` (`a.b`: b in the folder a).
    pub fn import(&self, name: &str) -> Option<(String, String)> {
        let name = name.replace('.', "/");
        let beside = self.0.as_ref().map(|f| f.join(format!("{name}.shape")));
        beside.iter().for_each(mk_base::reads::note);
        if let Some(p) = beside
            && let Ok(text) = std::fs::read_to_string(&p)
        {
            return Some((text, p.display().to_string()));
        }
        library(&name).or_else(|| shared(&name)).map(|t| (t.to_owned(), format!("library:{name}")))
    }
}

/// A file of the library by its name.
pub fn library(name: &str) -> Option<&'static str> {
    LIBRARY.binary_search_by(|f| f.0.cmp(name)).ok().map(|i| LIBRARY[i].1)
}
/// What only other files import lies in a folder (`theatre/theatre_pond`): its text by the name in the `import`.
fn shared(name: &str) -> Option<&'static str> {
    LIBRARY.iter().find(|f| f.0.rsplit_once('/').is_some_and(|(_, n)| n == name)).map(|f| f.1)
}
/// What a card can name: the files that lie in no folder.
pub fn names() -> impl Iterator<Item = &'static str> {
    LIBRARY.iter().map(|f| f.0).filter(|n| !n.contains('/'))
}

/// A shape file found.
#[derive(Clone, Debug)]
pub struct Source {
    pub text: String,
    /// For messages.
    pub file: String,
    pub home: Home,
}

/// What a `card = "..."` names, when it is a shape: `shapes/mug.shape` (from the project's folder) or a name of the
/// library. `None`: no shape has that name.
pub fn find(of: &str, project: Option<&Path>) -> Result<Option<Source>> {
    if of.ends_with(".shape") {
        let p = project.map_or_else(|| PathBuf::from(of), |f| f.join(of));
        mk_base::reads::note(&p);
        let text = std::fs::read_to_string(&p).with_context(|| p.display().to_string())?;
        return Ok(Some(Source { text, file: of.into(), home: Home(p.parent().map(Path::to_owned)) }));
    }
    let name = of.strip_prefix("library:").unwrap_or(of);
    Ok(library(name).map(|t| Source { text: t.into(), file: format!("library:{name}"), home: Home::default() }))
}

/// [`find`], for a command: a name nothing has is an error.
pub fn open(of: &str) -> Result<Source> {
    match find(of, None)? {
        Some(s) => Ok(s),
        None => bail!("{of}: no such shape; give a file (NAME.shape) or library:NAME ({} there)", LIBRARY.len()),
    }
}
