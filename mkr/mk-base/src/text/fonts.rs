//! The font of the labels drawn on sheets and marked images.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// The fonts other systems come with that have Japanese glyphs.
const USUAL: [&str; 3] =
    ["/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", "C:/Windows/Fonts/meiryo.ttc", "C:/Windows/Fonts/msgothic.ttc"];

/// A font file with Japanese glyphs for labels (morph, bone and material names): fontconfig's choice for Japanese, else the
/// usual one of the system. `None` when the machine has neither.
pub fn label_font() -> Option<PathBuf> {
    static FOUND: OnceLock<Option<PathBuf>> = OnceLock::new();
    let choice = || {
        let mut ask = Command::new("fc-match");
        ask.args(["-f", "%{file}", "sans-serif:lang=ja"]).stdin(Stdio::null()).stderr(Stdio::null());
        let said = ask.output().ok().and_then(|o| String::from_utf8(o.stdout).ok()).map(|s| PathBuf::from(s.trim()));
        said.into_iter().chain(USUAL.map(PathBuf::from)).find(|p| p.is_file())
    };
    FOUND.get_or_init(choice).clone()
}
