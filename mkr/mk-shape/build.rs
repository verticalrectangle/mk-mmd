//! The library's shape files as one table in the binary: name and text.
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::{env, fs};

fn walk(folder: &Path, out: &mut Vec<PathBuf>) {
    for e in fs::read_dir(folder).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().is_some_and(|x| x == "shape") {
            out.push(p);
        }
    }
}

fn main() {
    let home = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets it")).join("library");
    println!("cargo::rerun-if-changed={}", home.display());
    let mut files = Vec::new();
    walk(&home, &mut files);
    let name = |p: &Path| p.strip_prefix(&home).expect("under it").with_extension("").to_string_lossy().replace('\\', "/");
    files.sort_by_key(|p| name(p));
    let mut text = String::from("pub const LIBRARY: &[(&str, &str)] = &[\n");
    for p in &files {
        writeln!(text, "    ({:?}, include_str!({:?})),", name(p), p).expect("a text grows");
    }
    text.push_str("];\n");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets it")).join("library.rs");
    fs::write(out, text).expect("the build folder can be written");
}
