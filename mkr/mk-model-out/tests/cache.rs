//! The part cache: an unchanged spec makes nothing again, a changed key makes the part that read it and those after it.
mod gold;

use gold::folder;
use mk_model_core::part::{Material, Mesh, Part, Texture};
use mk_model_core::reads::Reads;
use mk_model_core::spec::Spec;
use mk_model_out::partcache::{KEEP, PartCache};
use std::path::{Path, PathBuf};

fn path(s: &str) -> Vec<String> {
    s.split('.').map(str::to_owned).collect()
}

/// Makes `body` (reads body.*), `head` (reads its texture's file) and `hair` (reads hair.*) as the driver does, and says
/// which it had to make.
fn build(cache: &PartCache, spec: &Spec, maker: &Path) -> Vec<&'static str> {
    let (mut keys, mut made) = (Vec::new(), Vec::new());
    for name in ["body", "head", "hair"] {
        let chain = cache.chain(name, 1, &keys, name);
        let key = match cache.find(spec, &chain) {
            Some((key, e)) => {
                assert_eq!((e.part.name.as_str(), e.info.as_slice(), e.part.notes[0].as_str()), (name, name.as_bytes(), "WARNING kept"));
                key
            }
            None => {
                made.push(name);
                let mut r = Reads::default();
                r.seen.insert(path(&format!("{name}.size")));
                r.missed.insert(path(&format!("{name}.extra")));
                r.listed.insert(path(&format!("{name}.list")));
                let part = Part { name: name.into(), notes: vec!["WARNING kept".into()], ..Default::default() };
                let files = if name == "hair" { vec![maker.to_owned()] } else { Vec::new() };
                cache.store(spec, &chain, &r, &files, &part, name.as_bytes())
            }
        };
        keys.push(key);
    }
    made
}

fn spec(dir: &Path, text: &str) -> Spec {
    let file = dir.join("model.toml");
    std::fs::write(&file, text).unwrap();
    Spec::load(&file.display().to_string(), &[]).unwrap()
}

const TEXT: &str = "[body]\nsize = 1.0\nlist = { a = 1 }\n[head]\nsize = \"face.png\"\n[hair]\nsize = [1, 2]\n[other]\nx = 1\n";

#[test]
fn only_what_changed_and_what_hangs_on_it_is_made_again() {
    let d = folder("cache");
    let (face, maker) = (d.join("face.png"), d.join("hair.mk"));
    std::fs::write(&face, "a").unwrap();
    std::fs::write(&maker, "a").unwrap();
    let cache = PartCache::new(Some(d.join("parts"))).unwrap();
    let run = |text: &str| build(&cache, &spec(&d, text), &maker);
    assert_eq!(run(TEXT), ["body", "head", "hair"]);
    assert!(run(TEXT).is_empty(), "nothing changed");
    assert!(run(&TEXT.replace("x = 1", "x = 2")).is_empty(), "nobody read that key");
    assert_eq!(run(&TEXT.replace("[1, 2]", "[1, 3]")), ["hair"], "the last one alone");
    assert_eq!(run(&TEXT.replace("size = 1.0", "size = 2.0")), ["body", "head", "hair"], "all hang on the first");
    assert_eq!(run(&TEXT.replace("[hair]", "[hair]\nextra = 1")), ["hair"], "a key it looked for is there now");
    assert_eq!(run(&TEXT.replace("{ a = 1 }", "{ a = 1, b = 2 }")), ["body", "head", "hair"], "a table it went through grew");
    assert!(run(TEXT).is_empty(), "the first build is still there");
    std::fs::write(&face, "changed").unwrap();
    assert_eq!(run(TEXT), ["head", "hair"], "the file a value names changed");
    std::fs::write(&maker, "changed").unwrap();
    assert_eq!(run(TEXT), ["hair"], "the file the maker is written in changed");
}

#[test]
fn a_part_comes_back_whole_and_a_broken_entry_is_none() {
    let d = folder("cache_whole");
    let cache = PartCache::new(Some(d.clone())).unwrap();
    let a = gold::data("character.npz");
    let mut parts = gold::parts(&gold::json(&a, "parts"), &a);
    parts[0].textures = vec![Texture { file: "a.png".into(), image: image::RgbaImage::from_fn(9, 5, |x, y| image::Rgba([x as u8, y as u8, 7, (x * 20) as u8])) }];
    parts.push(Part { meshes: vec![Mesh::default()], materials: vec![Material::default()], ..Default::default() });
    let s = spec(&d, "");
    let chains: Vec<PathBuf> = (0..parts.len()).map(|i| cache.chain("p", i as u64, &[], "")).collect();
    for (p, c) in parts.iter().zip(&chains) {
        cache.store(&s, c, &Reads::default(), &[], p, &[]);
        assert!(cache.find(&s, c).unwrap().1.part == *p);
    }
    let file = std::fs::read_dir(&chains[0]).unwrap().flatten().map(|f| f.path()).find(|f| f.extension().unwrap() == "part").unwrap();
    let whole = std::fs::read(&file).unwrap();
    std::fs::write(&file, &whole[..whole.len() / 2]).unwrap();
    assert!(cache.find(&s, &chains[0]).is_none());
}

#[test]
fn a_chain_keeps_its_last_few_entries() {
    let d = folder("cache_keep");
    let cache = PartCache::new(Some(d.clone())).unwrap();
    let chain = cache.chain("p", 1, &[], "");
    let of = |i: usize| spec(&d, &format!("size = {i}"));
    let reads = Reads { seen: [path("size")].into(), ..Default::default() };
    for i in 0..KEEP + 2 {
        cache.store(&of(i), &chain, &reads, &[], &Part::default(), &[]);
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    assert!(cache.find(&of(1), &chain).is_none() && cache.find(&of(2), &chain).is_some());
    assert_eq!(std::fs::read_dir(&chain).unwrap().count(), 2 * KEEP);
}
