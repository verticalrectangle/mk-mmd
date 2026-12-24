//! A spec with a part file of its own: made, kept, made again when what it reads changes, and told of what nobody reads.

use mk_model_core::spec::Spec;
use mk_model_make::{Built, PartCache, build};
use std::path::PathBuf;

const PEG: &str = r#"
import numpy as np
from part import Bone, Material, Mesh, Part


def build(ctx):
    w = ctx.cfg.get("width", 0.1)
    ctx.log("wide", w)
    png = ctx.save_png("wood", np.full((2, 2, 3), 0.5))
    V = np.array([[0.0, 0.0, 0.0], [w, 0.0, 0.0], [0.0, 0.0, 1.0]])
    parent = ctx.cfg.get("parent", "")
    return Part("peg", bones=[Bone("全ての親", (0, 0, 0), parent=parent)], materials=[Material("wood", texture=png)],
                meshes=[Mesh("peg", V, [[0, 1, 2]], uv=np.zeros((3, 2)), mats=["wood"], weights={"全ての親": np.ones(3)})],
                info={"landmarks": {"top": V[2]}})
"#;
const CAP: &str = r#"
from part import Part


def build(ctx):
    assert ctx.land["top"][2] == 1.0
    assert ctx.need("peg").meshes[0].verts.shape == (3, 3)
    ctx.log("on the peg")
    return Part("cap")
"#;

struct Home(PathBuf);

impl Home {
    fn new(name: &str) -> Home {
        let at = std::env::temp_dir().join(format!("mk-driver-{name}-{}", std::process::id()));
        std::fs::create_dir_all(at.join("parts")).unwrap();
        std::fs::write(at.join("parts/peg.shape"), PEG).unwrap();
        std::fs::write(at.join("parts/cap.shape"), CAP).unwrap();
        std::fs::write(at.join("model.toml"), "[model]\nparts = [\"peg\", \"cap\"]\n[peg]\nwidth = 0.25\n").unwrap();
        Home(at)
    }

    fn build(&self, set: &[&str]) -> anyhow::Result<Built> {
        let set: Vec<String> = set.iter().map(|s| s.to_string()).collect();
        build(&Spec::load(self.0.join("model.toml").to_str().unwrap(), &set)?, &[], Some(&PartCache::new(Some(self.0.join("cache")))?))
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn a_part_is_made_again_only_when_what_it_reads_changes() {
    let home = Home::new("kept");
    let first = home.build(&[]).unwrap();
    assert_eq!(first.cached, [false, false]);
    assert_eq!(first.parts[0].meshes[0].verts[1].x, 0.25);
    assert_eq!(first.parts[0].textures[0].file, "peg_wood.png");
    assert_eq!(first.parts[0].textures[0].image.get_pixel(1, 1).0, [128, 128, 128, 255]);

    let again = home.build(&[]).unwrap();
    assert_eq!(again.cached, [true, true]);
    assert_eq!(again.parts, first.parts);

    // a key the cap does not read, but the peg under it does
    assert_eq!(home.build(&["peg.width=0.5"]).unwrap().cached, [false, false]);
    // the peg from before, a new cap on it
    std::fs::write(home.0.join("parts/cap.shape"), CAP.replace("on the peg", "over the peg")).unwrap();
    let other = home.build(&[]).unwrap();
    assert_eq!(other.parts[1].notes, ["over the peg"]);
}

#[test]
fn keys_nobody_reads_are_named() {
    let home = Home::new("unread");
    let notes = home.build(&["peg.widht=0.5", "peg.width=0.3"]).unwrap().notes;
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].starts_with("[spec] WARNING peg.widht: never read by any part"), "{}", notes[0]);
}

#[test]
fn a_name_nobody_gives_stops_the_build() {
    let home = Home::new("lost");
    let e = home.build(&["peg.parent=\"腰\""]).err().unwrap().to_string();
    assert_eq!(e, "model check failed:\n  peg: bone '全ての親' has unknown parent '腰'");
}
