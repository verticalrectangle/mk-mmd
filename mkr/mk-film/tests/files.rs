//! A render that hands its pictures on in memory writes those as files that planning reads itself: all of them, or it would
//! wait for one that nobody writes.

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, atomic::AtomicBool};

use anyhow::{Result, bail};
use mk_base::project::{Output, Project};
use mk_film::cut::portal::Sprite;
use mk_film::finish::folder::{Coming, Folder, Of};
use mk_film::finish::{Film, Outside, Song, Wanted};
use serde_json::Value;

const TABLE: &str = r##"
[look]
palette = "rose-pine-dawn"
[[shot]]
name = "a"
from = 0.0
to = 2.0
[[fx]]
kind = "tint"
from = 0.0
to = 2.0
color = "gold"
[[fx]]
kind = "mandala"
from = 0.5
to = 1.0
objects = ["Girl_*"]
center_figure = true
rings = [{ count = 4, radius = 0.3 }]
[[fx]]
kind = "key"
from = 1.0
to = 2.0
color = { pick = [0.5, 0.5], at = 1.5, size = 15 }
back = "rose"
tolerance = 0.1
"##;

struct Nobody;

impl Outside for Nobody {
    fn asset(&self, _: Wanted, _: Option<&str>) -> Result<PathBuf> { bail!("not here") }
    fn stem(&self, _: &Project, _: &str, _: &str) -> Result<Song> { bail!("not here") }
    fn sprites(&self, _: &Project, _: &[Sprite]) -> Result<Vec<(PathBuf, Option<Value>)>> { bail!("not here") }
}

#[test]
fn every_file_planning_reads_is_asked_for() {
    let dir = Path::new("/frames");
    let project = Project {
        name: "files".into(),
        fps: 10.0,
        frame0: 1,
        duration: 2.0,
        blend: None,
        outputs: vec![Output { name: "o".into(), size: [540, 960] }],
        data: toml::from_str(TABLE).unwrap(),
        files: Vec::new(),
        root: PathBuf::from("."),
    };
    let film = Film::new(&project, true, None).unwrap();
    let key = mk_film::cut::layers::figure_key(&["Girl_*"], None);
    let frame = |f: i64| dir.join(format!("{f:05}.png"));
    let figure = |f: i64| dir.join(format!("figure/{key}/{f:05}.png"));
    let files: HashSet<PathBuf> = (1..21).map(frame).chain((6..11).map(figure)).collect();
    let folder = Folder::new(Of {
        proj: &project,
        cut: film.cut.as_ref().unwrap(),
        output: "o",
        size: [540, 960],
        dir: dir.to_owned(),
        frames: (1..21).collect::<BTreeSet<i64>>(),
        coming: Some(Coming { files, stopped: Arc::new(AtomicBool::new(false)) }),
        outside: &Nobody,
        scratch: PathBuf::from("/scratch"),
        room: 0,
    }).unwrap();
    let got = film.with(&folder, |p| p.looks_into()).unwrap();
    // the figure the mandala measures on each of its frames, and the frame of clip second 1.5 a colour is picked from
    let want: BTreeSet<PathBuf> = (6..11).map(figure).chain([frame(16)]).collect();
    assert_eq!(got.into_iter().collect::<BTreeSet<_>>(), want);
}
