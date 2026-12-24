//! The colour a key picks from the picture: read off the frame with the effects before it on it, as the whole film draws them.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Result, bail};
use mk_base::project::{Output, Project};
use mk_base::text::outline::Font;
use mk_film::cut::CutPlan;
use mk_film::cut::portal::Sprite;
use mk_film::fx::run::{Clip, Cover, FrameFx, Motion, Outputs, Pixels, Reads, Seen, Shot, Stem};
use mk_film::fx::tiles;
use mkr_post::fx::{Op, clip::Source, footage};

const TABLE: &str = r##"
[look]
palette = "rose-pine-dawn"
[[shot]]
name = "a"
from = 0.0
to = 2.0
[[fx]]
kind = "sky"
name = "far"
from = 0.0
to = 2.0
clips = [{ t = 0.0, clip = "far.mp4" }]
[[fx]]
kind = "tint"
from = 0.0
to = 2.0
color = "gold"
strength = 0.5
[[fx]]
kind = "key"
from = 0.0
to = 2.0
color = { pick = [0.25, 0.75], at = 1.0, size = 15 }
sky = "far"
tolerance = 0.1
"##;

const PICKED: [f32; 3] = [0.25, 0.5, 0.75];

/// A cut of blank frames: what is asked to be drawn on one is written down.
#[derive(Default)]
struct Blank(Mutex<Vec<(String, Vec<Op>)>>);

impl Reads for Blank {
    fn frame(&self, g: i64) -> Option<String> { Some(format!("{g}.png")) }
    fn figure(&self, _: &str, _: i64) -> Result<String> { bail!("figure: not here") }
    fn plate(&self, _: &str, _: i64) -> Result<String> { bail!("plate: not here") }
    fn bare(&self, _: &str, _: i64) -> Result<String> { bail!("bare: not here") }
    fn slot(&self, _: &str) -> usize { 0 }
    fn point(&self, _: usize, _: i64) -> Result<Seen> { bail!("point: not here") }
    fn cover(&self, _: &str, _: i64) -> Result<Cover<'_>> { bail!("cover: not here") }
    fn motion(&self, _: i64, _: f64) -> Result<Motion> { bail!("motion: not here") }
    fn font(&self, _: Option<&str>) -> Result<Arc<Font>> { bail!("font: not here") }
    fn font_file(&self, _: Option<&str>) -> Result<String> { bail!("font_file: not here") }
    fn file(&self, _: &str) -> Result<String> { bail!("file: not here") }
    fn sprites(&self, _: &[Sprite]) -> Result<Vec<Arc<tiles::Sprite>>> { bail!("sprites: not here") }
    fn photographs(&self, _: &[Sprite]) -> Result<Vec<String>> { bail!("photographs: not here") }
    fn halves(&self, _: &str) -> Result<[String; 2]> { bail!("halves: not here") }
    fn clip(&self, name: &str) -> Result<Clip> {
        let source = Source { path: name.into(), pix: "yuv420p".into(), size: [640, 360], depth: 8, sub: [2, 2], full: false, kr: 0.2126, kb: 0.0722,
                              start: 0.0, fps: 30.0, count: 90, vaapi: None, loose: false };
        Ok(Clip { name: name.into(), source: source.clone(), opencv: source, matte: None })
    }
    fn shot(&self, _: &Shot) -> Result<(footage::Clip, [u32; 2])> { bail!("shot: not here") }
    fn pixels(&self, clip: &Clip, _: u32) -> Result<Pixels<'_>> {
        let size = clip.source.size;
        Ok(Pixels { size, px: vec![90; (size[0] * size[1] * 3) as usize].into() })
    }
    fn drawn(&self, picture: &str, ops: Vec<Op>, _: [u32; 4]) -> Result<Vec<[f32; 3]>> {
        self.0.lock().unwrap().push((picture.into(), ops));
        Ok(vec![PICKED; 9])
    }
    fn stem(&self, _: &str, _: &str) -> Result<Stem<'_>> { bail!("stem: not here") }
    fn hold(&self, _: usize, _: Option<usize>, _: i64) -> Result<[f64; 2]> { bail!("hold: not here") }
    fn put(&self, _: &str, _: Vec<f32>) -> Result<String> { Ok("put".into()) }
}

/// A sky only a key shows is seen through that key alone, on the frame its colour is picked from too: laid whole there, it
/// would be its colour that is keyed.
#[test]
fn a_picked_colour_is_that_of_the_picture_the_effects_before_left() {
    let project = Project {
        name: "pick".into(),
        fps: 30.0,
        frame0: 1,
        duration: 2.0,
        blend: None,
        outputs: vec![Output { name: "o".into(), size: [540, 960] }],
        data: toml::from_str(TABLE).unwrap(),
        files: Vec::new(),
        root: PathBuf::from("."),
    };
    let cut = CutPlan::new(&project).unwrap();
    let blank = Blank::default();
    let out = Outputs { name: Some("o"), size: [540, 960], fps: 30.0, frame0: 1, first: 1 };
    let fx = FrameFx::new(&cut.fx, out, None, &blank).unwrap();
    let keyed = |frame| match fx.frame_ops(frame).unwrap().pop() {
        Some(Op::Key(k)) => k.color,
        op => panic!("frame {frame} ends with {op:?}"),
    };
    assert_eq!([keyed(6), keyed(50)], [PICKED; 2]);
    let asked = blank.0.lock().unwrap();
    let [(picture, ops)] = &asked[..] else { panic!("picked once: {asked:?}") };
    assert_eq!(picture, "31.png", "on clip second 1");
    assert!(matches!(ops[..], [Op::Tint(_)]), "under the key lies the tint alone: {ops:?}");
}
