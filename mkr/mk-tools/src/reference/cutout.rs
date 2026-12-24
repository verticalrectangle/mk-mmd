//! One thing cut out of one still photo, from points on it, points beside it or a box round it: the networks of
//! [`super::sam`] looking at a single frame. What comes back is rough (256 places a side); who asks brings it to the photo's
//! own edges. The smallest net does for that, and on the processor it takes a second or two: nobody's turn on the card.
use std::path::Path;

use anyhow::{Context, Result, ensure};

use super::sam::{Point, SIDE, Sam, Says, Size, Thing};
use crate::nn::cpu::Cpu;

/// Above 0 where the thing is, [`super::sam::MASK`] rows of as many. The points are shares of the photo's width and
/// height, the box left, top, right, bottom.
pub fn cutout(photo: &Path, on: &[[f64; 2]], off: &[[f64; 2]], around: Option<[f64; 4]>) -> Result<Vec<f32>> {
    let say = |p: &[f64; 2], says: Says| Point { at: p.map(|v| v as f32), says };
    let corners = around.into_iter().flat_map(|[l, t, r, b]| [say(&[l, t], Says::TopLeft), say(&[r, b], Says::LowRight)]);
    let points: Vec<Point> = corners.chain(on.iter().map(|p| say(p, Says::Is))).chain(off.iter().map(|p| say(p, Says::Not))).collect();
    ensure!(!points.is_empty(), "nothing says which thing is to be cut out");
    let img = mk_base::picture::open(photo).with_context(|| photo.display().to_string())?;
    let img = img.resize_exact(SIDE as u32, SIDE as u32, image::imageops::FilterType::Triangle).to_rgb8();
    let mut cpu = Cpu::new(true);
    let mut sam = Sam::open(&mut cpu, Size::Tiny)?;
    let seen = sam.look(img.as_raw())?;
    let mut thing = Thing::new(1);
    thing.point(&mut sam, 0, &seen, &points)?;
    Ok(thing.follow(&mut sam, 0, &seen, false)?.to_vec())
}
