//! A thing laid on photos of it as it is: each photo's camera is found, then what is left between the outlines is said.
//!
//! The file runs once, and every thread looks for cameras round that one thing. What a next comparison need not do again is
//! kept ([`Kept`]): a photo's outline as long as the photo and what is said of it stay, and each photo's camera, which is
//! where the next search begins.
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use super::camera::Cam;
use super::crew::{Crew, Made};
use super::photo::{self, FINE, MIDDLE, Photo, Ready};
use super::solve::{Problem, Shared, Try};
use super::{Ask, cameras, distinct};
use crate::eyes::{Against, Look, Small, View, against, length};
use crate::host::Thing;
use crate::host::source::Source;

/// What the next comparison need not do again.
#[derive(Default)]
pub struct Kept {
    /// By the photo and all that is said of it: when its files were written, and how it was read.
    photos: HashMap<String, (Vec<Option<SystemTime>>, Arc<Ready>)>,
    /// By the file and the photo: where it was taken from, how well that suited, and the thing it was found for.
    cams: HashMap<(String, String), (Cam, f64, [u8; 32])>,
}

/// One photo's answer.
#[derive(Clone)]
pub struct Shot {
    /// None: the photo's outline is not sure, so there was nothing to lay the thing on.
    pub cam: Option<Cam>,
    pub against: Against,
    pub ready: Arc<Ready>,
    /// The thing as it was laid on this photo.
    pub look: Arc<Look>,
}

#[derive(Clone)]
pub struct Compared {
    pub shots: Vec<Shot>,
    /// Checks of the file that do not hold, and known sizes that are not kept.
    pub failed: Vec<String>,
    /// Milliseconds: the photos' outlines, the cameras, the measuring.
    pub took: Took,
}
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Took {
    pub photos: f64,
    pub cameras: f64,
    pub measure: f64,
}

impl Kept {
    /// A photo's outline, as it was read before if nothing about it changed.
    pub fn ready(&mut self, p: &Photo) -> Result<Arc<Ready>> {
        let key = serde_json::to_string(p)?;
        let written = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        let when: Vec<_> = std::iter::once(&p.path).chain(&p.mask).map(|p| written(p)).collect();
        if let Some((t, r)) = self.photos.get(&key)
            && *t == when
        {
            return Ok(r.clone());
        }
        let r = Arc::new(p.ready()?);
        self.photos.insert(key, (when, r.clone()));
        Ok(r)
    }
}

/// Lays a thing on the photos asked for. `look`: what `thing` looks like.
pub fn compare(source: &Source, look: &Look, thing: &Thing, ask: &Ask, kept: &mut Kept) -> Result<Compared> {
    ensure!(!ask.photos.is_empty(), "a comparison needs a photo");
    ensure!(look.forms.iter().any(|f| !f.backdrop && !f.body.tri.is_empty()), "{}: it makes nothing", source.file);
    let mut took = Took::default();
    let since = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let mut failed: Vec<String> = thing.checks.iter().filter(|c| !c.holds).map(|c| c.says.clone()).collect();
    for s in &ask.sizes {
        s.check(look)?;
        let is = s.of(look).expect("it was looked for");
        if (is - s.metres).abs() > 2e-3 * s.metres {
            let of = if s.of.is_empty() { "the whole" } else { &s.of };
            failed.push(format!("{of} is {} in {}, known to be {}", length(is), s.along, length(s.metres)));
        }
    }

    let from = Instant::now();
    let mut photos = ask.photos.iter().map(|p| kept.ready(p)).collect::<Result<Vec<_>>>()?;
    for p in photos.iter().flat_map(|r| &r.points) {
        photo::point(look, thing, &p.0)?;
    }
    took.photos = since(from);

    let from = Instant::now();
    let (whole, thing) = (Arc::new(look.clone()), Arc::new(thing.clone()));
    let looks = ask.photos.iter().map(|p| without(&whole, &p.leave)).collect::<Result<Vec<_>>>()?;
    let mut cams = Vec::new();
    for (k, p) in ask.photos.iter().enumerate() {
        let look = &looks[k];
        // an outline that is lost is no use to look for a camera by; one with open parts may be settled by it
        if photos[k].mask.lost.is_some() {
            cams.push(None);
            continue;
        }
        let key = (source.file.clone(), serde_json::to_string(p)?);
        let who = who(look);
        let was = kept.cams.get(&key).copied();
        if let Some((cam, _, w)) = was
            && w == who
            && photos[k].mask.open.is_empty()
        {
            cams.push(Some(cam));
            continue;
        }
        let crew = Crew::still(source, Made { look: look.clone(), thing: thing.clone() }, ask.threads.max(1))?;
        let mut found = aimed(&crew, &photos[k], p, was.map(|w| (w.0, w.1)))?;
        if !photos[k].mask.open.is_empty() {
            let mut mask = photos[k].mask.clone();
            let own = look.outline(&found.0.view(), mask.size);
            if mask.settle(&own) {
                photos[k] = Arc::new(p.with(mask, &Small::open(&p.path)?)?);
                found = aimed(&crew, &photos[k], p, Some((found.0, f64::INFINITY)))?;
            }
        }
        kept.cams.insert(key, (found.0, found.1, who));
        cams.push(Some(found.0));
    }
    took.cameras = since(from);

    let from = Instant::now();
    let shots = ask
        .photos
        .iter()
        .zip(photos)
        .zip(cams)
        .zip(looks)
        .map(|(((p, ready), cam), look)| {
            let against = match cam {
                Some(c) => against(&look, &p.name(), &ready.mask, &c.view())?,
                None => Against::none(&p.name(), &ready.mask),
            };
            Ok(Shot { cam, against, ready, look })
        })
        .collect::<Result<Vec<_>>>()?;
    took.measure = since(from);
    Ok(Compared { shots, failed, took })
}

/// What a thing looks like, as a number: the same for the same forms in the same places.
fn who(look: &Look) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for f in &look.forms {
        h.update(&f.key);
        h.update(bytemuck::cast_slice(&f.turn.to_cols_array()));
        h.update(bytemuck::cast_slice(&f.at.to_array()));
    }
    *h.finalize().as_bytes()
}

/// The thing without some of its forms.
fn without(look: &Arc<Look>, leave: &[String]) -> Result<Arc<Look>> {
    if leave.is_empty() {
        return Ok(look.clone());
    }
    let is = |name: &str, l: &str| name.strip_prefix(l).is_some_and(|r| r.is_empty() || r.starts_with(|c: char| c == '_' || c == '/' || c.is_ascii_digit()));
    for l in leave {
        ensure!(look.forms.iter().any(|f| is(&f.name, l)), "`leave`: no form is called {l:?} or begins with it: {}", look.forms.iter().map(|f| f.name.as_str()).collect::<Vec<_>>().join(", "));
    }
    let forms: Vec<_> = look.forms.iter().filter(|f| !leave.iter().any(|l| is(&f.name, l))).cloned().collect();
    ensure!(forms.iter().any(|f| !f.backdrop && !f.body.tri.is_empty()), "`leave` leaves nothing of it");
    Ok(Arc::new(Look { forms }))
}

/// Where a photo was taken from, and how far off the thing looks from there. `was`: the same at the last comparison.
fn aimed(crew: &Crew, r: &Arc<Ready>, p: &Photo, was: Option<(Cam, f64)>) -> Result<(Cam, f64)> {
    let q: Shared = Arc::new(Problem { knobs: Vec::new(), photos: vec![r.clone()], sizes: Vec::new(), lens: vec![p.lens.is_some()] });
    let climb = |from: Vec<Try>, level: usize, scales: &'static [f64], inner: bool| -> Vec<Try> {
        let q = q.clone();
        let mut out = crew.map(from.len(), move |w, i| q.aimed(w, 0, &from[i], level, 25, scales, inner));
        out.retain(|t| t.cost.is_finite());
        out.sort_by(|a, b| a.cost.total_cmp(&b.cost));
        out
    };
    let of = |c: Cam| Try { x: Vec::new(), cams: vec![c], cost: f64::INFINITY, broken: Vec::new() };
    // a thing that changed a little is seen best from nearly where it was
    let near = was.and_then(|(c, cost)| climb(vec![of(c)], FINE, &[2.0], true).pop().map(|t| (t, cost)));
    if let Some((t, cost)) = &near
        && t.cost <= 1.05 * cost + 0.2
        && cost.is_finite()
    {
        return Ok((t.cams[0], t.cost));
    }
    let seen = cameras(crew, &q, p, 0, &[]);
    ensure!(!seen.is_empty(), "{}: from no side does the thing look like it", p.name());
    let mut pool: Vec<Try> = seen.iter().take(6).cloned().chain(near.map(|n| n.0)).collect();
    pool = climb(pool, MIDDLE, &[12.0, 4.0], false);
    // seen from higher up a thing looks lower: tilt and size give way to each other, which a climb alone hardly leaves
    let best = pool[0].clone();
    let tilted = [-0.3f64, -0.12, 0.12, 0.3].map(|t| of(best.cams[0].moved(&[t, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])));
    pool.extend(climb(tilted.into(), MIDDLE, &[8.0, 3.0], false));
    pool.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    distinct(&mut pool, &q, 3);
    let best = climb(pool, FINE, &[2.0], true).swap_remove(0);
    Ok((best.cams[0], best.cost))
}

impl Shot {
    /// The photo with the outlines on it: green what was found in the photo, red where it shows no edge there, violet what may
    /// be the thing or not, magenta the thing's own outline.
    pub fn picture(&self, photo: &Path) -> Result<image::RgbImage> {
        let mask = &self.ready.mask;
        let size @ [w, h] = mask.size;
        let img = mk_base::picture::open(photo).with_context(|| photo.display().to_string())?;
        let mut img = img.resize_exact(w as u32, h as u32, image::imageops::FilterType::Triangle).to_rgb8();
        let lit = |p: &image::Rgb<u8>| p.0.iter().map(|v| u32::from(*v)).sum::<u32>();
        // lines are seen on a paler photo, or a darker one
        let mut all: Vec<u32> = img.pixels().map(lit).collect();
        let half = all.len() / 2;
        let pale = *all.select_nth_unstable(half).1 > 380;
        img.pixels_mut().for_each(|p| p.0 = p.0.map(|v| (f32::from(v) * 0.6 + if pale { 60.0 } else { 20.0 }) as u8));
        mask.open.iter().flat_map(|o| &o.px).for_each(|&i| {
            let p = img.get_pixel_mut(i % w as u32, i / w as u32);
            p.0 = [p.0[0] / 2 + 100, p.0[1] / 2, p.0[2] / 2 + 100];
        });
        let mut line = |o: &crate::eyes::Outline, colour: &dyn Fn(usize) -> [u8; 3]| {
            for m in o.marks() {
                let (x, y) = ((m.at[0].max(0.0) as usize).min(w - 1), (m.at[1].max(0.0) as usize).min(h - 1));
                img.put_pixel(x as u32, y as u32, image::Rgb(colour(y * w + x)));
            }
        };
        let view = self.cam.map_or_else(|| View::side("front").expect("a side"), |c| c.view());
        line(&crate::eyes::Outline::of_mask(&mask.on, size, &view), &|i| if !mask.blind.is_empty() && mask.blind[i] { [255, 30, 30] } else { [0, 210, 0] });
        if self.cam.is_some() {
            line(&self.look.outline(&view, size), &|_| [255, 0, 255]);
        }
        Ok(img)
    }
}

impl Compared {
    pub fn json(&self) -> serde_json::Value {
        let shots: Vec<_> = self.shots.iter().map(|s| {
            let camera = s.cam.map(|c| {
                let v = c.view();
                serde_json::json!({"right": v.right.to_array(), "up": v.up.to_array(), "centre": v.centre.to_array(), "height": v.height, "distance": v.distance})
            });
            let mut a = serde_json::to_value(&s.against).expect("numbers and words");
            if s.against.unsure.is_some() {
                // a number that says nothing is none
                ["overlap", "mean", "most"].iter().for_each(|k| a[k] = serde_json::Value::Null);
            }
            a["camera"] = camera.into();
            a
        }).collect();
        serde_json::json!({"photos": shots, "does_not_hold": self.failed, "ms": self.took})
    }
    pub fn text(&self) -> String {
        let mut out: String = self.shots.iter().map(|s| s.against.text() + "\n").collect();
        for f in &self.failed {
            out += &format!("does not hold: {f}\n");
        }
        out
    }
}
