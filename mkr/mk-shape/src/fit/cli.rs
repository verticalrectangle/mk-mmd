//! `mk shape fit FILE --photo PHOTO ...`, and a fit in words.
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use serde_json::{Value as Json, json};

use super::{Ask, Fit, Known, Photo, Point, Size, fit_said, variants};
use crate::host::source;

pub const COMPARE: &str = "\
mk shape compare FILE --photo PHOTO [options]    lay the thing as it is on photos of it
  For each photo: how much of the outline agrees, what is left, piece by piece and form by form, where and which way.
  --photo, --mask, --side, --lens, --match, --on, --off, --around, --size   as for `mk shape fit`
  --leave NAME                 a form (or all whose names begin so) this photo or its mask does not show
  --picture OUT.png            the outlines on the photo (OUT.1.png ... for the next photos)
  --json                       for a program
";

pub const HELP: &str = "\
mk shape fit FILE [FILE ...] --photo PHOTO [options]    find the file's param(value, low, high) from photos
  Several files are several ways to make it: each is fitted, the likest comes first.
  --photo PHOTO                a photo; what follows is about it, until the next one
    --mask PICTURE             what is the thing in it, white on black, when its background does not tell
    --side SIDE                front, back, left, right, top, bottom or a direction to the viewer X,Y,Z, roughly
    --lens DEGREES             the height of the picture as an angle; 0: a drawing
    --match \"handle top=412,230\"   a named place of the thing at a pixel of the photo
    --on X,Y  --off X,Y        a pixel on the thing, or beside it, when its background does not tell
    --around X,Y,X,Y           a box round it: left, top, right, bottom
  --size \"height=0.122\"        a size that is known, metres: width, depth, height; \"body height=0.1\" of a form
  --keep NAME                  a param that stays
  --seconds S                  how long it may take (8): then the best so far is the answer. A file that allows fewer
                               than a hundred tries in that time is refused, with what a try takes
  --tries N                    things made at most in the search (6000)
  --write                      write the numbers into the file
  --json                       for a program
It ends with 1 when no fit keeps the file's checks.
";

fn pair<'a>(s: &'a str, what: &str) -> Result<(&'a str, &'a str)> {
    s.rsplit_once('=').with_context(|| format!("{what} {s:?}: NAME=VALUE"))
}
fn pixels<const N: usize>(s: &str, what: &str) -> Result<[f64; N]> {
    let all = s.split(',').map(|v| v.trim().parse()).collect::<Result<Vec<f64>, _>>();
    all.ok().and_then(|v| v.try_into().ok()).with_context(|| format!("{what} {s:?}: {N} numbers, pixels of the photo"))
}

/// An option that says something of the photos or the thing's sizes; false: it is another's.
fn told(ask: &mut Ask, a: &str, next: &mut dyn FnMut() -> Result<String>) -> Result<bool> {
    match a {
        "--photo" => ask.photos.push(Photo { path: next()?.into(), ..Default::default() }),
        "--size" => {
            let v = next()?;
            let (k, v) = pair(&v, "--size")?;
            let (of, along) = k.trim().rsplit_once(' ').unwrap_or(("", k.trim()));
            ask.sizes.push(Size { of: of.into(), along: along.into(), metres: v.trim().parse()? });
        }
        "--mask" | "--side" | "--lens" | "--match" | "--on" | "--off" | "--around" | "--leave" => {
            let v = next()?;
            let p = ask.photos.last_mut().with_context(|| format!("{a} comes after its --photo"))?;
            match a {
                "--mask" => p.mask = Some(PathBuf::from(v)),
                "--side" => p.side = Some(v),
                "--lens" => p.lens = Some(v.parse()?),
                "--leave" => p.leave.push(v),
                "--on" => p.on.push(pixels(&v, a)?),
                "--off" => p.off.push(pixels(&v, a)?),
                "--around" => p.around = Some(pixels(&v, a)?),
                _ => {
                    let (k, v) = pair(&v, "--match")?;
                    p.points.push(Point { what: k.trim().into(), at: pixels(v, a)? });
                }
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}

pub const TRACE: &str = "\
mk shape trace --photo PHOTO [options]    the outline of the thing in a photo as points, [x, y] in its pixels
  --mask, --on, --off, --around             as for `mk shape fit`
  --box X,Y,X,Y                what lies in it only: left, top, right, bottom
  --within PIXELS              how far the points' lines may leave the outline (0.7): fewer points or more
  --file FILE [--side SIDE]    also where each is on the thing, metres, from the camera that suits the file
";

/// `mk shape trace`.
pub fn trace(args: &[String]) -> Result<i32> {
    let (mut ask, mut area, mut within, mut file) = (Ask::default(), None, 0.7, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut next = || it.next().cloned().with_context(|| format!("{a}: what follows it is missing"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{TRACE}");
                return Ok(0);
            }
            "--box" => area = Some(pixels(&next()?, a)?),
            "--within" => within = next()?.parse()?,
            "--file" => file = Some(source::open(&next()?)?),
            f => anyhow::ensure!(told(&mut ask, f, &mut next)?, "no option {a}\n{TRACE}"),
        }
    }
    let mut kept = super::compare::Kept::default();
    let photo = ask.photos.first().with_context(|| format!("which photo?\n{TRACE}"))?;
    let ready = kept.ready(photo)?;
    let view = match &file {
        None => None,
        Some(s) => {
            let mut bench = s.bench()?;
            let made = bench.run(&s.text, &s.file, &[], 0.0).map_err(|e| anyhow::anyhow!("{e}"))?;
            let look = bench.see(&made);
            super::compare::compare(s, &look, &made.thing, &ask, &mut kept)?.shots[0].cam.map(|c| (c.view(), look))
        }
    };
    print!("{}", super::trace::trace(&photo.name(), &ready.mask, area, within, view.as_ref().map(|(v, l)| (v, l)))?);
    Ok(0)
}

/// `mk shape compare`.
pub fn compare(args: &[String]) -> Result<i32> {
    let (mut file, mut ask, mut picture, mut as_json) = (None, Ask::default(), None::<PathBuf>, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut next = || it.next().cloned().with_context(|| format!("{a}: what follows it is missing"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{COMPARE}");
                return Ok(0);
            }
            "--json" => as_json = true,
            "--picture" => picture = Some(next()?.into()),
            f if !f.starts_with('-') => file = Some(source::open(f)?),
            f => anyhow::ensure!(told(&mut ask, f, &mut next)?, "no option {a}\n{COMPARE}"),
        }
    }
    let source = file.with_context(|| format!("which file?\n{COMPARE}"))?;
    let mut bench = source.bench()?;
    let made = bench.run(&source.text, &source.file, &[], 0.0).map_err(|e| anyhow::anyhow!("{e}"))?;
    let from = std::time::Instant::now();
    let look = bench.see(&made);
    let seen = from.elapsed().as_secs_f64() * 1e3;
    let got = super::compare::compare(&source, &look, &made.thing, &ask, &mut Default::default())?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&got.json())?);
    } else {
        print!("{}", got.text());
        eprintln!("the file {:.0} ms, its forms {seen:.0}, the photos' outlines {:.0}, the cameras {:.0}, the measuring {:.0}", made.ms, got.took.photos, got.took.cameras, got.took.measure);
    }
    if let Some(out) = picture {
        for (k, (s, p)) in got.shots.iter().zip(&ask.photos).enumerate() {
            let out = if k == 0 { out.clone() } else { out.with_extension(format!("{k}.png")) };
            s.picture(&p.path)?.save(&out).with_context(|| out.display().to_string())?;
        }
    }
    Ok(i32::from(!got.failed.is_empty() || got.shots.iter().any(|s| s.against.unsure.is_some())))
}

pub fn run(args: &[String]) -> Result<i32> {
    let (mut files, mut ask, mut write, mut as_json) = (Vec::new(), Ask::default(), false, false);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut next = || it.next().cloned().with_context(|| format!("{a}: what follows it is missing"));
        match a.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(0);
            }
            "--write" => write = true,
            "--json" => as_json = true,
            "--keep" => ask.keep.push(next()?),
            "--tries" => ask.tries = next()?.parse()?,
            "--seconds" => ask.seconds = next()?.parse()?,
            f if !f.starts_with('-') => files.push(source::open(f)?),
            f => {
                if !told(&mut ask, f, &mut next)? {
                    bail!("no option {a}\n{HELP}");
                }
            }
        }
    }
    if files.is_empty() {
        bail!("which file?\n{HELP}");
    }
    let got = if files.len() == 1 { vec![(0, fit_said(&files[0], &ask, &|s| eprintln!("{s}")))] } else { variants(&files, &ask)? };
    if as_json {
        let all: Vec<Json> = got.iter().map(|(i, f)| match f {
            Ok(f) => {
                let mut v = f.json();
                v["file"] = files[*i].file.clone().into();
                v
            }
            Err(e) => json!({"file": files[*i].file, "error": format!("{e:#}")}),
        }).collect();
        println!("{}", serde_json::to_string_pretty(&if all.len() == 1 { all[0].clone() } else { all.into() })?);
    } else {
        for (i, f) in &got {
            println!("{}", files[*i].file);
            match f {
                Ok(f) => println!("{}", f.words()),
                Err(e) => println!("  {e:#}"),
            }
        }
    }
    let Ok(best) = &got[0].1 else { return Ok(1) };
    if write {
        let s = &files[got[0].0];
        let path = s.file.ends_with(".shape").then(|| PathBuf::from(&s.file)).context("only a file can be written to, not one of the library")?;
        std::fs::write(&path, &best.text).with_context(|| path.display().to_string())?;
    }
    Ok(0)
}

impl Fit {
    pub fn words(&self) -> String {
        let mut out = String::new();
        let wide = self.params.iter().map(|p| p.name.len()).max().unwrap_or(0);
        for p in &self.params {
            let end = if p.at_end { ", at the end of its range" } else { "" };
            let with = p.with.as_ref().map_or(String::new(), |w| format!(", only together with {w}"));
            out += &match p.known {
                Known::Unseen => format!("  {:wide$}  {}  unseen: no photo shows it{with}; as the file has it\n", p.name, short(p.now)),
                Known::Kept => format!("  {:wide$}  {}  kept\n", p.name, short(p.now)),
                k => format!("  {:wide$}  {} (was {}), {} +/- {}{with}{end}\n", p.name, short(p.now), short(p.was), if k == Known::Sure { "sure" } else { "loose:" }, short(p.by)),
            };
        }
        if self.no_size {
            out += "  no photo says how large it is: only the proportions are sure. One known size settles it\n";
        }
        for s in &self.shots {
            out += &format!("  {}: outline {:.1} % -> {}\n", s.name, s.before.overlap * 100.0, s.after.text());
            let d = s.cam.turn.z_axis;
            let far = if s.cam.lens > 1e-3 { format!("{:.2} m away", s.cam.height / s.cam.lens) } else { "from afar".into() };
            out += &format!("    taken {:.0} degrees round from the front, {:.0} up, {far}, the picture {:.0} degrees high\n", d.x.atan2(-d.y).to_degrees(), d.z.asin().to_degrees(), s.cam.degrees());
        }
        let cut = if self.cut { "; the time was over before the search was: more may do better" } else { "" };
        out + &format!("  {} tries in {:.2} s, {:.0} a second ({} runs of the file){cut}", self.tries, self.seconds, self.tries as f64 / self.seconds, self.runs)
    }
    pub fn json(&self) -> Json {
        let shots: Vec<Json> = self.shots.iter().map(|s| {
            let v = s.cam.view();
            json!({"photo": s.name, "before": s.before, "after": s.after, "camera": {
                "right": v.right.to_array(), "up": v.up.to_array(), "centre": v.centre.to_array(), "height": v.height, "distance": v.distance}})
        }).collect();
        json!({"params": self.params, "photos": shots, "no_size": self.no_size, "tries": self.tries, "runs": self.runs, "seconds": self.seconds, "cut": self.cut, "text": self.text})
    }
}
fn short(v: f64) -> String {
    let n = (3 - v.abs().max(1e-6).log10().floor() as i32 - 1).clamp(0, 6) as usize;
    format!("{v:.n$}")
}
