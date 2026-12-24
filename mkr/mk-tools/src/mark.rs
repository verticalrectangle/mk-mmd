//! `mk mark`: draw on an image. A pixel grid to read positions, crops and zooms that keep the image's own coordinates, a
//! plan (lines and curves, fills, arrows, circles, boxes, text) from a TOML file, and a photo beside it.
//!
//! A plan is TOML, one array of tables per kind. A point is `[x, y]` in the image's pixels (from its top left) or
//! `[x, y, z]` in the world's metres, projected through the camera of the image's pixel map (`mk look --map`). Kinds are
//! drawn in the order fill, line, arrow, circle, box, text. Widths and sizes are pixels of the finished picture, so a zoomed
//! crop keeps its lines crisp.

use std::path::{Path, PathBuf};

use anyhow::{Result, bail};
use glam::{DVec2, DVec3};
use mk_base::config::expand;
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_base::text::draw::{Align, Type};
use serde_json::json;
use toml::{Table, Value};

use crate::common::{OrUsage, emit, number, stem, usage};
use crate::draw::{Picture, Rgba, colour, scaled};
use crate::pixmap::{Camera, Map, map_path};

const HELP: &str = "\
Draw on an image, to read positions off it or to show a plan on it.

  --grid [STEP]          a grid of the image's own pixels, a line every STEP (default 50), labelled every other line
  --crop X0,Y0,X1,Y1     keep that part (pixels; X1, Y1 excluded), --zoom K scales it: the grid and the marks keep the
                         image's own coordinates
  --marks FILE.toml      a plan: lines and curves (dashed, smooth), fills (between two lines), arrows, circles, boxes and
                         text; a point is [x, y] in the image's pixels or [x, y, z] in the world's metres (projected
                         through the image's pixel map, mk look --map: --map, default the one beside the image)
  --ref PHOTO            the photo on the left at the same height, to compare with

The marks file (TOML, one array of tables per kind):
  [[line]]    points, color, width (3), dashed, smooth, closed, name (for fills)
  [[fill]]    points or between = [\"line a\", \"line b\"], color, opacity (0.35), smooth
  [[arrow]]   from, to, color, width
  [[circle]]  at, radius, color, width
  [[box]]     box = [x, y, w, h], color, width
  [[text]]    at (top left), text, color (white), size (20), back (\"#28203c\", \"none\"), opacity (0.88)
Fills are drawn first, text last. Widths and sizes are pixels of the finished picture.

Examples:
  mk mark front_sq_00061.jpg --grid                                   # read positions
  mk mark front_sq_00061.jpg --grid 25 --crop 250,175,600,675 --zoom 2 # a close look, same coordinates
  mk mark front_sq_00061.jpg --marks plan.toml --ref photo.png --out plan.png
";

/// draw on an image: a pixel grid, crops, a plan from a marks file, a photo beside
#[derive(clap::Args, Debug)]
#[command(long_about = HELP)]
pub struct Args {
    pub image: PathBuf,
    /// the marks to draw
    #[arg(long, value_name = "FILE.toml")]
    pub marks: Option<PathBuf>,
    /// a pixel grid (default every 50 px)
    #[arg(long, value_name = "STEP", num_args = 0..=1, default_missing_value = "50", allow_negative_numbers = true)]
    pub grid: Option<i64>,
    /// the part of the image to keep (pixels)
    #[arg(long, value_name = "X0,Y0,X1,Y1", allow_hyphen_values = true)]
    pub crop: Option<String>,
    /// scale of the kept part (default 1)
    #[arg(long, default_value_t = 1.0, allow_hyphen_values = true)]
    pub zoom: f64,
    /// the image's pixel map, for [x, y, z] points (default: beside it)
    #[arg(long, value_name = "MAP.npz")]
    pub map: Option<PathBuf>,
    /// a photo to put on the left, at the same height
    #[arg(long = "ref", value_name = "PHOTO")]
    pub photo: Option<PathBuf>,
    /// the picture (default: <image>.marked.png beside the image)
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Each kind of mark: its keys, and those it cannot do without.
const KINDS: [(&str, &[&str], &[&str]); 6] = [
    ("line", &["closed", "color", "dashed", "name", "points", "smooth", "width"], &["points"]),
    ("fill", &["between", "color", "opacity", "points", "smooth"], &[]),
    ("arrow", &["color", "from", "to", "width"], &["from", "to"]),
    ("circle", &["at", "color", "radius", "width"], &["at", "radius"]),
    ("box", &["box", "color", "width"], &["box"]),
    ("text", &["at", "back", "color", "opacity", "size", "text"], &["at", "text"]),
];
const GRID: [u8; 3] = [40, 90, 230];
const WHITE: Rgba = [255; 4];

/// The marks of a TOML file, checked: each kind there with its tables.
pub fn load(path: &Path) -> Result<Vec<(&'static str, Vec<Table>)>> {
    let said = |e: &dyn std::fmt::Display| anyhow::anyhow!("{}: {e}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| said(&e))?;
    check(mk_base::tomllib::loads(&text).map_err(|e| said(&e))?, &path.display().to_string())
}

/// A colour as a mark writes it.
fn paint(m: &Table, key: &str, default: &str) -> Rgba {
    let said = m.get(key).map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned));
    colour(said.as_deref().unwrap_or(default)).unwrap_or([0, 0, 0, 255])
}

fn check(doc: Table, at: &str) -> Result<Vec<(&'static str, Vec<Table>)>> {
    let mut out: Vec<(&'static str, Vec<Table>)> = Vec::new();
    for (kind, items) in doc {
        let Some((kind, keys, need)) = KINDS.into_iter().find(|k| k.0 == kind) else {
            bail!("{at}: unknown kind [[{kind}]] (kinds: {})", KINDS.map(|k| k.0).join(", "));
        };
        let Value::Array(items) = items else { bail!("{at}: {kind} must be an array of tables, [[{kind}]]") };
        let mut marks = Vec::with_capacity(items.len());
        for (i, m) in items.into_iter().enumerate() {
            let what = format!("{at}: [[{kind}]] {}", i + 1);
            let Value::Table(m) = m else { bail!("{at}: {kind} must be an array of tables, [[{kind}]]") };
            let mut bad: Vec<&str> = m.keys().map(String::as_str).filter(|k| !keys.contains(k)).collect();
            if !bad.is_empty() {
                bad.sort_unstable();
                bail!("{what}: unknown {} (keys: {})", bad.join(", "), keys.join(", "));
            }
            if kind == "fill" && m.contains_key("points") == m.contains_key("between") {
                bail!("{what}: give points or between, one of them");
            }
            let miss: Vec<&str> = need.iter().copied().filter(|k| !m.contains_key(*k)).collect();
            if !miss.is_empty() {
                bail!("{what}: needs {}", miss.join(", "));
            }
            for k in ["color", "back"] {
                let Some(v) = m.get(k).filter(|v| k != "back" || v.as_str() != Some("none")) else { continue };
                if v.as_str().and_then(colour).is_none() {
                    bail!("{what}: {k} {} is not a colour", v.repr());
                }
            }
            marks.push(m);
        }
        out.push((kind, marks));
    }
    let names: Vec<&str> = of(&out, "line").iter().filter_map(|m| m.get("name")?.as_str()).collect();
    for (i, f) in of(&out, "fill").iter().enumerate() {
        for n in f.get("between").and_then(Value::as_array).into_iter().flatten() {
            if !n.as_str().is_some_and(|n| names.contains(&n)) {
                bail!("{at}: [[fill]] {}: between names line {}, which no [[line]] has", i + 1, n.repr());
            }
        }
    }
    Ok(out)
}

fn of<'a>(marks: &'a [(&str, Vec<Table>)], kind: &str) -> &'a [Table] {
    marks.iter().find(|m| m.0 == kind).map_or(&[], |m| &m.1)
}

fn num(m: &Table, key: &str, default: f64) -> f64 {
    number(m.get(key)).unwrap_or(default)
}

fn flag(m: &Table, key: &str) -> bool {
    m.get(key).is_some_and(mk_base::table::truthy)
}

/// Where the image's pixels land on the drawn picture: a crop's top left and a zoom; and the camera that puts points of the
/// world on the image.
pub struct View<'a> {
    pub origin: DVec2,
    pub zoom: f64,
    pub camera: Option<&'a Camera>,
}

impl View<'_> {
    fn point(&self, v: &Value, at: &str) -> Result<DVec2> {
        let p: Option<Vec<f64>> = v.as_array().and_then(|a| a.iter().map(|v| number(Some(v))).collect());
        let p = match p.as_deref() {
            Some(&[x, y]) => DVec2::new(x, y),
            Some(&[x, y, z]) => {
                let Some(camera) = self.camera else {
                    bail!("{at}: [x, y, z] points need the image's pixel map (--map)")
                };
                let (p, depth) = camera.project(DVec3::new(x, y, z));
                if depth <= 0.0 {
                    bail!("{at}: a point lies behind the camera");
                }
                p
            }
            _ => bail!("{at}: points are [x, y] (pixels) or [x, y, z] (metres)"),
        };
        Ok((p - self.origin) * self.zoom)
    }

    fn points(&self, v: Option<&Value>, at: &str) -> Result<Vec<DVec2>> {
        let Some(a) = v.and_then(Value::as_array) else {
            bail!("{at}: points are [x, y] (pixels) or [x, y, z] (metres)")
        };
        a.iter().map(|p| self.point(p, at)).collect()
    }

    fn key(&self, m: &Table, key: &str, at: &str) -> Result<DVec2> {
        self.point(m.get(key).unwrap_or(&Value::Boolean(false)), at)
    }
}

/// Points of a uniform Catmull-Rom curve through `p`.
pub fn catmull(p: &[DVec2], closed: bool) -> Vec<DVec2> {
    const PIECES: usize = 16;
    let n = p.len();
    if n < 3 {
        return p.to_vec();
    }
    let at = |i: isize| if closed { p[i.rem_euclid(n as isize) as usize] } else { p[i.clamp(0, n as isize - 1) as usize] };
    let segments = if closed { n } else { n - 1 } as isize;
    let mut out = Vec::with_capacity(segments as usize * PIECES + 1);
    for i in 0..segments {
        let [a, b, c, d] = [i - 1, i, i + 1, i + 2].map(at);
        out.extend((0..PIECES).map(|k| {
            let t = k as f64 / PIECES as f64;
            0.5 * (2.0 * b + (c - a) * t + (2.0 * a - 5.0 * b + 4.0 * c - d) * t * t + (3.0 * b - a - 3.0 * c + d) * t * t * t)
        }));
    }
    out.push(at(segments));
    out
}

fn line_points(m: &Table, view: &View, at: &str) -> Result<Vec<DVec2>> {
    let mut p = view.points(m.get("points"), at)?;
    if p.len() < 2 {
        bail!("{at}: a line has at least two points");
    }
    let closed = flag(m, "closed");
    if flag(m, "smooth") {
        p = catmull(&p, closed);
    } else if closed {
        p.push(p[0]);
    }
    Ok(p)
}

fn dashed(pic: &mut Picture, p: &[DVec2], c: Rgba, width: f64) {
    let lengths = [4.0 * width + 4.0, 2.5 * width + 3.0];
    let (mut left, mut gap) = (lengths[0], 0);
    for w in p.windows(2) {
        let (seg, mut t) = (w[0].distance(w[1]), 0.0);
        while t < seg {
            let step = left.min(seg - t);
            if gap == 0 {
                pic.line(w[0].lerp(w[1], t / seg), w[0].lerp(w[1], (t + step) / seg), c, width);
            }
            t += step;
            left -= step;
            if left <= 1e-9 {
                gap = 1 - gap;
                left = lengths[gap];
            }
        }
    }
}

/// Draws the marks on a picture, in the view's coordinates.
fn draw(pic: &mut Picture, marks: &[(&str, Vec<Table>)], view: &View) -> Result<()> {
    let lines = of(marks, "line");
    let ways: Vec<Vec<DVec2>> = lines
        .iter()
        .enumerate()
        .map(|(i, m)| line_points(m, view, &format!("[[line]] {}", i + 1)))
        .collect::<Result<_>>()?;
    let opaque = |[r, g, b, _]: Rgba, a: f64| [r, g, b, (255.0 * a).round_ties_even() as u8];
    let mut over = Picture::new(pic.w, pic.h, [0; 4]);
    for (i, m) in of(marks, "fill").iter().enumerate() {
        let at = format!("[[fill]] {}", i + 1);
        let p = if let Some(names) = m.get("between").and_then(Value::as_array) {
            // of two lines of one name the later one stands
            let way = |n: usize| {
                let k = lines.iter().rposition(|l| names.get(n).is_some() && l.get("name") == names.get(n));
                k.map(|k| ways[k].clone()).unwrap_or_default()
            };
            let mut p = way(0);
            p.extend(way(1).into_iter().rev());
            p
        } else {
            let p = view.points(m.get("points"), &at)?;
            if p.len() < 3 {
                bail!("{at}: a fill has at least three points");
            }
            if flag(m, "smooth") { catmull(&p, true) } else { p }
        };
        over.polygon(&[&p], opaque(paint(m, "color", "#7846aa"), num(m, "opacity", 0.35)));
    }
    pic.composite(&over);
    for (m, p) in lines.iter().zip(&ways) {
        let (w, c) = (num(m, "width", 3.0).trunc(), paint(m, "color", "#ffe128"));
        if flag(m, "dashed") { dashed(pic, p, c, w) } else { pic.path(p, c, w) }
    }
    for (i, m) in of(marks, "arrow").iter().enumerate() {
        let at = format!("[[arrow]] {}", i + 1);
        let (a, b) = (view.key(m, "from", &at)?, view.key(m, "to", &at)?);
        let (w, c) = (num(m, "width", 3.0).trunc(), paint(m, "color", "#e61e28"));
        pic.line(a, b, c, w);
        pic.barbs(a, b, c, w);
    }
    for (i, m) in of(marks, "circle").iter().enumerate() {
        let c = view.key(m, "at", &format!("[[circle]] {}", i + 1))?;
        let r = num(m, "radius", 0.0) * view.zoom;
        pic.ellipse(c - r, c + r, paint(m, "color", "#e61e28"), num(m, "width", 4.0).trunc());
    }
    for (i, m) in of(marks, "box").iter().enumerate() {
        let v: Vec<f64> = m.get("box").and_then(Value::as_array).into_iter().flatten().filter_map(|v| number(Some(v))).collect();
        let &[x, y, w, h] = v.as_slice() else { bail!("[[box]] {}: box is [x, y, w, h]", i + 1) };
        let put = |x: f64, y: f64| (DVec2::new(x, y) - view.origin) * view.zoom;
        let (a, b) = (put(x, y), put(x + w, y + h));
        pic.frame(a.min(b), a.max(b), paint(m, "color", "#e61e28"), num(m, "width", 3.0).trunc());
    }
    for (i, m) in of(marks, "text").iter().enumerate() {
        let at = view.key(m, "at", &format!("[[text]] {}", i + 1))?;
        let kind = Type::label(num(m, "size", 20.0).trunc());
        let said = m.get("text").map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned)).unwrap_or_default();
        if m.get("back").and_then(Value::as_str) != Some("none") {
            let [l, t, r, b] = kind.bbox_lines(&said, Align::Left);
            let back = opaque(paint(m, "back", "#28203c"), num(m, "opacity", 0.88));
            let mut over = Picture::new(pic.w, pic.h, [0; 4]);
            over.rounded(at + DVec2::new(l - 8.0, t - 6.0), at + DVec2::new(r + 8.0, b + 6.0), 8.0, back);
            pic.composite(&over);
        }
        pic.text(at, &said, &kind, paint(m, "color", "white"));
    }
    Ok(())
}

/// Draws a grid of the image's own pixels: a line every `step`, labelled every other one at the top and the left.
fn grid(pic: &mut Picture, view: &View, step: i64) {
    let kind = Type::label(13.0);
    let size = DVec2::new(pic.w as f64, pic.h as f64);
    let (step, end) = (step as f64, view.origin + size / view.zoom);
    let lines = |axis: usize| -> Vec<(f64, f64, bool)> {
        let from = (view.origin[axis] / step).ceil() * step;
        let major = |v: f64| (v / step).round_ties_even() as i64 % 2 == 0;
        np::arange(from, end[axis], step).into_iter().map(|v| (v, (v - view.origin[axis]) * view.zoom, major(v))).collect()
    };
    let (across, down) = (lines(0), lines(1));
    let ink = |a: u8| [GRID[0], GRID[1], GRID[2], a];
    let mut over = Picture::new(pic.w, pic.h, [0; 4]);
    for (_, x, major) in &across {
        let x = x.floor();
        over.line(DVec2::new(x, 0.0), DVec2::new(x, size.y), ink(if *major { 150 } else { 80 }), 1.0);
    }
    for (_, y, major) in &down {
        let y = y.floor();
        over.line(DVec2::new(0.0, y), DVec2::new(size.x, y), ink(if *major { 150 } else { 80 }), 1.0);
    }
    pic.composite(&over);
    let labels = across.iter().filter(|l| l.2).map(|l| (l.0, DVec2::new(l.1 + 3.0, 2.0)));
    for (v, at) in labels.chain(down.iter().filter(|l| l.2).map(|l| (l.0, DVec2::new(2.0, l.1 + 2.0)))) {
        pic.outlined(at, &format!("{}", v as i64), &kind, ink(255), WHITE, 2.0);
    }
}

/// The photo scaled to the picture's height on its left, on white.
fn beside(photo: &Picture, pic: &Picture) -> Picture {
    const PAD: usize = 8;
    let w = (photo.w as f64 * pic.h as f64 / photo.h as f64).round_ties_even().max(1.0) as u32;
    let photo = photo.resized([w, pic.h as u32]);
    let mut out = Picture::new(photo.w + PAD + pic.w, pic.h, WHITE);
    out.paste(&photo, [0, 0]);
    out.paste(pic, [photo.w + PAD, 0]);
    out
}

pub fn run(args: Args) -> Result<()> {
    let src = expand(&args.image);
    if !src.is_file() {
        return Err(usage(format_args!("no such image {}", src.display().to_string().repr())));
    }
    if args.marks.is_none() && args.grid.is_none() && args.crop.is_none() && args.photo.is_none() {
        return Err(usage("nothing to draw: give --marks, --grid, --crop or --ref"));
    }
    if !(args.zoom > 0.0) {
        return Err(usage("--zoom must be positive"));
    }
    if args.grid.is_some_and(|g| g <= 0) {
        return Err(usage("--grid STEP must be positive"));
    }
    let cut = args.crop.as_ref().map(|c| -> Result<[i64; 4]> {
        let v: Option<Vec<i64>> =
            c.split(',').map(|v| v.trim().parse::<f64>().ok().map(|v| v.round_ties_even() as i64)).collect();
        let v: Option<[i64; 4]> = v.and_then(|v| v.try_into().ok());
        v.ok_or_else(|| usage(format_args!("--crop {}: want X0,Y0,X1,Y1 (pixels)", c.repr())))
    });
    let cut = cut.transpose()?;
    let mut pic = Picture::open(&src)?;
    let mut view = View { origin: DVec2::ZERO, zoom: args.zoom, camera: None };
    if let Some(b @ [x0, y0, x1, y1]) = cut {
        if !(0 <= x0 && x0 < x1 && x1 <= pic.w as i64 && 0 <= y0 && y0 < y1 && y1 <= pic.h as i64) {
            return Err(usage(format_args!("crop {} lies outside the image ({} x {}) or is empty", b.repr(), pic.w, pic.h)));
        }
        pic = pic.cropped(b.map(|v| v as usize));
        view.origin = DVec2::new(x0 as f64, y0 as f64);
    }
    if args.zoom != 1.0 {
        pic = pic.resized(scaled([pic.w as u32, pic.h as u32], args.zoom));
    }
    let marks = args.marks.as_deref().map_or_else(|| Ok(Vec::new()), load).or_usage()?;
    let map = match &args.map {
        Some(m) => Some(Map::load(&expand(m)).or_usage()?),
        // a map beside the image that is not one is only missed by a mark that needs it
        None => Some(map_path(&src)).filter(|p| p.is_file()).and_then(|p| Map::load(&p).ok()),
    };
    view.camera = map.as_ref().map(|m| &m.camera);
    if let Some(step) = args.grid {
        grid(&mut pic, &view, step);
    }
    if !marks.is_empty() {
        draw(&mut pic, &marks, &view).or_usage()?;
    }
    if let Some(p) = &args.photo {
        let p = expand(p);
        if !p.is_file() {
            return Err(usage(format_args!("--ref: no such image {}", p.display().to_string().repr())));
        }
        pic = beside(&Picture::open(&p)?, &pic);
    }
    let out = args.out.as_ref().map_or_else(|| src.with_file_name(format!("{}.marked.png", stem(&src))), expand);
    pic.save(&out)?;
    let count: serde_json::Map<String, serde_json::Value> =
        marks.iter().map(|(k, v)| ((*k).to_owned(), json!(v.len()))).collect();
    emit(&json!({"image": src, "out": out, "size": [pic.w, pic.h], "marks": count, "crop": cut, "zoom": args.zoom}))
}
