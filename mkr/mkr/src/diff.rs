//! `mkr diff`: two folders of frames and layers compared file by file, for `mk round` (mkmmd/render/rounddiff.py).
//!
//! The list names the files (paths relative to both folders, one a line, a tab and a tag after one when sheets are
//! wanted). Each pair is read whole; the same bytes are the same file and nothing is decoded. Otherwise a PNG is decoded
//! on both sides (8 bits a channel: 16-bit and palette files are brought to it) and compared pixel by pixel: the pixels
//! that differ in any channel by any level, those that differ by more than 8 levels, the largest difference and the box
//! of the changed pixels. Two pictures of other sizes or channels differ everywhere. Any other file differs by its bytes.
//! The pairs are compared on rayon's pool.
//!
//! With sheets, each tag's most changed files (up to `max_sheets`) are drawn on one sheet, a row each: the file before
//! (folder a) and after (folder b), cropped to the union of their changed boxes, padded, scaled up to 3x (or down to fit),
//! each side labelled with its frame.

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::json;

/// A changed pixel by more than this many levels counts in `pixels8`.
pub const LEVELS: u8 = 8;
/// The largest side of a crop on a sheet, in pixels (a crop scaled to fit, up to `UP` times).
const SIDE_W: f64 = 900.0;
const SIDE_H: f64 = 640.0;
const UP: f64 = 3.0;

/// An 8-bit picture: `ch` channels a pixel (1 grey, 2 grey and alpha, 3 RGB, 4 RGBA), row 0 the top.
pub struct Image {
    pub w: u32,
    pub h: u32,
    pub ch: usize,
    pub data: Vec<u8>,
}

/// A PNG in memory, decoded to 8 bits a channel.
pub fn decode_png(bytes: &[u8]) -> Result<Image> {
    let mut dec = png::Decoder::new(std::io::Cursor::new(bytes));
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info()?;
    let mut data = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut data)?;
    data.truncate(info.buffer_size());
    let ch = info.color_type.samples();
    Ok(Image { w: info.width, h: info.height, ch, data })
}

/// What changed between two pictures. `bbox`: [x0, y0, x1, y1] in pixels, the ends exclusive (None: nothing changed).
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Change {
    pub pixels: u64,
    pub pixels8: u64,
    pub max: u8,
    #[serde(rename = "box")]
    pub bbox: Option<[u32; 4]>,
    pub size: [u32; 2],
    /// The two pictures are not the same size or kind: every pixel counts.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub shape: bool,
}

/// The pixels of `b` that differ from `a`'s.
pub fn compare(a: &Image, b: &Image) -> Change {
    if (a.w, a.h, a.ch) != (b.w, b.h, b.ch) {
        let (w, h) = (a.w.max(b.w), a.h.max(b.h));
        let n = w as u64 * h as u64;
        return Change { pixels: n, pixels8: n, max: 255, bbox: Some([0, 0, w, h]), size: [b.w, b.h], shape: true };
    }
    let (w, ch) = (a.w as usize, a.ch);
    let mut c = Change { size: [b.w, b.h], ..Change::default() };
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0u32, 0u32);
    for (y, (ra, rb)) in a.data.chunks_exact(w * ch).zip(b.data.chunks_exact(w * ch)).enumerate() {
        if ra == rb {
            continue;
        }
        let mut row_hit = false;
        for (x, (pa, pb)) in ra.chunks_exact(ch).zip(rb.chunks_exact(ch)).enumerate() {
            let d = pa.iter().zip(pb).map(|(&p, &q)| p.abs_diff(q)).max().unwrap_or(0);
            if d == 0 {
                continue;
            }
            c.pixels += 1;
            c.pixels8 += (d > LEVELS) as u64;
            c.max = c.max.max(d);
            x0 = x0.min(x as u32);
            x1 = x1.max(x as u32 + 1);
            row_hit = true;
        }
        if row_hit {
            y0 = y0.min(y as u32);
            y1 = y as u32 + 1;
        }
    }
    if c.pixels > 0 {
        c.bbox = Some([x0, y0, x1, y1]);
    }
    c
}

/// One line of the list: a path relative to both folders, and the sheet it belongs on.
pub struct Item {
    pub path: String,
    pub tag: Option<String>,
}

pub fn read_list(text: &str) -> Vec<Item> {
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| match l.split_once('\t') {
            Some((p, t)) => Item { path: p.to_string(), tag: Some(t.to_string()) },
            None => Item { path: l.to_string(), tag: None },
        })
        .collect()
}

/// How one pair came out.
enum Outcome {
    Same { decoded: bool },
    Missing(&'static str),
    Pixels(Change),
    Bytes,
}

fn is_png(path: &str) -> bool {
    path.rsplit('.').next().is_some_and(|e| e.eq_ignore_ascii_case("png"))
}

fn compare_pair(a: &Path, b: &Path, rel: &str) -> Result<Outcome> {
    let (ba, bb) = (std::fs::read(a.join(rel)), std::fs::read(b.join(rel)));
    let (ba, bb) = match (ba, bb) {
        (Ok(x), Ok(y)) => (x, y),
        (Err(_), Err(_)) => return Ok(Outcome::Missing("both")),
        (Err(_), Ok(_)) => return Ok(Outcome::Missing("a")),
        (Ok(_), Err(_)) => return Ok(Outcome::Missing("b")),
    };
    if ba == bb {
        return Ok(Outcome::Same { decoded: false });
    }
    if !is_png(rel) {
        return Ok(Outcome::Bytes);
    }
    let ia = decode_png(&ba).with_context(|| format!("{}", a.join(rel).display()))?;
    let ib = decode_png(&bb).with_context(|| format!("{}", b.join(rel).display()))?;
    let c = compare(&ia, &ib);
    Ok(if c.pixels == 0 { Outcome::Same { decoded: true } } else { Outcome::Pixels(c) })
}

/// `mkr diff`'s report: {files, same_bytes, decoded, changed: [{path, tag?, pixels, pixels8, max, box, size, shape?} or
/// {path, tag?, bytes: true}], missing: [{path, tag?, side: a|b|both}], sheets: {tag: file}, seconds}.
pub fn run(a: &Path, b: &Path, list: &Path, sheets: Option<&Path>, max_sheets: usize) -> Result<serde_json::Value> {
    let t0 = Instant::now();
    let text = std::fs::read_to_string(list).with_context(|| format!("cannot read {}", list.display()))?;
    let items = read_list(&text);
    let outcomes: Vec<Outcome> =
        items.par_iter().map(|it| compare_pair(a, b, &it.path)).collect::<Result<Vec<_>>>()?;
    let (mut same_bytes, mut decoded) = (0usize, 0usize);
    let (mut changed, mut missing) = (Vec::new(), Vec::new());
    let mut by_tag: std::collections::BTreeMap<&str, Vec<(&Item, &Change)>> = Default::default();
    for (it, o) in items.iter().zip(&outcomes) {
        let mut rec = json!({"path": it.path});
        if let Some(t) = &it.tag {
            rec["tag"] = json!(t);
        }
        match o {
            Outcome::Same { decoded: d } => {
                if *d { decoded += 1 } else { same_bytes += 1 }
            }
            Outcome::Missing(side) => {
                rec["side"] = json!(side);
                missing.push(rec);
            }
            Outcome::Bytes => {
                rec["bytes"] = json!(true);
                changed.push(rec);
            }
            Outcome::Pixels(c) => {
                decoded += 1;
                if let serde_json::Value::Object(m) = serde_json::to_value(c)? {
                    rec.as_object_mut().unwrap().extend(m);
                }
                changed.push(rec);
                if let Some(t) = &it.tag {
                    by_tag.entry(t.as_str()).or_default().push((it, c));
                }
            }
        }
    }
    let compare_seconds = t0.elapsed().as_secs_f64();
    let mut drawn = serde_json::Map::new();
    if let Some(dir) = sheets {
        let todo: Vec<(&str, Vec<(&Item, &Change)>)> = by_tag
            .into_iter()
            .map(|(t, mut v)| {
                v.sort_by(|x, y| y.1.pixels.cmp(&x.1.pixels).then(x.0.path.cmp(&y.0.path)));
                v.truncate(max_sheets.max(1));
                (t, v)
            })
            .collect();
        let files: Vec<(String, PathBuf)> = todo
            .par_iter()
            .map(|(t, v)| {
                let out = dir.join(format!("{t}.png"));
                sheet(a, b, v, &out).map(|_| (t.to_string(), out))
            })
            .collect::<Result<Vec<_>>>()?;
        for (t, p) in files {
            drawn.insert(t, json!(p.to_string_lossy()));
        }
    }
    let r = |x: f64| (x * 1000.0).round() / 1000.0;
    Ok(json!({"files": items.len(), "same_bytes": same_bytes, "decoded": decoded, "changed": changed,
              "missing": missing, "sheets": drawn, "compare_seconds": r(compare_seconds),
              "seconds": r(t0.elapsed().as_secs_f64())}))
}

/// `img` as RGB over mid grey (grey widened, alpha laid over 128).
fn to_rgb(img: &Image) -> image::RgbImage {
    let mut out = image::RgbImage::new(img.w, img.h);
    for (px, o) in img.data.chunks_exact(img.ch).zip(out.pixels_mut()) {
        let (rgb, a) = match img.ch {
            1 => ([px[0]; 3], 255),
            2 => ([px[0]; 3], px[1]),
            3 => ([px[0], px[1], px[2]], 255),
            _ => ([px[0], px[1], px[2]], px[3]),
        };
        let over = |c: u8| ((c as u32 * a as u32 + 128 * (255 - a as u32) + 127) / 255) as u8;
        o.0 = [over(rgb[0]), over(rgb[1]), over(rgb[2])];
    }
    out
}

/// The union of the boxes, padded by a twentieth of the picture (16 pixels at least), within the picture.
pub fn crop_box(boxes: &[[u32; 4]], w: u32, h: u32) -> [u32; 4] {
    let mut u = [u32::MAX, u32::MAX, 0, 0];
    for b in boxes {
        u = [u[0].min(b[0]), u[1].min(b[1]), u[2].max(b[2]), u[3].max(b[3])];
    }
    let pad = (w.max(h) / 20).max(16);
    [u[0].saturating_sub(pad), u[1].saturating_sub(pad), (u[2] + pad).min(w), (u[3] + pad).min(h)]
}

/// The scale a crop of `bw` x `bh` is drawn at: whole steps up to UP when it fits, down to fit when it does not.
pub fn crop_scale(bw: u32, bh: u32) -> f64 {
    let fit = (SIDE_W / bw as f64).min(SIDE_H / bh as f64);
    if fit >= 1.0 { fit.min(UP).floor() } else { fit }
}

fn sheet(a: &Path, b: &Path, rows: &[(&Item, &Change)], out: &Path) -> Result<()> {
    let load = |dir: &Path, rel: &str| -> Result<Image> {
        let p = dir.join(rel);
        decode_png(&std::fs::read(&p).with_context(|| format!("cannot read {}", p.display()))?)
            .with_context(|| format!("{}", p.display()))
    };
    let pics: Vec<(Image, Image)> = rows.iter().map(|(it, _)| Ok((load(a, &it.path)?, load(b, &it.path)?))).collect::<Result<_>>()?;
    let (w, h) = (pics[0].1.w, pics[0].1.h);
    let boxes: Vec<[u32; 4]> = rows.iter().filter(|(_, c)| !c.shape).filter_map(|(_, c)| c.bbox).collect();
    let cb = if boxes.is_empty() { [0, 0, w, h] } else { crop_box(&boxes, w, h) };
    let (bw, bh) = (cb[2] - cb[0], cb[3] - cb[1]);
    let s = crop_scale(bw, bh);
    let (sw, sh) = (((bw as f64 * s).round() as u32).max(1), ((bh as f64 * s).round() as u32).max(1));
    let filter = if s >= 1.0 { image::imageops::FilterType::Nearest } else { image::imageops::FilterType::Triangle };
    const GAP: u32 = 8;
    const LABEL: u32 = 2 * 7 + 8;
    let (sheet_w, row_h) = (2 * sw + 3 * GAP, LABEL + sh + GAP);
    let mut img = image::RgbImage::from_pixel(sheet_w, GAP + row_h * pics.len() as u32, image::Rgb([24, 24, 24]));
    for (k, ((it, _), (pa, pb))) in rows.iter().zip(&pics).enumerate() {
        let frame = Path::new(&it.path).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let top = GAP + k as u32 * row_h;
        for (side, (pic, word)) in [(pa, "BEFORE"), (pb, "AFTER")].into_iter().enumerate() {
            let left = GAP + side as u32 * (sw + GAP);
            text(&mut img, left, top + 4, &format!("{word} {frame}"), 2);
            let rgb = to_rgb(pic);
            let (x1, y1) = (cb[2].min(pic.w), cb[3].min(pic.h));
            if cb[0] >= x1 || cb[1] >= y1 {
                continue;
            }
            let crop = image::imageops::crop_imm(&rgb, cb[0], cb[1], x1 - cb[0], y1 - cb[1]).to_image();
            let scaled = image::imageops::resize(&crop, sw, sh, filter);
            image::imageops::replace(&mut img, &scaled, left as i64, (top + LABEL) as i64);
        }
    }
    crate::output::write_png(out, img.width(), img.height(), img.as_raw())
}

/// 5 x 7 glyphs, a row a byte (bit 4 the left).
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        _ => [0; 7],
    }
}

fn text(img: &mut image::RgbImage, x: u32, y: u32, s: &str, k: u32) {
    for (i, c) in s.chars().enumerate() {
        for (r, bits) in glyph(c).iter().enumerate() {
            for col in 0..5u32 {
                if bits >> (4 - col) & 1 == 0 {
                    continue;
                }
                for dy in 0..k {
                    for dx in 0..k {
                        let (px, py) = (x + (i as u32 * 6 + col) * k + dx, y + r as u32 * k + dy);
                        if px < img.width() && py < img.height() {
                            img.put_pixel(px, py, image::Rgb([235, 235, 235]));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Image {
        let mut data = Vec::new();
        for y in 0..h {
            for x in 0..w {
                data.extend(f(x, y));
            }
        }
        Image { w, h, ch: 3, data }
    }

    #[test]
    fn counts_levels_and_the_box_of_the_changed_pixels() {
        let a = rgb(10, 6, |_, _| [100, 100, 100]);
        // two pixels apart: (2, 1) by one level in blue, (7, 4) by 20 in red; the box spans both, ends exclusive
        let b = rgb(10, 6, |x, y| match (x, y) {
            (2, 1) => [100, 100, 101],
            (7, 4) => [120, 100, 100],
            _ => [100, 100, 100],
        });
        let c = compare(&a, &b);
        assert_eq!((c.pixels, c.pixels8, c.max), (2, 1, 20));
        assert_eq!(c.bbox, Some([2, 1, 8, 5]));
        assert!(!c.shape);
        assert_eq!(compare(&a, &a), Change { size: [10, 6], ..Change::default() });
    }

    #[test]
    fn pictures_of_other_sizes_differ_everywhere() {
        let c = compare(&rgb(4, 4, |_, _| [0; 3]), &rgb(4, 5, |_, _| [0; 3]));
        assert!(c.shape);
        assert_eq!((c.pixels, c.bbox), (20, Some([0, 0, 4, 5])));
    }

    #[test]
    fn a_png_round_trips_and_same_bytes_are_not_decoded() {
        let dir = std::env::temp_dir().join(format!("mkr_diff_{}", std::process::id()));
        let (a, b) = (dir.join("a"), dir.join("b"));
        let one = rgb(8, 8, |x, _| [x as u8 * 10, 0, 0]);
        let two = rgb(8, 8, |x, y| if (x, y) == (3, 3) { [0, 50, 0] } else { [x as u8 * 10, 0, 0] });
        crate::output::write_png(&a.join("00001.png"), 8, 8, &one.data).unwrap();
        crate::output::write_png(&b.join("00001.png"), 8, 8, &one.data).unwrap();
        crate::output::write_png(&a.join("plate/p/00002.png"), 8, 8, &one.data).unwrap();
        crate::output::write_png(&b.join("plate/p/00002.png"), 8, 8, &two.data).unwrap();
        crate::output::write_png(&a.join("00003.png"), 8, 8, &one.data).unwrap();
        let list = dir.join("list.txt");
        std::fs::write(&list, "00001.png\tt\nplate/p/00002.png\tt\n00003.png\n").unwrap();
        let r = run(&a, &b, &list, Some(&dir.join("sheets")), 3).unwrap();
        assert_eq!(r["same_bytes"], 1);
        assert_eq!(r["changed"].as_array().unwrap().len(), 1);
        let ch = &r["changed"][0];
        assert_eq!((ch["path"].as_str(), ch["pixels"].as_u64(), ch["max"].as_u64()), (Some("plate/p/00002.png"), Some(1), Some(50)));
        assert_eq!(ch["box"], json!([3, 3, 4, 4]));
        assert_eq!(r["missing"], json!([{"path": "00003.png", "side": "b"}]));
        assert!(dir.join("sheets/t.png").is_file());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_crop_is_padded_and_scaled_up_to_three_times() {
        assert_eq!(crop_box(&[[100, 200, 110, 220], [300, 210, 310, 215]], 1080, 1920), [4, 104, 406, 316]);
        assert_eq!(crop_box(&[[0, 0, 1080, 1920]], 1080, 1920), [0, 0, 1080, 1920]);
        assert_eq!(crop_scale(100, 100), 3.0);
        assert_eq!(crop_scale(400, 300), 2.0);
        assert!(crop_scale(1080, 1920) < 1.0);
    }
}
