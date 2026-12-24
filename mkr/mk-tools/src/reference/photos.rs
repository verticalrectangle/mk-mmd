//! Reference photos from Wikimedia Commons: what a real thing looks like, to model it from.
//!
//! The search takes photographs wide enough whose licence is known, in a standard thumbnail width, and keeps licence,
//! author and page beside them (`SOURCES.json`) with a sheet to look at. They are looked at, never used as a texture or
//! seen in a render. Wikimedia's rules for programs are kept: one request at a time with a gap, `maxlag`, `Retry-After`.

use std::path::Path;

use anyhow::{Context, Result, bail};
use mk_base::pyjson;
use mk_base::text::draw::Type;
use serde_json::{Map, Value, json};
use unicode_normalization::UnicodeNormalization;

use super::web::{Web, Wire, room_for};
use crate::common::{KEPT, head, make_dir, quote, read, round, text, truthy, usage, write};
use crate::draw::Picture;

const API: &str = "https://commons.wikimedia.org/w/api.php";
pub const AGENT: &str = "mk-ref/1.0 (modelling reference photos for a personal video tool; curl)";
/// Seconds between two requests.
pub const GAP: f64 = 1.0;
/// The widths Wikimedia serves.
const WIDTHS: [u32; 11] = [20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840];
const PHOTOS: [(&str, &str); 3] = [("image/jpeg", ".jpg"), ("image/png", ".png"), ("image/webp", ".webp")];
const META: &str = "LicenseShortName|LicenseUrl|UsageTerms|Artist|Credit|AttributionRequired|NonFree|ImageDescription";
/// Titles looked at before giving up, and asked about at once.
const MOST_SEEN: usize = 200;
const BATCH: usize = 50;
const MOST_BYTES: u64 = 15_000_000;
/// GB that stay free.
const KEPT_FREE: f64 = 0.5;
/// Times a lagging server is asked.
const LAGS: i32 = 5;
const SOURCES: &str = "SOURCES.json";
const SHEET: &str = "contact_sheet.jpg";
const USE: &str = "visual reference only for modelling; not used as a texture or in renders";

/// The smallest width served that is at least `width`.
pub fn width_served(width: u32) -> u32 {
    WIDTHS.into_iter().find(|w| *w >= width).unwrap_or(3840)
}

/// A file's name from its title: its letters and digits, the rest `_`, without the ending.
pub fn slug(title: &str) -> String {
    let ending = |e: &str| (2..=5).contains(&e.len()) && e.chars().all(|c| c.is_ascii_alphanumeric());
    let stem = title.rsplit_once('.').filter(|(_, e)| ending(e)).map_or(title, |(s, _)| s);
    let words: Vec<&str> = stem.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).collect();
    let all = words.join("_").to_lowercase();
    if all.is_empty() { "photo".into() } else { head(&all, 80).into() }
}

/// The text of a piece of HTML, on one line.
pub fn plain(html: &str) -> String {
    let mut out = String::new();
    let mut rest = html;
    while let Some(at) = rest.find(['<', '&']) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let end = rest.find(if rest.starts_with('<') { '>' } else { ';' });
        let read = end.and_then(|e| Some((if rest.starts_with('<') { ' ' } else { character(&rest[1..e])? }, e + 1)));
        let (c, len) = read.unwrap_or((if rest.starts_with('<') { '<' } else { '&' }, 1));
        out.push(c);
        rest = &rest[len..];
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The character an HTML name (`amp`, `#233`, `#xe9`) stands for.
fn character(name: &str) -> Option<char> {
    if let Some(n) = name.strip_prefix('#') {
        let code = n.strip_prefix(['x', 'X']).map_or_else(|| n.parse(), |h| u32::from_str_radix(h, 16));
        return char::from_u32(code.ok()?);
    }
    let known = [("amp", '&'), ("lt", '<'), ("gt", '>'), ("quot", '"'), ("apos", '\''), ("nbsp", ' '), ("ndash", '\u{2013}'), ("mdash", '\u{2014}')];
    known.iter().find(|k| k.0 == name).map(|k| k.1)
}

/// Text the plain font has letters for.
fn ascii(said: &str) -> String {
    said.replace(['\u{2014}', '\u{2013}'], "-").nfkd().filter(char::is_ascii).collect()
}

/// One call of Wikimedia's API; a server that lags behind is waited for.
fn api<W: Wire>(web: &mut Web<W>, ask: &[(&str, &str)]) -> Result<Value> {
    let fixed = [("format", "json"), ("formatversion", "2"), ("maxlag", "5")];
    let query: Vec<String> = fixed.iter().chain(ask).map(|(k, v)| format!("{k}={}", quote(v).replace('/', "%2F"))).collect();
    let url = format!("{API}?{}", query.join("&"));
    for turn in 1..=LAGS {
        let said: Value = serde_json::from_slice(&web.get(&url, None, 50_000_000)?).context("Wikimedia's answer is not JSON")?;
        let e = &said["error"];
        match e["code"].as_str() {
            None => return Ok(said),
            // Behind, or its search has too many askers.
            Some(code) if code == "maxlag" || code.ends_with("too-busy-error") => {
                web.retries += 1;
                web.pause(e["lag"].as_f64().unwrap_or(0.0) + 2f64.powi(turn));
            }
            Some(code) => bail!("Wikimedia API: {code}: {}", e["info"].as_str().unwrap_or_default()),
        }
    }
    bail!("Wikimedia API: the servers stayed behind")
}

/// A value of a file's own description.
fn said<'a>(info: &'a Value, key: &str) -> &'a Value {
    &info["extmetadata"][key]["value"]
}

fn said_plain(info: &Value, keys: &[&str]) -> String {
    keys.iter().map(|k| plain(said(info, k).as_str().unwrap_or_default())).find(|s| !s.is_empty()).unwrap_or_default()
}

/// Whether a value says yes, as a word or as a truth.
fn yes(v: &Value) -> bool {
    v.as_bool() == Some(true) || v.as_str().is_some_and(|s| s.eq_ignore_ascii_case("true"))
}

const TERMS: [&str; 2] = ["LicenseShortName", "UsageTerms"];

/// Why a file is not wanted, as the report counts it.
fn refused(info: &Value, min_width: u32) -> Option<&'static str> {
    if !PHOTOS.iter().any(|p| info["mime"] == p.0) {
        Some("not_a_photo")
    } else if yes(said(info, "NonFree")) {
        Some("non_free")
    } else if said_plain(info, &TERMS).is_empty() {
        Some("no_licence_data")
    } else if info["width"].as_u64().unwrap_or(0) < min_width as u64 {
        Some("too_small")
    } else {
        None
    }
}

/// Where a file is from and what may be done with it.
fn described(title: &str, info: &Value, query: &str) -> Map<String, Value> {
    let v = json!({
        "title": title, "page": info["descriptionurl"].as_str().unwrap_or_default(), "license": said_plain(info, &TERMS),
        "license_url": said_plain(info, &["LicenseUrl"]), "author": said_plain(info, &["Artist", "Credit"]),
        "attribution_required": yes(said(info, "AttributionRequired")),
        "description": head(&said_plain(info, &["ImageDescription"]), 200), "width": info["width"], "height": info["height"],
        "query": query, "use": USE,
    });
    v.as_object().cloned().unwrap_or_default()
}

/// The photos a folder holds already.
fn sources(folder: &Path) -> Result<Vec<Value>> {
    let path = folder.join(SOURCES);
    if !path.exists() {
        return Ok(Vec::new());
    }
    serde_json::from_slice(&read(&path)?).with_context(|| path.display().to_string())
}

/// Puts a file in its place whole.
fn put(path: &Path, data: &[u8]) -> Result<()> {
    let part = path.with_file_name(format!("{}.part", crate::common::name(path)));
    write(&part, data)?;
    std::fs::rename(&part, path).with_context(|| path.display().to_string())
}

/// What is asked for.
pub struct Ask<'a> {
    pub query: &'a str,
    /// Photos of this query the folder is to hold.
    pub n: usize,
    /// Of the original, in pixels.
    pub min_width: u32,
    /// Of what is fetched.
    pub width: u32,
}

/// Fetches photographs into `folder` until it holds enough of the query: the same query again adds nothing, another adds
/// its own. What the command prints.
pub fn fetch<W: Wire>(web: &mut Web<W>, folder: &Path, ask: &Ask) -> Result<Value> {
    let query = ask.query.split_whitespace().collect::<Vec<_>>().join(" ");
    if query.is_empty() {
        return Err(usage("give a search query, e.g. mk ref photos 'old red convertible'"));
    }
    if ask.n < 1 {
        return Err(usage("--n must be at least 1"));
    }
    let wide = width_served(ask.width);
    let mut all = sources(folder)?;
    let already = all.iter().filter(|e| e["query"] == query.as_str()).count();
    let want = ask.n.saturating_sub(already);
    let (mut added, mut seen) = (0, 0);
    let mut skipped: Map<String, Value> = Map::new();
    let mut failed = Vec::new();
    let mut from = (want > 0).then_some(0);
    while let Some(offset) = from.filter(|_| added < want && seen < MOST_SEEN) {
        let found = api(web, &[
            ("action", "query"), ("list", "search"), ("srsearch", &format!("{query} filetype:bitmap")), ("srnamespace", "6"),
            ("srlimit", &BATCH.to_string()), ("sroffset", &offset.to_string()), ("srprop", ""),
        ])?;
        from = found["continue"]["sroffset"].as_u64();
        let titles: Vec<&str> =
            found["query"]["search"].as_array().into_iter().flatten().filter_map(|h| h["title"].as_str()).collect();
        if titles.is_empty() {
            break;
        }
        seen += titles.len();
        let about = api(web, &[
            ("action", "query"), ("prop", "imageinfo"), ("titles", &titles.join("|")), ("iiprop", "url|size|mime|extmetadata"),
            ("iiurlwidth", &wide.to_string()), ("iiextmetadatafilter", META),
        ])?;
        let pages = about["query"]["pages"].as_array().map_or(&[][..], Vec::as_slice);
        for full in titles {
            if added >= want {
                break;
            }
            let title = full.strip_prefix("File:").unwrap_or(full);
            let info = pages.iter().find(|p| p["title"] == full).map(|p| &p["imageinfo"][0]).filter(|i| !i.is_null());
            let why = if all.iter().any(|e| e["title"] == title) {
                Some("already_in_set")
            } else {
                info.map_or(Some("no_image_info"), |i| refused(i, ask.min_width))
            };
            let info = match (why, info) {
                (None, Some(i)) => i,
                (why, _) => {
                    let n = skipped.entry(why.unwrap_or("no_image_info")).or_insert(json!(0));
                    *n = json!(n.as_u64().unwrap_or(0) + 1);
                    continue;
                }
            };
            make_dir(folder)?;
            let ending = PHOTOS.iter().find(|p| info["mime"] == p.0).map_or("", |p| p.1);
            let names = (1..).map(|k| if k == 1 { slug(title) + ending } else { format!("{}_{k}{ending}", slug(title)) });
            let taken = |n: &String| folder.join(n).exists() || all.iter().any(|e| e["file"] == n.as_str());
            let name = names.into_iter().find(|n| !taken(n)).context("no free name")?;
            let one = || -> Result<[u32; 2]> {
                let path = folder.join(&name);
                room_for(&path, MOST_BYTES, KEPT_FREE)?;
                let url = info["thumburl"].as_str().or(info["url"].as_str()).context("no address of the picture")?;
                let body = web.get(url, None, MOST_BYTES)?;
                let im = image::load_from_memory(&body).with_context(|| format!("{name}: not a readable image"))?;
                put(&path, &body)?;
                Ok([im.width(), im.height()])
            }();
            match one {
                Ok([w, h]) => {
                    let mut e = Map::from_iter([("file".to_owned(), json!(name))]);
                    e.extend(described(title, info, &query));
                    e.extend([("thumb_width".to_owned(), json!(w)), ("thumb_height".to_owned(), json!(h))]);
                    all.push(e.into());
                    added += 1;
                    // After every photo: a run that is broken off keeps them.
                    put(&folder.join(SOURCES), (pyjson::dumps(&all, KEPT)? + "\n").as_bytes())?;
                }
                Err(e) => failed.push(json!({"title": title, "error": format!("{e:#}")})),
            }
        }
    }
    let keys = ["file", "title", "page", "license", "author", "width", "height"];
    let photos: Vec<Value> = all.iter().map(|e| keys.iter().map(|k| (k.to_string(), e[*k].clone())).collect::<Map<_, _>>().into()).collect();
    let mut out = json!({
        "query": query, "dir": text(folder), "added": added, "count": all.len(), "requested": ask.n, "min_width": ask.min_width,
        "width": wide, "skipped": skipped, "failed": failed,
        "sources": (!all.is_empty()).then(|| text(&folder.join(SOURCES))), "photos": photos,
        "http": {"retries": web.retries, "waited_s": round(web.waited, 1)},
        "note": "visual references only: licence and author are in SOURCES.json; look at the contact sheet before modelling, \
                 and name the angles you will compare against",
    });
    if ask.width != wide {
        out["width_note"] = json!(format!("{} px is not a thumbnail width Wikimedia serves: used {wide}", ask.width));
    }
    if already > 0 {
        out["already_in_set"] = json!(already);
    }
    if added < want {
        out["short"] = json!(format!(
            "only {added} of {want} new photos fit (>= {} px wide, a photograph, licence data); try other words or --min-width",
            ask.min_width
        ));
    }
    if !all.is_empty() {
        let path = folder.join(SHEET);
        sheet(folder, &all)?.save(&path)?;
        out["sheet"] = json!(text(&path));
    }
    Ok(out)
}

/// Every photo of a folder in one picture, numbered, with its licence and author.
fn sheet(folder: &Path, all: &[Value]) -> Result<Picture> {
    const COLUMNS: usize = 4;
    const TILE: [usize; 2] = [320, 240];
    const LABEL: usize = 30;
    const GAP: usize = 6;
    let [tw, th] = TILE;
    let kind = Type::plain(12.0);
    let rows = all.len().div_ceil(COLUMNS);
    let mut pic = Picture::new(COLUMNS * (tw + GAP) + GAP, rows * (th + LABEL + GAP) + GAP, [35, 33, 54, 255]);
    for (i, e) in all.iter().enumerate() {
        let (x, y) = (GAP + (i % COLUMNS) * (tw + GAP), GAP + (i / COLUMNS) * (th + LABEL + GAP));
        let word = |k: &str| e[k].as_str().unwrap_or_default();
        let at = |dx: usize, dy: usize| glam::DVec2::new((x + dx) as f64, (y + dy) as f64);
        match Picture::open(&folder.join(word("file"))) {
            Ok(im) => {
                let k = (tw as f64 / im.w as f64).min(th as f64 / im.h as f64).min(1.0);
                let im = im.resized(crate::draw::scaled([im.w as u32, im.h as u32], k));
                pic.paste(&im, [x + (tw - im.w) / 2, y + (th - im.h) / 2]);
            }
            Err(_) => pic.text(at(GAP, GAP), "missing", &kind, [235, 111, 146, 255]),
        }
        let by = if truthy(&e["author"]) { format!("{} - {}", word("license"), word("author")) } else { word("license").to_owned() };
        pic.text(at(0, th + 2), &format!("{}. {}", i + 1, head(&ascii(word("title")), 44)), &kind, [224, 222, 244, 255]);
        pic.text(at(0, th + 16), head(&ascii(&by), 52), &kind, [144, 140, 170, 255]);
    }
    Ok(pic)
}
