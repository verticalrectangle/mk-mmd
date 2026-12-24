//! `mk mcp`: a server for agents over stdin and stdout (Model Context Protocol, one JSON message a line). Every file an agent
//! works on stays warm between its calls, so an answer takes what the edit takes.

use std::collections::HashMap;
use std::io::{BufRead, Read, Write};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value as Json, json};

use super::source::{self, Source};
use super::{Bench, cli, draw, words};
use crate::fit::compare::{Kept, compare};
use crate::fit::trace::trace;
use crate::fit::{Ask, Photo, fit_ready};

const HOW: &str = "Shape files are things made by text: a few statements in Python's syntax, forms by name, relations that place them, \
paints, checks. With photos: `trace` gives a photo's outline as points to build from, build the structure, `compare` says piece by piece what is left, then `fit`. Work in small steps: `shape` with an edit answers in milliseconds with every form's size and place, what touches \
what, gaps, thin walls, problems and what changed. Read those numbers instead of guessing from pictures; `look` when the eye is \
needed. `words` lists every function. State what must be true with check(...), and give what may vary as param(value, lo, hi, note).";

fn tools() -> Json {
    let file = json!({"type": "string", "description": "NAME.shape, or library:NAME to read one of the library's"});
    let set = json!({"type": "object", "description": "params of the file to run it with, by name"});
    let at = json!({"type": "number", "description": "seconds: what the file makes of t (default 0)"});
    let photos = json!({"type": "array", "items": {"type": "object", "required": ["path"], "properties": {
        "path": {"type": "string"}, "side": {"type": "string", "description": "roughly where it was taken from: front, back, left, right, top, bottom, or a direction to the viewer \"x,y,z\": \"-1,-1,0.3\" is from the front left, a little above; left out: found"},
        "mask": {"type": "string", "description": "a picture of what is the thing, white on black, where the background does not tell"},
        "lens": {"type": "number", "description": "the picture's height as an angle in degrees; 0: a drawing without perspective; left out: found"},
        "points": {"type": "array", "description": "named places seen in it", "items": {"type": "object", "required": ["what", "at"], "properties": {
            "what": {"type": "string", "description": "a form and top, bottom, left, right, front, back or middle: \"handle top\"; or a use point"},
            "at": {"type": "array", "items": {"type": "number"}, "description": "x, y in the photo's pixels"}}}},
        "on": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "[[x, y]]: pixels on the thing, where the answer says its outline is not sure or the ground is not plain"},
        "off": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}, "description": "[[x, y]]: pixels beside it, or seen through it"},
        "leave": {"type": "array", "items": {"type": "string"}, "description": "compare only: forms this photo or its mask does not show, by name or by what their names begin with (\"spoke\")"},
        "around": {"type": "array", "items": {"type": "number"}, "description": "a box round it: left, top, right, bottom"}
    }}});
    let sizes = json!({"type": "array", "description": "known sizes; without one only proportions are sure", "items": {"type": "object", "required": ["along", "metres"], "properties": {
        "of": {"type": "string", "description": "a form (left out: the whole thing)"}, "along": {"type": "string", "enum": ["width", "depth", "height"]}, "metres": {"type": "number"}}}});
    json!([
        {
            "name": "shape",
            "description": "Run a shape file and get its report: sizes, places, contacts, gaps, walls, problems, checks, what changed since the \
                            last run. With `text` the file is written first; with `edits` each `old` (found exactly once) becomes `new`. An edit \
                            whose file does not run is kept, so the next edit can mend it.",
            "inputSchema": {"type": "object", "required": ["file"], "properties": {
                "file": file, "text": {"type": "string", "description": "the whole file, written before it runs"},
                "edits": {"type": "array", "items": {"type": "object", "required": ["old", "new"], "properties": {"old": {"type": "string"}, "new": {"type": "string"}}}},
                "set": set, "at": at, "json": {"type": "boolean", "description": "the report as JSON"}
            }}
        },
        {
            "name": "look",
            "description": "A picture of the thing under a plain light, from one side or several at once.",
            "inputSchema": {"type": "object", "required": ["file"], "properties": {
                "file": file, "set": set, "at": at,
                "from": {"type": "array", "items": {"type": "string"}, "description": "front, back, left, right, top, bottom, corner, or a direction to the viewer \"x,y,z\" (default: corner)"},
                "size": {"type": "integer", "description": "pixels a side of each (default 512)"}
            }}
        },
        {
            "name": "compare",
            "description": "Lay the thing as it is on photos of it: for each the camera that suits it best is found, then how much of the outline \
                            agrees and all that is left, piece by piece: the form, from where to where, how far and which way it is off, and what \
                            that costs of the percentage; and what one move, turn or size of a whole form would take away. Where the photo's \
                            outline is not sure it says so and gives no percentage. Nothing is changed.",
            "inputSchema": {"type": "object", "required": ["file", "photos"], "properties": {"file": file, "photos": photos, "sizes": sizes, "set": set,
                "picture": {"type": "boolean", "description": "also each photo with both outlines on it: green the photo's as it was found, red where it shows none, magenta the thing's"}}}
        },
        {
            "name": "trace",
            "description": "The outline of the thing in a photo as points, exact to about a pixel: do not read coordinates off a photo by eye. Each line is closed, [x, y] in the \
                            photo's pixels (y down), holes too. With `box` only what lies in it, with `file` also where each point is on the thing in \
                            metres (on the upright plane through its middle that faces the camera `compare` finds). For the edge of a body, a handle, a blade: trace it, \
                            scale it, build the form from it.",
            "inputSchema": {"type": "object", "required": ["photo"], "properties": {
                "photo": photos["items"],
                "box": {"type": "array", "items": {"type": "number"}, "description": "left, top, right, bottom in the photo's pixels"},
                "within": {"type": "number", "description": "pixels the lines between the points may leave the outline (default 0.7): more gives fewer points"},
                "file": {"type": "string", "description": "a shape file that stands about as the thing does in the photo"}
            }}
        },
        {
            "name": "fit",
            "description": "Find the file's param(value, lo, hi) numbers from photos: they and each photo's camera are moved until the outlines lie on \
                            each other and the file's checks hold. Says for each param its new value and how sure it is, for each photo what is \
                            left and where. Decide the structure first (every part there, `compare` about right), then fit.",
            "inputSchema": {"type": "object", "required": ["file", "photos"], "properties": {
                "file": file, "photos": photos, "sizes": sizes,
                "keep": {"type": "array", "items": {"type": "string"}, "description": "params that stay as they are"},
                "seconds": {"type": "number", "description": "how long it may take (8): then the best so far is the answer. A file so slow that this allows fewer than a hundred tries is refused, with what a try takes"},
                "tries": {"type": "integer", "description": "things made at most in the search (6000)"},
                "write": {"type": "boolean", "description": "write the numbers into the file (default true)"}
            }}
        },
        {
            "name": "words",
            "description": "Every function a shape file has beside Python's and numpy's own, with what it takes, and the names in the library.",
            "inputSchema": {"type": "object", "properties": {}}
        }
    ])
}

#[derive(Default)]
struct Server {
    benches: HashMap<String, Bench>,
    kept: Kept,
}

impl Server {
    fn source(&self, a: &Json) -> Result<Source> {
        source::open(a["file"].as_str().context("file is missing")?)
    }
    /// Runs the file; a mistake in it is an answer too.
    fn run(&mut self, a: &Json) -> Result<std::result::Result<super::bench::Made, String>> {
        let s = self.source(a)?;
        let sets: Vec<(String, Json)> = a["set"].as_object().into_iter().flatten().map(|(k, v)| (k.clone(), v.clone())).collect();
        if !self.benches.contains_key(&s.file) {
            self.benches.insert(s.file.clone(), s.bench()?);
        }
        let b = self.benches.get_mut(&s.file).expect("just put there");
        Ok(b.run(&s.text, &s.file, &sets, a["at"].as_f64().unwrap_or(0.0)).map_err(|e| e.to_string()))
    }

    fn write(&self, a: &Json) -> Result<()> {
        let file = a["file"].as_str().context("file is missing")?;
        let (text, edits) = (a["text"].as_str(), a["edits"].as_array());
        if text.is_none() && edits.is_none() {
            return Ok(());
        }
        if !file.ends_with(".shape") {
            bail!("{file}: only files called NAME.shape are written; copy a library file's text into one of your own");
        }
        let mut now = match text {
            Some(t) => t.to_owned(),
            None => std::fs::read_to_string(file).with_context(|| file.to_owned())?,
        };
        for (i, e) in edits.into_iter().flatten().enumerate() {
            let (old, new) = (e["old"].as_str().context("old is missing")?, e["new"].as_str().context("new is missing")?);
            match now.matches(old).count() {
                1 if !old.is_empty() => now = now.replacen(old, new, 1),
                n => bail!("edit {}: `old` is there {n} times, it has to be there once; nothing was written", i + 1),
            }
        }
        if let Some(p) = Path::new(file).parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(file, now).with_context(|| file.to_owned())
    }

    fn call(&mut self, name: &str, a: &Json) -> Result<(Json, bool)> {
        let text = |t: String| json!([{"type": "text", "text": t}]);
        match name {
            "shape" => {
                self.write(a)?;
                Ok(match self.run(a)? {
                    Err(e) => (text(e), true),
                    Ok(made) => {
                        let file = self.source(a)?.file;
                        let r = self.benches.get_mut(&file).expect("it ran").report(&made);
                        (text(if a["json"] == true { cli::data(&made, &r).to_string() } else { cli::text(&made, &r) }), false)
                    }
                })
            }
            "look" => {
                let made = match self.run(a)? {
                    Err(e) => return Ok((text(e), true)),
                    Ok(m) => m,
                };
                let from: Vec<&str> = a["from"].as_array().map_or_else(|| a["from"].as_str().into_iter().collect(), |v| v.iter().filter_map(Json::as_str).collect());
                let from = if from.is_empty() { vec!["corner"] } else { from };
                let size = a["size"].as_u64().unwrap_or(512).clamp(64, 2048) as u32;
                let mut out = Vec::new();
                for f in from {
                    let mut png = std::io::Cursor::new(Vec::new());
                    draw::picture(&made.thing, draw::view(f)?, [size, size]).write_to(&mut png, image::ImageFormat::Png)?;
                    out.push(json!({"type": "text", "text": f}));
                    out.push(json!({"type": "image", "mimeType": "image/png", "data": base64(png.get_ref())}));
                }
                Ok((out.into(), false))
            }
            "compare" => {
                let ask: Ask = serde_json::from_value(a.clone()).context("photos, sizes")?;
                let source = self.source(a)?;
                let made = match self.run(a)? {
                    Err(e) => return Ok((text(e), true)),
                    Ok(m) => m,
                };
                let look = self.benches.get_mut(&source.file).expect("it ran").see(&made);
                let got = compare(&source, &look, &made.thing, &ask, &mut self.kept)?;
                let mut out = vec![json!({"type": "text", "text": got.text()})];
                if a["picture"] == true {
                    for (s, p) in got.shots.iter().zip(&ask.photos) {
                        let mut png = std::io::Cursor::new(Vec::new());
                        s.picture(&p.path)?.write_to(&mut png, image::ImageFormat::Png)?;
                        out.push(json!({"type": "image", "mimeType": "image/png", "data": base64(png.get_ref())}));
                    }
                }
                Ok((out.into(), false))
            }
            "trace" => {
                let photo: Photo = serde_json::from_value(a["photo"].clone()).context("photo")?;
                let area = if a["box"].is_null() { None } else { Some(serde_json::from_value(a["box"].clone()).context("box: left, top, right, bottom")?) };
                let ready = self.kept.ready(&photo)?;
                let seen = if a["file"].is_null() {
                    None
                } else {
                    let source = self.source(a)?;
                    let made = match self.run(a)? {
                        Err(e) => return Ok((text(e), true)),
                        Ok(m) => m,
                    };
                    let look = self.benches.get_mut(&source.file).expect("it ran").see(&made);
                    let ask = Ask { photos: vec![photo.clone()], ..Default::default() };
                    let got = compare(&source, &look, &made.thing, &ask, &mut self.kept)?;
                    got.shots[0].cam.map(|c| (c.view(), look))
                };
                let within = a["within"].as_f64().unwrap_or(0.7);
                Ok((text(trace(&photo.name(), &ready.mask, area, within, seen.as_ref().map(|(v, l)| (v, l)))?), false))
            }
            "fit" => {
                let ask: Ask = serde_json::from_value(a.clone()).context("photos, sizes, keep, tries")?;
                let source = self.source(a)?;
                // a photo that was compared is not cut out again
                let from = std::time::Instant::now();
                let photos = ask.photos.iter().map(|p| self.kept.ready(p)).collect::<Result<Vec<_>>>()?;
                let got = fit_ready(&source, &ask, photos, from)?;
                let mut says = got.words();
                if a["write"] != false && source.file.ends_with(".shape") {
                    std::fs::write(&source.file, &got.text).with_context(|| source.file.clone())?;
                    says += &format!("\n  written into {}", source.file);
                }
                Ok((text(says), false))
            }
            "words" => {
                let names: Vec<&str> = source::names().collect();
                Ok((text(format!("{}\nIn the library: {}\n", words::text(), names.join(", "))), false))
            }
            n => bail!("no tool is called {n}"),
        }
    }

    /// The answer to one message; none to a notice.
    fn answer(&mut self, m: &Json) -> Option<Json> {
        let id = m.get("id")?;
        let done = |v: Json| Some(json!({"jsonrpc": "2.0", "id": id, "result": v}));
        match m["method"].as_str().unwrap_or("") {
            "initialize" => done(json!({
                "protocolVersion": m["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
                "capabilities": {"tools": {}}, "serverInfo": {"name": "mk", "version": env!("CARGO_PKG_VERSION")}, "instructions": HOW,
            })),
            "ping" => done(json!({})),
            "tools/list" => done(json!({"tools": tools()})),
            "tools/call" => {
                let p = &m["params"];
                let (content, wrong) = self.call(p["name"].as_str().unwrap_or(""), &p["arguments"])
                    .unwrap_or_else(|e| (json!([{"type": "text", "text": format!("{e:#}")}]), true));
                done(json!({"content": content, "isError": wrong}))
            }
            other => Some(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("no method is called {other}")}})),
        }
    }
}

/// What was said to the server and not yet read when it began anew.
const REST: &str = "MK_MCP_REST";
type Said = std::sync::Mutex<std::io::BufReader<Box<dyn std::io::Read + Send>>>;

/// The program: serves its own input and output. A file that hangs in one word is answered for with its line, and the
/// server begins anew in its place, for nothing else ends what the word does; the files are on the disk, only what was kept
/// of their runs is made again.
pub fn main() -> Result<()> {
    let rest = std::env::var(REST).unwrap_or_default();
    let said: &'static Said = Box::leak(Box::new(Said::new(std::io::BufReader::new(Box::new(std::io::Cursor::new(rest).chain(std::io::stdin()))))));
    static ASKED: std::sync::Mutex<Json> = std::sync::Mutex::new(Json::Null);
    crate::lang::on_over(|says| {
        let id = ASKED.lock().map(|a| a.clone()).unwrap_or(Json::Null);
        let answer = json!({"jsonrpc": "2.0", "id": id, "result": {"content": [{"type": "text", "text": says}], "isError": true}});
        // the thread that hangs may hold the output, with nothing in it
        #[cfg(unix)]
        {
            use std::os::{fd::FromRawFd, unix::process::CommandExt};
            // SAFETY: the output of the program, open as long as it runs, and not closed here
            let mut out = std::mem::ManuallyDrop::new(unsafe { std::fs::File::from_raw_fd(1) });
            let _ = writeln!(out, "{answer}");
            let rest = said.lock().map(|s| String::from_utf8_lossy(s.buffer()).into_owned()).unwrap_or_default();
            let me = if cfg!(target_os = "linux") { "/proc/self/exe".into() } else { std::env::current_exe().unwrap_or_default() };
            let e = std::process::Command::new(me).args(std::env::args_os().skip(1)).env(REST, rest).exec();
            eprintln!("mk mcp: {e}");
        }
        #[cfg(not(unix))]
        println!("{answer}");
        std::process::exit(1);
    });
    let lines = std::iter::from_fn(|| {
        let mut line = String::new();
        match said.lock().expect("one thread reads").read_line(&mut line) {
            Ok(0) => None,
            Ok(_) => Some(Ok(line)),
            Err(e) => Some(Err(e)),
        }
    });
    answers(lines, std::io::stdout(), &|id| *ASKED.lock().expect("one thread asks") = id)
}
/// Serves until the other side closes.
pub fn serve(from: impl BufRead, to: impl Write) -> Result<()> {
    answers(from.lines(), to, &|_| ())
}
fn answers(from: impl Iterator<Item = std::io::Result<String>>, mut to: impl Write, asked: &dyn Fn(Json)) -> Result<()> {
    let mut s = Server::default();
    for line in from {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let answer = match serde_json::from_str(&line) {
            Ok(m) => {
                let m: Json = m;
                asked(m["id"].clone());
                s.answer(&m)
            }
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        if let Some(a) = answer {
            writeln!(to, "{a}")?;
            to.flush()?;
        }
    }
    Ok(())
}

fn base64(b: &[u8]) -> String {
    const SIGNS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let v = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            out.push(if k <= c.len() { SIGNS[(v >> (18 - 6 * k)) as usize & 63] as char } else { '=' });
        }
    }
    out
}
