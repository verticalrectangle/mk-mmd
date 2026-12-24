//! The site's server (docs/design.md: The site): HTTP over `std::net`, on this machine only.
//!
//! One server per user (per MK_CACHE) serves every page `mk site` and `mk review open` ask for. It listens on 127.0.0.1 at a
//! free port and every URL starts with a random token (`/<token>/...`), so no other web page can read or write through it; a
//! request must name the server itself in its Host header (no DNS rebinding). Files come only from the folders pages were
//! opened for (a review's folder, a project's root) and mk's site cache; the page's own files are in the program. The registry
//! (`<cache>/site/server.json`: pid, port, token) lets the next command find the running server; it stops after three hours
//! without a request (an open page pings every 30 s).

use std::collections::BTreeSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, ErrorKind, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, bail};
use mk_base::config::{self, resolve};
use mk_base::pyjson::{self, Style};
use serde_json::{Value, json};

use super::api::{self, State};
use super::web;
use crate::common::{VERSION, ending, http_date, local_time, make_dir, read_json, stem, tail, unquote, write};

const IDLE: Duration = Duration::from_secs(3 * 3600);
const MAX_BODY: usize = 64 << 20;
/// Bytes a request's first line and headers may take.
const MAX_HEAD: u64 = 64 << 10;

/// What a request ends with when it cannot be answered: the status, and what the page shows.
#[derive(Debug)]
pub struct HttpError(pub u16, pub String);

pub type Answer<T = Value> = Result<T, HttpError>;

impl From<anyhow::Error> for HttpError {
    fn from(e: anyhow::Error) -> HttpError {
        HttpError(500, format!("{e:#}"))
    }
}

/// An error with a status, as `Err`.
pub fn refuse<T>(status: u16, said: impl std::fmt::Display) -> Answer<T> {
    Err(HttpError(status, said.to_string()))
}

/// The site's folder of the user's cache.
pub fn cache() -> Result<PathBuf> {
    let d = config::cache_dir()?.join("site");
    make_dir(&d)?;
    Ok(d)
}

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // what a request that failed half-way left is still whole: every change under a lock is one insertion
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What one server knows: its token, the folders it may serve, when it was last asked, what its API keeps between requests.
pub struct Site {
    token: String,
    port: u16,
    cache: PathBuf,
    roots: Mutex<BTreeSet<PathBuf>>,
    last: Mutex<Instant>,
    stopping: AtomicBool,
    pub state: State,
}

/// A token no page can guess.
fn token() -> Result<String> {
    let mut b = [0u8; 18];
    File::open("/dev/urandom")?.read_exact(&mut b)?;
    Ok(crate::common::base64(&b).replace('+', "-").replace('/', "_"))
}

impl Site {
    pub fn allow(&self, folder: &Path) {
        lock(&self.roots).insert(resolve(folder));
    }

    pub fn cache(&self) -> &Path {
        &self.cache
    }

    /// `path` resolved, when it is a file in an allowed folder or the site cache.
    pub fn allowed(&self, path: &str) -> Answer<PathBuf> {
        if path.is_empty() {
            return refuse(400, "no path");
        }
        let p = resolve(path);
        if !lock(&self.roots).iter().any(|r| p.starts_with(r)) {
            return refuse(403, format_args!("{} is outside the folders this site serves", p.display()));
        }
        if !p.is_file() {
            return refuse(404, format_args!("no file {}", p.display()));
        }
        Ok(p)
    }

    /// Ends the server once the requests under way are answered.
    fn stop(&self) {
        self.stopping.store(true, Ordering::Release);
        // the listener is waiting for a caller
        drop(TcpStream::connect(("127.0.0.1", self.port)));
    }
}

// ----------------------------------------------------------------------------------------------------- a request
/// A request's method, target, the headers the server heeds and its body.
struct Request {
    method: String,
    target: String,
    host: String,
    range: String,
    since: String,
    close: bool,
    /// The body's length, and whether the caller waits to be told to send it.
    length: usize,
    expects: bool,
}

/// What a URL asks for after its path: `?a=1&b=2`, of two of one name the last.
pub struct Query(Vec<(String, String)>);

impl Query {
    fn of(said: &str) -> Query {
        let pairs = said.split('&').filter(|p| !p.is_empty()).map(|p| p.split_once('=').unwrap_or((p, "")));
        Query(pairs.map(|(k, v)| (unquote(k, true), unquote(v, true))).collect())
    }

    /// Empty when it is not there.
    pub fn get(&self, key: &str) -> &str {
        self.0.iter().rev().find(|p| p.0 == key).map_or("", |p| &p.1)
    }
}

/// The next request of a connection; `None` when the caller is done.
fn read_request(from: &mut BufReader<TcpStream>) -> std::io::Result<Option<Request>> {
    let mut head = from.by_ref().take(MAX_HEAD);
    let mut line = String::new();
    // an empty line may stand before a request
    while line.trim().is_empty() {
        line.clear();
        if head.read_line(&mut line)? == 0 {
            return Ok(None);
        }
    }
    let mut words = line.split_whitespace();
    let (Some(method), Some(target), Some(version)) = (words.next(), words.next(), words.next()) else {
        return Err(ErrorKind::InvalidData.into());
    };
    let mut r = Request {
        method: method.to_owned(),
        target: target.to_owned(),
        host: String::new(),
        range: String::new(),
        since: String::new(),
        close: version != "HTTP/1.1",
        length: 0,
        expects: false,
    };
    loop {
        line.clear();
        if head.read_line(&mut line)? == 0 {
            return Err(ErrorKind::UnexpectedEof.into());
        }
        let Some((key, value)) = line.trim_end().split_once(':') else {
            if line.trim_end().is_empty() {
                return Ok(Some(r));
            }
            return Err(ErrorKind::InvalidData.into());
        };
        let value = value.trim();
        match key.to_ascii_lowercase().as_str() {
            "host" => r.host = value.to_owned(),
            "range" => r.range = value.to_owned(),
            "if-modified-since" => r.since = value.to_owned(),
            "connection" => r.close |= value.eq_ignore_ascii_case("close"),
            "content-length" => r.length = value.parse().map_err(|_| ErrorKind::InvalidData)?,
            "expect" => r.expects = value.eq_ignore_ascii_case("100-continue"),
            _ => {}
        }
    }
}

/// What a request is answered with.
enum Reply {
    Json(u16, Value),
    /// One of the page's own files.
    Page(&'static str, &'static [u8]),
    File(PathBuf),
}

/// A file's kind, as its ending says.
fn mime(file: &Path) -> &'static str {
    match ending(file).as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "glb" | "vrm" => "model/gltf-binary",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "svg" => "image/svg+xml",
        "bmp" => "image/bmp",
        "flac" => "audio/flac",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "ogg" => "audio/ogg",
        "mp4" => "video/mp4",
        "webm" => "video/webm",
        "txt" | "toml" => "text/plain",
        "md" => "text/markdown",
        "pdf" => "application/pdf",
        _ => "application/octet-stream",
    }
}

/// The whole of a text compared, however early two differ.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

fn answer(site: &Site, r: &Request, body: &[u8]) -> Answer<Reply> {
    if r.host != format!("127.0.0.1:{}", site.port) && r.host != format!("localhost:{}", site.port) {
        return refuse(403, "this server answers to 127.0.0.1 only");
    }
    let target = r.target.split('#').next().unwrap_or_default();
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let (token, rest) = path.strip_prefix('/').unwrap_or(path).split_once('/').unwrap_or((path.trim_matches('/'), ""));
    if !same(token, &site.token) {
        return refuse(404, "not found");
    }
    let (rest, query) = (unquote(rest, false), Query::of(query));
    let method = if r.method == "HEAD" { "GET" } else { &r.method };
    if method == "GET" {
        if rest.is_empty() || rest == "index.html" {
            return Ok(Reply::Page("index.html", web::file("index.html").unwrap_or_default()));
        }
        if let Some(name) = rest.strip_prefix("app/") {
            return match web::FILES.iter().find(|f| f.0 == name) {
                Some(f) => Ok(Reply::Page(f.0, f.1)),
                None => refuse(404, format_args!("no app/{name}")),
            };
        }
        if rest == "file" {
            return site.allowed(query.get("path")).map(Reply::File);
        }
    }
    let Some(name) = rest.strip_prefix("api/") else { return refuse(404, format_args!("no {rest}")) };
    let body = match body {
        [] => Value::Null,
        b => pyjson::loads(b).or_else(|e| refuse(400, format_args!("not JSON: {e:#}")))?,
    };
    match api::route(site, method, name, &query, &body)? {
        Some(v) => Ok(Reply::Json(200, v)),
        None => refuse(404, format_args!("no {} {rest}", r.method)),
    }
}

/// The bytes a `Range` header asks for: the first and the one after the last; `None`: all of them.
fn range(said: &str, size: u64) -> Answer<Option<(u64, u64)>> {
    let Some(ask) = said.strip_prefix("bytes=").filter(|a| size > 0 && !a.contains(',')) else { return Ok(None) };
    let (a, b) = ask.split_once('-').unwrap_or((ask, ""));
    let (from, to) = match (a.trim().parse::<u64>(), b.trim().parse::<u64>()) {
        (Ok(a), Ok(b)) => (a, b.min(size - 1)),
        (Ok(a), Err(_)) => (a, size - 1),
        (Err(_), Ok(b)) => (size.saturating_sub(b), size - 1),
        _ => return Ok(None),
    };
    if from > to {
        return refuse(416, format_args!("range {said} is outside {size} bytes"));
    }
    Ok(Some((from, to + 1)))
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        206 => "Partial Content",
        304 => "Not Modified",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        413 => "Request Entity Too Large",
        416 => "Requested Range Not Satisfiable",
        422 => "Unprocessable Entity",
        _ => "Internal Server Error",
    }
}

fn send_head(to: &mut impl Write, status: u16, more: &str, close: bool) -> std::io::Result<()> {
    let close = if close { "Connection: close\r\n" } else { "" };
    write!(to, "HTTP/1.1 {status} {}\r\nServer: mk-site/{VERSION}\r\n{more}{close}\r\n", reason(status))
}

fn send_json(to: &mut impl Write, r: &Request, status: u16, v: &Value) -> Result<()> {
    let data = pyjson::dumps(v, Style::UTF8)?;
    let head = format!("Content-Type: application/json\r\nContent-Length: {}\r\nCache-Control: no-store\r\n", data.len());
    send_head(to, status, &head, r.close)?;
    if r.method != "HEAD" {
        to.write_all(data.as_bytes())?;
    }
    Ok(())
}

/// Where a file's bytes come from.
enum Bytes {
    Held(&'static [u8]),
    Disk(File),
}

/// Sends a file, or the part of it that is asked for; nothing but its head when the caller has it already.
fn send_file(to: &mut impl Write, r: &Request, kind: &str, bytes: Bytes, size: u64, changed: SystemTime) -> Answer<()> {
    let changed = http_date(changed);
    let told = |e: std::io::Error| HttpError::from(anyhow::Error::from(e));
    if r.since == changed && r.range.is_empty() {
        return send_head(to, 304, "Content-Length: 0\r\n", r.close).map_err(told);
    }
    let part = range(&r.range, size)?;
    let (from, end) = part.unwrap_or((0, size));
    let mut head = part.map(|(a, b)| format!("Content-Range: bytes {a}-{}/{size}\r\n", b - 1)).unwrap_or_default();
    head += &format!(
        "Content-Type: {kind}\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\nLast-Modified: {changed}\r\n\
         Cache-Control: no-cache\r\n",
        end - from
    );
    send_head(to, if part.is_some() { 206 } else { 200 }, &head, r.close).map_err(told)?;
    if r.method == "HEAD" {
        return Ok(());
    }
    match bytes {
        Bytes::Held(b) => to.write_all(&b[from as usize..end as usize]).map_err(told),
        Bytes::Disk(mut f) => {
            f.seek(SeekFrom::Start(from)).map_err(told)?;
            std::io::copy(&mut f.take(end - from), to).map(|_| ()).map_err(told)
        }
    }
}

/// Answers a connection's requests until its caller leaves.
fn talk(site: &Site, stream: TcpStream) -> Result<()> {
    stream.set_nodelay(true)?;
    let mut from = BufReader::new(stream.try_clone()?);
    let mut to = BufWriter::with_capacity(1 << 16, stream);
    // the page's own files are as old as the program
    let built = std::env::current_exe().and_then(|p| p.metadata()?.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
    while let Some(mut r) = read_request(&mut from)? {
        *lock(&site.last) = Instant::now();
        let mut body = Vec::new();
        let said = if r.length > MAX_BODY {
            // its body is left unread, so nothing after it can be
            r.close = true;
            refuse(413, format_args!("a body is at most {} MB", MAX_BODY >> 20))
        } else {
            if r.expects {
                to.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
                to.flush()?;
            }
            from.by_ref().take(r.length as u64).read_to_end(&mut body)?;
            answer(site, &r, &body)
        };
        let sent = match said {
            Ok(Reply::Json(status, v)) => send_json(&mut to, &r, status, &v).map_err(HttpError::from),
            Ok(Reply::Page(name, b)) => {
                send_file(&mut to, &r, mime(Path::new(name)), Bytes::Held(b), b.len() as u64, built)
            }
            Ok(Reply::File(p)) => (|| {
                let f = File::open(&p).with_context(|| p.display().to_string())?;
                let m = f.metadata().context("its size")?;
                let changed = m.modified().context("its time")?;
                send_file(&mut to, &r, mime(&p), Bytes::Disk(f), m.len(), changed)
            })(),
            Err(e) => Err(e),
        };
        if let Err(HttpError(status, why)) = sent {
            send_json(&mut to, &r, status, &json!({"error": why}))?;
        }
        to.flush()?;
        if site.state.stop.load(Ordering::Acquire) {
            site.stop();
            break;
        }
        if r.close {
            break;
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------------- the server
fn registry() -> Result<PathBuf> {
    Ok(cache()?.join("server.json"))
}

/// Serves until a page or `mk site --stop` ends it, or nobody has asked for anything in three hours.
pub fn main() -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    let port = listener.local_addr()?.port();
    let cache = cache()?;
    let site = Arc::new(Site {
        token: token()?,
        port,
        roots: Mutex::new([resolve(&cache)].into()),
        cache,
        last: Mutex::new(Instant::now()),
        stopping: AtomicBool::new(false),
        state: State::default(),
    });
    let pid = std::process::id();
    let started = local_time("%Y-%m-%dT%H:%M:%S")?;
    let rec = json!({"pid": pid, "port": port, "token": site.token, "version": VERSION, "started": started});
    write(&registry()?, pyjson::dumps(&rec, Style::PLAIN)?)?;
    let watched = site.clone();
    std::thread::spawn(move || {
        while lock(&watched.last).elapsed() <= IDLE {
            std::thread::sleep(Duration::from_secs(30));
        }
        watched.stop();
    });
    for stream in listener.incoming() {
        if site.stopping.load(Ordering::Acquire) {
            break;
        }
        let Ok(stream) = stream else { continue };
        let site = site.clone();
        // a caller that leaves in the middle of a request ends its own thread only
        std::thread::spawn(move || drop(talk(&site, stream)));
    }
    if read_json(&registry()?).is_some_and(|r| r["pid"] == pid) {
        std::fs::remove_file(registry()?)?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------- asking for one
/// Asks a server of this machine: the status and the body of its answer.
fn ask(port: u64, method: &str, target: &str, body: &str, patience: Duration) -> Result<(u16, Vec<u8>)> {
    let mut s = TcpStream::connect(("127.0.0.1", u16::try_from(port)?))?;
    s.set_read_timeout(Some(patience))?;
    write!(
        s,
        "{method} {target} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
    )?;
    let mut from = BufReader::new(s);
    let (mut line, mut length) = (String::new(), None);
    from.read_line(&mut line)?;
    let status = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).context("not an answer of HTTP")?;
    loop {
        line.clear();
        if from.read_line(&mut line)? == 0 || line.trim_end().is_empty() {
            break;
        }
        let of = line.split_once(':').filter(|(k, _)| k.eq_ignore_ascii_case("content-length"));
        length = of.and_then(|(_, v)| v.trim().parse::<u64>().ok()).or(length);
    }
    let mut out = Vec::new();
    from.take(length.unwrap_or(u64::MAX)).read_to_end(&mut out)?;
    Ok((status, out))
}

/// A running server.
pub struct Running {
    port: u64,
    token: String,
}

impl Running {
    /// Its address: `http://127.0.0.1:PORT/TOKEN/`.
    pub fn base(&self) -> String {
        format!("http://127.0.0.1:{}/{}/", self.port, self.token)
    }

    /// Asks its API with a JSON body.
    pub fn post(&self, name: &str, body: &Value, patience: Duration) -> Result<(u16, Value)> {
        let body = pyjson::dumps(body, Style::PLAIN)?;
        let (status, said) = ask(self.port, "POST", &format!("/{}/api/{name}", self.token), &body, patience)?;
        Ok((status, pyjson::loads(&said)?))
    }
}

/// The server the registry names, when it answers.
pub fn running() -> Option<Running> {
    let rec = read_json(&registry().ok()?)?;
    let r = Running { port: rec["port"].as_u64()?, token: rec["token"].as_str()?.to_owned() };
    let (_, said) = ask(r.port, "GET", &format!("/{}/api/ping", r.token), "", Duration::from_secs(1)).ok()?;
    pyjson::loads(&said).is_ok_and(|v| v["ok"] == true).then_some(r)
}

/// The running server, starting one (on its own, logging to `<cache>/site/server.log`) when none runs.
pub fn ensure() -> Result<Running> {
    use std::os::unix::process::CommandExt;
    let cache = cache()?;
    // of two commands that find none, one starts it and the other finds that one
    let turn = File::create(cache.join("start.lock"))?;
    turn.lock()?;
    if let Some(r) = running() {
        return Ok(r);
    }
    let at = cache.join("server.log");
    let log = File::options().create(true).append(true).open(&at)?;
    let exe = std::env::current_exe()?;
    let mut c = Command::new(&exe);
    c.args(["site", "--serve"]).stdin(Stdio::null()).stdout(log.try_clone()?).stderr(log);
    c.current_dir(config::expand("~")).process_group(0);
    let mut child = c.spawn().with_context(|| stem(&exe))?;
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(20) {
        if let Some(r) = running() {
            return Ok(r);
        }
        if child.try_wait()?.is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let said = String::from_utf8_lossy(&std::fs::read(&at)?).into_owned();
    bail!("the site server did not start: {}", tail(&said, 1500))
}

/// Stops the running server; whether one was running.
pub fn stop() -> bool {
    running().is_some_and(|r| {
        // it may be gone before its answer is read
        drop(r.post("stop", &json!({}), Duration::from_secs(2)));
        true
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A page seeks in a song and a video by ranges: a wrong one plays silence or the wrong place.
    #[test]
    fn ranges() {
        let of = |s: &str| range(s, 100).unwrap();
        assert_eq!(of("bytes=10-19"), Some((10, 20)));
        assert_eq!(of("bytes=90-"), Some((90, 100)));
        assert_eq!(of("bytes=-5"), Some((95, 100)));
        assert_eq!(of("bytes=10-900"), Some((10, 100)));
        assert_eq!(of(""), None);
        assert_eq!(range("bytes=100-", 100).unwrap_err().0, 416);
    }

    #[test]
    fn queries() {
        let q = Query::of("path=%2Fa%20b+c&x=&path=/d%E3%81%82");
        assert_eq!((q.get("path"), q.get("x"), q.get("y")), ("/dあ", "", ""));
    }
}
