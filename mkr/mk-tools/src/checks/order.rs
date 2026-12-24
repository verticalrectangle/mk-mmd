//! `order_flips`: the order a cut-out look lays its pieces in.
//!
//! A look cut out of paper lays its pieces far to near by each piece's median depth less its `nearer`: two pieces within
//! millimetres of each other are a coin toss on every step, and a piece laid after another grows over it. The renderer
//! keeps the order it laid each finished picture's pieces in beside the frames (`order.json`); this reads it.

use std::collections::{BTreeMap, HashMap, HashSet};

use anyhow::{Result, anyhow, bail};
use mk_base::np::py_round;
use mk_base::pyjson::{Repr, g};
use serde_json::{Value, json};

use super::context::{Context, Table, list, number, round, runs, text};
use super::need::Need;
use super::{Compute, Run};
use crate::common::{matches, read_json};

const ORDER: &str = "order.json";
/// The pieces' pixels are counted in the passes, at twice the frame's size.
const SCALE: f64 = 2.0;

/// A piece's name in reports: its materials, of a group of many the first two and how many more.
fn label(m: &[String]) -> String {
    if m.len() <= 3 { m.join("+") } else { format!("{}+{} more", m[..2].join("+"), m.len() - 2) }
}

fn is_pair(pairs: &[[String; 2]], a: &[String], b: &[String]) -> bool {
    let hit = |p: &str, m: &[String]| m.iter().any(|m| matches(m, p)) || matches(&m.join("+"), p);
    pairs.iter().any(|[p, q]| (hit(p, a) && hit(q, b)) || (hit(p, b) && hit(q, a)))
}

/// A piece on a frame: its place in the order, its key (m), its box in frame pixels.
#[derive(Clone, Copy)]
struct Piece {
    rank: usize,
    key: f64,
    b: [f64; 4],
}

/// Two pieces on the frames one lies on the other.
struct Pair {
    a: usize,
    b: usize,
    /// (index of the frame, a laid before b, a's key less b's in mm).
    on: Vec<(usize, bool, f64)>,
}

/// The pieces of a series of frames and every pair of them one of which lies on the other somewhere.
fn pairs_of(doc: &Value, recs: &[(i64, &Value)], min_px: f64, cover: f64) -> Result<(Vec<Vec<String>>, Vec<Pair>)> {
    let mut names: Vec<Vec<String>> = Vec::new();
    let mut ids: HashMap<String, usize> = HashMap::new();
    let mut frames: Vec<HashMap<usize, Piece>> = Vec::with_capacity(recs.len());
    for (f, r) in recs {
        let key = r["pieces"].as_str().unwrap_or("");
        let groups = doc["pieces"].get(key).ok_or_else(|| {
            anyhow!("order_flips: frame {f}: its pieces' table {} is not in the order file", key.repr())
        })?;
        let mut row = HashMap::new();
        for (rank, p) in r["order"].as_array().into_iter().flatten().enumerate() {
            let n = |i: usize| p[i].as_f64().unwrap_or(0.0);
            let Some(b) = p[4].as_array().filter(|_| n(3) >= min_px * SCALE * SCALE) else { continue };
            let group = p[0].to_string();
            let mats: Vec<String> = groups[group.as_str()].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
            let mats = if mats.is_empty() { vec![format!("group {group}")] } else { mats };
            let id = *ids.entry(mats.join("\n")).or_insert_with(|| {
                names.push(mats);
                names.len() - 1
            });
            let b = std::array::from_fn(|i| b.get(i).and_then(Value::as_f64).unwrap_or(0.0));
            row.insert(id, Piece { rank, key: n(1) - n(2), b });
        }
        frames.push(row);
    }
    let area = |b: &[f64; 4]| (b[2] - b[0] + 1.0) * (b[3] - b[1] + 1.0);
    let mut out = Vec::new();
    for a in 0..names.len() {
        for b in a + 1..names.len() {
            let on: Vec<(usize, bool, f64)> = frames.iter().enumerate().filter_map(|(i, row)| {
                let (p, q) = (row.get(&a)?, row.get(&b)?);
                let w = p.b[2].min(q.b[2]) - p.b[0].max(q.b[0]) + 1.0;
                let h = p.b[3].min(q.b[3]) - p.b[1].max(q.b[1]) + 1.0;
                let over = w > 0.0 && h > 0.0 && w * h >= cover * area(&p.b).min(area(&q.b));
                over.then_some((i, p.rank < q.rank, (p.key - q.key) * 1000.0))
            }).collect();
            if !on.is_empty() {
                out.push(Pair { a, b, on });
            }
        }
    }
    Ok((names, out))
}

fn span<'v>(v: impl Iterator<Item = &'v (usize, bool, f64)>) -> [f64; 2] {
    let (lo, hi) = v.fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), x| (a.min(x.2), b.max(x.2)));
    [py_round(lo, 2), py_round(hi, 2)]
}

pub fn order_flips<'a>(args: &'a Table, ctx: &'a Context<'a>, _: &mut Need) -> Result<Compute<'a>> {
    let p = ctx.need("order_flips: needs a project (the rendered frames' order file)")?;
    let out = text(args, "output").or(p.outputs.first().map(|o| o.name.as_str()));
    let Some(out) = out else { bail!("order_flips: the project has no [[output]]") };
    let dir = p.root.join("renders").join(text(args, "preset").unwrap_or("final")).join(out);
    let pairs = |key: &str| -> Result<Vec<[String; 2]>> {
        let v = args.get(key).and_then(Value::as_array);
        v.into_iter().flatten().map(|p| super::context::words(Some(p)).try_into()).collect::<std::result::Result<_, _>>()
            .map_err(|_| anyhow!("order_flips: {key} = {}: pairs of patterns [[a, b], ...]", args.get(key).repr()))
    };
    let (only, ignore) = (pairs("pairs")?, pairs("ignore")?);
    Ok(Box::new(move |run: &mut Run| {
        let doc = read_json(&dir.join(ORDER)).unwrap_or_default();
        let files = doc["files"].as_object().filter(|f| !f.is_empty()).ok_or_else(|| {
            anyhow!("order_flips: {} has no {ORDER}: render the frames (mk render) to have it kept", dir.display())
        })?;
        let shots = list(args, "shots");
        let asked: HashSet<i64> = run.frames.iter().copied().collect();
        let mut series: BTreeMap<(String, String), Vec<(i64, &Value)>> = BTreeMap::new();
        for (path, r) in files {
            let (f, shot) = (r["frame"].as_i64().unwrap_or(-1), r["shot"].as_str().unwrap_or(""));
            if asked.contains(&f) && (shots.is_empty() || shots.iter().any(|s| s == shot)) {
                let layer = path.rsplit_once('/').map_or("frame", |p| p.0);
                series.entry((layer.to_owned(), shot.to_owned())).or_default().push((f, r));
            }
        }
        if series.is_empty() {
            let of = if shots.is_empty() { "the frames asked".into() } else { mk_base::pyjson::sorted(&shots) };
            bail!("order_flips: no frame of {of} has its pieces' order in {}", dir.join(ORDER).display());
        }
        series.values_mut().for_each(|v| v.sort_by_key(|r| r.0));
        let mut series: Vec<_> = series.into_iter().collect();
        series.sort_by_key(|s| s.1[0].0);
        let (margin, toss) = (number(args, "margin_mm", 2.0)?, number(args, "toss_mm", 5.0)?);
        let (min_px, cover) = (number(args, "min_px", 40.0)?, number(args, "cover", 0.5)?);
        let judged = |a: &[String], b: &[String]| (only.is_empty() || is_pair(&only, a, b)) && !is_pair(&ignore, a, b);
        // Each with what orders it.
        let mut flips: Vec<((i64, f64), Value)> = Vec::new();
        let mut risks: Vec<(f64, Value)> = Vec::new();
        let mut by_shot = Table::new();
        for ((layer, shot), recs) in &series {
            let (names, pairs) = pairs_of(&doc, recs, min_px, cover)?;
            let place = if layer == "frame" { shot.clone() } else { format!("{shot} ({layer})") };
            let frame = |i: usize| recs[i].0;
            let (mut n_flips, mut crossings, mut at_risk) = (0, 0, 0);
            for p in &pairs {
                let (under, over): (Vec<_>, Vec<_>) = p.on.iter().partition(|o| o.1);
                if under.is_empty() || over.is_empty() || !judged(&names[p.a], &names[p.b]) {
                    continue;
                }
                let (a, b) = (label(&names[p.a]), label(&names[p.b]));
                let changes = p.on.windows(2).filter(|w| w[0].1 != w[1].1).count();
                let most = |v: &[&(usize, bool, f64)]| v.iter().map(|o| o.2.abs()).fold(0.0, f64::max);
                let worst = most(&under).min(most(&over));
                if worst > toss {
                    crossings += 1;
                    continue;
                }
                let minor = if under.len() <= over.len() { &under } else { &over };
                let (u, o) = (span(under.iter().copied()), span(over.iter().copied()));
                let of = |v: &[&(usize, bool, f64)]| runs(v.iter().map(|o| frame(o.0)));
                flips.push(((-(changes as i64), worst), json!({
                    "shot": shot, "layer": layer, "a": a, "b": b, "changes": changes, "a_under_b": of(&under), "a_over_b": of(&over),
                    "gap_mm": {"a_under_b": u, "a_over_b": o}, "at_frame": frame(minor[0].0),
                    "line": format!(
                        "{place}: {a} | {b}: under on {} (gap {:+.2}..{:+.2} mm), over on {} ({:+.2}..{:+.2} mm), {changes} changes",
                        of(&under), u[0], u[1], of(&over), o[0], o[1]
                    ),
                })));
                n_flips += 1;
            }
            for p in &pairs {
                let side = p.on[0].1;
                let close: Vec<i64> = p.on.iter().filter(|o| o.2.abs() < margin).map(|o| frame(o.0)).collect();
                if close.is_empty() || p.on.iter().any(|o| o.1 != side) || !judged(&names[p.a], &names[p.b]) {
                    continue;
                }
                let least = p.on.iter().min_by(|x, y| x.2.abs().total_cmp(&y.2.abs())).expect("a pair lies on some frame");
                let (a, b, side) = (label(&names[p.a]), label(&names[p.b]), if side { "under" } else { "over" });
                let (gap, close) = (least.2.abs(), runs(close));
                risks.push((gap, json!({
                    "shot": shot, "layer": layer, "a": a, "b": b, "side": side, "min_gap_mm": round(gap, 3), "frames": close,
                    "at_frame": frame(least.0),
                    "line": format!("{place}: {a} {side} {b} always, by {gap:.2} mm at least (under {} mm on {close})", g(margin)),
                })));
                at_risk += 1;
            }
            by_shot.insert(place, json!({"frames": recs.len(), "flips": n_flips, "crossings": crossings, "at_risk": at_risk}));
        }
        flips.sort_by(|a, b| a.0.0.cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1)));
        risks.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = number(args, "worst", 20.0)? as usize;
        let (count, count_risks) = (flips.len(), risks.len());
        let flips: Vec<Value> = flips.into_iter().take(n).map(|f| f.1).collect();
        let risks: Vec<Value> = risks.into_iter().take(n).map(|r| r.1).collect();
        let lines: Vec<&Value> = flips.iter().chain(&risks).map(|r| &r["line"]).collect();
        let at = flips.first().or(risks.first()).map(|r| r["at_frame"].clone());
        let mut d = Table::new();
        d.insert("by_shot".into(), Value::Object(by_shot));
        d.insert("flips".into(), json!(flips));
        d.insert("at_risk".into(), json!(risks));
        d.insert("at_risk_pairs".into(), json!(count_risks));
        d.insert("lines".into(), json!(lines));
        if let Some(at) = at {
            d.insert("at_frame".into(), at);
        }
        Ok((count as f64, d))
    }))
}

#[cfg(test)]
mod tests {
    use mk_base::project::Project;
    use serde_json::json;

    use super::*;

    /// How many pairs flip on thirty frames of a neck at 2 m and strings as far before it as they lie behind it on
    /// frames 11 to 15, `behind` metres away.
    fn flips(behind: f64, args: Value) -> (f64, Table) {
        let dir = std::env::temp_dir().join(format!("mk_order_{}_{behind}", std::process::id()));
        std::fs::create_dir_all(dir.join("renders/final/o")).unwrap();
        let clip = "[project]\nname = 't'\nfps = 30\nframe0 = 1\nduration = 1.0\n[[output]]\nname = 'o'\nsize = [200, 100]\n";
        std::fs::write(dir.join("mk.toml"), clip).unwrap();
        let neck = json!([1, 2.0, 0.0, 40000, [10, 10, 90, 60]]);
        let strings = |d: f64| json!([2, d, 0.0, 6000, [12, 20, 88, 40]]);
        let files: Table = (1..=30).map(|f| {
            let order = if (11..=15).contains(&f) { json!([strings(behind), neck]) } else { json!([neck, strings(4.0 - behind)]) };
            (format!("{f:05}.png"), json!({"frame": f, "shot": "s", "pieces": "k", "order": order}))
        }).collect();
        let kept = json!({"pieces": {"k": {"1": ["neck"], "2": ["strings"]}}, "files": files});
        std::fs::write(dir.join("renders/final/o").join(ORDER), kept.to_string()).unwrap();

        let project = Project::load(&dir).unwrap();
        let ctx = Context::new(Some(&project));
        let args = args.as_object().unwrap();
        let frames: Vec<i64> = (1..=30).collect();
        let mut run = Run { data: None, frames: &frames, rows: &[], scene: None, rays: &mut Default::default() };
        let said = order_flips(args, &ctx, &mut Need::default()).unwrap()(&mut run).unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        said
    }

    /// Half a millimetre behind for five frames is a coin toss; two centimetres are a move somebody made.
    #[test]
    fn two_pieces_whose_depths_cross_by_a_hair_flip() {
        let (n, said) = flips(2.0005, json!({}));
        assert_eq!((n, &said["flips"][0]["changes"], &said["at_frame"]), (1.0, &2.into(), &11.into()), "{said:?}");
        assert_eq!(flips(2.0006, json!({"ignore": [["*strings*", "neck"]]})).0, 0.0);
        let (n, said) = flips(2.02, json!({}));
        assert_eq!((n, &said["by_shot"]["s"]["crossings"]), (0.0, &1.into()), "{said:?}");
    }
}
