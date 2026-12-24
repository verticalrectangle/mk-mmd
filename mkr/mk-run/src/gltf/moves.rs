//! One animation of a glTF file as the prop's own keys, from a second of the film on.

use super::file::{File, at, items};
use super::{Axes, Left, Nodes, name_of};
use anyhow::{Context, Result, bail, ensure};
use glam::{DQuat, DVec3};
use mk_base::pyjson::Repr;
use mk_kit::Kit;
use mk_kit::kit::{Interp, Obj};
use serde_json::Value;
use std::collections::HashMap;

/// Two turns further apart than this (a half angle's cosine: 10 degrees) are keyed on every frame between: linear keys of
/// a quaternion do not turn evenly.
const FAR: f64 = 0.996;

/// What is keyed.
pub struct Of<'a> {
    pub nodes: &'a Nodes,
    pub objects: &'a HashMap<usize, Obj>,
    pub axes: Axes,
    /// The move of the prop's origin: the topmost nodes carry it.
    pub shift: DVec3,
    /// The animation by its name; the first of the file when none is named.
    pub clip: Option<&'a Value>,
    /// The second of the film it starts at.
    pub start: f64,
}

/// A track's values between its keys.
#[derive(Clone, Copy, PartialEq)]
enum Between {
    Step,
    Linear,
    Cubic,
}

/// A track: rows of `N` numbers over seconds; three rows a key (in, value, out) of a cubic one.
struct Track<const N: usize> {
    t: Vec<f64>,
    v: Vec<[f64; N]>,
    between: Between,
}

impl<const N: usize> Track<N> {
    fn read(f: &File, sampler: &Value) -> Result<Track<N>> {
        let v = f.rows::<N>(at(&sampler["output"]).context("a sampler without values")?)?;
        Track::of(f, sampler, v)
    }

    /// The values `v` over the sampler's times.
    fn of(f: &File, sampler: &Value, v: Vec<[f64; N]>) -> Result<Track<N>> {
        let t: Vec<f64> = f.rows::<1>(at(&sampler["input"]).context("a sampler without times")?)?.into_iter().map(|[t]| t).collect();
        let between = match sampler["interpolation"].as_str() {
            Some("STEP") => Between::Step,
            Some("CUBICSPLINE") => Between::Cubic,
            _ => Between::Linear,
        };
        ensure!(v.len() == t.len() * if between == Between::Cubic { 3 } else { 1 }, "a sampler with other values than times");
        ensure!(t.windows(2).all(|w| w[0] <= w[1]), "a sampler whose times do not rise");
        Ok(Track { t, v, between })
    }

    /// The value at key `i`.
    fn key(&self, i: usize) -> [f64; N] {
        if self.between == Between::Cubic { self.v[3 * i + 1] } else { self.v[i] }
    }

    /// A cubic track between keys `i` and `i + 1`, `u` of the way.
    fn cubic(&self, i: usize, u: f64) -> [f64; N] {
        let dt = self.t[i + 1] - self.t[i];
        let (a, b, out, into) = (self.v[3 * i + 1], self.v[3 * i + 4], self.v[3 * i + 2], self.v[3 * i + 3]);
        let (u2, u3) = (u * u, u * u * u);
        std::array::from_fn(|k| {
            (2.0 * u3 - 3.0 * u2 + 1.0) * a[k] + (u3 - 2.0 * u2 + u) * dt * out[k] + (3.0 * u2 - 2.0 * u3) * b[k] + (u3 - u2) * dt * into[k]
        })
    }

    /// Its keys as (frame, value), `frame` that of a second; more of them where a straight line would not do.
    fn keys(&self, rate: f64, far: impl Fn([f64; N], [f64; N]) -> bool, between: impl Fn([f64; N], [f64; N], f64) -> [f64; N]) -> (Vec<f64>, Vec<[f64; N]>) {
        let (mut frames, mut rows) = (Vec::new(), Vec::new());
        let mut put = |t: f64, v| {
            frames.push(t * rate);
            rows.push(v);
        };
        for i in 0..self.t.len() {
            put(self.t[i], self.key(i));
            let Some(&next) = self.t.get(i + 1) else { break };
            let dense = match self.between {
                Between::Step => false,
                Between::Linear => far(self.key(i), self.key(i + 1)),
                Between::Cubic => true,
            };
            if dense {
                let n = ((next - self.t[i]) * rate).ceil() as usize;
                for k in 1..n {
                    let u = k as f64 / n as f64;
                    let v = if self.between == Between::Cubic { self.cubic(i, u) } else { between(self.key(i), self.key(i + 1), u) };
                    put(self.t[i] + (next - self.t[i]) * u, v);
                }
            }
        }
        (frames, rows)
    }

    fn interp(&self) -> Interp {
        if self.between == Between::Step { Interp::Constant } else { Interp::Linear }
    }
}

/// Rows without a middle of their own: a straight line will do.
fn straight<const N: usize>(a: [f64; N], b: [f64; N], u: f64) -> [f64; N] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * u)
}

/// Keys the animation asked for, and names those that are left.
pub fn key(kit: &mut Kit, f: &File, of: &Of, left: &mut Left) -> Result<()> {
    let all: Vec<String> = items(&f.doc["animations"]).enumerate().map(|(i, a)| name_of(a, "animation", i)).collect();
    let i = match of.clip {
        None => 0,
        // none of them
        Some(Value::Bool(false)) => usize::MAX,
        Some(v) => match all.iter().position(|n| Some(n.as_str()) == v.as_str()) {
            Some(i) => i,
            None => bail!("the card's animation = {}: the file has {}", v.repr(), if all.is_empty() { "none".into() } else { all.repr() }),
        },
    };
    all.iter().enumerate().filter(|(k, _)| *k != i).for_each(|(_, n)| left.say(format!("the animation {}", n.repr())));
    let clip = &f.doc["animations"][i];
    let (rate, zero) = (kit.clock.rate(), kit.clock.zero() + of.start * kit.clock.rate());
    let moved = |frames: Vec<f64>| frames.into_iter().map(|t| zero + t).collect::<Vec<f64>>();
    for c in items(&clip["channels"]) {
        let (sampler, path) = (&clip["samplers"][at(&c["sampler"]).unwrap_or(usize::MAX)], c["target"]["path"].as_str().unwrap_or("?"));
        let Some((node, o)) = at(&c["target"]["node"]).and_then(|n| Some((n, *of.objects.get(&n)?))) else {
            left.say(format!("the animation {}: its {path} of something that is not shown", all[i].repr()));
            continue;
        };
        let n = &of.nodes.all[node];
        let called = || name_of(&f.doc["nodes"][node], "node", node);
        if matches!(n.mesh, Some((_, Some(_)))) && path != "weights" {
            continue; // a skinned mesh stands where its bones do
        }
        let doing = || format!("the animation {}, the {path} of node {}", all[i].repr(), called().repr());
        match path {
            "translation" | "scale" => {
                let t = Track::<3>::read(f, sampler).with_context(doing)?;
                let (frames, rows) = t.keys(rate, |_, _| false, straight);
                let place = |v| if path == "scale" { of.axes.size(v) } else { of.axes.place(v) + if n.parent.is_none() { of.shift } else { DVec3::ZERO } };
                let rows: Vec<[f64; 3]> = rows.into_iter().map(|v| place(v).to_array()).collect();
                kit.key_vec(o, if path == "scale" { "scale" } else { "location" }, &moved(frames), &rows, t.interp());
            }
            "rotation" => {
                let t = Track::<4>::read(f, sampler).with_context(doing)?;
                let q = |v| DQuat::from_array(v).normalize();
                let (frames, rows) = t.keys(rate, |a, b| q(a).dot(q(b)).abs() < FAR, |a, b, u| q(a).slerp(q(b), u).to_array());
                let mut last = n.stand.rot;
                let rows: Vec<[f64; 4]> = rows.into_iter().map(|v| {
                    let r = of.axes.turn(v);
                    // the nearer of the two that turn alike
                    last = if r.dot(last) < 0.0 { -r } else { r };
                    [last.w, last.x, last.y, last.z]
                }).collect();
                kit.key_vec(o, "rotation_quaternion", &moved(frames), &rows, t.interp());
            }
            "weights" => weights(kit, f, sampler, o, &called(), rate, &moved, left).with_context(doing)?,
            _ => left.say(doing()),
        }
    }
    Ok(())
}

/// The weights of a mesh's morphs, all of them on every key.
#[expect(clippy::too_many_arguments, reason = "what the whole animation shares")]
fn weights(kit: &mut Kit, f: &File, sampler: &Value, o: Obj, node: &str, rate: f64, moved: &impl Fn(Vec<f64>) -> Vec<f64>, left: &mut Left) -> Result<()> {
    let Some(keys) = kit.keys_of(o) else {
        left.say(format!("node {}: keyed morphs its mesh does not have", node.repr()));
        return Ok(());
    };
    let names: Vec<String> = kit.sc[keys].blocks.iter().skip(1).map(|b| b.name.clone()).collect();
    let all = f.rows::<1>(at(&sampler["output"]).context("a sampler without values")?)?;
    for (k, name) in names.iter().enumerate() {
        let t = Track::<1>::of(f, sampler, all.chunks_exact(names.len()).map(|r| r[k]).collect())?;
        let (frames, v) = t.keys(rate, |_, _| false, straight);
        let v: Vec<f64> = v.into_iter().map(|[v]| v).collect();
        kit.set_fcurve(keys, &format!("key_blocks[\"{name}\"].value"), 0, &moved(frames), &v, t.interp());
    }
    Ok(())
}
