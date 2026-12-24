//! The air of a strands solve (strands: `Wind`): a steady or keyed wind, the share of a carrier's
//! motion the air does not follow, slow gusts, and a smooth divergence-free turbulence drifting with the mean flow.
//! Grade B; the random draws are numpy's.

use anyhow::{Result, bail, ensure};
use mk_base::{np, pyjson, rng::Rng};
use serde_json::{Map, Value};

use crate::geom::{V3, add, dot, norm, scale, sub};

const KEYS: [&str; 8] = ["direction", "speed", "exposure", "gust", "gust_period", "turbulence", "scale", "seed"];
pub const MODES: usize = 16;
const GUST_AMP: V3 = [0.6, 0.25, 0.15];
const GUST_PERIOD: V3 = [1.0, 0.6, 1.7];
const TAU: f64 = 2.0 * std::f64::consts::PI;

/// Keys over time: the times, and per component the values.
struct Keys<const N: usize> {
    t: Vec<f64>,
    v: [Vec<f64>; N],
}

impl<const N: usize> Keys<N> {
    fn at(&self, t: f64) -> [f64; N] {
        std::array::from_fn(|c| np::interp1(t, &self.t, &self.v[c]))
    }

    /// The keys `[[t, v...], ...]` sorted by time; None for a value that holds.
    fn read(v: &Value, what: &str) -> Result<Option<Self>> {
        let Some(rows) = v.as_array() else { return Ok(None) };
        if N > 1 && rows.first().is_some_and(|r| !r.is_array()) {
            return Ok(None);
        }
        let read = || -> Option<Vec<Vec<f64>>> {
            rows.iter()
                .map(|r| {
                    let r: Vec<f64> = r.as_array()?.iter().map(Value::as_f64).collect::<Option<_>>()?;
                    (r.len() == N + 1 && r.iter().all(|x| x.is_finite())).then_some(r)
                })
                .collect()
        };
        let Some(mut rows) = read().filter(|r| !r.is_empty()) else {
            let (a, b) = if N == 1 { ("", "v") } else { (" triple", "x, y, z") };
            bail!("wind: {what} is a number{a} or keys [[t, {b}], ...] of finite numbers, not {v}");
        };
        rows.sort_by(|a, b| a[0].total_cmp(&b[0]));
        Ok(Some(Keys { t: rows.iter().map(|r| r[0]).collect(), v: std::array::from_fn(|c| rows.iter().map(|r| r[c + 1]).collect()) }))
    }
}

/// A wave of the turbulence: its wave vector, its velocity's amplitude, phase and angular speed.
#[derive(Clone, Copy, Debug)]
pub struct Mode {
    pub k: V3,
    pub a: V3,
    pub phase: f64,
    pub omega: f64,
}

pub struct Wind {
    fps: f64,
    carrier: Option<Vec<V3>>,
    exposure: f64,
    speeds: Option<Keys<1>>,
    speed: f64,
    dirs: Option<Keys<3>>,
    direction: V3,
    gust: f64,
    gust_period: f64,
    gust_phase: V3,
    pub turbulence: f64,
    pub modes: Vec<Mode>,
    /// The mean flow's path and velocity on frames (a carrier or keys), for the eddies' drift.
    drift: Option<Vec<(V3, V3)>>,
}

/// `['a', 'b']`, as Python prints a list of names.
pub fn names<S: AsRef<str>>(v: impl IntoIterator<Item = S>) -> String {
    format!("[{}]", v.into_iter().map(|s| pyjson::string(s.as_ref())).collect::<Vec<_>>().join(", "))
}

impl Wind {
    /// `carrier`: the world velocity of the vehicle the character rides in, a row a frame at `fps`.
    pub fn new(spec: &Map<String, Value>, carrier: Option<Vec<V3>>, fps: f64) -> Result<Wind> {
        let mut bad: Vec<&String> = spec.keys().filter(|k| !KEYS.contains(&k.as_str())).collect();
        bad.sort();
        ensure!(bad.is_empty(), "wind: unknown key(s) {} (have {})", names(&bad), names(KEYS));
        ensure!(fps > 0.0, "wind: fps must be positive");
        if let Some(c) = &carrier {
            ensure!(
                !c.is_empty() && c.iter().flatten().all(|v| v.is_finite()),
                "wind: carrier_vel must be finite world velocities of shape (F, 3)"
            );
        }
        let num = |key: &str, default: f64| -> Result<f64> {
            match spec.get(key) {
                None => Ok(default),
                Some(v) => v.as_f64().ok_or_else(|| anyhow::anyhow!("wind: {key} is a number, not {v}")),
            }
        };
        let exposure = num("exposure", 0.0)?;
        let speeds = Keys::<1>::read(spec.get("speed").unwrap_or(&Value::from(0.0)), "speed")?;
        let speed = match &speeds {
            Some(k) => k.v[0][0],
            None => num("speed", 0.0)?,
        };
        let (gust, gust_period) = (num("gust", 0.0)?, num("gust_period", 4.0)?);
        let (turbulence, size) = (num("turbulence", 0.0)?, num("scale", 0.5)?);
        let seed = num("seed", 0.0)? as u64;
        ensure!((0.0..=1.0).contains(&exposure), "wind: exposure must be within 0..1, got {}", pyjson::float(exposure));
        ensure!(
            gust >= 0.0 && turbulence >= 0.0 && gust_period > 0.0 && size > 0.0,
            "wind: gust, turbulence must be >= 0 and gust_period, scale > 0"
        );
        let given = spec.get("direction").filter(|v| !v.is_null());
        let mut dirs = match given {
            Some(v) => Keys::<3>::read(v, "direction")?,
            None => None,
        };
        let mut d = None;
        if let Some(k) = &mut dirs {
            let mut last: Option<V3> = None;
            for i in 0..k.t.len() {
                let v: V3 = std::array::from_fn(|c| k.v[c][i]);
                let n = norm(v);
                ensure!(n > 1e-9, "wind: a direction key needs three finite numbers, not all zero");
                let u = v.map(|x| x / n);
                ensure!(
                    last.is_none_or(|p| dot(p, u) >= -0.978),
                    "wind: two direction keys more than 168 degrees apart have no way round: key a direction between them"
                );
                for c in 0..3 {
                    k.v[c][i] = u[c];
                }
                d = d.or(Some(u));
                last = Some(u);
            }
        } else if let Some(v) = given {
            let v: Option<Vec<f64>> = v.as_array().and_then(|a| a.iter().map(Value::as_f64).collect());
            d = Some(v.and_then(|v| V3::try_from(v).ok()).unwrap_or([0.0; 3]));
        }
        let d = d.unwrap_or_else(|| {
            let mean = carrier.as_ref().map(|c| np::mean_rows(c)).unwrap_or([0.0; 3]);
            if norm(mean) > 1e-6 { mean.map(|v| -v) } else { [1.0, 0.0, 0.0] }
        });
        ensure!(norm(d).is_finite() && norm(d) >= 1e-9, "wind: direction needs three finite numbers, not all zero");
        let direction = d.map(|v| v / norm(d));

        // the same draws whatever the amplitudes: they only scale
        let mut rng = Rng::new(seed);
        let gust_phase = std::array::from_fn(|_| TAU * rng.random());
        let m = MODES;
        let cz: Vec<f64> = rng.randoms(m).iter().map(|r| 2.0 * r - 1.0).collect();
        let az: Vec<f64> = rng.randoms(m).iter().map(|r| TAU * r).collect();
        let lam: Vec<f64> = rng.randoms(m).iter().map(|r| size * (0.5f64.ln() + 4.0f64.ln() * r).exp()).collect(); // scale/2 .. 2 scale
        let e: Vec<V3> = (0..m).map(|_| std::array::from_fn(|_| 2.0 * rng.random() - 1.0)).collect();
        let phase = rng.randoms(m);
        let sign = rng.randoms(m);
        let rate = rng.randoms(m);
        let modes = (0..m)
            .map(|i| {
                let s = (1.0 - cz[i] * cz[i]).sqrt();
                let n = [s * az[i].cos(), s * az[i].sin(), cz[i]];
                let e = sub(e[i], scale(n, dot(e[i], n)));
                let e = e.map(|v| v / norm(e).max(1e-9));
                Mode {
                    k: scale(n, TAU / lam[i]),
                    a: scale(e, turbulence * (2.0 / m as f64).sqrt()), // rms |u| = turbulence
                    phase: TAU * phase[i],
                    omega: if sign[i] < 0.5 { -1.0 } else { 1.0 } * TAU * turbulence / lam[i] * (0.5 + rate[i]),
                }
            })
            .collect();
        let mut w = Wind {
            fps, carrier, exposure, speeds, speed, dirs, direction, gust, gust_period, gust_phase, turbulence, modes,
            drift: None,
        };
        if w.carrier.is_some() || w.keyed() {
            let mut n = w.carrier.as_ref().map_or(1, Vec::len);
            if w.keyed() {
                // on frames until the last key, linear after it
                let last = [w.speeds.as_ref().map(|k| &k.t), w.dirs.as_ref().map(|k| &k.t)];
                let last = last.iter().flatten().map(|t| t[t.len() - 1]).fold(f64::NEG_INFINITY, f64::max);
                n = n.max((last.max(0.0) * fps).ceil() as usize + 2);
            }
            let mut at = [0.0; 3];
            let mut drift: Vec<(V3, V3)> = Vec::with_capacity(n);
            for i in 0..n {
                let v = w.flow(i as f64 / fps);
                if let Some(&(_, before)) = drift.last() {
                    at = add(at, scale(add(v, before), 0.5));
                }
                drift.push((at.map(|x| x / fps), v));
            }
            w.drift = Some(drift);
        }
        Ok(w)
    }

    fn keyed(&self) -> bool {
        self.speeds.is_some() || self.dirs.is_some()
    }

    fn direction_at(&self, t: f64) -> V3 {
        match &self.dirs {
            None => self.direction,
            Some(k) => {
                let d = k.at(t);
                let n = norm(d);
                d.map(|v| v / n)
            }
        }
    }

    fn steady_at(&self, t: f64) -> V3 {
        let speed = self.speeds.as_ref().map_or(self.speed, |k| k.at(t)[0]);
        scale(self.direction_at(t), speed)
    }

    /// The carrier's velocity at time `t` (seconds from the first frame).
    pub fn carrier_at(&self, t: f64) -> V3 {
        let Some(c) = &self.carrier else { return [0.0; 3] };
        let last = c.len() - 1;
        let s = (t * self.fps).clamp(0.0, last as f64);
        let i = (s.floor() as usize).min(last);
        let a = s - i as f64;
        add(scale(c[i], 1.0 - a), scale(c[(i + 1).min(last)], a))
    }

    /// The mean flow that carries the eddies: the wind's own and the carrier's share.
    fn flow(&self, t: f64) -> V3 {
        add(self.steady_at(t), scale(self.carrier_at(t), 1.0 - self.exposure))
    }

    /// The air's velocity at time `t` without its turbulence.
    pub fn mean_at(&self, t: f64) -> V3 {
        let out = self.flow(t);
        if self.gust == 0.0 {
            return out;
        }
        let swell: f64 =
            (0..3).map(|k| (TAU * t / (self.gust_period * GUST_PERIOD[k]) + self.gust_phase[k]).cos() * GUST_AMP[k]).sum();
        add(out, scale(self.direction_at(t), self.gust * swell))
    }

    /// How far the mean flow has carried the turbulence by time `t`.
    pub fn displacement_at(&self, t: f64) -> V3 {
        let Some(d) = &self.drift else { return scale(scale(self.direction, self.speed), t) };
        let last = d.len() - 1;
        let i = ((t * self.fps).floor().max(0.0) as usize).min(last);
        let ((at, v), (_, next)) = (d[i], d[(i + 1).min(last)]);
        let tau = t - i as f64 / self.fps;
        std::array::from_fn(|c| at[c] + v[c] * tau + 0.5 * self.fps * (next[c] - v[c]) * tau * tau)
    }
}
