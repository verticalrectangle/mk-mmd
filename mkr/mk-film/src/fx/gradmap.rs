//! The picture through a map of colours by its luma, the next map on each hit (or each cut).

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::palette::Palette;
use mk_base::pyjson::Repr;
use mkr_post::fx::{Op, gradmap as post};

use super::chk::{self, Chk, Ge, Map};
use super::{FrameFx, Fx, Plan, Spec, Clock, Mask, frame_of};
use super::fields::region;
use super::parts::Rgb;

#[derive(Debug, Clone, Deserialize)]
pub struct Gradmap {
    pub maps: Vec<Option<Vec<Rgb>>>,
    pub offset: i64,
    pub mask: Option<Mask>,
    /// The frames the cut's shots start on, without hits.
    #[serde(default)]
    pub cuts: Vec<i64>,
}

impl Spec for Gradmap {
    const KEYS: &'static [&'static str] = &["every", "lane", "maps", "mask", "min_db", "objects", "offset", "times"];

    fn defaults() -> Value {
        json!({"maps": ["teal_lime", "pink_purple", "sepia_orange", "blue_gold"], "offset": 0, "mask": null, "min_db":
              null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        let v = c.get("maps");
        let Some(maps) = v.as_array().filter(|a| !a.is_empty()) else {
            return Err(c.fail(format_args!("maps = {}: expected a list of maps (each a name: {}, 'none', or a list of 2 to 8 colours, dark to light)",
                                           v.repr(), named())));
        };
        let map = |(j, m): (usize, &Value)| {
            let what = c.at(&format!("maps[{j}]"));
            Ok(match m.as_str() {
                None => json!(ramp(m, c.pal, &what, 2)?),
                Some("none") => Value::Null,
                Some(n) => match MAPS.iter().find(|m| m.0 == n) {
                    Some(m) => json!(ramp(&json!(m.1), c.pal, &what, 2)?),
                    None => return Err(c.fail(format_args!("maps[{j}] = {} is none of {}, 'none' (or give a list of colours)", m.repr(), named()))),
                },
            })
        };
        let maps = maps.iter().enumerate().map(map).collect::<Result<Vec<Value>>>()?;
        c.set("maps", maps);
        c.int("offset", Ge(0.0))?;
        c.mask(false)?;
        c.hits(false)?;
        c.set("cuts", json!([]));
        Ok(())
    }

    fn timed(m: &mut Map, clock: &Clock) -> Result<()> {
        let n = |k: &str| m.get(k).and_then(Value::as_i64).unwrap_or(0);
        let (f0, f1) = (n("f0"), n("f1"));
        let shots = clock.data.get("shot").and_then(toml::Value::as_array).into_iter().flatten().filter_map(toml::Value::as_table);
        let cut = shots.filter(|s| s.get("plate").is_none_or(|p| p.as_bool() == Some(false)));
        let from = cut.filter_map(|s| s.get("from")).filter_map(|v| v.as_float().or(v.as_integer().map(|i| i as f64)));
        let mut starts: Vec<i64> = from.map(|t| frame_of(t, clock.fps, clock.frame0)).filter(|g| f0 < *g && *g < f1).collect();
        starts.sort_unstable();
        starts.dedup();
        m.insert("cuts".into(), json!(starts));
        Ok(())
    }
}

impl Plan for Gradmap {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let hits = fx.map.get("times").is_some_and(chk::truthy) || fx.map.get("lane").is_some_and(chk::truthy);
        let step = if hits { cx.step(fx, frame) } else { self.cuts.iter().filter(|g| fx.f0 < **g && **g <= frame).count() as i64 };
        let s = fx.share(cx.t(frame));
        if s > 0.0 && let Some(colors) = &self.maps[((self.offset + step) % self.maps.len() as i64) as usize] {
            let colors = colors.iter().map(|c| c.map(|v| v as f32)).collect();
            out.push(Op::Gradmap(post::Gradmap { colors, s, mask: region(cx, fx, self.mask, frame)? }));
        }
        Ok(true)
    }
}

const MAPS: &[(&str, &[&str])] = &[
    ("teal_lime", &["#0f2a33", "pine", "foam", "#a8cf5a", "#e6f2c8", "#fbfdf2"]),
    ("pink_purple", &["#2b1a3f", "#6c4a8a", "love", "rose", "#f5d5d8", "#fdf4f2"]),
    ("sepia_orange", &["#2a1a12", "#7b4a2d", "#d8732f", "gold", "#f5dfb4", "#fdf6ea"]),
    ("blue_gold", &["#13203f", "pine", "#8aa6c8", "gold", "#f6e2b0", "#fff9ec"]),
];

fn named() -> String {
    MAPS.iter().map(|m| m.0).collect::<Vec<_>>().join(", ")
}

/// A list of `least` to 8 colours.
pub fn ramp(v: &Value, pal: &Palette, what: &str, least: usize) -> Result<Vec<Value>> {
    let Some(a) = v.as_array().filter(|a| (least..=8).contains(&a.len())) else {
        anyhow::bail!("{what} = {}: expected a list of {least} to 8 colours (palette slots, #hex)", v.repr());
    };
    a.iter().map(|c| Ok(json!(chk::colour(c, pal, what)?))).collect()
}
