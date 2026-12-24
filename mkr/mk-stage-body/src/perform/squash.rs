//! squash: the whole body squashes and stretches on hits, keeping its volume: the cast root's scale on every frame, about its
//! origin, which is where she stands.

use super::clock::Clock;
use crate::read::{float, num};
use anyhow::{Result, anyhow, bail};
use mk_base::np::py_round;
use mk_build::lanes;
use mk_build::perform::{Squash, squash as curve};
use mk_ctx::keys::{How, key_prop};
use mk_ctx::{Ctx, Member, Table};
use serde_json::{Value, json};

pub fn squash(ctx: &mut Ctx, m: &Member, spec: &Value, clock: &Clock) -> Result<Value> {
    let at = format!("perform.{}.squash", m.name);
    let Value::Object(t) = spec else {
        bail!("{at}: a table {{lane | hits, depth, stretch, attack, rebound, min_db, every, from, to}}");
    };
    let hits = hits(ctx, t, &at)?;
    if hits.is_empty() {
        bail!("{at}: no hit to squash on (lane, from, to, min_db)");
    }
    let d = Squash::default();
    let how = Squash {
        depth: num(t, "depth", d.depth)?,
        stretch: num(t, "stretch", d.stretch)?,
        attack: num(t, "attack", d.attack)?,
        rebound: num(t, "rebound", d.rebound)?,
    };
    let tall = curve(&clock.ts, &hits, &how).map_err(|e| anyhow!("{at}: {e}"))?;
    let base = ctx.sc.object(m.root).scale;
    for (i, b) in base.into_iter().enumerate() {
        let v: Vec<f64> = tall.iter().map(|s| b * if i == 2 { *s } else { 1.0 / s.sqrt() }).collect();
        key_prop(&mut ctx.sc, m.root, "scale", i as i32, &clock.frames, &v, How::LINEAR)?;
    }
    let (lo, hi) = tall.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), s| (a.min(*s), b.max(*s)));
    Ok(json!({"hits": hits.len(), "squash": py_round(1.0 - lo, 3), "stretch": py_round(hi - 1.0, 3)}))
}

/// The hits' clip seconds: `hits`, or a `lane` of the `[audio] hits` file, inside `from` .. `to`.
fn hits(ctx: &Ctx, t: &Table, at: &str) -> Result<Vec<f64>> {
    if t.contains_key("lane") == t.contains_key("hits") {
        bail!("{at}: give `lane` (a lane of the [audio] hits file) or `hits` (clip seconds), one of them");
    }
    if let Some(h) = t.get("hits") {
        let list = h.as_array().filter(|a| a.iter().all(Value::is_number));
        let list = list.ok_or_else(|| anyhow!("{at}: hits is a list of clip seconds"))?;
        let (lo, hi) = (num(t, "from", f64::NEG_INFINITY)?, num(t, "to", f64::INFINITY)?);
        let mut out = list.iter().map(float).collect::<Result<Vec<f64>>>()?;
        out.retain(|h| lo <= *h && *h < hi);
        out.sort_by(f64::total_cmp);
        return Ok(out);
    }
    let file = ctx.data.get("audio").and_then(|a| a.get("hits")?.as_str()).filter(|f| !f.is_empty());
    let file = file.ok_or_else(|| anyhow!("{at}: `lane` reads the [audio] hits file (write it with `mk timeline hits`)"))?;
    let wrong = |e: anyhow::Error| anyhow!("{at}: {e}");
    let own: toml::Table = t.iter().filter_map(|(k, v)| Some((k.clone(), mk_base::pyjson::to_toml(v)?))).collect();
    let choice = lanes::choice(&mk_base::table::Table::new(&own, at), at).map_err(wrong)?;
    lanes::pick(&lanes::load(&ctx.path(file)).map_err(wrong)?, &choice).map_err(wrong)
}
