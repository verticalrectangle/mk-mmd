//! Cards of colour bars thrown at the picture on the hits, spinning in.

use std::collections::BTreeMap;

use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};

use mk_base::palette::srgb;
use mkr_post::fx::Op;

use super::chk::{Chk, In, Map};
use super::{FrameFx, Fx, Plan, Spec, of_entry, testcard};

#[derive(Debug, Clone, Deserialize)]
pub struct Cards {
    /// The palette's slots.
    pub palette: BTreeMap<String, String>,
}

impl Spec for Cards {
    const KEYS: &'static [&'static str] = &["count", "every", "lane", "life", "min_db", "path", "seed", "shadow",
        "size", "spin", "style", "times"];

    fn defaults() -> Value {
        json!({"count": 1, "size": 0.32, "life": 1.0, "spin": 1.25, "path": "in", "style": "both", "shadow": 0.3,
              "seed": 1, "min_db": null, "every": 1})
    }

    fn check(c: &mut Chk) -> Result<()> {
        c.hits(true)?;
        c.int("count", In(1.0, 12.0))?;
        c.nums(&[("size", In(0.02, 2.0)), ("life", In(0.1, 10.0)), ("spin", In(-8.0, 8.0))])?;
        c.one_of("path", &["in", "across"])?;
        c.one_of("style", testcard::BARS)?;
        c.num("shadow", In(0.0, 1.0))?;
        c.seed()?;
        let slots: Map = c.pal.slots().map(|(k, v)| (k.to_owned(), v.into())).collect();
        c.set("palette", slots);
        Ok(())
    }
}

impl Plan for Cards {
    fn ops(&self, cx: &FrameFx, fx: &Fx, frame: i64, out: &mut Vec<Op>) -> Result<bool> {
        let t = cx.t(frame);
        let s = fx.share(t);
        if s > 0.0 {
            let slots = self.palette.iter().map(|(k, v)| Ok((k.clone(), json!(srgb(v)?)))).collect::<Result<Map>>()?;
            out.push(Op::Cards(of_entry(fx, json!({"palette": slots, "hits": cx.on_frames(fx), "t": t, "s": s}))?));
        }
        Ok(true)
    }


}
