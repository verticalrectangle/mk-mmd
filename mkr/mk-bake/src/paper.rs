//! A bake.json of which only what a change of cameras or looks touches is read, the rest stays the text it is; or all of it,
//! for a change of what stands in the scene.

use std::fmt;

use anyhow::{Context, Result};
use serde::Deserializer;
use serde::de::{MapAccess, Visitor};
use serde_json::value::RawValue;
use serde_json::{Map, Value};

/// What a change of cameras or looks reads of the document, and of its `lit`.
const TOP: [&str; 13] = ["fps", "frame0", "frames", "outputs", "cut", "shots", "freezes", "cameras", "rings", "medium", "looks", "lit", "per_frame"];
const LIT: [&str; 2] = ["cameras", "screen"];

struct Parts<'a>(Vec<(String, &'a RawValue)>);

impl<'de: 'a, 'a> serde::Deserialize<'de> for Parts<'a> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Vec<(String, &'de RawValue)>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Self::Value, M::Error> {
                let mut out = Vec::new();
                while let Some(e) = m.next_entry()? {
                    out.push(e);
                }
                Ok(out)
            }
        }
        d.deserialize_map(Read).map(Parts)
    }
}

pub struct Paper<'a> {
    top: Parts<'a>,
    lit: Parts<'a>,
    whole: bool,
    /// The document; what was not read is there as an empty thing of its kind.
    pub doc: Value,
}

fn empty(v: &RawValue) -> Value {
    match v.get().as_bytes().first() {
        Some(b'[') => Value::Array(Vec::new()),
        Some(b'{') => Value::Object(Map::new()),
        _ => Value::Null,
    }
}

impl<'a> Paper<'a> {
    pub fn read(bytes: &'a [u8], whole: bool) -> Result<Paper<'a>> {
        let top: Parts = serde_json::from_slice(bytes)?;
        let mut lit = Parts(Vec::new());
        let mut doc = Map::new();
        for (k, v) in &top.0 {
            let v = match k.as_str() {
                "lit" => {
                    lit = serde_json::from_str(v.get()).context("lit")?;
                    let mut l = Map::new();
                    for (k, v) in &lit.0 {
                        l.insert(k.clone(), if whole || LIT.contains(&k.as_str()) { serde_json::from_str(v.get())? } else { empty(v) });
                    }
                    l.into()
                }
                k if whole || TOP.contains(&k) => serde_json::from_str(v.get())?,
                _ => empty(v),
            };
            doc.insert(k.clone(), v);
        }
        Ok(Paper { top, lit, whole, doc: doc.into() })
    }

    /// The document's text as it now is.
    pub fn write(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.top.0.iter().map(|e| e.1.get().len() + e.0.len() + 8).sum::<usize>() * 11 / 10);
        self.put(&mut out, &self.top, &self.doc, &TOP, Some(&self.lit))?;
        Ok(out)
    }

    fn put(&self, out: &mut Vec<u8>, parts: &Parts, doc: &Value, read: &[&str], lit: Option<&Parts>) -> Result<()> {
        out.push(b'{');
        for (i, (k, raw)) in parts.0.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            serde_json::to_writer(&mut *out, k)?;
            out.push(b':');
            match lit {
                Some(l) if k == "lit" => self.put(out, l, &doc[k], &LIT, None)?,
                _ if self.whole || read.contains(&k.as_str()) => serde_json::to_writer(&mut *out, &doc[k])?,
                _ => out.extend_from_slice(raw.get().as_bytes()),
            }
        }
        out.push(b'}');
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_not_read_comes_back_as_it_was() {
        let text = r#"{"version":5,"frames":3,"nodes":[{"name":"é \" }","x":1.10}],"lit":{"materials":{"m":[1,2]},"cameras":{"c":{"offset":7}},"world":null},"cameras":[{"name":"c","offset":1}]}"#;
        let mut p = Paper::read(text.as_bytes(), false).unwrap();
        assert_eq!(p.doc["nodes"], serde_json::json!([]));
        assert_eq!(p.write().unwrap(), text.as_bytes());
        p.doc["lit"]["cameras"]["c"]["offset"] = 9.into();
        p.doc["cameras"][0]["offset"] = 8.into();
        assert_eq!(String::from_utf8(p.write().unwrap()).unwrap(), text.replace(":7}", ":9}").replace(r#""offset":1}"#, r#""offset":8}"#));
    }
}
