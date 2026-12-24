//! Reading and patching a bake's document (`bake.json`, a [`Value`] whose objects keep their keys' order).

use anyhow::{Result, anyhow};
use serde_json::{Map, Value};

/// Typed members; the `Err` names `what` and what is missing of it or of another type.
pub(crate) trait Doc {
    fn at(&self, key: &str, what: &str) -> Result<&Value>;
    fn str_at(&self, key: &str, what: &str) -> Result<&str>;
    fn u64_at(&self, key: &str, what: &str) -> Result<u64>;
    fn arr_at(&self, key: &str, what: &str) -> Result<&Vec<Value>>;
    fn obj_at(&self, key: &str, what: &str) -> Result<&Map<String, Value>>;
}

impl Doc for Value {
    fn at(&self, key: &str, what: &str) -> Result<&Value> {
        self.get(key).ok_or_else(|| anyhow!("the bake: {what} has no '{key}'"))
    }
    fn str_at(&self, key: &str, what: &str) -> Result<&str> {
        self.at(key, what)?.as_str().ok_or_else(|| anyhow!("the bake: {what}: '{key}' is not a string"))
    }
    fn u64_at(&self, key: &str, what: &str) -> Result<u64> {
        self.at(key, what)?.as_u64().ok_or_else(|| anyhow!("the bake: {what}: '{key}' is not a whole number"))
    }
    fn arr_at(&self, key: &str, what: &str) -> Result<&Vec<Value>> {
        self.at(key, what)?.as_array().ok_or_else(|| anyhow!("the bake: {what}: '{key}' is not a list"))
    }
    fn obj_at(&self, key: &str, what: &str) -> Result<&Map<String, Value>> {
        self.at(key, what)?.as_object().ok_or_else(|| anyhow!("the bake: {what}: '{key}' is not an object"))
    }
}
