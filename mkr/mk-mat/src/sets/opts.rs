//! How a set reads its table.

use std::sync::LazyLock;

use anyhow::{Result, bail};
use mk_base::pyjson::{self, Repr};
use mk_base::table::Table;
use toml::Value;

static NOTHING: LazyLock<toml::Table> = LazyLock::new(toml::Table::new);

/// The keys of the build stage itself in a `[[set]]`.
const BUILD_KEYS: [&str; 4] = ["name", "kind", "at", "yaw"];

/// The table of that key; an empty one when there is none, or `true` (which asks for the defaults).
pub fn table<'a>(t: &Table<'a>, key: &str) -> Table<'a> {
    let v = t.get(key).and_then(Value::as_table);
    Table::new(v.unwrap_or(&NOTHING), format!("{} {key}", t.what()))
}

/// The keys of `t` for which `known` is false, as Python prints a sorted list; `None`: there are none.
pub fn unknown(t: &Table, known: impl Fn(&str) -> bool) -> Option<String> {
    let bad: Vec<&String> = t.tab().keys().filter(|k| !known(k)).collect();
    (!bad.is_empty()).then(|| pyjson::sorted(bad))
}

/// Whether a set's table may have this key.
pub fn set_key(k: &str, known: &[&str]) -> bool {
    known.contains(&k) || BUILD_KEYS.contains(&k)
}

/// An error for a set's unknown keys: `{kind} '{name}': unknown keys [...] ({have} [...])`.
pub fn only(t: &Table, kind: &str, name: &str, known: &[&str], have: &str) -> Result<()> {
    if let Some(bad) = unknown(t, |k| set_key(k, known)) {
        bail!("{kind} {}: unknown keys {bad} ({have} {})", name.repr(), pyjson::sorted(known));
    }
    Ok(())
}
