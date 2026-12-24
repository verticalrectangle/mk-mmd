//! What a person writes in `mk.toml` reads as it did in Python: TOML and its mistakes, expressions and theirs, includes.

use mk_base::cache::Key;
use mk_base::expr::{Expr, NoScope};
use mk_base::project::Project;
use mk_base::pyjson::{self, Repr, Style};
use mk_base::tomllib;

fn cases(text: &str) -> Vec<(String, String)> {
    serde_json::from_str(text).expect("the recorded cases")
}

#[test]
fn toml_reads_as_tomllib() {
    for (text, want) in cases(include_str!("data/toml.json")) {
        let got = match tomllib::loads(&text) {
            Ok(t) => pyjson::dumps(&pyjson::from_toml(&toml::Value::Table(t)), Style::UTF8).unwrap(),
            Err(e) => format!("ERR {e}"),
        };
        assert_eq!(got, want, "of {text:?}");
    }
}

#[test]
fn expressions_evaluate_as_python() {
    for (text, want) in cases(include_str!("data/expressions.json")) {
        let got = match Expr::parse(&text, "<expr>").and_then(|e| e.eval(&NoScope)) {
            Ok(v) => v.repr(),
            Err(e) => format!("{}: {e}", e.kind),
        };
        assert_eq!(got, want, "of {text}");
    }
}

#[test]
fn floats_write_as_python() {
    let want = [
        (0.0, "0.0"), (-0.0, "-0.0"), (1e-5, "1e-05"), (0.0001, "0.0001"), (1.5e-7, "1.5e-07"), (1e16, "1e+16"),
        (1234567890123456.0, "1234567890123456.0"), (1e22, "1e+22"), (0.1 + 0.2, "0.30000000000000004"),
        (f64::MAX, "1.7976931348623157e+308"), (5e-324, "5e-324"), (123456.789, "123456.789"),
    ];
    for (v, text) in want {
        assert_eq!(pyjson::float(v), text);
    }
}

#[test]
fn keys_tell_parts_and_code_apart() {
    let key = |code, a: &str, b: &str| Key::new("op", code).str(a).str(b).finish();
    let (this, other) = (mk_base::code!("python.rs"), mk_base::code!("data/toml.json"));
    assert_eq!(key(this, "ab", "c"), key(this, "ab", "c"));
    assert_ne!(key(this, "ab", "c"), key(this, "a", "bc"), "parts run together");
    assert_ne!(key(this, "ab", "c"), key(other, "ab", "c"), "other code, the same key");
}

#[test]
fn includes_lie_under_the_project() {
    let dir = std::env::temp_dir().join(format!("mk-base-includes-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("under.toml"), "[post]\namount = 1\ngrain = { size = 1.0, amount = 0.2 }\n[[fx]]\nkind = \"tint\"\n").unwrap();
    let own = "[project]\nfps = 30\nframe0 = 181\nduration = 2.0\ninclude = \"under.toml\"\n\
               [post]\ngrain = { size = 1.5 }\n[[fx]]\nkind = \"echo\"\n";
    std::fs::write(dir.join("mk.toml"), own).unwrap();
    let p = Project::load(&dir).unwrap();
    let post = &p.data["post"];
    assert_eq!((post["amount"].as_integer(), post["grain"]["size"].as_float()), (Some(1), Some(1.5)));
    assert_eq!(post["grain"]["amount"].as_float(), Some(0.2));
    let kinds: Vec<_> = p.entries("fx").map(|f| f["kind"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["echo", "tint"], "the nearer file's entries come first");
    assert_eq!((p.last_frame(), p.path("a/b")), (240, p.root.join("a/b")));
    std::fs::write(dir.join("under.toml"), "[project]\ninclude = \"mk.toml\"\n").unwrap();
    let e = Project::load(&dir).unwrap_err().to_string();
    assert!(e.starts_with("include loops: "), "{e}");
    std::fs::remove_dir_all(&dir).unwrap();
}
