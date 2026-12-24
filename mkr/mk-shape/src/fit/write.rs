//! Numbers put back into a file: the first argument of the `param(...)` of that name, nothing else of the text.

/// The text with new defaults. A name whose `param` is not found is given back in the list.
pub fn write(text: &str, new: &[(String, String)]) -> (String, Vec<String>) {
    let mut out = text.to_owned();
    let mut lost = Vec::new();
    for (name, value) in new {
        match place(&out, name) {
            Some((a, b)) => out.replace_range(a..b, value),
            None => lost.push(name.clone()),
        }
    }
    (out, lost)
}

/// The value with as many digits as it is sure to, at least four that count.
pub fn number(v: f64, sure: f64) -> String {
    let digits = |x: f64| -(x.abs().max(1e-12).log10().floor()) as i32;
    let n = (digits(v) + 3).max(if sure > 0.0 { digits(sure) + 1 } else { 0 }).clamp(1, 9) as usize;
    let s = format!("{v:.n$}");
    let s = s.trim_end_matches('0');
    if s.ends_with('.') { format!("{s}0") } else { s.to_owned() }
}

fn place(text: &str, name: &str) -> Option<(usize, usize)> {
    let all = crate::lang::params(text).ok()?;
    all.into_iter().find(|p| p.0 == name).map(|(_, r)| (r.start, r.end))
}

#[test]
fn only_the_value_changes() {
    let t = "a = param(0.1, 0.05, 0.2, \"a (wide) one\")\nab = param( max(1, 2) , 0, 3)\nc = a * 2\n";
    let (s, lost) = write(t, &[("a".into(), number(0.123456, 0.0001)), ("ab".into(), "2.5".into()), ("c".into(), "1".into())]);
    assert_eq!(s, "a = param(0.12346, 0.05, 0.2, \"a (wide) one\")\nab = param( 2.5 , 0, 3)\nc = a * 2\n");
    assert_eq!(lost, ["c"]);
}

#[test]
fn a_param_is_found_where_its_name_is_given() {
    let t = "p = fr(param(0.3, 0.2, 0.4))\nq, r = 2.7, param(18.5, 18, 19)\ns = [param(1, 0, 2, name=\"first\"), param(-2, -3, 0, name=\"next\")]\n";
    let (s, lost) = write(t, &["p", "r", "first", "next", "q"].map(|n| (n.into(), "7.5".into())));
    assert_eq!(s, "p = fr(param(7.5, 0.2, 0.4))\nq, r = 2.7, param(7.5, 18, 19)\ns = [param(7.5, 0, 2, name=\"first\"), param(7.5, -3, 0, name=\"next\")]\n");
    assert_eq!(lost, ["q"]);
}
