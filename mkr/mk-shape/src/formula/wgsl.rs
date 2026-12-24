//! A formula as WGSL.
use std::fmt::Write;

use super::ir::{Formula, One, Op, Two};
use super::noise;

/// A number as the card takes it: always with a point or an exponent, never infinite.
fn number(v: f64) -> String {
    let v = if v.is_nan() { 0.0 } else { v.clamp(-3.0e38, 3.0e38) as f32 };
    // the smallest numbers are no literals of WGSL
    if v != 0.0 && v.abs() < f32::MIN_POSITIVE { "0.0".into() } else { format!("{v:?}") }
}

/// The function `name(i0: f32, i1: f32, ...) -> vec4f` of the formula's inputs in order, with what it calls. Fewer than
/// four results are filled up: one number stands in all three colours, and the fourth is 1.
pub fn function(f: &Formula, name: &str) -> String {
    let mut s = String::new();
    if f.ops.iter().any(|o| matches!(o, Op::Noise(..))) {
        s += &noise::WGSL.replace("NAME", &format!("{name}_noise"));
    }
    let inputs: Vec<String> = (0..f.inputs.len()).map(|i| format!("i{i}: f32")).collect();
    let _ = writeln!(s, "fn {name}({}) -> vec4f {{", inputs.join(", "));
    let v = |i: u32| match f.ops[i as usize] {
        Op::Input(k) => format!("i{k}"),
        Op::Const(c) => format!("({})", number(c)),
        _ => format!("v{i}"),
    };
    for (i, op) in f.ops.iter().enumerate() {
        let code = match *op {
            Op::Input(_) | Op::Const(_) => continue,
            Op::One(o, a) => one(o, &v(a)),
            Op::Two(o, a, b) => two(o, &v(a), &v(b)),
            Op::Choose(c, a, b) => format!("select({}, {}, {} != 0.0)", v(b), v(a), v(c)),
            Op::Noise(x, y, z) => format!("{name}_noise(vec3f({}, {}, {}))", v(x), v(y), v(z)),
        };
        let _ = writeln!(s, "  let v{i} = {code};");
    }
    let o: Vec<String> = f.outputs.iter().map(|o| v(*o)).collect();
    let rgba = match &o[..] {
        [x] => format!("{x}, {x}, {x}, 1.0"),
        [x, y] => format!("{x}, {y}, 0.0, 1.0"),
        [x, y, z] => format!("{x}, {y}, {z}, 1.0"),
        [x, y, z, w] => format!("{x}, {y}, {z}, {w}"),
        _ => panic!("a formula on the card has 1 to 4 results, not {}", o.len()),
    };
    let _ = writeln!(s, "  return vec4f({rgba});\n}}");
    s
}

fn one(op: One, a: &str) -> String {
    match op {
        One::Neg => format!("-{a}"),
        One::Abs => format!("abs({a})"),
        One::Floor => format!("floor({a})"),
        One::Ceil => format!("ceil({a})"),
        One::Sqrt => format!("sqrt(max({a}, 0.0))"),
        One::Sin => format!("sin({a})"),
        One::Cos => format!("cos({a})"),
        One::Tan => format!("tan({a})"),
        One::Asin => format!("asin(clamp({a}, -1.0, 1.0))"),
        One::Acos => format!("acos(clamp({a}, -1.0, 1.0))"),
        One::Atan => format!("atan({a})"),
        One::Exp => format!("exp({a})"),
        One::Log => format!("log(max({a}, 1.2e-38))"),
    }
}

/// Division by a value that is 0 gives 0 and leaves no infinity behind: the divisor is replaced before it is used.
fn over(a: &str, b: &str) -> String {
    format!("select({a} / select({b}, 1.0, {b} == 0.0), 0.0, {b} == 0.0)")
}

fn two(op: Two, a: &str, b: &str) -> String {
    let truth = |c: &str| format!("select(0.0, 1.0, {a} {c} {b})");
    match op {
        Two::Add => format!("{a} + {b}"),
        Two::Sub => format!("{a} - {b}"),
        Two::Mul => format!("{a} * {b}"),
        Two::Div => over(a, b),
        Two::Mod => format!("select({a} - {b} * floor({}), 0.0, {b} == 0.0)", over(a, b)),
        Two::Whole => format!("floor({})", over(a, b)),
        // a base below 0 takes whole powers only
        Two::Pow => format!(
            "select(select(pow(max(abs({a}), 1.2e-38), {b}), 0.0, {a} == 0.0 && {b} != 0.0), \
             select(0.0, pow(max(abs({a}), 1.2e-38), {b}) * (1.0 - 2.0 * abs({b} - 2.0 * floor({b} * 0.5))), \
             floor({b}) == {b}), {a} < 0.0)"
        ),
        Two::Atan2 => format!("atan2({a}, {b})"),
        Two::Min => format!("min({a}, {b})"),
        Two::Max => format!("max({a}, {b})"),
        Two::Less => truth("<"),
        Two::LessEq => truth("<="),
        Two::Equal => truth("=="),
    }
}
