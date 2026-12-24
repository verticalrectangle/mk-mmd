//! What library files reach for beside `math` and numpy: `record`, the older random streams, `itertools`, `colorsys`,
//! `crc32`, and the spectrum of an array.

use std::f64::consts::TAU;
use std::rc::Rc;

use mk_base::rng::{Legacy, PyRandom};

use super::array::{Array, each, meet, room};
use super::dict::Dict;
use super::error::{Res, fail, type_error, value_error};
use super::host::{Call, Host};
use super::native::{Native, as_pairs, natives};
use super::value::{Shared, Value};
use super::vm::Vm;
use super::{index, linalg, methods, sweep};

/// Where a record keeps what it stands over.
pub const BASE: &str = "__base__";

pub static ALL: &[Native] = natives! {
    // record(a=1, b=2): a value with attributes, kept by reference; record(old, b=3) is another one with b changed
    "record" => |vm, host, c| {
        let mut d = match c.args {
            [] => Dict::default(),
            [Value::Record(r)] => r.get().copy(),
            // over a thing of the host's: what the record has not, the thing answers
            [v @ Value::Host(_)] => {
                let mut d = Dict::default();
                d.set(BASE.into(), v.clone())?;
                d
            }
            [v] => as_pairs(vm, host, v)?,
            _ => return Err(type_error("record(a=1, b=2), or record(old, b=3)")),
        };
        if let Some(k) = d.keys().find(|k| k.str().is_none()) {
            return Err(type_error(format!("a record's names are texts, not {}", k.said())));
        }
        c.named.iter().try_for_each(|(k, v)| d.set((&**k).into(), v.clone()))?;
        Ok(sweep::record(d))
    },
    "random.Random" => |_, _, c| {
        c.only(&["seed"])?;
        Ok(old(Old::Python(match c.need(0, "seed")? {
            Value::Str(s) => PyRandom::from_text(s),
            v => PyRandom::new(v.need_whole("seed")?),
        })))
    },
    "np.random.RandomState" => |_, _, c| {
        c.only(&["seed"])?;
        let s = c.need(0, "seed")?.need_whole("seed")?;
        Ok(old(Old::Legacy(Legacy::new(u32::try_from(s).map_err(|_| value_error("a seed is from 0 to 4294967295"))?))))
    },
    "ValueError" => |_, _, c| made(c, "ValueError"), "TypeError" => |_, _, c| made(c, "TypeError"),
    "KeyError" => |_, _, c| made(c, "KeyError"), "IndexError" => |_, _, c| made(c, "IndexError"),
    "RuntimeError" => |_, _, c| made(c, "RuntimeError"), "ZeroDivisionError" => |_, _, c| made(c, "ZeroDivisionError"),
    "ArithmeticError" => |_, _, c| made(c, "ArithmeticError"), "LookupError" => |_, _, c| made(c, "LookupError"),
    "AttributeError" => |_, _, c| made(c, "AttributeError"), "NotImplementedError" => |_, _, c| made(c, "NotImplementedError"),
    "OSError" => |_, _, c| made(c, "OSError"), "AssertionError" => |_, _, c| made(c, "AssertionError"),
    "NameError" => |_, _, c| made(c, "NameError"), "OverflowError" => |_, _, c| made(c, "OverflowError"),
    "Exception" => |_, _, c| made(c, "Exception"),
    // hashed(3, i, keys): numbers in 0..1 out of whole ones, the same for the same (arrays spread over each other)
    "hashed" => |_, _, c| hashed(c),
    // the two halves of it, on 64 bits: every bit of a number stirred; its top 53 bits as 0..1
    "mix64" => |_, _, c| Ok(each(&*Array::of(c.need(0, "x")?)?, |x: i64| mix(x as u64) as i64).value()),
    "unit64" => |_, _, c| Ok(each(&*Array::of(c.need(0, "x")?)?, |x: i64| unit(x as u64)).value()),
    "md5" => |_, _, c| md5(c),
    "crc32" => |_, _, c| crc32(c),
    "zlib.crc32" => |_, _, c| crc32(c),
    "pairwise" => pairwise, "itertools.pairwise" => pairwise,
    "combinations" => combinations, "itertools.combinations" => combinations,
    "product" => product, "itertools.product" => product,
    "itertools.chain" => |vm, host, c| {
        let mut out = Vec::new();
        for v in c.args {
            out.extend(vm.items(host, v)?);
        }
        Ok(Value::iter_of(out))
    },
    "colorsys.rgb_to_hls" => |_, _, c| three(c, rgb_to_hls), "colorsys.hls_to_rgb" => |_, _, c| three(c, hls_to_rgb),
    "colorsys.rgb_to_hsv" => |_, _, c| three(c, rgb_to_hsv), "colorsys.hsv_to_rgb" => |_, _, c| three(c, hsv_to_rgb),
    "np.fft.fftfreq" => |_, _, c| {
        let n = c.need(0, "n")?.need_whole("n")?;
        if n < 1 {
            return Err(value_error("fftfreq of at least 1"));
        }
        room(&[n as usize])?;
        let k = 1.0 / (n as f64 * c.number(1, "d", 1.0)?);
        let half = (n - 1) / 2 + 1;
        Ok(Array::floats((0..n).map(|i| if i < half { i } else { i - n } as f64 * k).collect(), &[n as usize]).into())
    },
    // spectral(a, gain): a's Fourier spectrum times a gain, back again. gain has a's shape, or runs along the first axis.
    "spectral" => |_, _, c| {
        c.only(&["a", "gain"])?;
        spectral(&*Array::of(c.need(0, "a")?)?, &*Array::of(c.need(1, "gain")?)?).map(Value::from)
    },
    // moved(m, points): one point or rows of them through a matrix of 4 x 4
    "moved" => |_, _, c| linalg::moved(&*Array::of(c.need(0, "m")?)?, &*Array::of(c.need(1, "points")?)?).map(Value::from),
    "np.apply_along_axis" => along,
    "np.choose" => |_, _, c| {
        let (a, of) = (Array::of(c.need(0, "a")?)?, c.need(1, "choices")?.items()?);
        let of = of.iter().map(Array::of).collect::<Res<Vec<_>>>()?;
        let mut shape = a.shape().to_vec();
        for o in &of {
            shape = meet(&shape, o.shape())?.to_vec();
        }
        let at = a.spread(&shape)?.to_ints();
        if let Some(i) = at.iter().find(|i| **i < 0 || **i as usize >= of.len()) {
            return Err(value_error(format!("choice {i} of {}", of.len())));
        }
        let kind = of.iter().map(|o| o.kind()).max_by_key(|k| *k as u8).ok_or_else(|| value_error("no choices"))?;
        let from = of.iter().map(|o| Ok(o.spread(&shape)?.to_floats())).collect::<Res<Vec<_>>>()?;
        Ok(Array::floats(at.iter().enumerate().map(|(k, i)| from[*i as usize][k]).collect(), &shape).cast_kind(kind).value())
    },
    // every run of so many, as a view
    "np.lib.stride_tricks.sliding_window_view" => |_, _, c| {
        let (a, w) = (Array::of(c.need(0, "x")?)?, c.need(1, "window_shape")?);
        let w = if let Value::Int(n) = w { *n } else { return Err(type_error("the window is one whole number, along one axis")) };
        let axis = match c.get(2, "axis") {
            Some(v) => a.axis(v.need_whole("axis")?)?,
            None if a.rank() == 1 => 0,
            None => return Err(type_error("along which axis?")),
        };
        let n = a.shape()[axis];
        let w = usize::try_from(w).ok().filter(|w| *w <= n).ok_or_else(|| value_error(format!("a window of {w} in {n}")))?;
        let (mut shape, mut steps) = (a.shape().to_vec(), a.steps().to_vec());
        shape[axis] = n + 1 - w;
        shape.push(w);
        steps.push(steps[axis]);
        Ok(a.view(a.start(), &shape, &steps).into())
    },
};

/// A stream of numpy's old kind, or of Python's `random`.
pub enum Old {
    Legacy(Legacy),
    Python(PyRandom),
}
impl std::fmt::Debug for Old {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a random stream")
    }
}
fn old(o: Old) -> Value {
    Value::Old(Rc::new(Shared::new(o)))
}
pub const OLD: &[&str] = &[
    "random", "uniform", "choice", "choices", "shuffle", "randint", "randrange", "gauss", "sample", "rand", "randn", "random_sample", "normal",
    "standard_normal", "permutation",
];

/// `stream.name(...)`
pub fn draw(r: &Shared<Old>, of: &Value, name: &str, c: &Call) -> Res<Value> {
    let r = &mut *r.change();
    match r {
        Old::Python(r) => {
            let some = |v: &Value| -> Res<Vec<Value>> {
                let v = v.items()?;
                if v.is_empty() { fail("IndexError", "a choice out of nothing") } else { Ok(v) }
            };
            Ok(match name {
                "random" => r.random().into(),
                "uniform" => r.uniform(c.need(0, "a")?.need_number("a")?, c.need(1, "b")?.need_number("b")?).into(),
                "gauss" => r.gauss(c.number(0, "mu", 0.0)?, c.number(1, "sigma", 1.0)?).into(),
                "choice" => r.choice(&some(c.need(0, "of")?)?).clone(),
                "randint" => {
                    let (a, b) = (c.need(0, "a")?.need_whole("a")?, c.need(1, "b")?.need_whole("b")?);
                    if b < a {
                        return Err(value_error(format!("randint from {a} to {b}: there are none")));
                    }
                    r.randint(a, b).into()
                }
                "randrange" => {
                    let a = c.need(0, "start")?.need_whole("start")?;
                    let (a, b) = match c.get(1, "stop") { None => (0, a), Some(b) => (a, b.need_whole("stop")?) };
                    let step = c.get(2, "step").map_or(Ok(1), |v| v.need_whole("step"))?;
                    if step < 1 || b <= a {
                        return Err(value_error("randrange of an empty range"));
                    }
                    (a + step * r.randrange(((b - a + step - 1) / step) as usize) as i64).into()
                }
                "choices" => {
                    let v = some(c.need(0, "of")?)?;
                    let k = c.get(3, "k").map_or(Ok(1), |v| v.need_whole("k"))?.max(0) as usize;
                    room(&[k])?;
                    let w = c.get(1, "weights").filter(|w| !w.is_none()).map(|w| w.numbers("weights")).transpose()?;
                    if w.as_ref().is_some_and(|w| w.len() != v.len()) {
                        return Err(value_error("one weight for each"));
                    }
                    (0..k).map(|_| v[match &w { Some(w) => r.weighted(w), None => (r.random() * v.len() as f64) as usize }].clone()).collect::<Vec<_>>().into()
                }
                "sample" => {
                    let v = c.need(0, "of")?.items()?;
                    let k = c.need(1, "k")?.need_whole("k")?;
                    if k < 0 || k as usize > v.len() {
                        return Err(value_error(format!("{k} out of {}", v.len())));
                    }
                    r.sample(v.len(), k as usize).into_iter().map(|i| v[i].clone()).collect::<Vec<_>>().into()
                }
                "shuffle" => {
                    let Value::List(v) = c.need(0, "of")? else { return Err(type_error("a list is shuffled")) };
                    r.shuffle(&mut v.change());
                    Value::None
                }
                _ => return Err(methods::missing(of, name)),
            })
        }
        Old::Legacy(r) => {
            let size = |v: Option<&Value>| -> Res<Option<Vec<usize>>> {
                let Some(v) = v.filter(|v| !v.is_none()) else { return Ok(None) };
                let v = match v { Value::Int(n) => vec![*n], v => v.items()?.iter().map(|v| v.need_whole("size")).collect::<Res<_>>()? };
                let v = v.into_iter().map(|n| usize::try_from(n).map_err(|_| value_error("a size is 0 or more"))).collect::<Res<Vec<_>>>()?;
                room(&v)?;
                Ok(Some(v))
            };
            let mut many = |s: Option<Vec<usize>>, f: &dyn Fn(&mut Legacy) -> f64| -> Value {
                match s { None => f(r).into(), Some(s) => Array::floats((0..s.iter().product()).map(|_| f(r)).collect(), &s).into() }
            };
            // rand(3, 2): the shape is the arguments
            let sides = || if c.args.is_empty() { Ok(None) } else { size(Some(&Value::tuple(c.args.to_vec()))) };
            Ok(match name {
                "rand" => many(sides()?, &|r| r.random()),
                "randn" => many(sides()?, &|r| r.standard_normal()),
                "random" | "random_sample" => many(size(c.get(0, "size"))?, &|r| r.random()),
                "standard_normal" => many(size(c.get(0, "size"))?, &|r| r.standard_normal()),
                "uniform" => {
                    let (a, b) = (c.number(0, "low", 0.0)?, c.number(1, "high", 1.0)?);
                    many(size(c.get(2, "size"))?, &|r| r.uniform(a, b))
                }
                "normal" => {
                    let (a, b) = (c.number(0, "loc", 0.0)?, c.number(1, "scale", 1.0)?);
                    many(size(c.get(2, "size"))?, &|r| r.normal(a, b))
                }
                "randint" => {
                    let a = c.need(0, "low")?.need_whole("low")?;
                    let (a, b) = match c.get(1, "high").filter(|v| !v.is_none()) { None => (0, a), Some(b) => (a, b.need_whole("high")?) };
                    if b <= a {
                        return Err(value_error(format!("randint from {a} to {b}: there are none")));
                    }
                    match size(c.get(2, "size"))? {
                        None => r.randint(a, b).into(),
                        Some(s) => Array::ints((0..s.iter().product()).map(|_| r.randint(a, b)).collect(), &s).into(),
                    }
                }
                "choice" => {
                    if c.get(2, "replace").is_some() || c.get(3, "p").is_some() {
                        return Err(type_error("RandomState.choice draws evenly and puts back: np.random.default_rng(seed).choice does more"));
                    }
                    let from = c.need(0, "a")?;
                    let n = if let Value::Int(n) = from { *n } else { from.length()? as i64 };
                    if n < 1 {
                        return Err(value_error("a choice out of nothing"));
                    }
                    let at: Value = match size(c.get(1, "size"))? {
                        None => r.randint(0, n).into(),
                        Some(s) => Array::ints((0..s.iter().product()).map(|_| r.randint(0, n)).collect(), &s).into(),
                    };
                    match (from, &at) {
                        (Value::Int(_), _) => at,
                        (v, Value::Int(_)) => index::get(v, &at)?,
                        (v, _) => index::array(&Array::of(v)?, &at)?,
                    }
                }
                "permutation" => {
                    let v = c.need(0, "x")?;
                    let n = if let Value::Int(n) = v { (*n).max(0) as usize } else { v.length()? };
                    room(&[n])?;
                    let at: Value = Array::ints(r.permutation(n).into_iter().map(|i| i as i64).collect(), &[n]).into();
                    if let Value::Int(_) = v { at } else { index::array(&Array::of(v)?, &at)? }
                }
                "shuffle" => {
                    match c.need(0, "x")? {
                        Value::List(v) => r.shuffle(&mut v.change()),
                        v @ Value::Array(a) => {
                            let at = Array::ints({
                                let mut at: Vec<i64> = (0..v.length()? as i64).collect();
                                r.shuffle(&mut at);
                                at
                            }, &[v.length()?]);
                            index::put(a, &*Array::of(&index::array(a, &at.into())?)?, None)?;
                        }
                        v => return Err(type_error(format!("a list is shuffled, not a {}", v.type_name()))),
                    }
                    Value::None
                }
                _ => return Err(methods::missing(of, name)),
            })
        }
    }
}

/// `ValueError(text)`, to be raised.
fn made(c: &Call, kind: &str) -> Res<Value> {
    let mut d = Dict::default();
    d.set("kind".into(), kind.into())?;
    d.set("message".into(), c.args.first().map_or_else(String::new, Value::text).into())?;
    Ok(sweep::record(d))
}

/// The last step of splitmix64.
fn mix(x: u64) -> u64 {
    let x = (x ^ x >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ x >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ x >> 31
}
fn unit(x: u64) -> f64 {
    (x >> 11) as f64 / (1u64 << 53) as f64
}
fn hashed(c: &Call) -> Res<Value> {
    let parts = c.args.iter().map(Array::of).collect::<Res<Vec<_>>>()?;
    let mut shape: Vec<usize> = Vec::new();
    for p in &parts {
        shape = meet(&shape, p.shape())?.to_vec();
    }
    let mut x = vec![0u64; room(&shape)?];
    for p in &parts {
        let p = p.spread(&shape)?.to_ints();
        x.iter_mut().zip(&p).for_each(|(x, p)| *x = mix((*x ^ *p as u64).wrapping_add(0x9e37_79b9_7f4a_7c15)));
    }
    Ok(Array::floats(x.into_iter().map(unit).collect(), &shape).value())
}

/// The four words of a text's MD5: a number that stays the same for a name, where the Python took one from `hashlib.md5`.
fn md5(c: &Call) -> Res<Value> {
    c.only(&["text"])?;
    let mut text = c.need(0, "text")?.need_str("text")?.as_bytes().to_vec();
    let bits = text.len() as u64 * 8;
    text.push(0x80);
    while text.len() % 64 != 56 {
        text.push(0);
    }
    text.extend(bits.to_le_bytes());
    const TURN: [[u32; 4]; 4] = [[7, 12, 17, 22], [5, 9, 14, 20], [4, 11, 16, 23], [6, 10, 15, 21]];
    let mut s = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
    for block in text.chunks_exact(64) {
        let word = |i: usize| u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().expect("four bytes"));
        let [mut a, mut b, mut c, mut d] = s;
        for i in 0..64 {
            let (f, at) = match i / 16 {
                0 => (b & c | !b & d, i),
                1 => (d & b | !d & c, (5 * i + 1) % 16),
                2 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | !d), 7 * i % 16),
            };
            let k = (((i + 1) as f64).sin().abs() * 4_294_967_296.0) as u32;
            let f = f.wrapping_add(a).wrapping_add(k).wrapping_add(word(at));
            (a, d, c) = (d, c, b);
            b = b.wrapping_add(f.rotate_left(TURN[i / 16][i % 4]));
        }
        for (s, x) in s.iter_mut().zip([a, b, c, d]) {
            *s = s.wrapping_add(x);
        }
    }
    Ok(Value::tuple(s.map(|x| Value::Int(x.into())).to_vec()))
}

fn crc32(c: &Call) -> Res<Value> {
    c.only(&["text"])?;
    let mut h = !0u32;
    for b in c.need(0, "text")?.need_str("text")?.bytes() {
        h ^= b as u32;
        for _ in 0..8 {
            h = h >> 1 ^ 0xedb8_8320 & (h & 1).wrapping_neg();
        }
    }
    Ok(Value::Int(!h as i64))
}

fn pairwise(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let v = vm.items(host, c.need(0, "of")?)?;
    Ok(Value::iter_of(v.windows(2).map(|p| Value::tuple(p.to_vec())).collect()))
}
fn combinations(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let v = vm.items(host, c.need(0, "of")?)?;
    let k = c.need(1, "r")?.need_whole("r")?;
    let k = usize::try_from(k).map_err(|_| value_error("r is 0 or more"))?;
    let (n, mut out) = (v.len(), Vec::new());
    if k > n {
        return Ok(Value::iter_of(out));
    }
    let mut at: Vec<usize> = (0..k).collect();
    loop {
        vm.tick()?;
        out.push(Value::tuple(at.iter().map(|i| v[*i].clone()).collect()));
        let Some(i) = (0..k).rev().find(|i| at[*i] < n - k + i) else { break };
        at[i] += 1;
        for j in i + 1..k {
            at[j] = at[j - 1] + 1;
        }
    }
    Ok(Value::iter_of(out))
}
fn product(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let mut sides = c.args.iter().map(|v| vm.items(host, v)).collect::<Res<Vec<_>>>()?;
    let again = c.named.iter().find(|n| &*n.0 == "repeat").map_or(Ok(1), |n| n.1.need_whole("repeat"))?;
    sides = (0..again.max(0)).flat_map(|_| sides.clone()).collect();
    room(&sides.iter().map(Vec::len).collect::<Vec<_>>())?;
    let mut out: Vec<Vec<Value>> = vec![vec![]];
    for s in &sides {
        out = out.iter().flat_map(|o| s.iter().map(|v| o.iter().chain([v]).cloned().collect())).collect();
    }
    Ok(Value::iter_of(out.into_iter().map(Value::tuple).collect()))
}

// ------------------------------------------------------------------------------------------------ colours, as colorsys
fn three(c: &Call, f: fn([f64; 3]) -> [f64; 3]) -> Res<Value> {
    let [a, b, d] = c.args else { return Err(type_error("three numbers are wanted")) };
    let v = f([a.need_number("a colour")?, b.need_number("a colour")?, d.need_number("a colour")?]);
    Ok(Value::tuple(v.map(Value::Float).to_vec()))
}
/// The hue of a colour whose channels lie this far under its brightest.
fn hue([r, g, b]: [f64; 3], most: f64, span: f64) -> f64 {
    let [rc, gc, bc] = [r, g, b].map(|x| (most - x) / span);
    let h = if r == most { bc - gc } else if g == most { 2.0 + rc - bc } else { 4.0 + gc - rc };
    (h / 6.0).rem_euclid(1.0)
}
fn rgb_to_hls(v: [f64; 3]) -> [f64; 3] {
    let (most, least) = (v[0].max(v[1]).max(v[2]), v[0].min(v[1]).min(v[2]));
    let (sum, span) = (most + least, most - least);
    let l = sum / 2.0;
    if most == least {
        return [0.0, l, 0.0];
    }
    [hue(v, most, span), l, if l <= 0.5 { span / sum } else { span / (2.0 - most - least) }]
}
fn hls_to_rgb([h, l, s]: [f64; 3]) -> [f64; 3] {
    if s == 0.0 {
        return [l; 3];
    }
    let b = if l <= 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let a = 2.0 * l - b;
    [h + 1.0 / 3.0, h, h - 1.0 / 3.0].map(|h| {
        let h = h.rem_euclid(1.0);
        if h < 1.0 / 6.0 {
            a + (b - a) * h * 6.0
        } else if h < 0.5 {
            b
        } else if h < 2.0 / 3.0 {
            a + (b - a) * (2.0 / 3.0 - h) * 6.0
        } else {
            a
        }
    })
}
fn rgb_to_hsv(v: [f64; 3]) -> [f64; 3] {
    let (most, least) = (v[0].max(v[1]).max(v[2]), v[0].min(v[1]).min(v[2]));
    if most == least { [0.0, 0.0, most] } else { [hue(v, most, most - least), (most - least) / most, most] }
}
fn hsv_to_rgb([h, s, v]: [f64; 3]) -> [f64; 3] {
    if s == 0.0 {
        return [v; 3];
    }
    let i = (h * 6.0).trunc();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    match (i as i64).rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

// ------------------------------------------------------------------------------------------------ spectra
pub(super) type C = [f64; 2];
/// The Fourier sum of every `step`-th number from `from` on: split by the least prime factor. `turn` holds the roots of
/// one of the whole length.
fn transform(v: &[C], from: usize, step: usize, n: usize, turn: &[C], out: &mut [C]) {
    if n == 1 {
        out[0] = v[from];
        return;
    }
    let p = (2..).take_while(|p| p * p <= n).find(|p| n % p == 0).unwrap_or(n);
    let m = n / p;
    for (k, o) in out.chunks_exact_mut(m).enumerate() {
        transform(v, from + k * step, step * p, m, turn, o);
    }
    let whole = turn.len();
    let mut part = vec![[0.0; 2]; p];
    for i in 0..m {
        for (k, q) in part.iter_mut().enumerate() {
            *q = out[k * m + i];
        }
        for j in 0..p {
            let at = i + j * m;
            let mut s = part[0];
            for (k, q) in part.iter().enumerate().skip(1) {
                let w = turn[k * at % n * (whole / n)];
                s = [s[0] + q[0] * w[0] - q[1] * w[1], s[1] + q[0] * w[1] + q[1] * w[0]];
            }
            out[at] = s;
        }
    }
}
/// Along one axis of `n`, `step` apart; the transform back is not divided by `n`.
pub(super) fn axis(v: &mut [C], n: usize, step: usize, back: bool) {
    let sign = if back { TAU } else { -TAU };
    let turn: Vec<C> = (0..n).map(|k| { let (s, c) = (sign * k as f64 / n as f64).sin_cos(); [c, s] }).collect();
    let (mut lane, mut out) = (vec![[0.0; 2]; n], vec![[0.0; 2]; n]);
    for block in v.chunks_exact_mut(n * step) {
        for i in 0..step {
            for (k, l) in lane.iter_mut().enumerate() {
                *l = block[i + k * step];
            }
            transform(&lane, 0, 1, n, &turn, &mut out);
            for (k, o) in out.iter().enumerate() {
                block[i + k * step] = *o;
            }
        }
    }
}
fn spectral(a: &Array, gain: &Array) -> Res<Array> {
    let shape = a.shape();
    let over = gain.rank();
    if over == 0 || over > a.rank() || gain.shape() != &shape[..over] {
        return Err(value_error(format!("a gain of {:?} for an array of {shape:?}: it has the array's shape, or that of its first axes", gain.shape())));
    }
    let gain = gain.to_floats();
    let mut v: Vec<C> = a.to_floats().into_iter().map(|x| [x, 0.0]).collect();
    if v.is_empty() {
        return Ok(a.copy());
    }
    let step = |k: usize| shape[k + 1..].iter().product::<usize>();
    (0..over).for_each(|k| axis(&mut v, shape[k], step(k), false));
    for (row, g) in v.chunks_exact_mut(step(over - 1)).zip(&gain) {
        row.iter_mut().for_each(|x| *x = [x[0] * g, x[1] * g]);
    }
    (0..over).for_each(|k| axis(&mut v, shape[k], step(k), true));
    let n = gain.len() as f64;
    Ok(Array::floats(v.iter().map(|x| x[0] / n).collect(), shape))
}

/// `np.apply_along_axis(f, axis, a)`
fn along(vm: &mut Vm, host: &mut dyn Host, c: &Call) -> Res<Value> {
    let (f, a) = (c.need(0, "f")?, Array::of(c.need(2, "a")?)?);
    let axis = a.axis(c.need(1, "axis")?.need_whole("axis")?)?;
    let lanes = a.with_last(axis);
    let n = a.shape()[axis];
    let mut shape = lanes.shape().to_vec();
    shape.pop();
    let flat = lanes.reshaped(&[-1, n as i64])?;
    let mut out = Vec::with_capacity(flat.shape()[0]);
    for i in 0..flat.shape()[0] {
        out.push(Array::of(&vm.call(host, f, &[flat.row(i)])?)?);
    }
    if out.is_empty() {
        return Err(value_error("there is nothing along this axis"));
    }
    let made = Array::stack(&out)?;
    let more = made.rank() - 1;
    shape.extend(&made.shape()[1..]);
    let whole = made.reshaped(&shape.iter().map(|n| *n as i64).collect::<Vec<_>>())?;
    // what each lane gave stands where the lane stood
    let outer = shape.len() - more;
    let order: Vec<usize> = (0..axis).chain(outer..outer + more).chain(axis..outer).collect();
    Ok(whole.turned(&order).copy().value())
}
