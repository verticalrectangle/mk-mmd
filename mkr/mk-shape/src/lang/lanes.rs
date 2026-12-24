//! What numpy does along one axis by numbers ([`take_along_axis`](fancy)), and the real Fourier transforms. There are no
//! complex numbers here: a spectrum is a pair, its real and its imaginary part.

use std::rc::Rc;

use super::array::Array;
use super::error::{Res, value_error};
use super::host::Call;
use super::more::{C, axis as transform};
use super::native::{Native, natives};
use super::value::Value;
use super::{index, np};

fn arr(c: &Call, i: usize, name: &str) -> Res<Rc<Array>> {
    Array::of(c.need(i, name)?)
}
fn axis(c: &Call, i: usize, a: &Array) -> Res<usize> {
    a.axis(c.get(i, "axis").filter(|v| !v.is_none()).map_or(Ok(-1), |v| v.need_whole("axis"))?)
}

/// The key `a[key]` that picks `at` along `axis` and stays in place along the others.
fn fancy(a: &Array, at: &Rc<Array>, axis: usize) -> Res<Value> {
    if at.rank() != a.rank() {
        return Err(value_error(format!("numbers of {} axes for an array of {}", at.rank(), a.rank())));
    }
    (0..a.rank()).map(|k| {
        if k == axis {
            return Ok(Value::Array(at.clone()));
        }
        let mut shape = vec![1i64; a.rank()];
        shape[k] = -1;
        Array::ints((0..a.shape()[k] as i64).collect(), &[a.shape()[k]]).reshaped(&shape).map(Array::value)
    }).collect::<Res<_>>().map(Value::tuple)
}

/// `a` with `axis` last, that axis cut or filled up with zeros to `n`: its numbers, and its shape.
fn lanes(a: &Array, axis: usize, n: Option<usize>) -> (Vec<f64>, Vec<usize>) {
    let a = a.with_last(axis);
    let (mut shape, v) = (a.shape().to_vec(), a.to_floats());
    let had = shape.pop().unwrap_or(1);
    let n = n.unwrap_or(had);
    shape.push(n);
    if n == had {
        return (v, shape);
    }
    let mut out = vec![0.0; shape.iter().product()];
    if had > 0 && n > 0 {
        out.chunks_exact_mut(n).zip(v.chunks_exact(had)).for_each(|(o, v)| o.iter_mut().zip(v).for_each(|(o, v)| *o = *v));
    }
    (out, shape)
}
/// The last axis back to where it was.
fn back(v: Vec<f64>, shape: &[usize], axis: usize) -> Value {
    let last = shape.len() - 1;
    let order: Vec<usize> = (0..axis).chain([last]).chain(axis..last).collect();
    Array::floats(v, shape).turned(&order).copy().value()
}
fn size(c: &Call, i: usize) -> Res<Option<usize>> {
    match c.get(i, "n").filter(|v| !v.is_none()).map(|v| v.need_whole("n")).transpose()? {
        Some(n) if n < 1 => Err(value_error("a transform of at least 1")),
        n => Ok(n.map(|n| n as usize)),
    }
}

/// (a, n, axis): the first n // 2 + 1 of the spectrum
fn rfft(c: &Call) -> Res<Value> {
    let a = arr(c, 0, "a")?;
    let axis = axis(c, 2, &a)?;
    let (v, mut shape) = lanes(&a, axis, size(c, 1)?);
    let n = shape[shape.len() - 1];
    let mut v: Vec<C> = v.into_iter().map(|x| [x, 0.0]).collect();
    if n > 0 {
        v.chunks_exact_mut(n).for_each(|l| transform(l, n, 1, false));
    }
    let kept = n / 2 + 1;
    *shape.last_mut().expect("one axis at least") = kept;
    let part = |k: usize| back(v.chunks_exact(n.max(1)).flat_map(|l| l[..kept].iter().map(move |x| x[k])).collect(), &shape, axis);
    Ok(Value::tuple(vec![part(0), part(1)]))
}
/// Lanes of half spectra back to `n` numbers each.
fn real(re: &[f64], im: &[f64], had: usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(re.len() / had * n);
    let mut lane: Vec<C> = vec![[0.0; 2]; n];
    for (re, im) in re.chunks_exact(had).zip(im.chunks_exact(had)) {
        for k in 0..=n / 2 {
            let x = if k < had { [re[k], im[k]] } else { [0.0; 2] };
            lane[k] = x;
            // the first and, of an even number, the middle one are real
            if k == 0 || 2 * k == n {
                lane[k][1] = 0.0;
            } else {
                lane[n - k] = [x[0], -x[1]];
            }
        }
        transform(&mut lane, n, 1, true);
        out.extend(lane.iter().map(|x| x[0] / n as f64));
    }
    out
}
fn halves(c: &Call) -> Res<(Rc<Array>, Rc<Array>)> {
    let (re, im) = (arr(c, 0, "re")?, arr(c, 1, "im")?);
    if re.shape() != im.shape() || re.size() == 0 {
        return Err(value_error(format!("a spectrum is two arrays of one shape, not {:?} and {:?}", re.shape(), im.shape())));
    }
    Ok((re, im))
}
/// (re, im, n, axis)
fn irfft(c: &Call) -> Res<Value> {
    let (re, im) = halves(c)?;
    let axis = axis(c, 3, &re)?;
    let ((re, mut shape), (im, _)) = (lanes(&re, axis, None), lanes(&im, axis, None));
    let had = shape[shape.len() - 1];
    let n = size(c, 2)?.unwrap_or(2 * (had - 1)).max(1);
    *shape.last_mut().expect("one axis at least") = n;
    Ok(back(real(&re, &im, had, n), &shape, axis))
}
/// (re, im, s): two axes, the first of them whole
fn irfft2(c: &Call) -> Res<Value> {
    let (re, im) = halves(c)?;
    let &[h, w] = re.shape() else { return Err(value_error("irfft2 takes a spectrum of two axes")) };
    let n = match c.get(2, "s").filter(|v| !v.is_none()) {
        Some(s) => match s.point::<2>("s")?.map(|x| x as usize) {
            [a, n] if a == h && n > 0 => n,
            s => return Err(value_error(format!("s: {s:?} for {h} rows"))),
        },
        None => (2 * (w - 1)).max(1),
    };
    let mut v: Vec<C> = re.to_floats().into_iter().zip(im.to_floats()).map(|(a, b)| [a, b]).collect();
    transform(&mut v, h, w, true);
    let (re, im): (Vec<f64>, Vec<f64>) = v.iter().map(|x| (x[0] / h as f64, x[1] / h as f64)).unzip();
    Ok(Array::floats(real(&re, &im, w, n), &[h, n]).value())
}

/// (p, discont, axis, period): no step of more than half a turn
fn unwrap(c: &Call) -> Res<Value> {
    let p = arr(c, 0, "p")?;
    let axis = axis(c, 2, &p)?;
    let turn = c.get(3, "period").map_or(Ok(std::f64::consts::TAU), |v| v.need_number("period"))?;
    let limit = c.get(1, "discont").filter(|v| !v.is_none()).map_or(Ok(turn / 2.0), |v| v.need_number("discont"))?;
    let (mut v, shape) = lanes(&p, axis, None);
    let half = turn / 2.0;
    for lane in v.chunks_exact_mut(shape[shape.len() - 1].max(1)) {
        let (mut before, mut add) = (lane[0], 0.0);
        for x in &mut lane[1..] {
            let d = *x - before;
            before = *x;
            let mut m = (d + half) % turn;
            if m < 0.0 {
                m += turn;
            }
            m -= half;
            if m == -half && d > 0.0 {
                m = half;
            }
            if d.abs() >= limit {
                add += m - d;
            }
            *x += add;
        }
    }
    Ok(back(v, &shape, axis))
}

pub static ALL: &[Native] = natives! {
    "np.take_along_axis" => |_, _, c| { let a = arr(c, 0, "arr")?; index::get(&Value::Array(a.clone()), &fancy(&a, &arr(c, 1, "indices")?, axis(c, 2, &a)?)?) },
    "np.put_along_axis" => |_, _, c| {
        let a = arr(c, 0, "arr")?;
        index::set(&Value::Array(a.clone()), &fancy(&a, &arr(c, 1, "indices")?, axis(c, 3, &a)?)?, c.need(2, "values")?.clone())?;
        Ok(Value::None)
    },
    // each part in order too: numpy leaves that open
    "np.argpartition" => |vm, host, c| {
        let named = [("axis".into(), c.get(2, "axis").cloned().unwrap_or(Value::Int(-1)))];
        np::call("np.argsort", vm, host, &Call { args: &c.args[..1], named: &named, at: c.at })
    },
    "np.ix_" => |_, _, c| {
        let n = c.args.len();
        c.args.iter().enumerate().map(|(k, v)| {
            let a = Array::of(v)?;
            let a = if a.kind() == super::array::Kind::Bool { Array::ints(a.to_bools().iter().enumerate().filter(|b| *b.1).map(|b| b.0 as i64).collect(), &[a.to_bools().iter().filter(|b| **b).count()]) } else { (*a).clone() };
            let mut shape = vec![1i64; n];
            shape[k] = -1;
            a.reshaped(&shape).map(Array::value)
        }).collect::<Res<_>>().map(Value::tuple)
    },
    "np.fromiter" => |vm, host, c| {
        let all = [Value::from(vm.items(host, c.need(0, "iter")?)?)];
        let named = [("dtype".into(), c.need(1, "dtype")?.clone())];
        np::call("np.array", vm, host, &Call { args: &all, named: &named, at: c.at })
    },
    "np.unwrap" => |_, _, c| unwrap(c),
    // wrapped(a): the same angles between minus and plus half a turn, as np.angle(np.exp(1j * a))
    "wrapped" => |_, _, c| Ok(super::array::each(&*arr(c, 0, "a")?, |x: f64| { let (s, c) = x.sin_cos(); s.atan2(c) }).value()),
    "rfft" => |_, _, c| rfft(c),
    "irfft" => |_, _, c| irfft(c),
    "irfft2" => |_, _, c| irfft2(c),
};
