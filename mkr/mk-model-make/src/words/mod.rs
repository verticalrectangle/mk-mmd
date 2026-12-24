//! The parts' own hot loops: words only the model maker's shape files have, one file a subject. A word gives exactly what the
//! numpy it stands for gave, ties too, so that a character of today stays what it is.

mod cut;
mod face;
mod files;
mod fine;
mod heap;
mod near;
mod paint;
mod path;
mod plan;
mod polys;
mod rays;
mod soup;
mod ties;

use crate::value;
use glam::DVec3;
use image::RgbaImage;
use mk_shape::lang::{Array, Call, Handle, Res, Value, type_error, value_error};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

/// A word and what it does.
type Word = (&'static str, fn(&Call) -> Res<Value>);

const FILES: &[&[Word]] = &[cut::WORDS, face::WORDS, files::WORDS, fine::WORDS, heap::WORDS, near::WORDS, paint::WORDS, path::WORDS, plan::WORDS, polys::WORDS, rays::WORDS, soup::WORDS, ties::WORDS];

pub fn names() -> impl Iterator<Item = &'static str> {
    FILES.iter().flat_map(|f| f.iter().map(|w| w.0))
}

/// None for a name that is no word.
pub fn call(name: &str, call: &Call) -> Option<Res<Value>> {
    let word = FILES.iter().find_map(|f| f.iter().find(|w| w.0 == name))?;
    Some(word.1(call))
}

pub fn members(of: &Handle) -> &'static [&'static str] {
    match of.kind {
        face::KIND => face::MEMBERS,
        fine::KIND => fine::MEMBERS,
        near::KIND => near::MEMBERS,
        rays::KIND => rays::MEMBERS,
        _ => &[],
    }
}

pub fn attr(of: &Handle, name: &str) -> Option<Value> {
    if of.kind == fine::KIND { fine::attr(of, name) } else { None }
}

pub fn method(of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
    match of.kind {
        fine::KIND => fine::method(of, name, call),
        face::KIND => face::method(of, name, call),
        near::KIND => near::method(of, name, call),
        rays::KIND => rays::method(of, name, call),
        _ => Ok(None),
    }
}

// ------------------------------------------------------------------------------------------------ arguments and answers
fn array(call: &Call, i: usize, name: &str) -> Res<Rc<Array>> {
    Array::of(call.need(i, name)?)
}

/// Rows of N numbers.
fn rows<const N: usize>(call: &Call, i: usize, name: &str) -> Res<Vec<[f64; N]>> {
    let a = array(call, i, name)?;
    if a.shape().last() != Some(&N) {
        return Err(value_error(format!("{name}: rows of {N} are needed, not {:?}", a.shape())));
    }
    let v = a.to_floats();
    Ok(v.as_chunks::<N>().0.to_vec())
}

fn points(call: &Call, i: usize, name: &str) -> Res<Vec<DVec3>> {
    Ok(rows::<3>(call, i, name)?.into_iter().map(DVec3::from).collect())
}

fn point(call: &Call, i: usize, name: &str) -> Res<DVec3> {
    call.need(i, name)?.point::<3>(name).map(DVec3::from)
}

fn floats(call: &Call, i: usize, name: &str) -> Res<Vec<f64>> {
    Ok(array(call, i, name)?.to_floats())
}

/// Corners of triangles, each one of `n` vertices.
fn triangles(call: &Call, i: usize, name: &str, n: usize) -> Res<Vec<[u32; 3]>> {
    let a = array(call, i, name)?;
    if a.shape().last() != Some(&3) {
        return Err(value_error(format!("{name}: rows of 3 are needed, not {:?}", a.shape())));
    }
    let v = a.to_ints();
    let mut out = Vec::with_capacity(v.len() / 3);
    for t in v.as_chunks::<3>().0 {
        if t.iter().any(|&v| v < 0 || v as usize >= n) {
            return Err(value_error(format!("{name}: {t:?} is no triangle of {n} vertices")));
        }
        out.push(t.map(|v| v as u32));
    }
    Ok(out)
}

fn flag(call: &Call, i: usize, name: &str) -> Res<bool> {
    call.get(i, name).map_or(Ok(false), Value::truthy)
}

fn of_rows<const N: usize>(v: Vec<[f64; N]>) -> Value {
    let n = v.len();
    Array::floats(v.into_flattened(), &[n, N]).value()
}

fn of_floats(v: Vec<f64>) -> Value {
    let n = v.len();
    Array::floats(v, &[n]).value()
}

fn of_ints(v: Vec<i64>) -> Value {
    let n = v.len();
    Array::ints(v, &[n]).value()
}

/// A picture as numbers 0..255.
pub fn pixels(im: &RgbaImage) -> Value {
    Array::ints(im.as_raw().iter().map(|v| *v as i64).collect(), &[im.height() as usize, im.width() as usize, 4]).value()
}

/// The number of a new handle.
fn new_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1 << 40);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn failed(e: impl std::fmt::Display) -> Box<mk_shape::lang::Error> {
    value_error(format!("{e:#}"))
}

fn wrong(what: &str) -> Box<mk_shape::lang::Error> {
    type_error(what)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_word_means_one_thing() {
        let mut names: Vec<&str> = super::names().chain(mk_shape::host::maker::FUNCTIONS.iter().copied()).collect();
        names.sort_unstable();
        let twice: Vec<_> = names.windows(2).filter(|w| w[0] == w[1]).map(|w| w[0]).collect();
        assert!(twice.is_empty(), "two words of one name: {twice:?}");
    }
}
