//! Catmull-Clark subdivision.
//!
//! `s = subdivided(verts, faces, levels, uv=None)`: the cage subdivided, a border a crease; `uv` (corners, 2) per corner of the
//! faces. `s.verts`, `s.faces` (quads), `s.uv`, `s.face_parent` (the cage face each came
//! from); `s.moved(a)`: rows of three a cage vertex carried on as places are;
//! `s.mean(a)`: rows of any width as plain means (weights); `s.fitted(cage)`: the same mesh of another cage.

use super::*;
use glam::DVec2;
use mk_geo::subdiv::{Subdivided, SubdivOpts, subdivide};
use std::sync::Arc;

pub const WORDS: &[Word] = &[("subdivided", subdivided)];
pub const KIND: &str = "fine mesh";
pub const MEMBERS: &[&str] = &["verts", "faces", "uv", "face_parent", "moved", "mean", "fitted"];

struct Fine {
    mesh: Arc<Subdivided>,
    verts: Vec<DVec3>,
}

fn fine(mesh: Arc<Subdivided>, verts: Vec<DVec3>) -> Value {
    Handle::new(KIND, new_id(), Arc::new(Fine { mesh, verts })).into()
}

fn subdivided(c: &Call) -> Res<Value> {
    c.only(&["verts", "faces", "levels", "uv"])?;
    let verts = points(c, 0, "verts")?;
    let faces = value::faces(c.need(1, "faces")?, "faces").map_err(failed)?;
    let levels = c.need(2, "levels")?.need_whole("levels")?.clamp(0, 6) as usize;
    let uv: Option<Vec<DVec2>> = match c.get(3, "uv") {
        None | Some(Value::None) => None,
        Some(_) => Some(rows::<2>(c, 3, "uv")?.into_iter().map(DVec2::from).collect()),
    };
    let mesh = subdivide(&verts, &faces, levels, SubdivOpts { uv: uv.as_deref(), ..Default::default() }).map_err(failed)?;
    let verts = mesh.verts.clone();
    Ok(fine(Arc::new(mesh), verts))
}

pub fn attr(of: &Handle, name: &str) -> Option<Value> {
    let f = of.of::<Fine>()?;
    match name {
        "verts" => Some(value::rows(&f.verts)),
        "faces" => Some(value::list(f.mesh.faces.iter(), |f| value::list(f, |v| Value::Int(*v as i64)))),
        "face_parent" => Some(of_ints(f.mesh.face_parent.iter().map(|v| *v as i64).collect())),
        "uv" => Some(f.mesh.uv.as_ref().map_or(Value::None, |uv| of_rows(uv.iter().map(|v| v.to_array()).collect()))),
        _ => None,
    }
}

pub fn method(of: &Handle, name: &str, c: &Call) -> Res<Option<Value>> {
    let f = of.of::<Fine>().ok_or_else(|| wrong("a fine mesh is needed"))?;
    let moved = || f.mesh.apply(&points(c, 0, "a")?, false).map_err(failed);
    Ok(Some(match name {
        "moved" => value::rows(&moved()?),
        "fitted" => fine(f.mesh.clone(), moved()?),
        "mean" => {
            let a = array(c, 0, "a")?;
            let wide = a.shape().get(1).copied().unwrap_or(1);
            let v = a.to_floats();
            let mut out = Vec::new();
            for k in 0..wide {
                let column: Vec<f64> = v.iter().skip(k).step_by(wide).copied().collect();
                let fine = f.mesh.apply(&column, true).map_err(failed)?;
                out.resize(fine.len() * wide, 0.0);
                fine.iter().enumerate().for_each(|(i, v)| out[i * wide + k] = *v);
            }
            let n = f.verts.len();
            Array::floats(out, &[n, wide]).value()
        }
        _ => return Ok(None),
    }))
}
