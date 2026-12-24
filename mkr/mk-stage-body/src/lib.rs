//! The stages that move the cast: pose, moves, motion, flight, perform.

pub mod flight;
pub mod motion;
pub mod moves;
pub mod perform;
pub mod pose;
mod read;

/// A number of an object's own that can be keyed; a new one is any number, 0 where nothing plays it.
fn own_number(sc: &mut mk_scene::Scene, ob: mk_scene::ObjectId, name: &str, v: f64) {
    let most = f64::from(f32::MAX);
    let o = sc.edit(ob);
    if !o.custom.0.contains_key(name) {
        o.custom_ranges.insert(name.into(), [-most, most]);
        o.custom_defaults.0.set(name, 0.0);
    }
    o.custom.0.set(name, v);
}
