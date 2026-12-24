//! Freezes (`[[freeze]]`, docs/design.md: Shots: Freezes; `freeze`, `freeze`): on a frame
//! inside a window `[f0, f1)` Blender's bake sets the scene to `f0` and writes onto every camera object and its data
//! the values its own action has on the real frame, so the world holds and the cameras go on. [`Frozen`] is that
//! rule over any [`Frames`]: a held frame is the world's frame `f0` (evaluated once per window and thread, then
//! copied) with each camera's matrix, `hide_render`, data fields and slots taken from the real frame. `Frame::frame`
//! is the world's frame (Blender's `frame_current`: a Mesh Cache's scene time); the clock (the clip's live frames
//! and keys) is the frame asked for. A camera whose values the world could reach (a parent, constraints, drivers,
//! NLA strips, an action influence other than 1) is an `Err`: Blender writes only its action's values there.

use anyhow::{bail, Result};

use super::source::Frames;
use crate::frame::{Frame, Layout};
use crate::scene::Scene;

/// The frame the world is evaluated at on `frame`: the start of the window it falls in, else the frame itself
/// (`freeze.source`).
fn source(windows: &[[f64; 2]], frame: f64) -> f64 {
    windows.iter().find(|w| w[0] <= frame && frame < w[1]).map_or(frame, |w| w[0])
}

/// `inner`'s frames with the world held in `windows` (Blender frames `[f0, f1)`, as bake.json's `freezes`).
pub struct Frozen<'a, F> {
    inner: &'a F,
    windows: Vec<[f64; 2]>,
    /// The camera objects (scene index).
    objects: Vec<usize>,
    /// The slots their animation writes (the object's and its data's).
    slots: Vec<usize>,
}

/// A thread's scratch: the inner frames' own, the real frame's values, and the world's frame last evaluated.
pub struct State<S> {
    inner: S,
    clock: Frame,
    world: Frame,
    at: Option<f64>,
}

impl<'a, F: Frames> Frozen<'a, F> {
    /// `slots`: the property store's slots (`Animation::slots`) the frames' `slots` follow, empty without one. With no
    /// `windows` they are `inner`'s frames as they are.
    pub fn new(inner: &'a F, scene: &Scene, slots: &[crate::anim::Slot], windows: Vec<[f64; 2]>) -> Result<Frozen<'a, F>> {
        if windows.is_empty() {
            return Ok(Frozen { inner, windows, objects: Vec::new(), slots: Vec::new() });
        }
        let layout = inner.layout();
        let objects = layout.cameras.clone();
        let mut owners = Vec::new();
        for &o in &objects {
            let ob = &scene.objects[o];
            if ob.parent.is_some() {
                bail!("freeze: camera '{}' has a parent (its matrix would mix the held world with its own keys)", ob.name);
            }
            if !ob.constraints.is_empty() {
                bail!("freeze: camera '{}' has constraints (its matrix would mix the held world with its own keys)", ob.name);
            }
            for (coll, name) in [("objects", Some(&ob.name)), ("cameras", ob.data.as_ref())] {
                let Some(name) = name else { continue };
                for (i, ad) in scene.anim.iter().enumerate() {
                    if ad.owner.collection != coll || &ad.owner.name != name || ad.owner.embedded.is_some() {
                        continue;
                    }
                    if !ad.drivers.is_empty() || !ad.nla_tracks.is_empty() || ad.action_influence != 1.0 {
                        bail!(
                            "freeze: camera '{}': its {coll} animation is not its action alone (drivers, NLA strips or \
                             an influence: Blender holds only the action's values on the real frame)",
                            ob.name
                        );
                    }
                    owners.push(i);
                }
            }
        }
        let slots = slots.iter().enumerate().filter(|(_, s)| owners.contains(&s.owner)).map(|(i, _)| i).collect();
        Ok(Frozen { inner, windows, objects, slots })
    }
}

impl<F: Frames> Frames for Frozen<'_, F> {
    type State = State<F::State>;

    fn layout(&self) -> &Layout {
        self.inner.layout()
    }

    fn new_frame(&self) -> Frame {
        self.inner.new_frame()
    }

    fn state(&self) -> Self::State {
        State { inner: self.inner.state(), clock: self.inner.new_frame(), world: self.inner.new_frame(), at: None }
    }

    fn beside(&self, frames: &[f64]) -> Result<Vec<Vec<u32>>> {
        self.inner.beside(&frames.iter().map(|&f| source(&self.windows, f)).collect::<Vec<_>>())
    }

    fn place(&self, st: &mut Self::State, beside: &[u32], frame: f64, out: &mut Frame) -> Result<()> {
        // in a window the frame's own channels are the real frame's: the held world's are those of its start
        if source(&self.windows, frame) == frame { self.inner.place(&mut st.inner, beside, frame, out) } else { Ok(()) }
    }

    fn frame(&self, st: &mut Self::State, frame: f64, out: &mut Frame) -> Result<()> {
        let w = source(&self.windows, frame);
        if w == frame {
            return self.inner.frame(&mut st.inner, frame, out);
        }
        if st.at != Some(w) {
            self.inner.frame(&mut st.inner, w, &mut st.world)?;
            st.at = Some(w);
        }
        self.inner.frame(&mut st.inner, frame, &mut st.clock)?;
        copy(out, &st.world);
        let c = &st.clock;
        for &o in &self.objects {
            out.matrix_world[o] = c.matrix_world[o];
            out.hide_render[o] = c.hide_render[o];
        }
        out.cameras.copy_from_slice(&c.cameras);
        for &s in &self.slots {
            out.slots[s] = c.slots[s];
        }
        Ok(())
    }
}

/// `src`'s values into `out` (a frame of the same layout), nothing allocated.
fn copy(out: &mut Frame, src: &Frame) {
    out.frame = src.frame;
    out.matrix_world.copy_from_slice(&src.matrix_world);
    out.hide_render.copy_from_slice(&src.hide_render);
    for (a, b) in out.bones.iter_mut().zip(&src.bones) {
        a.copy_from_slice(b);
    }
    for (a, b) in out.shape_keys.iter_mut().zip(&src.shape_keys) {
        a.copy_from_slice(b);
    }
    out.cameras.copy_from_slice(&src.cameras);
    for (a, b) in out.curves.iter_mut().zip(&src.curves) {
        a.copy_from_slice(b);
    }
    out.influences.copy_from_slice(&src.influences);
    out.slots.copy_from_slice(&src.slots);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::DMat4;

    /// Seeded frames: two objects (object 1 the camera), an armature of two bones, a key block pair, three slots
    /// (slot 2 the camera's): every value of frame `f` a function of `f`.
    struct Seeded(Layout);

    impl Frames for Seeded {
        type State = ();
        fn layout(&self) -> &Layout {
            &self.0
        }
        fn new_frame(&self) -> Frame {
            let (bones, shape_keys) = (vec![vec![DMat4::IDENTITY; 2]], vec![vec![0.0; 2]]);
            Frame { matrix_world: vec![DMat4::IDENTITY; 2], hide_render: vec![false; 2], bones, shape_keys,
                    cameras: vec![[0.0; 6]], slots: vec![0.0; 3], ..Frame::default() }
        }
        fn state(&self) {}
        fn frame(&self, _: &mut (), f: f64, out: &mut Frame) -> Result<()> {
            out.frame = f;
            for (i, m) in out.matrix_world.iter_mut().chain(out.bones.iter_mut().flatten()).enumerate() {
                *m = DMat4::from_scale(glam::DVec3::splat(f + i as f64));
            }
            out.hide_render.copy_from_slice(&[f as i64 % 2 == 0, f as i64 % 3 == 0]);
            out.shape_keys[0].copy_from_slice(&[f, f + 1.0]);
            out.cameras[0] = [f; 6];
            out.slots.copy_from_slice(&[f, f + 1.0, f + 2.0]);
            Ok(())
        }
    }

    #[test]
    fn a_window_holds_the_world_and_the_cameras_go_on() {
        let inner = Seeded(Layout { cameras: vec![1], ..Layout::default() });
        let fz = Frozen { inner: &inner, windows: vec![[10.0, 14.0], [20.0, 21.0]], objects: vec![1], slots: vec![2] };
        let (mut st, mut out, mut world, mut clock) = (fz.state(), fz.new_frame(), inner.new_frame(), inner.new_frame());
        for f in [9.0, 10.0, 12.0, 13.0, 14.0, 20.0, 21.0] {
            fz.frame(&mut st, f, &mut out).unwrap();
            let w = if (10.0..14.0).contains(&f) { 10.0 } else { f };
            inner.frame(&mut (), w, &mut world).unwrap();
            inner.frame(&mut (), f, &mut clock).unwrap();
            assert_eq!(out.frame, w);
            assert_eq!(out.matrix_world, [world.matrix_world[0], clock.matrix_world[1]]);
            assert_eq!(out.hide_render, [world.hide_render[0], clock.hide_render[1]]);
            assert_eq!((&out.bones, &out.shape_keys), (&world.bones, &world.shape_keys));
            assert_eq!(out.cameras, clock.cameras);
            assert_eq!(out.slots, [world.slots[0], world.slots[1], clock.slots[2]]);
        }
    }
}
