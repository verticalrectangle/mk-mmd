//! The C interface Python calls in-process (`mkmmd/native/rig.py`, ctypes): scenes, the evaluator sampled on many
//! frames at once, F-curves evaluated without a scene.
//!
//! Conventions of the boundary:
//! - Every function returns a status: [`OK`], [`ERR`] (an `Err`), [`PANIC`] (a Rust panic, caught: none crosses the
//!   boundary). [`mkr_rig_last_error`] gives the message of the calling thread's last failure.
//! - Handles are opaque pointers the caller frees with their `_free` function, once.
//! - Arrays are the caller's, C-contiguous, native-endian (little); their lengths are arguments. A scene made by
//!   [`mkr_rig_open_parts`] BORROWS its key arrays (no copy): the caller keeps them alive and unchanged until the scene
//!   and every sampler of it are freed (the binding holds references).
//! - Matrices are written as the crate's files hold them: 16 numbers in row-major order.
//! - Text in is UTF-8 with its length; text out is a NUL-terminated string owned by its handle (or the thread, for
//!   errors), valid until the handle is freed (the next failure).
//!
//! This is the one module with `unsafe`: raw pointers from the caller, and a sampler that keeps its scene alive beside
//! the evaluator borrowing it.
//!
//! A sampler (a request: objects' world matrices, armatures' bones, shape key datablocks' values, objects'
//! `hide_render`, animated property slots) is built once ([`mkr_rig_sampler`]: the evaluator, scoped to the matrices
//! asked when only matrices are asked, else whole) and evaluates any number of frame lists on all cores
//! ([`mkr_rig_sample`]). Its outputs, in order: the objects `[F, N, 16]` f64, each armature `[F, B, 16]` f64, each
//! shape key datablock `[F, K]` f64, `hide_render` `[F, N]` u8, the slots `[F, S]` f64; [`mkr_rig_sampler_info`]
//! describes them (JSON), with the evaluator's `Unsupported` lines.

use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::eval::{Evaluator, Scope};
use crate::fcurve::{Curve, Extrapolation, Interpolation, Key, ValueKind};
use crate::math::rows_mat4;
use crate::scene::{self, Keys, Scene, Shared};

pub const OK: i32 = 0;
pub const ERR: i32 = 1;
pub const PANIC: i32 = 2;

/// Bumped when a signature or a layout of this interface changes; the binding refuses another.
pub const ABI_VERSION: u32 = 1;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

fn set_error(msg: String) {
    let c = CString::new(msg.replace('\0', "\\0")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

/// Runs `f`, turning its `Err` and any panic into a status and the thread's last error.
fn guard(f: impl FnOnce() -> Result<()>) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => OK,
        Ok(Err(e)) => {
            set_error(format!("{e:#}"));
            ERR
        }
        Err(p) => {
            let what = p
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| p.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "a panic".into());
            set_error(format!("mkr-rig panicked: {what}"));
            PANIC
        }
    }
}

/// A slice of the caller's memory (`len` 0 takes any pointer, null too).
unsafe fn slice<'a, T>(ptr: *const T, len: usize, what: &str) -> Result<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    ensure!(!ptr.is_null(), "{what}: a null pointer for {len} items");
    ensure!(ptr.is_aligned(), "{what}: a pointer not aligned for its type");
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

unsafe fn text<'a>(ptr: *const u8, len: usize, what: &str) -> Result<&'a str> {
    std::str::from_utf8(unsafe { slice(ptr, len, what)? }).with_context(|| format!("{what}: not UTF-8"))
}

#[unsafe(no_mangle)]
pub extern "C" fn mkr_rig_abi_version() -> u32 {
    ABI_VERSION
}

/// The calling thread's last error message (empty before any).
#[unsafe(no_mangle)]
pub extern "C" fn mkr_rig_last_error() -> *const c_char {
    LAST_ERROR.with(|e| e.borrow().as_ptr())
}

/// A pointer written by `out` arguments.
unsafe fn put<T>(out: *mut *mut T, v: T) -> Result<()> {
    ensure!(!out.is_null(), "a null pointer for the result");
    unsafe { *out = Box::into_raw(Box::new(v)) };
    Ok(())
}

// --- Scenes -------------------------------------------------------------------------------------------------------

/// A scene, shared with its samplers.
pub struct SceneHandle {
    scene: Arc<Scene>,
}

/// The caller's memory as a scene array: the caller keeps it alive (module doc).
struct Foreign<T> {
    ptr: *const T,
    len: usize,
}

// The memory is the caller's, immutable while shared (the contract of `mkr_rig_open_parts`).
unsafe impl<T: Sync> Send for Foreign<T> {}
unsafe impl<T: Sync> Sync for Foreign<T> {}

impl<T> AsRef<[T]> for Foreign<T> {
    fn as_ref(&self) -> &[T] {
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    }
}

unsafe fn foreign<T: Sync + Send + 'static>(ptr: *const T, len: usize, what: &str) -> Result<Shared<T>> {
    unsafe { slice(ptr, len, what)? };
    Ok(Shared::new(Foreign { ptr, len }))
}

/// Reads the scene file in `dir` (`dir_len` bytes of UTF-8).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_open(dir: *const u8, dir_len: usize, out: *mut *mut SceneHandle) -> i32 {
    guard(|| {
        let dir = unsafe { text(dir, dir_len, "open: the folder")? };
        let scene = Scene::read(dir)?;
        unsafe { put(out, SceneHandle { scene: Arc::new(scene) }) }
    })
}

/// A scene from `scene.json`'s text and its five key arrays in memory, borrowed: `frame`, `value` (`n_keys` f32),
/// `interp` (`n_keys` u8), `ext_f32` (`n_ext` rows of 7 f32), `ext_u8` (`n_ext` rows of 3 u8). `dir`: the folder the
/// scene's relative paths are of (`dir_len` 0: none).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_open_parts(
    json: *const u8,
    json_len: usize,
    dir: *const u8,
    dir_len: usize,
    frame: *const f32,
    value: *const f32,
    interp: *const u8,
    n_keys: usize,
    ext_f32: *const f32,
    ext_u8: *const u8,
    n_ext: usize,
    out: *mut *mut SceneHandle,
) -> i32 {
    guard(|| {
        let json = unsafe { slice(json, json_len, "open_parts: the json")? };
        let dir = unsafe { text(dir, dir_len, "open_parts: the folder")? };
        let keys = Keys {
            frame: unsafe { foreign(frame, n_keys, "open_parts: key_frame")? },
            value: unsafe { foreign(value, n_keys, "open_parts: key_value")? },
            interp: unsafe { foreign(interp, n_keys, "open_parts: key_interp")? },
            ext_f32: unsafe { foreign(ext_f32 as *const [f32; 7], n_ext, "open_parts: key_ext_f32")? },
            ext_u8: unsafe { foreign(ext_u8 as *const [u8; 3], n_ext, "open_parts: key_ext_u8")? },
        };
        let scene = Scene::from_json(Path::new(dir), json, keys)?;
        unsafe { put(out, SceneHandle { scene: Arc::new(scene) }) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_scene_free(scene: *mut SceneHandle) {
    if !scene.is_null() {
        drop(unsafe { Box::from_raw(scene) });
    }
}

// --- Sampling ------------------------------------------------------------------------------------------------------

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
struct Request {
    /// Objects whose `matrix_world` is wanted.
    objects: Vec<String>,
    /// Armature objects and their bones (`null`: all, in the armature's order).
    armatures: Vec<ArmatureRequest>,
    /// Shape key datablocks (`bpy.data.shape_keys` names): their blocks' values.
    shape_keys: Vec<String>,
    /// Objects whose `hide_render` is wanted.
    hide_render: Vec<String>,
    slots: Vec<SlotRequest>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ArmatureRequest {
    name: String,
    #[serde(default)]
    bones: Option<Vec<String>>,
}

/// An animated or driven property: its datablock (`bpy.data.<collection>[name]`, `embedded`: its node tree), its
/// data path from there and array index.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SlotRequest {
    collection: String,
    name: String,
    #[serde(default)]
    embedded: Option<String>,
    path: String,
    #[serde(default)]
    index: usize,
}

/// What one output is: where in the frame its values come from.
enum Out {
    Objects(Vec<usize>),
    Bones { arm: usize, bones: Vec<usize> },
    ShapeKeys { key: usize, len: usize },
    HideRender(Vec<usize>),
    Slots(Vec<usize>),
}

impl Out {
    /// Scalars a frame (u8 for `HideRender`, f64 otherwise).
    fn row(&self) -> usize {
        match self {
            Out::Objects(o) => 16 * o.len(),
            Out::Bones { bones, .. } => 16 * bones.len(),
            Out::ShapeKeys { len, .. } => *len,
            Out::HideRender(o) | Out::Slots(o) => o.len(),
        }
    }
}

pub struct Sampler {
    // Declared before `_scene`: dropped first, while the scene it borrows lives.
    ev: Evaluator<'static>,
    outs: Vec<Out>,
    info: CString,
    _scene: Arc<Scene>,
}

fn object_index(scene: &Scene, name: &str) -> Result<usize> {
    scene.objects.iter().position(|o| o.name == name).ok_or_else(|| anyhow!("sample: no object '{name}'"))
}

impl Sampler {
    fn new(scene: Arc<Scene>, req: &Request, strict: bool) -> Result<Sampler> {
        // SAFETY: the evaluator borrows the scene the `Arc` keeps alive; `ev` is dropped before `_scene`.
        let sc: &'static Scene = unsafe { &*Arc::as_ptr(&scene) };
        // Shape keys and `hide_render` are the whole evaluator's outputs; matrices and slots alone are a scope's.
        let scoped = req.shape_keys.is_empty() && req.hide_render.is_empty();
        let resolve = |anim: &crate::anim::Animation| -> Result<(Vec<usize>, Vec<String>)> {
            let mut slots = Vec::new();
            let mut names = Vec::new();
            for s in &req.slots {
                let owner = scene::Owner { collection: s.collection.clone(), name: s.name.clone(), embedded: s.embedded.clone() };
                let label = format!("{}['{}']{} {}[{}]", s.collection, s.name, s.embedded.as_deref().map(|e| format!(".{e}")).unwrap_or_default(), s.path, s.index);
                let i = anim.slot(&owner, &s.path, s.index).ok_or_else(|| {
                    anyhow!("sample: nothing animates or drives {label} (its stored value holds: read it from the scene)")
                })?;
                slots.push(i);
                names.push(label);
            }
            Ok((slots, names))
        };
        let (ev, (slots, slot_names)) = if scoped {
            // The slots' indices come from the store before the scope is cut (the whole store's layout).
            let found = if req.slots.is_empty() { Default::default() } else { resolve(&crate::anim::Animation::new(sc)?)? };
            let mut scope = Scope { objects: req.objects.clone(), slots: found.0.clone(), ..Scope::default() };
            for a in &req.armatures {
                match &a.bones {
                    None => scope.armatures.push(a.name.clone()),
                    Some(bs) => scope.bones.extend(bs.iter().map(|b| (a.name.clone(), b.clone()))),
                }
            }
            (Evaluator::scoped(sc, strict, &scope)?, found)
        } else {
            let ev = Evaluator::new(sc, strict)?;
            let found = resolve(ev.anim())?;
            (ev, found)
        };
        let layout = ev.layout();
        let mut outs = Vec::new();
        let mut info = Vec::new();
        if !req.objects.is_empty() {
            let o = req.objects.iter().map(|n| object_index(sc, n)).collect::<Result<Vec<_>>>()?;
            let ik: Vec<bool> = o.iter().map(|&i| ev.ik_objects()[i]).collect();
            info.push(json!({"kind": "objects", "names": req.objects, "shape": [o.len(), 4, 4], "dtype": "float64", "ik": ik}));
            outs.push(Out::Objects(o));
        }
        for a in &req.armatures {
            let o = object_index(sc, &a.name)?;
            let arm = layout
                .armatures
                .iter()
                .position(|&x| x == o)
                .ok_or_else(|| anyhow!("sample: '{}' is not an armature of the scene", a.name))?;
            let pose = sc.objects[o].pose.as_ref().ok_or_else(|| anyhow!("sample: '{}' has no pose", a.name))?;
            let bones: Vec<usize> = match &a.bones {
                None => (0..pose.bones.len()).collect(),
                Some(bs) => bs
                    .iter()
                    .map(|b| {
                        pose.bones
                            .iter()
                            .position(|p| &p.name == b)
                            .ok_or_else(|| anyhow!("sample: armature '{}' has no bone '{b}'", a.name))
                    })
                    .collect::<Result<_>>()?,
            };
            let names: Vec<&str> = bones.iter().map(|&b| pose.bones[b].name.as_str()).collect();
            let ik: Vec<bool> = bones.iter().map(|&b| ev.ik_bones()[arm][b]).collect();
            info.push(json!({"kind": "bones", "name": a.name, "names": names, "shape": [bones.len(), 4, 4],
                "dtype": "float64", "ik": ik}));
            outs.push(Out::Bones { arm, bones });
        }
        if !req.shape_keys.is_empty() {
            let blank = ev.new_frame();
            for name in &req.shape_keys {
                let key = sc
                    .shape_keys
                    .iter()
                    .position(|k| &k.name == name)
                    .ok_or_else(|| anyhow!("sample: no shape key datablock '{name}'"))?;
                let len = blank.shape_keys[key].len();
                let names: Vec<&str> = sc.shape_keys[key].blocks.iter().map(|b| b.name.as_str()).collect();
                ensure!(names.len() == len, "sample: '{name}' has {} blocks, the evaluator {len}", names.len());
                info.push(json!({"kind": "shape_keys", "name": name, "names": names, "shape": [len], "dtype": "float64"}));
                outs.push(Out::ShapeKeys { key, len });
            }
        }
        if !req.hide_render.is_empty() {
            let o = req.hide_render.iter().map(|n| object_index(sc, n)).collect::<Result<Vec<_>>>()?;
            info.push(json!({"kind": "hide_render", "names": req.hide_render, "shape": [o.len()], "dtype": "uint8"}));
            outs.push(Out::HideRender(o));
        }
        if !req.slots.is_empty() {
            info.push(json!({"kind": "slots", "names": slot_names, "shape": [slots.len()], "dtype": "float64"}));
            outs.push(Out::Slots(slots));
        }
        let unsupported: Vec<String> = ev.unsupported().iter().map(|u| format!("{}: {}", u.what, u.why)).collect();
        let info = json!({"outputs": info, "unsupported": unsupported, "scoped": scoped});
        let info = CString::new(info.to_string())?;
        Ok(Sampler { ev, outs, info, _scene: scene })
    }

    /// Every frame into `outs` (one pointer per output, each `frames.len() * row` scalars).
    fn sample(&self, frames: &[f64], outs: &[SyncPtr]) -> Result<()> {
        let ev = &self.ev;
        let threads = rayon::current_num_threads().max(1);
        // Runs of consecutive frames (the key cursors walk forward), several per thread to balance.
        let run = frames.len().div_ceil(threads * 4).max(1);
        frames.par_chunks(run).enumerate().try_for_each(|(c, chunk)| -> Result<()> {
            let (mut st, mut fr) = (ev.state(), ev.new_frame());
            for (j, &f) in chunk.iter().enumerate() {
                let fi = c * run + j;
                ev.eval_with(&mut st, f, &mut fr)?;
                for (o, p) in self.outs.iter().zip(outs) {
                    let at = fi * o.row();
                    // SAFETY: frame `fi`'s row of each output, written by this frame only; lengths checked by the caller.
                    match o {
                        Out::HideRender(objs) => {
                            let row = unsafe { std::slice::from_raw_parts_mut((p.0 as *mut u8).add(at), objs.len()) };
                            for (r, &i) in row.iter_mut().zip(objs) {
                                *r = fr.hide_render[i] as u8;
                            }
                        }
                        _ => {
                            let row = unsafe { std::slice::from_raw_parts_mut((p.0 as *mut f64).add(at), o.row()) };
                            match o {
                                Out::Objects(objs) => {
                                    for (r, &i) in row.chunks_exact_mut(16).zip(objs) {
                                        r.copy_from_slice(&rows_mat4(&fr.matrix_world[i]));
                                    }
                                }
                                Out::Bones { arm, bones } => {
                                    for (r, &b) in row.chunks_exact_mut(16).zip(bones) {
                                        r.copy_from_slice(&rows_mat4(&fr.bones[*arm][b]));
                                    }
                                }
                                Out::ShapeKeys { key, .. } => row.copy_from_slice(&fr.shape_keys[*key]),
                                Out::Slots(slots) => {
                                    for (r, &s) in row.iter_mut().zip(slots) {
                                        *r = fr.slots[s];
                                    }
                                }
                                Out::HideRender(_) => unreachable!(),
                            }
                        }
                    }
                }
            }
            Ok(())
        })
    }
}

#[derive(Clone, Copy)]
struct SyncPtr(*mut u8);
// Each frame writes its own rows only (`Sampler::sample`).
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

/// A sampler of `scene` for a request (JSON: `{"objects": [names], "armatures": [{"name", "bones": [names] | null}],
/// "shape_keys": [datablock names], "hide_render": [object names], "slots": [{"collection", "name", "embedded",
/// "path", "index"}]}`, every key optional). `strict`: the evaluator's first `Unsupported` is an error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_sampler(
    scene: *const SceneHandle,
    request: *const u8,
    request_len: usize,
    strict: bool,
    out: *mut *mut Sampler,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "sampler: a null scene");
        let scene = unsafe { &*scene }.scene.clone();
        let req: Request = serde_json::from_str(unsafe { text(request, request_len, "sampler: the request")? })
            .context("sampler: the request")?;
        let s = Sampler::new(scene, &req, strict)?;
        unsafe { put(out, s) }
    })
}

/// The sampler's outputs (JSON: `{"outputs": [{"kind", "name"?, "names", "shape" (a frame's), "dtype", "ik"?}],
/// "unsupported": [lines], "scoped"}`), owned by the sampler.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_sampler_info(sampler: *const Sampler) -> *const c_char {
    if sampler.is_null() {
        return c"".as_ptr();
    }
    unsafe { &*sampler }.info.as_ptr()
}

/// Evaluates `n_frames` frames into the sampler's outputs: `outs[i]` points at `n_frames` times output `i`'s scalars
/// a frame, and `lens[i]` says how many it holds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_sample(
    sampler: *const Sampler,
    frames: *const f64,
    n_frames: usize,
    outs: *const *mut u8,
    lens: *const usize,
    n_outs: usize,
) -> i32 {
    guard(|| {
        ensure!(!sampler.is_null(), "sample: a null sampler");
        let s = unsafe { &*sampler };
        let frames = unsafe { slice(frames, n_frames, "sample: frames")? };
        let ptrs = unsafe { slice(outs, n_outs, "sample: outputs")? };
        let lens = unsafe { slice(lens, n_outs, "sample: output lengths")? };
        ensure!(n_outs == s.outs.len(), "sample: {n_outs} outputs given, the sampler writes {}", s.outs.len());
        let mut sync = Vec::with_capacity(n_outs);
        for (i, ((o, &p), &len)) in s.outs.iter().zip(ptrs).zip(lens).enumerate() {
            let want = o.row() * frames.len();
            ensure!(len == want, "sample: output {i} holds {len} scalars, {} frames need {want}", frames.len());
            let align = if matches!(o, Out::HideRender(_)) { 1 } else { 8 };
            ensure!(want == 0 || (!p.is_null() && (p as usize) % align == 0), "sample: output {i}: a null or misaligned pointer");
            sync.push(SyncPtr(p));
        }
        s.sample(frames, &sync)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_sampler_free(sampler: *mut Sampler) {
    if !sampler.is_null() {
        drop(unsafe { Box::from_raw(sampler) });
    }
}

// --- Curves without a scene ----------------------------------------------------------------------------------------

/// `flags`: bit 0 discrete (boolean, enum), bit 1 integer (`fcurve::ValueKind`).
pub const DISCRETE: u8 = 1;
pub const INTEGER: u8 = 2;

/// One curve's keys as the caller gives them.
struct CurveIn<'a> {
    frame: &'a [f64],
    value: &'a [f64],
    interp: &'a [u8],
    /// Per key: left handle x, y, right handle x, y.
    handles: Option<&'a [[f64; 4]]>,
    extrapolation: u8,
    flags: u8,
}

impl CurveIn<'_> {
    fn curve(&self) -> Result<Curve> {
        let keys = (0..self.frame.len())
            .map(|i| {
                let interpolation = match scene::Interp::from_code(self.interp[i])? {
                    scene::Interp::Constant => Interpolation::Constant,
                    scene::Interp::Linear => Interpolation::Linear,
                    scene::Interp::Bezier => Interpolation::Bezier,
                    e => bail!("fcurve: keyframe interpolation {e:?} (an easing) is not implemented"),
                };
                let h = match self.handles {
                    Some(h) => h[i],
                    None if interpolation == Interpolation::Bezier => bail!("a Bezier key without handles"),
                    None => [self.frame[i], self.value[i], self.frame[i], self.value[i]],
                };
                Ok(Key { frame: self.frame[i], value: self.value[i], left: [h[0], h[1]], right: [h[2], h[3]], interpolation })
            })
            .collect::<Result<Vec<_>>>()?;
        let extrapolation = match self.extrapolation {
            0 => Extrapolation::Constant,
            1 => Extrapolation::Linear,
            e => bail!("unknown extrapolation code {e} (0 CONSTANT, 1 LINEAR)"),
        };
        ensure!(self.flags & !(DISCRETE | INTEGER) == 0, "unknown flags {:#x}", self.flags);
        let kind = ValueKind { discrete: self.flags & DISCRETE != 0, integer: self.flags & INTEGER != 0 };
        Curve::new(keys, extrapolation, kind, &[])
    }

    fn eval(&self, at: &[f64], out: &mut [f64]) -> Result<()> {
        let c = self.curve()?;
        if at.windows(2).all(|w| w[0] <= w[1]) {
            c.sample(at, out);
        } else {
            for (o, &f) in out.iter_mut().zip(at) {
                *o = c.eval(f);
            }
        }
        Ok(())
    }
}

/// Offsets `[C + 1]` from 0, non-decreasing, ending at `total`.
fn check_offsets(o: &[u64], total: usize, what: &str) -> Result<()> {
    ensure!(o.first() == Some(&0), "{what}: offsets must start at 0");
    ensure!(o.windows(2).all(|w| w[0] <= w[1]), "{what}: offsets must not decrease");
    ensure!(*o.last().unwrap() as usize == total, "{what}: offsets end at {}, the arrays hold {total}", o.last().unwrap());
    Ok(())
}

/// Many curves at once, in parallel. Curve `c`'s keys are `key_start[c]..key_start[c + 1]` (`key_start`: `[C + 1]`
/// u64) of `frame`, `value` (f64), `interp` (u8, Blender's codes: 0 constant, 1 linear, 2 Bezier; an easing is an
/// error) and `handles` (`[N, 4]` f64: left x, y, right x, y; null when no key is Bezier); `extrapolation` (`[C]`: 0
/// constant, 1 linear) and `flags` (`[C]`: [`DISCRETE`], [`INTEGER`]). The frames to evaluate at: with `sample_start`
/// (`[C + 1]` u64) curve `c`'s are `at[sample_start[c]..sample_start[c + 1]]` and its values go to the same range of
/// `out`; with `sample_start` null every curve is evaluated at all `n_at` frames of `at` into `out[c * n_at..]`
/// (`out`: `[C, n_at]`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_curves_eval(
    n_curves: usize,
    key_start: *const u64,
    frame: *const f64,
    value: *const f64,
    interp: *const u8,
    handles: *const f64,
    extrapolation: *const u8,
    flags: *const u8,
    sample_start: *const u64,
    at: *const f64,
    n_at: usize,
    out: *mut f64,
    n_out: usize,
) -> i32 {
    guard(|| {
        let ks = unsafe { slice(key_start, n_curves + 1, "curves: key_start")? };
        let n = *ks.last().unwrap() as usize;
        check_offsets(ks, n, "curves: key_start")?;
        let frame = unsafe { slice(frame, n, "curves: frames")? };
        let value = unsafe { slice(value, n, "curves: values")? };
        let interp = unsafe { slice(interp, n, "curves: interpolation")? };
        let handles = if handles.is_null() { None } else { Some(unsafe { slice(handles as *const [f64; 4], n, "curves: handles")? }) };
        let extrapolation = unsafe { slice(extrapolation, n_curves, "curves: extrapolation")? };
        let flags = unsafe { slice(flags, n_curves, "curves: flags")? };
        let at = unsafe { slice(at, n_at, "curves: frames to evaluate at")? };
        let ss = if sample_start.is_null() {
            None
        } else {
            let ss = unsafe { slice(sample_start, n_curves + 1, "curves: sample_start")? };
            check_offsets(ss, n_at, "curves: sample_start")?;
            Some(ss)
        };
        let want = if ss.is_some() { n_at } else { n_at * n_curves };
        ensure!(n_out == want, "curves: out holds {n_out}, the curves' values are {want}");
        ensure!(want == 0 || (!out.is_null() && out.is_aligned()), "curves: a null or misaligned out");
        let out = SyncPtr(out as *mut u8);
        let range = |o: &[u64], c: usize| o[c] as usize..o[c + 1] as usize;
        (0..n_curves).into_par_iter().with_min_len(64).try_for_each(|c| {
            let k = range(ks, c);
            let cin = CurveIn {
                frame: &frame[k.clone()],
                value: &value[k.clone()],
                interp: &interp[k.clone()],
                handles: handles.map(|h| &h[k.clone()]),
                extrapolation: extrapolation[c],
                flags: flags[c],
            };
            let s = match ss {
                Some(ss) => range(ss, c),
                None => c * n_at..(c + 1) * n_at,
            };
            let o = out;
            // SAFETY: curve `c`'s range of `out`, disjoint from every other curve's (offsets checked).
            let dst = unsafe { std::slice::from_raw_parts_mut((o.0 as *mut f64).add(s.start), s.len()) };
            let src = if ss.is_some() { &at[s] } else { at };
            cin.eval(src, dst).with_context(|| format!("curve {c}"))
        })
    })
}

/// One curve (`n_keys` keys, as [`mkr_rig_curves_eval`]'s) at `n_at` frames into `out` (`n_at`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_curve_eval(
    n_keys: usize,
    frame: *const f64,
    value: *const f64,
    interp: *const u8,
    handles: *const f64,
    extrapolation: u8,
    flags: u8,
    at: *const f64,
    n_at: usize,
    out: *mut f64,
) -> i32 {
    guard(|| {
        let cin = CurveIn {
            frame: unsafe { slice(frame, n_keys, "curve: frames")? },
            value: unsafe { slice(value, n_keys, "curve: values")? },
            interp: unsafe { slice(interp, n_keys, "curve: interpolation")? },
            handles: if handles.is_null() { None } else { Some(unsafe { slice(handles as *const [f64; 4], n_keys, "curve: handles")? }) },
            extrapolation,
            flags,
        };
        let at = unsafe { slice(at, n_at, "curve: frames to evaluate at")? };
        ensure!(n_at == 0 || (!out.is_null() && out.is_aligned()), "curve: a null or misaligned out");
        let out = if n_at == 0 { &mut [][..] } else { unsafe { std::slice::from_raw_parts_mut(out, n_at) } };
        cin.eval(at, out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;
    use std::ptr::{null, null_mut};

    fn last_error() -> String {
        unsafe { CStr::from_ptr(mkr_rig_last_error()) }.to_string_lossy().into_owned()
    }

    #[test]
    fn a_panic_is_a_status_and_a_message() {
        assert_eq!(guard(|| panic!("boom")), PANIC);
        assert!(last_error().contains("boom"), "{}", last_error());
        assert_eq!(guard(|| bail!("named")), ERR);
        assert_eq!(last_error(), "named");
    }

    #[test]
    fn curves_one_and_many() {
        // Two linear keys and a constant one; frames out of order go through `eval`.
        let (fr, va, ip) = ([1.0, 3.0, 5.0], [0.0, 2.0, 7.0], [1u8, 0, 0]);
        let at = [2.0, 0.0, 4.0, 6.0];
        let mut one = [0.0; 4];
        let s = unsafe { mkr_rig_curve_eval(3, fr.as_ptr(), va.as_ptr(), ip.as_ptr(), null(), 0, 0, at.as_ptr(), 4, one.as_mut_ptr()) };
        assert_eq!(s, OK, "{}", last_error());
        assert_eq!(one, [1.0, 0.0, 2.0, 7.0]);
        let ks = [0u64, 3, 6];
        let (fr2, va2, ip2) = ([fr, fr].concat(), [va, va].concat(), [ip, ip].concat());
        let mut many = [0.0; 8];
        let s = unsafe {
            mkr_rig_curves_eval(2, ks.as_ptr(), fr2.as_ptr(), va2.as_ptr(), ip2.as_ptr(), null(), [0u8, 1].as_ptr(),
                [0u8, INTEGER].as_ptr(), null(), at.as_ptr(), 4, many.as_mut_ptr(), 8)
        };
        assert_eq!(s, OK, "{}", last_error());
        // The second: linear extrapolation from a linear first key, rounded half up.
        assert_eq!(many, [1.0, 0.0, 2.0, 7.0, 1.0, -1.0, 2.0, 7.0]);
        let s = unsafe { mkr_rig_curve_eval(3, fr.as_ptr(), va.as_ptr(), [2u8, 2, 2].as_ptr(), null(), 0, 0, at.as_ptr(), 4, one.as_mut_ptr()) };
        assert_eq!(s, ERR);
        assert!(last_error().contains("without handles"), "{}", last_error());
    }

    #[test]
    fn a_scene_sampled() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/eval/cross_armature/scene");
        let mut sc = null_mut();
        assert_eq!(unsafe { mkr_rig_open(dir.as_ptr(), dir.len(), &mut sc) }, OK, "{}", last_error());
        let req = r#"{"objects": ["Look"], "armatures": [{"name": "RigB", "bones": null}]}"#;
        let mut sm = null_mut();
        assert_eq!(unsafe { mkr_rig_sampler(sc, req.as_ptr(), req.len(), true, &mut sm) }, OK, "{}", last_error());
        let info: serde_json::Value = serde_json::from_str(&unsafe { CStr::from_ptr(mkr_rig_sampler_info(sm)) }.to_string_lossy()).unwrap();
        assert_eq!(info["outputs"][1]["names"], json!(["body", "neck"]));
        let frames = [1.0, 5.5, 9.0];
        let (mut objs, mut bones) = (vec![0.0; 3 * 16], vec![0.0; 3 * 2 * 16]);
        let outs = [objs.as_mut_ptr() as *mut u8, bones.as_mut_ptr() as *mut u8];
        let s = unsafe { mkr_rig_sample(sm, frames.as_ptr(), 3, outs.as_ptr(), [48usize, 96].as_ptr(), 2) };
        assert_eq!(s, OK, "{}", last_error());
        // The same frame alone, by the evaluator directly.
        let scene = Scene::read(dir).unwrap();
        let ev = Evaluator::new(&scene, true).unwrap();
        let mut f = ev.new_frame();
        ev.eval(5.5, &mut f).unwrap();
        let look = scene.objects.iter().position(|o| o.name == "Look").unwrap();
        assert_eq!(objs[16..32], rows_mat4(&f.matrix_world[look]));
        let s = unsafe { mkr_rig_sample(sm, frames.as_ptr(), 3, outs.as_ptr(), [48usize, 95].as_ptr(), 2) };
        assert_eq!(s, ERR);
        assert!(last_error().contains("output 1 holds 95"), "{}", last_error());
        let bad = r#"{"objects": ["nope"]}"#;
        assert_eq!(unsafe { mkr_rig_sampler(sc, bad.as_ptr(), bad.len(), false, &mut sm) }, ERR);
        unsafe {
            mkr_rig_sampler_free(sm);
            mkr_rig_scene_free(sc);
        }
    }
}
