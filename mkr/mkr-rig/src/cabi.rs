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
//! - A mesh object's evaluated vertices on many frames ([`mkr_rig_skin`]: `skin::SceneSkin` fed by the scene's whole
//!   evaluator, built once per scene on first need) and a mesh dump's counts ([`mkr_rig_mesh_counts`]).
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
use std::collections::HashMap;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};

use anyhow::{Context, Result, anyhow, bail, ensure};
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::json;

use crate::eval::{Cut, Evaluator, Scope};
use crate::fcurve::{Curve, Extrapolation, Interpolation, Key, ValueKind};
use crate::curvemesh::Tube;
use crate::handles::{self, CurveRange, Ends, HandleType, Smoothing};
use crate::held;
use crate::math::{DMat4, DVec3, mat4_rows, rows_mat4};
use crate::object;
use crate::meshcache::{Mesh, MeshCache, Normals};
use crate::skin::{ArmatureSpec, BoneSpec, ModifierSpec, SceneSkin, Spec as SkinSpec};
use crate::skin::bvh::Bvh;
use crate::scene::{self, Generic, Keys, Scene, Shared};

pub const OK: i32 = 0;
pub const ERR: i32 = 1;
pub const PANIC: i32 = 2;

/// Bumped when a signature or a layout of this interface changes; the binding refuses another.
pub const ABI_VERSION: u32 = 1;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
}

pub(crate) fn set_error(msg: String) {
    let c = CString::new(msg.replace('\0', "\\0")).unwrap_or_default();
    LAST_ERROR.with(|e| *e.borrow_mut() = c);
}

/// Runs `f`, turning its `Err` and any panic into a status and the thread's last error.
pub(crate) fn guard(f: impl FnOnce() -> Result<()>) -> i32 {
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
pub(crate) unsafe fn slice<'a, T>(ptr: *const T, len: usize, what: &str) -> Result<&'a [T]> {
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

/// A scene, shared with its samplers and skins: its current version ([`mkr_rig_scene_set_keys`] makes a new one;
/// samplers and skins move to it on their next call).
pub struct SceneHandle(Arc<Versions>);

struct Versions {
    current: RwLock<Arc<SceneCore>>,
    /// Every version made, while anything still holds it (for [`mkr_rig_scene_oldest_version`]).
    made: Mutex<Vec<(u64, Weak<SceneCore>)>>,
}

impl Versions {
    fn current(&self) -> Arc<SceneCore> {
        self.current.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn push(&self, scene: Scene) -> u64 {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        let version = made.last().map_or(0, |m| m.0 + 1);
        // The version before this one is held until this one's whole evaluator derives from it (one back at most:
        // it lets go of its own).
        let prev = self.current();
        prev.from.lock().unwrap_or_else(|e| e.into_inner()).take();
        let from = Mutex::new(Some(prev));
        let core = Arc::new(SceneCore { whole: OnceLock::new(), settle: OnceLock::new(), cuts: Mutex::default(), scene: Arc::new(scene), version, from, kept: OnceLock::new() });
        made.retain(|(_, w)| w.strong_count() > 0);
        made.push((version, Arc::downgrade(&core)));
        *self.current.write().unwrap_or_else(|e| e.into_inner()) = core;
        version
    }
}

struct SceneCore {
    // Declared before `scene`: dropped first, while the scene it borrows lives.
    /// The whole evaluator (not strict), built on first need ([`mkr_rig_skin`]).
    whole: OnceLock<Evaluator<'static>>,
    /// [`mkr_rig_settle_info`]'s text.
    settle: OnceLock<CString>,
    /// [`mkr_rig_settle_part`]'s cuts of `whole`, by (objects, slots) asked.
    cuts: Mutex<HashMap<(Vec<u32>, Vec<u32>), Arc<Cut>>>,
    scene: Arc<Scene>,
    version: u64,
    /// The version current before this one, until `whole` is built: its whole evaluator and cuts derive this one's
    /// when the change between them allows (`Evaluator::derive`).
    from: Mutex<Option<Arc<SceneCore>>>,
    /// When `whole` derived from `from`'s: that version and how many of its settle_info slots, objects and
    /// variables this version's lists begin with ([`mkr_rig_settle_info_since`]).
    kept: OnceLock<(u64, [usize; 3])>,
}

impl SceneHandle {
    fn new(scene: Scene) -> SceneHandle {
        let core = Arc::new(SceneCore { whole: OnceLock::new(), settle: OnceLock::new(), cuts: Mutex::default(), scene: Arc::new(scene), version: 0, from: Mutex::new(None), kept: OnceLock::new() });
        let made = Mutex::new(vec![(0, Arc::downgrade(&core))]);
        SceneHandle(Arc::new(Versions { current: RwLock::new(core), made }))
    }
}

impl SceneCore {
    fn whole(&self) -> Result<&Evaluator<'static>> {
        if let Some(ev) = self.whole.get() {
            return Ok(ev);
        }
        // SAFETY: the evaluator borrows the scene the `Arc` keeps alive; `whole` is dropped before `scene`.
        let sc: &'static Scene = unsafe { &*Arc::as_ptr(&self.scene) };
        let prev = self.from.lock().unwrap_or_else(|e| e.into_inner()).take();
        let derived = prev.as_ref().and_then(|p| Some((p, p.whole.get()?.derive(sc)?)));
        let ev = match derived {
            Some((p, ev)) => {
                // A cut of the previous evaluator is a cut of the derived one.
                let cuts = p.cuts.lock().unwrap_or_else(|e| e.into_inner()).clone();
                let mut mine = self.cuts.lock().unwrap_or_else(|e| e.into_inner());
                for (k, c) in cuts {
                    mine.entry(k).or_insert(c);
                }
                let _ = self.kept.set((p.version, kept_prefix(sc, &ev, &p.scene, p.whole.get().unwrap())));
                ev
            }
            None => Evaluator::new(sc, false)?,
        };
        // Two threads may both build it: one is kept.
        let _ = self.whole.set(ev);
        Ok(self.whole.get().unwrap())
    }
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
        unsafe { put(out, SceneHandle::new(scene)) }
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
        unsafe { put(out, SceneHandle::new(scene)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_scene_free(scene: *mut SceneHandle) {
    if !scene.is_null() {
        drop(unsafe { Box::from_raw(scene) });
    }
}

/// A new version of the scene whose key arrays are the caller's (`frame`, `value`, `interp` `[n_keys]`; `ext_f32`
/// `[n_ext, 7]`, `ext_u8` `[n_ext, 3]`; borrowed as [`mkr_rig_open_parts`]' are) and whose F-curves
/// `curve_index[c]` (indices into the scene file's `fcurves`) now have the keys `key_start[c]..key_start[c] +
/// key_count[c]` and the handle rows from `ext_start[c]` (-1: none), `flags[c]` ([`DISCRETE`], [`INTEGER`]) and
/// `extrapolation[c]` (0 CONSTANT, 1 LINEAR); every other curve keeps its ranges, which must hold in the new arrays.
/// The structure is the current version's (copied, not parsed); samplers and skins build their evaluators again on
/// their next call. Writes the new version's number.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_scene_set_keys(
    scene: *const SceneHandle,
    frame: *const f32,
    value: *const f32,
    interp: *const u8,
    n_keys: usize,
    ext_f32: *const f32,
    ext_u8: *const u8,
    n_ext: usize,
    n_curves: usize,
    curve_index: *const u32,
    key_start: *const u64,
    key_count: *const u64,
    ext_start: *const i64,
    flags: *const u8,
    extrapolation: *const u8,
    version: *mut u64,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "set_keys: a null scene");
        let versions = &unsafe { &*scene }.0;
        let keys = Keys {
            frame: unsafe { foreign(frame, n_keys, "set_keys: key_frame")? },
            value: unsafe { foreign(value, n_keys, "set_keys: key_value")? },
            interp: unsafe { foreign(interp, n_keys, "set_keys: key_interp")? },
            ext_f32: unsafe { foreign(ext_f32 as *const [f32; 7], n_ext, "set_keys: key_ext_f32")? },
            ext_u8: unsafe { foreign(ext_u8 as *const [u8; 3], n_ext, "set_keys: key_ext_u8")? },
        };
        let ci = unsafe { slice(curve_index, n_curves, "set_keys: curve_index")? };
        let ks = unsafe { slice(key_start, n_curves, "set_keys: key_start")? };
        let kc = unsafe { slice(key_count, n_curves, "set_keys: key_count")? };
        let es = unsafe { slice(ext_start, n_curves, "set_keys: ext_start")? };
        let fl = unsafe { slice(flags, n_curves, "set_keys: flags")? };
        let ex = unsafe { slice(extrapolation, n_curves, "set_keys: extrapolation")? };
        let mut sc: Scene = (*versions.current().scene).clone();
        for c in 0..n_curves {
            let i = ci[c] as usize;
            let nf = sc.fcurves.len();
            let slot = sc.fcurves.get_mut(i).ok_or_else(|| anyhow!("set_keys: F-curve {i} of {nf}"))?;
            // A new record (the versions before keep theirs, and what the store derived from it).
            let mut fc = (**slot).clone();
            fc.keys = [ks[c] as usize, kc[c] as usize];
            fc.ext = match es[c] {
                -1 => None,
                e => Some(usize::try_from(e).map_err(|_| anyhow!("set_keys: curve {c}: ext_start {e}"))?),
            };
            ensure!(fl[c] & !(DISCRETE | INTEGER) == 0, "set_keys: curve {c}: unknown flags {:#x}", fl[c]);
            fc.discrete = Some(fl[c] & DISCRETE != 0);
            fc.integer = Some(fl[c] & INTEGER != 0);
            fc.extrapolation = match ex[c] {
                0 => "CONSTANT".into(),
                1 => "LINEAR".into(),
                e => bail!("set_keys: curve {c}: unknown extrapolation code {e}"),
            };
            *slot = Arc::new(fc);
        }
        // As `Scene::read` checks them: every curve's ranges within the new arrays.
        for (i, fc) in sc.fcurves.iter().enumerate() {
            let [s, n] = fc.keys;
            ensure!(s + n <= n_keys, "set_keys: F-curve {i} '{}' keys {s}..{} of {n_keys}", fc.data_path, s + n);
            if let Some(e) = fc.ext {
                ensure!(e + n <= n_ext, "set_keys: F-curve {i} '{}' handle rows {e}..{} of {n_ext}", fc.data_path, e + n);
            }
        }
        sc.keys = keys;
        let v = versions.push(sc);
        if !version.is_null() {
            unsafe { *version = v };
        }
        Ok(())
    })
}

/// The scene's current version, pinned: a scene handle of its own that keeps that version (its structure, key arrays
/// and evaluator, built on first need) while the original moves on with [`mkr_rig_scene_set_keys`]. Every call on a
/// scene takes it (`sample`, `skin`, `settle`, `curve_bounds`); it is freed with [`mkr_rig_scene_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_scene_pin(scene: *const SceneHandle, out: *mut *mut SceneHandle) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "pin: a null scene");
        let core = unsafe { &*scene }.0.current();
        let made = Mutex::new(vec![(core.version, Arc::downgrade(&core))]);
        unsafe { put(out, SceneHandle(Arc::new(Versions { current: RwLock::new(core), made }))) }
    })
}

/// The number of the scene's current version (0 when opened; [`mkr_rig_scene_set_keys`] counts on).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_scene_version(scene: *const SceneHandle) -> u64 {
    if scene.is_null() { 0 } else { unsafe { &*scene }.0.current().version }
}

/// A new version of the scene from a structural patch (`scene::Scene::patch`: `text` its JSON; with `has_keys` the
/// key arrays of the new version, borrowed as [`mkr_rig_scene_set_keys`] borrows them, else this version's). The
/// records it does not name are shared with this version; samplers and skins move to the new version on their next
/// call. Writes the new version's number.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_scene_patch(
    scene: *const SceneHandle,
    text: *const u8,
    text_len: usize,
    frame: *const f32,
    value: *const f32,
    interp: *const u8,
    n_keys: usize,
    ext_f32: *const f32,
    ext_u8: *const u8,
    n_ext: usize,
    has_keys: u8,
    version: *mut u64,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "patch: a null scene");
        let versions = &unsafe { &*scene }.0;
        let text = unsafe { slice(text, text_len, "patch: the text")? };
        let keys = if has_keys != 0 {
            Some(Keys {
                frame: unsafe { foreign(frame, n_keys, "patch: key_frame")? },
                value: unsafe { foreign(value, n_keys, "patch: key_value")? },
                interp: unsafe { foreign(interp, n_keys, "patch: key_interp")? },
                ext_f32: unsafe { foreign(ext_f32 as *const [f32; 7], n_ext, "patch: key_ext_f32")? },
                ext_u8: unsafe { foreign(ext_u8 as *const [u8; 3], n_ext, "patch: key_ext_u8")? },
            })
        } else {
            None
        };
        let sc = versions.current().scene.patch(text, keys)?;
        let v = versions.push(sc);
        if !version.is_null() {
            unsafe { *version = v };
        }
        Ok(())
    })
}

/// The oldest version of the scene anything still holds (a sampler or skin not yet moved on, a call in flight): the
/// key arrays of older versions may be freed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_scene_oldest_version(scene: *const SceneHandle) -> u64 {
    if scene.is_null() {
        return 0;
    }
    let versions = &unsafe { &*scene }.0;
    let mut made = versions.made.lock().unwrap_or_else(|e| e.into_inner());
    made.retain(|(_, w)| w.strong_count() > 0);
    made.first().map_or(0, |m| m.0)
}

/// What [`mkr_rig_settle`] and [`mkr_rig_settle_variables`] write (JSON, owned by the scene's current version: valid
/// until its next version): `{"version", "slots": [[collection, name, embedded, path, index]...], "objects": [names,
/// `Scene::objects` order], "variables": [[collection, name, embedded, driver path, driver index, variable index]...]}`
/// (every variable of every driver Blender runs: `anim::Animation::driver_variables`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_settle_info(scene: *const SceneHandle, out: *mut *const c_char) -> i32 {
    guard(|| {
        ensure!(!scene.is_null() && !out.is_null(), "settle_info: a null pointer");
        let core = unsafe { &*scene }.0.current();
        let text = match core.settle.get() {
            Some(t) => t,
            None => {
                let ev = core.whole()?;
                let sc = &core.scene;
                let slots: Vec<serde_json::Value> = ev
                    .anim()
                    .slots()
                    .iter()
                    .map(|s| {
                        let o = &sc.anim[s.owner].owner;
                        json!([o.collection, o.name, o.embedded, s.path, s.index])
                    })
                    .collect();
                let objects: Vec<&str> = sc.objects.iter().map(|o| o.name.as_str()).collect();
                let variables: Vec<serde_json::Value> = ev
                    .anim()
                    .driver_variables()
                    .iter()
                    .map(|v| {
                        let ad = &sc.anim[v.anim];
                        let fc = &sc.fcurves[ad.drivers[v.driver].fcurve];
                        json!([ad.owner.collection, ad.owner.name, ad.owner.embedded, fc.data_path, fc.array_index, v.var])
                    })
                    .collect();
                let t = CString::new(
                    json!({"version": core.version, "slots": slots, "objects": objects, "variables": variables}).to_string(),
                )?;
                let _ = core.settle.set(t);
                core.settle.get().unwrap()
            }
        };
        // The text lives as long as the core, which the scene's current version holds.
        unsafe { *out = text.as_ptr() };
        Ok(())
    })
}

/// A settle_info slot entry, borrowed.
type SlotKey<'a> = (&'a str, &'a str, Option<&'a str>, &'a str, usize);
fn slot_key<'a>(sc: &'a Scene, s: &'a crate::anim::Slot) -> SlotKey<'a> {
    let o = &sc.anim[s.owner].owner;
    (o.collection.as_str(), o.name.as_str(), o.embedded.as_deref(), s.path.as_str(), s.index)
}

/// A settle_info variable entry, borrowed.
type VarKey<'a> = (&'a str, &'a str, Option<&'a str>, &'a str, i32, usize);
fn var_key<'a>(sc: &'a Scene, v: &crate::anim::DriverVariable) -> VarKey<'a> {
    let ad = &sc.anim[v.anim];
    let fc = &sc.fcurves[ad.drivers[v.driver].fcurve];
    (ad.owner.collection.as_str(), ad.owner.name.as_str(), ad.owner.embedded.as_deref(), fc.data_path.as_str(), fc.array_index, v.var)
}

/// How many settle_info slots, objects and variables of (`old`, `oev`) begin those of (`sc`, `ev`).
fn kept_prefix(sc: &Scene, ev: &Evaluator, old: &Scene, oev: &Evaluator) -> [usize; 3] {
    [
        ev.anim().slots().iter().zip(oev.anim().slots()).take_while(|(a, b)| slot_key(sc, a) == slot_key(old, b)).count(),
        sc.objects.iter().zip(&old.objects).take_while(|(a, b)| a.name == b.name).count(),
        ev.anim().driver_variables().iter().zip(oev.anim().driver_variables()).take_while(|(a, b)| var_key(sc, a) == var_key(old, b)).count(),
    ]
}
thread_local! {
    static SINCE: RefCell<CString> = RefCell::new(CString::default());
}

/// [`mkr_rig_settle_info`] of the current version as a change from version `base` (the version its whole evaluator
/// derived from, or one still held with its evaluator built): `{"version", "base", "slots_from", "slots",
/// "objects_from", "objects", "variables_from", "variables"}`: each list is `base`'s first `*_from` entries followed
/// by these (`settle_info`'s lists, bit for bit). Otherwise `"base": null` and the whole lists (every `*_from` 0).
/// The text is the calling thread's, valid until its next call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_settle_info_since(scene: *const SceneHandle, base: u64, out: *mut *const c_char) -> i32 {
    guard(|| {
        ensure!(!scene.is_null() && !out.is_null(), "settle_info_since: a null pointer");
        let versions = &unsafe { &*scene }.0;
        let core = versions.current();
        let ev = core.whole()?;
        let derived = core.kept.get().filter(|(b, _)| *b == base).map(|(b, k)| (*b, *k));
        let found = derived.or_else(|| {
            let made = versions.made.lock().unwrap_or_else(|e| e.into_inner());
            let old = made.iter().find(|(v, _)| *v == base).and_then(|(_, w)| w.upgrade())?;
            drop(made);
            let oev = old.whole.get().filter(|_| old.version != core.version)?;
            Some((old.version, kept_prefix(&core.scene, ev, &old.scene, oev)))
        });
        let sc = &core.scene;
        let (slots, vars) = (ev.anim().slots(), ev.anim().driver_variables());
        let [ks, ko, kv] = found.map_or([0; 3], |f| f.1);
        let js: Vec<serde_json::Value> = slots[ks..].iter().map(|s| { let (c, n, e, p, i) = slot_key(sc, s); json!([c, n, e, p, i]) }).collect();
        let jo: Vec<&str> = sc.objects[ko..].iter().map(|o| o.name.as_str()).collect();
        let jv: Vec<serde_json::Value> = vars[kv..].iter().map(|v| { let (c, n, e, p, i, x) = var_key(sc, v); json!([c, n, e, p, i, x]) }).collect();
        let text = CString::new(
            json!({"version": core.version, "base": found.map(|f| f.0), "slots_from": ks, "slots": js,
                "objects_from": ko, "objects": jo, "variables_from": kv, "variables": jv})
            .to_string(),
        )?;
        SINCE.with(|r| {
            *r.borrow_mut() = text;
            unsafe { *out = r.borrow().as_ptr() };
        });
        Ok(())
    })
}

/// Every slot of the property store (`[S]` f64, [`mkr_rig_settle_info`]'s order) and every object's `matrix_world`
/// (`[N, 16]` f64, row-major) on `frame`: the whole evaluator, one frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_settle(scene: *const SceneHandle, frame: f64, slots: *mut f64, n_slots: usize, matrices: *mut f64, n_matrices: usize) -> i32 {
    unsafe { mkr_rig_settle_variables(scene, frame, slots, n_slots, matrices, n_matrices, std::ptr::null_mut(), 0) }
}

/// [`mkr_rig_settle`], and every driver variable's value on the frame (`[V]` f64, [`mkr_rig_settle_info`]'s
/// `variables` order; null and 0 for none): what Blender writes into `targets[0].value` when the frame changes (32-bit;
/// NaN for a transform variable whose driver the evaluator does not run).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_settle_variables(
    scene: *const SceneHandle,
    frame: f64,
    slots: *mut f64,
    n_slots: usize,
    matrices: *mut f64,
    n_matrices: usize,
    variables: *mut f64,
    n_variables: usize,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "settle: a null scene");
        let core = unsafe { &*scene }.0.current();
        let ev = core.whole()?;
        let (mut st, mut fr) = (ev.state(), ev.new_frame());
        ev.eval_with(&mut st, frame, &mut fr)?;
        ensure!(n_slots == fr.slots.len(), "settle: slots hold {n_slots}, the store has {}", fr.slots.len());
        ensure!(n_matrices == 16 * fr.matrix_world.len(), "settle: matrices hold {n_matrices}, {} objects need {}", fr.matrix_world.len(), 16 * fr.matrix_world.len());
        let vars = ev.anim().driver_variables();
        ensure!(variables.is_null() || n_variables == vars.len(), "settle: variables hold {n_variables}, the drivers have {}", vars.len());
        for (p, n) in [(slots, n_slots), (matrices, n_matrices), (variables, if variables.is_null() { 0 } else { n_variables })] {
            ensure!(n == 0 || (!p.is_null() && p.is_aligned()), "settle: a null or misaligned output");
        }
        if n_slots > 0 {
            unsafe { std::slice::from_raw_parts_mut(slots, n_slots) }.copy_from_slice(&fr.slots);
        }
        if n_matrices > 0 {
            let m = unsafe { std::slice::from_raw_parts_mut(matrices, n_matrices) };
            for (r, w) in m.chunks_exact_mut(16).zip(&fr.matrix_world) {
                r.copy_from_slice(&rows_mat4(w));
            }
        }
        if !variables.is_null() && n_variables > 0 {
            let out = unsafe { std::slice::from_raw_parts_mut(variables, n_variables) };
            for (i, (o, v)) in out.iter_mut().zip(vars).enumerate() {
                *o = match ev.anim().variable_value(v, &fr.slots) {
                    Some(x) => x,
                    None => ev.transform_variable(&st, &fr, i).unwrap_or(f64::NAN),
                };
            }
        }
        Ok(())
    })
}

/// [`mkr_rig_settle`] of some of the frame: the `matrix_world` of objects `objects` (indices into
/// [`mkr_rig_settle_info`]'s `objects`) and slots `want` (indices into its `slots`) on `frame`, bit for bit what
/// `mkr_rig_settle` writes there, into the same full-size buffers (`n_slots`, `n_matrices` as `mkr_rig_settle`'s);
/// every other entry is left as it is. Runs only what they depend on, on the version's whole evaluator (its cut for
/// these objects and slots kept with the version).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_settle_part(
    scene: *const SceneHandle,
    frame: f64,
    objects: *const u32,
    n_objects: usize,
    want: *const u32,
    n_want: usize,
    slots: *mut f64,
    n_slots: usize,
    matrices: *mut f64,
    n_matrices: usize,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "settle_part: a null scene");
        let core = unsafe { &*scene }.0.current();
        let ev = core.whole()?;
        let objs = unsafe { slice(objects, n_objects, "settle_part: objects")? };
        let want = unsafe { slice(want, n_want, "settle_part: want")? };
        let sc = &core.scene;
        let (no, ns) = (sc.objects.len(), ev.anim().len());
        ensure!(n_slots == ns, "settle_part: slots hold {n_slots}, the store has {ns}");
        ensure!(n_matrices == 16 * no, "settle_part: matrices hold {n_matrices}, {no} objects need {}", 16 * no);
        if let Some(&o) = objs.iter().find(|&&o| o as usize >= no) {
            bail!("settle_part: object {o} of {no}");
        }
        if let Some(&w) = want.iter().find(|&&w| w as usize >= ns) {
            bail!("settle_part: slot {w} of {ns}");
        }
        ensure!(objs.is_empty() || (!matrices.is_null() && matrices.is_aligned()), "settle_part: a null or misaligned matrices");
        ensure!(want.is_empty() || (!slots.is_null() && slots.is_aligned()), "settle_part: a null or misaligned slots");
        let key = (objs.to_vec(), want.to_vec());
        let cut = {
            let mut cuts = core.cuts.lock().unwrap_or_else(|e| e.into_inner());
            match cuts.get(&key) {
                Some(c) => c.clone(),
                None => {
                    let scope = Scope {
                        objects: objs.iter().map(|&o| sc.objects[o as usize].name.clone()).collect(),
                        slots: want.iter().map(|&w| w as usize).collect(),
                        ..Scope::default()
                    };
                    let c = Arc::new(ev.cut(&scope)?);
                    cuts.insert(key, c.clone());
                    c
                }
            }
        };
        let (mut st, mut fr) = (ev.state(), ev.new_frame());
        ev.eval_cut(&cut, &mut st, frame, &mut fr)?;
        for &o in objs {
            let r = rows_mat4(&fr.matrix_world[o as usize]);
            unsafe { std::ptr::copy_nonoverlapping(r.as_ptr(), matrices.add(16 * o as usize), 16) };
        }
        for &w in want {
            unsafe { *slots.add(w as usize) = fr.slots[w as usize] };
        }
        Ok(())
    })
}

/// For each slot `want[i]` (indices into [`mkr_rig_settle_info`]'s `slots`), the last of `frames` (`n_frames`, in
/// order) on which its value is 0 (as [`mkr_rig_settle_part`] gives it on that frame), into `last[i]` (an index into
/// `frames`, -1: none). The frames are taken from the end in blocks, a block on all cores, until every slot has one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_settle_scan(
    scene: *const SceneHandle,
    frames: *const f64,
    n_frames: usize,
    want: *const u32,
    n_want: usize,
    last: *mut i64,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "settle_scan: a null scene");
        let core = unsafe { &*scene }.0.current();
        let ev = core.whole()?;
        let frames = unsafe { slice(frames, n_frames, "settle_scan: frames")? };
        let want = unsafe { slice(want, n_want, "settle_scan: want")? };
        let ns = ev.anim().len();
        if let Some(&w) = want.iter().find(|&&w| w as usize >= ns) {
            bail!("settle_scan: slot {w} of {ns}");
        }
        ensure!(n_want == 0 || (!last.is_null() && last.is_aligned()), "settle_scan: a null or misaligned last");
        if n_want == 0 {
            return Ok(());
        }
        let out = unsafe { std::slice::from_raw_parts_mut(last, n_want) };
        out.fill(-1);
        let key = (Vec::new(), want.to_vec());
        let cut = {
            let mut cuts = core.cuts.lock().unwrap_or_else(|e| e.into_inner());
            match cuts.get(&key) {
                Some(c) => c.clone(),
                None => {
                    let scope = Scope { slots: want.iter().map(|&w| w as usize).collect(), ..Scope::default() };
                    let c = Arc::new(ev.cut(&scope)?);
                    cuts.insert(key, c.clone());
                    c
                }
            }
        };
        let block = 4 * rayon::current_num_threads().max(1);
        let mut end = n_frames;
        while end > 0 && out.iter().any(|&l| l < 0) {
            let start = end.saturating_sub(block);
            let shown: Vec<Vec<bool>> = (start..end)
                .into_par_iter()
                .map(|at| -> Result<Vec<bool>> {
                    let (mut st, mut fr) = (ev.state(), ev.new_frame());   // fresh, as settle_part's
                    ev.eval_cut(&cut, &mut st, frames[at], &mut fr)?;
                    Ok(want.iter().map(|&w| fr.slots[w as usize] == 0.0).collect())
                })
                .collect::<Result<_>>()?;
            for (i, l) in out.iter_mut().enumerate() {
                if *l < 0 {
                    if let Some(k) = (0..end - start).rev().find(|&k| shown[k][i]) {
                        *l = (start + k) as i64;
                    }
                }
            }
            end = start;
        }
        Ok(())
    })
}

// --- Sampling ------------------------------------------------------------------------------------------------------

#[derive(Deserialize, Default, Clone)]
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

#[derive(Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct ArmatureRequest {
    name: String,
    #[serde(default)]
    bones: Option<Vec<String>>,
}

/// An animated or driven property: its datablock (`bpy.data.<collection>[name]`, `embedded`: its node tree), its
/// data path from there and array index.
#[derive(Deserialize, Clone)]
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

/// A request on a scene: its evaluator, built for the scene's current version (again on the first call after a
/// new version).
pub struct Sampler {
    versions: Arc<Versions>,
    req: Request,
    strict: bool,
    info: CString,
    built: Mutex<Arc<Built>>,
}

/// A sampler's evaluator on one version of the scene.
struct Built {
    // Declared before `_core`: dropped first, while the scene it borrows lives.
    ev: Evaluator<'static>,
    /// Shared by the evaluators derived for later versions (same structure, same outputs).
    outs: Arc<Vec<Out>>,
    _core: Arc<SceneCore>,
}

impl Sampler {
    /// The evaluator of the scene's current version.
    fn built(&self) -> Result<Arc<Built>> {
        let core = self.versions.current();
        let mut b = self.built.lock().unwrap_or_else(|e| e.into_inner());
        if !Arc::ptr_eq(&b._core, &core) {
            // SAFETY: as `Built::new`: `ev` borrows the scene `_core` keeps alive and is dropped first.
            let sc: &'static Scene = unsafe { &*Arc::as_ptr(&core.scene) };
            let nb = match b.ev.derive(sc) {
                Some(ev) => Built { ev, outs: b.outs.clone(), _core: core },
                None => {
                    let (nb, _) = Built::new(core, &self.req, self.strict)?;
                    ensure!(
                        nb.outs.len() == b.outs.len() && nb.outs.iter().zip(b.outs.iter()).all(|(x, y)| x.row() == y.row()),
                        "sample: the scene's new version changes this request's outputs: make a new sampler"
                    );
                    nb
                }
            };
            *b = Arc::new(nb);
        }
        Ok(b.clone())
    }
}

fn object_index(scene: &Scene, name: &str) -> Result<usize> {
    scene.objects.iter().position(|o| o.name == name).ok_or_else(|| anyhow!("sample: no object '{name}'"))
}

impl Built {
    /// The evaluator and outputs, and the outputs' description (JSON).
    fn new(core: Arc<SceneCore>, req: &Request, strict: bool) -> Result<(Built, serde_json::Value)> {
        // SAFETY: the evaluator borrows the scene the core's `Arc` keeps alive; `ev` is dropped before `_core`.
        let sc: &'static Scene = unsafe { &*Arc::as_ptr(&core.scene) };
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
            // The slots' indices come from the store before the scope is cut (the whole store's layout). Not strict:
            // cut from the version's whole evaluator (built once a version), not built again.
            let whole = if strict { None } else { Some(core.whole()?) };
            let found = match (req.slots.is_empty(), whole) {
                (true, _) => Default::default(),
                (false, Some(w)) => resolve(w.anim())?,
                (false, None) => resolve(&crate::anim::Animation::new(sc)?)?,
            };
            let mut scope = Scope { objects: req.objects.clone(), slots: found.0.clone(), ..Scope::default() };
            for a in &req.armatures {
                match &a.bones {
                    None => scope.armatures.push(a.name.clone()),
                    Some(bs) => scope.bones.extend(bs.iter().map(|b| (a.name.clone(), b.clone()))),
                }
            }
            let ev = match whole {
                Some(w) => w.scope(&scope)?,
                None => Evaluator::scoped(sc, strict, &scope)?,
            };
            (ev, found)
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
        Ok((Built { ev, outs: Arc::new(outs), _core: core }, info))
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
        let versions = unsafe { &*scene }.0.clone();
        let req: Request = serde_json::from_str(unsafe { text(request, request_len, "sampler: the request")? })
            .context("sampler: the request")?;
        let (built, info) = Built::new(versions.current(), &req, strict)?;
        let s = Sampler { versions, req, strict, info: CString::new(info.to_string())?, built: Mutex::new(Arc::new(built)) };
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
        let s = unsafe { &*sampler }.built()?;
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

// --- Meshes ---------------------------------------------------------------------------------------------------------

/// A mesh dump's (`mesh_dir`, `meshcache::Mesh::read`) vertex and triangle counts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_mesh_counts(mesh_dir: *const u8, mesh_dir_len: usize, vertices: *mut usize, triangles: *mut usize) -> i32 {
    guard(|| {
        let dir = unsafe { text(mesh_dir, mesh_dir_len, "mesh_counts: the folder")? };
        let mesh = Mesh::read(dir)?;
        ensure!(!vertices.is_null() && !triangles.is_null(), "mesh_counts: a null pointer for the counts");
        unsafe {
            *vertices = mesh.vertex_count();
            *triangles = mesh.tri_corners.len();
        }
        Ok(())
    })
}

/// A mesh object of a scene, evaluated on any frames ([`mkr_rig_skin_eval`]): `skin::SceneSkin` fed by the scene's
/// whole evaluator, and the mesh's corner normals (`meshcache::Normals`, built on first need).
pub struct SkinHandle {
    sk: SceneSkin,
    normals: OnceLock<std::result::Result<Normals, String>>,
    // Declared before `mesh`: dropped first, while the mesh it borrows lives.
    cache: Option<CachePlay>,
    mesh: Box<Mesh>,
    scene: Arc<Versions>,
}

/// A mesh whose shown stack is one Mesh Cache modifier: its playback replaces the skin's positions (the only order
/// with a recorded case: `tests/meshcache.rs`, the cache alone; shape keys under an overwrite at factor 1 are
/// replaced whole, a blend over them is `MeshCache::positions`' `Err`).
struct CachePlay {
    player: MeshCache<'static>,
    object: String,
    modifier: String,
}

impl CachePlay {
    /// The modifier's numbers on a frame of `ev`: its animated ones from the frame's slots, the others as stored.
    fn slots(&self, ev: &Evaluator) -> Vec<(usize, &'static str)> {
        let owner = scene::Owner { collection: "objects".into(), name: self.object.clone(), embedded: None };
        let name = self.modifier.replace('\\', "\\\\").replace('"', "\\\"");
        // `meshcache::Values`' animatable numbers.
        ["frame_start", "frame_scale", "eval_frame", "eval_time", "eval_factor", "factor"]
            .iter()
            .filter_map(|p| ev.anim().slot(&owner, &format!("modifiers[\"{name}\"].{p}"), 0).map(|s| (s, *p)))
            .collect()
    }
}

/// `out`'s world positions (when it has them) and `bound_box` again from its `positions`, as `Skin::deform` makes
/// them.
fn refit(out: &mut crate::skin::Evaluated, world: &DMat4) {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in &out.positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if !out.world.is_empty() {
        for (w, p) in out.world.iter_mut().zip(&out.positions) {
            *w = world.transform_point3(DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64));
        }
    }
    let (x, y, z) = ([lo[0], hi[0]], [lo[1], hi[1]], [lo[2], hi[2]]);
    out.bound_box = [
        [x[0], y[0], z[0]], [x[0], y[0], z[1]], [x[0], y[1], z[1]], [x[0], y[1], z[0]],
        [x[1], y[0], z[0]], [x[1], y[0], z[1]], [x[1], y[1], z[1]], [x[1], y[1], z[0]],
    ];
}

/// The counts of a [`SkinHandle`]'s mesh, as [`mkr_rig_skin_counts`] writes them.
#[repr(C)]
pub struct SkinCounts {
    pub vertices: usize,
    pub corners: usize,
    pub faces: usize,
    pub triangles: usize,
}

/// Mesh object `object` of `scene`, its mesh dump in `mesh_dir`. `Err` names what `skin` does not implement (absolute
/// keys, envelopes...).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_skin(
    scene: *const SceneHandle,
    object: *const u8,
    object_len: usize,
    mesh_dir: *const u8,
    mesh_dir_len: usize,
    out: *mut *mut SkinHandle,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "skin: a null scene");
        let versions = unsafe { &*scene }.0.clone();
        let core = versions.current();
        let object = unsafe { text(object, object_len, "skin: the object")? };
        let dir = unsafe { text(mesh_dir, mesh_dir_len, "skin: the mesh folder")? };
        let mesh = Box::new(Mesh::read(dir)?);
        let ev = core.whole()?;
        let mut spec = SkinSpec::from_scene(&core.scene, object).with_context(|| format!("skin: mesh object '{object}'"))?;
        let shown: Vec<&ModifierSpec> = spec.modifiers.iter().filter(|m| m.show_viewport).collect();
        let cache = match shown.iter().find(|m| m.kind == "MESH_CACHE") {
            None => None,
            Some(m) => {
                let kinds: Vec<&str> = shown.iter().map(|m| m.kind.as_str()).collect();
                ensure!(kinds.len() == 1, "skin: mesh object '{object}': a Mesh Cache modifier among {kinds:?}: no recorded case of that stack");
                let name = m.name.clone();
                let ob = core.scene.object(object)?;
                let rec = ob.modifiers.iter().find(|r| r.name == name).ok_or_else(|| anyhow!("skin: '{object}': no modifier '{name}'"))?;
                let settings = crate::meshcache::Settings::from_modifier(rec)?;
                let file = crate::meshcache::PointCache::open(&settings.file, settings.format)
                    .with_context(|| format!("skin: '{object}': its mesh cache"))?;
                let fps = core.scene.scene.fps as f64 / core.scene.scene.fps_base;
                // SAFETY: the player borrows the boxed mesh, which the handle keeps and drops after it.
                let m: &'static Mesh = unsafe { &*(mesh.as_ref() as *const Mesh) };
                Some(CachePlay { player: MeshCache::new(m, settings, file, fps)?, object: object.to_string(), modifier: name })
            }
        };
        spec.modifiers.retain(|m| m.kind != "MESH_CACHE");
        let sk = SceneSkin::with_spec(&core.scene, ev.layout(), object, &mesh, &spec).with_context(|| format!("skin: mesh object '{object}'"))?;
        ensure!(sk.skin.vertex_count() == mesh.vertex_count(), "skin: '{object}': the skin's vertices are not the mesh dump's");
        unsafe { put(out, SkinHandle { sk, normals: OnceLock::new(), cache, mesh, scene: versions }) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_skin_counts(skin: *const SkinHandle, out: *mut SkinCounts) -> i32 {
    guard(|| {
        ensure!(!skin.is_null() && !out.is_null(), "skin_counts: a null pointer");
        let m = &unsafe { &*skin }.mesh;
        let c = SkinCounts { vertices: m.vertex_count(), corners: m.corner_count(), faces: m.face_count(), triangles: m.tri_corners.len() };
        unsafe { *out = c };
        Ok(())
    })
}

/// The mesh's topology: `face_offsets` `[faces + 1]` u32, `corner_verts` `[corners]` u32 (each may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_skin_topology(skin: *const SkinHandle, face_offsets: *mut u32, n_offsets: usize, corner_verts: *mut u32, n_corners: usize) -> i32 {
    guard(|| {
        ensure!(!skin.is_null(), "skin_topology: a null skin");
        let m = &unsafe { &*skin }.mesh;
        for (src, dst, n, what) in [(&m.face_offsets, face_offsets, n_offsets, "face_offsets"), (&m.corner_verts, corner_verts, n_corners, "corner_verts")] {
            if dst.is_null() {
                continue;
            }
            ensure!(n == src.len(), "skin_topology: {what} holds {n}, the mesh {}", src.len());
            ensure!(dst.is_aligned(), "skin_topology: {what} misaligned");
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, n) };
        }
        Ok(())
    })
}

/// One output of [`mkr_rig_skin_eval`]: null (not wanted) or `len` scalars.
fn out_ptr<T>(p: *mut T, len: usize, want: usize, what: &str) -> Result<Option<SyncPtr>> {
    if p.is_null() {
        ensure!(len == 0, "skin_eval: {what}: a null pointer for {len} scalars");
        return Ok(None);
    }
    ensure!(len == want, "skin_eval: {what} holds {len}, it needs {want}");
    ensure!(p.is_aligned(), "skin_eval: {what} misaligned");
    Ok(Some(SyncPtr(p as *mut u8)))
}

/// The mesh on `n_frames` frames, in parallel, into whichever outputs are not null: `positions` `[F, V, 3]` f32
/// (object space, as Blender's evaluated mesh holds them), `world` `[F, V, 3]` f64 (`matrix_world · positions`),
/// `bound_box` `[F, 8, 3]` f32 (object space, Blender's corner order), `normals` `[F, corners, 3]` f32 (Blender's
/// corner normals of the evaluated positions); each `*_len` the scalars it holds.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_skin_eval(
    skin: *const SkinHandle,
    frames: *const f64,
    n_frames: usize,
    positions: *mut f32,
    positions_len: usize,
    world: *mut f64,
    world_len: usize,
    bound_box: *mut f32,
    bound_len: usize,
    normals: *mut f32,
    normals_len: usize,
) -> i32 {
    guard(|| {
        ensure!(!skin.is_null(), "skin_eval: a null skin");
        let h = unsafe { &*skin };
        let frames = unsafe { slice(frames, n_frames, "skin_eval: frames")? };
        let n = frames.len();
        let (nv, nl) = (h.mesh.vertex_count(), h.mesh.corner_count());
        let pos = out_ptr(positions, positions_len, n * nv * 3, "positions")?;
        let wor = out_ptr(world, world_len, n * nv * 3, "world")?;
        let bb = out_ptr(bound_box, bound_len, n * 24, "bound_box")?;
        let nrm = out_ptr(normals, normals_len, n * nl * 3, "normals")?;
        let nm = match nrm {
            None => None,
            Some(_) => Some(
                h.normals
                    .get_or_init(|| Normals::new(&h.mesh).map_err(|e| format!("{e:#}")))
                    .as_ref()
                    .map_err(|e| anyhow!("skin_eval: normals: {e}"))?,
            ),
        };
        let core = h.scene.current();
        let ev = core.whole()?;
        let cache = match &h.cache {
            None => None,
            Some(cp) => Some((cp, cp.slots(ev), object_index(&core.scene, &cp.object)?)),
        };
        let threads = rayon::current_num_threads().max(1);
        let run = n.div_ceil(threads * 4).max(1);
        frames.par_chunks(run).enumerate().try_for_each(|(c, chunk)| -> Result<()> {
            let (mut st, mut fr) = (ev.state(), ev.new_frame());
            let (mut work, mut out) = (h.sk.skin.work(), h.sk.skin.evaluated());
            let mut nwork = nm.map(|m| (m.work(), vec![DVec3::ZERO; nl]));
            for (j, &f) in chunk.iter().enumerate() {
                let fi = c * run + j;
                ev.eval_with(&mut st, f, &mut fr)?;
                h.sk.deform_frame(&fr, &mut work, &mut out)?;
                if let Some((cp, slots, o)) = &cache {
                    let mut v = cp.player.settings.values;
                    for &(s, p) in slots {
                        v.set(p, fr.slots[s])?;
                    }
                    cp.player.positions(f, &v, &mut out.positions)?;
                    refit(&mut out, &fr.matrix_world[*o]);
                }
                // SAFETY: frame `fi`'s rows of each output, written by this frame only; lengths checked above.
                unsafe {
                    if let Some(p) = pos {
                        std::ptr::copy_nonoverlapping(out.positions.as_ptr() as *const f32, (p.0 as *mut f32).add(fi * nv * 3), nv * 3);
                    }
                    if let Some(p) = wor {
                        std::ptr::copy_nonoverlapping(out.world.as_ptr() as *const f64, (p.0 as *mut f64).add(fi * nv * 3), nv * 3);
                    }
                    if let Some(p) = bb {
                        std::ptr::copy_nonoverlapping(out.bound_box.as_ptr() as *const f32, (p.0 as *mut f32).add(fi * 24), 24);
                    }
                }
                if let (Some(p), Some(m), Some((w, cn))) = (nrm, nm, nwork.as_mut()) {
                    m.corner_normals(&out.positions, w, cn)?;
                    let row = unsafe { std::slice::from_raw_parts_mut((p.0 as *mut f32).add(fi * nl * 3), nl * 3) };
                    for (r, v) in row.chunks_exact_mut(3).zip(cn.iter()) {
                        r.copy_from_slice(&[v.x as f32, v.y as f32, v.z as f32]);
                    }
                }
            }
            Ok(())
        })
    })
}

/// One curve object's bounds as [`mkr_rig_curve_bounds`] computes them: its tube, where its points and bevel depth
/// come from, and per thread its mesh buffers.
struct CurveBox {
    name: String,
    tube: Tube,
    /// Its index in the evaluator's `Frame::curves`.
    at: usize,
    depth_slot: Option<usize>,
    depth: f64,
}

/// A thread's mesh buffers for [`CurveBox::bounds`] of kind 0.
type CurveMesh = (crate::curvemesh::Work, Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<[u32; 3]>);

impl CurveBox {
    fn new(sc: &Scene, ev: &Evaluator, object: &str, kind: u8) -> Result<CurveBox> {
        ensure!(kind <= 1, "curve_bounds: kind {kind} (0 the object's mesh, 1 its points)");
        let o = object_index(sc, object)?;
        let ob = &sc.objects[o];
        ensure!(ob.kind == "CURVE", "curve_bounds: object '{object}' is a {}, not a curve", ob.kind);
        let cu = sc.curve(ob.data.as_deref().ok_or_else(|| anyhow!("curve_bounds: '{object}' has no data"))?)?;
        let tube = Tube::new(cu).with_context(|| format!("curve_bounds: '{object}'"))?;
        let at = ev.layout().curves.iter().position(|&c| c == o).ok_or_else(|| anyhow!("curve_bounds: '{object}' is not a curve of the evaluator"))?;
        let owner = scene::Owner { collection: "curves".into(), name: cu.name.clone(), embedded: None };
        let depth_slot = ev.anim().slot(&owner, "bevel_depth", 0);
        let depth = match (kind, depth_slot) {
            (0, None) => cu.f64("bevel_depth").with_context(|| format!("curve_bounds: '{object}'"))?,
            _ => 0.0,
        };
        Ok(CurveBox { name: object.to_string(), tube, at, depth_slot, depth })
    }

    fn mesh(&self) -> CurveMesh {
        let t = &self.tube;
        (t.work(), vec![[0f32; 3]; t.max_vertices()], vec![[0f32; 3]; t.max_vertices()], vec![[0u32; 3]; t.max_triangles()])
    }

    /// The box's 8 corners on the frame `fr` holds: the mesh's bounds (`mesh` given) or the points' widened.
    fn bounds(&self, fr: &crate::frame::Frame, mesh: Option<&mut CurveMesh>) -> Result<[[f32; 3]; 8]> {
        let at = || format!("curve_bounds: '{}' on frame {}", self.name, fr.frame);
        let points = &fr.curves[self.at];
        let (lo, hi) = match mesh {
            None => self.tube.bounds(points).with_context(at)?,
            Some((work, p, nm, t)) => {
                let depth = self.depth_slot.map_or(self.depth, |s| fr.slots[s]);
                let shape = self.tube.eval(points, depth, work, p, nm, t).with_context(at)?;
                ensure!(shape.vertices > 0, "{}: its mesh is empty", at());
                let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for v in &p[..shape.vertices] {
                    for k in 0..3 {
                        lo[k] = lo[k].min(v[k] as f64);
                        hi[k] = hi[k].max(v[k] as f64);
                    }
                }
                (lo, hi)
            }
        };
        let (x, y, z) = ([lo[0] as f32, hi[0] as f32], [lo[1] as f32, hi[1] as f32], [lo[2] as f32, hi[2] as f32]);
        Ok([
            [x[0], y[0], z[0]], [x[0], y[0], z[1]], [x[0], y[1], z[1]], [x[0], y[1], z[0]],
            [x[1], y[0], z[0]], [x[1], y[0], z[1]], [x[1], y[1], z[1]], [x[1], y[1], z[0]],
        ])
    }
}

/// Curve object `object`'s bounds on `n_frames` frames (`[F, 8, 3]` f32, object space, Blender's corner order), in
/// parallel, the scene's whole evaluator giving its control points (after keys and hooks) and bevel depth:
/// - `kind` 0 (`ob.bound_box`, so `ob.dimensions`, of the scene's object): the bounds of the mesh its bevel makes
///   (`curvemesh::Tube::eval`; a curve whose points all merge is one ring of its bevel);
/// - `kind` 1 (`ob.evaluated_get(depsgraph).bound_box`, and an auto texture space's extent): `Tube::bounds`, the
///   control points each widened by its radius.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_curve_bounds(
    scene: *const SceneHandle,
    object: *const u8,
    object_len: usize,
    frames: *const f64,
    n_frames: usize,
    bound_box: *mut f32,
    bound_len: usize,
    kind: u8,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "curve_bounds: a null scene");
        let core = unsafe { &*scene }.0.current();
        let object = unsafe { text(object, object_len, "curve_bounds: the object")? };
        let frames = unsafe { slice(frames, n_frames, "curve_bounds: frames")? };
        let n = frames.len();
        let bb = out_ptr(bound_box, bound_len, n * 24, "bound_box")?.ok_or_else(|| anyhow!("curve_bounds: a null bound_box"))?;
        let ev = core.whole()?;
        let cb = CurveBox::new(&core.scene, ev, object, kind)?;
        let threads = rayon::current_num_threads().max(1);
        let run = n.div_ceil(threads * 4).max(1);
        frames.par_chunks(run).enumerate().try_for_each(|(c, chunk)| -> Result<()> {
            let (mut st, mut fr) = (ev.state(), ev.new_frame());
            let mut mesh = (kind == 0).then(|| cb.mesh());
            for (j, &f) in chunk.iter().enumerate() {
                let fi = c * run + j;
                ev.eval_with(&mut st, f, &mut fr)?;
                let corners = cb.bounds(&fr, mesh.as_mut())?;
                let b = bb;
                // SAFETY: frame `fi`'s row, written by this frame only; length checked above.
                unsafe { std::ptr::copy_nonoverlapping(corners.as_ptr() as *const f32, (b.0 as *mut f32).add(fi * 24), 24) };
            }
            Ok(())
        })
    })
}

/// Curve object `object`'s mesh sizes for [`mkr_rig_curve_mesh`]: at most `*max_vertices` vertices and
/// `*max_triangles` triangles on any frame.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_curve_mesh_counts(
    scene: *const SceneHandle,
    object: *const u8,
    object_len: usize,
    max_vertices: *mut usize,
    max_triangles: *mut usize,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "curve_mesh_counts: a null scene");
        ensure!(!max_vertices.is_null() && !max_triangles.is_null(), "curve_mesh_counts: a null output");
        let core = unsafe { &*scene }.0.current();
        let object = unsafe { text(object, object_len, "curve_mesh_counts: the object")? };
        let cb = CurveBox::new(&core.scene, core.whole()?, object, 0)?;
        unsafe {
            *max_vertices = cb.tube.max_vertices();
            *max_triangles = cb.tube.max_triangles();
        }
        Ok(())
    })
}

/// Curve object `object`'s mesh on `n_frames` frames in parallel (`curvemesh::Tube::eval`, the mesh
/// [`mkr_rig_curve_bounds`] kind 0 bounds): `positions` `[F, Vmax, 3]` f32 (object space), `triangles` `[F, Tmax, 3]`
/// u32 (vertex indices, the mesh's winding, caps first), `counts` `[F, 2]` u64 (vertices, triangles that frame); rows
/// past a frame's counts are left as they were. `Vmax`/`Tmax` from [`mkr_rig_curve_mesh_counts`].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_curve_mesh(
    scene: *const SceneHandle,
    object: *const u8,
    object_len: usize,
    frames: *const f64,
    n_frames: usize,
    positions: *mut f32,
    positions_len: usize,
    triangles: *mut u32,
    triangles_len: usize,
    counts: *mut u64,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "curve_mesh: a null scene");
        let core = unsafe { &*scene }.0.current();
        let object = unsafe { text(object, object_len, "curve_mesh: the object")? };
        let frames = unsafe { slice(frames, n_frames, "curve_mesh: frames")? };
        let n = frames.len();
        let ev = core.whole()?;
        let cb = CurveBox::new(&core.scene, ev, object, 0)?;
        let (vmax, tmax) = (cb.tube.max_vertices(), cb.tube.max_triangles());
        let pp = out_ptr(positions, positions_len, n * vmax * 3, "positions")?.ok_or_else(|| anyhow!("curve_mesh: null positions"))?;
        let tp = out_ptr(triangles, triangles_len, n * tmax * 3, "triangles")?.ok_or_else(|| anyhow!("curve_mesh: null triangles"))?;
        let cp = out_ptr(counts, n * 2, n * 2, "counts")?.ok_or_else(|| anyhow!("curve_mesh: null counts"))?;
        let threads = rayon::current_num_threads().max(1);
        let run = n.div_ceil(threads * 4).max(1);
        frames.par_chunks(run).enumerate().try_for_each(|(c, chunk)| -> Result<()> {
            let (mut st, mut fr) = (ev.state(), ev.new_frame());
            let (mut work, mut p, mut nm, mut t) = cb.mesh();
            for (j, &f) in chunk.iter().enumerate() {
                let fi = c * run + j;
                ev.eval_with(&mut st, f, &mut fr)?;
                let depth = cb.depth_slot.map_or(cb.depth, |s| fr.slots[s]);
                let shape = cb.tube.eval(&fr.curves[cb.at], depth, &mut work, &mut p, &mut nm, &mut t)
                    .with_context(|| format!("curve_mesh: '{}' on frame {}", cb.name, fr.frame))?;
                let (pb, tb, cbp) = (&pp, &tp, &cp);
                // SAFETY: frame `fi`'s rows, written by this frame only; lengths checked above.
                unsafe {
                    std::ptr::copy_nonoverlapping(p.as_ptr() as *const f32, (pb.0 as *mut f32).add(fi * vmax * 3), shape.vertices * 3);
                    std::ptr::copy_nonoverlapping(t.as_ptr() as *const u32, (tb.0 as *mut u32).add(fi * tmax * 3), shape.triangles * 3);
                    let k = (cbp.0 as *mut u64).add(fi * 2);
                    *k = shape.vertices as u64;
                    *k.add(1) = shape.triangles as u64;
                }
            }
            Ok(())
        })
    })
}

thread_local! {
    static REFUSED: RefCell<CString> = RefCell::new(CString::default());
}

/// Many curve objects' bounds ([`mkr_rig_curve_bounds`]' `kind`) on `n_frames` frames in one evaluation of each
/// frame: `names` a JSON array of object names; `bound_box` `[F, C, 8, 3]` f32. A curve refused (not a curve, an
/// empty mesh...) gets NaN rows and a line in `*refused` (JSON `[[index, message]...]`, the calling thread's text,
/// valid until its next call); only an error of the whole (a null pointer, a frame the evaluator fails) is an `Err`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_curves_bounds(
    scene: *const SceneHandle,
    names: *const u8,
    names_len: usize,
    frames: *const f64,
    n_frames: usize,
    kind: u8,
    bound_box: *mut f32,
    bound_len: usize,
    refused: *mut *const c_char,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null() && !refused.is_null(), "curves_bounds: a null pointer");
        ensure!(kind <= 1, "curves_bounds: kind {kind} (0 the object's mesh, 1 its points)");
        let core = unsafe { &*scene }.0.current();
        let names: Vec<String> = serde_json::from_str(unsafe { text(names, names_len, "curves_bounds: names")? }).context("curves_bounds: names")?;
        let frames = unsafe { slice(frames, n_frames, "curves_bounds: frames")? };
        let (n, nc) = (frames.len(), names.len());
        let bb = out_ptr(bound_box, bound_len, n * nc * 24, "bound_box")?;
        let ev = core.whole()?;
        let boxes: Vec<Result<CurveBox>> = names.iter().map(|o| CurveBox::new(&core.scene, ev, o, kind)).collect();
        // Per curve, the first failure (by frame order of the runs).
        let fails: Vec<Mutex<Option<(f64, String)>>> = (0..nc).map(|_| Mutex::new(None)).collect();
        let threads = rayon::current_num_threads().max(1);
        let run = n.div_ceil(threads * 4).max(1);
        frames.par_chunks(run).enumerate().try_for_each(|(c, chunk)| -> Result<()> {
            let (mut st, mut fr) = (ev.state(), ev.new_frame());
            let mut meshes: Vec<Option<CurveMesh>> = boxes.iter().map(|b| b.as_ref().ok().filter(|_| kind == 0).map(|b| b.mesh())).collect();
            for (j, &f) in chunk.iter().enumerate() {
                let fi = c * run + j;
                ev.eval_with(&mut st, f, &mut fr)?;
                for (k, (b, m)) in boxes.iter().zip(meshes.iter_mut()).enumerate() {
                    let corners = match b {
                        Ok(b) => b.bounds(&fr, m.as_mut()).unwrap_or_else(|e| {
                            let mut g = fails[k].lock().unwrap_or_else(|e| e.into_inner());
                            if g.as_ref().is_none_or(|(at, _)| f < *at) {
                                *g = Some((f, format!("{e:#}")));
                            }
                            [[f32::NAN; 3]; 8]
                        }),
                        Err(_) => [[f32::NAN; 3]; 8],
                    };
                    if let Some(p) = bb {
                        // SAFETY: frame `fi`'s row of curve `k`, written by this frame only; length checked above.
                        unsafe { std::ptr::copy_nonoverlapping(corners.as_ptr() as *const f32, (p.0 as *mut f32).add((fi * nc + k) * 24), 24) };
                    }
                }
            }
            Ok(())
        })?;
        let list: Vec<serde_json::Value> = boxes
            .iter()
            .zip(fails)
            .enumerate()
            .filter_map(|(k, (b, f))| match b {
                Err(e) => Some(json!([k, format!("{e:#}")])),
                Ok(_) => f.into_inner().unwrap_or_else(|e| e.into_inner()).map(|(_, m)| json!([k, m])),
            })
            .collect();
        let text = CString::new(serde_json::Value::Array(list).to_string())?;
        REFUSED.with(|r| {
            *r.borrow_mut() = text;
            unsafe { *refused = r.borrow().as_ptr() };
        });
        Ok(())
    })
}

/// Loose points skinned by armature object `arm` on `n_frames` frames, as Blender evaluates a helper mesh of them
/// parented to `arm` (identity parent inverse) with one Armature modifier on `arm` and a vertex group per bone of
/// `bone_names` (JSON array; `weights` `[n, B]` f32, a vertex in a group where its weight is above 0, groups in
/// that order): `skin::Skin::deform`'s positions (`[F, n, 3]` f32, the armature's space). `points` `[n, 3]` f32 in
/// the armature's rest space. A scoped evaluator of the armature gives its bones.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_skin_points(
    scene: *const SceneHandle,
    arm: *const u8,
    arm_len: usize,
    points: *const f32,
    n_points: usize,
    bone_names: *const u8,
    bone_names_len: usize,
    weights: *const f32,
    frames: *const f64,
    n_frames: usize,
    positions: *mut f32,
    positions_len: usize,
) -> i32 {
    guard(|| {
        ensure!(!scene.is_null(), "skin_points: a null scene");
        let core = unsafe { &*scene }.0.current();
        let sc: &Scene = &core.scene;
        let arm = unsafe { text(arm, arm_len, "skin_points: the armature")? };
        let names: Vec<String> = serde_json::from_str(unsafe { text(bone_names, bone_names_len, "skin_points: bone names")? }).context("skin_points: bone names")?;
        let pts = unsafe { slice(points as *const [f32; 3], n_points, "skin_points: points")? };
        let nb = names.len();
        let w = unsafe { slice(weights, n_points * nb, "skin_points: weights")? };
        let frames = unsafe { slice(frames, n_frames, "skin_points: frames")? };
        let out = out_ptr(positions, positions_len, n_frames * n_points * 3, "positions")?;
        ensure!(n_points > 0, "skin_points: no points");
        let aob = sc.object(arm)?;
        ensure!(aob.kind == "ARMATURE", "skin_points: '{arm}' is a {}, not an armature", aob.kind);
        let data = sc.armature(aob.data.as_deref().ok_or_else(|| anyhow!("skin_points: '{arm}' has no data"))?)?;
        let armature = ArmatureSpec {
            object: arm.to_string(),
            rest_position: data.pose_position == "REST",
            bones: data
                .bones
                .iter()
                .map(|b| BoneSpec { name: b.name.clone(), use_deform: b.use_deform, bbone_segments: b.bbone_segments, matrix_local: crate::math::mat4_rows(&b.matrix_local) })
                .collect(),
        };
        let modifier = ModifierSpec {
            name: "Armature".into(),
            kind: "ARMATURE".into(),
            show_viewport: true,
            object: Some(arm.to_string()),
            use_vertex_groups: true,
            use_bone_envelopes: false,
            use_deform_preserve_volume: false,
            use_multi_modifier: false,
            vertex_group: String::new(),
            invert_vertex_group: false,
        };
        let spec = SkinSpec { object: format!("points of '{arm}'"), keys: None, show_only_shape_key: false, active_shape_key_index: 0, modifiers: vec![modifier], armatures: vec![armature] };
        let (mut offsets, mut groups, mut wts) = (vec![0u32], Vec::new(), Vec::new());
        for v in 0..n_points {
            for (g, &x) in w[v * nb..(v + 1) * nb].iter().enumerate() {
                if x > 0.0 {
                    groups.push(g as u32);
                    wts.push(x);
                }
            }
            offsets.push(groups.len() as u32);
        }
        let mesh = Mesh {
            object: spec.object.clone(),
            name: spec.object.clone(),
            positions: pts.to_vec(),
            edges: Vec::new(),
            corner_verts: Vec::new(),
            corner_edges: Vec::new(),
            face_offsets: vec![0],
            sharp_edges: Vec::new(),
            sharp_faces: Vec::new(),
            normals_domain: crate::meshcache::NormalsDomain::Point,
            custom_normals: None,
            rest_corner_normals: Vec::new(),
            vertex_groups: names,
            deform_offsets: offsets,
            deform_groups: groups,
            deform_weights: wts,
            shape_keys: None,
            shape_key_positions: Vec::new(),
            tri_corners: Vec::new(),
            tri_faces: Vec::new(),
        };
        let skin = crate::skin::Skin::new(&mesh, &spec).with_context(|| format!("skin_points: '{arm}'"))?;
        // Only the bones the groups name (and what they depend on): the modifier reads no other.
        let pose = aob.pose.as_ref().ok_or_else(|| anyhow!("skin_points: '{arm}' has no pose"))?;
        let bones = mesh.vertex_groups.iter().filter(|g| pose.bones.iter().any(|b| &b.name == *g)).map(|g| (arm.to_string(), g.clone())).collect();
        let ev = core.whole()?.scope(&Scope { objects: vec![arm.to_string()], bones, ..Scope::default() })?;
        let o = object_index(sc, arm)?;
        let slot = ev.layout().armatures.iter().position(|&x| x == o).ok_or_else(|| anyhow!("skin_points: '{arm}' is not an armature of the scene"))?;
        let threads = rayon::current_num_threads().max(1);
        let run = n_frames.div_ceil(threads * 4).max(1);
        frames.par_chunks(run).enumerate().try_for_each(|(c, chunk)| -> Result<()> {
            let (mut st, mut fr) = (ev.state(), ev.new_frame());
            let (mut work, mut ev_out) = (skin.work(), skin.evaluated_local());
            for (j, &f) in chunk.iter().enumerate() {
                let fi = c * run + j;
                ev.eval_with(&mut st, f, &mut fr)?;
                let world = fr.matrix_world[o];
                skin.deform(&[], &world, |_| (world, &fr.bones[slot][..]), &mut work, &mut ev_out)?;
                if let Some(p) = out {
                    // SAFETY: frame `fi`'s rows, written by this frame only; length checked above.
                    unsafe { std::ptr::copy_nonoverlapping(ev_out.positions.as_ptr() as *const f32, (p.0 as *mut f32).add(fi * n_points * 3), n_points * 3) };
                }
            }
            Ok(())
        })
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_skin_free(skin: *mut SkinHandle) {
    if !skin.is_null() {
        drop(unsafe { Box::from_raw(skin) });
    }
}

// --- BVH ------------------------------------------------------------------------------------------------------------

/// A BVH over polygons or triangles (`skin::bvh`): Blender's `BVHTree.FromPolygons` answers.
pub struct BvhHandle(Bvh);

/// Over `vertices` (`[V, 3]` f64) and polygons: `face_offsets` (`[P + 1]` u32 from 0) into `corner_verts`; or, with
/// `face_offsets` null, triangles: `corner_verts` `[T, 3]` (`n_corners` = 3 T).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_bvh(
    vertices: *const f64,
    n_vertices: usize,
    face_offsets: *const u32,
    n_offsets: usize,
    corner_verts: *const u32,
    n_corners: usize,
    out: *mut *mut BvhHandle,
) -> i32 {
    guard(|| {
        let v = unsafe { slice(vertices as *const DVec3, n_vertices, "bvh: vertices")? };
        let corners = unsafe { slice(corner_verts, n_corners, "bvh: corners")? };
        if let Some(&c) = corners.iter().find(|&&c| c as usize >= n_vertices) {
            bail!("bvh: corner vertex {c} of {n_vertices} vertices");
        }
        let tree = if face_offsets.is_null() {
            ensure!(n_corners % 3 == 0, "bvh: {n_corners} triangle corners, not a multiple of 3");
            let tris = unsafe { slice(corner_verts as *const [u32; 3], n_corners / 3, "bvh: triangles")? };
            Bvh::from_triangles(v, tris)?
        } else {
            let off = unsafe { slice(face_offsets, n_offsets, "bvh: face_offsets")? };
            ensure!(off.first() == Some(&0) && off.windows(2).all(|w| w[0] <= w[1]), "bvh: face_offsets must start at 0 and not decrease");
            ensure!(*off.last().unwrap() as usize == n_corners, "bvh: face_offsets end at {}, {n_corners} corners", off.last().unwrap());
            Bvh::from_polygons(v, off, corners)?
        };
        unsafe { put(out, BvhHandle(tree)) }
    })
}

/// Queries in parallel: `rays` null: `find_nearest(points[q], distance[q])`; else `ray_cast(points[q], rays[q],
/// distance[q])`. Per query: `location`, `normal` `[Q, 3]` f64, `index` i64 (-1: no hit; the others then NaN),
/// `distance` f64. `distance` `[Q]` (infinity: no limit).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_bvh_query(
    bvh: *const BvhHandle,
    points: *const f64,
    rays: *const f64,
    distance: *const f64,
    n_queries: usize,
    location: *mut f64,
    normal: *mut f64,
    index: *mut i64,
    hit_distance: *mut f64,
) -> i32 {
    guard(|| {
        ensure!(!bvh.is_null(), "bvh_query: a null tree");
        let t = &unsafe { &*bvh }.0;
        let n = n_queries;
        let p = unsafe { slice(points as *const DVec3, n, "bvh_query: points")? };
        let r = if rays.is_null() { None } else { Some(unsafe { slice(rays as *const DVec3, n, "bvh_query: rays")? }) };
        let d = unsafe { slice(distance, n, "bvh_query: distance")? };
        for (ptr, what) in [(location as *const u8, "location"), (normal as *const u8, "normal"), (index as *const u8, "index"), (hit_distance as *const u8, "distance")] {
            ensure!(n == 0 || (!ptr.is_null() && (ptr as usize) % 8 == 0), "bvh_query: {what}: a null or misaligned pointer");
        }
        let (loc, nor, idx, dis) = if n == 0 {
            (&mut [][..], &mut [][..], &mut [][..], &mut [][..])
        } else {
            unsafe {
                (
                    std::slice::from_raw_parts_mut(location as *mut [f64; 3], n),
                    std::slice::from_raw_parts_mut(normal as *mut [f64; 3], n),
                    std::slice::from_raw_parts_mut(index, n),
                    std::slice::from_raw_parts_mut(hit_distance, n),
                )
            }
        };
        (loc, nor, idx, dis).into_par_iter().enumerate().with_min_len(256).for_each(|(q, (l, nn, i, dd))| {
            let hit = match r {
                None => t.find_nearest(p[q], d[q]),
                Some(r) => t.ray_cast(p[q], r[q], d[q]),
            };
            match hit {
                Some(h) => {
                    *l = h.location.to_array();
                    *nn = h.normal.to_array();
                    *i = h.index as i64;
                    *dd = h.distance;
                }
                None => {
                    *l = [f64::NAN; 3];
                    *nn = [f64::NAN; 3];
                    *i = -1;
                    *dd = f64::NAN;
                }
            }
        });
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_bvh_triangle_count(bvh: *const BvhHandle) -> usize {
    if bvh.is_null() { 0 } else { unsafe { &*bvh }.0.triangle_count() }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_bvh_free(bvh: *mut BvhHandle) {
    if !bvh.is_null() {
        drop(unsafe { Box::from_raw(bvh) });
    }
}

// --- Handles --------------------------------------------------------------------------------------------------------

/// `handles::normalise_keys`: the keys `FCurve.update()` leaves from `n` frames as written. Writes `kept` (`*n_kept`
/// of them, at most `n`): `from` (u64, the key whose data each takes) and `frame` (f64).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_normalise_keys(frames: *const f64, n: usize, from: *mut u64, frame: *mut f64, n_kept: *mut usize) -> i32 {
    guard(|| {
        let fr = unsafe { slice(frames, n, "normalise_keys: frames")? };
        let kept = handles::normalise_keys(fr)?;
        ensure!(!n_kept.is_null(), "normalise_keys: a null count");
        ensure!(kept.is_empty() || (!from.is_null() && !frame.is_null() && from.is_aligned() && frame.is_aligned()), "normalise_keys: a null or misaligned output");
        for (i, k) in kept.iter().enumerate() {
            unsafe {
                *from.add(i) = k.from as u64;
                *frame.add(i) = k.frame;
            }
        }
        unsafe { *n_kept = kept.len() };
        Ok(())
    })
}

/// `handles::recalc_handles_many`: many curves' handles as `FCurve.update()` leaves them, in parallel. Curve `c`'s keys
/// are `key_start[c]..key_start[c + 1]` (`[C + 1]` u64 from 0) of `frames`, `values` (f64, normalised keys, Blender's
/// 32-bit numbers), `left_types`, `right_types` (u8, RNA's: FREE 0, AUTO 1, VECTOR 2, ALIGNED 3, AUTO_CLAMPED 4) and
/// `handles` (`[N, 4]` f64: left frame, value, right frame, value; read for FREE and ALIGNED, written for all);
/// per curve `smoothing` (0 NONE, 1 CONT_ACCEL), `extrapolation` (0 CONSTANT, 1 LINEAR), `cyclic` (0, 1).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_recalc_handles(
    n_curves: usize,
    key_start: *const u64,
    frames: *const f64,
    values: *const f64,
    left_types: *const u8,
    right_types: *const u8,
    smoothing: *const u8,
    extrapolation: *const u8,
    cyclic: *const u8,
    handles_io: *mut f64,
) -> i32 {
    guard(|| unsafe {
        recalc_handles_c(n_curves, key_start, frames, values, left_types, right_types, smoothing, extrapolation, cyclic, std::ptr::null(), handles_io)
    })
}

/// [`mkr_rig_recalc_handles`] of keys just made: every key's stored handles first `init` (`[4]` f64: left frame,
/// value, right frame, value, each relative to nothing: as written), set on all cores beside the computation, so
/// `handles` (`[N, 4]` f64) is only written.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn mkr_rig_recalc_handles_init(
    n_curves: usize,
    key_start: *const u64,
    frames: *const f64,
    values: *const f64,
    left_types: *const u8,
    right_types: *const u8,
    smoothing: *const u8,
    extrapolation: *const u8,
    cyclic: *const u8,
    init: *const f64,
    handles_out: *mut f64,
) -> i32 {
    guard(|| unsafe {
        ensure!(!init.is_null(), "recalc_handles_init: a null init");
        recalc_handles_c(n_curves, key_start, frames, values, left_types, right_types, smoothing, extrapolation, cyclic, init, handles_out)
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn recalc_handles_c(
    n_curves: usize,
    key_start: *const u64,
    frames: *const f64,
    values: *const f64,
    left_types: *const u8,
    right_types: *const u8,
    smoothing: *const u8,
    extrapolation: *const u8,
    cyclic: *const u8,
    init: *const f64,
    handles_io: *mut f64,
) -> Result<()> {
    let ks = unsafe { slice(key_start, n_curves + 1, "recalc_handles: key_start")? };
    let n = *ks.last().unwrap() as usize;
    check_offsets(ks, n, "recalc_handles: key_start")?;
    let fr = unsafe { slice(frames, n, "recalc_handles: frames")? };
    let va = unsafe { slice(values, n, "recalc_handles: values")? };
    let types = |p: *const u8, what: &str| -> Result<Vec<HandleType>> {
        unsafe { slice(p, n, what)? }.par_iter().map(|&t| HandleType::from_rna(t)).collect()
    };
    let (lt, rt) = (types(left_types, "recalc_handles: left types")?, types(right_types, "recalc_handles: right types")?);
    let sm = unsafe { slice(smoothing, n_curves, "recalc_handles: smoothing")? };
    let ex = unsafe { slice(extrapolation, n_curves, "recalc_handles: extrapolation")? };
    let cy = unsafe { slice(cyclic, n_curves, "recalc_handles: cyclic")? };
    let init = if init.is_null() { None } else { Some(unsafe { *(init as *const [f64; 4]) }) };
    let curves = (0..n_curves)
        .map(|c| {
            let smoothing = match sm[c] {
                0 => Smoothing::None,
                1 => Smoothing::ContAccel,
                s => bail!("recalc_handles: curve {c}: unknown smoothing code {s} (0 NONE, 1 CONT_ACCEL)"),
            };
            ensure!(ex[c] <= 1 && cy[c] <= 1, "recalc_handles: curve {c}: extrapolation {} or cyclic {} not 0 or 1", ex[c], cy[c]);
            Ok(CurveRange { start: ks[c] as usize, count: (ks[c + 1] - ks[c]) as usize, smoothing, ends: Ends { linear: ex[c] == 1, cyclic: cy[c] == 1 } })
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(n == 0 || (!handles_io.is_null() && handles_io.is_aligned()), "recalc_handles: a null or misaligned handles array");
    let h = if n == 0 { &mut [][..] } else { unsafe { std::slice::from_raw_parts_mut(handles_io as *mut [f64; 4], n) } };
    handles::recalc_handles_many_init(fr, va, &lt, &rt, &curves, init, h)
}

/// `n` rows of `row_bytes` bytes each at `dst` set to the bytes of `row`, on all cores (a column of constant values
/// filled fast: the pages of a new array are first touched by many threads).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_fill_rows(dst: *mut u8, n: usize, row: *const u8, row_bytes: usize) -> i32 {
    guard(|| {
        let row = unsafe { slice(row, row_bytes, "fill_rows: row")? };
        if n == 0 || row_bytes == 0 {
            return Ok(());
        }
        ensure!(!dst.is_null(), "fill_rows: a null dst");
        let d = unsafe { std::slice::from_raw_parts_mut(dst, n * row_bytes) };
        d.par_chunks_mut(row_bytes * 4096).for_each(|c| {
            for r in c.chunks_exact_mut(row_bytes) {
                r.copy_from_slice(row);
            }
        });
        Ok(())
    })
}

// --- Holds (the stepped stage) ------------------------------------------------------------------------------------

/// The curves and windows of [`mkr_rig_held_counts`] and [`mkr_rig_hold`]. Curve `c`'s keys are
/// `key_start[c]..key_start[c + 1]` (`[C + 1]` u64 from 0) of `frame`, `value` (f32) and `interp` (u8, the scene file's
/// codes); its handle rows, when `ext_start` is not null and `ext_start[c] >= 0`, rows `ext_start[c]..` (as many as
/// its keys) of `ext_f32` (`[M, 7]`: left x, y, right x, y, back, amplitude, period) and `ext_u8` (`[M, 3]`: left
/// type, right type, easing). Per curve: `extrapolation` (0 CONSTANT, 1 LINEAR), `flags` ([`DISCRETE`],
/// [`INTEGER`]), `smoothing` (0 NONE, 1 CONT_ACCEL), and its windows `win_first[c]..win_first[c] + win_count[c]` (in
/// time order; curves may share them). Window `w`'s steps are `steps[step_start[w]..step_start[w + 1]]`
/// (`step_start` `[W + 1]` u64 from 0), its end `to[w]`.
#[repr(C)]
pub struct HoldIn {
    pub n_curves: usize,
    pub key_start: *const u64,
    pub frame: *const f32,
    pub value: *const f32,
    pub interp: *const u8,
    pub ext_start: *const i64,
    pub ext_f32: *const f32,
    pub ext_u8: *const u8,
    pub n_ext: usize,
    pub extrapolation: *const u8,
    pub flags: *const u8,
    pub smoothing: *const u8,
    pub win_first: *const u64,
    pub win_count: *const u64,
    pub n_windows: usize,
    pub step_start: *const u64,
    pub steps: *const f64,
    pub to: *const f64,
}

/// Held keys' columns: `n` keys of `frame`, `value` (f32), `interp` (u8), `ext_f32` (`[n, 7]` f32), `ext_u8`
/// (`[n, 3]` u8).
#[repr(C)]
pub struct KeysOut {
    pub n: usize,
    pub frame: *mut f32,
    pub value: *mut f32,
    pub interp: *mut u8,
    pub ext_f32: *mut f32,
    pub ext_u8: *mut u8,
}

impl KeysOut {
    unsafe fn keys<'a>(&self) -> Result<held::KeysMut<'a>> {
        let n = self.n;
        let m = |p: *mut u8, align: usize, what: &str| -> Result<()> {
            ensure!(n == 0 || (!p.is_null() && (p as usize) % align == 0), "held: out {what}: a null or misaligned pointer");
            Ok(())
        };
        m(self.frame as *mut u8, 4, "frame")?;
        m(self.value as *mut u8, 4, "value")?;
        m(self.interp, 1, "interp")?;
        m(self.ext_f32 as *mut u8, 4, "ext_f32")?;
        m(self.ext_u8, 1, "ext_u8")?;
        let s = |p: *mut u8, len: usize| if n == 0 { &mut [][..] } else { unsafe { std::slice::from_raw_parts_mut(p, len) } };
        Ok(held::KeysMut {
            frame: bytemuck::cast_slice_mut(s(self.frame as *mut u8, 4 * n)),
            value: bytemuck::cast_slice_mut(s(self.value as *mut u8, 4 * n)),
            interp: s(self.interp, n),
            ext_f32: bytemuck::cast_slice_mut(s(self.ext_f32 as *mut u8, 28 * n)),
            ext_u8: bytemuck::cast_slice_mut(s(self.ext_u8, 3 * n)),
        })
    }
}

/// [`HoldIn`] read: the windows, and per curve its keys, setting and window range.
struct Holds<'a> {
    windows: Vec<held::Window<'a>>,
    curves: Vec<(held::Keys<'a>, held::Setting, std::ops::Range<usize>)>,
}

impl<'a> Holds<'a> {
    unsafe fn read(h: *const HoldIn) -> Result<Holds<'a>> {
        ensure!(!h.is_null(), "held: a null input");
        let h = unsafe { &*h };
        let nc = h.n_curves;
        let ks = unsafe { slice(h.key_start, nc + 1, "held: key_start")? };
        let n = *ks.last().unwrap() as usize;
        check_offsets(ks, n, "held: key_start")?;
        let frame = unsafe { slice(h.frame, n, "held: frame")? };
        let value = unsafe { slice(h.value, n, "held: value")? };
        let interp = unsafe { slice(h.interp, n, "held: interp")? };
        let ext_f32 = unsafe { slice(h.ext_f32 as *const [f32; 7], h.n_ext, "held: ext_f32")? };
        let ext_u8 = unsafe { slice(h.ext_u8 as *const [u8; 3], h.n_ext, "held: ext_u8")? };
        let ext_start = if h.ext_start.is_null() { None } else { Some(unsafe { slice(h.ext_start, nc, "held: ext_start")? }) };
        let ex = unsafe { slice(h.extrapolation, nc, "held: extrapolation")? };
        let fl = unsafe { slice(h.flags, nc, "held: flags")? };
        let sm = unsafe { slice(h.smoothing, nc, "held: smoothing")? };
        let wf = unsafe { slice(h.win_first, nc, "held: win_first")? };
        let wc = unsafe { slice(h.win_count, nc, "held: win_count")? };
        let nw = h.n_windows;
        let ss = unsafe { slice(h.step_start, nw + 1, "held: step_start")? };
        let ns = *ss.last().unwrap() as usize;
        check_offsets(ss, ns, "held: step_start")?;
        let steps = unsafe { slice(h.steps, ns, "held: steps")? };
        let to = unsafe { slice(h.to, nw, "held: to")? };
        let windows = (0..nw).map(|w| held::Window { steps: &steps[ss[w] as usize..ss[w + 1] as usize], to: to[w] }).collect();
        let curves = (0..nc)
            .map(|c| {
                let k = ks[c] as usize..ks[c + 1] as usize;
                let ext = match ext_start.map(|e| e[c]) {
                    None | Some(-1) => None,
                    Some(e) => {
                        let e = usize::try_from(e).map_err(|_| anyhow!("held: curve {c}: ext_start {e}"))?;
                        ensure!(e + k.len() <= h.n_ext, "held: curve {c}: handle rows {e}..{} of {}", e + k.len(), h.n_ext);
                        Some((&ext_f32[e..e + k.len()], &ext_u8[e..e + k.len()]))
                    }
                };
                let keys = held::Keys { frame: &frame[k.clone()], value: &value[k.clone()], interp: &interp[k], ext };
                let extrapolation = match ex[c] {
                    0 => Extrapolation::Constant,
                    1 => Extrapolation::Linear,
                    e => bail!("held: curve {c}: unknown extrapolation code {e}"),
                };
                ensure!(fl[c] & !(DISCRETE | INTEGER) == 0, "held: curve {c}: unknown flags {:#x}", fl[c]);
                let kind = ValueKind { discrete: fl[c] & DISCRETE != 0, integer: fl[c] & INTEGER != 0 };
                let smoothing = match sm[c] {
                    0 => Smoothing::None,
                    1 => Smoothing::ContAccel,
                    s => bail!("held: curve {c}: unknown smoothing code {s}"),
                };
                let (a, b) = (wf[c] as usize, wf[c] as usize + wc[c] as usize);
                ensure!(b <= nw, "held: curve {c}: windows {a}..{b} of {nw}");
                Ok((keys, held::Setting { extrapolation, kind, smoothing }, a..b))
            })
            .collect::<Result<_>>()?;
        Ok(Holds { windows, curves })
    }

    fn batch(&self) -> Vec<held::HoldCurve<'_>> {
        self.curves.iter().map(|(keys, setting, w)| held::HoldCurve { keys: *keys, setting: *setting, windows: &self.windows[w.clone()] }).collect()
    }
}

/// The first pass of the stepped stage's holds: each curve's number of held keys into `counts` (`[C]` u64).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_held_counts(input: *const HoldIn, counts: *mut u64) -> i32 {
    guard(|| {
        let h = unsafe { Holds::read(input)? };
        let n = held::held_counts(&h.batch())?;
        ensure!(n.is_empty() || (!counts.is_null() && counts.is_aligned()), "held_counts: a null or misaligned counts");
        for (i, &c) in n.iter().enumerate() {
            unsafe { *counts.add(i) = c as u64 };
        }
        Ok(())
    })
}

/// The second pass, in parallel: every curve's held keys into `out` (curve after curve, curve `c` `counts[c]` keys).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_hold(input: *const HoldIn, counts: *const u64, out: *const KeysOut) -> i32 {
    guard(|| {
        let h = unsafe { Holds::read(input)? };
        let counts: Vec<usize> = unsafe { slice(counts, h.curves.len(), "hold: counts")? }.iter().map(|&c| c as usize).collect();
        ensure!(!out.is_null(), "hold: a null out");
        let keys = unsafe { (*out).keys()? };
        held::hold_batch(&h.batch(), &counts, keys)
    })
}

/// `held::clock`: the two keys `_clock` writes on an NLA strip, from `start` to `end` (`[frame, time]`) under auto
/// smoothing `smoothing` (0 NONE, 1 CONT_ACCEL), into `out` (`n` = 2).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_clock(start: *const f32, end: *const f32, smoothing: u8, out: *const KeysOut) -> i32 {
    guard(|| {
        let s = unsafe { slice(start, 2, "clock: start")? };
        let e = unsafe { slice(end, 2, "clock: end")? };
        let sm = match smoothing {
            0 => Smoothing::None,
            1 => Smoothing::ContAccel,
            x => bail!("clock: unknown smoothing code {x}"),
        };
        let rows = held::clock([s[0], s[1]], [e[0], e[1]], sm)?;
        ensure!(!out.is_null() && unsafe { (*out).n } == 2, "clock: out must hold 2 keys");
        let mut keys = unsafe { (*out).keys()? };
        keys.write(&rows);
        Ok(())
    })
}

// --- Placing objects ------------------------------------------------------------------------------------------------

/// Rotation mode codes of [`mkr_rig_apply_world`].
const ROTATION_MODES: [&str; 8] = ["QUATERNION", "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX", "AXIS_ANGLE"];

/// Channels as 30 numbers: location 3, rotation_euler 3, rotation_quaternion 4 `(w, x, y, z)`, rotation_axis_angle 4,
/// scale 3, delta_location 3, delta_rotation_euler 3, delta_rotation_quaternion 4, delta_scale 3.
fn channels_from(c: &[f64], mode: u8) -> Result<object::Channels> {
    let mode = ROTATION_MODES.get(mode as usize).ok_or_else(|| anyhow!("unknown rotation mode code {mode}"))?;
    let v3 = |i: usize| DVec3::new(c[i], c[i + 1], c[i + 2]);
    let q = |i: usize| crate::math::quat_wxyz([c[i], c[i + 1], c[i + 2], c[i + 3]]);
    Ok(object::Channels {
        location: v3(0),
        rotation_mode: crate::math::RotationMode::from_blender(mode)?,
        rotation_euler: v3(3),
        rotation_quaternion: q(6),
        rotation_axis_angle: [c[10], c[11], c[12], c[13]],
        scale: v3(14),
        delta_location: v3(17),
        delta_rotation_euler: v3(20),
        delta_rotation_quaternion: q(23),
        delta_scale: v3(27),
    })
}

fn channels_to(ch: &object::Channels, out: &mut [f64]) {
    let q = crate::math::wxyz(ch.rotation_quaternion);
    let dq = crate::math::wxyz(ch.delta_rotation_quaternion);
    let a = ch.rotation_axis_angle;
    let v = [
        ch.location.x, ch.location.y, ch.location.z,
        ch.rotation_euler.x, ch.rotation_euler.y, ch.rotation_euler.z,
        q[0], q[1], q[2], q[3],
        a[0], a[1], a[2], a[3],
        ch.scale.x, ch.scale.y, ch.scale.z,
        ch.delta_location.x, ch.delta_location.y, ch.delta_location.z,
        ch.delta_rotation_euler.x, ch.delta_rotation_euler.y, ch.delta_rotation_euler.z,
        dq[0], dq[1], dq[2], dq[3],
        ch.delta_scale.x, ch.delta_scale.y, ch.delta_scale.z,
    ];
    out.copy_from_slice(&v);
}

fn rows_f32(m: &glam::Mat4) -> [f32; 16] {
    m.transpose().to_cols_array()
}

/// The inputs of [`mkr_rig_apply_world`], `n` objects: `world` `[n, 16]` f32 (the matrix assigned, row-major);
/// `channels` `[n, 30]` f64 (as stored: [`channels_from`]'s order) and `rotation_mode` `[n]` u8 (QUATERNION 0,
/// XYZ 1, XZY 2, YXZ 3, YZX 4, ZXY 5, ZYX 6, AXIS_ANGLE 7); `parent_kind` `[n]` u8 (0 none, 1 an object, armature or
/// lattice: `parent` its `matrix_world`; 2 a bone: `parent` the armature object's `matrix_world`, `bone_matrix` the
/// `pose_bone.matrix`, `bone_length`, `bone_relative` (`use_relative_parent`, u8), `bone_matrix_local`); with a
/// parent, `parent_inverse` (`matrix_parent_inverse`). Matrices `[n, 16]` f64 row-major, Blender's 32-bit values;
/// an array no object needs may be null.
#[repr(C)]
pub struct PlaceIn {
    pub n: usize,
    pub world: *const f32,
    pub channels: *const f64,
    pub rotation_mode: *const u8,
    pub parent_kind: *const u8,
    pub parent: *const f64,
    pub parent_inverse: *const f64,
    pub bone_matrix: *const f64,
    pub bone_length: *const f64,
    pub bone_relative: *const u8,
    pub bone_matrix_local: *const f64,
}

/// What `ob.matrix_world = world` stores (`object::apply_world`, Blender's bits), for `n` objects: `channels` `[n,
/// 30]` f64 (location, the rotation of its mode and scale new, the rest as given), `matrix_basis`, `matrix_local`,
/// `matrix_world` `[n, 16]` f32 row-major (each may be null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_apply_world(
    input: *const PlaceIn,
    channels: *mut f64,
    matrix_basis: *mut f32,
    matrix_local: *mut f32,
    matrix_world: *mut f32,
) -> i32 {
    guard(|| {
        ensure!(!input.is_null(), "apply_world: a null input");
        let p = unsafe { &*input };
        let n = p.n;
        let world = unsafe { slice(p.world as *const [f32; 16], n, "apply_world: world")? };
        let ch = unsafe { slice(p.channels as *const [f64; 30], n, "apply_world: channels")? };
        let modes = unsafe { slice(p.rotation_mode, n, "apply_world: rotation_mode")? };
        let kinds = unsafe { slice(p.parent_kind, n, "apply_world: parent_kind")? };
        let any = |k: u8| kinds.iter().any(|&x| x == k);
        let opt16 = |ptr: *const f64, need: bool, what: &str| -> Result<&[[f64; 16]]> {
            if !need {
                return Ok(&[]);
            }
            unsafe { slice(ptr as *const [f64; 16], n, what) }
        };
        let parent = opt16(p.parent, any(1) || any(2), "apply_world: parent")?;
        let pinv = opt16(p.parent_inverse, any(1) || any(2), "apply_world: parent_inverse")?;
        let bm = opt16(p.bone_matrix, any(2), "apply_world: bone_matrix")?;
        let bl = opt16(p.bone_matrix_local, any(2), "apply_world: bone_matrix_local")?;
        let blen = if any(2) { unsafe { slice(p.bone_length, n, "apply_world: bone_length")? } } else { &[] };
        let brel = if any(2) { unsafe { slice(p.bone_relative, n, "apply_world: bone_relative")? } } else { &[] };
        let outs = [(channels as *mut u8, 8), (matrix_basis as *mut u8, 4), (matrix_local as *mut u8, 4), (matrix_world as *mut u8, 4)];
        for (o, align) in outs {
            ensure!(o.is_null() || (o as usize) % align == 0, "apply_world: a misaligned output");
        }
        for i in 0..n {
            let cur = channels_from(&ch[i], modes[i]).with_context(|| format!("apply_world: object {i}"))?;
            let m = glam::Mat4::from_cols_array(&world[i]).transpose();
            let par = match kinds[i] {
                0 => None,
                1 => Some(object::Parent::Object(mat4_rows(&parent[i]))),
                2 => Some(object::Parent::Bone {
                    armature: mat4_rows(&parent[i]),
                    bone: object::BoneParent {
                        matrix: mat4_rows(&bm[i]),
                        length: blen[i],
                        use_relative_parent: brel[i] != 0,
                        matrix_local: mat4_rows(&bl[i]),
                    },
                }),
                k => bail!("apply_world: object {i}: unknown parent kind {k}"),
            };
            let inv = if kinds[i] == 0 { DMat4::IDENTITY } else { mat4_rows(&pinv[i]) };
            let placed = object::apply_world(&m, &cur, par.as_ref().map(|q| (q, &inv)));
            unsafe {
                if !channels.is_null() {
                    channels_to(&placed.channels, std::slice::from_raw_parts_mut(channels.add(i * 30), 30));
                }
                for (o, mm) in [(matrix_basis, &placed.matrix_basis), (matrix_local, &placed.matrix_local), (matrix_world, &placed.matrix_world)] {
                    if !o.is_null() {
                        std::ptr::copy_nonoverlapping(rows_f32(mm).as_ptr(), o.add(i * 16), 16);
                    }
                }
            }
        }
        Ok(())
    })
}

/// Sampled bones' world frames as the sim stage reads its sources (`sim.sample_sources`), on all cores over the
/// frames: of the `nb` matrices a frame of `mats` (`[F, nb, 16]` f32 row-major), the `k` picked ones (`pick`), each
/// multiplied after `world` (`[F, 16]` f32, the armature's world matrix; null: taken as they are) as mathutils'
/// Matrix @ Matrix (`xf.matmul`: each product in 32 bits, summed in 64 from +0.0 left to right, rounded to 32); then
/// in 64 bits (`geom.unscaled`'s): column `cols[i]` of `pos` (`[F, s, 3]`) the translation and of `rot` (`[F, s, 9]`)
/// the 3x3 part with each column divided by its length (its squares summed left to right; at least 1e-12).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_world_frames(
    frames: usize,
    nb: usize,
    mats: *const f32,
    world: *const f32,
    k: usize,
    pick: *const u64,
    cols: *const u64,
    s: usize,
    pos: *mut f64,
    rot: *mut f64,
) -> i32 {
    guard(|| {
        let m = unsafe { slice(mats as *const [f32; 16], frames * nb, "world_frames: matrices")? };
        let w = if world.is_null() { None } else { Some(unsafe { slice(world as *const [f32; 16], frames, "world_frames: world")? }) };
        let pick = unsafe { slice(pick, k, "world_frames: pick")? };
        let cols = unsafe { slice(cols, k, "world_frames: cols")? };
        ensure!(pick.iter().all(|&i| (i as usize) < nb), "world_frames: a pick past {nb} matrices");
        ensure!(cols.iter().all(|&j| (j as usize) < s), "world_frames: a column past {s}");
        if frames == 0 || k == 0 {
            return Ok(());
        }
        ensure!(!pos.is_null() && pos.is_aligned() && !rot.is_null() && rot.is_aligned(), "world_frames: a null or misaligned out");
        let p = unsafe { std::slice::from_raw_parts_mut(pos, frames * s * 3) };
        let r = unsafe { std::slice::from_raw_parts_mut(rot, frames * s * 9) };
        p.par_chunks_mut(s * 3).zip(r.par_chunks_mut(s * 9)).enumerate().for_each(|(f, (pf, rf))| {
            for (&i, &j) in pick.iter().zip(cols) {
                let b = &m[f * nb + i as usize];
                let a = match w {
                    Some(w) => {
                        let a = &w[f];
                        let mut out = [0f32; 16];
                        for row in 0..4 {
                            for col in 0..4 {
                                let mut acc = 0.0f64;
                                for t in 0..4 {
                                    acc += (a[row * 4 + t] * b[t * 4 + col]) as f64;
                                }
                                out[row * 4 + col] = acc as f32;
                            }
                        }
                        out
                    }
                    None => *b,
                };
                let j = j as usize;
                for row in 0..3 {
                    pf[j * 3 + row] = a[row * 4 + 3] as f64;
                }
                for col in 0..3 {
                    let (x, y, z) = (a[col] as f64, a[4 + col] as f64, a[8 + col] as f64);
                    let n = ((x * x + y * y) + z * z).sqrt();
                    let d = if n.is_nan() || n >= 1e-12 { n } else { 1e-12 };
                    rf[j * 9 + col] = x / d;
                    rf[j * 9 + 3 + col] = y / d;
                    rf[j * 9 + 6 + col] = z / d;
                }
            }
        });
        Ok(())
    })
}

/// The sim stage's test of which collider items stay out of a pass's reach on every frame (`sim._Pass.near`), on
/// all cores over the items. Item `i` is the point `points[i]` in the frame of column `cols[i]` of `pos` (`[F, u,
/// 3]`) and `rot` (`[F, u, 9]`): on frame `f` `pos + rot @ point` (`exact.mv`: the products summed left to right),
/// with bounding radius `rad[i]`. It is far for sure when `min_f(sqrt(|c - mid[f]|²) - span[f]) - rad > sure_cut`
/// (the squares summed as numpy's einsum sums three: (x² + z²) + y²); otherwise far when on every frame and anchor
/// `a` (`at` `[F, n_at, 3]`, `reach` `[n_at]`) `(sqrt(|c - at|²) - reach[a]) - rad > cut` (the squares left to right,
/// as `np.linalg.norm`). A NaN is never far. `far[i]` 1 or 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_sim_far(
    frames: usize,
    u: usize,
    pos: *const f64,
    rot: *const f64,
    k: usize,
    cols: *const u64,
    points: *const f64,
    rad: *const f64,
    mid: *const f64,
    span: *const f64,
    n_at: usize,
    at: *const f64,
    reach: *const f64,
    cut: f64,
    sure_cut: f64,
    far: *mut u8,
) -> i32 {
    guard(|| {
        let pos = unsafe { slice(pos as *const [f64; 3], frames * u, "sim_far: pos")? };
        let rot = unsafe { slice(rot as *const [f64; 9], frames * u, "sim_far: rot")? };
        let cols = unsafe { slice(cols, k, "sim_far: cols")? };
        let points = unsafe { slice(points as *const [f64; 3], k, "sim_far: points")? };
        let rad = unsafe { slice(rad, k, "sim_far: rad")? };
        let mid = unsafe { slice(mid as *const [f64; 3], frames, "sim_far: mid")? };
        let span = unsafe { slice(span, frames, "sim_far: span")? };
        let at = unsafe { slice(at as *const [f64; 3], frames * n_at, "sim_far: at")? };
        let reach = unsafe { slice(reach, n_at, "sim_far: reach")? };
        ensure!(cols.iter().all(|&c| (c as usize) < u), "sim_far: a column past {u}");
        if k == 0 {
            return Ok(());
        }
        ensure!(!far.is_null(), "sim_far: a null out");
        let out = unsafe { std::slice::from_raw_parts_mut(far, k) };
        out.par_iter_mut().enumerate().for_each(|(i, o)| {
            let (c, p, r) = (cols[i] as usize, points[i], rad[i]);
            let centre = |f: usize| {
                let (m, t) = (&rot[f * u + c], &pos[f * u + c]);
                std::array::from_fn::<f64, 3, _>(|n| t[n] + ((m[n * 3] * p[0] + m[n * 3 + 1] * p[1]) + m[n * 3 + 2] * p[2]))
            };
            let mut low = f64::INFINITY;
            let mut nan = false;
            for f in 0..frames {
                let c = centre(f);
                let d = [c[0] - mid[f][0], c[1] - mid[f][1], c[2] - mid[f][2]];
                let v = ((d[0] * d[0] + d[2] * d[2]) + d[1] * d[1]).sqrt() - span[f];
                if v.is_nan() {
                    nan = true;
                    break;
                }
                low = low.min(v);
            }
            if !nan && low - r > sure_cut {
                *o = 1;
                return;
            }
            *o = (0..frames).all(|f| {
                let c = centre(f);
                (0..n_at).all(|a| {
                    let q = &at[f * n_at + a];
                    let d = [c[0] - q[0], c[1] - q[1], c[2] - q[2]];
                    ((d[0] * d[0] + d[1] * d[1]) + d[2] * d[2]).sqrt() - reach[a] - r > cut
                })
            }) as u8;
        });
        Ok(())
    })
}

/// The sim stage's source quaternions (`sim._quats`), on all cores over the columns: for each column `cols[i]` of
/// `rot` (`[F, u, 9]` f64 rotations), on every frame the unit quaternion w x y z of `geom.mat_to_quat` (Shepperd's:
/// the case of the largest of the trace and the diagonal, the first on a tie; divided by its length, the squares
/// summed left to right), then made sign-continuous along the frames as `sim._continuous` (a frame flips where its
/// dot with the frame before, numpy's einsum order (p0 + p2) + (p1 + p3) on the unflipped quaternions, is negative,
/// counting again where it is neither negative nor positive), into `out[i]` (`[k, F, 4]` f64).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_sim_quats(frames: usize, u: usize, rot: *const f64, k: usize, cols: *const u64, out: *mut f64) -> i32 {
    guard(|| {
        let rot = unsafe { slice(rot as *const [f64; 9], frames * u, "sim_quats: rot")? };
        let cols = unsafe { slice(cols, k, "sim_quats: cols")? };
        ensure!(cols.iter().all(|&c| (c as usize) < u), "sim_quats: a column past {u}");
        if k == 0 || frames == 0 {
            return Ok(());
        }
        ensure!(!out.is_null() && out.is_aligned(), "sim_quats: a null or misaligned out");
        let o = unsafe { std::slice::from_raw_parts_mut(out as *mut [f64; 4], k * frames) };
        o.par_chunks_mut(frames).zip(cols.par_iter()).for_each(|(q, &c)| {
            for (f, qf) in q.iter_mut().enumerate() {
                let r = &rot[f * u + c as usize];
                let g = |i: usize, j: usize| r[i * 3 + j];
                let t = [g(0, 0) + g(1, 1) + g(2, 2), g(0, 0), g(1, 1), g(2, 2)];
                let mut case = 0;
                for i in 1..4 {
                    if t[case].is_nan() {
                        break;
                    }
                    if t[i] > t[case] || t[i].is_nan() {
                        case = i;
                    }
                }
                let root = |x: f64| 2.0 * (if x.is_nan() || x >= 1e-12 { x } else { 1e-12 }).sqrt();
                let v = match case {
                    0 => {
                        let s = root(1.0 + t[0]);
                        [0.25 * s, (g(2, 1) - g(1, 2)) / s, (g(0, 2) - g(2, 0)) / s, (g(1, 0) - g(0, 1)) / s]
                    }
                    1 => {
                        let s = root(1.0 + g(0, 0) - g(1, 1) - g(2, 2));
                        [(g(2, 1) - g(1, 2)) / s, 0.25 * s, (g(0, 1) + g(1, 0)) / s, (g(0, 2) + g(2, 0)) / s]
                    }
                    2 => {
                        let s = root(1.0 - g(0, 0) + g(1, 1) - g(2, 2));
                        [(g(0, 2) - g(2, 0)) / s, (g(0, 1) + g(1, 0)) / s, 0.25 * s, (g(1, 2) + g(2, 1)) / s]
                    }
                    _ => {
                        let s = root(1.0 - g(0, 0) - g(1, 1) + g(2, 2));
                        [(g(1, 0) - g(0, 1)) / s, (g(0, 2) + g(2, 0)) / s, (g(1, 2) + g(2, 1)) / s, 0.25 * s]
                    }
                };
                let n = (((v[0] * v[0] + v[1] * v[1]) + v[2] * v[2]) + v[3] * v[3]).sqrt();
                *qf = [v[0] / n, v[1] / n, v[2] / n, v[3] / n];
            }
            let (mut neg, mut base) = (0u64, 0u64);
            let mut prev = q[0];
            for qf in q.iter_mut().skip(1) {
                let cur = *qf;
                let d = (cur[0] * prev[0] + cur[2] * prev[2]) + (cur[1] * prev[1] + cur[3] * prev[3]);
                if d < 0.0 {
                    neg += 1;
                } else if !(d > 0.0) {
                    base = neg;
                }
                if (neg - base) % 2 == 1 {
                    *qf = [-cur[0], -cur[1], -cur[2], -cur[3]];
                }
                prev = cur;
            }
        });
        Ok(())
    })
}

/// Blender's 4x4 inverse in 32-bit floats, bit for bit (`object::inverse_f32`), of `n` matrices `[n, 16]` f32
/// row-major into `out` (as many).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_inverse_f32(m: *const f32, n: usize, out: *mut f32) -> i32 {
    guard(|| {
        let ms = unsafe { slice(m as *const [f32; 16], n, "inverse_f32: matrices")? };
        ensure!(n == 0 || (!out.is_null() && out.is_aligned()), "inverse_f32: a null or misaligned out");
        for (i, a) in ms.iter().enumerate() {
            let inv = object::inverse_f32(&glam::Mat4::from_cols_array(a).transpose());
            unsafe { std::ptr::copy_nonoverlapping(rows_f32(&inv).as_ptr(), out.add(i * 16), 16) };
        }
        Ok(())
    })
}

/// The frame `n` bones put their children in, Blender's 32-bit bits (`object::parent_matrix_f32`): `armature` the
/// armature object's `matrix_world`, `bone_matrix` the `pose_bone.matrix`, `bone_length`, `bone_relative`
/// (`use_relative_parent`, u8) and `bone_matrix_local` (read only where `bone_relative`; may be null when none is):
/// matrices `[n, 16]` f64 row-major of Blender's 32-bit values; `out` `[n, 16]` f32 row-major.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_parent_matrix_f32(
    n: usize,
    armature: *const f64,
    bone_matrix: *const f64,
    bone_length: *const f64,
    bone_relative: *const u8,
    bone_matrix_local: *const f64,
    out: *mut f32,
) -> i32 {
    guard(|| {
        let arm = unsafe { slice(armature as *const [f64; 16], n, "parent_matrix_f32: armature")? };
        let bm = unsafe { slice(bone_matrix as *const [f64; 16], n, "parent_matrix_f32: bone_matrix")? };
        let blen = unsafe { slice(bone_length, n, "parent_matrix_f32: bone_length")? };
        let brel = unsafe { slice(bone_relative, n, "parent_matrix_f32: bone_relative")? };
        let bl = if brel.iter().any(|&r| r != 0) {
            unsafe { slice(bone_matrix_local as *const [f64; 16], n, "parent_matrix_f32: bone_matrix_local")? }
        } else {
            &[]
        };
        ensure!(n == 0 || (!out.is_null() && out.is_aligned()), "parent_matrix_f32: a null or misaligned out");
        for i in 0..n {
            let p = object::Parent::Bone {
                armature: mat4_rows(&arm[i]),
                bone: object::BoneParent {
                    matrix: mat4_rows(&bm[i]),
                    length: blen[i],
                    use_relative_parent: brel[i] != 0,
                    matrix_local: if brel[i] != 0 { mat4_rows(&bl[i]) } else { DMat4::IDENTITY },
                },
            };
            let m = object::parent_matrix_f32(&p);
            unsafe { std::ptr::copy_nonoverlapping(rows_f32(&m).as_ptr(), out.add(i * 16), 16) };
        }
        Ok(())
    })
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
    fn mesh_counts_and_a_mesh_refused() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/skin/mesh_body");
        let (mut v, mut t) = (0usize, 0usize);
        assert_eq!(unsafe { mkr_rig_mesh_counts(dir.as_ptr(), dir.len(), &mut v, &mut t) }, OK, "{}", last_error());
        assert_eq!((v, t), (90, 176));
        let sdir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/eval/cross_armature/scene");
        let mut sc = null_mut();
        assert_eq!(unsafe { mkr_rig_open(sdir.as_ptr(), sdir.len(), &mut sc) }, OK, "{}", last_error());
        let ob = "RigA";
        let mut sk = null_mut();
        let s = unsafe { mkr_rig_skin(sc, ob.as_ptr(), ob.len(), dir.as_ptr(), dir.len(), &mut sk) };
        assert_eq!(s, ERR);
        assert!(last_error().contains("not a mesh"), "{}", last_error());
        unsafe { mkr_rig_scene_free(sc) };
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

    /// What a rebuild after a change costs on the bench: the scene cloned (its parsed structure, keys shared) and
    /// the whole evaluator built again. `cargo test --release ... --lib cabi::tests::bench_rebuild -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_rebuild() {
        let dir = format!("{}/mk-scratch/native/scenes/bench13", std::env::var("HOME").unwrap());
        let t = std::time::Instant::now();
        let scene = Scene::read(&dir).unwrap();
        let read = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let copy = scene.clone();
        let clone = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let ev = Evaluator::new(&copy, false).unwrap();
        let build = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut f = ev.new_frame();
        ev.eval(100.0, &mut f).unwrap();
        let one = t.elapsed().as_secs_f64();
        eprintln!("bench: read {read:.3} s, clone {clone:.3} s, evaluator {build:.3} s, one frame {:.1} ms", one * 1e3);
    }

}
