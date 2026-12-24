//! One part of a scene being made: what the maker of a prop or a set is given in place of Blender
//! (`library/shell.py`, `library/mesh.py`, `keys.py`, and what the makers did to `bpy` themselves).
//!
//! ```ignore
//! pub fn floppy_disk(k: &mut Kit, slots: &Table) -> Result<Card> {
//!     let o = options(slots)?;
//!     let mats = materials(k, slots)?;                        // Vec<Mat>, each from k.material(mk_mat::...)
//!     k.mesh_object(&k.of("body"), &body(), k.root, |i| mats[i as usize], ());
//!     let s = k.mesh_object(&k.of("shutter"), &shutter(), k.root, |i| mats[i as usize], [0.0, 0.0, 0.001]);
//!     k.set_fcurve(s, "location", 0, &keys, &x, Interp::Constant);
//!     Ok(card(&k.name, &o))
//! }
//! ```
//!
//! [`Kit`] holds a live scene ([`Kit::sc`], the build's own `mk_scene::Scene`) with the part's root in it. The verbs
//! here are the ones the makers share; for anything rarer (a camera, a bone, an NLA strip) work on `k.sc` itself.
//! Handles ([`Obj`], [`Mat`]) are small copies. A name that is taken gets Blender's number (`name.001`), but for the
//! verbs that make a thing again under its name (they say so). Every number is stored in 32 bits, as Blender does.
//!
//! What the user gives wrong is an `Err` with the Python's text; what the program gives wrong (an unknown setting, a
//! mesh with a bad index) panics and names it. The key lanes, the drivers' language and the constraints' names are
//! Blender's.
//!
//! Grade A for everything but the meshes (B: normals; C: subdivided, cut or bevelled shells).

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use glam::{DMat4, DVec3, Vec3};
use mk_base::palette::Palette;
use mk_base::table::Table;
use mk_base::xf::{Axis, EulerOrder, Track, Vector3};
use mk_geo::finish::{self, Stored};
use mk_geo::{Mesh, Poly, Probe};
use mk_mat::graph::Group;
use mk_mat::material::Material;
use mk_scene::{CollectionId, Constraint, CurveId, KeyOptions, LightId, MeshData, Modifier, Scene, Val, WorldId};

use crate::later::Later;

pub use mk_scene::{Attribute, AttributeData, Data, Domain, Interp, KeysId, MeshId};

/// An object of the part.
pub type Obj = mk_scene::ObjectId;
/// A material of the part.
pub type Mat = mk_scene::MaterialId;
/// What a maker says of its part (use points, colliders, slots...): `json!({...})`, the Python's dictionary.
pub type Card = serde_json::Value;
/// The maker of a library prop (`slots`: the palette's slots with the prop's own over them) or set (`slots`: its
/// `[[set]]` table; the palette is [`Kit::palette`]).
pub type Maker = fn(&mut Kit, &Table) -> Result<Card>;

/// The scene's clock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clock {
    /// The scene's first and last frame.
    pub start: i32,
    pub end: i32,
    pub fps: i32,
    pub fps_base: f64,
    /// The frame of the project's second 0 (`mk_frame0`); `None`: the first frame.
    pub frame0: Option<f64>,
    /// The frame the part is made on.
    pub frame: i32,
}

impl Clock {
    /// Frames a second.
    pub fn rate(&self) -> f64 {
        self.fps as f64 / self.fps_base
    }
    /// The frame of second 0.
    pub fn zero(&self) -> f64 {
        self.frame0.unwrap_or(self.start as f64)
    }
    /// Every frame of the scene.
    pub fn frames(&self) -> impl Iterator<Item = i32> + use<> {
        self.start..=self.end
    }
}

/// Where a thing is in its parent: metres, radians (Euler XYZ), a factor an axis. Made from nothing (`()`), a place
/// (`[x, y, z]`, `DVec3`), or `Place::at(p).deg([90.0, 0.0, 0.0]).scaled([1.0, 1.0, 2.0])`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Place {
    pub loc: [f64; 3],
    pub rot: [f64; 3],
    pub scale: [f64; 3],
}

impl Place {
    pub fn at(loc: impl Into<[f64; 3]>) -> Place {
        Place { loc: loc.into(), rot: [0.0; 3], scale: [1.0; 3] }
    }
    /// Turned by these degrees (the shell functions' `rot`).
    pub fn deg(self, rot: [f64; 3]) -> Place {
        Place { rot: rot.map(f64::to_radians), ..self }
    }
    /// Turned by these radians (the café kit's `rot`, `rotation_euler`).
    pub fn rad(self, rot: [f64; 3]) -> Place {
        Place { rot, ..self }
    }
    pub fn scaled(self, scale: [f64; 3]) -> Place {
        Place { scale, ..self }
    }
}
impl From<()> for Place {
    fn from((): ()) -> Place {
        Place::at([0.0; 3])
    }
}
impl From<[f64; 3]> for Place {
    fn from(p: [f64; 3]) -> Place {
        Place::at(p)
    }
}
impl From<DVec3> for Place {
    fn from(p: DVec3) -> Place {
        Place::at(p.to_array())
    }
}

/// How [`Kit::shell_object`] makes a smooth shell of its cage.
#[derive(Clone, Copy, Debug)]
pub struct Smooth<'a> {
    /// Levels of the Subdivision Surface in a render: the Python's `render_levels`, by default `levels + 1`.
    pub levels: usize,
    /// Solids taken out of it, in the cage's own frame.
    pub cutters: &'a [Mesh],
    /// The role of the faces the cuts leave.
    pub cutter_role: u16,
    /// A bevel (width in metres, segments) on the edges sharper than 30 degrees.
    pub bevel: Option<(f64, usize)>,
    /// Edges sharper than this (degrees) are shaded sharp.
    pub sharp: Option<f64>,
}

impl Smooth<'_> {
    /// Subdivided so many times, nothing else.
    pub fn levels(levels: usize) -> Smooth<'static> {
        Smooth { levels, cutters: &[], cutter_role: 0, bevel: None, sharp: None }
    }
    /// What a part module's [`mk_geo::Shell`] asks for (its `mesh` is the cage); `role`: its `cutter_role`'s number.
    pub fn of(s: &mk_geo::Shell, role: u16) -> Smooth<'_> {
        let bevel = s.bevel.map(|(w, n)| (w, n as usize));
        Smooth { levels: s.levels as usize + 1, cutters: &s.cutters, cutter_role: role, bevel, sharp: None }
    }
}

/// The settings of a curve's spline ([`Kit::curve`]).
#[derive(Clone, Debug, Default)]
pub struct Spline {
    /// x, y, z and the NURBS weight (1), of a poly line or a NURBS.
    pub points: Vec<[f64; 4]>,
    /// The order of a NURBS (0: a poly line).
    pub order: i64,
    pub endpoint: bool,
    pub cyclic: bool,
    /// How thick the curve is at each point, a share of its bevel (empty: whole everywhere).
    pub radii: Vec<f64>,
    /// The places a Bezier spline goes through, its handles automatic (then `points` is empty).
    pub bezier: Vec<[f64; 3]>,
}

impl Spline {
    /// A poly line.
    pub fn poly(points: impl IntoIterator<Item = DVec3>) -> Spline {
        Spline { points: points.into_iter().map(|p| [p.x, p.y, p.z, 1.0]).collect(), ..Spline::default() }
    }
    /// A NURBS of this order.
    pub fn nurbs(points: impl IntoIterator<Item = DVec3>, order: i64, endpoint: bool) -> Spline {
        Spline { order, endpoint, ..Spline::poly(points) }
    }
    /// A Bezier spline through these places, with automatic handles.
    pub fn bezier(points: impl IntoIterator<Item = DVec3>) -> Spline {
        Spline { bezier: points.into_iter().map(|p| p.to_array()).collect(), ..Spline::default() }
    }
}

/// An image a maker draws ([`Kit::image`]).
#[derive(Clone, Debug)]
pub enum Pixels {
    /// 8 bits a channel, as they are stored (display space for an sRGB image).
    Bytes(Vec<[u8; 4]>),
    /// Numbers given to an 8-bit image (`pixels.foreach_set` on `float_buffer=False`): rounded to 8 bits.
    Rounded(Vec<[f32; 4]>),
    /// A float image.
    Floats(Vec<[f32; 4]>),
    /// An image file's bytes, and its kind (`png`, `jpg`): [`Kit::image_file`].
    File(Vec<u8>, String),
}

/// An image as the part keeps it.
pub(crate) struct Picture {
    pub name: String,
    pub size: [u32; 2],
    /// Rows bottom first, as Blender's.
    pub pixels: Pixels,
    pub colorspace: String,
    pub alpha_mode: &'static str,
    /// The file it is read from, for one that is not drawn here.
    pub file: Option<PathBuf>,
}

/// A mesh of the part beside what the scene knows of it.
pub(crate) struct Geo {
    pub stored: Later,
    /// UV maps (per corner), the one drawn first, beside the attributes.
    pub uv: Vec<(String, Vec<[f32; 2]>)>,
    pub attributes: Vec<Attribute>,
}

/// One part being made.
pub struct Kit {
    /// The part's scene: only its own objects are in it.
    pub sc: Scene,
    /// The prop's or set's name; its objects and materials are `<name>_<part>` ([`Kit::of`]).
    pub name: String,
    /// The empty everything hangs from: the part's frame.
    pub root: Obj,
    pub clock: Clock,
    /// The frames the part can be seen on ([`Kit::frames`]); empty: every one.
    pub seen: Vec<[i32; 2]>,
    /// The project's palette.
    pub palette: Palette,
    /// The project's folder and the assets' (for a maker that reads a picture).
    pub project: Option<PathBuf>,
    pub assets: Option<PathBuf>,
    /// The collection its objects are linked into, and whether it is the part's own (a set's).
    pub(crate) coll: CollectionId,
    pub(crate) own_coll: bool,
    pub(crate) kind: &'static str,
    pub(crate) geo: HashMap<MeshId, Geo>,
    pub(crate) pictures: Vec<Picture>,
    /// Objects without a shadow in a flat look ([`Kit::casts_shadow`]).
    pub(crate) shadowless: HashSet<Obj>,
    /// What every material made while it is there goes through (a set dims the lamps of what it hangs in itself).
    pub touch: Option<Touch>,
    /// Objects measured as a box in their own frame (lowest, highest corner), not by their faces.
    pub by_box: HashMap<Obj, [[f64; 3]; 2]>,
    /// The world and the renderer settings it makes the scene's.
    pub(crate) world: Option<WorldId>,
    pub(crate) settings: Vec<(String, Val)>,
    pub(crate) follows: Vec<String>,
}

/// What a number property without a range of its own is held to.
const INT_RANGE: [f64; 2] = [i32::MIN as f64, i32::MAX as f64];
const FLOAT_RANGE: [f64; 2] = [f32::MIN as f64, f32::MAX as f64];

fn f3(v: [f64; 3]) -> [f64; 3] {
    v.map(|x| x as f32 as f64)
}

/// A finished material, or one still being made.
pub trait Finished {
    /// `touch`: a last hand to its nodes, for one still being made ([`Kit::touch`]).
    fn finished(self, touch: Option<&Touch>) -> Material;
}
/// Changes a material's nodes before it is finished.
pub type Touch = Box<dyn Fn(&mk_mat::graph::Tree) + Send + Sync>;
impl Finished for Material {
    fn finished(self, _: Option<&Touch>) -> Material {
        self
    }
}
impl Finished for mk_mat::material::Mat {
    fn finished(self, touch: Option<&Touch>) -> Material {
        if let Some(t) = touch {
            t(&self);
        }
        self.done()
    }
}

/// What a scene verb gives for a thing the maker made itself: it can only fail through a mistake in the program.
#[track_caller]
fn must<T>(r: Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("{e:#}"))
}

impl Kit {
    // ------------------------------------------------------------------------------------------------ the part itself
    /// A prop's part: its root at the origin.
    pub fn for_prop(name: &str, clock: Clock, palette: Palette) -> Kit {
        Kit::begin("prop", name, clock, palette)
    }

    /// A set's part: its root placed at `at` (metres) and turned by `yaw` (degrees), its objects in a collection of its
    /// own.
    pub fn for_set(name: &str, clock: Clock, palette: Palette, at: [f64; 3], yaw: f64) -> Kit {
        let mut k = Kit::begin("set", name, clock, palette);
        k.place(k.root, Place::at(at).rad([0.0, 0.0, yaw.to_radians()]));
        k
    }

    fn begin(kind: &'static str, name: &str, clock: Clock, palette: Palette) -> Kit {
        let mut sc = Scene::start();
        let i = sc.edit_info();
        (i.frame_start, i.frame_end, i.frame_current) = (clock.start, clock.end, clock.frame);
        (i.fps, i.fps_base) = (clock.fps, clock.fps_base);
        let stage = must(sc.make_collection(if kind == "set" { "Sets" } else { "Props" }, None));
        let root = must(sc.make_object(name, None, Some(stage), None));
        let size = if kind == "set" { 1.0 } else { 0.2f32 as f64 };
        sc.edit(root).props.0.set("empty_display_size", size);
        let coll = if kind == "set" { must(sc.make_collection(name, Some(stage))) } else { stage };
        Kit {
            sc, name: name.to_owned(), root, clock, seen: Vec::new(), palette, project: None, assets: None, coll, own_coll: kind == "set", kind,
            geo: HashMap::new(), pictures: Vec::new(), shadowless: HashSet::new(), touch: None, by_box: HashMap::new(), world: None, settings: Vec::new(),
            follows: Vec::new(),
        }
    }

    /// The frames that count for the part's own motion: the scene's, or those it can be seen on.
    pub fn frames(&self) -> Vec<i32> {
        self.clock.frames().filter(|f| self.seen.is_empty() || self.seen.iter().any(|s| s[0] <= *f && *f <= s[1])).collect()
    }

    /// `<name>_<part>`: the name of an object or a material of the part.
    pub fn of(&self, part: &str) -> String {
        format!("{}_{part}", self.name)
    }
    /// The object of this name.
    pub fn find(&self, name: &str) -> Option<Obj> {
        self.sc.find(name)
    }
    /// An object's name (its number with it when the name was taken).
    pub fn name_of(&self, o: Obj) -> &str {
        &self.sc[o].name
    }

    // ------------------------------------------------------------------------------------------------ objects of meshes
    /// A mesh as an object under `parent`: smooth faces, normals from its corners' faces by their areas, its UV map
    /// (`UVMap`), a slot for each role its faces use, in rising order, `mat_of(role)` in it. Made again when the name
    /// is there.
    pub fn mesh_object(
        &mut self, name: &str, mesh: &Mesh, parent: impl Into<Option<Obj>>, mat_of: impl Fn(u16) -> Mat, place: impl Into<Place>,
    ) -> Obj {
        let me = self.begin_mesh(name, mesh, true, mat_of);
        self.object(name, Some(me), parent, place)
    }

    /// The same without its own normals (`mesh_data(normals=False)`): shaded as its faces lie.
    pub fn plain_object(
        &mut self, name: &str, mesh: &Mesh, parent: impl Into<Option<Obj>>, mat_of: impl Fn(u16) -> Mat, place: impl Into<Place>,
    ) -> Obj {
        let me = self.begin_mesh(name, mesh, false, mat_of);
        self.object(name, Some(me), parent, place)
    }

    /// Any stored mesh as an object: `mat_of` is asked for each of its `materials`.
    pub fn stored_object(
        &mut self, name: &str, stored: Stored, parent: impl Into<Option<Obj>>, mat_of: impl Fn(u16) -> Mat, place: impl Into<Place>,
    ) -> Obj {
        self.purge(name);
        let me = self.stored_mesh(name, stored, mat_of);
        self.object(name, Some(me), parent, place)
    }

    /// The mesh of [`Kit::shell_object`] without an object: [`Kit::object`] shows it, several of them if need be.
    pub fn shell_mesh(&mut self, name: &str, cage: &Mesh, mat_of: impl Fn(u16) -> Mat, how: Smooth) -> Result<MeshId> {
        let stored = crate::shell::shell(cage, &how)?;
        Ok(self.stored_mesh(name, stored, mat_of))
    }
    /// [`Kit::stored_object`] without an object: [`Kit::object`] shows it, several of them if need be.
    pub fn stored_mesh(&mut self, name: &str, mut stored: Stored, mat_of: impl Fn(u16) -> Mat) -> MeshId {
        let mats: Vec<Mat> = stored.materials.iter().map(|&r| mat_of(r)).collect();
        let points = stored.positions.iter().map(|p| p.to_array()).collect();
        let uv = stored.uv.take();
        self.mesh_of(name, points, uv, Later::ready(stored), &mats)
    }

    /// A polygon mesh (what the Python made with `bmesh`) as an object: flat and smooth faces, sharp edges and UVs as
    /// they are, face material i is `mats[i]`, every one of `mats` a slot. Made again when the name is there.
    pub fn poly_object(&mut self, name: &str, poly: &Poly, parent: impl Into<Option<Obj>>, mats: &[Mat], place: impl Into<Place>) -> Obj {
        self.purge(name);
        let points = poly.v.iter().map(|p| p.as_vec3().to_array()).collect();
        let bare = Poly { uv: None, ..poly.clone() };
        let me = self.mesh_of(name, points, poly.uv.as_deref().map(finish::uv32), Later::start(move || finish::store(&bare, None)), mats);
        self.object(name, Some(me), parent, place)
    }

    /// A mesh under a name of its own that no object shows yet (`mesh_data`), for [`Kit::object`]: several objects on
    /// one mesh.
    pub fn mesh(&mut self, name: &str, mesh: &Mesh, mat_of: impl Fn(u16) -> Mat) -> MeshId {
        self.mesh_from(name, mesh, true, mat_of)
    }

    /// [`Kit::mesh`] in place of the object of this name.
    fn begin_mesh(&mut self, name: &str, mesh: &Mesh, normals: bool, mat_of: impl Fn(u16) -> Mat) -> MeshId {
        self.purge(name);
        self.mesh_from(name, mesh, normals, mat_of)
    }

    fn mesh_from(&mut self, name: &str, mesh: &Mesh, normals: bool, mat_of: impl Fn(u16) -> Mat) -> MeshId {
        let mats: Vec<Mat> = finish::roles(mesh).into_iter().map(mat_of).collect();
        let points = mesh.v.iter().map(|p| p.as_vec3().to_array()).collect();
        let uv = mesh.uv.as_ref().map(|uv| {
            mesh.q.iter().flatten().chain(mesh.t.iter().flatten()).map(|&i| uv[i as usize].as_vec2().to_array()).collect()
        });
        let bare = Mesh {
            v: mesh.v.clone(), q: mesh.q.clone(), t: mesh.t.clone(), qm: mesh.qm.clone(), tm: mesh.tm.clone(), uv: None,
            creases: Vec::new(),
        };
        let stored = Later::start(move || if normals { finish::finish(&bare) } else { finish::from_mesh(&bare, None) });
        self.mesh_of(name, points, uv, stored, &mats)
    }

    /// An object that shows `data`, or an empty.
    pub fn object(&mut self, name: &str, data: Option<MeshId>, parent: impl Into<Option<Obj>>, place: impl Into<Place>) -> Obj {
        let o = must(self.sc.make_object(name, data.map(Data::from), Some(self.coll), parent.into()));
        self.place(o, place.into());
        o
    }

    fn mesh_of(&mut self, name: &str, positions: Vec<[f32; 3]>, uv: Option<Vec<[f32; 2]>>, stored: Later, mats: &[Mat]) -> MeshId {
        // The scene needs the points (bounds, shape keys); the rest joins them when the part is finished.
        let points = MeshData {
            face_offsets: vec![0],
            deform_offsets: vec![0; positions.len() + 1],
            positions,
            ..MeshData::default()
        };
        let slots: Vec<Option<Mat>> = mats.iter().map(|&m| Some(m)).collect();
        let me = must(self.sc.make_mesh_data(name, points, &slots));
        let uv = uv.map(|uv| ("UVMap".to_owned(), uv)).into_iter().collect();
        self.geo.insert(me, Geo { stored, uv, attributes: Vec::new() });
        me
    }

    /// A second object on the mesh of `of`: its points, slots and shape keys are the same datablock's.
    pub fn instance(&mut self, name: &str, of: Obj, parent: impl Into<Option<Obj>>, place: impl Into<Place>) -> Obj {
        let me = self.mesh_id(of).unwrap_or_else(|| panic!("{} is not a mesh object", self.name_of(of)));
        self.object(name, Some(me), parent, place)
    }

    /// Takes out the object of this name with its mesh, and a mesh of this name nothing uses.
    pub fn purge(&mut self, name: &str) {
        if let Some(o) = self.sc.find::<mk_scene::Object>(name) {
            let me = self.mesh_id(o);
            must(self.sc.remove_object(o));
            if let Some(m) = me.filter(|&m| !self.sc.has(m)) {
                self.geo.remove(&m);
            }
        }
    }

    /// A cage as a smooth shell: subdivided with its creases, cut, its cut edges bevelled, in one plain mesh (what the
    /// Python's `shell_object` baked or kept as live modifiers is one thing here). Grade C.
    pub fn shell_object(
        &mut self, name: &str, cage: &Mesh, parent: impl Into<Option<Obj>>, mat_of: impl Fn(u16) -> Mat, how: Smooth, place: impl Into<Place>,
    ) -> Result<Obj> {
        let stored = crate::shell::shell(cage, &how)?;
        Ok(self.stored_object(name, stored, parent, mat_of, place))
    }

    /// A box `size` (metres) across, its middle at `center`, turned by `rot` (degrees); flat faces. `mat`: its material.
    pub fn cuboid(&mut self, name: &str, center: [f64; 3], size: [f64; 3], parent: impl Into<Option<Obj>>, rot: [f64; 3], mat: Option<Mat>) -> Obj {
        let p = mk_geo::poly::create_cube(1.0).scale(size);
        self.poly_object(name, &p, parent, mat.as_slice(), Place::at(center).deg(rot))
    }

    /// A closed cylinder along its Z.
    #[expect(clippy::too_many_arguments, reason = "the Python's `cylinder`")]
    pub fn cylinder(
        &mut self, name: &str, center: [f64; 3], radius: f64, depth: f64, parent: impl Into<Option<Obj>>, rot: [f64; 3], mat: Option<Mat>, segments: usize,
    ) -> Obj {
        let p = mk_geo::poly::create_cone(segments, radius, radius, depth, true);
        self.poly_object(name, &p, parent, mat.as_slice(), Place::at(center).deg(rot))
    }

    /// Gives a mesh object a value per point, edge, face or corner a material can read (one there is replaced).
    pub fn attribute(&mut self, o: Obj, name: &str, domain: Domain, data: AttributeData) {
        let all = &mut self.geo_mut(o).attributes;
        match all.iter_mut().find(|a| a.name == name) {
            Some(a) => (a.domain, a.data) = (domain, data),
            None => all.push(Attribute { name: name.into(), domain, data }),
        }
    }

    /// Gives a mesh object a UV map of this name, a pair per corner (one there is replaced; the first is the one drawn).
    pub fn uv_map(&mut self, o: Obj, name: &str, uv: Vec<[f32; 2]>) {
        let all = &mut self.geo_mut(o).uv;
        match all.iter_mut().find(|a| a.0 == name) {
            Some(a) => a.1 = uv,
            None => all.push((name.into(), uv)),
        }
    }

    /// Renames the mesh's UV map (the Python's builders that call it other than `UVMap`).
    pub fn rename_uv(&mut self, o: Obj, name: &str) {
        self.geo_mut(o).uv[0].0 = name.into();
    }

    /// The mesh of an object as it is stored: its points, corners, triangles.
    pub fn stored(&self, o: Obj) -> &Stored {
        let m = self.mesh_id(o).unwrap_or_else(|| panic!("{} is not a mesh object", self.name_of(o)));
        self.geo[&m].stored.get()
    }

    fn geo_mut(&mut self, o: Obj) -> &mut Geo {
        let m = self.mesh_id(o).unwrap_or_else(|| panic!("{} is not a mesh object", self.name_of(o)));
        self.geo.get_mut(&m).expect("a mesh the kit made")
    }

    pub(crate) fn mesh_id(&self, o: Obj) -> Option<MeshId> {
        match self.sc.data(o)? {
            Data::Mesh(m) => Some(m),
            _ => None,
        }
    }

    /// Lowest and highest corner of an object's shape in its own frame.
    pub fn bounds(&mut self, o: Obj) -> [DVec3; 2] {
        let b = must(self.sc.bounds(o));
        let p = b.map(|c| Vec3::from_array(c).as_dvec3());
        [p.iter().fold(p[0], |a, b| a.min(*b)), p.iter().fold(p[0], |a, b| a.max(*b))]
    }

    /// Rays against an object's mesh, in its own frame.
    pub fn probe(&self, o: Obj) -> Probe {
        let s = self.stored(o);
        let v: Vec<DVec3> = s.positions.iter().map(|p| p.as_dvec3()).collect();
        let t: Vec<[u32; 3]> = s.triangles.iter().map(|t| t.map(|c| s.corner_verts[c as usize])).collect();
        Probe::new(&v, &t)
    }

    /// The shape keys of a mesh object.
    pub fn keys_of(&self, o: Obj) -> Option<KeysId> {
        let name = self.sc[self.mesh_id(o)?].shape_keys.as_deref()?;
        self.sc.find::<mk_scene::ShapeKeys>(name)
    }

    /// Adds a shape key: `positions` for every vertex, in the object's frame; its slider runs to `max`. The first makes
    /// the `Basis`. Key it by `k.set_fcurve(keys, "key_blocks[\"<name>\"].value", 0, ...)`.
    pub fn shape_key(&mut self, o: Obj, name: &str, positions: &[DVec3], max: f64) -> KeysId {
        let p: Vec<[f32; 3]> = positions.iter().map(|p| p.as_vec3().to_array()).collect();
        must(self.sc.shape_key(o, name, &p, max))
    }

    // ------------------------------------------------------------------------------------------------ other objects
    /// An empty under `parent`: drawn in Blender's window as `kind` (`PLAIN_AXES`, `ARROWS`, ...), `size` metres.
    pub fn empty(&mut self, name: &str, parent: impl Into<Option<Obj>>, kind: &str, size: f64, place: impl Into<Place>) -> Obj {
        let o = must(self.sc.make_object(name, None, Some(self.coll), parent.into()));
        self.set(o, "empty_display_type", kind);
        self.set(o, "empty_display_size", size);
        self.place(o, place.into());
        o
    }

    /// The collection `<name>_<part>` under the set's own, made when it is not there.
    pub fn collection(&mut self, part: &str) -> CollectionId {
        assert!(self.own_coll, "{}: only a set has collections of its own", self.name);
        must(self.sc.make_collection(&self.of(part), Some(self.coll)))
    }
    /// Moves an object to the set's own [`Kit::collection`].
    pub fn put_in(&mut self, o: Obj, part: &str) {
        let c = self.collection(part);
        must(self.sc.unlink(o, self.coll));
        must(self.sc.link(o, Some(c)));
    }
    /// The collections of the part's own: a set's, and those under it.
    pub(crate) fn own_collections(&self) -> Vec<CollectionId> {
        if !self.own_coll {
            return Vec::new();
        }
        let under = self.sc[self.coll].children.iter().map(|c| self.sc.find(c).expect("a collection the kit made"));
        std::iter::once(self.coll).chain(under).collect()
    }

    /// A planar mirror for the renderer (Blender's reflection plane), its normal its own Z.
    pub fn mirror(&mut self, name: &str, parent: impl Into<Option<Obj>>, place: impl Into<Place>) -> Obj {
        let o = must(self.sc.make_object(name, None, Some(self.coll), parent.into()));
        let x = self.sc.edit(o);
        x.kind = "LIGHT_PROBE".into();
        x.data = Some(x.name.clone());
        let data = mk_scene::IdRef { id_type: "LIGHT_PROBE".into(), name: x.name.clone(), library: None };
        x.props.0.set("type", "LIGHT_PROBE");
        x.props.0.set("data", Val::Id(data.into()));
        x.props.0.set("empty_image_offset", Val::List([Val::from(0.0), Val::from(0.0)].into()));
        self.place(o, place.into());
        o
    }

    /// A curve object (`dimensions` 3D): its settings by `k.set(k.curve_of(o), "bevel_depth", 0.002)`.
    pub fn curve(&mut self, name: &str, splines: &[Spline], mats: &[Mat], parent: impl Into<Option<Obj>>, place: impl Into<Place>) -> Obj {
        let points: Vec<(&str, &[[f64; 4]])> = splines.iter().filter(|s| s.bezier.is_empty()).map(|s| {
            (if s.order > 0 { "NURBS" } else { "POLY" }, &s.points[..])
        }).collect();
        assert!(points.len() == splines.len() || points.is_empty(), "curve {name}: Bezier splines beside others");
        let slots: Vec<Option<Mat>> = mats.iter().map(|&m| Some(m)).collect();
        if let Some(o) = self.sc.find::<mk_scene::Object>(name) {
            must(self.sc.remove_object(o));
        }
        let o = must(self.sc.make_curve(name, &points, &slots, Some(self.coll), parent.into()));
        let cu = self.curve_of(o);
        self.set(cu, "name", name);
        self.set(cu, "dimensions", "3D");
        self.set(cu, "fill_mode", "FULL"); // as Blender does with a curve made 3D
        let c = self.sc.edit(cu);
        if points.is_empty() {
            c.splines = splines.iter().map(|s| crate::bezier::spline(&s.bezier)).collect();
        }
        for (s, x) in splines.iter().zip(&mut c.splines) {
            x.props.0.set("use_cyclic_u", s.cyclic);
            for (p, r) in x.points.iter_mut().zip(&s.radii) {
                p.radius = f64::from(*r as f32);
            }
            if s.order > 0 {
                x.props.0.set("order_u", s.order);
                x.props.0.set("use_endpoint_u", s.endpoint);
            }
        }
        self.place(o, place);
        o
    }

    /// A light under `parent`: `kind` `POINT`, `SUN`, `SPOT` or `AREA`; its settings by
    /// `k.set(k.light_of(o), "energy", 40.0)`. Shines along its -Z ([`Kit::aim`]).
    pub fn light(&mut self, name: &str, kind: &str, parent: impl Into<Option<Obj>>, place: impl Into<Place>) -> Obj {
        let o = must(self.sc.make_light(name, kind, Some(self.coll), parent.into()));
        self.set(self.light_of(o), "name", name);
        self.place(o, place.into());
        o
    }
    pub fn light_of(&self, o: Obj) -> LightId {
        match self.sc.data(o) {
            Some(Data::Light(l)) => l,
            _ => panic!("{} is not a light", self.name_of(o)),
        }
    }
    pub fn curve_of(&self, o: Obj) -> CurveId {
        match self.sc.data(o) {
            Some(Data::Curve(c)) => c,
            _ => panic!("{} is not a curve", self.name_of(o)),
        }
    }

    // ------------------------------------------------------------------------------------------------ placing and marking
    /// Puts an object at a place in its parent (turned by an Euler XYZ).
    pub fn place(&mut self, o: Obj, place: impl Into<Place>) {
        let p = place.into();
        let x = self.sc.edit(o);
        (x.location, x.rotation_euler, x.scale) = (f3(p.loc), f3(p.rot), f3(p.scale));
    }
    /// Turns an object by a quaternion (w, x, y, z): its rotation mode is `QUATERNION` from here on.
    pub fn quat(&mut self, o: Obj, q: [f64; 4]) {
        let x = self.sc.edit(o);
        x.rotation_mode = "QUATERNION".into();
        x.rotation_quaternion = q.map(|v| v as f32 as f64);
    }
    /// How an object's turn is given (`XYZ`, `QUATERNION`, `YXZ`...), its rotation kept.
    pub fn rotation_mode(&mut self, o: Obj, mode: &str) {
        self.sc.set_rotation_mode(o, mode);
    }
    /// Turns an object so its -Z looks along `direction` with Y up (`to_track_quat("-Z", "Y")`): a light, a camera.
    pub fn aim(&mut self, o: Obj, direction: [f64; 3]) {
        let v = Vector3::from(direction.map(|x| x as f32));
        let q = must(v.to_track_quat(Track { axis: Axis::Z, negative: true }, Axis::Y));
        self.sc.edit(o).rotation_euler = q.to_euler(EulerOrder::Xyz, None).angles.map(f64::from);
    }
    pub fn parent(&mut self, o: Obj, parent: Obj) {
        must(self.sc.set_parent(o, Some(parent)));
    }
    /// The parent inverse of an object (its frame is then `inverse` in the parent's).
    pub fn parent_inverse(&mut self, o: Obj, inverse: DMat4) {
        let m = inverse.transpose().to_cols_array();
        self.sc.edit(o).matrix_parent_inverse = m.map(|x| x as f32 as f64);
    }
    /// Where an object stands in the world (the root is the world's for a prop), on the frame the part is made on.
    pub fn world(&mut self, o: Obj) -> DMat4 {
        let m = must(self.sc.world(o));
        DMat4::from_cols_array_2d(&m.to_f64()).transpose()
    }
    /// Where an object stands in the root's frame.
    pub fn in_root(&mut self, o: Obj) -> DMat4 {
        self.world(self.root).inverse() * self.world(o)
    }

    /// Not drawn in a render.
    pub fn hide(&mut self, o: Obj) {
        self.sc.edit(o).hide_render = true;
    }
    /// Whether an object throws a shadow where the light is not traced (`o.display.show_shadows`; it does unless told).
    pub fn casts_shadow(&mut self, o: Obj, yes: bool) {
        if yes { self.shadowless.remove(&o) } else { self.shadowless.insert(o) };
    }
    /// A hidden shape only the solvers and checks use.
    pub fn as_collider(&mut self, o: Obj) {
        self.hide(o);
        self.set(o, "display_type", "WIRE");
        self.custom(o, "mk_collider", true);
    }
    /// Says that an object is no form (a label, a flat card), and why: the form check leaves it out.
    pub fn exempt(&mut self, o: Obj, why: &str) {
        self.custom(o, "mk_form_exempt", why);
    }
    /// A custom property (`o["mk_part"] = "wing"`): text, a number, a flag, a list.
    pub fn custom(&mut self, o: Obj, name: &str, v: impl Into<Val>) {
        let v = v.into();
        // Blender gives a property written so the default of its type, and a number the range of its type
        let (zero, range) = match &v {
            Val::Str(_) => ("".into(), None),
            Val::Bool(_) => (false.into(), None),
            Val::Int(_) => (Val::from(0i64), Some(INT_RANGE)),
            Val::Num(_) => (Val::from(0.0), Some(FLOAT_RANGE)),
            Val::List(a) if a.iter().all(|x| matches!(x, Val::Int(_))) => (Val::from(0i64), Some(INT_RANGE)),
            Val::List(_) => (Val::from(0.0), Some(FLOAT_RANGE)),
            _ => (Val::Null, None),
        };
        let x = self.sc.edit(o);
        x.custom.0.set(name, v);
        if !zero.is_null() {
            x.custom_defaults.0.set(name, zero);
        }
        if let Some(r) = range {
            x.custom_ranges.insert(name.into(), r);
        }
    }
    /// A setting that has no verb of its own, by Blender's name: an object's (`visible_shadow`, `display_type`,
    /// `color`, ...), a light's, a curve's. Held to its range as Blender does; an unknown name panics.
    pub fn set(&mut self, d: impl Into<Data>, name: &str, v: impl Into<Val>) {
        let v = v.into();
        let put = |bag: &mut mk_scene::Bag, kind: &str, v: Val| {
            assert!(bag.contains_key(name), "a {kind} has no setting {name:?}");
            bag.insert(name, Scene::clamped(kind, name, v));
        };
        match d.into() {
            Data::Object(o) => {
                let x = self.sc.edit(o);
                match name {
                    "hide_render" => x.hide_render = v.as_bool().expect("a flag"),
                    "hide_viewport" => x.hide_viewport = v.as_bool().expect("a flag"),
                    _ => put(&mut x.props.0, &format!("object/{}", x.kind), v),
                }
            }
            Data::Light(l) => {
                let x = self.sc.edit(l);
                let kind = x.props.0.get("type").and_then(Val::as_str).unwrap_or("POINT").to_owned();
                put(&mut x.props.0, &format!("light/{kind}"), v);
            }
            Data::Curve(c) => put(&mut self.sc.edit(c).props.0, "curve", v),
            Data::Camera(c) => put(&mut self.sc.edit(c).props.0, "camera", v),
            Data::Material(m) => {
                let mut rec = self.sc.lit(m).unwrap_or_else(|| panic!("a material that is not finished has no setting {name:?} yet")).as_ref().clone();
                let bag = rec["settings"].as_object_mut().expect("a material's settings");
                assert!(bag.contains_key(name), "a material has no setting {name:?}");
                bag.insert(name.into(), v.to_json());
                self.sc.set_lit(m, rec);
            }
            d => panic!("Kit::set: {d:?} has no settings here"),
        }
    }

    /// What a custom property that is there may be (its range) and falls back to.
    pub fn describe(&mut self, o: Obj, name: &str, lo: Option<f64>, hi: Option<f64>, default: Option<Val>) {
        let x = self.sc.edit(o);
        if let Some(r) = x.custom_ranges.get_mut(name) {
            *r = [lo.unwrap_or(r[0]), hi.unwrap_or(r[1])];
        }
        if let Some(v) = default {
            x.custom_defaults.0.set(name, v);
        }
    }
    /// A custom property of the root a project can key (`steam`, `glow`), with the range it is held to; its value is
    /// its default too. (One the Python wrote without a default is [`Kit::custom`] on the root.)
    pub fn prop(&mut self, name: &str, value: impl Into<Val>, lo: Option<f64>, hi: Option<f64>) {
        let v = value.into();
        // without a range of its own a property is held to what its type holds
        let [least, most] = if matches!(v, Val::Int(_)) { INT_RANGE } else { FLOAT_RANGE };
        let r = self.sc.edit(self.root);
        r.custom_ranges.insert(name.into(), [lo.unwrap_or(least), hi.unwrap_or(most)]);
        r.custom_defaults.0.set(name, v.clone());
        r.custom.0.set(name, v);
    }

    /// This property of the root follows the set's of the same name in a scene that has such a set.
    pub fn follow(&mut self, name: &str) {
        self.follows.push(name.into());
    }

    // ------------------------------------------------------------------------------------------------ keys, drivers, constraints
    /// Writes the keys (frame, value) of one F-curve of an object, a light, a material's node tree
    /// (`Data::NodeTree(m)`), shape keys... in one go; what it had is replaced. Its action is `<owner>_act`.
    pub fn set_fcurve(&mut self, d: impl Into<Data>, path: &str, index: i32, frames: &[f64], values: &[f64], interp: Interp) {
        must(self.sc.key(d, path, index, frames, values, KeyOptions::interp(interp)));
    }
    /// The same for every item of a vector: `vecs[i]` on `frames[i]`.
    pub fn key_vec<const N: usize>(&mut self, d: impl Into<Data>, path: &str, frames: &[f64], vecs: &[[f64; N]], interp: Interp) {
        let d = d.into();
        let mut one = Vec::with_capacity(vecs.len());
        for c in 0..N {
            one.clear();
            one.extend(vecs.iter().map(|v| v[c]));
            self.set_fcurve(d, path, c as i32, frames, &one, interp);
        }
    }
    /// Keys what a property holds now on `frame` (`keyframe_insert`: Bezier; the action is `<owner>Action`).
    pub fn key_insert(&mut self, d: impl Into<Data>, path: &str, frame: f64, index: Option<i32>) {
        must(self.sc.key_insert(d, path, frame, index));
    }
    /// A driver on `path`[`index`]: the value of `expression` in Blender's driver language, `vars` (name, whose, path)
    /// reading single properties (`("p", k.root.into(), "[\"glow\"]")`).
    pub fn drive(&mut self, d: impl Into<Data>, path: &str, index: i32, expression: &str, vars: &[(&str, Data, &str)]) {
        must(self.sc.drive(d, path, index, "SCRIPTED", expression, vars));
    }
    /// A constraint at the end of an object's stack, `with` setting it up (`c.target`, `c.props.0.set("use_x", true)`);
    /// its name.
    pub fn constraint(&mut self, o: Obj, kind: &str, with: impl FnOnce(&mut Constraint)) -> String {
        must(self.sc.add_constraint(o, kind, with))
    }
    /// A modifier that stays live at the end of an object's stack (`NODES`, `HOOK`); its name. A Subdivision Surface, a
    /// Boolean or a Bevel is made into the mesh instead ([`Kit::shell_object`], [`Kit::bevelled_object`]).
    pub fn modifier(&mut self, o: Obj, name: &str, kind: &str, with: impl FnOnce(&mut Modifier)) -> String {
        // the newest is the active one
        self.sc.edit(o).modifiers.iter_mut().for_each(|m| m.props.0.set("is_active", false));
        must(self.sc.add_modifier(o, name, kind, with))
    }
    /// [`Kit::poly_object`] with every edge sharper than `angle` (degrees) bevelled: `width` metres, `segments` (what
    /// the café kit's `bevel_modifier` left live). Grade C.
    #[expect(clippy::too_many_arguments, reason = "the object's and the bevel's")]
    pub fn bevelled_object(
        &mut self, name: &str, poly: &Poly, parent: impl Into<Option<Obj>>, mats: &[Mat], width: f64, segments: usize, angle: f64, place: impl Into<Place>,
    ) -> Obj {
        let p = crate::shell::bevelled(poly, width, segments, angle);
        self.poly_object(name, &p, parent, mats, place)
    }

    // ------------------------------------------------------------------------------------------------ materials and images
    /// Puts a material of `mk-mat` in the part; one of its name is replaced (every slot that has it follows). Its
    /// drivers come with it, so make the objects it reads first.
    pub fn material(&mut self, m: impl Finished) -> Mat {
        let m = m.finished(self.touch.as_ref());
        let id = must(self.sc.make_material(&m.name));
        self.sc.clear_anim(Data::NodeTree(id));
        for d in &m.drivers {
            let vars = self.driver_vars(d, &m.name);
            let vars: Vec<(&str, Data, &str)> = vars.iter().map(|(n, d, p)| (n.as_str(), *d, p.as_str())).collect();
            must(self.sc.drive(Data::NodeTree(id), &d.path, d.index, "SCRIPTED", &d.expression, &vars));
        }
        self.sc.set_lit(id, m.json());
        id
    }
    /// The material of this name.
    pub fn material_named(&self, name: &str) -> Option<Mat> {
        self.sc.find(name)
    }
    /// Puts a node group its materials show in the part; one of its name is replaced. Its drivers come with it, so make
    /// the objects it reads first.
    pub fn group(&mut self, g: &Group) {
        let id = self.sc.set_node_group(&g.name, g.json());
        self.sc.clear_anim(id);
        for d in &g.drivers {
            let vars = self.driver_vars(d, &g.name);
            let vars: Vec<(&str, Data, &str)> = vars.iter().map(|(n, d, p)| (n.as_str(), *d, p.as_str())).collect();
            must(self.sc.drive(id, &d.path, d.index, "SCRIPTED", &d.expression, &vars));
        }
    }

    /// An image's fourth channel is a channel of its own, not how much of it covers.
    pub fn channel_packed(&mut self, name: &str) {
        let p = self.pictures.iter_mut().find(|p| p.name == name).unwrap_or_else(|| panic!("there is no image {name}"));
        p.alpha_mode = "CHANNEL_PACKED";
    }
    /// An image a maker drew, `size` (width, height) pixels, rows bottom first: a material names it in an image node.
    /// `colorspace` `sRGB` or `Non-Color`; `alpha_mode` `STRAIGHT` (Blender's for a new image). One of its name is
    /// replaced.
    pub fn image(&mut self, name: &str, size: [u32; 2], pixels: Pixels, colorspace: &str) {
        let n = match &pixels {
            Pixels::Bytes(p) => p.len(),
            Pixels::Rounded(p) | Pixels::Floats(p) => p.len(),
            Pixels::File(..) => size[0] as usize * size[1] as usize,
        };
        assert_eq!(n, size[0] as usize * size[1] as usize, "image {name}: pixels of another size");
        self.pictures.retain(|p| p.name != name);
        let colorspace = colorspace.to_owned();
        self.pictures.push(Picture { name: name.into(), size, pixels, colorspace, alpha_mode: "STRAIGHT", file: None });
    }
    /// The bytes of a PNG or JPEG file as the image `name`, kept as they are.
    pub fn image_file(&mut self, name: &str, bytes: Vec<u8>, colorspace: &str) -> Result<()> {
        let kind = match image::guess_format(&bytes) {
            Ok(image::ImageFormat::Png) => "png",
            Ok(image::ImageFormat::Jpeg) => "jpg",
            _ => bail!("image {name}: it is neither a PNG nor a JPEG"),
        };
        let size = image::ImageReader::new(std::io::Cursor::new(&bytes)).with_guessed_format()?.into_dimensions();
        self.image(name, size.with_context(|| format!("image {name}"))?.into(), Pixels::File(bytes, kind.into()), colorspace);
        Ok(())
    }
    /// An image file, by its name in the part (`bpy.data.images.load`: the file's own name, returned); `None` when the
    /// file is not there.
    pub fn load_image(&mut self, path: impl Into<PathBuf>, colorspace: &str) -> Option<String> {
        let path = path.into();
        mk_base::reads::note(&path);
        if !path.is_file() {
            return None;
        }
        let size = must(mk_base::picture::head(&path)).size;
        let name = path.file_name()?.to_string_lossy().into_owned();
        self.pictures.retain(|p| p.name != name);
        self.pictures.push(Picture {
            name: name.clone(), size, pixels: Pixels::Bytes(Vec::new()), colorspace: colorspace.into(),
            alpha_mode: "STRAIGHT", file: Some(path),
        });
        Some(name)
    }

    /// Replaces the scene's world (a sky a set hangs): `groups` are the node groups its tree shows. The merge makes it
    /// the build's world; what the project's look says of the world comes after.
    pub fn world_of(&mut self, w: mk_mat::material::World, groups: &[&Group]) {
        let record = w.json(groups);
        let id = self.sc.make_world(serde_json::from_value(record).unwrap_or_else(|e| panic!("world {}: {e}", w.name)));
        for d in w.drivers() {
            let vars = self.driver_vars(&d, &w.name);
            let vars: Vec<(&str, Data, &str)> = vars.iter().map(|(n, d, p)| (n.as_str(), *d, p.as_str())).collect();
            must(self.sc.drive(Data::WorldTree(id), &d.path, d.index, "SCRIPTED", &d.expression, &vars));
        }
        self.world = Some(id);
    }

    /// A renderer setting a set makes (`eevee.use_raytracing`, `eevee.ray_tracing_options.resolution_scale`): the merge
    /// writes it on the scene, and the project's own settings after it. The engine, the frame range and the picture's
    /// size are the project's: an `Err`.
    pub fn render_setting(&mut self, path: &str, v: impl Into<Val>) -> Result<()> {
        let last = path.rsplit('.').next().unwrap_or(path);
        if matches!(last, "engine" | "resolution_x" | "resolution_y" | "resolution_percentage" | "fps" | "fps_base") || last.starts_with("frame_") {
            bail!("{} {:?}: its maker sets {path}, which only the project may", self.kind, self.name);
        }
        let v = v.into();
        self.sc.set_setting(path, v.clone())?;
        self.settings.retain(|s| s.0 != path);
        self.settings.push((path.to_owned(), v));
        Ok(())
    }

    /// What a material's driver reads: each variable, whose, and its path.
    fn driver_vars(&self, d: &mk_mat::graph::Driver, of: &str) -> Vec<(String, Data, String)> {
        d.vars.iter().map(|(name, object, path)| {
            let whose = match object {
                Some(o) => self.find(o).unwrap_or_else(|| panic!("{of}: a driver reads {o}, not made yet")).into(),
                None => Data::Scene,
            };
            (name.clone(), whose, path.clone())
        }).collect()
    }

    /// The colours, fps and root the materials of `mk_mat::kit` (the café kit's) are made with. Set the root's
    /// properties ([`Kit::prop`]) first: `param` reads them.
    pub fn mats(&self, slots: &Table) -> Result<mk_mat::kit::Kit> {
        crate::cafe_kit::mats(self, slots)
    }

    // ------------------------------------------------------------------------------------------------ the end
    /// The part, with what a build needs of it: its datablocks, its meshes, their drawable arrays, its bounds.
    pub fn finish(self, card: Card) -> Result<mk_scene::part::Part> {
        crate::finish::finish(self, card)
    }
}
