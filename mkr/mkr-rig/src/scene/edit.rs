//! A scene changed in place, record by record: what the build's stages do between two evaluations. A record is
//! copied only when a version of the scene (a clone) still holds it; the name tables likewise.

use super::*;

/// A kind of named record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Object,
    Armature,
    Mesh,
    ShapeKeys,
    Curve,
    Camera,
    Light,
    Action,
    Collection,
    World,
    Material,
}

impl Kind {
    pub const COUNT: usize = 11;
}

/// A record of a kind: where the scene keeps it.
pub trait Record: Clone + Sized + 'static {
    const KIND: Kind;
    fn name(&self) -> &str;
    fn set_name(&mut self, name: String);
    fn list(sc: &Scene) -> &Vec<Arc<Self>>;
    fn list_mut(sc: &mut Scene) -> &mut Vec<Arc<Self>>;
}

macro_rules! record {
    ($($t:ty, $kind:ident, $field:ident;)*) => { $(impl Record for $t {
        const KIND: Kind = Kind::$kind;
        fn name(&self) -> &str { &self.name }
        fn set_name(&mut self, name: String) { self.name = name; }
        fn list(sc: &Scene) -> &Vec<Arc<Self>> { &sc.$field }
        fn list_mut(sc: &mut Scene) -> &mut Vec<Arc<Self>> { &mut sc.$field }
    })* };
}
record!(
    Object, Object, objects;
    Armature, Armature, armatures;
    Mesh, Mesh, meshes;
    ShapeKeys, ShapeKeys, shape_keys;
    CurveData, Curve, curves;
    Camera, Camera, cameras;
    Light, Light, lights;
    Action, Action, actions;
    Collection, Collection, collections;
    World, World, worlds;
    Material, Material, materials;
);

fn index<T: Record>(sc: &mut Scene, who: &str) -> Result<()> {
    let mut m = HashMap::with_capacity(T::list(sc).len());
    for (i, x) in T::list(sc).iter().enumerate() {
        // The evaluator finds these three by a walk of their list, the first of a name first.
        let first_wins = matches!(T::KIND, Kind::Collection | Kind::World | Kind::Material);
        if m.contains_key(x.name()) {
            ensure!(first_wins, "{who}: two {:?}s named '{}'", T::KIND, x.name());
            continue;
        }
        m.insert(x.name().to_string(), i);
    }
    sc.names[T::KIND as usize] = Arc::new(m);
    Ok(())
}

impl Scene {
    /// Makes every kind's name table; an `Err` starting `who` names a name twice.
    pub(super) fn index_names(&mut self, who: &str) -> Result<()> {
        index::<Object>(self, who)?;
        index::<Armature>(self, who)?;
        index::<Mesh>(self, who)?;
        index::<ShapeKeys>(self, who)?;
        index::<CurveData>(self, who)?;
        index::<Camera>(self, who)?;
        index::<Light>(self, who)?;
        index::<Action>(self, who)?;
        index::<Collection>(self, who)?;
        index::<World>(self, who)?;
        index::<Material>(self, who)
    }

    /// The index of the record named `name`.
    pub fn index_of<T: Record>(&self, name: &str) -> Option<usize> {
        self.names[T::KIND as usize].get(name).copied()
    }
    /// The record at `i` to write to (its name through [`Scene::rename_record`]).
    pub fn record_mut<T: Record>(&mut self, i: usize) -> &mut T {
        Arc::make_mut(&mut T::list_mut(self)[i])
    }
    /// Appends a record, whose name the scene must not have; its index.
    pub fn add_record<T: Record>(&mut self, r: T) -> Result<usize> {
        let i = T::list(self).len();
        let names = Arc::make_mut(&mut self.names[T::KIND as usize]);
        ensure!(!names.contains_key(r.name()), "two {:?}s named '{}'", T::KIND, r.name());
        names.insert(r.name().to_string(), i);
        T::list_mut(self).push(Arc::new(r));
        Ok(i)
    }
    /// Takes the record at `i` out; those after it move down one.
    pub fn remove_record<T: Record>(&mut self, i: usize) -> Arc<T> {
        let r = T::list_mut(self).remove(i);
        let names = Arc::make_mut(&mut self.names[T::KIND as usize]);
        names.remove(r.name());
        names.values_mut().filter(|x| **x > i).for_each(|x| *x -= 1);
        r
    }
    /// Gives the record at `i` a name the scene does not have. Who names it is the caller's to follow.
    pub fn rename_record<T: Record>(&mut self, i: usize, name: &str) -> Result<()> {
        let old = T::list(self)[i].clone();
        let names = Arc::make_mut(&mut self.names[T::KIND as usize]);
        ensure!(!names.contains_key(name), "two {:?}s named '{name}'", T::KIND);
        names.remove(old.name());
        names.insert(name.to_string(), i);
        self.record_mut::<T>(i).set_name(name.to_string());
        Ok(())
    }
    /// The index in [`Scene::anim`] of a datablock's animation data.
    pub fn anim_index(&self, owner: &Owner) -> Option<usize> {
        self.anim_by_owner.get(owner).copied()
    }
    /// Appends animation data, whose owner must have none; its index.
    pub fn add_anim(&mut self, ad: AnimData) -> Result<usize> {
        let i = self.anim.len();
        let owners = Arc::make_mut(&mut self.anim_by_owner);
        ensure!(owners.insert(ad.owner.clone(), i).is_none(), "two animation data of {:?}", ad.owner);
        self.anim.push(Arc::new(ad));
        Ok(i)
    }
    /// Takes animation data out; those after it move down one.
    pub fn remove_anim(&mut self, i: usize) -> Arc<AnimData> {
        let r = self.anim.remove(i);
        let owners = Arc::make_mut(&mut self.anim_by_owner);
        owners.remove(&r.owner);
        owners.values_mut().filter(|x| **x > i).for_each(|x| *x -= 1);
        r
    }
    /// Gives animation data another owner (a renamed datablock).
    pub fn own_anim(&mut self, i: usize, owner: Owner) {
        let owners = Arc::make_mut(&mut self.anim_by_owner);
        owners.remove(&self.anim[i].owner);
        owners.insert(owner.clone(), i);
        Arc::make_mut(&mut self.anim[i]).owner = owner;
    }
}

/// A collection of a part's fragment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PartCollection {
    #[serde(flatten)]
    pub collection: Collection,
    /// The part's own (else a stage's, which the part's objects are linked into).
    #[serde(default)]
    pub own: bool,
    #[serde(default)]
    pub layer_collection: Option<LayerCollection>,
}

/// Datablocks to merge into a scene: a part's `scene` folder, or what a maker in this process built. Every curve
/// holds its keys itself ([`FCurve::own`]); actions, strips and drivers name curves by index into `fcurves`.
#[derive(Debug, Clone, Default)]
pub struct Fragment {
    pub objects: Vec<Object>,
    pub armatures: Vec<Armature>,
    pub meshes: Vec<Mesh>,
    pub shape_keys: Vec<ShapeKeys>,
    pub curves: Vec<CurveData>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
    pub materials: Vec<Material>,
    pub node_groups: Vec<String>,
    pub collections: Vec<PartCollection>,
    pub actions: Vec<Action>,
    pub anim: Vec<AnimData>,
    pub fcurves: Vec<FCurve>,
}

impl Fragment {
    /// Reads a part's `scene` folder.
    pub fn read(dir: impl AsRef<Path>) -> Result<Fragment> {
        let dir = dir.as_ref();
        let path = dir.join("scene.json");
        let at = || format!("part: {}", path.display());
        Fragment::with(&std::fs::read(&path).with_context(at)?, |a| read_keys(dir, a)).with_context(at)
    }

    /// The same from the text of `scene.json` and what gives the bytes of each of its key arrays by the file's name.
    pub fn parse(text: &[u8], bytes: impl Fn(&str) -> Result<Vec<u8>>) -> Result<Fragment> {
        fn array<T: bytemuck::Pod>(bytes: &dyn Fn(&str) -> Result<Vec<u8>>, spec: &ArraySpec) -> Result<Shared<T>> {
            let b = bytes(&spec.file)?;
            let rows = spec.shape.first().copied().unwrap_or(0);
            ensure!(b.len() == rows * size_of::<T>(), "{} is {} bytes, not {rows} rows of {}", spec.file, b.len(), size_of::<T>());
            Ok(b.chunks_exact(size_of::<T>()).map(bytemuck::pod_read_unaligned).collect::<Vec<T>>().into())
        }
        Fragment::with(text, |a| Ok(Keys {
            frame: array(&bytes, &a.key_frame)?,
            value: array(&bytes, &a.key_value)?,
            interp: array(&bytes, &a.key_interp)?,
            ext_f32: array(&bytes, &a.key_ext_f32)?,
            ext_u8: array(&bytes, &a.key_ext_u8)?,
        }))
    }

    fn with(text: &[u8], keys: impl FnOnce(&Arrays) -> Result<Keys>) -> Result<Fragment> {
        #[derive(Deserialize)]
        struct Doc {
            objects: Vec<Object>,
            armatures: Vec<Armature>,
            meshes: Vec<Mesh>,
            shape_keys: Vec<ShapeKeys>,
            curves: Vec<CurveData>,
            cameras: Vec<Camera>,
            lights: Vec<Light>,
            #[serde(default)]
            materials: Vec<Material>,
            #[serde(default)]
            node_groups: Vec<String>,
            #[serde(default)]
            collections: Vec<PartCollection>,
            actions: Vec<Action>,
            anim: Vec<AnimData>,
            fcurves: Vec<FCurve>,
            arrays: Arrays,
        }
        let d: Doc = serde_json::from_slice(text)?;
        let keys = keys(&d.arrays)?;
        let mut f = Fragment {
            objects: d.objects,
            armatures: d.armatures,
            meshes: d.meshes,
            shape_keys: d.shape_keys,
            curves: d.curves,
            cameras: d.cameras,
            lights: d.lights,
            materials: d.materials,
            node_groups: d.node_groups,
            collections: d.collections,
            actions: d.actions,
            anim: d.anim,
            fcurves: d.fcurves,
        };
        for fc in &mut f.fcurves {
            fc.take_keys(&keys)?;
        }
        Ok(f)
    }
}

impl FCurve {
    /// Its keys copied out of `keys` (the arrays its ranges are of) into its own.
    pub fn take_keys(&mut self, keys: &Keys) -> Result<()> {
        let [s, n] = self.keys;
        ensure!(s + n <= keys.frame.len(), "F-curve '{}': keys out of range", self.data_path);
        let ext = match self.ext {
            Some(e) => {
                ensure!(e + n <= keys.ext_f32.len(), "F-curve '{}': handles out of range", self.data_path);
                (keys.ext_f32[e..e + n].to_vec(), keys.ext_u8[e..e + n].to_vec())
            }
            None => Default::default(),
        };
        self.set_own(OwnKeys {
            frame: keys.frame[s..s + n].to_vec(),
            value: keys.value[s..s + n].to_vec(),
            interp: keys.interp[s..s + n].to_vec(),
            ext_f32: ext.0,
            ext_u8: ext.1,
        });
        Ok(())
    }
    /// Gives it keys of its own: what was derived from the ones before is dropped.
    pub fn set_own(&mut self, k: OwnKeys) {
        self.keys = [0, k.frame.len()];
        self.ext = (!k.ext_f32.is_empty()).then_some(0);
        self.own = Some(Arc::new(k));
        self.memo = Memo::default();
    }
}
