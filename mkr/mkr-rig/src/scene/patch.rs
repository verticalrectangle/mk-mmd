//! A structural patch of a parsed scene ([`Scene::patch`]): a new version in which the records a patch names are
//! replaced, added or removed, every other record shared with the version before (behind the same `Arc`, not parsed
//! and not copied), and the scene's own tables (the name index, animation data by owner) brought up to date. What is
//! derived from records across the scene (parents and children, the evaluation order, constraints', drivers' and
//! modifiers' targets, actions' and NLA's links) lives in the evaluator, which a version builds from its records:
//! the patched scene is the scene the whole text with these records gives.

use super::*;

/// A patch, as `scene.json`'s records (docs/native_build.md, "The scene file").
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Patch {
    #[serde(default)]
    records: Records,
    /// `[kind, name]`, `kind` a key of `records`.
    #[serde(default)]
    removed: Vec<(String, String)>,
    #[serde(default)]
    anim: Vec<AnimData>,
    /// `[collection, name, embedded]`.
    #[serde(default)]
    anim_removed: Vec<(String, String, Option<String>)>,
    /// `[index, record]`: below the scene's count a replacement, from it on appended in order.
    #[serde(default)]
    fcurves: Vec<(usize, FCurve)>,
    #[serde(default)]
    scene: Option<SceneInfo>,
    #[serde(default)]
    view_layers: Option<Vec<ViewLayer>>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct Records {
    #[serde(default)]
    collections: Vec<Collection>,
    #[serde(default)]
    objects: Vec<Object>,
    #[serde(default)]
    armatures: Vec<Armature>,
    #[serde(default)]
    meshes: Vec<Mesh>,
    #[serde(default)]
    shape_keys: Vec<ShapeKeys>,
    #[serde(default)]
    curves: Vec<CurveData>,
    #[serde(default)]
    cameras: Vec<Camera>,
    #[serde(default)]
    lights: Vec<Light>,
    #[serde(default)]
    worlds: Vec<World>,
    #[serde(default)]
    materials: Vec<Material>,
    #[serde(default)]
    actions: Vec<Action>,
}

/// `records` of one kind into the scene: a name it has is replaced in place, a new one appended. Their indices.
fn put<T: Record>(sc: &mut Scene, records: Vec<T>, what: &str) -> Result<Vec<usize>> {
    let first_new = T::list(sc).len();
    let mut at_list = Vec::with_capacity(records.len());
    for r in records {
        match sc.index_of::<T>(r.name()) {
            Some(i) => {
                ensure!(i < first_new, "patch: two {what} named '{}'", r.name());
                T::list_mut(sc)[i] = Arc::new(r);
                at_list.push(i);
            }
            None => {
                at_list.push(sc.add_record(r)?);
            }
        }
    }
    Ok(at_list)
}

/// Removes record `name` from `list`; the name index is rebuilt after (indices shift).
fn remove<T: Record>(list: &mut Vec<Arc<T>>, name: &str, what: &str) -> Result<()> {
    let i = list.iter().position(|x| x.name() == name).ok_or_else(|| anyhow!("patch: no {what} '{name}' to remove"))?;
    list.remove(i);
    Ok(())
}

impl Scene {
    /// A new version of this scene with `text`'s patch applied: `{"records": {KIND: [record, ...]}, "removed":
    /// [[KIND, name], ...], "anim": [record, ...], "anim_removed": [[collection, name, embedded], ...], "fcurves":
    /// [[index, record], ...], "scene": record, "view_layers": [record, ...]}`, every key optional, records in
    /// `scene.json`'s form; KIND is `collections`, `objects`, `armatures`, `meshes`, `shape_keys`, `curves`,
    /// `cameras`, `lights`, `worlds`, `materials` or `actions`. Removals first; then a record whose name (animation
    /// data: owner) the scene has replaces it in place, another is appended to its list; an F-curve below the
    /// scene's count replaces that one, the others are appended in order (`index` = the count so far); `scene` and
    /// `view_layers` replace the scene's whole.
    ///
    /// `keys`: the key arrays of the new version (`None`: this version's). Every curve the patch does not give must
    /// find its keys at its ranges in them as they are in this version's (what the store derived from a curve is
    /// kept with its record: [`FCurve`]'s memo). Checked as [`Scene::read`] checks a file: every range the new
    /// records hold. This version is left as it is (its records shared, not changed).
    ///
    /// The result is the scene `scene.json` with the patch's records in place would give: the same records in the
    /// same order, the same name index. `Err` (starting `patch:`) names what the patch cannot do: an unknown key or
    /// kind, a record to remove that the scene does not have, an F-curve index past the end, a name twice.
    pub fn patch(&self, text: &[u8], keys: Option<Keys>) -> Result<Scene> {
        let p: Patch = serde_json::from_slice(text).context("patch: the patch's text")?;
        let mut sc = self.clone();
        let reindex = !p.removed.is_empty();
        for (kind, name) in &p.removed {
            let n = name.as_str();
            match kind.as_str() {
                "collections" => remove(&mut sc.collections, n, "collection")?,
                "objects" => remove(&mut sc.objects, n, "object")?,
                "armatures" => remove(&mut sc.armatures, n, "armature")?,
                "meshes" => remove(&mut sc.meshes, n, "mesh")?,
                "shape_keys" => remove(&mut sc.shape_keys, n, "shape key datablock")?,
                "curves" => remove(&mut sc.curves, n, "curve")?,
                "cameras" => remove(&mut sc.cameras, n, "camera")?,
                "lights" => remove(&mut sc.lights, n, "light")?,
                "worlds" => remove(&mut sc.worlds, n, "world")?,
                "materials" => remove(&mut sc.materials, n, "material")?,
                "actions" => remove(&mut sc.actions, n, "action")?,
                other => bail!("patch: removing a record of kind '{other}' is not implemented"),
            }
        }
        if reindex {
            sc.index_names("patch")?;
        }
        let r = p.records;
        put(&mut sc, r.collections, "collections")?;
        put(&mut sc, r.objects, "objects")?;
        put(&mut sc, r.armatures, "armatures")?;
        put(&mut sc, r.meshes, "meshes")?;
        put(&mut sc, r.shape_keys, "shape key datablocks")?;
        put(&mut sc, r.curves, "curves")?;
        put(&mut sc, r.cameras, "cameras")?;
        put(&mut sc, r.lights, "lights")?;
        put(&mut sc, r.worlds, "worlds")?;
        put(&mut sc, r.materials, "materials")?;
        // The actions the patch gives, to check their curves below.
        let actions = put(&mut sc, r.actions, "actions")?;

        // Animation data, by owner.
        if !p.anim_removed.is_empty() {
            for (collection, name, embedded) in p.anim_removed {
                let owner = Owner { collection, name, embedded };
                let i = sc
                    .anim
                    .iter()
                    .position(|a| a.owner == owner)
                    .ok_or_else(|| anyhow!("patch: no animation data of {owner:?} to remove"))?;
                sc.anim.remove(i);
            }
            sc.anim_by_owner = Arc::new(sc.anim.iter().enumerate().map(|(i, ad)| (ad.owner.clone(), i)).collect());
        }
        let first_new_anim = sc.anim.len();
        let mut anims = Vec::with_capacity(p.anim.len());
        for ad in p.anim {
            let i = match sc.anim_by_owner.get(&ad.owner).copied() {
                Some(i) => {
                    ensure!(i < first_new_anim, "patch: two animation data of {:?}", ad.owner);
                    sc.anim[i] = Arc::new(ad);
                    i
                }
                None => {
                    Arc::make_mut(&mut sc.anim_by_owner).insert(ad.owner.clone(), sc.anim.len());
                    sc.anim.push(Arc::new(ad));
                    sc.anim.len() - 1
                }
            };
            anims.push(i);
        }

        // F-curves.
        let mut curves = Vec::with_capacity(p.fcurves.len());
        for (i, fc) in p.fcurves {
            let n = sc.fcurves.len();
            match i.cmp(&n) {
                std::cmp::Ordering::Less => sc.fcurves[i] = Arc::new(fc),
                std::cmp::Ordering::Equal => sc.fcurves.push(Arc::new(fc)),
                std::cmp::Ordering::Greater => {
                    bail!("patch: F-curve {i} of {n} (new curves are appended in order: the next is {n})")
                }
            }
            curves.push(i);
        }
        if let Some(s) = p.scene {
            sc.scene = s;
        }
        if let Some(v) = p.view_layers {
            sc.view_layers = shared(v);
        }

        // Checked as `Scene::build` checks a file: the new keys against every curve, else the curves given.
        if let Some(k) = keys {
            let n = k.frame.len();
            ensure!(
                k.value.len() == n && k.interp.len() == n && k.ext_f32.len() == k.ext_u8.len(),
                "patch: key arrays of different lengths"
            );
            sc.keys = k;
            for fc in &sc.fcurves {
                check_ranges(fc, &sc.keys)?;
            }
        } else {
            for &i in &curves {
                check_ranges(&sc.fcurves[i], &sc.keys)?;
            }
        }
        let nf = sc.fcurves.len();
        for &i in &actions {
            let act = &sc.actions[i];
            ensure!(act.fcurves.iter().all(|&i| i < nf), "patch: action '{}' names an F-curve out of range", act.name);
        }
        for &i in &anims {
            let ad = &sc.anim[i];
            ensure!(ad.drivers.iter().all(|d| d.fcurve < nf), "patch: a driver of '{}' out of range", ad.owner.name);
            for t in &ad.nla_tracks {
                check_strip_curves(&t.strips, nf).map_err(|e| anyhow!("patch: {e:#}"))?;
            }
        }
        Ok(sc)
    }
}

fn check_ranges(fc: &FCurve, keys: &Keys) -> Result<()> {
    if fc.own.is_some() {
        return Ok(());
    }
    let [start, count] = fc.keys;
    ensure!(start + count <= keys.frame.len(), "patch: F-curve '{}' keys out of range", fc.data_path);
    if let Some(e) = fc.ext {
        ensure!(e + count <= keys.ext_f32.len(), "patch: F-curve '{}' handles out of range", fc.data_path);
    }
    Ok(())
}

