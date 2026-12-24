//! The pictures drawn in a flat look: which objects and materials each is made of, and the record mkr finishes it from
//! (fills, lines, a pencil's strokes, cut paper). Grade A.

use super::order::Pieces;
use super::{LookOf, Scene, Shot, Thing, Undrawn, as_layer, coats, sorted};
use crate::cut::look::{MaterialTable, Silhouette, Tone, Vector, select, vector_materials};
use crate::cut::{Item, Look};
use anyhow::{Context, Result};
use mk_base::colour::srgb_to_linear;
use mkr::bake::Bake;
use mkr::layers::Item as Layer;
use mkr::looks::{Finish, Kind, LookJob, LookSet, OutputLooks, Role};
use mkr::{cutout, sketch};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// A look's part of a record: the same for all its frames but for the step its strokes or its paper boil at.
struct Made {
    finish: Finish,
    /// Times a second it is drawn again.
    fps: f64,
    /// All of it and the objects it is drawn of, digested.
    digest: [u8; 32],
    pieces: Option<Arc<Pieces>>,
}

/// What a set of objects is drawn as, and what was made of it.
type SetKey<'a> = (LookOf<'a>, Vec<String>);

pub(crate) struct Looks {
    /// By job, the look's digest its picture is keyed with (reuse.rs).
    pub digests: Vec<[u8; 32]>,
    /// By job, the pieces a cut-out look lays its picture of (order.rs).
    pub pieces: Vec<Option<Arc<Pieces>>>,
}

pub(crate) struct Maker<'a> {
    scene: &'a Scene,
    bake: &'a Bake,
    output: &'a str,
    root: &'a Path,
    sets: Vec<LookSet>,
    materials: Vec<Vec<&'a str>>,
    numbers: HashMap<SetKey<'a>, usize>,
    made: HashMap<(usize, LookOf<'a>), Made>,
    hides: HashMap<LookOf<'a>, HashSet<&'a str>>,
    jobs: Vec<LookJob>,
    finish: BTreeMap<usize, Finish>,
    digests: Vec<[u8; 32]>,
    pieces: Vec<Option<Arc<Pieces>>>,
}

impl Looks {
    pub(crate) fn maker<'a>(scene: &'a Scene, bake: &'a Bake, output: &'a str, root: &'a Path) -> Maker<'a> {
        Maker {
            scene,
            bake,
            output,
            root,
            sets: Vec::new(),
            materials: Vec::new(),
            numbers: HashMap::new(),
            made: HashMap::new(),
            hides: HashMap::new(),
            jobs: Vec::new(),
            finish: BTreeMap::new(),
            digests: Vec::new(),
            pieces: Vec::new(),
        }
    }
}

/// What a picture that is not mkr's to finish needs.
const RINGS: &str = "rings live on the frame: mkr does not flip a picture to its opposite palette";
const MATTE: &str = "a figure cut out of its flat look: mkr does not make a transition's matte";

/// A flat look: the scene's objects by class, drawn as fills or as a figure.
#[derive(Clone, Copy)]
enum Flat<'a> {
    Vector(&'a Vector),
    Silhouette(&'a Silhouette),
}

impl<'a> Flat<'a> {
    fn of(look: &'a Look) -> Option<Flat<'a>> {
        match look {
            Look::Vector(v) => Some(Flat::Vector(v)),
            Look::Silhouette(s) => Some(Flat::Silhouette(s)),
            Look::Reflection(_) => None,
        }
    }

    /// The objects it hides, and of the others the ones each pass draws.
    fn sort<'o>(self, objects: &'o [Thing]) -> Classes<'o> {
        let at = |p: &[String]| select(objects.iter().map(Thing::seen), p).into_iter().collect::<HashSet<usize>>();
        let (hide, keep, knock, accent) = match self {
            Flat::Vector(v) => (at(&v.hide), at(&v.keep), HashSet::new(), HashSet::new()),
            Flat::Silhouette(s) => {
                let knock = s.knockout.as_ref().map_or(HashSet::new(), |k| at(&k.objects));
                (at(&s.hide), at(&s.keep), knock, at(&s.accent))
            }
        };
        let mut out = Classes::default();
        for (i, o) in objects.iter().enumerate() {
            let class = if hide.contains(&i) && !keep.contains(&i) {
                &mut out.hide
            } else if knock.contains(&i) {
                &mut out.knock
            } else if o.text {
                &mut out.text
            } else if !accent.contains(&i) {
                &mut out.subject
            } else if o.soft {
                &mut out.soft
            } else {
                &mut out.hard
            };
            class.push(o.name.as_str());
        }
        out
    }
}

#[derive(Default)]
struct Classes<'a> {
    hide: Vec<&'a str>,
    subject: Vec<&'a str>,
    /// Of the accent's colour: opaque, and shining through what they are made of.
    hard: Vec<&'a str>,
    soft: Vec<&'a str>,
    text: Vec<&'a str>,
    knock: Vec<&'a str>,
}

fn tones(v: &Vector) -> Vec<cutout::Tone> {
    let tone = |kind: &str, cel, colors, at, grey| cutout::Tone { kind: kind.to_owned(), cel, colors, at, grey };
    v.tones
        .iter()
        .map(|(_, t)| match t {
            Tone::Drawn { colors, at, grey } => tone("drawn", false, colors.clone(), at.clone(), *grey),
            Tone::Flat { lit } => tone("flat", false, vec![*lit], Vec::new(), 1.0),
            Tone::Cel { lit, shade: None } => tone("flat", true, vec![*lit], Vec::new(), 1.0),
            Tone::Cel { lit, shade: Some(s) } => tone("lit", true, vec![*lit, *s], Vec::new(), 1.0),
            Tone::Lit { lit, shade } => tone("lit", false, vec![*lit, *shade], Vec::new(), 1.0),
        })
        .collect()
}

/// By material number, its piece and its tone (-1: the background).
fn toned(t: &MaterialTable) -> Vec<[i64; 2]> {
    let tone = |i: usize| if i == 0 { -1 } else { t.tones[i] as i64 };
    t.groups.iter().enumerate().map(|(i, g)| [i64::from(*g), tone(i)]).collect()
}

fn make(v: &Vector, table: &MaterialTable) -> (Finish, f64) {
    let (files, shade_level) = (Vec::new(), v.shade_level());
    let lines = sketch::Lines { outline: v.lines.outline, inner: v.lines.inner };
    if let Some(s) = &v.sketch {
        if s.pen == "crayon" {
            return (Finish::Sheet(coats::crayon(v, s, table, toned(table), tones(v))), s.fps);
        }
        let turn = |k: i64| {
            let a = (std::f64::consts::PI * (0.25 + 0.5 * (k % 2) as f64 + 0.125 * (k / 2) as f64)) as f32;
            [a.cos(), a.sin()]
        };
        let pencil = sketch::Pencil {
            paper: s.paper,
            ink: s.ink,
            boil: s.boil,
            strokes: s.strokes as u32,
            grain: s.grain,
            hatch: s.hatch,
            seed: s.seed as u64,
            dense_hatch: s.dense_hatch,
            dense_strokes: s.dense_strokes as u32,
            step: 0,
            turns: (0..s.dense_strokes).map(turn).collect(),
        };
        let hatch = |i: usize| table.hatch.get(i).map_or(0, |h| i64::from(*h));
        let ids = table.groups.iter().enumerate().map(|(i, g)| [i64::from(*g), hatch(i)]).collect();
        let finish = sketch::Finish { files, sketch: Some(pencil), fill: None, lines, shade_level, ids };
        return (Finish::Sketch(finish), s.fps);
    }
    let Some(c) = &v.cutout else {
        let p = v.colors;
        let fill = sketch::Fill { background: p.background, line: p.line, inner: p.inner, tones: tones(v) };
        let finish = sketch::Finish { files, sketch: None, fill: Some(fill), lines, shade_level, ids: toned(table) };
        return (Finish::Sketch(finish), 0.0);
    };
    let nearer: Vec<f64> = table.nearer.iter().map(|b| f64::from_bits(*b)).collect();
    let finish = cutout::Finish {
        files,
        step: 0,
        background: v.colors.background,
        cutout: cutout::Spec {
            rough: c.rough,
            grain: c.grain,
            lift: c.lift,
            seed: c.seed as u64,
            rim: c.rim.map(|r| cutout::Rim { color: r.color, width: r.width }),
            shadow: c.shadow.map(|s| cutout::Shadow { color: s.color, offset: s.offset, blur: s.blur, alpha: s.alpha }),
            tuck: c.tuck,
        },
        shade_level,
        ids: toned(table),
        tones: tones(v),
        nearer: if nearer.iter().any(|n| *n != 0.0) { nearer } else { Vec::new() },
    };
    (Finish::Cutout(finish), c.fps)
}

impl<'a> Maker<'a> {
    /// The number of the set of objects a look draws with `hidden` gone.
    fn set(&mut self, name: LookOf<'a>, look: Flat<'a>, hidden: &[String]) -> usize {
        let key = (name, sorted(hidden));
        if let Some(n) = self.numbers.get(&key) {
            return *n;
        }
        let objects = &self.scene.objects;
        let c = look.sort(objects);
        // the materials are numbered from all the look draws, so a piece keeps its number with objects hidden
        let of: HashMap<&str, &Thing> = objects.iter().map(|o| (o.name.as_str(), o)).collect();
        let materials = match look {
            Flat::Vector(_) => vector_materials(c.subject.iter().map(|n| of[n].materials.as_slice())),
            Flat::Silhouette(_) => Vec::new(),
        };
        let linear = |c: [f64; 3]| c.map(|v| srgb_to_linear(v) as f32);
        let (kind, [subject_color, accent_color], samples, tex, light) = match look {
            Flat::Vector(v) => (Kind::Vector, [[0.0; 3]; 2], 16, v.textured(), v.light.map(|x| x as f32)),
            Flat::Silhouette(s) => {
                (Kind::Silhouette, [linear(s.colors.subject), linear(s.colors.accent)], s.samples as u32, false, [0.0; 3])
            }
        };
        let left = |names: Vec<&str>| -> Vec<String> {
            names.into_iter().filter(|n| key.1.binary_search_by(|h| h.as_str().cmp(n)).is_err()).map(str::to_owned).collect()
        };
        self.sets.push(LookSet {
            kind,
            hide: Vec::new(),
            subject: left(c.subject),
            hard: left(c.hard),
            soft: left(c.soft),
            kind_type: left(c.text),
            knock: left(c.knock),
            subject_color,
            accent_color,
            samples,
            ids: materials.iter().enumerate().map(|(i, m)| ((*m).to_owned(), i as u32 + 1)).collect(),
            tex,
            light,
        });
        self.materials.push(materials);
        self.numbers.insert(key, self.sets.len() - 1);
        self.sets.len() - 1
    }

    /// A picture of `shot` in its look, when it has a flat one: the number of its job.
    #[allow(clippy::too_many_arguments)]
    fn job(
        &mut self,
        role: Role,
        frame: i64,
        shot: &'a Shot,
        hidden: &[String],
        own: bool,
        file: &dyn Fn() -> String,
        undrawn: &mut Undrawn,
    ) -> Result<Option<usize>> {
        let (Some((name, look)), Some(camera)) =
            (self.scene.look(self.output, frame, shot, own), shot.cameras.get(self.output))
        else {
            return Ok(None);
        };
        let Some(flat) = Flat::of(look) else {
            return Ok(None);
        };
        if role == Role::Matte || matches!(flat, Flat::Vector(_)) && self.scene.ringed(frame) {
            undrawn.add(&shot.name, "", if role == Role::Matte { MATTE } else { RINGS }, frame);
            return Ok(None);
        }
        let set = self.set(name, flat, hidden);
        if !self.made.contains_key(&(set, name)) {
            let (finish, fps, pieces) = match flat {
                Flat::Vector(v) => {
                    let table = v.table(&self.materials[set]).map_err(|e| e.context(format!("shot {}", shot.name)))?;
                    let (finish, fps) = make(v, &table);
                    let cut = matches!(finish, Finish::Cutout(_));
                    (finish, fps, cut.then(|| Arc::new(Pieces::of(&self.materials[set], &table.groups))))
                }
                Flat::Silhouette(s) => (Finish::Sheet(coats::silhouette(s, !self.sets[set].hard.is_empty())), 0.0, None),
            };
            self.made.insert((set, name), Made { digest: digest(&self.sets[set], &finish), finish, fps, pieces });
        }
        let made = &self.made[&(set, name)];
        let id = self.jobs.len();
        self.jobs.push(LookJob {
            id,
            role,
            frame,
            shot: shot.name.clone(),
            set,
            camera: camera.clone(),
            look: name.to_string(),
        });
        let k = frame - self.bake.doc.frame0;
        let t = k as f64 / self.bake.doc.fps;
        let step = if made.fps > 0.0 { (t * made.fps + 1e-6).floor() as i64 } else { 0 };
        let mut h = blake3::Hasher::new();
        h.update(&made.digest).update(&step.to_le_bytes()).update(&[role as u8]);
        let mut finish = made.finish.clone();
        if let (Flat::Silhouette(s), Finish::Sheet(f)) = (flat, &mut finish) {
            let values = s.tint.iter().map(|t| self.scene.tint(self.bake, &t.object, &t.prop, k)).collect::<Result<Vec<_>>>();
            let values = values.with_context(|| format!("shot {}", shot.name))?;
            values.iter().for_each(|v| _ = h.update(&v.to_le_bytes()));
            (f.page, f.glows) = coats::page(s, &values);
        }
        self.digests.push(*h.finalize().as_bytes());
        self.pieces.push(made.pieces.clone());
        let files: Vec<PathBuf> = vec![self.root.join(file())];
        match &mut finish {
            Finish::Cutout(f) => (f.files, f.step) = (files, step as u64),
            Finish::Sheet(f) => {
                f.files = files;
                if let Some(d) = &mut f.drawing {
                    d.step = step.rem_euclid(1 << 32) as u64;
                }
            }
            Finish::Sketch(f) => {
                f.files = files;
                if let Some(p) = &mut f.sketch {
                    p.step = step.rem_euclid(1 << 32) as u64;
                }
            }
        }
        self.finish.insert(id, finish);
        Ok(Some(id))
    }

    pub(crate) fn frame(&mut self, frame: i64, shot: &'a Shot, undrawn: &mut Undrawn) -> Result<Option<usize>> {
        self.job(Role::Frame, frame, shot, &[], false, &|| format!("{frame:05}.png"), undrawn)
    }

    /// A layer as mkr takes it, with its look's job, or for a figure the names its look leaves on screen.
    pub(crate) fn layer(&mut self, frame: i64, item: &Item, names: &[String], undrawn: &mut Undrawn) -> Result<Layer> {
        let (mut look, mut shown) = (BTreeMap::new(), BTreeMap::new());
        let scene = self.scene;
        if let Some(shot) = scene.shot(item.shot()) {
            let job = match item {
                Item::Plate { shot: s } => {
                    self.job(Role::Plate, frame, shot, &[], false, &|| format!("plate/{s}/{frame:05}.png"), undrawn)?
                }
                Item::Bare { key, own, .. } => {
                    self.job(Role::Bare, frame, shot, names, *own, &|| format!("bare/{key}/{frame:05}.png"), undrawn)?
                }
                Item::Matte { .. } => self.job(Role::Matte, frame, shot, &[], false, &String::new, undrawn)?,
                Item::Point { .. } => None,
                Item::Figure { .. } => {
                    let look = scene.look(self.output, frame, shot, false);
                    if let Some((name, flat)) = look.and_then(|(n, l)| Some((n, Flat::of(l)?))) {
                        let hid = self.hides.entry(name).or_insert_with(|| flat.sort(&scene.objects).hide.into_iter().collect());
                        let left = names.iter().filter(|n| !hid.contains(n.as_str())).cloned().collect();
                        shown.insert(self.output.to_owned(), left);
                    }
                    None
                }
            };
            if let Some(j) = job {
                look.insert(self.output.to_owned(), j);
            }
        }
        Ok(as_layer(item, names, look, shown))
    }

    /// The looks as mkr takes them, `at` the jobs of the cut's own frames.
    pub(crate) fn take(self, at: BTreeMap<i64, usize>) -> (OutputLooks, Looks) {
        let looks = OutputLooks { sets: self.sets, jobs: self.jobs, frames: at, finish: self.finish, order: None };
        (looks, Looks { digests: self.digests, pieces: self.pieces })
    }
}

/// All that makes a look's pictures besides the scene and the step they are drawn at.
fn digest(set: &LookSet, finish: &Finish) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    let names = |h: &mut blake3::Hasher, list: &[String]| {
        h.update(&(list.len() as u64).to_le_bytes());
        for n in list {
            h.update(&(n.len() as u64).to_le_bytes()).update(n.as_bytes());
        }
    };
    for list in [&set.subject, &set.hard, &set.soft, &set.kind_type, &set.knock] {
        names(&mut h, list);
    }
    set.subject_color.iter().chain(&set.accent_color).for_each(|x| _ = h.update(&x.to_le_bytes()));
    h.update(&set.samples.to_le_bytes());
    for (m, i) in &set.ids {
        names(&mut h, std::slice::from_ref(m));
        h.update(&i.to_le_bytes());
    }
    h.update(&[u8::from(set.tex)]);
    set.light.iter().for_each(|x| _ = h.update(&x.to_le_bytes()));
    // the record has no key it is told by but its values: its JSON is every one of them
    if let Ok(rec) = serde_json::to_vec(finish) {
        h.update(&rec);
    }
    *h.finalize().as_bytes()
}
