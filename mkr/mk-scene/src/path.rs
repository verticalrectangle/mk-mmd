//! Data paths (`pose.bones["b"].location`, `key_blocks["x"].value`, `["mk_x"]`): the stored value one names.

use mkr_rig::scene::{Bag, Constraint, Kind, Object, PoseBone, Scene as Doc, SceneInfo, Val};

/// A piece of a path.
#[derive(Debug, Clone, PartialEq)]
enum Seg<'a> {
    Name(&'a str),
    Key(String),
    At(usize),
}

fn segments(path: &str) -> Option<Vec<Seg<'_>>> {
    let mut out = Vec::with_capacity(4);
    let mut s = path;
    while !s.is_empty() {
        if let Some(r) = s.strip_prefix("[\"") {
            let mut k = String::new();
            let mut it = r.char_indices();
            loop {
                match it.next()? {
                    (_, '\\') => k.push(it.next()?.1),
                    (i, '"') => {
                        s = r[i + 1..].strip_prefix(']')?;
                        break;
                    }
                    (_, c) => k.push(c),
                }
            }
            out.push(Seg::Key(k));
        } else if let Some(r) = s.strip_prefix('[') {
            let (n, r) = r.split_once(']')?;
            out.push(Seg::At(n.parse().ok()?));
            s = r;
        } else {
            let r = s.strip_prefix('.').unwrap_or(s);
            let n = r.find(['.', '[']).unwrap_or(r.len());
            if n == 0 {
                return None;
            }
            out.push(Seg::Name(&r[..n]));
            s = &r[n..];
        }
    }
    Some(out)
}

/// `name` as a data path writes it between quotes.
pub(crate) fn quote(name: &str) -> String {
    name.replace('\\', "\\\\").replace('"', "\\\"")
}

/// The place of a stored value, or of a channel's items.
pub(crate) enum Cell<'a> {
    F(&'a mut f64),
    Fs(&'a mut [f64]),
    B(&'a mut bool),
    V(&'a mut Val),
}

fn bag<'a>(b: &'a mut Bag, segs: &[Seg]) -> Option<Cell<'a>> {
    let mut v = match &segs[0] {
        Seg::Name(n) => b.get(n).is_some().then(|| b.get_mut(n))??,
        Seg::Key(k) => b.get(k).is_some().then(|| b.get_mut(k))??,
        Seg::At(_) => return None,
    };
    for s in &segs[1..] {
        v = match (v, s) {
            (Val::Map(m), Seg::Name(n)) => m.get_mut(n)?,
            (Val::Map(m), Seg::Key(n)) => m.get_mut(n)?,
            _ => return None,
        };
    }
    Some(Cell::V(v))
}

fn constraint<'a>(c: &'a mut [Constraint], segs: &[Seg]) -> Option<Cell<'a>> {
    let [Seg::Key(k), rest @ ..] = segs else { return None };
    let c = c.iter_mut().find(|c| c.name == *k)?;
    match rest {
        [Seg::Name("influence")] => Some(Cell::F(&mut c.influence)),
        [Seg::Name("mute")] => Some(Cell::B(&mut c.mute)),
        [_, ..] => bag(&mut c.props.0, rest),
        [] => None,
    }
}

fn bone<'a>(b: &'a mut PoseBone, segs: &[Seg]) -> Option<Cell<'a>> {
    match segs {
        [Seg::Name(n)] => Some(match *n {
            "location" => Cell::Fs(&mut b.location),
            "rotation_quaternion" => Cell::Fs(&mut b.rotation_quaternion),
            "rotation_euler" => Cell::Fs(&mut b.rotation_euler),
            "rotation_axis_angle" => Cell::Fs(&mut b.rotation_axis_angle),
            "scale" => Cell::Fs(&mut b.scale),
            "ik_stretch" => Cell::F(&mut b.ik_stretch),
            _ => return bag(&mut b.custom.0, segs),
        }),
        [Seg::Name("constraints"), rest @ ..] => constraint(&mut b.constraints, rest),
        [Seg::Key(_), ..] => bag(&mut b.custom.0, segs),
        _ => None,
    }
}

fn object<'a>(o: &'a mut Object, segs: &[Seg]) -> Option<Cell<'a>> {
    match segs {
        [Seg::Name("pose"), Seg::Name("bones"), Seg::Key(b), rest @ ..] if !rest.is_empty() => {
            bone(o.pose.as_mut()?.bones.iter_mut().find(|x| x.name == *b)?, rest)
        }
        [Seg::Name("constraints"), rest @ ..] => constraint(&mut o.constraints, rest),
        [Seg::Name("modifiers"), Seg::Key(m), rest @ ..] if !rest.is_empty() => {
            let m = o.modifiers.iter_mut().find(|x| x.name == *m)?;
            if matches!(rest[0], Seg::Key(_)) { bag(&mut m.custom.0, rest) } else { bag(&mut m.props.0, rest) }
        }
        [Seg::Key(_), ..] => bag(&mut o.custom.0, segs),
        [Seg::Name(n), rest @ ..] => Some(match *n {
            "location" => Cell::Fs(&mut o.location),
            "rotation_quaternion" => Cell::Fs(&mut o.rotation_quaternion),
            "rotation_euler" => Cell::Fs(&mut o.rotation_euler),
            "rotation_axis_angle" => Cell::Fs(&mut o.rotation_axis_angle),
            "scale" => Cell::Fs(&mut o.scale),
            "delta_location" => Cell::Fs(&mut o.delta_location),
            "delta_rotation_euler" => Cell::Fs(&mut o.delta_rotation_euler),
            "delta_rotation_quaternion" => Cell::Fs(&mut o.delta_rotation_quaternion),
            "delta_scale" => Cell::Fs(&mut o.delta_scale),
            "hide_render" => Cell::B(&mut o.hide_render),
            "hide_viewport" => Cell::B(&mut o.hide_viewport),
            // An add-on's property: not in the file.
            _ if !rest.is_empty() && !o.props.0.contains_key(n) => return None,
            _ => return bag(&mut o.props.0, segs),
        }),
        _ => None,
    }
}

/// A group of the scene's settings.
pub(crate) fn settings<'a>(s: &'a mut SceneInfo, group: &str) -> Option<&'a mut Bag> {
    Some(match group {
        "render" => &mut s.render.0,
        "view_settings" => &mut s.view_settings.0,
        "display_settings" => &mut s.display_settings.0,
        "sequencer_colorspace_settings" => &mut s.sequencer_colorspace_settings.0,
        "eevee" => &mut s.eevee.0,
        "display" => &mut s.display.0,
        "unit_settings" => &mut s.unit_settings.0,
        _ => return None,
    })
}

/// The stored value `path` names in record `i` of `kind` (`None`: the scene's own). `None` when the scene file does
/// not keep it.
pub(crate) fn cell<'a>(doc: &'a mut Doc, kind: Option<Kind>, i: usize, path: &str) -> Option<Cell<'a>> {
    let segs = segments(path)?;
    if segs.is_empty() {
        return None;
    }
    let keyed = matches!(segs[0], Seg::Key(_));
    macro_rules! generic {
        ($t:ty) => {{
            let r = doc.record_mut::<$t>(i);
            if keyed { bag(&mut r.custom.0, &segs) } else { bag(&mut r.props.0, &segs) }
        }};
    }
    match kind {
        Some(Kind::Object) => object(doc.record_mut::<Object>(i), &segs),
        Some(Kind::ShapeKeys) => {
            let k = doc.record_mut::<mkr_rig::scene::ShapeKeys>(i);
            match segs.as_slice() {
                [Seg::Name("key_blocks"), Seg::Key(b), Seg::Name(n)] => {
                    let b = k.blocks.iter_mut().find(|x| x.name == *b)?;
                    Some(match *n {
                        "value" => Cell::F(&mut b.value),
                        "slider_min" => Cell::F(&mut b.slider_min),
                        "slider_max" => Cell::F(&mut b.slider_max),
                        "mute" => Cell::B(&mut b.mute),
                        _ => return None,
                    })
                }
                [Seg::Name("eval_time")] => Some(Cell::F(&mut k.eval_time)),
                _ if keyed => bag(&mut k.custom.0, &segs),
                _ => None,
            }
        }
        Some(Kind::Curve) => match segs.as_slice() {
            [Seg::Name("splines"), Seg::At(s), Seg::Name(list), Seg::At(p), Seg::Name(n)] => {
                let s = doc.record_mut::<mkr_rig::scene::CurveData>(i).splines.get_mut(*s)?;
                if *list == "points" {
                    let p = s.points.get_mut(*p)?;
                    Some(match *n {
                        "co" => Cell::Fs(&mut p.co),
                        "radius" => Cell::F(&mut p.radius),
                        "tilt" => Cell::F(&mut p.tilt),
                        _ => return None,
                    })
                } else {
                    let p = s.bezier_points.get_mut(*p)?;
                    Some(match *n {
                        "co" => Cell::Fs(&mut p.co),
                        "handle_left" => Cell::Fs(&mut p.handle_left),
                        "handle_right" => Cell::Fs(&mut p.handle_right),
                        "radius" => Cell::F(&mut p.radius),
                        "tilt" => Cell::F(&mut p.tilt),
                        _ => return None,
                    })
                }
            }
            _ => generic!(mkr_rig::scene::CurveData),
        },
        Some(Kind::Camera) => generic!(mkr_rig::scene::Camera),
        Some(Kind::Light) => generic!(mkr_rig::scene::Light),
        Some(Kind::Armature) if keyed => bag(&mut doc.record_mut::<mkr_rig::scene::Armature>(i).custom.0, &segs),
        Some(Kind::Mesh) if keyed => bag(&mut doc.record_mut::<mkr_rig::scene::Mesh>(i).custom.0, &segs),
        None if keyed => bag(&mut doc.scene.custom.0, &segs),
        None if segs.len() > 1 => match segs[0] {
            Seg::Name(g) => bag(settings(&mut doc.scene, g)?, &segs[1..]),
            _ => None,
        },
        _ => None,
    }
}

impl Cell<'_> {
    /// Its items' count when it is an array.
    pub fn len(&self) -> Option<usize> {
        match self {
            Cell::Fs(a) => Some(a.len()),
            Cell::V(Val::List(a)) => Some(a.len()),
            _ => None,
        }
    }
    /// The value (item `index` of an array); `None` when it is not a number.
    pub fn get(&self, index: usize) -> Option<f64> {
        fn num(v: &Val) -> Option<f64> {
            v.as_f64().or_else(|| v.as_bool().map(|b| b as u8 as f64))
        }
        match self {
            Cell::F(v) => Some(**v),
            Cell::Fs(a) => a.get(index).copied(),
            Cell::B(b) => Some(**b as u8 as f64),
            Cell::V(Val::List(a)) => a.get(index).and_then(num),
            Cell::V(v) => num(v),
        }
    }
    /// How `keyframe_insert` sees it: (the value, whether its curve holds between keys, whether it is an integer).
    pub fn kind(&self, index: usize) -> Option<(f64, bool, bool)> {
        let v = self.get(index)?;
        let item = match self {
            Cell::V(Val::List(a)) => a.get(index)?,
            Cell::V(v) => v,
            Cell::B(_) => return Some((v, true, true)),
            _ => return Some((v, false, false)),
        };
        Some((v, matches!(item, Val::Bool(_)), matches!(item, Val::Bool(_) | Val::Int(_))))
    }
    /// Stores an evaluated value as Blender's setter does: a float in 32 bits, an integer truncated.
    pub fn set(self, index: usize, v: f64) {
        fn like(old: &Val, v: f64) -> Val {
            match old {
                Val::Bool(_) => Val::Bool(v != 0.0),
                Val::Int(_) => Val::Int(v as i64),
                _ => Val::Num(v as f32 as f64),
            }
        }
        match self {
            Cell::F(x) => *x = v as f32 as f64,
            Cell::Fs(a) => {
                if let Some(x) = a.get_mut(index) {
                    *x = v as f32 as f64;
                }
            }
            Cell::B(b) => *b = v != 0.0,
            Cell::V(Val::List(a)) => {
                if let Some(x) = std::sync::Arc::make_mut(a).get_mut(index) {
                    *x = like(x, v);
                }
            }
            Cell::V(x) => {
                let new = like(x, v);
                *x = new;
            }
        }
    }
}
