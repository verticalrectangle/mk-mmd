//! Custom properties, written as Blender's `thing["key"] = value` writes them.

use std::collections::HashMap;

use mkr_rig::scene::{
    Armature, Bone, Camera, CurveData, Light, Material, Mesh, Modifier, Object, PoseBone, Props, SceneInfo, ShapeKeys, Val,
};

/// A record that has custom properties, with the range an animated one is held to and the default the NLA takes for it.
pub trait Custom {
    fn fields(&mut self) -> (&mut Props, &mut HashMap<String, [f64; 2]>, &mut Props);

    /// `self[key] = v`. A new property, or one of another kind than before, gets Blender's range and default for its
    /// kind; a number that stays one keeps its own.
    fn set_custom(&mut self, key: &str, v: impl Into<Val>)
    where
        Self: Sized,
    {
        let v = v.into();
        let (custom, ranges, defaults) = self.fields();
        let (old, new) = (custom.0.get(key).map(Kind::of), Kind::of(&v));
        custom.0.set(key, v);
        if old == Some(new) {
            return;
        }
        let whole = |x: f64| if new.whole() { x.trunc() } else { x };
        if old.is_some_and(Kind::number) && new.number() {
            if let Some(r) = ranges.get_mut(key) {
                *r = r.map(whole);
            }
            if let Some(d) = defaults.0.get(key).and_then(Val::as_f64) {
                defaults.0.set(key, if new.whole() { Val::Int(d as i64) } else { Val::Num(d) });
            }
            return;
        }
        ranges.remove(key);
        defaults.0.remove(key);
        match new {
            Kind::Float | Kind::Floats => {
                ranges.insert(key.into(), [-(f32::MAX as f64), f32::MAX as f64]);
                defaults.0.set(key, Val::Num(0.0));
            }
            Kind::Int | Kind::Ints => {
                ranges.insert(key.into(), [i32::MIN as f64, i32::MAX as f64]);
                defaults.0.set(key, Val::Int(0));
            }
            Kind::Bool => {
                defaults.0.set(key, false);
            }
            Kind::Text => {
                defaults.0.set(key, "");
            }
            Kind::Other => {}
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Bool,
    Int,
    Float,
    Text,
    Ints,
    Floats,
    Other,
}
impl Kind {
    fn of(v: &Val) -> Kind {
        match v {
            Val::Bool(_) => Kind::Bool,
            Val::Int(_) => Kind::Int,
            Val::Num(_) => Kind::Float,
            Val::Str(_) => Kind::Text,
            Val::List(l) if !l.is_empty() && l.iter().all(|x| matches!(x, Val::Bool(_))) => Kind::Other,
            Val::List(l) => if l.iter().any(|x| matches!(x, Val::Num(_))) { Kind::Floats } else { Kind::Ints },
            _ => Kind::Other,
        }
    }
    fn number(self) -> bool {
        matches!(self, Kind::Int | Kind::Float | Kind::Ints | Kind::Floats)
    }
    fn whole(self) -> bool {
        matches!(self, Kind::Int | Kind::Ints)
    }
}

macro_rules! custom {
    ($($t:ty)*) => { $(impl Custom for $t {
        fn fields(&mut self) -> (&mut Props, &mut HashMap<String, [f64; 2]>, &mut Props) {
            (&mut self.custom, &mut self.custom_ranges, &mut self.custom_defaults)
        }
    })* };
}
custom!(SceneInfo Modifier Object PoseBone Armature Bone Mesh ShapeKeys CurveData Camera Light Material);
