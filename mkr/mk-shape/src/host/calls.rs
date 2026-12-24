//! What each function of [`super::words`] does, and what forms and spots answer to.

use std::sync::Arc;

use glam::{DVec2, DVec3, DVec4};
use mk_geo::geo::Faces;
use mk_geo::{Rings, Scale};
use serde_json::{Map, Value as Json, json};

use super::words::{Args, Each, point, rows2, rows3, three};
use super::{Deed, INKS, Ink, Lamp, Paint, Shape, Slot, Spot, plain};
use crate::eyes::{Check, Gap, Item, Look, length};
use crate::formula::{self, Formula, cpu::Loop};
use crate::forms::{self, Anchor, Attached, Fine, Form, Swept, Turned};
use crate::lang::{Array, Call, Dict, Handle, Res, Value, Vm, error, type_error, value_error};

fn slot(v: &Value, what: &str) -> Res<Arc<Slot>> {
    if let Value::Host(h) = v
        && let Ok(s) = h.data.clone().downcast::<Slot>()
    {
        return Ok(s);
    }
    Err(type_error(format!("{what} is a form, not {}", v.said())))
}
/// The form a relation is about to change: the statement that made it is tied to this one.
fn change(v: &Value, what: &str) -> Res<Arc<Slot>> {
    let s = slot(v, what)?;
    if let Value::Host(h) = v {
        h.changes();
    }
    Ok(s)
}
/// The same for all in lists.
fn changes(v: &Value) -> Res<()> {
    match v {
        Value::Host(h) => h.changes(),
        v => v.items()?.iter().try_for_each(changes)?,
    }
    Ok(())
}
fn slots(v: &[Value], what: &str) -> Res<Vec<Arc<Slot>>> {
    if v.is_empty() {
        return Err(type_error(format!("{what} is a form or several, none was given")));
    }
    v.iter().map(|v| slot(v, what)).collect()
}
/// A form, a list of them, lists in lists.
fn several(v: &Value, what: &str) -> Res<Vec<Arc<Slot>>> {
    match v {
        Value::List(_) | Value::Tuple(_) => {
            let mut out = Vec::new();
            for v in v.items()? {
                out.extend(several(&v, what)?);
            }
            if out.is_empty() { Err(type_error(format!("{what} is empty"))) } else { Ok(out) }
        }
        v => Ok(vec![slot(v, what)?]),
    }
}
fn spot_of(v: &Value) -> Option<&Spot> {
    match v {
        Value::Host(h) => h.of(),
        _ => None,
    }
}

/// A direction: three numbers, a spot's `out`, or a word.
fn direction(v: &Value, what: &str) -> Res<DVec3> {
    if let Some(s) = spot_of(v) {
        return Ok(s.now().out);
    }
    if let Some(s) = v.str() {
        return way(s).ok_or_else(|| value_error(format!("{what}: no direction is called {s:?}")).nearest(s, WAYS.iter().map(|w| w.0)));
    }
    let d = point(v, what)?;
    if d.length() < 1e-9 { Err(value_error(format!("{what} has no length"))) } else { Ok(d.normalize()) }
}
const WAYS: [(&str, DVec3); 6] = [
    ("top", DVec3::Z), ("bottom", DVec3::NEG_Z), ("front", DVec3::NEG_Y), ("back", DVec3::Y), ("left", DVec3::NEG_X), ("right", DVec3::X),
];
fn way(name: &str) -> Option<DVec3> {
    WAYS.iter().find(|w| w.0 == name).map(|w| w.1)
}

/// Data as a value.
pub fn value(v: &Json) -> Value {
    match v {
        Json::Null => Value::None,
        Json::Bool(b) => (*b).into(),
        Json::Number(n) => n.as_i64().map_or_else(|| n.as_f64().unwrap_or(f64::NAN).into(), Value::from),
        Json::String(s) => s.as_str().into(),
        Json::Array(a) => a.iter().map(value).collect::<Vec<_>>().into(),
        Json::Object(m) => {
            let mut d = Dict::default();
            for (k, v) in m {
                d.set(k.as_str().into(), value(v)).expect("a text is a key");
            }
            d.into()
        }
    }
}
/// A value as data: numbers to 1e-7, spots as their places, forms as their names.
pub fn json(v: &Value) -> Res<Json> {
    let six = |x: f64| json!(mk_base::np::py_round(x, 7));
    Ok(match v {
        Value::None => Json::Null,
        Value::Bool(b) => json!(b),
        Value::Int(i) => json!(i),
        Value::Float(x) => six(*x),
        Value::Str(s) => json!(***s),
        Value::Dict(d) => {
            let d = d.get();
            Json::Object(d.iter().map(|(k, v)| Ok((k.text(), json(v)?))).collect::<Res<Map<_, _>>>()?)
        }
        Value::Array(a) if a.rank() == 0 => json(&a.first())?,
        Value::Host(h) => match (h.of::<Spot>(), h.of::<Slot>()) {
            (Some(s), _) => s.now().at.to_array().iter().map(|x| six(*x)).collect(),
            (_, Some(f)) => json!(f.form().name),
            _ => return Err(type_error(format!("a {} cannot go in the card", h.kind))),
        },
        v => v.items().map_err(|_| type_error(format!("{} cannot go in the card", v.said())))?.iter().map(json).collect::<Res<Vec<_>>>()?.into(),
    })
}

impl Shape {
    /// A function of the file as a formula of these inputs.
    fn formula(&self, f: &Value, inputs: &[&str], widths: &[usize]) -> Res<Arc<Formula>> {
        formula::of(f, inputs, widths, &|name| self.colour(name).ok()).map(Arc::new)
    }
    fn rgb(&self, v: &Value, what: &str) -> Res<DVec4> {
        if let Some(name) = v.str() {
            let [r, g, b] = self.colour(name).map_err(|e| {
                let known = self.colors.resolved();
                value_error(format!("{what}: {e:#}")).nearest(name, known.keys().map(String::as_str))
            })?;
            return Ok(DVec4::new(r, g, b, 1.0));
        }
        let c = v.numbers(what)?;
        match c[..] {
            [r, g, b] => Ok(DVec4::new(r, g, b, 1.0)),
            [r, g, b, a] => Ok(DVec4::new(r, g, b, a)),
            _ => Err(value_error(format!("{what} is a colour: a palette name, \"#rrggbb\" or three numbers, not {}", v.said()))),
        }
    }
    fn ink(&self, v: &Value, what: &str) -> Res<Ink> {
        let colour = matches!(what, "base" | "emit");
        Ok(match v {
            Value::Func(_) => Ink::By(self.formula(v, &["p", "n", "uv", "t"], if colour { &[3] } else { &[1] })?),
            v if colour => Ink::Flat(self.rgb(v, what)?),
            v => Ink::Flat(DVec4::splat(v.need_number(what)?)),
        })
    }

    /// The two forms measured together, under names a message can use.
    fn both(&mut self, a: &Value, b: &Value) -> Res<(Look, String, String)> {
        let (a, b) = (slot(a, "a")?, slot(b, "b")?);
        let named = |s: &Slot, or: &str| {
            let f = s.form();
            let n = if f.name.is_empty() { s.hint.clone() } else { f.name.clone() };
            f.named(if n.is_empty() { or.to_owned() } else { n })
        };
        let (a, mut b) = (named(&a, "the first"), named(&b, "the second"));
        if a.name == b.name {
            b.name.push_str(" (the other)");
        }
        let (x, y) = (a.name.clone(), b.name.clone());
        // a form of parts is measured as one
        let one = |f: Form| Item { turn: glam::DMat3::from_quat(f.place.turn), at: f.place.at, ..Item::new(f.name.clone(), super::motion::own(&f)) };
        Ok((self.eyes.look(&[one(a), one(b)]), x, y))
    }

    fn measured(&mut self, call: &Call, v: String) {
        self.measured.push((call.at.source().split_whitespace().collect::<Vec<_>>().join(" "), v));
    }

    pub(super) fn word(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Value> {
        let a = Args::of(name, call)?;
        let hint = call.at.name.unwrap_or(name);
        let fine = Fine::default();
        // what is made anew
        let form = match name {
            "box" => forms::block(a.three("size")?, a.number("round", 0.0)?, a.point("at")?),
            "cylinder" => forms::cylinder(
                a.need("radius")?.need_number("radius")?, a.need("height")?.need_number("height")?, a.maybe("top")?, a.number("round", 0.0)?, a.point("at")?, fine,
            ),
            "ball" => forms::ball(a.three("radius")?, a.point("at")?, fine),
            "lathe" => forms::lathe(&a.outline("profile")?, Turned { wall: a.number("wall", 0.0)?, round: a.number("round", 0.0)?, fine }),
            "sweep" => {
                let path = a.path("path")?;
                let (both, scale) = match a.get("scale") {
                    Some(Value::Array(s)) if s.rank() == 2 => (a.outline("scale")?, Each::One(1.0)),
                    _ => (Vec::new(), a.each("scale", 1.0, path.len())?),
                };
                let scale = match (&both[..], &scale) {
                    ([], Each::One(x)) => Scale::One(*x),
                    ([], Each::Each(x)) => Scale::Each(x),
                    (b, _) => Scale::Both(b),
                };
                let twist = a.each("twist", 0.0, path.len())?;
                let up = a.get("up").map(|v| direction(v, "up")).transpose()?;
                let caps = a.flag("caps", true)?;
                forms::sweep(&path, &a.outline("section")?, Swept { scale, twist: twist.per(), up, closed: a.flag("closed", false)?, caps: [caps; 2] })
            }
            "tube" => {
                let path = a.path("path")?;
                a.need("radius")?;
                forms::tube(&path, a.each("radius", 0.0, path.len())?.per(), a.flag("closed", false)?, fine)
            }
            "loft" => {
                let rings = a.need("rings")?.items()?;
                let rings: Vec<Vec<DVec3>> = rings.iter().map(|r| Ok(r.rows::<3>("a ring of the loft")?.into_iter().map(DVec3::from).collect())).collect::<Res<_>>()?;
                if let Some((i, r)) = rings.iter().enumerate().find(|(_, r)| r.len() != rings[0].len()) {
                    return Err(value_error(format!("every ring of a loft has as many points: ring {i} has {}, ring 0 has {}", r.len(), rings[0].len())));
                }
                forms::skin(Rings::from(rings), [a.flag("caps", true)?; 2], a.whole("smooth", 2)?)
            }
            "panel" => forms::panel(
                &a.outline("outline")?, a.need("thick")?.need_number("thick")?, a.number("round", 0.0)?, a.number("back", 0.0)?, a.number("dome", 0.0)?,
            ),
            "extrude" => {
                let v = a.need("outlines")?;
                let one = v.rows::<2>("outlines").map(|r| vec![r]);
                let all = one.or_else(|_| v.items()?.iter().map(|o| o.rows::<2>("an outline")).collect::<Res<Vec<_>>>())?;
                let all: Vec<Vec<DVec2>> = all.into_iter().map(|o| o.into_iter().map(DVec2::from).collect()).collect();
                forms::extrude(&all, a.need("height")?.need_number("height")?)
            }
            "sheet" => forms::sheet(&grid(a.need("points")?)?, a.need("thick")?.need_number("thick")?),
            "mesh" => {
                let v = a.path("v")?;
                let mut faces = Faces::default();
                for f in a.need("f")?.items()? {
                    let f = f.numbers("a face")?;
                    if let Some(i) = f.iter().find(|i| **i < 0.0 || **i >= v.len() as f64) {
                        return Err(value_error(format!("a face uses point {i}, there are {}", v.len())));
                    }
                    faces.push(f.into_iter().map(|i| i as u32));
                }
                forms::mesh(v, faces, a.get("uv").map(|_| a.outline("uv")).transpose()?)
            }
            "field" => {
                let f = self.formula(a.need("f")?, &["p"], &[1])?;
                let run = Loop::new(&f);
                let at = |p: DVec3| run.at(&super::inputs(&f, p, DVec3::ZERO, 0.0))[0];
                forms::field(&at, a.point("lo")?.ok_or_else(|| type_error("lo is missing"))?, a.point("hi")?.ok_or_else(|| type_error("hi is missing"))?, a.maybe("cell")?)
            }
            _ => return self.of_forms(vm, name, call, &a, hint),
        };
        Ok(self.made(plain(form)?, hint))
    }

    /// Forms made of forms.
    fn of_forms(&mut self, vm: &mut Vm, name: &str, call: &Call, a: &Args, hint: &str) -> Res<Value> {
        // an error on the way must not leave a form taken away; the engine voids what the statement did
        let first = |me: &mut Shape| -> Res<Form> { Ok(me.taken(&slot(a.need("form")?, "form")?)) };
        let form = match name {
            "union" | "melt" | "group" => {
                let f = slots(&a.many()?, "forms")?;
                let f: Vec<Form> = f.iter().map(|s| self.named(s)).collect();
                match name {
                    "union" => forms::union(&f),
                    "melt" => forms::melt(&f, a.need("by")?.need_number("by")?, a.maybe("cell")?),
                    _ => Ok(Form::group(f)),
                }
            }
            "cut" => {
                let f = first(self)?;
                let cutters = slots(&a.many()?, "cutters")?;
                let c: Vec<Form> = cutters.iter().map(|s| self.named(s)).collect();
                forms::cut(&f, &c, None)
            }
            "intersect" => {
                let (p, q) = (slot(a.need("a")?, "a")?, slot(a.need("b")?, "b")?);
                let (p, q) = (self.named(&p), self.named(&q));
                forms::intersect(&p, &q)
            }
            "rounded" => {
                let r = a.need("radius")?.need_number("radius")?;
                forms::round(&first(self)?, r, a.number("angle", 30.0)?, a.whole("segments", 3)?)
            }
            "subdivide" => forms::subdivide(&first(self)?, a.whole("levels", 1)?),
            "shell" => {
                let open = a.get("open").map(|v| direction(v, "open")).transpose()?;
                forms::shell(&first(self)?, a.need("wall")?.need_number("wall")?, open)
            }
            "warp" => {
                let (f, w) = (first(self)?, a.need("f")?);
                let finest = a.maybe("finest")?;
                match self.formula(w, &["p"], &[3]) {
                    Ok(w) => {
                        let run = Loop::new(&w);
                        forms::warp(&f, finest, &mut |p| DVec3::from_slice(&run.at(&super::inputs(&w, p, DVec3::ZERO, 0.0))))
                    }
                    // what no formula can say runs as the file wrote it, a point at a time
                    Err(_) => {
                        let mut wrong = None;
                        let out = forms::warp(&f, finest, &mut |p| {
                            if wrong.is_some() {
                                return p;
                            }
                            let r = vm.call(self, w, &[three(p)]).and_then(|v| v.point::<3>("what f gives"));
                            r.map(DVec3::from).unwrap_or_else(|e| {
                                wrong = Some(e);
                                p
                            })
                        });
                        if let Some(e) = wrong {
                            return Err(e);
                        }
                        out
                    }
                }
            }
            "bend" => {
                let to = a.get("to").map_or(Ok(DVec3::Z), |v| direction(v, "to"))?;
                forms::bend(&first(self)?, a.need("angle")?.need_number("angle")?, to)
            }
            "twist" => forms::twist(&first(self)?, a.need("angle")?.need_number("angle")?),
            "scale" => {
                let (f, by) = (first(self)?, a.three("by")?);
                let about = a.point("about")?.map_or_else(|| plain(f.centre()), Ok)?;
                forms::scale(&f, by, about)
            }
            "array" => {
                let step = a.point("step")?.ok_or_else(|| type_error("step is missing"))?;
                Ok(forms::array(&first(self)?.named(""), count(a)?, step))
            }
            "around" => Ok(forms::around(&first(self)?.named(""), count(a)?, a.point("about")?.unwrap_or_default(), a.number("angle", 360.0)?)),
            "along" => {
                let path = a.path("path")?;
                forms::along(&first(self)?.named(""), &path, count(a)?, a.flag("closed", false)?, a.flag("follow", true)?)
            }
            "scatter" => {
                let f = several(a.need("forms")?, "forms")?;
                let f: Vec<Form> = f.iter().map(|s| self.named(s)).collect();
                let on = slot(a.need("on")?, "on")?.form();
                let pick = a.get("where").map(|w| self.formula(w, &["p", "n"], &[1])).transpose()?;
                let run = pick.as_ref().map(|w| Loop::new(w));
                let mut may = |p: DVec3, n: DVec3| run.as_ref().zip(pick.as_ref()).is_none_or(|(r, w)| r.at(&super::inputs(w, p, n, 0.0))[0] != 0.0);
                forms::scatter(&f, &on, count(a)?, a.number("spacing", 0.0)?, a.whole("seed", 0)? as u64, &mut may)
            }
            "copy" | "mirror" | "offset" => {
                let s = slot(a.need("form")?, "form")?;
                let f = self.taken(&s);
                // a copy leaves the first where it is
                let mine = self.deeds.get_mut(&self.now).expect("taken wrote it");
                let took = mine.iter_mut().rev().find(|d| matches!(d, Deed::Took(id) if *id == s.id)).expect("taken wrote it");
                *took = Deed::Copied(s.id);
                match name {
                    "copy" => Ok(f.moved(a.point("by")?.unwrap_or_default())),
                    "mirror" => Ok(forms::mirror(&f, a.axis("axis")?)),
                    _ => forms::offset(&f, a.need("d")?.need_number("d")?),
                }
            }
            _ => return self.relate(vm, name, call, a),
        };
        Ok(self.made(plain(form)?, hint))
    }
    /// A form for an operation that keeps its parts' names.
    fn named(&mut self, s: &Arc<Slot>) -> Form {
        let f = self.taken(s);
        if f.name.is_empty() { f.named(s.hint.clone()) } else { f }
    }

    /// What moves forms and measures them.
    fn relate(&mut self, vm: &mut Vm, name: &str, call: &Call, a: &Args) -> Res<Value> {
        // the form itself comes back: around(move(f, d), 4)
        let moved = |s: &Arc<Slot>, f: anyhow::Result<Form>| -> Res<Value> {
            s.set(plain(f)?);
            Ok(Handle::new("form", s.id, s.clone()).into())
        };
        let label = |s: &Slot| {
            let f = s.form();
            if f.name.is_empty() { f.named(s.hint.clone()) } else { f }
        };
        match name {
            "attach" => {
                let ends = a.need("ends")?;
                let (s, ends) = self.ends(ends)?;
                let to = a.need("to")?;
                let Some(at) = spot_of(to) else {
                    return Err(type_error(format!("to is a spot of another form (body.side(0), body.top), not {}", to.said())));
                };
                if at.of.id == s.id {
                    return Err(value_error("attach: a form cannot be attached to itself"));
                }
                let how = Attached { sink: a.maybe("sink")?, blend: a.number("blend", 0.0)?, turn: a.number("turn", 0.0)? };
                let f = forms::attach(&label(&s), &ends, &label(&at.of), &at.now(), how);
                moved(&s, f)
            }
            "rest" => {
                let s = change(a.need("form")?, "form")?;
                let on = a.get("on").map(|v| slot(v, "on")).transpose()?.map(|s| label(&s));
                moved(&s, forms::rest(&label(&s), on.as_ref(), a.number("sink", 0.0)?))
            }
            "touch" => {
                let s = change(a.need("form")?, "form")?;
                let other = label(&*slot(a.need("other")?, "other")?);
                moved(&s, forms::touch(&label(&s), &other, direction(a.need("dir")?, "dir")?, a.number("sink", 0.0)?))
            }
            "align" => {
                let s = change(a.need("form")?, "form")?;
                let other = label(&*slot(a.need("other")?, "other")?);
                a.need("axis")?;
                moved(&s, forms::align(&label(&s), &other, a.axis("axis")?, a.number("own", 0.5)?, a.number("other_at", 0.5)?, a.number("off", 0.0)?))
            }
            "between" => {
                let s = change(a.need("form")?, "form")?;
                let (p, q) = (point(a.need("p")?, "p")?, point(a.need("q")?, "q")?);
                moved(&s, forms::between(&label(&s), p, q, a.flag("stretch", false)?))
            }
            "inside" => {
                let s = change(a.need("form")?, "form")?;
                let other = label(&*slot(a.need("other")?, "other")?);
                moved(&s, forms::inside(&label(&s), &other, a.number("margin", 0.0)?))
            }
            "move" => {
                let (of, by) = (a.need("form")?, point(a.need("by")?, "by")?);
                let all = several(of, "form")?;
                changes(of)?;
                let all = all.iter().map(|s| moved(s, Ok(s.form().moved(by)))).collect::<Res<Vec<_>>>()?;
                Ok(if let Value::Host(_) = of { all.into_iter().next().expect("one form") } else { Value::from(all) })
            }
            "turn" => {
                let s = change(a.need("form")?, "form")?;
                let f = s.form();
                let about = a.point("about")?.map_or_else(|| plain(f.centre()), Ok)?;
                moved(&s, Ok(f.rotated(a.number("x", 0.0)?, a.number("y", 0.0)?, a.number("z", 0.0)?, about)))
            }
            "name" => {
                let s = slot(a.need("form")?, "form")?;
                self.did(Deed::Named(s.id, a.need("name")?.need_str("name")?.to_owned()));
                Ok(Value::None)
            }
            "hide" => {
                for s in slots(&a.many()?, "forms")? {
                    self.did(Deed::Took(s.id));
                }
                Ok(Value::None)
            }

            "gap" => {
                let (l, x, y) = self.both(a.need("a")?, a.need("b")?)?;
                let Gap { room, .. } = plain(l.gap(&x, &y))?;
                self.measured(call, length(room));
                Ok(room.into())
            }
            "touches" => {
                let (l, x, y) = self.both(a.need("a")?, a.need("b")?)?;
                let meet = plain(l.touches(&x, &y, a.number("within", 0.0002)?))?;
                if !meet {
                    let g = plain(l.gap(&x, &y))?;
                    self.measured(call, format!("{} apart", length(g.room)));
                }
                Ok(meet.into())
            }
            "within" => {
                let (l, x, y) = self.both(a.need("a")?, a.need("b")?)?;
                let spare = plain(l.inside(&x, &y))?;
                self.measured(call, length(spare));
                Ok((spare >= a.number("margin", 0.0)?).into())
            }
            "stands" => {
                let f = label(&*slot(a.need("form")?, "form")?);
                let n = f.name.clone();
                let l = self.eyes.look(&[Item { turn: glam::DMat3::from_quat(f.place.turn), at: f.place.at, ..Item::new(n.clone(), super::motion::own(&f)) }]);
                let s = plain(l.stands(Some(&n)))?;
                self.measured(call, s.says.clone());
                Ok(s.holds.into())
            }
            _ => self.look(vm, name, call, a),
        }
    }
    /// The form and the ends it is attached by.
    fn ends(&self, v: &Value) -> Res<(Arc<Slot>, Vec<Anchor>)> {
        let of = |v: &Value| match v {
            Value::Host(h) => h.data.clone().downcast::<Spot>().ok(),
            _ => None,
        };
        let spots = match v {
            Value::Host(h) if h.kind == "form" => {
                let s = change(v, "ends")?;
                let ends = plain(s.form().ends())?;
                return Ok((s, ends));
            }
            Value::Host(_) => of(v).map(|s| vec![s]),
            v => v.items()?.iter().map(of).collect(),
        };
        let spots = spots.filter(|s| !s.is_empty()).ok_or_else(|| type_error(format!("ends are spots of the form to attach (handle.ends), not {}", v.said())))?;
        let s = spots[0].of.clone();
        if spots.iter().any(|x| x.of.id != s.id) {
            return Err(value_error("attach: the ends are of different forms"));
        }
        // a spot was read off the form: its handle is what ties the statements, so the spots' handles carry the change
        for v in if let Value::Host(_) = v { vec![v.clone()] } else { v.items()? } {
            if let Value::Host(h) = &v {
                h.changes();
            }
        }
        let ends = spots.iter().map(|x| x.now()).collect();
        Ok((s, ends))
    }

    /// Looks, use points, checks, colours and outlines.
    fn look(&mut self, _vm: &mut Vm, name: &str, call: &Call, a: &Args) -> Res<Value> {
        Ok(match name {
            "paint" => {
                let of = several(a.need("what")?, "what")?;
                let mut inks: [Option<Ink>; INKS.len()] = Default::default();
                for (i, n) in INKS.iter().enumerate() {
                    inks[i] = a.get(n).map(|v| self.ink(v, n)).transpose()?;
                }
                let on = a.get("where").map(|w| self.formula(w, &["p", "n"], &[1])).transpose()?;
                self.paints += 1;
                let named = a.text("name")?.map(str::to_owned);
                let name = named.unwrap_or_else(|| {
                    let base = if of[0].hint.is_empty() { "paint".to_owned() } else { of[0].hint.clone() };
                    if on.is_some() { format!("{base}_{}", self.paints) } else { base }
                });
                self.did(Deed::Paint(Paint { number: self.paints, name, inks, on, of }));
                Value::None
            }
            "smooth" => {
                let of = several(a.need("form")?, "form")?.iter().map(|s| s.id).collect();
                self.did(Deed::Smooth(of, a.need("angle")?.need_number("angle")?));
                Value::None
            }
            "colour" => {
                let c = self.rgb(a.need("name")?, "name")?.truncate() * a.number("dark", 1.0)?;
                three(c)
            }
            "mix" => {
                let t = a.need("t")?.need_number("t")?;
                match (a.need("a")?, a.need("b")?) {
                    (x, y) if x.number().is_some() && y.number().is_some() => {
                        let (x, y) = (x.need_number("a")?, y.need_number("b")?);
                        (x + (y - x) * t).into()
                    }
                    (x, y) => three(self.rgb(x, "a")?.truncate().lerp(self.rgb(y, "b")?.truncate(), t)),
                }
            }
            "noise" => {
                let v = a.need("p")?;
                match v {
                    Value::Array(x) if x.rank() == 2 => {
                        let p = v.rows::<3>("p")?;
                        let out = p.iter().map(|p| formula::noise::noise(*p)).collect();
                        Array::floats(out, &[p.len()]).value()
                    }
                    v => formula::noise::noise(v.point::<3>("p")?).into(),
                }
            }

            "circle" => rows2(&forms::circle(a.need("radius")?.need_number("radius")?, a.whole("n", 48)?.max(3))),
            "oval" => rows2(&forms::oval(a.need("width")?.need_number("width")?, a.need("height")?.need_number("height")?)),
            "rect" => {
                let (w, h, r) = (a.need("width")?.need_number("width")?, a.need("height")?.need_number("height")?, a.number("round", 0.0)?);
                if !(0.0..=w.min(h) / 2.0).contains(&r) {
                    return Err(value_error(format!("round is at most half the shorter side: {}, not {r}", w.min(h) / 2.0)));
                }
                let (x, y) = (w / 2.0, h / 2.0);
                if r > 0.0 {
                    rows2(&mk_geo::rrect(w, h, r, 6))
                } else {
                    rows2(&[DVec2::new(x, -y), DVec2::new(x, y), DVec2::new(-x, y), DVec2::new(-x, -y)])
                }
            }
            "arc" => {
                let (p, q) = (point(a.need("a")?, "a")?, point(a.need("b")?, "b")?);
                let to = a.get("to").map(|v| direction(v, "to")).transpose()?;
                rows3(&plain(forms::arc(p, q, a.need("bulge")?.need_number("bulge")?, to, a.whole("n", 24)?.max(2)))?)
            }
            "fillet" => {
                let p = a.outline("points")?;
                let r = a.each("radius", 0.0, p.len())?;
                rows2(&mk_geo::fillet(&p, r.per(), 6, a.flag("closed", false)?))
            }

            "use" => {
                let kind = a.need("kind")?.need_str("kind")?.to_owned();
                self.use_point(kind, a)?;
                Value::None
            }
            "collider" => {
                let round = a.number("round", 0.002)?;
                for s in slots(&a.many()?, "forms")? {
                    self.did(Deed::Collider(s, round));
                }
                Value::None
            }
            "light" => {
                let kind = a.need("kind")?.need_str("kind")?;
                if !["point", "spot", "area", "sun"].contains(&kind) {
                    return Err(value_error(format!("a light is point, spot, area or sun, not {kind:?}")));
                }
                let at = point(a.need("at")?, "at")?;
                let to = match a.get("to") {
                    // a spot or a form is looked at, three numbers are looked at too
                    Some(v) => (point(v, "to")? - at).normalize_or(DVec3::NEG_Z),
                    None => spot_of(a.need("at")?).map_or(DVec3::NEG_Z, |s| s.now().out),
                };
                let colour = a.get("colour").map_or(Ok(DVec4::ONE), |v| self.rgb(v, "colour"))?.truncate();
                let name = a.text("name")?.unwrap_or(call.at.name.unwrap_or("light")).to_owned();
                self.did(Deed::Lamp(Lamp {
                    name, kind: kind.into(), at, to, energy: a.number("energy", 10.0)?, colour, size: a.number("size", 0.05)?, angle: a.number("angle", 45.0)?,
                }));
                Value::None
            }
            "card" => {
                let m = a.rest().map(|(k, v)| Ok((k.to_owned(), json(v)?))).collect::<Res<_>>()?;
                self.did(Deed::Card(m));
                Value::None
            }
            "check" => {
                let holds = a.need("holds")?.truthy()?;
                let mut says = a.text("says")?.unwrap_or("").to_owned();
                if says.is_empty() || !holds {
                    let src = call.at.source().split_whitespace().collect::<Vec<_>>().join(" ");
                    let src = src.strip_prefix("check(").and_then(|s| s.strip_suffix(')')).unwrap_or(&src);
                    says = if says.is_empty() { src.to_owned() } else { format!("{says} ({src})") };
                }
                if !holds {
                    let m: Vec<String> = self.measured.iter().map(|(s, v)| format!("{s} = {v}")).collect();
                    if !m.is_empty() {
                        says = format!("{says}: {}", m.join(", "));
                    }
                }
                self.did(Deed::Check(Check { holds, says }));
                Value::None
            }
            n => return Err(error("NameError", format!("{n} is not written yet"))),
        })
    }

    /// An entry of the card's `use`: the fields each kind has of its own, the caller's names over them.
    fn use_point(&mut self, kind: String, a: &Args) -> Res<()> {
        const KINDS: [&str; 8] = ["sit", "feet", "grip", "rest", "look", "surface", "anchor", "wear"];
        if !KINDS.contains(&&*kind) {
            return Err(value_error(format!("no use point is called {kind:?}; there are {}", KINDS.join(", "))).nearest(&kind, KINDS));
        }
        let v = a.need("at")?;
        let (at, spot) = (point(v, "at")?, spot_of(v).map(Spot::now));
        let out = a.get("facing").map(|v| direction(v, "facing")).transpose()?.or(spot.map(|s| s.out));
        let up = a.get("up").map(|v| direction(v, "up")).transpose()?.or(spot.map(|s| s.up));
        let three = |p: DVec3| -> Json { p.to_array().map(|x| mk_base::np::py_round(x, 6)).to_vec().into() };
        let mut e = Map::new();
        let mut put = |k: &str, v: Option<DVec3>| {
            if let Some(v) = v {
                e.insert(k.into(), three(v));
            }
        };
        match &*kind {
            "sit" => {
                put("hip", Some(at));
                put("facing", out);
            }
            "grip" => {
                put("center", Some(at));
                put("axis", up);
                put("facing", out);
            }
            "surface" | "rest" => {
                put("center", Some(at));
                put("normal", out);
                put("up", up);
            }
            "wear" => put("at", Some(at)),
            "look" => put("point", Some(at)),
            _ => {
                put("point", Some(at));
                put("dir", out);
            }
        }
        if kind == "grip" {
            e.insert("type".into(), json!("hold"));
        }
        let name = a.text("name")?.unwrap_or(&kind);
        e.insert("name".into(), json!(name));
        for (k, v) in a.rest() {
            e.insert(k.into(), json(v)?);
        }
        self.did(Deed::Use(kind, e.into()));
        Ok(())
    }

    // -------------------------------------------------------------------------------------------- what forms and spots answer
    pub(super) fn attribute(&mut self, of: &Handle, name: &str) -> Res<Option<Value>> {
        if let Some(s) = of.of::<Spot>() {
            let s = s.now();
            return Ok(Some(match name {
                "at" => three(s.at),
                "out" => three(s.out),
                "up" => three(s.up),
                "size" => s.size.into(),
                _ => return Ok(None),
            }));
        }
        let Ok(s) = of.data.clone().downcast::<Slot>() else { return Ok(None) };
        let f = s.form();
        Ok(Some(match name {
            "ends" => Value::tuple(plain(f.ends())?.into_iter().map(|e| self.spot(&s, e)).collect()),
            "middle" => self.spot(&s, plain(f.middle())?),
            "out" => three(plain(f.out())?),
            "size" => three(plain(f.size())?),
            "centre" | "center" => three(plain(f.centre())?),
            "lo" => three(plain(f.bounds())?.0),
            "hi" => three(plain(f.bounds())?.1),
            "volume" => f.poly().volume().into(),
            "points" => rows3(&f.poly().v),
            "faces" => {
                let p = f.poly();
                p.faces.iter().map(|c| Value::tuple(c.iter().map(|i| Value::Int(*i as i64)).collect())).collect::<Vec<_>>().into()
            }
            "parts" => {
                let parts: Vec<Form> = f.parts.iter().filter_map(|p| f.part(&p.name)).collect();
                parts.into_iter().map(|p| self.shown_part(&s, p)).collect::<Vec<_>>().into()
            }
            "name" => if f.name.is_empty() { s.hint.as_str() } else { &f.name }.into(),
            n => match way(n) {
                Some(DVec3::Z) => self.spot(&s, plain(f.top())?),
                Some(DVec3::NEG_Z) => self.spot(&s, plain(f.bottom())?),
                Some(d) => self.spot(&s, plain(f.face(d))?),
                None => return Ok(None),
            },
        }))
    }
    /// A part read off a form: to measure and to attach to, not one more form of the thing.
    fn shown_part(&mut self, of: &Slot, part: Form) -> Value {
        let hint = format!("{}/{}", of.hint, part.name);
        let v = self.made(part, &hint);
        if let Value::Host(h) = &v {
            self.did(Deed::Took(h.id));
        }
        v
    }

    pub(super) fn answer(&mut self, of: &Handle, name: &str, call: &Call) -> Res<Option<Value>> {
        let Ok(s) = of.data.clone().downcast::<Slot>() else { return Ok(None) };
        let f = s.form();
        Ok(Some(match name {
            "side" => {
                call.only(&["degrees", "height"])?;
                let h = call.get(1, "height").filter(|v| !v.is_none()).map(|v| v.need_number("height")).transpose()?;
                self.spot(&s, plain(f.side(call.number(0, "degrees", 0.0)?, h))?)
            }
            "face" => {
                call.only(&["direction"])?;
                self.spot(&s, plain(f.face(direction(call.need(0, "direction")?, "direction")?))?)
            }
            "nearest" => {
                call.only(&["point"])?;
                self.spot(&s, plain(f.nearest(point(call.need(0, "point")?, "point")?))?)
            }
            "distance" => {
                call.only(&["point"])?;
                f.distance(point(call.need(0, "point")?, "point")?).into()
            }
            "part" => {
                call.only(&["name"])?;
                let n = call.need(0, "name")?.need_str("name")?;
                let p = f.part(n).ok_or_else(|| {
                    value_error(format!("{} has no part {n:?}", f.label())).nearest(n, f.parts.iter().map(|p| p.name.as_str()))
                })?;
                self.shown_part(&s, p)
            }
            _ => return Ok(None),
        }))
    }
}

pub(super) fn members(of: &Handle) -> Vec<&'static str> {
    if of.kind == "spot" {
        return vec!["at", "out", "up", "size"];
    }
    let mut v = vec![
        "ends", "middle", "out", "size", "centre", "lo", "hi", "volume", "points", "faces", "parts", "name", "side", "face", "nearest", "distance", "part",
    ];
    v.extend(WAYS.iter().map(|w| w.0));
    v
}

fn count(a: &Args) -> Res<usize> {
    a.need("n")?;
    a.whole("n", 0)
}

/// Rows and columns of points.
fn grid(v: &Value) -> Res<Rings> {
    let g = Array::of(v)?;
    match *g.shape() {
        [r, c, 3] if r > 1 && c > 1 => {
            let p = g.to_floats();
            Ok(Rings { p: p.as_chunks::<3>().0.iter().map(|p| DVec3::from(*p)).collect(), m: c })
        }
        ref s => Err(value_error(format!("points are rows x columns x 3 numbers, not {}", s.iter().map(usize::to_string).collect::<Vec<_>>().join(" x ")))),
    }
}
