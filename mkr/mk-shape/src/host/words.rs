//! Every function a shape file has beside the language's own, in one table: its name, what it takes and what it does. The
//! table checks the calls' arguments and is what `mk shape --words` and the agents' server print.

use std::collections::HashMap;
use std::sync::LazyLock;

use glam::{DVec2, DVec3};

use super::{Slot, Spot};
use crate::lang::{Array, Call, Res, Value, type_error, value_error};

pub struct Word {
    pub name: &'static str,
    /// Its arguments as a file writes them. `*forms`: any number, lists too. `**`: names of the caller's own.
    pub takes: &'static str,
    pub does: &'static str,
}

const fn w(name: &'static str, takes: &'static str, does: &'static str) -> Word {
    Word { name, takes, does }
}

/// Headings and what is under them.
pub const WORDS: &[(&str, &[Word])] = &[
    ("Forms (metres, +z up, the front looks to -y; without `at` centred in x and y, standing on z = 0)", &[
        w("box", "size, round=0, at=None", "a box, size (x, y, z); round: radius of its edges; at: its middle"),
        w("cylinder", "radius, height, top=None, round=0, at=None", "upright; top: the radius up there when it is another (0: a cone)"),
        w("ball", "radius, at=None", "a ball, or an egg with three radii"),
        w("lathe", "profile, wall=0, round=0", "(radius, height) points from the bottom up, turned round z; wall: a vessel that thick, open at the top"),
        w("sweep", "path, section, scale=1, twist=0, up=None, closed=False, caps=True", "a closed (across, up) outline moved along a path; scale and twist (degrees): one, or one a point"),
        w("tube", "path, radius, closed=False", "round, along a path; radius: one, or one a point"),
        w("loft", "rings, smooth=2, caps=True", "a skin through rings of as many points each; smooth: times subdivided (0: as given)"),
        w("panel", "outline, thick, round=0, back=0, dome=0", "a plate of an (x, y) outline; round, back: radius of the upper and lower rim; dome: how much its face rises"),
        w("extrude", "outlines, height", "an (x, y) outline, or several (inner ones are holes), pulled up"),
        w("sheet", "points, thick", "a grid of points (rows x columns x 3) with a thickness"),
        w("mesh", "v, f, uv=None", "any mesh: points, faces as lists of point numbers, a (u, v) a corner"),
        w("field", "f, lo, hi, cell=None", "the form where f(p) < 0, between two corners"),
    ]),
    ("Outlines and paths (arrays of points)", &[
        w("circle", "radius, n=48", "(x, y) points"),
        w("oval", "width, height", "(x, y) points"),
        w("rect", "width, height, round=0", "(x, y) points of a rectangle, its corners rounded"),
        w("arc", "a, b, bulge, to=None, n=24", "a path from a to b that bows out by `bulge`, towards `to`"),
        w("fillet", "points, radius, closed=False", "an outline of (x, y) points with its corners rounded"),
    ]),
    ("Forms of forms (a new form; what it is made from is no longer shown)", &[
        w("union", "*forms", "one closed surface"),
        w("melt", "*forms, by, cell=None", "one surface, the corners between them filled by a radius of `by`"),
        w("cut", "form, *cutters", "the cutters taken away"),
        w("intersect", "a, b", "what both share"),
        w("group", "*forms", "several forms that move as one; each keeps its name"),
        w("rounded", "form, radius, angle=30, segments=3", "edges sharper than `angle` degrees rounded (segments=1: bevelled)"),
        w("subdivide", "form, levels=1", "smooth, rounding everything not creased"),
        w("shell", "form, wall, open=None", "hollow, open towards a direction"),
        w("warp", "form, f, finest=None", "every point p moved to f(p); finest: edges are cut to that length first"),
        w("bend", "form, angle, to=(0, 0, 1)", "bent along its length by that many degrees, towards `to`"),
        w("twist", "form, angle", "twisted about z, degrees from its bottom to its top"),
        w("scale", "form, by, about=None", "larger by a factor, or one an axis"),
        w("array", "form, n, step", "n of it, each `step` on"),
        w("around", "form, n, about=(0, 0, 0), angle=360", "n of it round an upright axis"),
        w("along", "form, path, n, closed=False, follow=True", "n of it along a path"),
        w("scatter", "forms, on, n, spacing=0, seed=0, where=None", "n copies strewn over `on`; where(p, n): may one stand there"),
    ]),
    ("Copies (the first stays)", &[
        w("copy", "form, by=(0, 0, 0)", "the same once more, moved"),
        w("mirror", "form, axis=\"x\"", "its mirror image across x = 0 (or y, z)"),
        w("offset", "form, d", "a surface d further out: a layer over it"),
    ]),
    ("Placing (moves the form itself, and gives it back)", &[
        w("attach", "ends, to, sink=None, blend=0, turn=0", "`handle.ends` (or one end, or the form) brought to a spot of another: attach(handle.ends, body.side(0)); blend: a fillet of that radius"),
        w("rest", "form, on=None, sink=0", "set down on another form, or on the ground"),
        w("touch", "form, other, dir, sink=0", "moved along `dir` until they meet"),
        w("align", "form, other, axis, own=0.5, other_at=0.5, off=0", "along an axis: own 0 its low side, 1 its high side, against the other's"),
        w("between", "form, p, q, stretch=False", "from p to q, its length along z"),
        w("inside", "form, other, margin=0", "moved in, `margin` from the walls"),
        w("move", "form, by", "moved; also a list of forms"),
        w("turn", "form, x=0, y=0, z=0, about=None", "turned by degrees about x, then y, then z, round `about` (a spot, a point; None: its middle)"),
        w("name", "form, name", "the name reports, keys and pictures use, where no statement gives one"),
        w("hide", "*forms", "helpers: not part of the thing"),
    ]),
    ("Measuring", &[
        w("gap", "a, b", "metres between them, negative when one is in the other"),
        w("touches", "a, b, within=0.0002", "whether they meet"),
        w("stands", "form", "whether it stands on what is under it without tipping over (its middle over its foot)"),
        w("within", "a, b, margin=0", "whether all of a is inside b"),
    ]),
    ("Looks", &[
        w("paint", "what, base=None, rough=None, metal=None, coat=None, emit=None, glow=None, alpha=None, glass=None, sheen=None, bump=None, where=None, name=None", "a colour is a palette name (\"rose\"), \"#rrggbb\" or linear (r, g, b); any of them may be a function of the point (p in the form's own frame, n, uv, t); bump: height in metres; where(p, n): only those faces"),
        w("colour", "name, dark=1", "a palette colour as linear (r, g, b)"),
        w("mix", "a, b, t", "from a to b, colours by name too"),
        w("noise", "p", "smooth noise at a point, about -1 to 1"),
        w("smooth", "form, angle", "shaded smooth but for edges sharper than that (35)"),
    ]),
    ("What the thing is for", &[
        w("use", "kind, at, name=None, facing=None, up=None, **", "a use point: use(\"grip\", handle.middle, radius=0.006). Kinds: sit, feet, grip, rest, look, surface, anchor, wear"),
        w("collider", "*forms, round=0.002", "what hands, cloth and hair keep out of: a simple form, not shown"),
        w("light", "kind, at, to=None, energy=10, colour=(1, 1, 1), size=0.05, angle=45, name=None", "point, spot, area or sun; energy in watts"),
        w("card", "**", "any other entry of the thing's card: card(origin=\"wall_center\")"),
        w("check", "holds, says=\"\"", "what must be true; the report says whether it is"),
    ]),
    ("Points and pictures as numbers (the character maker's)", &[
        w("kdtree", "points", "a tree over points: t.query(p, k=1) gives distances and places, t.query_ball_point(p, r) the places within r"),
        w("edge_distance", "verts, faces, start", "the shortest way along a mesh's edges from some vertices to all, and whose each is"),
        w("picture", "of", "a grey or colour picture of an array, or a black one of (w, h): .resize((w, h), \"lanczos\"), .paste, .line, .ellipse, .pixels()"),
        w("bone_map", "bones", "{name: PMX name} -> {semantic name: name}"),
        w("bone_norm", "name", "a bone's name as two spellings of it agree"),
    ]),
];

static TAKES: LazyLock<HashMap<&str, Vec<&str>>> = LazyLock::new(|| {
    WORDS.iter().flat_map(|g| g.1).map(|w| {
        let (mut names, mut deep, mut from) = (Vec::new(), 0, 0);
        for (i, c) in w.takes.char_indices().chain([(w.takes.len(), ',')]) {
            match c {
                '(' => deep += 1,
                ')' => deep -= 1,
                ',' if deep == 0 => {
                    names.push(w.takes[from..i].split('=').next().unwrap_or("").trim());
                    from = i + 1;
                }
                _ => {}
            }
        }
        (w.name, names)
    }).collect()
});
pub static NAMES: LazyLock<Vec<&str>> = LazyLock::new(|| WORDS.iter().flat_map(|g| g.1).map(|w| w.name).collect());

/// The table as text.
pub fn text() -> String {
    let mut out = String::new();
    for (head, words) in WORDS {
        out += &format!("{head}\n");
        for w in *words {
            out += &format!("  {}({})  {}\n", w.name, w.takes, w.does);
        }
    }
    out + SPOTS
}
const SPOTS: &str = "Of a form
  .ends (a tuple) .middle .top .bottom .front .back .left .right  spots; .side(degrees, height=None) .face(direction) .nearest(point)
  .size .centre .lo .hi .volume  measures; .out: the way it bows; .points (n x 3) .faces .parts .part(name) .name
Of a spot
  .at .out .up  arrays of three; .size: half the width of what ends there. A spot does for a point wherever one is asked for.
t is the time in seconds: what is made from it moves. param(value, lo, hi, \"what it is\") is a number the outside may set.
";

/// A call's arguments by their names in [`WORDS`].
pub struct Args<'a> {
    call: &'a Call<'a>,
    names: &'static [&'static str],
    /// How many arguments the starred one took, and its place.
    star: Option<(usize, usize)>,
}

impl<'a> Args<'a> {
    pub fn of(word: &str, call: &'a Call<'a>) -> Res<Args<'a>> {
        let names = TAKES[word].as_slice();
        let star = names.iter().position(|n| n.starts_with('*') && !n.starts_with("**"));
        if names.last() != Some(&"**") {
            let named: Vec<&str> = names.iter().map(|n| n.trim_start_matches('*')).collect();
            match star {
                None => call.only(&named)?,
                // after the star everything goes by name
                Some(_) => {
                    if let Some((n, _)) = call.named.iter().find(|n| !named.contains(&&*n.0)) {
                        return Err(type_error(format!("no argument is called {n}; there are {}", named.join(", "))).nearest(n, named));
                    }
                }
            }
        }
        Ok(Args { call, names, star: star.map(|i| (i, call.args.len().saturating_sub(i))) })
    }

    pub fn get(&self, name: &str) -> Option<&'a Value> {
        let i = self.names.iter().position(|n| *n == name).unwrap_or(usize::MAX);
        let by_place = self.star.is_none_or(|s| i < s.0);
        let v = if by_place { self.call.args.get(i) } else { None };
        v.or_else(|| self.call.named.iter().find(|n| &*n.0 == name).map(|n| &n.1)).filter(|v| !v.is_none())
    }
    pub fn need(&self, name: &str) -> Res<&'a Value> {
        self.get(name).ok_or_else(|| type_error(format!("{name} is missing")))
    }
    /// What the starred argument took, lists and tuples opened.
    pub fn many(&self) -> Res<Vec<Value>> {
        fn open(v: &Value, out: &mut Vec<Value>) -> Res<()> {
            match v {
                Value::List(_) | Value::Tuple(_) => v.items()?.iter().try_for_each(|v| open(v, out)),
                v => {
                    out.push(v.clone());
                    Ok(())
                }
            }
        }
        let (at, n) = self.star.expect("a word with a star");
        let mut out = Vec::new();
        self.call.args[at.min(self.call.args.len())..][..n].iter().try_for_each(|v| open(v, &mut out))?;
        Ok(out)
    }
    /// The caller's own names, those of the word left out.
    pub fn rest(&self) -> impl Iterator<Item = (&'a str, &'a Value)> {
        self.call.named.iter().filter(|n| !self.names.contains(&&*n.0)).map(|n| (&*n.0, &n.1))
    }

    pub fn number(&self, name: &str, default: f64) -> Res<f64> {
        self.get(name).map_or(Ok(default), |v| v.need_number(name))
    }
    pub fn maybe(&self, name: &str) -> Res<Option<f64>> {
        self.get(name).map(|v| v.need_number(name)).transpose()
    }
    pub fn whole(&self, name: &str, default: usize) -> Res<usize> {
        let v = self.get(name).map_or(Ok(default as i64), |v| v.need_whole(name))?;
        usize::try_from(v).map_err(|_| value_error(format!("{name} must not be negative: {v}")))
    }
    pub fn flag(&self, name: &str, default: bool) -> Res<bool> {
        self.get(name).map_or(Ok(default), Value::truthy)
    }
    pub fn text(&self, name: &str) -> Res<Option<&'a str>> {
        self.get(name).map(|v| v.need_str(name)).transpose()
    }
    pub fn point(&self, name: &str) -> Res<Option<DVec3>> {
        self.get(name).map(|v| point(v, name)).transpose()
    }
    /// One factor for all axes, or three.
    pub fn three(&self, name: &str) -> Res<DVec3> {
        let v = self.need(name)?;
        v.number().map_or_else(|| point(v, name), |r| Ok(DVec3::splat(r)))
    }
    pub fn path(&self, name: &str) -> Res<Vec<DVec3>> {
        points(self.need(name)?, name)
    }
    pub fn outline(&self, name: &str) -> Res<Vec<DVec2>> {
        Ok(self.need(name)?.rows::<2>(name)?.into_iter().map(DVec2::from).collect())
    }
    /// One number, or one for each of n.
    pub fn each(&self, name: &str, default: f64, n: usize) -> Res<Each> {
        let Some(v) = self.get(name) else { return Ok(Each::One(default)) };
        if let Some(x) = v.number() {
            return Ok(Each::One(x));
        }
        let x = v.numbers(name)?;
        if x.len() != n {
            return Err(value_error(format!("{name}: {} numbers for {n} points", x.len())));
        }
        Ok(Each::Each(x))
    }
    /// `x`, `y`, `z` or its number.
    pub fn axis(&self, name: &str) -> Res<usize> {
        let Some(v) = self.get(name) else { return Ok(0) };
        let i = v.str().and_then(|s| ["x", "y", "z"].iter().position(|a| *a == s)).or_else(|| v.whole().and_then(|i| usize::try_from(i).ok()));
        i.filter(|i| *i < 3).ok_or_else(|| value_error(format!("{name} is \"x\", \"y\" or \"z\", not {}", v.short())))
    }
}

pub enum Each {
    One(f64),
    Each(Vec<f64>),
}
impl Each {
    pub fn per(&self) -> mk_geo::Per<'_> {
        match self {
            Each::One(x) => mk_geo::Per::One(*x),
            Each::Each(x) => mk_geo::Per::Each(x),
        }
    }
}

/// Three numbers, a spot, or the middle of a form.
pub fn point(v: &Value, what: &str) -> Res<DVec3> {
    if let Value::Host(h) = v {
        if let Some(s) = h.of::<Spot>() {
            return Ok(s.now().at);
        }
        if let Some(f) = h.of::<Slot>() {
            return super::plain(f.form().centre());
        }
    }
    Ok(v.point::<3>(what)?.into())
}

fn points(v: &Value, what: &str) -> Res<Vec<DVec3>> {
    match v {
        Value::List(_) | Value::Tuple(_) => v.items()?.iter().map(|p| point(p, what)).collect(),
        v => Ok(v.rows::<3>(what)?.into_iter().map(DVec3::from).collect()),
    }
}

pub fn three(p: DVec3) -> Value {
    Array::floats(p.to_array().to_vec(), &[3]).value()
}
pub fn rows3(p: &[DVec3]) -> Value {
    Array::floats(p.iter().flat_map(|p| p.to_array()).collect(), &[p.len(), 3]).value()
}
pub fn rows2(p: &[DVec2]) -> Value {
    Array::floats(p.iter().flat_map(|p| p.to_array()).collect(), &[p.len(), 2]).value()
}
