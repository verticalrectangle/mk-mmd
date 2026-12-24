//! `[[insert]] shape = "quad"`: another shot seen in perspective through an opening of the host shot's scene (a doorway,
//! a toy theatre, a picture frame), and the dive of the host's camera into it. Grade A.

use super::insert::{Host, Insert, needs, window};
use super::spec::*;
use anyhow::{Result, anyhow, bail};
use glam::DVec3;
use mk_base::palette::Palette;
use mk_base::pyjson::{Repr, float};
use mk_base::quad::{Frame, frame_of, layout, needs_wide, wide_name, world_corners};
use mk_base::table::{self, Table};
use mk_base::tween::{self, Ease};
use serde::Serialize;
use toml::Value;

const MOVES: [&str; 2] = ["cut", "dive"];
/// Millimetres of a camera's film.
const SENSOR: f64 = 36.0;

#[derive(Clone, Debug, Serialize)]
pub struct Quad {
    pub shot: String,
    /// Top left, top right, bottom right, bottom left as its viewer sees it: world points, and as they were asked for.
    pub corners: [[f64; 3]; 4],
    pub anchors: Vec<serde_json::Value>,
    /// Objects of the host in front of the opening.
    pub front: Vec<String>,
    /// The share of the opening's height its top hides.
    pub inset: f64,
    pub shadow: Option<Shadow>,
    #[serde(rename = "in")]
    pub enter: &'static str,
    #[serde(rename = "out")]
    pub leave: &'static str,
    pub dive: Dive,
    /// Whether it shows the shot's widened view, a plate shot of its own.
    pub wide: bool,
    /// The dive's frames, at the window's end or its start.
    pub n_dive: i64,
}

/// The hairline of shadow inside the opening's top and left: px at 1080 on the short side, darkness at the edge.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Shadow {
    pub width: f64,
    pub dark: f64,
    pub color: Rgb,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Dive {
    pub dur: f64,
    #[serde(serialize_with = "ease_word")]
    pub ease: Ease,
}

/// An opening on a frame, as mkr-post draws it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Opening {
    /// Pixel (x, y, 1) to the opening's (u, v, 1), row by row, up to scale.
    pub h: [f64; 9],
    /// The four edges as lines (a, b, c), positive inside.
    pub edges: [[f64; 3]; 4],
    pub centre: [f64; 2],
    pub half: [f64; 2],
    pub s: f64,
    /// The shadow's width in px and its darkness there.
    pub shadow: [f64; 2],
    pub color: Rgb,
}

impl Quad {
    pub(crate) fn read(t: &Table, pal: &Palette, data: &toml::Table) -> Result<(f64, f64, Quad)> {
        let what = t.what().to_owned();
        t.only_sorted(&["from", "to", "shot", "shape", "corners", "front", "shadow", "out", "in", "dive", "inset"])?;
        needs(t, &["from", "to", "shot", "corners"])?;
        let (from, to) = window(t)?;
        let c = t.need("corners")?;
        let Some(given) = c.as_array().filter(|a| a.len() == 4) else {
            return Err(t.fail(format_args!(
                "corners = {}: expected four points (top left, top right, bottom right, bottom left)",
                c.repr()
            )));
        };
        let front = match t.get("front") {
            None => Some(Vec::new()),
            Some(Value::String(s)) => Some(vec![s.clone()]),
            Some(v) => v.as_array().and_then(|a| a.iter().map(|p| p.as_str().map(str::to_owned)).collect::<Option<Vec<_>>>()),
        };
        let front = front.filter(|f| f.iter().all(|p| !p.is_empty())).ok_or_else(|| {
            t.fail(format_args!("front = {}: expected object patterns", t.get("front").repr()))
        })?;
        let inset = t.f64("inset", 0.0)?;
        if !(0.0..0.5).contains(&inset) {
            return Err(t.fail(format_args!("inset = {}: a share of the opening's height in [0, 0.5)", float(inset))));
        }
        let none = toml::Table::new();
        let shadow = match t.get("shadow") {
            Some(Value::Boolean(false)) => None,
            v => {
                let tab = match v {
                    None => &none,
                    Some(Value::Table(tab)) => tab,
                    Some(v) => return Err(t.fail(format_args!("shadow = {}: expected {{width, dark, color}} or false", v.repr()))),
                };
                let s = Table::new(tab, format!("{what}: shadow"));
                s.only_sorted(&["width", "dark", "color"])?;
                let (width, dark) = (s.f64("width", 3.0)?, s.f64("dark", 0.35)?);
                if width <= 0.0 || !(0.0..=1.0).contains(&dark) {
                    return Err(t.fail("shadow: width must be positive and dark in 0..1"));
                }
                Some(Shadow { width, dark, color: rgb_or(&s, "color", "text", pal, format_args!("{what}: shadow.color"))? })
            }
        };
        let enter = word(t, "in", "cut", &MOVES, "")?;
        let leave = word(t, "out", "cut", &MOVES, "")?;
        if enter == "dive" && leave == "dive" {
            return Err(t.fail("in = 'dive' and out = 'dive' together: one window dives one way"));
        }
        let tab = match t.get("dive") {
            None => &none,
            Some(Value::Table(tab)) => tab,
            Some(v) => return Err(t.fail(format_args!("dive = {}: expected {{dur, ease}}", v.repr()))),
        };
        let d = Table::new(tab, format!("{what}: dive"));
        d.only_sorted(&["dur", "ease"])?;
        let dives = enter == "dive" || leave == "dive";
        if !tab.is_empty() && !dives {
            return Err(t.fail("`dive` without in = 'dive' or out = 'dive'"));
        }
        let how = if enter == "dive" { "out" } else { "in" };
        let ease = ease(d.get("ease"), how, |got| {
            t.fail(format_args!("dive.ease = {got}, expected one of {}", one_of(&tween::EASES)))
        })?;
        let dive = Dive { dur: d.f64("dur", to - from)?, ease };
        if dive.dur <= 0.0 {
            return Err(t.fail("dive.dur must be positive"));
        }
        let anchors = given.iter().map(corner).collect();
        let points = world_corners(given, data, &format!("{what}: corners"))?;
        let corners = std::array::from_fn(|i| points[i].to_array());
        let shot = super::transition::plain(t.need("shot")?);
        let quad = Quad { shot, corners, anchors, front, inset, shadow, enter, leave, dive, wide: false, n_dive: 0 };
        Ok((from, to, quad))
    }

    pub(crate) fn place(
        &mut self,
        what: &str,
        h: &Host,
        host_from: i64,
        spec: &toml::Table,
        data: &toml::Table,
    ) -> Result<()> {
        self.flat(what)?;
        let sizes = super::sizes(data);
        let sizes = if sizes.is_empty() { vec![[1920.0, 1080.0]] } else { sizes };
        self.wide = needs_wide(self.points(), self.inset, sizes.into_iter(), &Table::new(spec, what), data)?;
        if self.wide {
            let shots = entries(data, "shot");
            let of = |name: &str| shots.iter().filter_map(|s| s.as_table()).find(|s| s.get("name").and_then(Value::as_str) == Some(name));
            if let (Some(sp), None) = (of(&self.shot), of(&wide_name(&self.shot))) {
                let why = if sp.get("fisheye").is_some_and(table::truthy) {
                    "it is a fisheye"
                } else {
                    "its framing is solved by moving the camera"
                };
                bail!(
                    "{what}: shot {} cannot be widened to the opening ({why}): give the quad a shot whose lens can be widened",
                    self.shot.repr()
                );
            }
        }
        if self.enter != "dive" && self.leave != "dive" {
            return Ok(());
        }
        let n = frames(self.dive.dur, h.fps);
        if n < 2 || n > h.f1 - h.f0 {
            bail!(
                "{what}: dive.dur = {} s is {n} frames: at least 2 and no more than the window's {}",
                float(self.dive.dur),
                h.f1 - h.f0
            );
        }
        if self.leave == "dive" {
            h.lands_on(&self.shot, what, "dive", "ends on")?;
        } else if h.f0 != host_from {
            bail!("{what}: in = 'dive' pulls back from the cut: `from` must be the host shot's own start");
        }
        self.n_dive = n;
        Ok(())
    }

    /// That the corners make a flat, convex opening, wound as its viewer sees it.
    fn flat(&self, what: &str) -> Result<()> {
        let c = self.points();
        let fr = frame_of(c)?;
        if fr.width <= 1e-4 || fr.height <= 1e-4 {
            bail!("{what}: corners: the quad has no area");
        }
        let off = c.iter().map(|p| (*p - fr.centre).dot(fr.normal).abs()).fold(0.0, f64::max);
        if off > 0.01 * fr.width.max(fr.height) {
            bail!("{what}: corners: not flat ({off:.4} m off the quad's plane)");
        }
        for i in 0..4 {
            let (a, b, d) = (c[i], c[(i + 1) % 4], c[(i + 2) % 4]);
            if (b - a).cross(d - b).dot(fr.normal) >= 0.0 {
                bail!(
                    "{what}: corners: expected a convex quad in the order top left, top right, bottom right, bottom left as \
                     its viewer sees it"
                );
            }
        }
        Ok(())
    }

    pub fn points(&self) -> [DVec3; 4] {
        self.corners.map(DVec3::from_array)
    }

    /// The frames on which the host's camera dives.
    pub fn dive_frames(&self, ins: &Insert) -> std::ops::Range<i64> {
        match (self.n_dive, self.leave) {
            (0, _) => 0..0,
            (n, "dive") => ins.f1 - n..ins.f1,
            (n, _) => ins.f0..ins.f0 + n,
        }
    }

    /// How far into the opening the camera is on a frame: 0 on the host's own path, 1 where the shot is the whole frame.
    pub fn dive_weight(&self, ins: &Insert, frame: i64) -> f64 {
        let fs = self.dive_frames(ins);
        if !fs.contains(&frame) {
            return 0.0;
        }
        let (n, i) = ((fs.end - fs.start) as f64, (frame - fs.start) as f64);
        if self.leave == "dive" {
            self.dive.ease.at((i + 1.0) / n)
        } else {
            1.0 - self.dive.ease.at(1.0 - (n - i) / n)
        }
    }

    /// Where a camera stands, what it looks at and its roll in degrees when the opening is its whole frame.
    pub fn fill_pose(&self, size: [f64; 2], lens: f64) -> Result<(DVec3, DVec3, f64)> {
        let fr = frame_of(self.points())?;
        let lay = layout(self.points(), self.inset, size)?;
        let ([cu, cv], hv) = (lay.c, lay.h[1]);
        let [tl, tr, br, bl] = self.points();
        let (top, bottom) = (tl + (tr - tl) * cu, bl + (br - bl) * cu);
        let centre = top + (bottom - top) * cv;
        let long = SENSOR / 2.0 / lens;
        let half = if size[0] >= size[1] { long * size[1] / size[0] } else { long };
        let d = hv * fr.height / half;
        Ok((centre + fr.normal * d, centre, roll_to(&fr)?))
    }

    /// The opening on a frame from its corners in the host's picture (px, index coordinates, and depth).
    pub fn opening(&self, index: usize, frame: i64, seen: [[f64; 3]; 4], size: [f64; 2]) -> Result<Opening> {
        if seen.iter().any(|p| p[2] <= 0.0) {
            bail!("insert {index} (quad): a corner of the opening is behind the host's camera on frame {frame}");
        }
        let q = seen.map(|p| [p[0] + 0.5, p[1] + 0.5]);
        let lay = layout(self.points(), self.inset, size)?;
        let side = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]).hypot(b[1] - a[1]);
        let tall = 0.5 * (side(q[0], q[3]) + side(q[1], q[2])) / size[1];
        // the shadow fades as the opening fills the frame
        let fade = 1.0 - Ease::InOut.at((tall * 2.0 * lay.h[1] - 0.55) / (0.9 - 0.55));
        let sh = self.shadow;
        Ok(Opening {
            h: homography(q)?,
            edges: edges(q),
            centre: lay.c,
            half: lay.h,
            s: lay.s,
            shadow: sh.map_or([0.0, 0.0], |s| [s.width * size[0].min(size[1]) / 1080.0, s.dark * fade]),
            color: sh.map_or([0.0; 3], |s| s.color),
        })
    }
}

fn corner(v: &Value) -> serde_json::Value {
    let floats = |v: &Value| {
        v.as_array().map(|a| a.iter().filter_map(|x| table::number(x, "").ok()).collect::<Vec<f64>>()).unwrap_or_default()
    };
    match v.as_table() {
        Some(t) => serde_json::json!({
            "prop": t.get("prop").and_then(Value::as_str),
            "point": t.get("point").map(floats),
        }),
        None => floats(v).into(),
    }
}

/// The roll that stands the opening upright, degrees.
fn roll_to(fr: &Frame) -> Result<f64> {
    let (z, n) = (DVec3::Z, fr.normal);
    let mut up = z - n * z.dot(n);
    if up.length() < 1e-6 {
        up = DVec3::Y - n * n.y;
    }
    let up = unit(up)?;
    Ok(up.cross(fr.up).dot(n).atan2(up.dot(fr.up)).to_degrees())
}

fn unit(a: DVec3) -> Result<DVec3> {
    let n = a.dot(a).sqrt();
    if n < 1e-12 { Err(anyhow!("corners: the quad has no area or crosses itself")) } else { Ok(a * (1.0 / n)) }
}

fn slerp(a: DVec3, b: DVec3, u: f64) -> Result<DVec3> {
    let th = a.dot(b).clamp(-1.0, 1.0).acos();
    if th < 1e-6 {
        return unit(a * (1.0 - u) + b * u);
    }
    let s = th.sin();
    Ok(a * (((1.0 - u) * th).sin() / s) + b * ((u * th).sin() / s))
}

/// A camera's path over some frames: where it stands, what it looks at, its lens (mm) and its roll (degrees).
pub struct Path<'a> {
    pub frames: &'a [i64],
    pub pos: &'a mut [DVec3],
    pub aim: &'a mut [DVec3],
    pub lens: &'a [f64],
    pub roll: &'a mut [f64],
}

/// Bends `shot`'s camera path into the openings it dives through.
pub fn dive(inserts: &[Insert], shot: &str, size: [f64; 2], path: &mut Path) -> Result<()> {
    for ins in inserts.iter().filter(|i| i.host == shot) {
        let super::Shape::Quad(q) = &ins.shape else { continue };
        for (i, f) in path.frames.iter().enumerate() {
            let w = q.dive_weight(ins, *f);
            if w <= 0.0 {
                continue;
            }
            let (p1, a1, r1) = q.fill_pose(size, path.lens[i])?;
            let (v0, v1) = (path.pos[i] - a1, p1 - a1);
            let (l0, l1) = (v0.dot(v0).sqrt(), v1.dot(v1).sqrt());
            if l0 < 1e-6 {
                bail!("insert {}: the host's camera stands in the opening's centre on frame {f}", ins.index);
            }
            let far = tween::pow(l0, 1.0 - w) * tween::pow(l1, w);
            path.pos[i] = a1 + slerp(unit(v0)?, unit(v1)?, w)? * far;
            path.aim[i] = path.aim[i] * (1.0 - w) + a1 * w;
            path.roll[i] = path.roll[i] * (1.0 - w) + r1 * w;
        }
    }
    Ok(())
}

/// What takes pixels to the opening's own coordinates, its largest number 1.
fn homography([[x0, y0], [x1, y1], [x2, y2], [x3, y3]]: [[f64; 2]; 4]) -> Result<[f64; 9]> {
    let (dx1, dx2, dx3) = (x1 - x2, x3 - x2, x0 - x1 + x2 - x3);
    let (dy1, dy2, dy3) = (y1 - y2, y3 - y2, y0 - y1 + y2 - y3);
    let den = dx1 * dy2 - dx2 * dy1;
    if den.abs() < 1e-12 {
        bail!("the opening is seen edge on");
    }
    let g = (dx3 * dy2 - dx2 * dy3) / den;
    let h = (dx1 * dy3 - dx3 * dy1) / den;
    let (a, b, c) = (x1 - x0 + g * x1, x3 - x0 + h * x3, x0);
    let (d, e, f) = (y1 - y0 + g * y1, y3 - y0 + h * y3, y0);
    let i = 1.0;
    let (ca, cb, cc) = (e * i - f * h, -(d * i - f * g), d * h - e * g);
    let det = a * ca + b * cb + c * cc;
    if det.abs() < 1e-18 {
        bail!("the opening's projection is degenerate");
    }
    let inv = [
        ca / det,
        -(b * i - c * h) / det,
        (b * f - c * e) / det,
        cb / det,
        (a * i - c * g) / det,
        -(a * f - c * d) / det,
        cc / det,
        -(a * h - b * g) / det,
        (a * e - b * d) / det,
    ];
    let k = inv.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
    Ok(inv.map(|x| x / k))
}

fn edges(q: [[f64; 2]; 4]) -> [[f64; 3]; 4] {
    let area: f64 = (0..4).map(|k| q[k][0] * q[(k + 1) % 4][1] - q[(k + 1) % 4][0] * q[k][1]).sum();
    let sign = if area > 0.0 { 1.0 } else { -1.0 };
    std::array::from_fn(|k| {
        let ([xa, ya], [xb, yb]) = (q[k], q[(k + 1) % 4]);
        let (nx, ny) = (-(yb - ya), xb - xa);
        let ln = nx.hypot(ny);
        let (nx, ny) = (sign * nx / ln, sign * ny / ln);
        [nx, ny, -(nx * xa + ny * ya)]
    })
}
