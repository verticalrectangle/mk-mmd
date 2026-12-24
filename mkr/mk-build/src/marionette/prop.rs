//! The prop (`library:marionette`): a control and its threads. Its geometry ([`cross_meshes`]), where each thread is tied
//! ([`layout`]) and its card ([`card`]).

use super::{PARTS, Part, Side};
use crate::maths::unit;
use anyhow::{Result, bail};
use glam::{DVec2, DVec3};
use mk_base::np;
use mk_base::pyjson::Repr;
use mk_geo::mesh::{Mesh, merge};
use mk_geo::shell::{self, Plane, Scale, SweepOpts, TubeOpts};
use serde_json::{Value, json};
use std::f64::consts::PI;

pub const CONTROLS: [&str; 2] = ["aeroplane", "stirrers"];
/// The main bar along y (front end, back end), at z = 0 of the cross's frame (m).
const MAIN: [f64; 2] = [-0.20, 0.28];
/// A slat's width and thickness (m).
const SLAT: [f64; 2] = [0.034, 0.014];
/// Half the head bar (the wings), across x at y = 0, on top of the main bar (m).
const HEAD_BAR: f64 = 0.16;
/// A dowel under the main bar's front.
const HAND_BAR: HandBar = HandBar { at: [0.0, -0.205, -0.034], half: 0.25, radius: 0.0085 };
/// Held in the other hand, in front of her and lower: wide, so the knee threads pass outside her face seen from the front.
const LEG_BAR: LegBar = LegBar { home: [0.0, -1.15, -0.5], half: 0.28 };
/// A screw eye's ring and wire radius (m).
const EYE: [f64; 2] = [0.0055, 0.0012];
/// How thick a thread is drawn (m), and in how many points.
pub const THREAD: (f64, usize) = (0.0015, 24);
/// The slots of the aeroplane's roles.
pub const ROLES: [(&str, &str); 3] = [("wood", "gold:base:0.45"), ("eye", "text:base:0.45"), ("thread", "text")];
/// Birch, paler than the aeroplane's stained wood.
pub const STIRRER_WOOD: &str = "gold:base:0.66";
pub const MATS: [&str; 3] = ["wood", "eye", "thread"];
/// The surface she lies on (a collider for the sim): across her, along her, thick; its top at 0 (m).
pub const REST: [f64; 3] = [1.6, 2.6, 0.04];

/// Two coffee stirrers crossed and tied with thread (the main one along her facing, the other across it in front: the hand
/// bar), the leg bar a third: flat birch sticks with round ends, the threads knotted round them, at the theatre's scale.
mod stirrer {
    pub const LENGTH: f64 = 1.0;
    pub const WIDTH: f64 = 0.032;
    pub const THICK: f64 = 0.008;
    pub const CROSS_AT: f64 = -0.30;
    pub const LEG: f64 = 1.0;
    pub const KNOT: f64 = 0.005;
    pub const WRAP: f64 = 0.0014;
}

/// A bar of the control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar {
    Cross,
    Hand,
    Leg,
}

impl Bar {
    pub fn name(self) -> &'static str {
        ["cross", "hand", "leg"][self as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandBar {
    /// its place on the cross
    pub at: [f64; 3],
    pub half: f64,
    pub radius: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LegBar {
    /// its home from the cross
    pub home: [f64; 3],
    pub half: f64,
}

/// Where a control's threads are tied, and its bars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layout {
    /// for each of [`PARTS`] its bar and the point in that bar's frame
    pub anchors: [(Bar, [f64; 3]); 6],
    pub hand_bar: HandBar,
    pub leg_bar: LegBar,
    /// the main bar's ends
    pub main: [f64; 2],
}

/// The layout of a control ([`CONTROLS`]).
pub fn layout(control: &str) -> Result<Layout> {
    let tied = |under: [f64; 3], back: f64, wrist: f64, knee: f64| {
        [
            (Bar::Cross, [0.0, 0.0, under[0]]),
            (Bar::Cross, [0.0, back, under[0]]),
            (Bar::Hand, [wrist, 0.0, under[1]]),
            (Bar::Hand, [-wrist, 0.0, under[1]]),
            (Bar::Leg, [knee, 0.0, under[2]]),
            (Bar::Leg, [-knee, 0.0, under[2]]),
        ]
    };
    match control {
        "aeroplane" => Ok(Layout {
            anchors: tied([-0.007 - EYE[0], -0.0085 - EYE[0], -0.007 - EYE[0]], 0.265, 0.235, 0.265),
            hand_bar: HAND_BAR,
            leg_bar: LEG_BAR,
            main: MAIN,
        }),
        "stirrers" => {
            use stirrer::*;
            let half = LENGTH / 2.0;
            Ok(Layout {
                anchors: tied([-THICK / 2.0 - KNOT; 3], half - 0.025, half - 0.03, LEG / 2.0 - 0.03),
                hand_bar: HandBar { at: [0.0, CROSS_AT, 0.95 * THICK], half, radius: THICK / 2.0 },
                leg_bar: LegBar { home: LEG_BAR.home, half: LEG / 2.0 },
                main: [-half, half],
            })
        }
        other => bail!("marionette: control = {}: one of {}", other.repr(), CONTROLS.repr()),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Axis {
    X,
    Y,
}

/// A wooden slat from `y0` to `y1` along y (or along x), `w` wide and `t` thick: its long edges rounded, its ends round in
/// plan (a stadium).
fn slat([y0, y1]: [f64; 2], w: f64, t: f64, axis: Axis) -> Mesh {
    let r = (w / 2.0).min((y1 - y0) / 2.0);
    let phi = &np::linspace(0.0, PI / 2.0, 7)[1..];
    let near = phi.iter().map(|p| (y0 + r * (1.0 - p.cos()), p.sin()));
    let far = phi.iter().rev().map(|p| (y1 - r * (1.0 - p.cos()), p.sin()));
    let (path, scale): (Vec<DVec3>, Vec<DVec2>) =
        near.chain(far).map(|(y, s)| (DVec3::new(0.0, y, 0.0), DVec2::new(s.max(0.15), 1.0))).unzip();
    let section = shell::rrect(w, t, (0.4 * t).min(0.005), 3);
    let m = shell::sweep(&path, &section, SweepOpts { scale: Scale::Both(&scale), up: DVec3::Z, ..Default::default() });
    if axis == Axis::X { m.rot(0.0, 0.0, -90.0) } else { m }
}

fn tube(path: &[DVec3], r: f64, sides: usize, closed: bool, mat: u16) -> Mesh {
    shell::tube(path, r, TubeOpts { sides, closed, mat, ..Default::default() })
}

/// A screw eye under the wood: its ring hanging at `p` (the thread's knot), the ring's plane across the bar's `axis`.
fn eye(p: [f64; 3], axis: Axis) -> Mesh {
    let p = DVec3::from(p);
    let plane = if axis == Axis::Y { Plane::Xz } else { Plane::Yz };
    let ring = tube(&shell::torus_path(EYE[0], 16, plane, p), EYE[1], 6, true, 1);
    let top = p + DVec3::Z * EYE[0];
    merge([ring, tube(&[top, DVec3::new(p.x, p.y, p.z + EYE[0] + 0.006)], EYE[1] * 1.3, 6, false, 1)])
}

/// Where a point goes round, `n` a turn.
fn round(n: usize) -> impl Iterator<Item = f64> {
    np::linspace_open(0.0, 2.0 * PI, n).into_iter()
}

/// A loop of thread round a stick: an ellipse of semi-axes `a` (across) and `b` (up) round `center`, square to the stick's
/// `axis`, wound of a thread `r` thick.
fn ring(center: DVec3, axis: Axis, a: f64, b: f64, r: f64) -> Mesh {
    let across = if axis == Axis::Y { DVec3::X } else { DVec3::Y };
    let pts: Vec<DVec3> =
        round(14).map(|phi| center + a * phi.cos() * across + b * phi.sin() * DVec3::Z).collect();
    tube(&pts, r, 5, true, 2)
}

/// A thread tied round a stirrer at `p` (the point it hangs from, under the stick): two turns round the stick and the knot
/// under it.
fn knot(p: [f64; 3], axis: Axis) -> Mesh {
    let (w, t, r) = (stirrer::WIDTH, stirrer::THICK, stirrer::WRAP);
    let along = 2.2 * r * if axis == Axis::Y { DVec3::Y } else { DVec3::X };
    let turn = |k: f64| {
        ring(DVec3::new(p[0], p[1], 0.0) + k * along, axis, w / 2.0 + r, t / 2.0 + r, r)
    };
    let under = [DVec3::new(p[0], p[1], -t / 2.0 - r), DVec3::new(p[0], p[1], p[2] + r)];
    merge([turn(-0.5), turn(0.5), tube(&under, 1.8 * r, 6, false, 2)])
}

/// The thread that ties the two stirrers where they cross: two loops round both sticks, along the diagonals.
fn lashing(center: DVec3) -> Mesh {
    let (w, t, r) = (stirrer::WIDTH, stirrer::THICK, stirrer::WRAP);
    merge([1.0, -1.0].map(|y| {
        let d = unit(DVec3::new(1.0, y, 0.0));
        let pts: Vec<DVec3> = round(16)
            .map(|phi| center + 0.78 * w * phi.cos() * d + (1.05 * t + r) * phi.sin() * DVec3::Z)
            .collect();
        tube(&pts, r, 5, true, 2)
    }))
}

/// The bars' meshes, material indices of [`MATS`] (0 wood, 1 the eyes' metal, 2 thread).
pub struct Meshes {
    /// the main bar, the head bar on top of it, the hand bar's peg and their eyes, in the cross's frame
    pub cross: Mesh,
    /// a dowel and its eyes, in its own frame (at the hand bar's `at`)
    pub hand: Mesh,
    /// a slat and its eyes, in its own frame
    pub leg: Mesh,
}

/// A control's geometry; "stirrers": the main stirrer with the head and back threads knotted round it and the lashing where
/// the other crosses it, that other one (the hand bar) with the wrists' threads, a third with the knees'.
pub fn cross_meshes(control: &str) -> Result<Meshes> {
    let lay = layout(control)?;
    let at = |p: Part| lay.anchors[p as usize].1;
    let (l, r) = (Side::L, Side::R);
    let (heads, wrists, knees) =
        ([Part::Head, Part::Back], [Part::wrist(l), Part::wrist(r)], [Part::knee(l), Part::knee(r)]);
    let half = |h: f64| [-h, h];
    if control == "stirrers" {
        let (w, t) = (stirrer::WIDTH, stirrer::THICK);
        let bar = |h: f64, axis: Axis, parts: [Part; 2]| {
            merge([slat(half(h), w, t, axis), knot(at(parts[0]), axis), knot(at(parts[1]), axis)])
        };
        let hb = lay.hand_bar.at;
        let main = merge([slat(lay.main, w, t, Axis::Y), lashing(DVec3::new(0.0, hb[1], 0.5 * hb[2]))]);
        return Ok(Meshes {
            cross: merge([main, knot(at(heads[0]), Axis::Y), knot(at(heads[1]), Axis::Y)]),
            hand: bar(lay.hand_bar.half, Axis::X, wrists),
            leg: bar(lay.leg_bar.half, Axis::X, knees),
        });
    }
    let [w, t] = SLAT;
    let hb = lay.hand_bar;
    let eyes = |parts: [Part; 2], axis: Axis| parts.map(|p| eye(at(p), axis));
    let peg = [DVec3::new(0.0, hb.at[1], -t / 2.0), DVec3::new(0.0, hb.at[1], hb.at[2] + hb.radius)];
    let [e0, e1] = eyes(heads, Axis::Y);
    let cross = merge([
        slat(MAIN, w, t, Axis::Y),
        slat(half(HEAD_BAR), w * 0.9, t, Axis::X).moved(DVec3::Z * (t * 0.95)),
        tube(&peg, 0.004, 8, false, 1),
        e0,
        e1,
    ]);
    let [e0, e1] = eyes(wrists, Axis::X);
    let hand = merge([tube(&[-DVec3::X * hb.half, DVec3::X * hb.half], hb.radius, 12, false, 0), e0, e1]);
    let [e0, e1] = eyes(knees, Axis::X);
    Ok(Meshes { cross, hand, leg: merge([slat(half(LEG_BAR.half), w, t, Axis::X), e0, e1]) })
}

/// The prop card (docs/design.md: Prop card): the look points that ride the bars (`cross`, `legbar`), the thread anchors,
/// the surface she rests on in the world (`<name>_rest`) and where a yank takes her thread (`<name>_grab`), and the
/// objects. `roles`: each role's palette slot.
pub fn card(name: &str, roles: &[(&str, &str)], control: &str) -> Result<Value> {
    let lay = layout(control)?;
    let bars = [format!("{name}_cross"), format!("{name}_handbar"), format!("{name}_legbar")];
    let (hb, lb, main) = (lay.hand_bar, lay.leg_bar, lay.main);
    let thick = if control == "stirrers" { stirrer::THICK } else { SLAT[1] };
    let (rest, grab) = (format!("{name}_rest"), format!("{name}_grab"));
    let anchors: serde_json::Map<String, Value> = PARTS
        .iter()
        .zip(&lay.anchors)
        .map(|(p, (bar, at))| {
            let tie = json!({"bar": bar.name(), "object": format!("{name}_at_{}", p.name()), "point": at});
            (p.name().to_string(), tie)
        })
        .collect();
    let mut objects = bars.to_vec();
    for p in PARTS {
        objects.extend(["thread", "cut"].map(|k| format!("{name}_{k}_{}", p.name())));
    }
    objects.extend([rest.clone(), grab.clone()]);
    let slots: serde_json::Map<String, Value> = roles.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
    Ok(json!({
        "size": [np::py_round(2.0 * hb.half, 3), np::py_round(main[1] - main[0], 3), thick * 2.0],
        "origin": "center",
        "front": "-Y",
        "slots": slots,
        "form_max": 0.5,
        "form_exempt": [rest],
        "use": {"look": [
            {"name": "cross", "object": bars[0], "point": [0.0, 0.0, 0.0]},
            {"name": "legbar", "object": bars[2], "point": lb.home},
            {"name": "grab", "object": grab, "point": [0.0, 0.0, 0.0]},
        ]},
        "marionette": {
            "anchors": anchors,
            "bars": {"cross": bars[0], "hand": bars[1], "leg": bars[2]},
            "hand_bar": {"at": hb.at, "half": hb.half, "radius": hb.radius},
            "leg_bar": {"home": lb.home, "half": lb.half},
            "thread": {"radius": THREAD.0, "points": THREAD.1},
            "control": control,
            "rest": rest,
            "grab": grab,
        },
        "objects": objects,
    }))
}
