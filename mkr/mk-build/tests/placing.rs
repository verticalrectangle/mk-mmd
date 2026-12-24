//! Props put on tables and walls: where they stand, what is in their way, and what is said when they do not fit.

use glam::{DMat4, DVec2, DVec3};
use mk_build::place::{Facing, Footprint, Near, Prism, Rect, Rule, Spot, Surface, Target, bounds_from_size, gap, place, surface_from_entry};
use serde_json::json;

fn surface(name: &str, entry: serde_json::Value) -> Surface {
    surface_from_entry(name, entry.as_object().unwrap(), &DMat4::IDENTITY, None).unwrap()
}

/// 1.2 x 0.6 m, 0.74 m high.
fn table() -> Surface {
    surface("top", json!({"type": "plane", "center": [0, 0, 0.74], "normal": [0, 0, 1], "size": [1.2, 0.6]}))
}

fn prop(name: &str, w: f64, d: f64, h: f64) -> Footprint {
    let (lo, hi) = bounds_from_size(DVec3::new(w, d, h), "floor_center");
    Footprint { name: name.into(), lo, hi, front: Default::default(), flat: false, wall_origin: false, layers: Vec::new() }
}

fn block(name: &str, at: [f64; 2], half: [f64; 2], z: [f64; 2]) -> Prism {
    Prism { name: name.into(), rect: Rect { centre: at.into(), half: half.into(), yaw: 0.0 }, z0: z[0], z1: z[1], flat: false }
}

fn at(u: f64, v: f64) -> Rule {
    Rule { at: Spot::At(DVec2::new(u, v)), ..Rule::default() }
}

fn refused(s: &Surface, p: &Footprint, others: &[Prism], rule: &Rule) -> String {
    format!("{:#}", place(s, p, others, rule, None).unwrap_err())
}

#[test]
fn a_prop_stands_on_the_table_where_it_is_asked_to() {
    let player = prop("player", 0.34, 0.115, 0.16);
    let got = place(&table(), &player, &[], &at(0.2, 0.05), None).unwrap();
    assert!((got.pose.origin - DVec3::new(0.2, 0.05, 0.74)).length() < 1e-9, "{:?}", got.pose.origin);
    assert!((got.clearance.edge - 0.1925).abs() < 1e-9, "{:?}", got.clearance);
    let front = Rule { align: vec!["front".into()], ..at(0.2, 0.0) };
    let got = place(&table(), &player, &[], &front, None).unwrap();
    assert!((got.pose.uv - DVec2::new(0.2, -0.2225)).length() < 1e-9, "{:?}", got.pose.uv);
}

#[test]
fn a_prop_over_the_edge_is_refused_with_the_edge_and_by_how_much() {
    let said = refused(&table(), &prop("player", 0.34, 0.115, 0.16), &[], &at(0.5, 0.0));
    assert!(["player", "right edge", "'top'", "90 mm too close"].iter().all(|w| said.contains(w)), "{said}");
}

#[test]
fn a_prop_in_the_way_is_named_unless_it_is_under_the_table() {
    let player = prop("player", 0.34, 0.115, 0.16);
    let lamp = |z| block("lamp", [-0.2, 0.0], [0.08, 0.08], z);
    let said = refused(&table(), &player, &[lamp([0.74, 1.1])], &at(-0.1, 0.0));
    assert!(said.contains("'lamp'"), "{said}");
    place(&table(), &player, &[lamp([0.0, 0.7])], &at(-0.1, 0.0), None).unwrap();
}

#[test]
fn a_poster_hangs_with_its_back_on_the_wall() {
    let wall = surface("wall", json!({"center": [0, 1.6, 1.275], "normal": [0, -1, 0], "size": [3.6, 2.55]}));
    let (lo, hi) = bounds_from_size(DVec3::new(0.4, 0.01, 0.6), "wall_center");
    let poster = Footprint { lo, hi, ..prop("poster", 0.4, 0.01, 0.6) };
    let got = place(&wall, &poster, &[], &at(-1.2, 0.4), None).unwrap();
    assert!((got.pose.origin - DVec3::new(-1.2, 1.6, 1.675)).length() < 1e-9, "{:?}", got.pose.origin);
    assert!((got.pose.prism.rect.centre.y + got.pose.prism.rect.half.y - 1.6).abs() < 1e-9);
}

#[test]
fn a_chair_keeps_its_gap_to_the_desk_and_turns_to_it() {
    let floor = surface("floor", json!({"center": [0, 0, 0], "normal": [0, 0, 1], "size": [6, 6]}));
    let desk = block("desk", [0.4, 1.28], [0.6, 0.3], [0.0, 0.74]);
    let near = Near { target: Target::Rect(desk.rect), distance: 0.05, bearing: 0.0, target_name: "desk".into(), target_yaw: 0.0 };
    let rule = Rule { at: Spot::Near(near), facing: Some(Facing::Point(desk.rect.centre)), ..Rule::default() };
    let got = place(&floor, &prop("chair", 0.45, 0.5, 0.9), std::slice::from_ref(&desk), &rule, None).unwrap();
    let r = &got.pose.prism.rect;
    assert!((gap(r, &desk.rect) - 0.05).abs() < 1e-6 && r.centre.y < desk.rect.centre.y, "{r:?}");
    assert!((got.pose.yaw.abs() - std::f64::consts::PI).abs() < 1e-6, "{}", got.pose.yaw);
}
