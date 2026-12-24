//! Forms that must hold: solids closed, parts where the relations put them, and errors that say by how much.

use glam::{DVec2, DVec3};
use mk_geo::Per;
use mk_shape::forms::*;

fn mug() -> (Form, Form) {
    let (h, r) = (0.095, 0.041);
    let p = [(0.0, 0.0), (r * 0.86, 0.0), (r, 0.012), (r, h)].map(DVec2::from);
    let body = lathe(&p, Turned { wall: 0.004, round: 0.0015, ..Default::default() }).unwrap().named("body");
    let bow = arc(DVec3::new(0.0, 0.0, 0.022), DVec3::new(0.0, 0.0, 0.075), 0.034, None, 24).unwrap();
    let handle = sweep(&bow, &oval(0.012, 0.008), Swept::default()).unwrap().named("handle");
    let spot = body.side(0.0, None).unwrap();
    let ends = handle.ends().unwrap();
    let o = Attached { sink: Some(0.002), blend: 0.003, turn: 0.0 };
    let handle = attach(&handle, &ends, &body, &spot, o).unwrap();
    (body, handle)
}

fn closed(f: &Form) -> bool {
    f.poly().is_closed() && f.poly().volume() > 0.0
}

#[test]
fn a_handle_is_attached_by_both_ends() {
    let (body, handle) = mug();
    assert!(closed(&body), "body");
    for e in handle.ends().unwrap() {
        assert!((body.distance(e.at) + 0.002).abs() < 1e-4, "an end lies {} deep", -body.distance(e.at));
    }
    let c = clearance(&handle, &body).unwrap();
    assert!(c.least < 0.0 && gap(&handle, &body).unwrap() > 0.02, "{c:?}");
    let blend = handle.part("blend").unwrap();
    assert_eq!(blend.parts.len(), 2);
    assert!(blend.parts.iter().all(closed));
    // as one solid the mug still holds its coffee and has no inner walls
    let one = union(&[body.clone(), handle.clone()]).unwrap();
    assert!(closed(&one));
    assert!(one.distance(DVec3::new(0.0, 0.0, 0.05)) > 0.03);
}

#[test]
fn what_cannot_hold_says_by_how_much() {
    let (body, _) = mug();
    let bar = cylinder(0.01, 0.05, None, 0.0, None, Fine::default()).unwrap().named("bar");
    let low = &bar.ends().unwrap()[..1];
    let spot = body.side(0.0, None).unwrap();
    let say = |r: anyhow::Result<Form>| r.err().map(|e| e.to_string()).unwrap_or_default();
    let shallow = say(attach(&bar, low, &body, &spot, Attached { sink: Some(0.0002), ..Default::default() }));
    assert!(shallow.contains("clear of body at its rim: sink it by"), "{shallow}");
    assert!(attach(&bar, low, &body, &spot, Attached::default()).is_ok());
    let box_ = block(DVec3::splat(0.1), 0.0, Some(DVec3::new(1.0, 0.0, 0.5))).unwrap().named("crate");
    assert_eq!(say(rest(&box_, Some(&body), 0.0)), "rest: nothing of body lies under crate: they are 909.00 mm apart in x");
    assert_eq!(say(between(&bar, DVec3::ZERO, DVec3::X * 0.06, false)), "between: bar is 10.00 mm too short (it is 50.00 mm, the way is 60.00 mm)");
    assert!(say(inside(&box_, &body, 0.0)).contains("does not fit in body"));
    assert!(say(round(&box_, 0.06, 30.0, 3)).ends_with("at most 50.00 mm"));
}

#[test]
fn forms_come_to_rest_and_reach() {
    let table = block(DVec3::new(1.0, 0.6, 0.04), 0.005, Some(DVec3::new(0.0, 0.0, 0.7))).unwrap().named("table");
    let egg = ball(DVec3::new(0.02, 0.02, 0.03), Some(DVec3::new(0.2, 0.1, 2.0)), Fine::default()).unwrap().named("egg");
    let egg = rest(&egg, Some(&table), 0.0).unwrap();
    assert!((egg.bounds().unwrap().0.z - 0.72).abs() < 1e-6);
    let leg = cylinder(0.02, 0.5, Some(0.03), 0.002, None, Fine::default()).unwrap().named("leg");
    let leg = between(&leg, DVec3::new(0.4, 0.2, 0.0), DVec3::new(0.35, 0.15, 0.68), true).unwrap();
    let ends = leg.ends().unwrap();
    assert!(ends[1].at.distance(DVec3::new(0.35, 0.15, 0.68)) < 1e-9 && ends[0].at.distance(DVec3::new(0.4, 0.2, 0.0)) < 1e-9);
    let tray = shell(&block(DVec3::new(0.3, 0.2, 0.05), 0.0, None).unwrap(), 0.005, Some(DVec3::Z)).unwrap().named("tray");
    assert!(closed(&tray) && tray.distance(DVec3::new(0.0, 0.0, 0.03)) > 0.02);
    let cup = inside(&ball(DVec3::splat(0.01), Some(DVec3::new(0.0, 0.0, 0.002)), Fine::default()).unwrap(), &block(DVec3::splat(0.1), 0.0, None).unwrap(), 0.001).unwrap();
    assert!((cup.bounds().unwrap().0.z - 0.001).abs() < 1e-6);
}

#[test]
fn operations_keep_solids_solid() {
    let b = block(DVec3::new(0.2, 0.1, 0.06), 0.0, None).unwrap().named("block");
    let hole = tube(&[DVec3::new(0.0, 0.0, -0.1), DVec3::new(0.0, 0.0, 0.2)], Per::One(0.02), false, Fine::default()).unwrap();
    let holed = cut(&b, &[hole.clone()], Some(3)).unwrap();
    for (name, f) in [
        ("cut", holed.clone()), ("union", union(&[b.clone(), hole.clone()]).unwrap()), ("intersect", intersect(&b, &hole).unwrap()),
        ("round", round(&b, 0.01, 30.0, 3).unwrap()), ("round the hole", round(&holed, 0.004, 40.0, 3).unwrap()),
        ("bend", bend(&b, 20.0, DVec3::X).unwrap()), ("twist", twist(&b, 45.0).unwrap()), ("bend the hole", bend(&holed, 30.0, DVec3::X).unwrap()),
        ("twist round edges", twist(&block(DVec3::new(0.05, 0.05, 0.12), 0.004, None).unwrap(), 90.0).unwrap()), ("mirror", mirror(&holed, 0)),
        ("offset", offset(&b, 0.003).unwrap()), ("letters", extrude(&[circle(0.05, 32), circle(0.03, 24)], 0.01).unwrap()),
        ("subdivide", subdivide(&b, 2).unwrap()),
    ] {
        assert!(f.poly().faces.len() < 20_000, "{name}: {} faces", f.poly().faces.len());
        assert!(closed(&f), "{name}: closed {}, volume {}", f.poly().is_closed(), f.poly().volume());
    }
    // one that sways keeps its points at every angle
    let counts = [0.0, 5.0, -30.0].map(|a| bend(&holed, a, DVec3::X).unwrap().poly().v.len());
    assert!(counts.iter().all(|n| *n == counts[0]), "{counts:?}");
    let grown = offset(&b, 0.003).unwrap().size().unwrap();
    assert!((grown - DVec3::new(0.206, 0.106, 0.066)).abs().max_element() < 1e-6, "{grown}");
    let ring = along(&hole, &circle(0.1, 64).iter().map(|p| p.extend(0.0)).collect::<Vec<_>>(), 8, true, true).unwrap();
    let feet: Vec<DVec3> = ring.parts.iter().map(|p| p.bottom().unwrap().at).collect();
    assert!((0..8).all(|i| (feet[i].distance(feet[(i + 1) % 8]) - 0.2 * (std::f64::consts::PI / 8.0).sin()).abs() < 1e-3), "{feet:?}");
    let strewn = scatter(&[ball(DVec3::splat(0.004), None, Fine::default()).unwrap().named("pea")], &b, 40, 0.012, 7, &mut |_, n| n.z > 0.9).unwrap();
    assert_eq!(strewn.parts.len(), 40);
    assert!(strewn.parts.iter().all(|p| (p.bounds().unwrap().0.z - 0.06).abs() < 1e-6));
}

#[test]
fn a_field_is_closed_and_keeps_its_edges() {
    let ball = field(&|p| p.length() - 0.05, DVec3::splat(-0.06), DVec3::splat(0.06), None).unwrap();
    assert!(closed(&ball));
    let exact = 4.0 / 3.0 * std::f64::consts::PI * 0.05f64.powi(3);
    assert!((ball.poly().volume() / exact - 1.0).abs() < 2e-3, "volume {}", ball.poly().volume() / exact);
    // a box, turned: its corners are where they belong
    let turn = glam::DQuat::from_euler(glam::EulerRot::XYZ, 0.3, 0.5, 0.2);
    let half = DVec3::new(0.04, 0.03, 0.02);
    let cube = |p: DVec3| ((turn.inverse() * p).abs() - half).max_element();
    let cube = field(&cube, DVec3::splat(-0.06), DVec3::splat(0.06), None).unwrap();
    assert!(closed(&cube));
    let corner = turn * half;
    let off = cube.poly().v.iter().map(|v| v.distance(corner)).fold(f64::MAX, f64::min);
    assert!(off < 2e-4, "the corner is {} mm off", off * 1000.0);
    // cells with several sheets, and a surface that runs out of the box
    let gyroid = |p: DVec3| {
        let q = p * 150.0;
        q.x.sin() * q.y.cos() + q.y.sin() * q.z.cos() + q.z.sin() * q.x.cos()
    };
    for cell in [0.002, 0.004, 0.009] {
        let g = field(&gyroid, DVec3::ZERO, DVec3::splat(0.1), Some(cell)).unwrap();
        assert!(g.poly().is_closed(), "cells of {cell}");
    }
    assert!(field(&|_| 1.0, DVec3::ZERO, DVec3::ONE, None).is_err());
}

#[test]
fn solids_melt_together() {
    let a = ball(DVec3::splat(0.03), Some(DVec3::ZERO), Fine::default()).unwrap().named("a");
    let b = ball(DVec3::splat(0.02), Some(DVec3::new(0.045, 0.0, 0.0)), Fine::default()).unwrap().named("b").painted(1);
    let hard = union(&[a.clone(), b.clone()]).unwrap();
    let soft = melt(&[a, b], 0.012, None).unwrap();
    assert!(closed(&soft));
    assert!(soft.poly().volume() > hard.poly().volume());
    assert!(soft.poly().mat.contains(&0) && soft.poly().mat.contains(&1));
}

#[test]
fn a_many_sided_face_with_slanted_edges_is_split() {
    // no wider than 10 along any axis, its edges up to 12.8 long: cutting it once went on for ever
    let v = [(0.0, 0.0), (10.0, 0.0), (10.0, 2.0), (2.0, 10.0), (0.0, 10.0)].map(|(x, y)| DVec3::new(x, y, 0.0));
    let p = mk_geo::Poly::new(v.to_vec(), [[0u32, 1, 2, 3, 4]].into_iter().collect());
    let s = mk_geo::subdiv::split_long(&p, 10.5, None).unwrap();
    assert!(s.faces.len() > 1 && s.faces.iter().all(|f| (0..f.len()).all(|k| s.v[f[k] as usize].distance(s.v[f[(k + 1) % f.len()] as usize]) <= 10.5)));
}
