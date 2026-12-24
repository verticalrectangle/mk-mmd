//! What a user would see go wrong: holes, faces turned inside out, a cut or a rounded edge that is not where it was asked for.

use glam::{DVec2, DVec3};
use mk_geo::bevel::{BevelOpts, bevel, bevel_by_angle};
use mk_geo::boolean::difference;
use mk_geo::poly::{create_cone, create_cube};
use mk_geo::subdiv::subsurf;
use mk_geo::*;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Every edge is walked once each way: no hole, no face turned round. Faces of any size.
fn closed(p: &Poly) -> bool {
    let mut seen: HashMap<(u32, u32), i32> = HashMap::new();
    p.faces.directed_edges().for_each(|e| *seen.entry(e).or_default() += 1);
    !seen.is_empty() && seen.iter().all(|(&(a, b), &n)| n == 1 && seen.get(&(b, a)) == Some(&1))
}

fn volume(p: &Poly) -> f64 {
    p.to_mesh().volume()
}

#[test]
fn forms_are_closed_and_face_outward() {
    let outline = superellipse(0.3, 0.2, 3.0, 48);
    let half = |w: f64| vec![pt("bot", 0.0, 0.0), pt("side", w, 0.2), pt("top", 0.0, 0.4)];
    let body = loft(&[station(0.0, half(0.3)), station(1.0, half(0.4)).ring(1.0), station(1.5, half(0.2))], LoftOpts::default());
    let path: Vec<DVec3> = (0..9).map(|i| DVec3::new(i as f64 * 0.1, (i as f64 * 0.4).sin() * 0.1, 0.0)).collect();
    for (name, m) in [
        ("rounded_box", rounded_box((1.0, 0.5, 0.2), BoxOpts { r: 0.02, k: 2, ..Default::default() })),
        ("tube", tube(&path, 0.03, TubeOpts::default())),
        ("rounded_panel", rounded_panel(&outline, 0.02, PanelOpts { r_back: 0.004, ..Default::default() })),
        ("rounded_frame", rounded_frame(&outline, &rrect(0.2, 0.1, 0.02, 3), 0.02, FrameOpts::default())),
        ("arch_cutter", arch_cutter((0.5, 0.3), 0.33, -0.2, -0.9, ArchOpts::default())),
        ("loft", body.unwrap().mesh),
    ] {
        assert!(m.is_closed() && m.volume() > 0.0, "{name}: closed {}, volume {}", m.is_closed(), m.volume());
        assert!(subsurf(&m, 1).unwrap().is_closed(), "{name}: subdivided");
    }
}

#[test]
fn a_loft_whose_section_crosses_itself_is_refused() {
    let bow = || vec![pt("a", 0.0, 0.0), pt("b", 1.0, 1.0), pt("c", 0.2, 0.0), pt("d", 1.0, 0.5), pt("e", 0.0, 1.0)];
    let e = loft(&[station(0.0, bow()), station(1.0, bow())], LoftOpts::default()).unwrap_err().to_string();
    assert_eq!(e, "the section at y = 0.000 crosses itself (a floor below the underside, a wall through a wall?)");
}

#[test]
fn a_box_with_round_edges_keeps_its_size() {
    let (cube, r) = (create_cube(2.0), 0.2);
    let edges = cube.edges().ends;
    let (p, made) = bevel(&cube, &edges, BevelOpts::new(r, 8));
    assert!(closed(&p) && made.len() == p.faces.len() - 6);
    // a box, less what the quarter rounds along its edges and the eighths of a ball at its corners leave out
    let inner: f64 = 2.0 - 2.0 * r;
    let exact = inner.powi(3) + 6.0 * inner * inner * r + 3.0 * PI * inner * r * r + 4.0 / 3.0 * PI * r.powi(3);
    assert!((volume(&p) - exact).abs() < 0.006, "{} for {exact}", volume(&p));
    let far = p.v.iter().fold(DVec3::ZERO, |m, q| m.max(q.abs()));
    assert!((far - 1.0).abs().max_element() < 1e-12);
}

#[test]
fn a_hole_goes_through_and_a_flush_pocket_opens() {
    let body = create_cube(2.0).shaded(true);
    let drill = create_cone(64, 0.5, 0.5, 3.0, true);
    let holed = difference(&body, &[drill.clone()], Some(7)).unwrap();
    let round = 32.0 * (PI / 32.0).sin() * 0.25; // the drill's section
    assert!(closed(&holed) && (volume(&holed) - (8.0 - 2.0 * round)).abs() < 1e-4, "{}", volume(&holed));
    assert_eq!(holed.mat.iter().filter(|m| **m == 7).count(), 64);
    // a cutter that ends level with the top leaves no skin over the pocket
    let pocket = create_cube(1.0).translate((0.0, 0.0, 0.5));
    let cut = difference(&body, &[pocket], None).unwrap();
    assert!(closed(&cut) && (volume(&cut) - 7.0).abs() < 1e-4, "{}", volume(&cut));
    let up = Probe::from_mesh(&cut.to_mesh());
    assert!(up.height(0.1, 0.2, 5.0).unwrap().abs() < 1e-4);
    // and its rim can be rounded
    let soft = bevel_by_angle(&holed, 0.05, 3, 30f64.to_radians());
    assert!(closed(&soft) && volume(&soft) < volume(&holed));
}

#[test]
fn a_stored_mesh_is_split_only_where_it_must_be() {
    // two quads at a right angle, their edge sharp: its two vertices are drawn twice
    let v = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0)];
    let mut p = Poly::new(v.map(DVec3::from).to_vec(), [[0, 1, 2, 3], [1, 4, 5, 2]].into_iter().collect()).shaded(true);
    p.uv = Some(p.faces.flat.iter().map(|&i| DVec2::splat(i as f64)).collect());
    let smooth = finish::store(&p, None);
    assert_eq!(smooth.capture(&[], 1).positions.len(), 6);
    p.sharp.insert([1, 2]);
    let hard = finish::store(&p, None);
    let c = hard.capture(&[hard.uv_column().unwrap()], 1);
    assert_eq!((c.positions.len(), c.slots.clone()), (8, vec![[0, 0, 4]]));
    // Y up, and each side keeps its own face's normal
    assert_eq!(c.normals[c.corner[0] as usize], [0.0, 1.0, 0.0]);
    assert_eq!(c.normals[c.corner[4] as usize], [-1.0, 0.0, 0.0]);
}

#[test]
fn a_face_turned_round_keeps_its_first_corner() {
    let mut p = mk_geo::Poly::default();
    p.v = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(x, y)| glam::DVec3::new(x, y, 0.0)).to_vec();
    p.face(&[0, 1, 2, 3], 0, false);
    p.uv = Some([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(glam::DVec2::from).to_vec());
    p.reverse_face(0);
    assert_eq!(p.faces[0], [0, 3, 2, 1]);
    let uv: Vec<_> = p.uv.unwrap().iter().map(|u| (u.x, u.y)).collect();
    assert_eq!(uv, [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0)]);
}

/// A U lying flat, its left arm's outer top corner (vertex 0) and the notch's inner corners as given.
fn u() -> Poly {
    let mut p = Poly::default();
    p.v = [(-1., 1.), (-1., -1.), (1., -1.), (1., 1.), (0.4, 1.), (0.4, -0.3), (-0.4, -0.3), (-0.4, 1.)].map(|(x, y)| DVec3::new(x, y, 0.0)).to_vec();
    p.face(&[0, 1, 2, 3, 4, 5, 6, 7], 4, true);
    p
}

#[test]
fn a_cut_only_runs_inside_the_face() {
    let area = |p: &Poly, i: usize| {
        let f = &p.faces[i];
        (1..f.len() - 1).map(|k| (p.v[f[k] as usize] - p.v[f[0] as usize]).cross(p.v[f[k + 1] as usize] - p.v[f[0] as usize]).z / 2.0).sum::<f64>()
    };
    let areas = |p: &Poly| (0..p.faces.len()).map(|i| (area(p, i) * 1e6).round() / 1e6).collect::<Vec<_>>();
    // across both arms: the gap between them stays open
    let mut p = u();
    assert_eq!(p.bisect(&[0], DVec3::new(0.0, 0.5, 0.0), DVec3::Y, 1e-7), [0, 0, 0]);
    assert_eq!(areas(&p), [2.36, 0.3, 0.3]);
    assert!(p.mat == [4; 3] && p.smooth == [true; 3]);
    // through the left arm's inner top corner, which only touches the plane: the right arm alone is cut
    let mut p = u();
    p.bisect(&[0], DVec3::new(-0.4, 1.0, 0.0), DVec3::new(1.0, 1.0, 0.0), 1e-7);
    assert_eq!((p.faces.len(), p.v.len()), (2, 10));
    // along the notch's floor: a cut to either side of it
    let mut p = u();
    p.bisect(&[0], DVec3::new(0.0, -0.3, 0.0), DVec3::Y, 1e-7);
    assert_eq!(areas(&p), [1.4, 0.78, 0.78]);
    // through one inner corner of the notch, slanting: both cuts begin there
    let mut p = u();
    p.bisect(&[0], DVec3::new(0.4, -0.3, 0.0), DVec3::new(1.0, -1.0, 0.0), 1e-7);
    assert!((areas(&p).iter().sum::<f64>() - 2.96).abs() < 1e-5 && areas(&p).iter().all(|a| *a > 0.0), "{:?}", areas(&p));
}

#[test]
fn deleting_faces_says_where_the_others_went() {
    let mut p = create_cube(1.0);
    p.mat = (0..6).collect();
    assert_eq!(p.delete_faces(&[1, 4, 1]), [Some(0), None, Some(1), Some(2), None, Some(3)]);
    assert_eq!((p.mat.as_slice(), p.v.len()), ([0, 2, 3, 5].as_slice(), 8));
}

#[test]
fn a_sliver_does_not_darken_the_faces_beside_it() {
    // as stored for a real cabinet: the 0.24 m long sliver's rounding looks down, and its 180 degrees cancel its neighbours' 90 + 90
    let mut p = Poly::default();
    let at = [(-0.163, -0.01125), (-0.163, -0.0115), (-0.12, -0.0115), (-0.12025, -0.0115), (-0.163, -0.0305), (-0.12, -0.0305), (0.12, -0.0115), (0.12025, -0.0115), (0.12, -0.0305)];
    p.v = at.iter().map(|&(x, y)| DVec3::new(x as f32 as f64, y as f32 as f64, 0.16f32 as f64)).collect();
    for f in [[0, 1, 2, 3], [2, 1, 4, 5], [3, 2, 6, 7], [6, 2, 5, 8]] {
        p.face(&f, 0, true);
    }
    for n in mk_geo::finish::store(&p, None).corner_normals {
        assert!(n.length() > 0.999 && n.z.abs() > 0.999, "{n}");
    }
}

#[test]
fn card_folded_onto_itself_keeps_the_normal_it_was_given() {
    // of a real snowflake: the four faces round the first point cancel to the last bit in the fan's own order
    let at = [(-0.03666076436638832, -0.0055374703370034695), (-0.03438384085893631, -0.0053443992510437965), (-0.05123688280582428, -0.00818021222949028),
        (-0.05465226620435715, -0.008469818159937859), (-0.0495593398809433, -0.008279453031718731), (-0.033265478909015656, -0.005410559941083193),
        (-0.016971617937088013, -0.0025416668504476547), (-0.018669262528419495, -0.002605122048407793), (-0.01753080077469349, -0.0025085865054279566)];
    let mut p = Poly { v: at.iter().map(|&(x, z)| DVec3::new(x, 0.0010000000474974513, z)).collect(), ..Default::default() };
    for f in [[1, 0, 3, 2], [0, 5, 4, 3], [8, 7, 0, 1], [7, 6, 5, 0]] {
        p.face(&f, 0, true);
    }
    let s = mk_geo::finish::store(&p, Some(&[DVec3::Y; 16]));
    for (c, n) in s.corner_verts.iter().zip(s.corner_normals).filter(|(c, _)| **c == 0) {
        assert!((n - glam::Vec3::Y).length() < 1e-4, "{c} {n}");
    }
}

#[test]
fn pairs_come_back_in_the_order_of_a_python_set() {
    let k = [[39, 16], [22, 33], [1, 29], [15, 3], [10, 7], [23, 30], [15, 24], [1, 29], [34, 6], [36, 15], [0, 13], [26, 17], [11, 24]];
    assert_eq!(mk_geo::num::set_order(&k), [6, 10, 11, 8, 4, 1, 12, 3, 0, 2, 9, 5]);
}
