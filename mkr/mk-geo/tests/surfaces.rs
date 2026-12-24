//! What a user would see go wrong in a generated surface: a filled outline with a piece too many, a twisted tube, a half
//! shape inside out once mirrored, a crease that is round or an edge that shrank.

use std::f64::consts::TAU;

use glam::{DVec2, DVec3};
use mk_geo::geo::{Cap, Cut, Faces, Geo, TubeOpts, check, face_centers, mirror_x, triangulate, tube};
use mk_geo::shell::Scale;
use mk_geo::subdiv::{SubdivOpts, subdivide};

/// A cube of side 2 about the origin; vertex i is at the signs of its bits (x, y, z).
fn cube() -> (Vec<DVec3>, Faces) {
    let at = |i: usize, b: usize| if i >> b & 1 == 1 { 1.0 } else { -1.0 };
    let verts = (0..8).map(|i| DVec3::new(at(i, 0), at(i, 1), at(i, 2))).collect();
    let faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
    (verts, faces.into_iter().collect())
}

#[test]
fn a_star_is_filled_to_its_outline_and_no_further() {
    let star: Vec<DVec2> = (0..10)
        .map(|i| DVec2::from_angle(TAU * i as f64 / 10.0) * if i % 2 == 0 { 1.0 } else { 0.35 })
        .collect();
    let outline: f64 = (0..10).map(|i| star[i].perp_dot(star[(i + 1) % 10]) / 2.0).sum();
    let mut face = Faces::default();
    face.push(0..10);
    let (x, y) = (DVec3::new(0.6, 0.0, 0.8), DVec3::Y);
    let g = Geo::new(star.iter().map(|p| x * p.x + y * p.y + DVec3::ONE).collect(), face);
    let t = triangulate(&g, Cut::Ear, false);
    let area: f64 = t.faces.iter().map(|f| {
        let [a, b, c] = [0, 1, 2].map(|k| t.verts[f[k] as usize]);
        (b - a).cross(c - a).length() / 2.0
    }).sum();
    assert!(t.faces.len() == 8 && (area - outline).abs() < 1e-9, "{} faces, {area} not {outline}", t.faces.len());
}

#[test]
fn a_bent_tube_is_closed_faces_outward_and_keeps_its_width() {
    let path: Vec<DVec3> = (0..=40)
        .map(|i| i as f64 / 40.0)
        .map(|u| DVec3::new((3.0 * u).sin(), (4.0 * u).cos(), 1.5 * u))
        .collect();
    let o = TubeOpts { sides: 24, cap_start: Some(Cap::Fan), cap_end: Some(Cap::Fan), ..Default::default() };
    let g = tube(&path, Scale::One(0.05), o).unwrap();
    let c = check(&g);
    assert_eq!((c.boundary_edges, c.non_manifold_edges, c.inconsistent_edges, c.n_degenerate), (0, 0, 0, 0));
    let length: f64 = path.windows(2).map(|w| w[0].distance(w[1])).sum();
    let round = TAU / 2.0 * 0.05f64.powi(2) * length;
    assert!((c.signed_volume.unwrap() / round - 1.0).abs() < 0.03, "{:?} not {round}", c.signed_volume);
    let twist = (1..path.len()).map(|r| {
        let [a, b] = [r - 1, r].map(|r| (g.verts[24 * r] - path[r]).normalize());
        a.angle_between(b).to_degrees()
    });
    let most = twist.fold(0.0, f64::max);
    assert!(most < 12.0, "{most} degrees from one ring to the next");
}

#[test]
fn a_half_shape_mirrored_is_one_closed_shape_facing_outward() {
    let (mut verts, faces) = cube();
    verts.iter_mut().for_each(|v| v.x += 1.0);
    let open: Faces = faces.iter().filter(|f| f.iter().any(|i| verts[*i as usize].x > 0.0)).map(|f| [f[0], f[1], f[2], f[3]]).collect();
    let c = check(&mirror_x(&Geo::new(verts, open), 1e-6).unwrap());
    assert_eq!((c.n_verts, c.boundary_edges, c.inconsistent_edges), (12, 0, 0));
    assert!((c.signed_volume.unwrap() - 16.0).abs() < 1e-9, "{:?}", c.signed_volume);
}

#[test]
fn a_smoothed_cube_rounds_except_along_its_creases() {
    let (verts, faces) = cube();
    let volume = |crease: f64| {
        let creases = [[4, 5], [5, 7], [7, 6], [6, 4]].map(|e| (e, crease));
        let s = subdivide(&verts, &faces, 2, SubdivOpts { creases: &creases, ..Default::default() }).unwrap();
        let top = s.verts.iter().map(|v| v.z).fold(f64::MIN, f64::max);
        let c = check(&Geo::new(s.verts, s.faces));
        assert_eq!((c.boundary_edges, c.inconsistent_edges), (0, 0));
        (c.signed_volume.unwrap(), top)
    };
    let (round, half, sharp) = (volume(0.0), volume(0.3), volume(1.0));
    assert!(0.0 < round.0 && round.0 < half.0 && half.0 < sharp.0 && sharp.0 < 8.0, "{round:?} {half:?} {sharp:?}");
    assert!((sharp.1 - 1.0).abs() < 1e-9 && round.1 < 0.9, "{round:?} {sharp:?}");
}

#[test]
fn an_open_cloth_keeps_its_corners_and_its_straight_hems_when_smoothed() {
    let verts: Vec<DVec3> = (0..9).map(|i| DVec3::new((i % 3) as f64, (i / 3) as f64, if i == 4 { 1.0 } else { 0.0 })).collect();
    let faces: Faces = [0u32, 1, 3, 4].iter().map(|a| [*a, a + 1, a + 4, a + 3]).collect();
    let s = subdivide(&verts, &faces, 2, SubdivOpts::default()).unwrap();
    let (lo, hi) = s.verts.iter().fold((DVec3::MAX, DVec3::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
    assert!(lo.abs_diff_eq(DVec3::ZERO, 1e-9) && (hi.truncate() - DVec2::splat(2.0)).length() < 1e-9, "{lo} {hi}");
    assert!(face_centers(&s.verts, &s.faces).iter().all(|c| c.z > 0.0));
}
