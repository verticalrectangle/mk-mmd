//! A Bezier spline with automatic handles, as Blender lays them (grade B, from its numbers): each handle lies along the
//! mean direction of the two neighbours, a fixed share of the distance to the one on its side.

use mk_scene::{Bag, BezierPoint, Props, Spline, Val};

/// How far a handle of a straight run reaches: the distance to the neighbour over this.
const REACH: f64 = 2.5614;

/// `points`: the places the curve goes through.
pub(crate) fn spline(points: &[[f64; 3]]) -> Spline {
    use glam::DVec3;
    let p: Vec<DVec3> = points.iter().map(|p| DVec3::from_array(p.map(|x| x as f32 as f64))).collect();
    let n = p.len();
    let bezier_points = (0..n).map(|i| {
        // past an end the run goes on as it came
        let (a, b) = match (i, n) {
            (_, 1) => (DVec3::ZERO, DVec3::ZERO),
            (0, _) => (p[1] - p[0], p[1] - p[0]),
            (i, n) if i == n - 1 => (p[i] - p[i - 1], p[i] - p[i - 1]),
            _ => (p[i] - p[i - 1], p[i + 1] - p[i]),
        };
        let (la, lb) = (a.length(), b.length());
        let dir = a / la.max(1e-30) + b / lb.max(1e-30);
        let reach = dir.length() * REACH;
        let (l, r) = if reach > 0.0 { (p[i] - dir * (la / reach), p[i] + dir * (lb / reach)) } else { (p[i], p[i]) };
        let f = |v: DVec3| v.as_vec3().to_array().map(f64::from);
        BezierPoint {
            co: f(p[i]), handle_left: f(l), handle_right: f(r), handle_left_type: "AUTO".into(), handle_right_type: "AUTO".into(),
            radius: 1.0, tilt: 0.0, weight: 0.0,
        }
    }).collect();
    let settings: [(&str, Val); 18] = [
        ("character_index", 0.into()), ("hide", false.into()), ("material_index", 0.into()), ("order_u", 4.into()),
        ("order_v", 4.into()), ("point_count_u", (points.len() as i64).into()), ("point_count_v", 1.into()),
        ("radius_interpolation", "LINEAR".into()), ("resolution_u", 12.into()), ("resolution_v", 12.into()),
        ("tilt_interpolation", "LINEAR".into()), ("type", "BEZIER".into()), ("use_bezier_u", false.into()),
        ("use_bezier_v", false.into()), ("use_cyclic_v", false.into()), ("use_endpoint_u", false.into()),
        ("use_endpoint_v", false.into()), ("use_smooth", true.into()),
    ];
    Spline { kind: "BEZIER".into(), props: Props(settings.into_iter().collect::<Bag>()), points: Vec::new(), bezier_points }
}
