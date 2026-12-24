//! A photograph hangs where it was asked to.

use glam::DVec3;
use mk_kit::photoworld::{Config, direction, frame, uv};

fn photo(toward: DVec3, roll: f64, fov: f64, spread: f64) -> Config {
    Config { image: "a.jpg".into(), toward: toward.normalize(), roll, fov, spread, fill: "#080808".into(), strength: 1.0, light: 1.0, saturation: 1.0 }
}

#[test]
fn a_photograph_is_centred_where_it_looks_and_as_wide_as_it_spreads() {
    let size = [1500.0, 1000.0];
    let cfg = photo(DVec3::new(0.5, 1.0, 0.25), 0.0, 60.0, 60.0);
    let (u, v, seen) = uv(cfg.toward, &cfg, size);
    assert!((u - 0.5).abs() < 1e-9 && (v - 0.5).abs() < 1e-9 && seen);
    let sides = [0.0, 1.0].map(|s| direction(s, 0.5, &cfg, size));
    assert!((sides[0].angle_between(sides[1]).to_degrees() - 60.0).abs() < 1e-6);
    let up = direction(0.5, 1.0, &cfg, size);
    assert!(up.z > cfg.toward.z && !uv(-cfg.toward, &cfg, size).2);
    let [_, right, _] = frame(cfg.toward, 0.0);
    assert!(right.z.abs() < 1e-12, "level without a roll: {right}");
}

#[test]
fn a_photograph_s_point_and_its_direction_are_each_other_s_way_back() {
    let (cfg, size) = (photo(DVec3::new(0.0, 1.0, 0.3), 10.0, 60.0, 150.0), [1500.0, 1000.0]);
    for (s, t) in [(0.1, 0.2), (0.5, 0.9), (0.95, 0.4)] {
        let (u, v, seen) = uv(direction(s, t, &cfg, size), &cfg, size);
        assert!((u - s).abs() < 1e-9 && (v - t).abs() < 1e-9 && seen, "{s} {t}: {u} {v}");
    }
}
