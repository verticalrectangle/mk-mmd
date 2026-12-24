//! A Float Curve node's curve as the bake samples it: points with straight handles between them.
use serde_json::{Value, json};

#[derive(Clone, Debug, PartialEq)]
pub struct Curves {
    pub points: Vec<(f32, f32)>,
    pub handles: &'static str,
}

impl Default for Curves {
    fn default() -> Curves {
        Curves { points: vec![(0.0, 0.0), (1.0, 1.0)], handles: "AUTO" }
    }
}

impl Curves {
    /// Straight lines through `points` (sorted by x).
    pub fn straight(points: Vec<(f32, f32)>) -> Curves {
        Curves { points, handles: "VECTOR" }
    }

    fn at(&self, x: f64) -> f64 {
        let p = &self.points;
        let i = p.partition_point(|q| f64::from(q.0) <= x).clamp(1, p.len() - 1);
        let [(x0, y0), (x1, y1)] = [p[i - 1], p[i]].map(|(x, y)| (f64::from(x), f64::from(y)));
        y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    }

    pub fn json(&self) -> Value {
        let ys: Vec<f64> = (0..257).map(|i| self.at(f64::from(i) / 256.0)).collect();
        let points: Vec<_> = self.points.iter().map(|(x, y)| json!([x, y, self.handles])).collect();
        json!({
            "extend": "EXTRAPOLATED", "black_level": [0.0, 0.0, 0.0], "white_level": [1.0, 1.0, 1.0], "use_clip": true,
            "clip": [0.0, 0.0, 1.0, 1.0],
            "curves": [{
                "name": "V", "range": [0.0, 1.0], "slope_lo": ys[0] - self.at(-1.0),
                "slope_hi": self.at(2.0) - ys[256], "points": points, "samples": ys,
            }],
        })
    }
}
