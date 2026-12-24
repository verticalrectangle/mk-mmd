//! Where a photo was taken from: a [`View`] with seven numbers to move it by.
use glam::{DMat3, DQuat, DVec3};

use crate::eyes::View;

pub const FREE: usize = 7;

/// A camera looking at a point: its turn (columns: the picture's right, its up, toward the viewer), what the picture's
/// height shows there, and how strongly near things are larger: that height over the distance (0: seen from afar).
#[derive(Clone, Copy, Debug)]
pub struct Cam {
    pub turn: DMat3,
    pub centre: DVec3,
    pub height: f64,
    pub lens: f64,
}

impl Cam {
    pub fn view(&self) -> View {
        let [right, up] = [self.turn.x_axis, self.turn.y_axis];
        View { right, up, centre: self.centre, height: self.height, distance: (self.lens > 1e-3).then(|| self.height / self.lens) }
    }
    /// Upright, from a direction: degrees round from the front (toward the thing's +x side) and up.
    pub fn from(round: f64, up: f64, centre: DVec3, height: f64, lens: f64) -> Cam {
        let (a, b) = (round.to_radians(), up.to_radians());
        let right = DVec3::new(a.cos(), a.sin(), 0.0);
        let toward = DVec3::new(a.sin() * b.cos(), -a.cos() * b.cos(), b.sin());
        Cam { turn: DMat3::from_cols(right, toward.cross(right), toward), centre, height, lens }
    }
    pub fn of(v: &View) -> Cam {
        let turn = DMat3::from_cols(v.right, v.up, v.toward());
        Cam { turn, centre: v.centre, height: v.height, lens: v.distance.map_or(0.0, |d| v.height / d) }
    }
    /// Turned (radians about the picture's right, its up and the line of sight), shifted (parts of its height), farther
    /// (the height's logarithm) and with another lens.
    pub fn moved(&self, d: &[f64]) -> Cam {
        let turn = self.turn * DMat3::from_quat(DQuat::from_scaled_axis(DVec3::new(d[0], d[1], d[2])));
        Cam {
            turn,
            centre: self.centre + (self.turn.x_axis * d[3] + self.turn.y_axis * d[4]) * self.height,
            height: self.height * d[5].clamp(-1.0, 1.0).exp(),
            lens: (self.lens + d[6]).clamp(0.0, 2.5),
        }
    }
    /// Moved so that the box `own` of what it sees comes to lie on the box `photo`, pixels of a picture `size`.
    pub fn onto(&self, own: [[f32; 2]; 2], photo: [[f32; 2]; 2], size: [usize; 2]) -> Cam {
        let [w, h] = size.map(|s| s as f64);
        let mid = |b: [[f32; 2]; 2]| [(b[0][0] + b[1][0]) as f64 / 2.0 - w / 2.0, h / 2.0 - (b[0][1] + b[1][1]) as f64 / 2.0];
        let area = |b: [[f32; 2]; 2]| ((b[1][0] - b[0][0]) * (b[1][1] - b[0][1])) as f64;
        let k = (area(own) / area(photo)).sqrt().clamp(0.1, 10.0);
        let (o, p) = (mid(own), mid(photo));
        let s = [0, 1].map(|i| (o[i] - p[i] * k) / h * self.height);
        Cam { centre: self.centre + self.turn.x_axis * s[0] + self.turn.y_axis * s[1], height: self.height * k, ..*self }
    }
    /// How far one is turned from the other, degrees.
    pub fn apart(&self, o: &Cam) -> f64 {
        DQuat::from_mat3(&self.turn).angle_between(DQuat::from_mat3(&o.turn)).to_degrees()
    }
    /// The picture's height in degrees.
    pub fn degrees(&self) -> f64 {
        2.0 * (self.lens / 2.0).atan().to_degrees()
    }
}
