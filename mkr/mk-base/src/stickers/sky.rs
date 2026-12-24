//! The sky's kit: a paper dart, a bird on a wire, a bird flying at us, a cumulus, a sun, a kite, a balloon, a shooting
//! star and a feather.

use super::Role::*;
use super::own::puffy;
use super::*;

/// Feathers fanned from `root`: a pointed oval per (degrees out from straight up, clockwise; length), the first under
/// the next.
fn fan<const N: usize>(s: &mut Sheet, root: DVec2, feathers: [(f64, f64); N], half: f64, role: Role, width: f64) {
    for (a, length) in feathers {
        s.drawn(role, moved(turned(ellipse(0.0, -length / 2.0, half, length / 2.0, 36), -a), root), width);
    }
}

/// A folded dart in three-quarter view, flying up and to the right away from us: its far wing, the keel under it, the
/// near wing with a stripe across it, the folds creased; a dashed swoop behind it.
pub fn plane() -> Sheet {
    let [e, yaw, dih] = [40.0f64, 35.0, 15.0].map(f64::to_radians); // seen from above, the nose turned away
    let (span, deep) = (0.52, 0.3); // a wing's span, the keel's depth at the tail
    // the dart's frame (x to the nose, y left, z up) on screen
    let seen = |[x, y, z]: [f64; 3]| {
        v(x * yaw.cos() - y * yaw.sin(), -((x * yaw.sin() + y * yaw.cos()) * e.sin() + z * e.cos()))
    };
    let of = |p: &[[f64; 3]]| p.iter().map(|p| seen(*p)).collect::<Points>();
    // wing k's leading edge, x along the dart (tail 0, nose 1)
    let edge = |x: f64, k: f64| [x, k * span * dih.cos() * (1.0 - x), span * dih.sin() * (1.0 - x)];
    let (nose, tail) = ([1.0, 0.0, 0.0], [0.0; 3]);
    let back = seen(tail);
    let swoop = curve(back + v(-0.03, 0.05), back + v(-0.22, 0.28), back + v(-0.48, 0.16), 31);
    let mut s = Sheet::default();
    for i in [5, 14, 23] {
        s.line(Ink, swoop[i..i + 6].to_vec(), 0.024);
    }
    s.drawn(Light, of(&[nose, tail, edge(0.0, 1.0)]), PEN); // the far wing, the keel: behind
    s.line(Dark, of(&[[0.85, 0.0, 0.0], edge(0.06, 0.5)]), 0.014);
    s.drawn(Dark, of(&[nose, tail, [0.08, 0.0, -deep]]), PEN);
    let wing = of(&[nose, tail, edge(0.0, -1.0)]);
    let round = closed(&wing);
    s.fill(Main, wing);
    s.fill(Accent, of(&[[0.1, 0.0, 0.0], edge(0.1, -1.0), edge(0.2, -1.0), [0.2, 0.0, 0.0]]));
    s.line(Ink, round, PEN);
    s.line(Dark, of(&[[0.85, 0.0, 0.0], edge(0.06, -0.5)]), 0.014);
    s.tilted(15.0).centred()
}

/// Round and little, perched on a wire, from the side: its tail fanned up behind, its belly pale, a wing folded on its
/// side, a beak, an eye with a glint, a tuft on its head; its legs down to the wire, its toes round it.
pub fn bird() -> Sheet {
    let mut s = Sheet::default();
    s.line(Ink, curve(v(-0.5, 0.37), v(0.0, 0.42), v(0.5, 0.35), 24), 0.04);
    fan(&mut s, v(-0.2, 0.04), [(-58.0, 0.3), (-76.0, 0.33), (-94.0, 0.27)], 0.055, Dark, 0.018);
    for x in [-0.04, 0.09] {
        let (hip, foot) = ([x, 0.2], [x + 0.01, 0.37]);
        let toes = curve(v(x - 0.045, 0.41), v(x - 0.005, 0.33), v(x + 0.06, 0.39), 8);
        s.dash(Ink, hip, foot, 0.046);
        s.dash(Accent, hip, foot, 0.02);
        s.line(Ink, toes.clone(), 0.04);
        s.line(Accent, toes[1..7].to_vec(), 0.016);
    }
    s.line(Ink, curve(v(0.02, -0.25), v(0.0, -0.36), v(0.07, -0.37), 8), 0.022); // its tuft
    s.line(Ink, curve(v(0.06, -0.25), v(0.09, -0.33), v(0.14, -0.31), 8), 0.022);
    s.drawn(Main, ellipse(0.0, 0.0, 0.29, 0.26, 72), PEN);
    s.fill(Light, oval(0.1, 0.1, 0.16, 0.12, -25.0, 48));
    s.drawn(Accent, rounded(&pts([[0.26, -0.11], [0.4, -0.05], [0.27, 0.0]]), 0.02), 0.016);
    let mut wing = cubic(v(0.05, -0.03), v(-0.04, -0.12), v(-0.22, -0.06), v(-0.34, 0.1), 18);
    wing.extend_from_slice(&cubic(v(-0.34, 0.1), v(-0.2, 0.16), v(-0.04, 0.14), v(0.05, -0.03), 16)[1..15]);
    s.drawn(Dark, wing, 0.018);
    s.line(Light, cubic(v(-0.02, 0.07), v(-0.1, 0.1), v(-0.18, 0.1), v(-0.25, 0.07), 10), 0.016);
    s.fill(Ink, ellipse(0.155, -0.1, 0.033, 0.038, 20));
    s.fill(Paper, ellipse(0.145, -0.113, 0.012, 0.012, 10));
    s.fill(Light, ellipse(0.2, -0.02, 0.04, 0.025, 16));
    s.line(Light, arc(0.0, 0.0, 0.22, 0.19, 205.0, 250.0, 12), 0.03);
    s
}

/// Flying at us, its wings raised in a V, each a fan of feathers; its tail fanned under it, its feet tucked.
pub fn bird_up() -> Sheet {
    let mut wings = Sheet::default();
    fan(&mut wings, v(0.11, 0.06), [(64.0, 0.3), (47.0, 0.4), (31.0, 0.44), (16.0, 0.38)], 0.066, Main, 0.018);
    let mut s = Sheet::default();
    for k in [-1.0, 1.0] {
        s.dash(Ink, [0.05 * k, 0.26], [0.07 * k, 0.33], 0.042);
        s.dash(Accent, [0.05 * k, 0.26], [0.07 * k, 0.33], 0.018);
    }
    fan(&mut s, v(0.0, 0.2), [(160.0, 0.16), (180.0, 0.18), (200.0, 0.16)], 0.04, Dark, 0.016);
    s.join(wings.mirrored());
    s.drawn(Main, ellipse(0.0, 0.09, 0.17, 0.2, 64), PEN);
    s.fill(Light, ellipse(0.0, 0.16, 0.11, 0.1, 40));
    for k in [-1.0, 1.0] {
        s.fill(Ink, ellipse(0.065 * k, 0.0, 0.026, 0.03, 16)); // an eye, a glint in it, a cheek
        s.fill(Paper, ellipse(0.065 * k - 0.008, -0.01, 0.009, 0.009, 10));
        s.fill(Light, ellipse(0.105 * k, 0.05, 0.032, 0.02, 14));
    }
    s.drawn(Accent, rounded(&pts([[-0.035, 0.035], [0.035, 0.035], [0.0, 0.1]]), 0.012), 0.014);
    s
}

/// Heaped up in puffs on a flat foot, no face: a shine on its top puff, the others' tops lit.
pub fn cumulus() -> Sheet {
    const PUFFS: [[f64; 3]; 6] =
        [[-0.38, 0.14, 0.12], [-0.24, 0.0, 0.17], [-0.03, -0.17, 0.22], [0.17, -0.21, 0.15], [0.29, -0.02, 0.17], [0.41, 0.14, 0.11]];
    let foot = 0.28;
    let mut bumps: Vec<[f64; 4]> = PUFFS.iter().map(|&[x, y, r]| [x, y, r, r]).collect();
    bumps.push([0.01, 0.18, 0.47, 0.12]);
    let mut s = Sheet::default();
    s.drawn(Main, billow(&bumps, v(0.0, 0.1), Some(foot)), PEN);
    s.line(Light, arc(-0.03, -0.17, 0.16, 0.16, 200.0, 255.0, 14), 0.034);
    s.fill(Paper, ellipse(-0.13, -0.3, 0.022, 0.022, 12));
    for (i, a) in [(0, 200.0), (1, 200.0), (3, 250.0), (4, 250.0), (5, 250.0)] {
        let [x, y, r] = PUFFS[i];
        s.line(Light, arc(x, y, 0.7 * r, 0.7 * r, a, a + 40.0, 10), 0.026);
    }
    s.dash(Light, [-0.26, foot - 0.055], [0.26, foot - 0.055], 0.026);
    s.centred()
}

/// Its rays round it long and short in turn, a shine on it and a glint.
pub fn sun() -> Sheet {
    let mut s = Sheet::default();
    for j in 0..12 {
        let ray = rect(-0.036, if j % 2 == 0 { -0.5 } else { -0.44 }, 0.036, -0.35, 0.036);
        s.drawn(Accent, turned(ray, 30.0 * j as f64), 0.018);
    }
    s.drawn(Main, ellipse(0.0, 0.0, 0.3, 0.3, 80), PEN);
    s.line(Light, arc(0.0, 0.0, 0.21, 0.21, 200.0, 250.0, 14), 0.036);
    s.fill(Paper, ellipse(-0.09, -0.17, 0.024, 0.024, 12));
    s
}

/// A bow tied on a string at c, turned `a` degrees, its loops k out each side.
fn bow(s: &mut Sheet, c: DVec2, a: f64, k: f64) {
    let right = rounded(&pts([[0.0, 0.0], [k, -0.65 * k], [k, 0.65 * k]]), 0.3 * k);
    let left = flipped(&right).collect();
    for side in [left, right] {
        s.drawn(Accent, moved(turned(side, a), c), 0.014);
    }
    s.drawn(Accent, ellipse(c.x, c.y, 0.28 * k, 0.28 * k, 14), 0.012);
}

/// A diamond: four panels in two colours, its cross-spars, its tail swinging down with bows on it.
pub fn kite() -> Sheet {
    let [top, left, right, foot] = [v(0.0, -0.52), v(-0.33, -0.2), v(0.33, -0.2), v(0.0, 0.32)];
    let cross = v(0.0, -0.2);
    let tail = cubic(foot, v(0.06, 0.48), v(-0.22, 0.46), v(-0.24, 0.66), 31);
    let mut s = Sheet::default();
    s.line(Ink, tail.clone(), 0.024);
    for i in [10, 22] {
        let d = tail[i + 1] - tail[i - 1];
        bow(&mut s, tail[i], d.x.atan2(d.y).to_degrees(), 0.085);
    }
    for (role, panel) in [(Main, [top, left, cross]), (Light, [top, cross, right]), (Light, [left, foot, cross]), (Main, [cross, foot, right])] {
        s.fill(role, panel.into());
    }
    s.line(Dark, vec![top + v(0.0, 0.04), foot - v(0.0, 0.04)], 0.02);
    s.line(Dark, vec![left + v(0.04, 0.0), right - v(0.04, 0.0)], 0.02);
    s.line(Ink, closed(&[top, left, foot, right]), 0.022);
    s.line(Light, vec![top + v(-0.07, 0.12), top + v(-0.17, 0.27)], 0.03);
    s.tilted(-18.0)
}

/// A round toy balloon, its knot under it, a shine on it and its string waving down.
pub fn balloon() -> Sheet {
    let mut s = Sheet::default();
    s.line(Ink, cubic(v(0.0, 0.24), v(0.12, 0.36), v(-0.12, 0.46), v(0.03, 0.62), 32), 0.022);
    s.drawn(Main, rounded(&pts([[0.0, 0.15], [0.06, 0.26], [-0.06, 0.26]]), 0.018), 0.018);
    let body = linspace_open(0.0, TAU, 96).into_iter().map(|t| {
        let y = -t.cos();
        v(0.3 * t.sin() * (1.0 - 0.12 * y.clamp(0.0, 1.0)), -0.16 + 0.34 * y)
    });
    s.drawn(Main, body.collect(), PEN);
    s.fill(Paper, oval(-0.13, -0.27, 0.045, 0.09, -28.0, 24));
    s.fill(Paper, ellipse(-0.17, -0.12, 0.018, 0.018, 12));
    s.line(Light, arc(0.0, -0.16, 0.24, 0.27, 20.0, 70.0, 14), 0.03);
    s.tilted(-8.0)
}

/// A puffy five-pointed star shooting up and to the right, three streaks trailing behind it, a spark by it.
pub fn shooting_star() -> Sheet {
    let head = v(0.2, -0.2);
    let (back, side) = (v(-0.82, 0.57), v(0.57, 0.82)); // behind its flight; across it, down
    let mut s = Sheet::default();
    for (off, length, role) in [(-0.11, 0.5, Light), (0.0, 0.74, Accent), (0.11, 0.48, Main)] {
        let p0 = head + side * off;
        let spine = curve(p0, p0 + back * 0.5 * length + side * 0.06, p0 + back * length, 20);
        s.line(Ink, spine.clone(), 0.076);
        s.line(role, spine, 0.04);
    }
    s.drawn(Main, moved(turned(puffy(0.28, 0.14, 0.032), -14.0), head), PEN);
    s.fill(Light, oval(head.x - 0.05, head.y - 0.06, 0.025, 0.055, -30.0, 20));
    s.drawn(Main, twinkle(-0.22, -0.3, 0.085), 0.014);
    s.centred()
}

/// Its vane round the shaft, wider on one side and split three times, its barbs drawn; the quill below and wisps of
/// down at the vane's foot.
pub fn feather() -> Sheet {
    let mut vane = smooth(&pts([
        [0.0, 0.3], [0.13, 0.2], [0.19, -0.02], [0.16, -0.26], [0.08, -0.43], [0.0, -0.49], [-0.07, -0.42], [-0.12, -0.25], [-0.13, 0.0],
        [-0.08, 0.2],
    ]), 12);
    let shaft_x = |y: f64| 0.02 * (0.3 - y) / 0.8; // the shaft leans a little to the right as it goes up
    for i in [24, 34, 92] {
        let y = vane[i].y; // a split, cut in toward the shaft and down
        let at = vane[i];
        vane[i] = at + (v(shaft_x(y), y + 0.07) - at) * 0.55;
    }
    let mut left: Points = vane.iter().copied().filter(|p| p.x < shaft_x(p.y)).collect(); // the left of the vane, paler
    left.push(v(shaft_x(0.3), 0.3));
    let round = closed(&vane);
    let mut s = Sheet::default();
    s.fill(Main, vane);
    s.fill(Light, left);
    for y in linspace(0.16, -0.3, 6) {
        for (k, reach) in [(1.0, 0.13), (-1.0, 0.09)] {
            let short = 1.0 - ((y + 0.1) / 0.42).powi(2); // a barb, out and up from the shaft
            s.dash(Dark, [shaft_x(y), y], [shaft_x(y) + k * reach * short, y - 0.09 * short], 0.012);
        }
    }
    s.line(Ink, round, 0.022);
    for k in [-1.0, 1.0] {
        for (y, c, tip) in [(0.27, [0.06, 0.31], [0.11, 0.29]), (0.31, [0.05, 0.37], [0.1, 0.36])] {
            let wisp = curve(v(shaft_x(y) + 0.01 * k, y), v(c[0] * k, c[1]), v(tip[0] * k, tip[1]), 10);
            s.line(Ink, wisp.clone(), 0.032);
            s.line(Light, wisp[2..9].to_vec(), 0.012);
        }
    }
    let shaft = cubic(v(0.0, 0.5), v(0.0, 0.3), v(0.01, -0.1), v(shaft_x(-0.44), -0.44), 24);
    s.line(Ink, shaft.clone(), 0.04);
    s.line(Paper, shaft[2..22].to_vec(), 0.015);
    s.tilted(-32.0)
}
