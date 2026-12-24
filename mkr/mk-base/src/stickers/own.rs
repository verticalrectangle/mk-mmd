//! The first kit: clover, flower, heart, star, butterfly, moon, rabbit, carrot, dango, daisy, cassette, pedal, cherry,
//! book, teacup, potion, pick, note, sparkle, cloud, strawberry.

use super::Role::*;
use super::*;

/// Points and their mirror images back: the outline of a thing drawn from its top, `half` down its right side.
fn both(top: [f64; 2], half: &[[f64; 2]], foot: [f64; 2]) -> Points {
    let half: Points = half.iter().map(|p| DVec2::from(*p)).collect();
    let mut p = vec![DVec2::from(top)];
    p.extend(&half);
    p.push(DVec2::from(foot));
    p.extend(flipped(&half).rev());
    p
}

pub fn clover() -> Sheet {
    // a heart, its point in
    let half = [[0.05, -0.06], [0.12, -0.15], [0.17, -0.25], [0.175, -0.32], [0.14, -0.385], [0.08, -0.405], [0.03, -0.375]];
    let leaf = moved(smooth(&both([0.0, 0.0], &half, [0.0, -0.33]), 8), v(0.0, -0.035));
    let mut s = Sheet::default();
    s.line(Dark, curve(v(0.0, 0.0), v(0.02, 0.42), v(0.17, 0.62), 16), 0.055); // out through the gap under the leaves
    const TURNS: [f64; 4] = [45.0, 135.0, 225.0, 315.0];
    for a in TURNS {
        s.fill(Main, turned(leaf.clone(), a));
    }
    for a in TURNS {
        s.line(Dark, turned(pts([[0.0, -0.08], [0.0, -0.31]]), a), 0.014);
        s.line(Light, turned(pts([[-0.085, -0.28], [0.0, -0.21], [0.085, -0.28]]), a), 0.03);
    }
    s.fill(Dark, ellipse(0.0, 0.0, 0.04, 0.04, 48));
    s
}

/// Five dots round a heart, `r` out from its middle.
fn dots(s: &mut Sheet, role: Role, r: f64, from: f64, size: f64, n: usize) {
    for j in 0..5 {
        let (sin, cos) = (72.0 * j as f64 + from).to_radians().sin_cos();
        s.fill(role, ellipse(r * sin, -r * cos, size, size, n));
    }
}

pub fn flower() -> Sheet {
    let mut s = Sheet::default();
    for j in 0..6 {
        s.fill(Main, turned(ellipse(0.0, -0.27, 0.165, 0.25, 48), 60.0 * j as f64));
    }
    for j in 0..6 {
        s.fill(Light, turned(ellipse(0.0, -0.33, 0.06, 0.13, 48), 60.0 * j as f64));
    }
    s.fill(Accent, ellipse(0.0, 0.0, 0.17, 0.17, 48));
    dots(&mut s, AccentDark, 0.1, 20.0, 0.026, 16);
    s
}

/// A puffy five-pointed star, its points rounded.
pub(super) fn puffy(out: f64, inner: f64, r: f64) -> Points {
    let p: Points = (0..10).map(|i| {
        let (sin, cos) = (i as f64 * 36.0).to_radians().sin_cos();
        let d = if i % 2 == 0 { out } else { inner };
        v(d * sin, -d * cos)
    }).collect();
    rounded(&p, r)
}

pub fn star() -> Sheet {
    let mut s = Sheet::default();
    s.fill(Main, puffy(0.5, 0.25, 0.055));
    s.fill(Light, oval(-0.08, -0.13, 0.05, 0.1, -30.0, 24));
    s
}

pub fn heart_parts() -> Sheet {
    let mut s = Sheet::default();
    s.fill(Main, heart());
    s.fill(Light, oval(-0.24, -0.14, 0.06, 0.11, -35.0, 24));
    s
}

/// A polygon shrunk `k` times about its points' mean.
fn inset(p: &[DVec2], k: f64) -> Points {
    let c = p.iter().sum::<DVec2>() / p.len() as f64;
    p.iter().map(|p| c + (p - c) * k).collect()
}

pub fn butterfly() -> Sheet {
    let fore = smooth(&pts([[0.03, -0.06], [0.1, -0.22], [0.25, -0.37], [0.43, -0.42], [0.48, -0.31], [0.42, -0.13], [0.28, -0.03], [0.12, 0.0]]), 12);
    let hind = smooth(&pts([[0.03, 0.01], [0.18, 0.03], [0.33, 0.09], [0.38, 0.21], [0.32, 0.34], [0.2, 0.39], [0.09, 0.33], [0.03, 0.18]]), 12);
    let mut s = Sheet::default();
    let inner = [inset(&fore, 0.8), inset(&hind, 0.78)];
    s.fill(Dark, fore);
    s.fill(Dark, hind);
    inner.into_iter().for_each(|p| s.fill(Main, p));
    s.fill(Accent, oval(0.26, -0.2, 0.05, 0.04, -30.0, 24));
    s.fill(Accent, ellipse(0.24, 0.22, 0.065, 0.065, 32));
    s.fill(Ink, ellipse(0.24, 0.22, 0.028, 0.028, 20));
    for [x, y] in [[0.43, -0.33], [0.4, -0.24], [0.36, -0.15]] {
        s.fill(Light, ellipse(x, y, 0.022, 0.022, 16));
    }
    s.line(Ink, pts([[0.008, -0.2], [0.06, -0.33], [0.13, -0.42]]), 0.014);
    s.fill(Ink, ellipse(0.13, -0.42, 0.022, 0.022, 16));
    let mut s = s.mirrored();
    s.fill(Ink, ellipse(0.0, 0.03, 0.036, 0.2, 32));
    s.fill(Ink, ellipse(0.0, -0.19, 0.042, 0.04, 24));
    s
}

/// A crescent moon, its disc 1 wide about (0, 0), its horns to the right.
fn crescent() -> Points {
    let (d, r) = (0.2, 0.41); // the bite out of the disc: a circle r wide, d to the right
    let x: f64 = (d * d + 0.25 - r * r) / (2.0 * d);
    let y = (0.25 - x * x).sqrt(); // the horns: where the two circles cross
    let (a, b) = (y.atan2(x), y.atan2(x - d));
    let mut p: Points = linspace(a, TAU - a, 56).into_iter().map(|t| 0.5 * v(t.cos(), t.sin())).collect();
    let back = linspace(TAU - b, b, 44);
    p.extend(back[1..43].iter().map(|t| v(d + r * t.cos(), r * t.sin())));
    p
}

pub fn moon() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Main, crescent(), PEN);
    s.line(Light, arc(0.0, 0.0, 0.44, 0.44, 195.0, 250.0, 16), 0.03);
    s.line(Ink, curve(v(-0.43, 0.0), v(-0.375, 0.07), v(-0.32, 0.0), 16), 0.02); // its eye, shut
    s.fill(Accent, ellipse(-0.37, 0.13, 0.05, 0.032, 24));
    s.tilted(24.0)
}

pub fn book() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Accent, pts([[0.1, 0.4], [0.21, 0.4], [0.21, 0.64], [0.155, 0.585], [0.1, 0.64]]), 0.016); // its bookmark
    s.drawn(Paper, rect(-0.27, -0.38, 0.41, 0.5, 0.04), 0.016); // the pages, under the cover
    for y in [-0.2, 0.0, 0.2] {
        s.dash(Ink, [0.35, y], [0.4, y], 0.008);
    }
    s.drawn(Main, rect(-0.37, -0.46, 0.33, 0.43, 0.05), PEN);
    s.dash(Dark, [-0.26, -0.44], [-0.26, 0.41], 0.026); // the spine's hinge
    s.drawn(Accent, moved(turned(scaled(crescent(), 0.3), 30.0), v(0.05, -0.12)), 0.014); // a moon on its cover
    s.dash(Light, [-0.1, 0.17], [0.2, 0.17], 0.024); // and its title
    s.dash(Light, [-0.04, 0.25], [0.14, 0.25], 0.024);
    s.tilted(10.0)
}

pub fn teacup() -> Sheet {
    let mut s = Sheet::default();
    let handle = arc(0.27, 0.1, 0.1, 0.105, -100.0, 130.0, 32); // its ends behind the cup
    s.drawn(Paper, ellipse(0.0, 0.31, 0.43, 0.075, 56), PEN); // the saucer
    s.line(Ink, handle.clone(), 0.082);
    s.line(Paper, handle, 0.038);
    let mut cup = curve(v(0.28, -0.06), v(0.275, 0.27), v(0.07, 0.29), 16);
    let left: Points = flipped(&cup).rev().collect();
    cup.extend(left);
    s.drawn(Paper, cup, PEN);
    s.drawn(Main, ellipse(0.0, -0.06, 0.28, 0.055, 48), 0.016); // the tea
    for x in [-0.13, 0.0, 0.13] {
        s.fill(Accent, ellipse(x, 0.11 - 0.9 * x * x, 0.022, 0.022, 14));
    }
    let ys = linspace(-0.2, -0.47, 24);
    for (x, k) in [(-0.08, 1.0), (0.09, -1.0)] {
        s.line(Light, along(&ys, |y| x + 0.035 * k * ((y + 0.2) * 23.0).sin()), 0.03); // a wisp of steam
    }
    s
}

pub fn potion() -> Sheet {
    let (level, r, cy, lean): (f64, f64, f64, f64) = (0.14, 0.3, 0.18, 14.0); // the liquid's surface, the bulb, the lean
    let mut s = Sheet::default();
    s.drawn(Accent, rect(-0.07, -0.49, 0.07, -0.36, 0.025), 0.016); // the cork
    s.drawn(Paper, rect(-0.09, -0.32, 0.09, 0.0, 0.01), PEN); // the neck
    s.drawn(Paper, ellipse(0.0, cy, r, r, 64), PEN);
    s.fill(Paper, rect(-0.078, -0.16, 0.078, -0.06, 0.005)); // the neck opens into the bulb
    s.drawn(Paper, rect(-0.13, -0.38, 0.13, -0.3, 0.03), PEN); // its lip
    let a = ((level - cy) / (r - PEN)).asin();
    let inside: Points = linspace(a, PI - a, 40).into_iter().map(|t| (r - PEN) * v(t.cos(), t.sin())).collect();
    let liquid = moved(turned(inside, lean), v(0.0, cy)); // level as the flask leans
    let surface = vec![liquid[0], liquid[39]];
    s.fill(Main, liquid);
    s.line(Dark, surface, 0.016);
    for [x, y, k] in [[-0.1, 0.3, 0.03], [0.07, 0.24, 0.02], [0.02, 0.38, 0.016]] {
        s.fill(Paper, ellipse(x, y, k, k, 14));
    }
    s.fill(Accent, ellipse(0.04, 0.02, 0.022, 0.022, 14)); // a bubble on its way up
    s.line(Light, arc(0.0, cy, 0.23, 0.23, 200.0, 245.0, 12), 0.03);
    s.tilted(-lean)
}

pub fn rabbit() -> Sheet {
    let mut s = Sheet::default();
    for k in [-1.0, 1.0] {
        // the ears behind the head, their insides in the colour
        let put = |p: Points| moved(turned(p, -9.0 * k), v(0.15 * k, -0.24));
        s.drawn(Paper, put(ellipse(0.0, 0.0, 0.1, 0.3, 48)), PEN);
        s.fill(Main, put(ellipse(0.0, 0.03, 0.045, 0.2, 32)));
    }
    s.drawn(Paper, ellipse(0.0, 0.2, 0.31, 0.25, 64), PEN);
    for k in [-1.0, 1.0] {
        s.fill(Accent, ellipse(0.125 * k, 0.16, 0.034, 0.044, 24)); // an eye, a glint in it, a cheek
        s.fill(Paper, ellipse(0.125 * k - 0.012, 0.145, 0.012, 0.012, 12));
        s.fill(Light, ellipse(0.215 * k, 0.26, 0.05, 0.03, 24));
    }
    s.fill(Main, ellipse(0.0, 0.235, 0.028, 0.02, 16));
    s.line(Ink, pts([[-0.05, 0.3], [-0.025, 0.315], [0.0, 0.285], [0.025, 0.315], [0.05, 0.3]]), 0.014);
    s
}

pub fn carrot() -> Sheet {
    let mut s = Sheet::default();
    for a in [-32.0, 32.0, 0.0] {
        s.drawn(Accent, moved(turned(ellipse(0.0, -0.17, 0.05, 0.15, 32), -a), v(0.0, -0.2)), PEN); // a leaf
    }
    let root = [[-0.13, -0.2], [0.0, -0.25], [0.13, -0.2], [0.115, 0.0], [0.055, 0.3], [0.0, 0.47], [-0.055, 0.3], [-0.115, 0.0]];
    s.drawn(Main, smooth(&pts(root), 8), PEN);
    s.dash(Dark, [-0.11, -0.07], [-0.03, -0.055], 0.016);
    s.dash(Dark, [0.1, 0.07], [0.035, 0.085], 0.016);
    s.dash(Dark, [-0.06, 0.22], [-0.005, 0.235], 0.016);
    s.fill(Light, oval(-0.055, -0.12, 0.018, 0.06, 4.0, 20));
    s.tilted(-28.0)
}

pub fn dango() -> Sheet {
    let mut s = Sheet::default();
    s.dash(Ink, [0.0, -0.29], [0.0, 0.68], 0.03); // the stick, its tip inside the top one
    for (y, role) in [(-0.29, Main), (0.0, Paper), (0.29, Accent)] {
        s.drawn(role, ellipse(0.0, y, 0.16, 0.15, 40), PEN);
        s.fill(Paper, oval(-0.065, y - 0.06, 0.03, 0.045, 35.0, 16));
    }
    s.tilted(-24.0)
}

pub fn daisy() -> Sheet {
    let mut s = Sheet::default();
    for j in 0..10 {
        s.drawn(Paper, turned(ellipse(0.0, -0.3, 0.083, 0.2, 32), 36.0 * j as f64), 0.018);
    }
    s.drawn(Main, ellipse(0.0, 0.0, 0.15, 0.15, 40), 0.018);
    dots(&mut s, Dark, 0.07, 15.0, 0.018, 12);
    s
}

pub fn cassette() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Main, rect(-0.5, -0.32, 0.5, 0.32, 0.055), PEN);
    s.drawn(Paper, rect(-0.42, -0.25, 0.42, 0.1, 0.03), 0.016);
    s.dash(Accent, [-0.35, -0.185], [0.35, -0.185], 0.036); // the label's stripe
    s.fill(Ink, rect(-0.27, -0.115, 0.27, 0.045, 0.045)); // the window
    for k in [-1.0, 1.0] {
        s.fill(Paper, ellipse(0.15 * k, -0.035, 0.056, 0.056, 28)); // a reel
        s.fill(Ink, ellipse(0.15 * k, -0.035, 0.022, 0.022, 14));
    }
    s.drawn(Dark, pts([[-0.3, 0.32], [-0.24, 0.17], [0.24, 0.17], [0.3, 0.32]]), 0.016);
    for k in [-1.0, 1.0] {
        s.fill(Ink, ellipse(0.12 * k, 0.25, 0.022, 0.022, 14));
    }
    for [x, y] in [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]] {
        s.fill(Dark, ellipse(0.445 * x, 0.265 * y, 0.017, 0.017, 12));
    }
    s
}

pub fn pedal() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Dark, rect(-0.38, -0.02, -0.27, 0.1, 0.02), 0.016); // the jacks, out of its sides
    s.drawn(Dark, rect(0.27, -0.02, 0.38, 0.1, 0.02), 0.016);
    let body = rounded(&pts([[-0.27, -0.5], [0.27, -0.5], [0.32, 0.5], [-0.32, 0.5]]), 0.07);
    let round = closed(&body);
    s.drawn(Main, body, PEN);
    for (x, a) in [(-0.16, -40.0f64), (0.0, 10.0), (0.16, 55.0)] {
        let (sin, cos) = a.to_radians().sin_cos(); // three knobs, each turned its own way
        s.fill(Ink, ellipse(x, -0.36, 0.062, 0.062, 28));
        s.dash(Paper, [x, -0.36], [x + 0.05 * sin, -0.36 - 0.05 * cos], 0.018);
    }
    s.fill(Paper, pts([[-0.283, -0.22], [0.283, -0.22], [0.294, -0.02], [-0.294, -0.02]])); // its label
    s.dash(Ink, [-0.283, -0.22], [0.283, -0.22], 0.014);
    s.dash(Ink, [0.294, -0.02], [-0.294, -0.02], 0.014);
    s.line(Accent, linspace(-0.2, 0.2, 41).into_iter().map(|x| v(x, -0.12 + 0.05 * ((x + 0.2) / 0.4 * 4.0 * PI).sin())).collect(), 0.024);
    s.drawn(Accent, ellipse(0.0, 0.07, 0.026, 0.026, 16), 0.012); // the lamp
    s.drawn(Light, ellipse(0.0, 0.29, 0.11, 0.11, 40), 0.016); // the switch
    s.drawn(Paper, ellipse(0.0, 0.29, 0.062, 0.062, 28), 0.014);
    s.line(Ink, round, PEN);
    s
}

pub fn cherry() -> Sheet {
    let mut s = Sheet::default();
    let top = v(0.04, -0.44);
    s.line(AccentDark, curve(top, v(-0.2, -0.2), v(-0.21, 0.06), 16), 0.03);
    s.line(AccentDark, curve(top, v(0.2, -0.2), v(0.23, 0.13), 16), 0.03);
    let leaf = [[0.04, -0.44], [0.16, -0.54], [0.33, -0.55], [0.46, -0.47], [0.33, -0.39], [0.17, -0.39]];
    s.drawn(Accent, smooth(&pts(leaf), 8), 0.018);
    s.dash(AccentDark, [0.06, -0.445], [0.4, -0.47], 0.014);
    for [x, y, r] in [[-0.21, 0.24, 0.21], [0.24, 0.3, 0.2]] {
        s.drawn(Main, ellipse(x, y, r, r * 0.96, 48), PEN);
        s.fill(Light, oval(x - 0.08, y - 0.08, 0.035, 0.06, 40.0, 20));
    }
    s
}

pub fn pick() -> Sheet {
    let mut s = Sheet::default();
    let body = both([0.0, -0.44], &[[0.3, -0.43], [0.45, -0.3], [0.4, -0.06], [0.2, 0.26]], [0.0, 0.47]);
    s.drawn(Main, smooth(&body, 10), PEN); // point down
    s.drawn(Accent, moved(scaled(heart(), 0.26), v(0.0, -0.1)), 0.016); // a heart printed on it
    s.line(Light, arc(0.02, -0.02, 0.36, 0.36, 200.0, 245.0, 14), 0.03);
    s.tilted(-12.0)
}

pub fn note() -> Sheet {
    let mut s = Sheet::default();
    for [x, y0, y1] in [[-0.145, 0.27, -0.3], [0.355, 0.15, -0.42]] {
        s.drawn(Main, rect(x - 0.035, y1, x + 0.035, y0, 0.015), 0.016); // a stem
    }
    s.drawn(Main, pts([[-0.18, -0.34], [0.39, -0.48], [0.39, -0.33], [-0.18, -0.19]]), PEN); // the beam
    for [x, y] in [[-0.28, 0.32], [0.22, 0.2]] {
        s.drawn(Main, oval(x, y, 0.165, 0.12, 20.0, 40), PEN); // a head
        s.fill(Light, oval(x - 0.05, y - 0.035, 0.05, 0.025, 20.0, 16));
    }
    s.tilted(8.0)
}

pub fn sparkle() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Main, twinkle(-0.08, 0.04, 0.46), PEN);
    s.drawn(Accent, twinkle(0.31, -0.3, 0.16), 0.016);
    s.drawn(Light, ellipse(0.3, 0.33, 0.055, 0.055, 20), 0.016);
    s.fill(Light, oval(-0.14, -0.06, 0.03, 0.09, -20.0, 16));
    s
}

/// A puffy cloud with a flat foot, a face and blushing cheeks.
pub fn cloud() -> Sheet {
    let bumps = [
        [-0.3, 0.06, 0.2, 0.2], [-0.1, -0.09, 0.25, 0.25], [0.16, -0.07, 0.22, 0.22], [0.33, 0.08, 0.17, 0.17], [0.0, 0.16, 0.43, 0.13],
    ];
    let mut s = Sheet::default();
    s.drawn(Main, billow(&bumps, v(0.0, 0.05), None), PEN);
    s.line(Light, arc(-0.1, -0.09, 0.17, 0.17, 205.0, 260.0, 12), 0.03);
    for k in [-1.0, 1.0] {
        s.fill(Ink, ellipse(0.09 * k, 0.07, 0.024, 0.032, 16));
        s.fill(Accent, ellipse(0.19 * k, 0.13, 0.045, 0.026, 16));
    }
    s.line(Ink, curve(v(-0.04, 0.12), v(0.0, 0.16), v(0.04, 0.12), 8), 0.014);
    s
}

pub fn strawberry() -> Sheet {
    let mut s = Sheet::default();
    let berry = both([0.0, -0.27], &[[0.24, -0.3], [0.38, -0.17], [0.34, 0.07], [0.2, 0.31]], [0.0, 0.47]);
    s.drawn(Main, smooth(&berry, 10), PEN);
    let seeds: [[f64; 2]; 10] = [
        [-0.2, -0.12], [0.0, -0.1], [0.2, -0.12], [-0.24, 0.07], [-0.08, 0.06], [0.08, 0.06], [0.24, 0.07], [-0.14, 0.23], [0.14, 0.23],
        [0.0, 0.36],
    ];
    for [x, y] in seeds {
        let lean = if x == 0.0 { 0.0 } else { -15.0 * x.signum() };
        s.fill(Light, oval(x, y, 0.018, 0.03, lean, 12));
    }
    for a in [-105.0, -55.0, 0.0, 55.0, 105.0] {
        s.drawn(Accent, moved(turned(ellipse(0.0, 0.1, 0.052, 0.12, 28), a), v(0.0, -0.29)), 0.016); // a leaf
    }
    s.line(AccentDark, pts([[0.0, -0.3], [0.03, -0.4], [0.07, -0.47]]), 0.04);
    s.tilted(10.0)
}
