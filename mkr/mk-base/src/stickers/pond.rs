//! The pond's kit (a water lily in bloom, a lily pad, a lily's bud, a cattail, a dragonfly, a water drop) and the
//! café's (a croissant, a latte on its saucer seen from above, a sugar cube, an orange slice, a coffee bean).

use super::Role::*;
use super::*;
use crate::np::gradient;

/// A pointed petal or leaf up from (0, 0) to its tip (0, -length), `half` wide each side at `at` of the way.
fn pointed(length: f64, half: f64, at: f64) -> Points {
    let ym = -length * at;
    let mut p = cubic(v(0.0, 0.0), v(-1.3 * half, ym - 0.25 * ym), v(-0.9 * half, ym + 0.55 * (-length - ym)), v(0.0, -length), 14);
    let right: Points = flipped(&p[1..13]).rev().collect();
    p.extend(right);
    p
}

/// A drop: a disc `r` wide about (0, 0) drawn out to a point `tip` above its middle.
fn teardrop(r: f64, tip: f64) -> Points {
    let a = (r / tip).asin(); // where the sides leave the disc, tangent to it
    let mut p: Points = linspace(-a, PI + a, 48).into_iter().map(|t| r * v(t.cos(), t.sin())).collect();
    let end = p[47];
    let side = cubic(end, end + v(0.0, -0.35 * tip), v(0.0, -0.75 * tip), v(0.0, -tip), 12);
    p.extend_from_slice(&side[1..]);
    p.extend(flipped(&side[1..11]).rev());
    p
}

/// A leaf blade along the curve from p0 to p1 pulled toward c, `half` wide each side at its foot and narrowing to a
/// point; and the curve, its midrib.
fn blade(p0: DVec2, c: DVec2, p1: DVec2, half: f64) -> (Points, Points) {
    const N: usize = 24;
    let spine = curve(p0, c, p1, N);
    let dx = gradient(&spine.iter().map(|p| p.x).collect::<Vec<_>>(), 1.0);
    let dy = gradient(&spine.iter().map(|p| p.y).collect::<Vec<_>>(), 1.0);
    let out: Points = linspace(0.0, 1.0, N).into_iter().enumerate().map(|(i, u)| {
        v(-dy[i], dx[i]) / v(dx[i], dy[i]).length() * (half * (1.0 - u).powf(0.6))
    }).collect();
    let mut p: Points = spine.iter().zip(&out).map(|(s, o)| *s + *o).collect();
    p.extend((0..N - 1).rev().map(|i| spine[i] - out[i]));
    (p, spine)
}

/// Seen from the side and above: the outer row of pointed petals fanned out behind and lying out toward us, a paler
/// inner row standing round the gold heart.
pub fn lily() -> Sheet {
    let foot = v(0.0, 0.18);
    // a petal from the foot, leaning `a` degrees right of upright
    let petal = |a: f64, length: f64, half: f64, squash: f64| -> Points {
        turned(pointed(length, half, 0.45), -a).into_iter().map(|p| v(p.x, p.y * squash) + foot).collect()
    };
    let mut s = Sheet::default();
    for (a, length) in [(-64.0, 0.44), (64.0, 0.44), (-36.0, 0.5), (36.0, 0.5)] {
        s.drawn(Main, petal(a, length, 0.1, 1.0), 0.018); // the outer row, behind
    }
    for a in [-32.0, 32.0] {
        s.drawn(Light, petal(a, 0.42, 0.075, 1.0), 0.016); // the inner row's sides
    }
    s.drawn(Accent, ellipse(0.0, 0.01, 0.15, 0.1, 40), 0.014); // the heart, its stamens
    for x in linspace(-0.1, 0.1, 7) {
        s.fill(AccentDark, ellipse(x, -0.04 + 2.5 * x * x, 0.016, 0.016, 10));
    }
    s.drawn(Light, moved(petal(0.0, 0.42, 0.066, 1.0), v(0.0, 0.02)), 0.016); // the inner row's middle
    for (a, length) in [(-98.0, 0.42), (98.0, 0.42), (-132.0, 0.34), (132.0, 0.34), (180.0, 0.3)] {
        s.drawn(Main, petal(a, length, 0.1, 0.6), 0.018); // lying toward us
    }
    s.tilted(4.0)
}

/// A round pad, its notch cut in to the middle, its veins out from there, a shine on its rim and dew on it.
pub fn lilypad() -> Sheet {
    let (a0, half) = (58.0f64.to_radians(), 9.0f64.to_radians()); // the notch: its middle (down and right), half its gap
    let mut rim = vec![v(0.03 * a0.cos(), 0.03 * a0.sin())];
    rim.extend(linspace(a0 + half, a0 + TAU - half, 120).into_iter().map(|t| v(0.5 * t.cos(), 0.46 * t.sin())));
    let mut s = Sheet::default();
    s.drawn(Main, rim, PEN);
    for k in 1..7 {
        let a = a0 + TAU * k as f64 / 7.0; // veins round from the notch, bowed a little
        let (u, w) = (v(a.cos(), 0.92 * a.sin()), v(-a.sin(), a.cos()));
        s.line(Light, curve(0.09 * u, 0.23 * u + 0.03 * w, 0.37 * u, 10), 0.024);
    }
    s.line(Light, arc(0.0, 0.0, 0.42, 0.385, 195.0, 245.0, 14), 0.04);
    for [x, y, r] in [[-0.15, 0.17, 0.06], [0.05, -0.24, 0.04]] {
        s.drawn(Light, ellipse(x, y, r, r * 0.92, 24), 0.014); // dew, a glint in it
        s.fill(Paper, ellipse(x - 0.35 * r, y - 0.35 * r, 0.3 * r, 0.3 * r, 12));
    }
    s
}

/// Closed: two petals wrapped round a paler one whose tip peeks out, the sepals cupping them, a short stalk.
pub fn bud() -> Sheet {
    let mut s = Sheet::default();
    let stalk = curve(v(0.0, 0.15), v(0.02, 0.32), v(0.08, 0.42), 16);
    s.line(Ink, stalk.clone(), 0.075);
    s.line(Accent, stalk, 0.035);
    s.drawn(Light, moved(pointed(0.7, 0.18, 0.4), v(0.0, 0.22)), PEN);
    let round = |mut a: Points, b: Points| {
        a.extend_from_slice(&b[1..b.len() - 1]);
        a
    };
    for k in [-1.0, 1.0] {
        let outer = cubic(v(0.0, 0.22), v(0.3 * k, 0.18), v(0.2 * k, -0.2), v(0.03 * k, -0.33), 18); // the right one over
        let inner = cubic(v(0.03 * k, -0.33), v(-0.04 * k, -0.2), v(-0.07 * k, 0.05), v(0.0, 0.22), 16);
        s.drawn(Main, round(outer, inner), PEN);
    }
    for k in [-1.0, 1.0] {
        let out = cubic(v(0.0, 0.25), v(0.2 * k, 0.25), v(0.21 * k, 0.12), v(0.16 * k, 0.04), 14); // a sepal
        let back = cubic(v(0.16 * k, 0.04), v(0.11 * k, 0.1), v(0.05 * k, 0.15), v(-0.02 * k, 0.2), 12);
        s.drawn(Accent, round(out, back), 0.018);
    }
    s.line(Light, arc(0.02, -0.04, 0.17, 0.2, 200.0, 245.0, 12), 0.03);
    s.tilted(-14.0)
}

/// A velvety head on its stalk, the spike above it, a long leaf arching beside it and a short one.
pub fn reed() -> Sheet {
    let foot = 0.38; // where the stalk and the leaves come up
    let mut s = Sheet::default();
    let stalk = curve(v(0.03, foot), v(-0.02, 0.05), v(0.0, -0.3), 16);
    s.line(Ink, stalk.clone(), 0.07);
    s.line(Accent, stalk, 0.034);
    for (p0, c, tip, w) in [
        (v(-0.01, foot), v(-0.06, 0.12), v(-0.24, -0.02), 0.045), (v(0.04, foot), v(0.1, 0.0), v(0.32, -0.3), 0.055),
    ] {
        let (leaf, spine) = blade(p0, c, tip, w);
        s.drawn(Accent, leaf, 0.018);
        s.line(AccentDark, spine[2..20].to_vec(), 0.014);
    }
    s.dash(Ink, [0.0, -0.36], [0.01, -0.5], 0.03); // the spike
    s.drawn(Main, rect(-0.1, -0.38, 0.1, 0.07, 0.1), PEN);
    s.dash(Light, [-0.05, -0.29], [-0.05, -0.03], 0.035);
    s.dash(Dark, [0.055, -0.22], [0.055, 0.0], 0.025);
    s.tilted(-10.0)
}

/// From above: four veined wings, a long slender body in segments, big eyes.
pub fn dragonfly() -> Sheet {
    let mut wings = Sheet::default();
    for [x, y, rx, ry, a] in [[0.26, -0.3, 0.24, 0.065, -6.0], [0.24, -0.19, 0.22, 0.075, 12.0f64]] {
        let (sin, cos) = a.to_radians().sin_cos();
        let (m, u, w) = (v(x, y), v(cos, sin), v(-sin, cos)); // u along the wing, w across it, to its back
        wings.drawn(Light, oval(x, y, rx, ry, a, 48), 0.016);
        // a vein along its front, the spot near its tip
        wings.line(Paper, vec![m - 0.75 * rx * u - 0.25 * ry * w, m + 0.7 * rx * u - 0.25 * ry * w], 0.022);
        let spot = m + 0.74 * rx * u - 0.42 * ry * w;
        wings.fill(Main, oval(spot.x, spot.y, 0.034, 0.02, a, 14));
    }
    let mut s = wings.mirrored();
    s.drawn(Main, rect(-0.036, -0.22, 0.036, 0.47, 0.034), PEN); // the tail
    for y in linspace(-0.08, 0.38, 6) {
        s.dash(Dark, [-0.034, y], [0.034, y], 0.012);
    }
    s.drawn(Main, ellipse(0.0, -0.25, 0.066, 0.09, 32), PEN); // the thorax
    for k in [-1.0, 1.0] {
        s.drawn(Accent, ellipse(0.068 * k, -0.375, 0.076, 0.076, 32), 0.016); // an eye, a glint in it
        s.fill(Paper, ellipse(0.068 * k - 0.024, -0.398, 0.024, 0.024, 12));
    }
    s.tilted(-28.0)
}

/// A shine and a glint on it, a little one beside it.
pub fn drop() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Accent, moved(teardrop(0.075, 0.17), v(0.32, -0.32)), 0.016);
    s.fill(Paper, oval(0.3, -0.3, 0.014, 0.022, 20.0, 12));
    s.drawn(Main, moved(teardrop(0.31, 0.62), v(0.0, 0.17)), PEN);
    s.fill(Paper, oval(-0.13, 0.12, 0.05, 0.11, 18.0, 24));
    s.fill(Paper, ellipse(-0.14, -0.06, 0.026, 0.026, 14));
    s.line(Light, arc(0.0, 0.17, 0.24, 0.24, 15.0, 75.0, 14), 0.03);
    s
}

/// From above: a fat crescent rolled up in five, the middle roll on top, its horns tapering to points as they curl in.
pub fn croissant() -> Sheet {
    let (rx, ry, cy, most, end) = (0.48, 0.4, 0.38, 0.25, 104.0); // the curl (an ellipse about (0, cy)), its thickness
    // half its thickness t degrees round from the top
    let thick = |t: f64| most * (1.0 - (t.abs() / end).powi(2)).clamp(0.0, 1.0).powf(0.85) + 0.004;
    // t degrees round the curl, r out from it
    let at = |t: f64, r: f64| v((rx + r) * t.to_radians().sin(), cy - (ry + r) * t.to_radians().cos());
    let us = linspace(0.0, 1.0, 12);
    // a roll's end at t0, bulging round it (k its side)
    let cap = |t0: f64, k: f64| {
        let h = thick(t0);
        us[1..11].iter().map(move |u| at(t0 + k * (0.4 * h / rx).to_degrees() * (PI * u).sin(), k * h * (1.0 - 2.0 * u))).collect::<Points>()
    };
    // the roll from ta to tb degrees, a little puffed
    let roll = |ta: f64, tb: f64| {
        let ts = linspace(ta, tb, 24);
        let puffed = |t: f64| thick(t) * (1.0 + 0.06 * (PI * (t - ta) / (tb - ta)).sin());
        let mut p: Points = ts.iter().map(|&t| at(t, puffed(t))).collect();
        p.extend(cap(tb, 1.0));
        p.extend(ts.iter().rev().map(|&t| at(t, -puffed(t))));
        p.extend(cap(ta, -1.0));
        p
    };
    let shine = |s: &mut Sheet, ta: f64, tb: f64, w: f64| {
        let (tm, d) = (0.5 * (ta + tb), tb - ta);
        let r = 0.55 * thick(tm);
        s.line(Light, vec![at(tm - 0.25 * d, r), at(tm + 0.15 * d, r)], w);
    };
    let edges = [13.0, 38.0, 62.0, end];
    let mut s = Sheet::default();
    for k in (1..4).rev() {
        // the horns first, in to the middle
        for (ta, tb) in [(-edges[k], -edges[k - 1]), (edges[k - 1], edges[k])] {
            s.drawn(Main, roll(ta, tb), PEN);
            shine(&mut s, ta, tb, 0.03);
        }
    }
    s.drawn(Main, roll(-edges[0], edges[0]), PEN);
    shine(&mut s, -2.0 * edges[0], 1.2 * edges[0], 0.035);
    s.tilted(6.0)
}

/// A latte from above: a cup on its saucer, its handle out to the side, a heart poured in the foam.
pub fn cup() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Light, ellipse(0.0, 0.0, 0.44, 0.44, 72), PEN); // the saucer, its well
    s.line(Paper, closed(&ellipse(0.0, 0.0, 0.375, 0.375, 72)), 0.022);
    s.drawn(Main, rect(0.22, -0.065, 0.47, 0.065, 0.06), PEN); // the handle
    s.dash(Light, [0.33, 0.0], [0.42, 0.0], 0.03);
    s.drawn(Main, ellipse(0.0, 0.0, 0.31, 0.31, 64), PEN); // the cup, the coffee
    s.drawn(AccentDark, ellipse(0.0, 0.0, 0.245, 0.245, 64), 0.016);
    s.fill(Paper, scaled(heart(), 0.27));
    s.tilted(14.0)
}

/// Its three faces (the top and one side white, the other in the colour's pale tint), crystals spilt by it, a sparkle.
pub fn sugar() -> Sheet {
    let mut s = Sheet::default();
    for [x, y, k, a] in [[-0.36, 0.38, 0.045, 20.0], [-0.47, 0.3, 0.032, -15.0]] {
        s.drawn(Paper, moved(turned(rect(-k, -k, k, k, 0.3 * k), a), v(x, y)), 0.012);
    }
    let faces = [
        (Paper, [[0.0, -0.4], [0.35, -0.2], [0.0, 0.0], [-0.35, -0.2]]), (Paper, [[-0.35, -0.2], [0.0, 0.0], [0.0, 0.42], [-0.35, 0.22]]),
        (Light, [[0.0, 0.0], [0.35, -0.2], [0.35, 0.22], [0.0, 0.42]]),
    ];
    for (role, face) in faces {
        s.drawn(role, rounded(&pts(face), 0.045), PEN);
    }
    s.drawn(Accent, twinkle(0.37, -0.42, 0.14), 0.016);
    s.drawn(Main, ellipse(0.47, -0.19, 0.032, 0.032, 14), 0.012);
    s.tilted(-6.0)
}

/// Its rind, the pith inside it, the segments round the middle and a mint leaf laid on it.
pub fn orange() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Main, ellipse(0.0, 0.0, 0.5, 0.5, 96), PEN);
    s.fill(Paper, ellipse(0.0, 0.0, 0.43, 0.43, 96));
    let at = |r: f64, a: f64| v(r * a.sin(), -r * a.cos());
    for j in 0..10 {
        let (a0, a1) = (TAU * j as f64 / 10.0, TAU * (j + 1) as f64 / 10.0);
        let (am, g) = ((a0 + a1) / 2.0, 0.07);
        let seg = [at(0.07, am), at(0.22, a0 + g), at(0.38, a0 + g * 0.6), at(0.4, am), at(0.38, a1 - g * 0.6), at(0.22, a1 - g)];
        s.fill(Main, smooth(&seg, 6));
        s.line(Light, vec![at(0.2, am), at(0.32, am)], 0.022);
    }
    let put = |p: Points| moved(turned(p, -35.0), v(0.3, -0.32));
    s.drawn(Accent, put(pointed(0.26, 0.075, 0.45)), 0.018);
    s.line(AccentDark, put(pts([[0.0, -0.02], [0.0, -0.2]])), 0.012);
    s
}

/// An oval with its S crease down the middle.
pub fn bean() -> Sheet {
    let mut s = Sheet::default();
    s.drawn(Main, ellipse(0.0, 0.0, 0.3, 0.45, 64), PEN);
    s.line(Ink, along(&linspace(-0.37, 0.37, 30), |y| 0.06 * (y / 0.37 * PI).sin()), 0.04);
    s.line(Light, arc(0.0, 0.0, 0.22, 0.36, 200.0, 250.0, 12), 0.03);
    s.tilted(-32.0)
}
