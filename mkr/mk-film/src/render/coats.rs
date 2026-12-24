//! What a crayon drawing and a silhouette are made of: coats on a page (mkr's sheet.rs), and how they lie. Grade A.

use crate::cut::look::{Inks, MaterialTable, Silhouette, Sketch, Tone, Vector};
use mkr::sheet::{Coat, Drawing, Finish, Form, Glow, On, Paint, Pass, Wax};
use mkr::{cutout, sketch};

type Rgb = [f64; 3];

/// How gradually the tooth of the paper takes a crayon's wax, and how opaque it lies there: gone over once, and each
/// time of several.
const SOFT: f64 = 0.12;
const ONCE: f64 = 0.93;
const AGAIN: f64 = 0.75;
/// How far a material's line goes from its fill's colour to the ink.
const DARKER: f64 = 0.4;

/// The coverage of a pixel the flat pass covers whole.
pub(super) const FULL: f64 = 254.0 / 255.0;
/// A pixel this little of the accent's colour has none.
const LEAST: f64 = 0.04;

fn coat(on: On, paint: Paint) -> Coat {
    Coat { on, paint, share: 1.0, wax: None, gap: false, figure: false }
}

/// A line of wax: pressed hardest along its middle, its edge broken by the paper.
fn line(tooth: f64) -> Wax {
    let form = Form::Ridge { blur: 0.3, gain: 1.4, rough: 0.22, cell: 2.5, edge: [0.3, 0.42] };
    Wax { form, pressure: 1.0, tooth, soft: SOFT, drift: [0.8, 0.14], drift_cell: 60.0, body: [0.45, 0.4] }
}

/// A part coloured in, back and forth.
fn filling(pressure: f64) -> Wax {
    let form = Form::Strokes { pitch: 12.0, edge: [0.25, 0.85], wander: 0.5, cell: 60.0, lean: [25.0, 130.0] };
    Wax { form, pressure, tooth: 1.0, soft: SOFT, drift: [0.8, 0.2], drift_cell: 120.0, body: [0.3, 0.7] }
}

/// What the lines are drawn in: the ink, then the others; and which of them by material.
fn inks(v: &Vector, s: &Sketch, table: &MaterialTable) -> (Vec<Rgb>, Vec<u32>) {
    match &s.inks {
        None => (vec![s.ink], Vec::new()),
        Some(Inks::Turns(list)) => {
            let turn = |g: &u32| if *g == 0 { 0 } else { (g - 1) % list.len() as u32 + 1 };
            (std::iter::once(s.ink).chain(list.iter().copied()).collect(), table.groups.iter().map(turn).collect())
        }
        Some(Inks::Word(_)) => {
            let darker = |c: &Rgb| std::array::from_fn(|k| {
                f64::from(c[k] as f32 * (1.0 - DARKER) as f32 + s.ink[k] as f32 * DARKER as f32)
            });
            let of = |t: &Tone| match t {
                Tone::Cel { .. } => s.ink,
                Tone::Drawn { colors, .. } => darker(&colors[colors.len() / 2]),
                Tone::Flat { lit } | Tone::Lit { lit, .. } => darker(lit),
            };
            let mine = table.tones[1..].iter().map(|t| of(&v.tones[*t].1));
            (std::iter::once(s.ink).chain(mine).collect(), (0..table.tones.len() as u32).collect())
        }
    }
}

/// A vector look in crayon: its parts coloured in, its lines over them.
pub(super) fn crayon(v: &Vector, s: &Sketch, table: &MaterialTable, ids: Vec<[i64; 2]>, tones: Vec<cutout::Tone>) -> Finish {
    let mut coats = Vec::new();
    if s.fill > 0.0 {
        coats.push(Coat { share: ONCE, wax: Some(filling(s.fill)), ..coat(On::Surfaces, Paint::Tones) });
    }
    for stroke in 0..s.strokes as u64 {
        let share = if s.strokes == 1 { ONCE } else { AGAIN };
        coats.push(Coat { share, wax: Some(line(s.grain)), ..coat(On::Lines { stroke, hatch: s.hatch }, Paint::Inks) });
    }
    coats.push(coat(On::Pass { pass: Pass::Type, channel: 3, less: None, full: 1.0 }, Paint::Own));
    let (inks, ink_of) = inks(v, s, table);
    let lines = sketch::Lines { outline: v.lines.outline, inner: v.lines.inner };
    let drawing = Drawing { lines, shade_level: v.shade_level(), ids, tones, inks, ink_of, seed: s.seed as u64, step: 0, boil: s.boil };
    Finish { files: Vec::new(), page: s.paper, glows: Vec::new(), drawing: Some(drawing), coats }
}

/// A silhouette: the figure, what shines behind it, what of it shines, the type, and the type knocked out of it. `hard`:
/// objects of the accent's colour are among the figure's.
pub(super) fn silhouette(s: &Silhouette, hard: bool) -> Finish {
    let c = s.colors;
    let share = |pass, channel, less, full| On::Pass { pass, channel, less, full };
    let mut coats = vec![
        Coat { figure: true, ..coat(share(Pass::Flat, 3, None, FULL), Paint::Own) },
        Coat { gap: true, figure: true, ..coat(share(Pass::Soft, 0, Some(1), 1.0), Paint::Rgb(c.subject)) },
        coat(share(Pass::Soft, 1, None, 1.0), Paint::Rgb(c.accent)),
    ];
    let apart: f64 = (0..3).map(|k| (c.accent[k] - c.subject[k]).powi(2)).sum();
    if hard && apart > 1e-6 {
        let key = On::Key { pass: Pass::Flat, from: c.subject, to: c.accent, floor: LEAST, grow: s.grow, full: FULL };
        coats.push(coat(key, Paint::Rgb(c.accent)));
    }
    coats.push(coat(share(Pass::Type, 3, None, 1.0), Paint::Own));
    let off = s.knockout.as_ref().map_or(c.subject, |k| k.color);
    coats.push(coat(share(Pass::Knock, 3, None, 1.0), Paint::Reversed { on: c.background, off }));
    Finish { files: Vec::new(), page: c.background, glows: Vec::new(), drawing: None, coats }
}

/// The page of a silhouette on a frame where its tints' holders have these values: its colour, and the lights on it.
pub(super) fn page(s: &Silhouette, values: &[f64]) -> (Rgb, Vec<Glow>) {
    let (mut page, mut glows) = (s.colors.background, Vec::new());
    for (t, v) in s.tint.iter().zip(values) {
        let share = (t.gain * v).clamp(0.0, 1.0);
        match t.glow {
            None => page = std::array::from_fn(|k| page[k] + (t.color[k] - page[k]) * share),
            Some(g) if share > 0.0 => glows.push(Glow { color: t.color, at: g.at, size: g.size, share }),
            Some(_) => {}
        }
    }
    (page, glows)
}
