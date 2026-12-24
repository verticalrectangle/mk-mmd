//! Materials of the bedroom's soft furnishings (`bedroom_soft_mats.py`): quilt (the Memphis print, diamond quilting,
//! stripes and binding), lining, sheet, pillowcase, ticking, painted wood, and the rug.
use std::f64::consts::{PI, TAU};

use super::bedroom_soft_nodes::{Stops, memphis};
use crate::ex::{Ex, Exs};
use crate::graph::{In, Node, Out, Tree};
use crate::ins;
use crate::kit::{self, Cols, Kit};
use crate::material::Mat;

/// Half the width a printed edge is softened over (m).
const AA: f64 = 0.0022;

/// The quilt's print, its lattice and its colours.
#[derive(Clone, Debug)]
pub struct Quilt {
    pub nx: usize,
    pub ny: usize,
    pub sx: f64,
    pub sy: f64,
    pub tables: Vec<(Stops, Stops)>,
    pub ground: [f64; 4],
    /// The palette the print's colour numbers index.
    pub colors: Vec<[f64; 4]>,
    pub ink: [f64; 4],
    pub gold: [f64; 4],
    pub blobs: Vec<[f64; 4]>,
    pub specks: Vec<[f64; 4]>,
    pub binding: [f64; 4],
    pub lining: [f64; 4],
    /// The quilting's diamond pitch (m).
    pub pitch: f64,
}

/// The rug's print and border.
#[derive(Clone, Debug)]
pub struct Rug {
    pub nx: usize,
    pub ny: usize,
    pub sx: f64,
    pub sy: f64,
    pub ox: f64,
    pub oy: f64,
    pub tables: Vec<(Stops, Stops)>,
    pub colors: Vec<[f64; 4]>,
    pub ground: [f64; 4],
    pub blobs: Vec<[f64; 4]>,
    pub specks: Vec<[f64; 4]>,
    pub width: f64,
    pub height: f64,
    pub bands: Bands,
    /// edge, band, line, saw, saw2, inner
    pub border: Cols<4>,
}

/// The rug's border, metres in from its edge.
#[derive(Clone, Debug)]
pub struct Bands {
    pub edge: f64,
    pub band: [f64; 2],
    pub line: [f64; 2],
    pub saw: [f64; 2],
    pub saw_pitch: f64,
    pub inner: [f64; 2],
    pub field: f64,
}

fn darker([r, g, b, a]: [f64; 4], k: f64) -> [f64; 4] {
    [r * k, g * k, b * k, a]
}

/// Colours as a table of even steps.
fn steps(cols: &[[f64; 4]]) -> Stops {
    cols.iter().enumerate().map(|(i, c)| (i as f64 / cols.len() as f64, *c)).collect()
}

/// A smooth 0..1 noise over the object coordinates (large-scale tone drift).
pub fn tone<'t>(nb: Exs<'t>, scale: f64, detail: f64) -> Ex<'t> {
    let n = nb.node("ShaderNodeTexNoise");
    n.set("Scale", scale);
    n.set("Detail", detail);
    n.set("Roughness", 0.5);
    let tc = nb.node("ShaderNodeTexCoord");
    n.set("Vector", tc.out("Object"));
    nb.wrap(n.out("Fac"))
}

pub fn noise<'t>(nb: Exs<'t>, scale: f64, vec: Out, detail: f64, rough: f64) -> Ex<'t> {
    let n = nb.node("ShaderNodeTexNoise");
    n.set("Scale", scale);
    n.set("Detail", detail);
    n.set("Roughness", rough);
    n.set("Vector", vec);
    nb.wrap(n.out("Fac"))
}

pub fn bump<'t>(nb: Exs<'t>, height: Ex<'t>, strength: f64, distance: f64, normal: impl Into<In>) -> Out {
    let normal = normal.into();
    let b = nb.node("ShaderNodeBump");
    b.set("Strength", strength);
    b.set("Distance", distance);
    b.set("Height", height);
    if !normal.is_keep() {
        b.set("Normal", normal);
    }
    b.out("Normal")
}

/// Diamond quilting in the flat cloth coordinates: (puff 0..1, stitch-line mask 0..1). The puffs flatten toward the hem (distance e).
pub fn relief<'t>(
    nb: Exs<'t>,
    u: Ex<'t>,
    v: Ex<'t>,
    e: Ex<'t>,
    pitch: f64,
    line_w: f64,
    fade: f64,
) -> (Ex<'t>, Ex<'t>, Ex<'t>) {
    let s = 0.7071067811865476 / pitch;
    let a = (u + v) * s;
    let b = (u - v) * s;
    let sa = nb.sin(nb.fract(a) * PI);
    let sb = nb.sin(nb.fract(b) * PI);
    let puff = sa * sb;
    let line = nb.sat(1.0 - nb.min(sa, sb) / line_w);
    (puff, line, nb.sat(e / fade))
}

pub fn principled<'t>(
    nt: &'t Tree,
    out: Node<'t>,
    base: impl Into<In>,
    normal: Out,
    rough: f64,
    sheen: f64,
    sheen_rough: f64,
    spec: f64,
    sheen_tint: [f64; 4],
) -> Node<'t> {
    let base = base.into();
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => rough, "Sheen Weight" => sheen, "Sheen Roughness" => sheen_rough, "Specular IOR Level" => spec],
    );
    b.set("Sheen Tint", sheen_tint);
    b.set("Base Color", base);
    b.set("Normal", normal);
    b
}

/// (distance in metres to the nearest feature point, and three random numbers of its cell) on the flat cloth.
pub fn voronoi<'t>(nb: Exs<'t>, u: Ex<'t>, v: Ex<'t>, scale: f64) -> (Ex<'t>, Ex<'t>, Ex<'t>, Ex<'t>) {
    let n = nb.node("ShaderNodeTexVoronoi").prop("voronoi_dimensions", "3D").prop("feature", "F1");
    n.set("Scale", scale);
    n.set("Randomness", 1.0);
    n.set("Vector", nb.vec(u, v, 0.0));
    let (r, g, b) = nb.csplit(n.out("Color"));
    (nb.wrap(n.out("Distance")) / scale, r, g, b)
}

/// Tone-on-tone blobs (big soft discs, a tint of `blob_cols` mixed into the ground) and small specks (solid dots of `speck_cols`) over the ground colour socket `col`; `dm` is the signed distance to the print's motifs (specks keep away from them), `zone` a 0..1 mask of where the field may be decorated.
pub fn confetti<'t>(
    nb: Exs<'t>,
    mut col: Out,
    u: Ex<'t>,
    v: Ex<'t>,
    dm: Ex<'t>,
    zone: Ex<'t>,
    blob_cols: &[[f64; 4]],
    speck_cols: &[[f64; 4]],
    blob_mix: f64,
    blob_scale: f64,
    speck_scale: f64,
) -> Out {
    if !blob_cols.is_empty() {
        let n = blob_cols.len() as f64;
        let (dist, r, g, b) = voronoi(nb, u, v, blob_scale);
        let m = nb.edge(dist - (0.07 + 0.08 * r), AA * 3.0) * nb.gt(b, 0.4) * zone;
        let pal = nb.table(&steps(blob_cols), (nb.floor(g * (n - 0.01)) + 0.5) / n);
        col = nb.cmix(m * blob_mix, col, pal.out("Color"));
    }
    if !speck_cols.is_empty() {
        let n = speck_cols.len() as f64;
        let (dist, r, g, b) = voronoi(nb, u + 3.7, v - 1.9, speck_scale);
        let m = nb.edge(dist - (0.0065 + 0.006 * r), AA) * nb.gt(b, 0.55) * zone * nb.sat((dm - 0.022) / 0.004);
        let pal = nb.table(&steps(speck_cols), (nb.floor(g * (n - 0.01)) + 0.5) / n);
        col = nb.cmix(m, col, pal.out("Color"));
    }
    col
}

/// The quilt's pattern side. spec: nx, ny, sx, sy, tables (lookup tables of the print), ground (RGBA), colors (the palette the print indexes), ink, gold, binding (RGBA of the border stripes), pitch (quilting).
pub fn quilt(k: &Kit, spec: &Quilt) -> Mat {
    let m = k.new_mat("quilt");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (u, v) = nb.uv("UVMap");
    let (e, _) = nb.uv("edge");
    let (mask, c1, _, dm) = memphis(nb, u, v, spec.nx, spec.ny, spec.sx, spec.sy, &spec.tables, AA);
    let cols = &spec.colors;
    let pal = nb.table(&steps(cols), (c1 + 0.5) / cols.len() as f64);
    let field = mask * nb.sat((e - 0.095) / 0.003);
    let tone = tone(nb, 2.4, 3.0);
    let mut ground = nb.cmix(tone, spec.ground, darker(spec.ground, 0.92));
    let zone = nb.sat((e - 0.095) / 0.003);
    ground = confetti(nb, ground, u, v, dm, zone, &spec.blobs, &spec.specks, 0.3, 2.6, 15.0);
    let mut col = nb.cmix(field, ground, pal.out("Color"));
    col = nb.cmix(nb.edge(nb.abs(e - 0.046) - 0.017, AA), col, spec.ink);
    col = nb.cmix(nb.edge(nb.abs(e - 0.0745) - 0.0045, AA), col, spec.gold);
    col = nb.cmix(nb.edge(e - 0.017, AA), col, spec.binding);
    let (puff, line, fade) = relief(nb, u, v, e, spec.pitch, 0.08, 0.025);
    col = nb.cmul(col, [0.42, 0.42, 0.5, 1.0], line * 0.6);
    col = nb.cmul(col, [0.9, 0.9, 0.95, 1.0], (1.0 - puff) * 0.5);
    let tc = nb.node("ShaderNodeTexCoord");
    let weave = noise(nb, 260.0, tc.out("Object"), 3.0, 0.6);
    let n1 = bump(nb, nb.sqrt(puff) * fade, 0.85, 0.006, ());
    let n2 = bump(nb, weave, 0.07, 0.0006, n1);
    principled(nt, out, col, n2, 0.78, 0.35, 0.4, 0.22, [0.95, 0.95, 1.0, 1.0]);
    m
}

/// The quilt's reverse: a plain pastel with the stitch lines and the binding.
pub fn lining(k: &Kit, spec: &Quilt) -> Mat {
    let m = k.new_mat("lining");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (u, v) = nb.uv("UVMap");
    let (e, _) = nb.uv("edge");
    let tone = tone(nb, 2.0, 3.0);
    let base = spec.lining;
    let mut col = nb.cmix(tone, base, darker(base, 0.9));
    let stripe = nb.sat(nb.sin(u * (PI / 0.03)) * 4.0 + 0.5);
    col = nb.cmul(col, [0.93, 0.93, 0.96, 1.0], stripe * 0.6);
    col = nb.cmix(nb.edge(e - 0.017, AA), col, spec.binding);
    let (puff, line, fade) = relief(nb, u, v, e, spec.pitch, 0.08, 0.025);
    col = nb.cmul(col, [0.5, 0.5, 0.58, 1.0], line * 0.5);
    let tc = nb.node("ShaderNodeTexCoord");
    let weave = noise(nb, 240.0, tc.out("Object"), 3.0, 0.6);
    let n1 = bump(nb, nb.sqrt(puff) * fade, 0.7, 0.005, ());
    let n2 = bump(nb, weave, 0.07, 0.0006, n1);
    principled(nt, out, col, n2, 0.82, 0.4, 0.45, 0.2, [0.95, 0.95, 1.0, 1.0]);
    m
}

pub fn binding(k: &Kit, color: [f64; 4]) -> Mat {
    let m = k.new_mat("binding");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let tc = nb.node("ShaderNodeTexCoord");
    let weave = noise(nb, 300.0, tc.out("Object"), 3.0, 0.6);
    let n1 = bump(nb, weave, 0.12, 0.0006, ());
    principled(nt, out, color, n1, 0.7, 0.4, 0.4, 0.25, [0.95, 0.95, 1.0, 1.0]);
    m
}

/// The fitted sheet: a plain pastel, a little tone drift, a fine weave.
pub fn sheet(k: &Kit, color: [f64; 4]) -> Mat {
    let m = k.new_mat("sheet");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let tone = tone(nb, 3.0, 3.0);
    let col = nb.cmix(tone, color, darker(color, 0.9));
    let tc = nb.node("ShaderNodeTexCoord");
    let weave = noise(nb, 280.0, tc.out("Object"), 3.0, 0.6);
    let n1 = bump(nb, weave, 0.08, 0.0006, ());
    principled(nt, out, col, n1, 0.86, 0.4, 0.5, 0.2, [0.95, 0.95, 1.0, 1.0]);
    m
}

/// A pillowcase with an Oxford flange: a stitch line round the pillow, 38 mm from the seam.
pub fn pillowcase(k: &Kit, color: [f64; 4]) -> Mat {
    let m = k.new_mat("pillowcase");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (e, _) = nb.uv("edge");
    let tone = tone(nb, 4.0, 3.0);
    let mut col = nb.cmix(tone, color, darker(color, 0.9));
    let line = nb.edge(nb.abs(e - 0.038) - 0.0009, AA);
    col = nb.cmul(col, [0.55, 0.52, 0.55, 1.0], line * 0.7);
    let tc = nb.node("ShaderNodeTexCoord");
    let weave = noise(nb, 300.0, tc.out("Object"), 3.0, 0.6);
    let n1 = bump(nb, weave, 0.08, 0.0006, ());
    principled(nt, out, col, n1, 0.84, 0.45, 0.45, 0.2, [0.95, 0.95, 1.0, 1.0]);
    m
}

/// Mattress fabric: a pastel with faint tone drift and a diamond stitch.
pub fn ticking(k: &Kit, color: [f64; 4], stitch: [f64; 4]) -> Mat {
    let m = k.new_mat("ticking");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (u, v) = nb.uv("UVMap");
    let tone = tone(nb, 3.5, 3.0);
    let mut col = nb.cmix(tone, color, darker(color, 0.9));
    let big = nb.c(1.0);
    let (puff, line, _) = relief(nb, u, v, big, 0.085, 0.1, 0.025);
    col = nb.cmul(col, stitch, line * 0.6);
    let tc = nb.node("ShaderNodeTexCoord");
    let weave = noise(nb, 260.0, tc.out("Object"), 3.0, 0.6);
    let n1 = bump(nb, nb.sqrt(puff), 0.4, 0.004, ());
    let n2 = bump(nb, weave, 0.07, 0.0006, n1);
    principled(nt, out, col, n2, 0.85, 0.35, 0.5, 0.2, [0.95, 0.95, 1.0, 1.0]);
    m
}

pub fn accent(k: &Kit, color: [f64; 4]) -> Mat {
    k.simple_mat("finial", color, ins!["Roughness" => 0.32, "Coat Weight" => 0.4])
}

/// Satin enamel over pine: grain along the board's UV (u = along, v = across, metres), faint tone drift.
pub fn paint(k: &Kit, color: [f64; 4]) -> Mat {
    let m = k.new_mat("paint");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (u, v) = nb.uv("UVMap");
    let vec = nb.vec(u * 5.0, v * 120.0, 0.0);
    let grain = noise(nb, 1.0, vec, 4.0, 0.6);
    let tone = tone(nb, 5.0, 3.0);
    let mut col = nb.cmix(tone, color, darker(color, 0.93));
    col = nb.cmul(col, [0.82, 0.8, 0.84, 1.0], nb.sat((grain - 0.45) * 3.0) * 0.4);
    let n1 = bump(nb, grain, 0.08, 0.0008, ());
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.42, "Coat Weight" => 0.15, "Coat Roughness" => 0.25, "Specular IOR Level" => 0.5],
    );
    b.set("Base Color", col);
    b.set("Normal", n1);
    m
}

/// The rug's top: a thick-wool pile with the Memphis print. spec: nx, ny, sx, sy, ox, oy (the print's lattice corner), tables, colors, ground, border (dict of RGBA: edge, band, line, saw, saw2, inner), width, height (the rug's size), plus the border's bands in metres (bands).
pub fn rug_wool(k: &Kit, spec: &Rug) -> Mat {
    let m = k.new_mat("wool");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (u, v) = nb.uv("UVMap");
    let w = spec.width;
    let h = spec.height;
    let dxe = w / 2.0 - nb.abs(u - w / 2.0);
    let dye = h / 2.0 - nb.abs(v - h / 2.0);
    let e = nb.min(dxe, dye);
    let along = u + (v - u) * nb.lt(dxe, dye);
    let (mask, c1, _, dm) = memphis(nb, u - spec.ox, v - spec.oy, spec.nx, spec.ny, spec.sx, spec.sy, &spec.tables, AA);
    let cols = &spec.colors;
    let pal = nb.table(&steps(cols), (c1 + 0.5) / cols.len() as f64);
    let b = &spec.bands;
    let field = mask * nb.sat((e - b.field) / 0.004);
    let tone = tone(nb, 5.0, 3.0);
    let mut ground = nb.cmix(tone, spec.ground, darker(spec.ground, 0.9));
    let zone = nb.sat((e - b.field) / 0.004);
    ground = confetti(nb, ground, u, v, dm, zone, &spec.blobs, &spec.specks, 0.22, 3.2, 17.0);
    let mut col = nb.cmix(field, ground, pal.out("Color"));
    let bc = &spec.border;
    let [b0, b1] = b.band;
    col = nb.cmix(nb.edge(nb.abs(e - (b0 + b1) / 2.0) - (b1 - b0) / 2.0, AA), col, bc["band"]);
    let [s0, s1] = b.saw;
    let t = (e - s0) / (s1 - s0);
    let tri = 1.0 - nb.abs(nb.fract(along / b.saw_pitch) * 2.0 - 1.0);
    let saw_in = nb.edge(nb.abs(e - (s0 + s1) / 2.0) - (s1 - s0) / 2.0, AA);
    let tri_mask = nb.edge((t - tri) * (s1 - s0) * 0.8, AA);
    col = nb.cmix(saw_in, col, bc["saw2"]);
    col = nb.cmix(saw_in * tri_mask, col, bc["saw"]);
    col = nb.cmix(nb.edge(nb.abs(e - b.line[0]) - b.line[1], AA), col, bc["line"]);
    col = nb.cmix(nb.edge(nb.abs(e - b.inner[0]) - b.inner[1], AA), col, bc["inner"]);
    col = nb.cmix(nb.edge(e - b.edge, AA), col, bc["edge"]);
    let tc = nb.node("ShaderNodeTexCoord");
    let fine = noise(nb, 190.0, tc.out("Object"), 4.0, 0.68);
    let tufts = noise(nb, 62.0, tc.out("Object"), 2.0, 0.5);
    let pile = fine * 0.65 + tufts * 0.35;
    let drift = noise(nb, 22.0, tc.out("Object"), 2.0, 0.5);
    let grey = nb.cmix(nb.sat((drift - 0.35) * 3.0), [0.9, 0.9, 0.92, 1.0], [1.08, 1.08, 1.05, 1.0]);
    col = nb.cmul(col, grey, 1.0);
    col = nb.cmul(col, [0.55, 0.55, 0.62, 1.0], nb.sat((0.62 - pile) * 3.0) * 0.6);
    let n1 = bump(nb, pile, 0.9, 0.0016, ());
    let b_ = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.95, "Sheen Weight" => 0.8, "Sheen Roughness" => 0.35, "Specular IOR Level" => 0.12],
    );
    b_.set("Sheen Tint", [0.9, 0.92, 1.0, 1.0]);
    b_.set("Base Color", col);
    b_.set("Normal", n1);
    m
}

/// The rug's edge and underside: tape / felt, a fine weave.
pub fn rug_edge(k: &Kit, color: [f64; 4]) -> Mat {
    let m = k.new_mat("edge");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let tc = nb.node("ShaderNodeTexCoord");
    let weave = noise(nb, 280.0, tc.out("Object"), 3.0, 0.6);
    let n1 = bump(nb, weave, 0.25, 0.0006, ());
    principled(nt, out, color, n1, 0.9, 0.4, 0.5, 0.15, [0.95, 0.95, 1.0, 1.0]);
    m
}

/// Fringe yarn: a plied twist (a helical ridge from the angle of the object-space normal round the strand, which runs along x, plus the distance along it, UV u in metres), fine fibres and a soft sheen. No UV seam round the strand.
pub fn yarn(k: &Kit, color: [f64; 4]) -> Mat {
    let m = k.new_mat("yarn");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (u, _) = nb.uv("UVMap");
    let tc = nb.node("ShaderNodeTexCoord");
    let sp = nb.node("ShaderNodeSeparateXYZ");
    sp.set(0, tc.out("Normal"));
    let ang = nb.wrap(nb.t.math("ARCTAN2", sp.out("Z"), sp.out("Y")));
    let ply = 0.5 + 0.5 * nb.sin(ang + u * (TAU / 0.0075));
    let fib = noise(nb, 900.0, tc.out("Object"), 2.0, 0.6);
    let mut col = nb.cmul(color, [0.78, 0.76, 0.8, 1.0], (1.0 - ply) * 0.6);
    col = nb.cmul(col, [0.9, 0.9, 0.92, 1.0], nb.sat((fib - 0.4) * 3.0) * 0.5);
    let n1 = bump(nb, ply + fib * 0.3, 0.6, 0.0007, ());
    principled(nt, out, col, n1, 0.85, 0.7, 0.35, 0.2, [0.95, 0.95, 1.0, 1.0]);
    m
}

/// Tufted velour (the padded headboard): diamond puffs, stitch lines, a button at every node. UV = (x, z) metres.
pub fn padded(k: &Kit, color: [f64; 4], pitch: f64) -> Mat {
    let m = k.new_mat("padded");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let (u, v) = nb.uv("UVMap");
    let (puff, line, _) = relief(nb, u, v, nb.c(1.0), pitch, 0.1, 0.025);
    let sa = nb.sin(nb.fract((u + v) * (0.7071067811865476 / pitch)) * PI);
    let sb = nb.sin(nb.fract((u - v) * (0.7071067811865476 / pitch)) * PI);
    let button = nb.sat(1.0 - nb.max(sa, sb) / 0.2);
    let tone = tone(nb, 4.0, 3.0);
    let mut col = nb.cmix(tone, color, darker(color, 0.88));
    col = nb.cmul(col, [0.5, 0.45, 0.55, 1.0], nb.sat(line * 0.5 + button * 0.8));
    let tc = nb.node("ShaderNodeTexCoord");
    let nap = noise(nb, 500.0, tc.out("Object"), 2.0, 0.6);
    let n1 = bump(nb, nb.sqrt(puff) - button * 0.8, 0.8, 0.012, ());
    let n2 = bump(nb, nap, 0.1, 0.0005, n1);
    principled(nt, out, col, n2, 0.7, 0.9, 0.3, 0.25, [1.0, 0.95, 1.0, 1.0]);
    m
}

/// Powder-coated steel tube: a smooth satin coat in the palette colour.
pub fn tube(k: &Kit, color: [f64; 4]) -> Mat {
    let m = k.new_mat("tube");
    let nt: &Tree = &m;
    let out = nt.get("Material Output");
    let nb = Exs { t: nt };
    let tone = tone(nb, 6.0, 3.0);
    let col = nb.cmix(tone, color, darker(color, 0.94));
    let b = kit::principled(
        nt,
        out,
        ins!["Roughness" => 0.3, "Coat Weight" => 0.4, "Coat Roughness" => 0.12, "Specular IOR Level" => 0.6],
    );
    b.set("Base Color", col);
    m
}
