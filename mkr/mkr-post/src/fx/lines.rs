//! OpenCV 5's antialiased lines on 8-bit masks (imgproc/src/drawing.cpp: cv::line and cv::polylines with LINE_AA and
//! a shift), as fuse.stroke and thread.coverage draw them, byte for byte (shaders/fx_lines.wgsl).
//!
//! A segment is one ThickLine call: a line of thickness 1 is LineAA (a walk along the major axis blending three pixels
//! a step toward the colour, `v += ((c - v) * a + 127) >> 8` twice, each pixel's weight from the filter, slope and end
//! tables); a thicker one is FillConvexPoly of the quad round it (its four edges blended as LineAA, then its scanlines
//! set) and a round cap at each end it has (EllipseEx: ellipse2Poly's polygon of the half thickness, filled the same
//! way). Each pixel's byte depends on every primitive that touched it before, in that order.
//!
//! Here, on the CPU, each segment is worked out into those primitives as OpenCV does it in its 64-bit integers and
//! doubles (numbers a segment: the quad's corners, the caps' polygons, each LineAA's clipped ends, steps and end
//! tables, each fill's edges from the scanline each is taken up on): no pixel is touched. The kernel draws every pixel:
//! a workgroup a 16 x 16 tile, which finds the segments whose box meets the tile (in their order), then each thread
//! runs its pixel through their primitives in order.

use bytemuck::{Pod, Zeroable};

use super::Ctx;

const SRC: &str = include_str!("../shaders/fx_lines.wgsl");

/// One cv2.line call (fuse.segment, thread.outline): its ends in fixed point (`shift` bits: ax, ay, bx,
/// by), the byte it draws, its thickness and its round caps (bit 0 at the first end, bit 1 at the second: cv2.line
/// draws both; cv2.polylines its first segment's both and the second end of each after).
pub type Segment = [i64; 7];

const XY_SHIFT: u32 = 16;
const XY_ONE: i64 = 1 << XY_SHIFT;

/// Words a primitive takes in the kernel's table (fx_lines.wgsl's layout).
const PRIM: usize = 12;
/// Words a fill's band takes.
const BAND: usize = 10;
/// Words a segment's group takes.
const GROUP: usize = 8;
const LINE: u32 = 0;
const FILL: u32 = 1;

/// drawing.cpp's SlopeCorrTable.
const SLOPE: [i64; 32] = [
    181, 181, 181, 182, 182, 183, 184, 185, 187, 188, 190, 192, 194, 196, 198, 201,
    203, 206, 209, 211, 214, 218, 221, 224, 227, 231, 235, 238, 242, 246, 250, 254,
];

/// drawing.cpp's FilterTable (the kernel's weights a pixel by its distance across the line).
pub const FILTER: [i32; 64] = [
    168, 177, 185, 194, 202, 210, 218, 224, 231, 236, 241, 246, 249, 252, 254, 254,
    254, 254, 252, 249, 246, 241, 236, 231, 224, 218, 210, 202, 194, 185, 177, 168,
    158, 149, 140, 131, 122, 114, 105, 97, 89, 82, 75, 68, 62, 56, 50, 45,
    40, 36, 32, 28, 25, 22, 19, 16, 14, 12, 11, 9, 8, 7, 5, 5,
];

/// drawing.cpp's SinTable: sin of whole degrees 0..450 as float literals.
#[rustfmt::skip]
#[allow(clippy::excessive_precision, clippy::approx_constant)] // the table as it is written there
const SIN: [f32; 451] = [
    0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565, 0.0871557, 0.1045285, 0.1218693,
    0.1391731, 0.1564345, 0.1736482, 0.1908090, 0.2079117, 0.2249511, 0.2419219, 0.2588190,
    0.2756374, 0.2923717, 0.3090170, 0.3255682, 0.3420201, 0.3583679, 0.3746066, 0.3907311,
    0.4067366, 0.4226183, 0.4383711, 0.4539905, 0.4694716, 0.4848096, 0.5000000, 0.5150381,
    0.5299193, 0.5446390, 0.5591929, 0.5735764, 0.5877853, 0.6018150, 0.6156615, 0.6293204,
    0.6427876, 0.6560590, 0.6691306, 0.6819984, 0.6946584, 0.7071068, 0.7193398, 0.7313537,
    0.7431448, 0.7547096, 0.7660444, 0.7771460, 0.7880108, 0.7986355, 0.8090170, 0.8191520,
    0.8290376, 0.8386706, 0.8480481, 0.8571673, 0.8660254, 0.8746197, 0.8829476, 0.8910065,
    0.8987940, 0.9063078, 0.9135455, 0.9205049, 0.9271839, 0.9335804, 0.9396926, 0.9455186,
    0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957, 0.9743701, 0.9781476, 0.9816272,
    0.9848078, 0.9876883, 0.9902681, 0.9925462, 0.9945219, 0.9961947, 0.9975641, 0.9986295,
    0.9993908, 0.9998477, 1.0000000, 0.9998477, 0.9993908, 0.9986295, 0.9975641, 0.9961947,
    0.9945219, 0.9925462, 0.9902681, 0.9876883, 0.9848078, 0.9816272, 0.9781476, 0.9743701,
    0.9702957, 0.9659258, 0.9612617, 0.9563048, 0.9510565, 0.9455186, 0.9396926, 0.9335804,
    0.9271839, 0.9205049, 0.9135455, 0.9063078, 0.8987940, 0.8910065, 0.8829476, 0.8746197,
    0.8660254, 0.8571673, 0.8480481, 0.8386706, 0.8290376, 0.8191520, 0.8090170, 0.7986355,
    0.7880108, 0.7771460, 0.7660444, 0.7547096, 0.7431448, 0.7313537, 0.7193398, 0.7071068,
    0.6946584, 0.6819984, 0.6691306, 0.6560590, 0.6427876, 0.6293204, 0.6156615, 0.6018150,
    0.5877853, 0.5735764, 0.5591929, 0.5446390, 0.5299193, 0.5150381, 0.5000000, 0.4848096,
    0.4694716, 0.4539905, 0.4383711, 0.4226183, 0.4067366, 0.3907311, 0.3746066, 0.3583679,
    0.3420201, 0.3255682, 0.3090170, 0.2923717, 0.2756374, 0.2588190, 0.2419219, 0.2249511,
    0.2079117, 0.1908090, 0.1736482, 0.1564345, 0.1391731, 0.1218693, 0.1045285, 0.0871557,
    0.0697565, 0.0523360, 0.0348995, 0.0174524, 0.0000000, -0.0174524, -0.0348995, -0.0523360,
    -0.0697565, -0.0871557, -0.1045285, -0.1218693, -0.1391731, -0.1564345, -0.1736482, -0.1908090,
    -0.2079117, -0.2249511, -0.2419219, -0.2588190, -0.2756374, -0.2923717, -0.3090170, -0.3255682,
    -0.3420201, -0.3583679, -0.3746066, -0.3907311, -0.4067366, -0.4226183, -0.4383711, -0.4539905,
    -0.4694716, -0.4848096, -0.5000000, -0.5150381, -0.5299193, -0.5446390, -0.5591929, -0.5735764,
    -0.5877853, -0.6018150, -0.6156615, -0.6293204, -0.6427876, -0.6560590, -0.6691306, -0.6819984,
    -0.6946584, -0.7071068, -0.7193398, -0.7313537, -0.7431448, -0.7547096, -0.7660444, -0.7771460,
    -0.7880108, -0.7986355, -0.8090170, -0.8191520, -0.8290376, -0.8386706, -0.8480481, -0.8571673,
    -0.8660254, -0.8746197, -0.8829476, -0.8910065, -0.8987940, -0.9063078, -0.9135455, -0.9205049,
    -0.9271839, -0.9335804, -0.9396926, -0.9455186, -0.9510565, -0.9563048, -0.9612617, -0.9659258,
    -0.9702957, -0.9743701, -0.9781476, -0.9816272, -0.9848078, -0.9876883, -0.9902681, -0.9925462,
    -0.9945219, -0.9961947, -0.9975641, -0.9986295, -0.9993908, -0.9998477, -1.0000000, -0.9998477,
    -0.9993908, -0.9986295, -0.9975641, -0.9961947, -0.9945219, -0.9925462, -0.9902681, -0.9876883,
    -0.9848078, -0.9816272, -0.9781476, -0.9743701, -0.9702957, -0.9659258, -0.9612617, -0.9563048,
    -0.9510565, -0.9455186, -0.9396926, -0.9335804, -0.9271839, -0.9205049, -0.9135455, -0.9063078,
    -0.8987940, -0.8910065, -0.8829476, -0.8746197, -0.8660254, -0.8571673, -0.8480481, -0.8386706,
    -0.8290376, -0.8191520, -0.8090170, -0.7986355, -0.7880108, -0.7771460, -0.7660444, -0.7547096,
    -0.7431448, -0.7313537, -0.7193398, -0.7071068, -0.6946584, -0.6819984, -0.6691306, -0.6560590,
    -0.6427876, -0.6293204, -0.6156615, -0.6018150, -0.5877853, -0.5735764, -0.5591929, -0.5446390,
    -0.5299193, -0.5150381, -0.5000000, -0.4848096, -0.4694716, -0.4539905, -0.4383711, -0.4226183,
    -0.4067366, -0.3907311, -0.3746066, -0.3583679, -0.3420201, -0.3255682, -0.3090170, -0.2923717,
    -0.2756374, -0.2588190, -0.2419219, -0.2249511, -0.2079117, -0.1908090, -0.1736482, -0.1564345,
    -0.1391731, -0.1218693, -0.1045285, -0.0871557, -0.0697565, -0.0523360, -0.0348995, -0.0174524,
    -0.0000000, 0.0174524, 0.0348995, 0.0523360, 0.0697565, 0.0871557, 0.1045285, 0.1218693,
    0.1391731, 0.1564345, 0.1736482, 0.1908090, 0.2079117, 0.2249511, 0.2419219, 0.2588190,
    0.2756374, 0.2923717, 0.3090170, 0.3255682, 0.3420201, 0.3583679, 0.3746066, 0.3907311,
    0.4067366, 0.4226183, 0.4383711, 0.4539905, 0.4694716, 0.4848096, 0.5000000, 0.5150381,
    0.5299193, 0.5446390, 0.5591929, 0.5735764, 0.5877853, 0.6018150, 0.6156615, 0.6293204,
    0.6427876, 0.6560590, 0.6691306, 0.6819984, 0.6946584, 0.7071068, 0.7193398, 0.7313537,
    0.7431448, 0.7547096, 0.7660444, 0.7771460, 0.7880108, 0.7986355, 0.8090170, 0.8191520,
    0.8290376, 0.8386706, 0.8480481, 0.8571673, 0.8660254, 0.8746197, 0.8829476, 0.8910065,
    0.8987940, 0.9063078, 0.9135455, 0.9205049, 0.9271839, 0.9335804, 0.9396926, 0.9455186,
    0.9510565, 0.9563048, 0.9612617, 0.9659258, 0.9702957, 0.9743701, 0.9781476, 0.9816272,
    0.9848078, 0.9876883, 0.9902681, 0.9925462, 0.9945219, 0.9961947, 0.9975641, 0.9986295,
    0.9993908, 0.9998477, 1.0000000,
];

type Pt = (i64, i64);

/// cvRound of a double: to the nearest integer, halves to even (SSE2's conversion).
fn cv_round(v: f64) -> i64 {
    v.round_ties_even() as i32 as i64
}

/// clipLine(Size2l(w, h), p1, p2): the part of p1 .. p2 inside [0, w - 1] x [0, h - 1] (ends moved along it in int64
/// and doubles), false when none of it is.
fn clip_line(w: i64, h: i64, p1: &mut Pt, p2: &mut Pt) -> bool {
    if w <= 0 || h <= 0 {
        return false;
    }
    let (right, bottom) = (w - 1, h - 1);
    let (mut x1, mut y1) = *p1;
    let (mut x2, mut y2) = *p2;
    let code = |x: i64, y: i64| (x < 0) as i64 + (x > right) as i64 * 2 + (y < 0) as i64 * 4 + (y > bottom) as i64 * 8;
    let mut c1 = code(x1, y1);
    let mut c2 = code(x2, y2);
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        if c1 & 12 != 0 {
            let a = if c1 < 8 { 0 } else { bottom };
            x1 += ((a - y1) as f64 * (x2 - x1) as f64 / (y2 - y1) as f64) as i64;
            y1 = a;
            c1 = (x1 < 0) as i64 + (x1 > right) as i64 * 2;
        }
        if c2 & 12 != 0 {
            let a = if c2 < 8 { 0 } else { bottom };
            x2 += ((a - y2) as f64 * (x2 - x1) as f64 / (y2 - y1) as f64) as i64;
            y2 = a;
            c2 = (x2 < 0) as i64 + (x2 > right) as i64 * 2;
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                let a = if c1 == 1 { 0 } else { right };
                y1 += ((a - x1) as f64 * (y2 - y1) as f64 / (x2 - x1) as f64) as i64;
                x1 = a;
                c1 = 0;
            }
            if c2 != 0 {
                let a = if c2 == 1 { 0 } else { right };
                y2 += ((a - x2) as f64 * (y2 - y1) as f64 / (x2 - x1) as f64) as i64;
                x2 = a;
                c2 = 0;
            }
        }
    }
    *p1 = (x1, y1);
    *p2 = (x2, y2);
    (c1 | c2) == 0
}

/// A pixel box (x0, y0, x1, y1), inclusive.
type Bbox = [i64; 4];

fn join(a: Option<Bbox>, b: Bbox) -> Bbox {
    match a {
        None => b,
        Some(a) => [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])],
    }
}

/// One mask's primitives in the order OpenCV draws them, in the kernel's layout: `prims` (PRIM words each), the fills'
/// `bands` (BAND words each) and a group a segment (GROUP words: its box, its first primitive and their count).
struct Tables {
    w: i64,
    h: i64,
    prims: Vec<u32>,
    bands: Vec<u32>,
    groups: Vec<u32>,
    /// The box of the segment being worked out.
    seen: Option<Bbox>,
    first: usize,
}

impl Tables {
    fn prim(&mut self, words: [u32; 8], b: Bbox) {
        let b = [b[0].max(0), b[1].max(0), b[2].min(self.w - 1), b[3].min(self.h - 1)];
        if b[0] > b[2] || b[1] > b[3] {
            return;
        }
        self.prims.extend_from_slice(&words);
        self.prims.extend(b.iter().map(|&v| v as i32 as u32));
        self.seen = Some(join(self.seen, b));
    }

    /// ThickLine(p0, p1) of a segment in fixed point (`shift` bits).
    fn segment(&mut self, s: &Segment, shift: u32) {
        let up = XY_SHIFT - shift;
        let mut p0 = (s[0] << up, s[1] << up);
        let p1 = (s[2] << up, s[3] << up);
        let color = s[4].clamp(0, 255) as u32;
        let thickness = s[5];
        let flags = s[6];
        self.open();
        if thickness <= 1 {
            self.line_aa(p0, p1, color);
        } else {
            const INV_XY_ONE: f64 = 1.0 / XY_ONE as f64;
            let dx = (p0.0 - p1.0) as f64 * INV_XY_ONE;
            let dy = (p1.1 - p0.1) as f64 * INV_XY_ONE;
            let r = dx * dx + dy * dy;
            let odd = thickness & 1;
            let th = thickness << (XY_SHIFT - 1);
            if r.abs() > f64::EPSILON {
                let r = (th as f64 + odd as f64 * XY_ONE as f64 * 0.5) / r.sqrt();
                let dp = (cv_round(dy * r), cv_round(dx * r));
                let quad = [(p0.0 + dp.0, p0.1 + dp.1), (p0.0 - dp.0, p0.1 - dp.1), (p1.0 - dp.0, p1.1 - dp.1),
                            (p1.0 + dp.0, p1.1 + dp.1)];
                self.fill_convex(&quad, color);
            }
            for i in 0..2 {
                if flags & (i + 1) != 0 {
                    self.fill_convex(&cap(p0, th), color);
                }
                p0 = p1;
            }
        }
        self.close();
    }

    /// The primitives worked out from here to `close` are one group's.
    fn open(&mut self) {
        self.seen = None;
        self.first = self.prims.len() / PRIM;
    }

    fn close(&mut self) {
        if let Some(b) = self.seen {
            let n = self.prims.len() / PRIM - self.first;
            self.groups.extend(b.iter().map(|&v| v as i32 as u32));
            self.groups.extend_from_slice(&[self.first as u32, n as u32, 0, 0]);
        }
    }

    /// One shape of a mask, in fixed point (`shift` bits).
    fn shape(&mut self, s: &Shape, shift: u32) {
        let up = XY_SHIFT - shift;
        match s {
            Shape::Line(s) => self.segment(s, shift),
            Shape::Convex(v, color) => {
                let v: Vec<Pt> = v.iter().map(|p| (p[0] << up, p[1] << up)).collect();
                self.open();
                self.fill_convex(&v, *color as u32);
                self.close();
            }
            Shape::Disc(c, r, color) => {
                self.open();
                self.fill_convex(&cap((c[0] << up, c[1] << up), r << up), *color as u32);
                self.close();
            }
        }
    }

    /// LineAA(pt1, pt2) (16 fractional bits): its walk's start, steps and end tables, after clipping it to the mask.
    fn line_aa(&mut self, mut pt1: Pt, mut pt2: Pt, color: u32) {
        if !clip_line(self.w << XY_SHIFT, self.h << XY_SHIFT, &mut pt1, &mut pt2) {
            return;
        }
        let (mut x1, mut y1) = pt1;
        let (mut x2, mut y2) = pt2;
        let (dx, dy) = (x2 - x1, y2 - y1);
        let (ax, ay) = (dx.abs(), dy.abs());
        let (major, start, minor, step, ecount, i, j);
        if ax > ay {
            let dy = if dx < 0 { -dy } else { dy };
            if dx < 0 {
                std::mem::swap(&mut x1, &mut x2);
                std::mem::swap(&mut y1, &mut y2);
            }
            let y_step = (((dy as u64) << XY_SHIFT) as i64) / (ax | 1);
            x2 += XY_ONE;
            ecount = (x2 >> XY_SHIFT) - (x1 >> XY_SHIFT);
            let jj = -(x1 & (XY_ONE - 1));
            y1 += ((y_step * jj) >> XY_SHIFT) + (XY_ONE >> 1);
            (major, start, minor, step) = (0u32, x1 >> XY_SHIFT, y1, y_step);
            i = (x1 >> (XY_SHIFT - 7)) & 0x78;
            j = (x2 >> (XY_SHIFT - 7)) & 0x78;
        } else {
            let dx = if dy < 0 { -dx } else { dx };
            if dy < 0 {
                std::mem::swap(&mut x1, &mut x2);
                std::mem::swap(&mut y1, &mut y2);
            }
            let x_step = (((dx as u64) << XY_SHIFT) as i64) / (ay | 1);
            y2 += XY_ONE;
            ecount = (y2 >> XY_SHIFT) - (y1 >> XY_SHIFT);
            let jj = -(y1 & (XY_ONE - 1));
            x1 += ((x_step * jj) >> XY_SHIFT) + (XY_ONE >> 1);
            (major, start, minor, step) = (1u32, y1 >> XY_SHIFT, x1, x_step);
            i = (y1 >> (XY_SHIFT - 7)) & 0x78;
            j = (y2 >> (XY_SHIFT - 7)) & 0x78;
        }
        let mut slope = (step >> (XY_SHIFT - 5)) & 0x3f;
        if step < 0 {
            slope ^= 0x3f;
        }
        let slope = if slope & 0x20 != 0 { 0x100 } else { SLOPE[slope as usize] };
        let t0 = slope << 7;
        let t1 = ((0x78 - i) | 4) * slope;
        let t2 = (j | 4) * slope;
        let mut ep = [0i64; 9];
        ep[8] = slope;
        ep[1] = (((((j - i) & 0x78) | 4) * slope) >> 8) & 0x1ff;
        ep[3] = ep[1];
        ep[2] = (t1 >> 8) & 0x1ff;
        ep[4] = (((((j - i) + 0x80) | 4) * slope) >> 8) & 0x1ff;
        ep[5] = ((t1 + t0) >> 8) & 0x1ff;
        ep[6] = (t2 >> 8) & 0x1ff;
        ep[7] = ((t2 + t0) >> 8) & 0x1ff;
        let pack = |a: usize| (ep[a] | ep[a + 1] << 9 | ep[a + 2] << 18) as u32;
        // the pixels it reaches: steps start .. start + ecount along, the three about the minor coordinate across
        let (m0, m1) = (minor, minor + ecount * step);
        let (lo, hi) = ((m0.min(m1) >> XY_SHIFT) - 1, (m0.max(m1) >> XY_SHIFT) + 1);
        let b = if major == 0 { [start, lo, start + ecount, hi] } else { [lo, start, hi, start + ecount] };
        let words = [LINE | major << 1 | color << 8, start as i32 as u32, minor as i32 as u32, step as i32 as u32,
                     ecount as i32 as u32, pack(0), pack(3), pack(6)];
        self.prim(words, b);
    }

    /// FillConvexPoly(v) with LINE_AA (16 fractional bits): its edges blended as LineAA, then its scanlines set, each
    /// span between the two edges OpenCV walks down from the top vertex, as bands of scanlines over which both stay.
    fn fill_convex(&mut self, v: &[Pt], color: u32) {
        let n = v.len();
        let delta = XY_ONE >> 1;
        let mut p0 = v[n - 1];
        let (mut xmin, mut xmax, mut ymin, mut ymax) = (v[0].0, v[0].0, v[0].1, v[0].1);
        let mut imin = 0;
        for (i, &p) in v.iter().enumerate() {
            if p.1 < ymin {
                ymin = p.1;
                imin = i;
            }
            ymax = ymax.max(p.1);
            xmax = xmax.max(p.0);
            xmin = xmin.min(p.0);
            self.line_aa(p0, p, color);
            p0 = p;
        }
        let xmin = (xmin + delta) >> XY_SHIFT;
        let xmax = (xmax + delta) >> XY_SHIFT;
        let ymin = (ymin + delta) >> XY_SHIFT;
        let ymax = (ymax + delta) >> XY_SHIFT;
        if n < 3 || xmax < 0 || ymax < 0 || xmin >= self.w || ymin >= self.h {
            return;
        }
        let ymax = ymax.min(self.h - 1);
        // each edge: (vertex index, its step round the polygon, x, dx, the scanline it ends on)
        let mut e = [(imin, 1usize, -XY_ONE, 0i64, ymin), (imin, n - 1, -XY_ONE, 0i64, ymin)];
        let mut edges = n as i64;
        let mut y = ymin;
        let bands0 = self.bands.len() / BAND;
        let (mut lo, mut hi) = (i64::MAX, i64::MIN);
        loop {
            if y < ymax || y == ymin {
                for edge in e.iter_mut() {
                    if y < edge.4 {
                        continue;
                    }
                    let (mut idx0, di) = (edge.0, edge.1);
                    let mut idx = (idx0 + di) % n;
                    loop {
                        let go = edges > 0;
                        edges -= 1;
                        if !go {
                            break;
                        }
                        let ty = (v[idx].1 + delta) >> XY_SHIFT;
                        if ty > y {
                            let (xs, xe) = (v[idx0].0, v[idx].0);
                            *edge = (idx, di, xs, ((xe - xs) * 2 + (ty - y)) / (2 * (ty - y)), ty);
                            break;
                        }
                        idx0 = idx;
                        idx = (idx + di) % n;
                    }
                }
            }
            if edges < 0 {
                break;
            }
            let next = e[0].4.min(e[1].4);
            let last = if next >= ymax { ymax } else { next - 1 };
            // the scanlines y ..= last of the frame (those above it only move the edges on)
            if last >= 0 {
                let from = y.max(0);
                let x = [e[0].2 + (from - y) * e[0].3, e[1].2 + (from - y) * e[1].3];
                let dx = [e[0].3, e[1].3];
                let k = last - from;
                for c in 0..2 {
                    for xx in [x[c], x[c] + k * dx[c]] {
                        lo = lo.min(xx);
                        hi = hi.max(xx);
                    }
                }
                let word = |v: i64| v as i32 as u32;
                let approx = |v: i64| (v as f32).to_bits();
                self.bands.extend_from_slice(&[word(from), word(last), word(x[0]), word(dx[0]), word(x[1]), word(dx[1]),
                                               approx(x[0]), approx(dx[0]), approx(x[1]), approx(dx[1])]);
            }
            e[0].2 += (last + 1 - y) * e[0].3;
            e[1].2 += (last + 1 - y) * e[1].3;
            y = last + 1;
            if y > ymax {
                break;
            }
        }
        let count = self.bands.len() / BAND - bands0;
        if count > 0 {
            let b = [lo >> XY_SHIFT, self.bands[bands0 * BAND] as i32 as i64, hi >> XY_SHIFT, ymax];
            self.prim([FILL | color << 8, bands0 as u32, count as u32, 0, 0, 0, 0, 0], b);
        }
    }
}

/// EllipseEx(center, (th, th), 0, 0, 360, thickness -1)'s polygon: ellipse2Poly's points of a circle of radius `th`
/// (16 fractional bits) at its step for that radius, rounded, repeats dropped.
fn cap(c: Pt, th: i64) -> Vec<Pt> {
    let delta = (th + (XY_ONE >> 1)) >> XY_SHIFT;
    let delta = if delta < 3 { 90 } else if delta < 10 { 30 } else if delta < 15 { 18 } else { 5 };
    let (alpha, beta) = (SIN[450] as f64, SIN[0] as f64);
    let (cx, cy, r) = (c.0 as f64, c.1 as f64, th as f64);
    let mut v: Vec<Pt> = Vec::new();
    let mut prev: Pt = (-1, -1);
    let mut i = 0;
    while i < 360 + delta {
        let angle = i.min(360) as usize;
        let x = r * SIN[450 - angle] as f64;
        let y = r * SIN[angle] as f64;
        let (px, py) = (cx + x * alpha - y * beta, cy + x * beta + y * alpha);
        let mut q = (cv_round(px / XY_ONE as f64) << XY_SHIFT, cv_round(py / XY_ONE as f64) << XY_SHIFT);
        q.0 += cv_round(px - q.0 as f64);
        q.1 += cv_round(py - q.1 as f64);
        if q != prev {
            v.push(q);
            prev = q;
        }
        i += delta;
    }
    if v.len() <= 1 {
        v = vec![c, c];
    }
    v
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    w: u32,
    h: u32,
    first: u32,
    groups: u32,
    at: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

/// Bytes of `n` masks of w x h (one u32 a pixel).
pub fn mask_bytes(n: usize, w: u32, h: u32) -> u64 {
    n as u64 * w as u64 * h as u64 * 4
}

/// `masks` (each a list of segments, in the order cv2 draws them, ends with `shift` fractional bits) drawn on masks
/// of w x h starting at 0, into `out` one after another (a u32 a pixel: mask_bytes).
pub fn draw(cx: &mut Ctx, masks: &[&[Segment]], shift: u32, size: (u32, u32), out: &wgpu::Buffer) {
    raster(cx, masks, |t, s| t.segment(s, shift), size, out);
}

/// What a mask is drawn of with LINE_AA besides lines (cv2.line): a filled convex polygon (cv2.fillConvexPoly) and a
/// filled circle (cv2.circle), each with the byte it draws.
pub enum Shape {
    Line(Segment),
    Convex(Vec<[i64; 2]>, u8),
    Disc([i64; 2], i64, u8),
}

/// cv2.polylines(points, closed, thickness): its segments with the caps OpenCV gives each.
pub fn path(points: &[[i64; 2]], closed: bool, thickness: i64, color: i64, out: &mut Vec<Shape>) {
    let n = points.len();
    if n == 0 {
        return;
    }
    let (mut p, first) = if closed { (points[n - 1], 0) } else { (points[0], 1) };
    let mut flags = if closed { 2 } else { 3 };
    for q in &points[first..] {
        out.push(Shape::Line([p[0], p[1], q[0], q[1], color, thickness, flags]));
        p = *q;
        flags = 2;
    }
}

/// The points cv2.circle draws a circle's line through (`shift` fractional bits, those of the centre and radius).
pub fn circle(c: [i64; 2], r: i64, shift: u32) -> Vec<[i64; 2]> {
    let up = XY_SHIFT - shift;
    // (lost past `shift`: the raster takes whole steps of it, a 4096th of a px)
    cap((c[0] << up, c[1] << up), r << up).iter().map(|p| [(p.0 + (1 << up >> 1)) >> up, (p.1 + (1 << up >> 1)) >> up]).collect()
}

/// `draw` for masks of any shapes.
pub fn shapes(cx: &mut Ctx, masks: &[&[Shape]], shift: u32, size: (u32, u32), out: &wgpu::Buffer) {
    raster(cx, masks, |t, s| t.shape(s, shift), size, out);
}

fn raster<T>(cx: &mut Ctx, masks: &[&[T]], put: impl Fn(&mut Tables, &T), (w, h): (u32, u32), out: &wgpu::Buffer) {
    let mut t = Tables { w: w as i64, h: h as i64, prims: Vec::new(), bands: Vec::new(), groups: Vec::new(), seen: None,
                         first: 0 };
    let mut ranges = Vec::with_capacity(masks.len());
    for shapes in masks {
        let g0 = t.groups.len() / GROUP;
        for s in shapes.iter() {
            put(&mut t, s);
        }
        ranges.push((g0 as u32, (t.groups.len() / GROUP - g0) as u32));
    }
    let k = cx.kernel("fx_lines", SRC, "raster");
    let prims = cx.table("lines.prims", if t.prims.is_empty() { &[0u32; PRIM] } else { &t.prims[..] });
    let bands = cx.table("lines.bands", if t.bands.is_empty() { &[0u32; BAND] } else { &t.bands[..] });
    let groups = cx.table("lines.groups", if t.groups.is_empty() { &[0u32; GROUP] } else { &t.groups[..] });
    let filter = cx.table("lines.filter", &FILTER);
    for (m, &(first, groups_n)) in ranges.iter().enumerate() {
        let u = cx.uniform(&Params { w, h, first, groups: groups_n, at: m as u32 * w * h, pad0: 0, pad1: 0, pad2: 0 });
        cx.pass(&k, &[(0, &u), (1, &groups), (2, &prims), (3, &bands), (4, &filter), (5, out)], crate::gpu::tiles(w, h));
    }
}
