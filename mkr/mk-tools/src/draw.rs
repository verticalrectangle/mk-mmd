//! Drawing on pictures: the lines, shapes and words `mk mark` and a review's marks are made of. A shape's edge covers its
//! pixels in part. A place `(x, y)` is a pixel's index, so a line one pixel wide through `x = 50` fills column 50.

use std::path::Path;

use anyhow::{Context, Result};
use glam::DVec2;
use image::imageops::{self, FilterType};
use mk_base::text::draw::Type;

pub type Rgba = [u8; 4];

/// The middle of a pixel, from its index.
const MIDDLE: DVec2 = DVec2::splat(0.5);
/// Rows a pixel is cut into to cover it by a polygon.
const ROWS: usize = 4;

/// A picture, or a layer laid over one: opacity in the fourth channel.
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub px: Vec<Rgba>,
}

/// A picture file, whatever its ending says.
pub fn open(path: &Path) -> Result<image::DynamicImage> {
    mk_base::picture::open(path)
}

/// `size` scaled by `k`, no side under one pixel.
pub fn scaled([w, h]: [u32; 2], k: f64) -> [u32; 2] {
    [w, h].map(|v| (v as f64 * k).round_ties_even().max(1.0) as u32)
}

impl Picture {
    pub fn new(w: usize, h: usize, colour: Rgba) -> Picture {
        Picture { w, h, px: vec![colour; w * h] }
    }

    /// The colours of an image; its own opacity is left behind.
    pub fn of(im: &image::RgbImage) -> Picture {
        let px = im.pixels().map(|p| [p[0], p[1], p[2], 255]).collect();
        Picture { w: im.width() as usize, h: im.height() as usize, px }
    }

    pub fn open(path: &Path) -> Result<Picture> {
        Ok(Picture::of(&open(path)?.into_rgb8()))
    }

    pub fn image(&self) -> image::RgbImage {
        image::RgbImage::from_fn(self.w as u32, self.h as u32, |x, y| {
            let [r, g, b, _] = self.px[y as usize * self.w + x as usize];
            image::Rgb([r, g, b])
        })
    }

    /// Writes the picture in the format its name's ending says.
    pub fn save(&self, path: &Path) -> Result<()> {
        crate::common::make_room(path)?;
        self.image().save(path).with_context(|| path.display().to_string())
    }

    pub fn resized(&self, [w, h]: [u32; 2]) -> Picture {
        Picture::of(&imageops::resize(&self.image(), w, h, FilterType::Lanczos3))
    }

    pub fn cropped(&self, [x0, y0, x1, y1]: [usize; 4]) -> Picture {
        let rows = self.px.chunks_exact(self.w).skip(y0).take(y1 - y0);
        Picture { w: x1 - x0, h: y1 - y0, px: rows.flat_map(|r| &r[x0..x1]).copied().collect() }
    }

    /// Lays `over` on this picture, its top left at a pixel.
    pub fn paste(&mut self, over: &Picture, [x, y]: [usize; 2]) {
        for (row, from) in self.px.chunks_exact_mut(self.w).skip(y).zip(over.px.chunks_exact(over.w)) {
            row[x..x + over.w].copy_from_slice(from);
        }
    }

    /// Lays a layer of the picture's size over it.
    pub fn composite(&mut self, layer: &Picture) {
        for (p, o) in self.px.iter_mut().zip(&layer.px).filter(|(_, o)| o[3] > 0) {
            let a = o[3] as f32 / 255.0;
            for c in 0..3 {
                p[c] = (p[c] as f32 + (o[c] as f32 - p[c] as f32) * a).round() as u8;
            }
        }
    }

    /// Puts a colour, its opacity with it, in the place of what a pixel held, as far as the shape covers it.
    fn put(&mut self, x: usize, y: usize, colour: Rgba, cover: f64) {
        let p = &mut self.px[y * self.w + x];
        let a = cover.min(1.0) as f32;
        if a <= 0.0 {
            return;
        }
        let clear = p[3] == 0;
        for c in 0..4 {
            let from = if clear && c < 3 { colour[c] } else { p[c] } as f32;
            p[c] = (from + (colour[c] as f32 - from) * a).round() as u8;
        }
    }

    /// Fills where `inside` is above zero: the distance a point (a pixel's middle) lies inside the shape's edge, a pixel's
    /// width of it covering in part.
    fn shape(&mut self, lo: DVec2, hi: DVec2, colour: Rgba, inside: impl Fn(DVec2) -> f64) {
        let clip = |v: f64, end: usize| v.clamp(0.0, end as f64) as usize;
        let (x0, x1) = (clip((lo.x - 1.0).floor(), self.w), clip((hi.x + 1.0).ceil(), self.w));
        let (y0, y1) = (clip((lo.y - 1.0).floor(), self.h), clip((hi.y + 1.0).ceil(), self.h));
        for y in y0..y1 {
            for x in x0..x1 {
                self.put(x, y, colour, inside(DVec2::new(x as f64, y as f64) + MIDDLE) + 0.5);
            }
        }
    }

    /// A straight line, its ends square.
    pub fn line(&mut self, a: DVec2, b: DVec2, colour: Rgba, width: f64) {
        let (a, b) = (a + MIDDLE, b + MIDDLE);
        let (half, length) = (width / 2.0, a.distance(b));
        if length == 0.0 {
            return;
        }
        let u = (b - a) / length;
        self.shape(a.min(b) - half, a.max(b) + half, colour, |p| {
            let q = p - a;
            let (along, across) = (q.dot(u), q.perp_dot(u).abs());
            // a line runs through the middles of its end pixels
            (half - across).min(along + 0.5).min(length + 0.5 - along)
        });
    }

    /// A line through several points, round where it bends.
    pub fn path(&mut self, points: &[DVec2], colour: Rgba, width: f64) {
        points.windows(2).for_each(|p| self.line(p[0], p[1], colour, width));
        if width > 2.0 {
            let r = width / 2.0;
            for c in points.iter().skip(1).take(points.len().saturating_sub(2)).map(|p| *p + MIDDLE) {
                self.shape(c - r, c + r, colour, |p| r - p.distance(c));
            }
        }
    }

    /// Fills the closed shapes `rings`; where two overlap is outside again.
    pub fn polygon(&mut self, rings: &[&[DVec2]], colour: Rgba) {
        let points = || rings.iter().flat_map(|r| r.iter()).map(|p| *p + MIDDLE);
        let top = points().map(|p| p.y).fold(f64::INFINITY, f64::min).max(0.0);
        let bottom = points().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max).min(self.h as f64);
        let (mut cover, mut cuts) = (vec![0.0f64; self.w], Vec::new());
        for y in top.floor() as usize..bottom.max(0.0).ceil() as usize {
            cover.fill(0.0);
            for k in 0..ROWS {
                let at = y as f64 + (k as f64 + 0.5) / ROWS as f64;
                cuts.clear();
                for r in rings {
                    for (i, b) in r.iter().enumerate() {
                        let (a, b) = (r[if i == 0 { r.len() - 1 } else { i - 1 }] + MIDDLE, *b + MIDDLE);
                        if (a.y > at) != (b.y > at) {
                            cuts.push(a.x + (at - a.y) / (b.y - a.y) * (b.x - a.x));
                        }
                    }
                }
                cuts.sort_unstable_by(f64::total_cmp);
                for c in cuts.chunks_exact(2) {
                    let (from, to) = (c[0].clamp(0.0, self.w as f64), c[1].clamp(0.0, self.w as f64));
                    for (x, v) in cover.iter_mut().enumerate().take(to.ceil() as usize).skip(from as usize) {
                        *v += (to.min(x as f64 + 1.0) - from.max(x as f64)).max(0.0) / ROWS as f64;
                    }
                }
            }
            for (x, c) in cover.iter().enumerate().filter(|(_, c)| **c > 0.0) {
                self.put(x, y, colour, *c);
            }
        }
    }

    /// The outline of the ellipse in a box, its width inside the box.
    pub fn ellipse(&mut self, a: DVec2, b: DVec2, colour: Rgba, width: f64) {
        let (c, r) = ((a + b) / 2.0, (b - a).abs() / 2.0 + 0.5);
        let ring = |r: DVec2| -> Vec<DVec2> {
            let n = (r.max_element() * 2.0).ceil().clamp(16.0, 720.0);
            (0..n as usize).map(|i| c + r * DVec2::from_angle(i as f64 / n * std::f64::consts::TAU)).collect()
        };
        let hole = r - width;
        if hole.min_element() > 0.0 {
            self.polygon(&[&ring(r), &ring(hole)], colour);
        } else {
            self.polygon(&[&ring(r)], colour);
        }
    }

    /// The outline of a box, its width inside it.
    pub fn frame(&mut self, a: DVec2, b: DVec2, colour: Rgba, width: f64) {
        let (a, b) = (a.round(), b.round() + 1.0);
        let (c, half) = ((a + b) / 2.0, (b - a) / 2.0);
        self.shape(a, b, colour, |p| {
            let inside = (half - (p - c).abs()).min_element();
            inside.min(width - inside)
        });
    }

    /// A filled box with round corners.
    pub fn rounded(&mut self, a: DVec2, b: DVec2, r: f64, colour: Rgba) {
        let b = b + 1.0;
        let (c, half) = ((a + b) / 2.0, (b - a) / 2.0 - r);
        self.shape(a, b, colour, |p| {
            let q = (p - c).abs() - half;
            r - q.max(DVec2::ZERO).length() - q.max_element().min(0.0)
        });
    }

    /// Words, their top left at a place.
    pub fn text(&mut self, at: DVec2, said: &str, kind: &Type, colour: Rgba) {
        kind.paint::<4>(self.px.as_flattened_mut(), self.w, at.into(), said, colour);
    }

    /// Words with a rim of another colour round them.
    pub fn outlined(&mut self, at: DVec2, said: &str, kind: &Type, colour: Rgba, rim: Rgba, width: f64) {
        // a rim grows the box, and the words stand where they would without it
        self.text(at, said, &kind.clone().stroked(width), rim);
        self.text(at, said, kind, colour);
    }

    /// The two lines of an arrow's point at `b`.
    pub fn barbs(&mut self, a: DVec2, b: DVec2, colour: Rgba, width: f64) {
        let Some(back) = (a - b).try_normalize() else { return };
        for s in [1.0f64, -1.0] {
            let turn = DVec2::from_angle(s * 28f64.to_radians());
            self.line(b, b + turn.rotate(back) * (4.0 * width + 8.0), colour, width);
        }
    }
}

/// A colour as Pillow reads it: `#rgb`, `#rrggbb` (with two more for its opacity), `rgb(r, g, b)`, `hsl(h, s%, l%)`,
/// `hsv(h, s%, v%)` or a name.
pub fn colour(said: &str) -> Option<Rgba> {
    let s = said.trim().to_ascii_lowercase();
    if let Some(hex) = s.strip_prefix('#') {
        let d: Vec<u8> = hex.chars().map(|c| c.to_digit(16).map(|d| d as u8)).collect::<Option<_>>()?;
        return match d.len() {
            3 | 4 => Some([d[0] * 17, d[1] * 17, d[2] * 17, d.get(3).map_or(255, |a| a * 17)]),
            6 | 8 => {
                let at = |i: usize| d[i] * 16 + d[i + 1];
                Some([at(0), at(2), at(4), if d.len() == 8 { at(6) } else { 255 }])
            }
            _ => None,
        };
    }
    if let Some((kind, rest)) = s.split_once('(') {
        let parts: Vec<&str> = rest.strip_suffix(')')?.split(',').map(str::trim).collect();
        let number = |s: &str| s.parse::<f64>().ok();
        let share = |s: &str| Some(number(s.strip_suffix('%')?)? / 100.0);
        let byte = |v: f64| (v * 255.0).round_ties_even().clamp(0.0, 255.0) as u8;
        return match (kind, parts.as_slice()) {
            ("rgb", [r, g, b]) if r.ends_with('%') => Some([byte(share(r)?), byte(share(g)?), byte(share(b)?), 255]),
            ("rgb", [r, g, b]) => Some([r.parse().ok()?, g.parse().ok()?, b.parse().ok()?, 255]),
            ("rgba", [r, g, b, a]) => Some([r.parse().ok()?, g.parse().ok()?, b.parse().ok()?, a.parse().ok()?]),
            ("hsl", [h, s, l]) => {
                let (s, l) = (share(s)?, share(l)?);
                let v = l + s * l.min(1.0 - l);
                let s = if v > 0.0 { 2.0 * (1.0 - l / v) } else { 0.0 };
                let c = mk_base::colour::hsv_to_rgb([number(h)?.rem_euclid(360.0) / 360.0, s, v]).map(byte);
                Some([c[0], c[1], c[2], 255])
            }
            ("hsv" | "hsb", [h, s, v]) => {
                let c = mk_base::colour::hsv_to_rgb([number(h)?.rem_euclid(360.0) / 360.0, share(s)?, share(v)?]).map(byte);
                Some([c[0], c[1], c[2], 255])
            }
            _ => None,
        };
    }
    let hex = NAMES.iter().find(|n| n.0 == s)?.1;
    Some([(hex >> 16) as u8, (hex >> 8) as u8, hex as u8, 255])
}

/// The names of colours.
#[rustfmt::skip]
const NAMES: &[(&str, u32)] = &[
    ("aliceblue", 0xf0f8ff), ("antiquewhite", 0xfaebd7), ("aqua", 0x00ffff), ("aquamarine", 0x7fffd4),
    ("azure", 0xf0ffff), ("beige", 0xf5f5dc), ("bisque", 0xffe4c4), ("black", 0x000000),
    ("blanchedalmond", 0xffebcd), ("blue", 0x0000ff), ("blueviolet", 0x8a2be2), ("brown", 0xa52a2a),
    ("burlywood", 0xdeb887), ("cadetblue", 0x5f9ea0), ("chartreuse", 0x7fff00), ("chocolate", 0xd2691e),
    ("coral", 0xff7f50), ("cornflowerblue", 0x6495ed), ("cornsilk", 0xfff8dc), ("crimson", 0xdc143c),
    ("cyan", 0x00ffff), ("darkblue", 0x00008b), ("darkcyan", 0x008b8b), ("darkgoldenrod", 0xb8860b),
    ("darkgray", 0xa9a9a9), ("darkgreen", 0x006400), ("darkgrey", 0xa9a9a9), ("darkkhaki", 0xbdb76b),
    ("darkmagenta", 0x8b008b), ("darkolivegreen", 0x556b2f), ("darkorange", 0xff8c00), ("darkorchid", 0x9932cc),
    ("darkred", 0x8b0000), ("darksalmon", 0xe9967a), ("darkseagreen", 0x8fbc8f), ("darkslateblue", 0x483d8b),
    ("darkslategray", 0x2f4f4f), ("darkslategrey", 0x2f4f4f), ("darkturquoise", 0x00ced1),
    ("darkviolet", 0x9400d3), ("deeppink", 0xff1493), ("deepskyblue", 0x00bfff), ("dimgray", 0x696969),
    ("dimgrey", 0x696969), ("dodgerblue", 0x1e90ff), ("firebrick", 0xb22222), ("floralwhite", 0xfffaf0),
    ("forestgreen", 0x228b22), ("fuchsia", 0xff00ff), ("gainsboro", 0xdcdcdc), ("ghostwhite", 0xf8f8ff),
    ("gold", 0xffd700), ("goldenrod", 0xdaa520), ("gray", 0x808080), ("green", 0x008000),
    ("greenyellow", 0xadff2f), ("grey", 0x808080), ("honeydew", 0xf0fff0), ("hotpink", 0xff69b4),
    ("indianred", 0xcd5c5c), ("indigo", 0x4b0082), ("ivory", 0xfffff0), ("khaki", 0xf0e68c),
    ("lavender", 0xe6e6fa), ("lavenderblush", 0xfff0f5), ("lawngreen", 0x7cfc00), ("lemonchiffon", 0xfffacd),
    ("lightblue", 0xadd8e6), ("lightcoral", 0xf08080), ("lightcyan", 0xe0ffff), ("lightgoldenrodyellow", 0xfafad2),
    ("lightgray", 0xd3d3d3), ("lightgreen", 0x90ee90), ("lightgrey", 0xd3d3d3), ("lightpink", 0xffb6c1),
    ("lightsalmon", 0xffa07a), ("lightseagreen", 0x20b2aa), ("lightskyblue", 0x87cefa),
    ("lightslategray", 0x778899), ("lightslategrey", 0x778899), ("lightsteelblue", 0xb0c4de),
    ("lightyellow", 0xffffe0), ("lime", 0x00ff00), ("limegreen", 0x32cd32), ("linen", 0xfaf0e6),
    ("magenta", 0xff00ff), ("maroon", 0x800000), ("mediumaquamarine", 0x66cdaa), ("mediumblue", 0x0000cd),
    ("mediumorchid", 0xba55d3), ("mediumpurple", 0x9370db), ("mediumseagreen", 0x3cb371),
    ("mediumslateblue", 0x7b68ee), ("mediumspringgreen", 0x00fa9a), ("mediumturquoise", 0x48d1cc),
    ("mediumvioletred", 0xc71585), ("midnightblue", 0x191970), ("mintcream", 0xf5fffa), ("mistyrose", 0xffe4e1),
    ("moccasin", 0xffe4b5), ("navajowhite", 0xffdead), ("navy", 0x000080), ("oldlace", 0xfdf5e6),
    ("olive", 0x808000), ("olivedrab", 0x6b8e23), ("orange", 0xffa500), ("orangered", 0xff4500),
    ("orchid", 0xda70d6), ("palegoldenrod", 0xeee8aa), ("palegreen", 0x98fb98), ("paleturquoise", 0xafeeee),
    ("palevioletred", 0xdb7093), ("papayawhip", 0xffefd5), ("peachpuff", 0xffdab9), ("peru", 0xcd853f),
    ("pink", 0xffc0cb), ("plum", 0xdda0dd), ("powderblue", 0xb0e0e6), ("purple", 0x800080),
    ("rebeccapurple", 0x663399), ("red", 0xff0000), ("rosybrown", 0xbc8f8f), ("royalblue", 0x4169e1),
    ("saddlebrown", 0x8b4513), ("salmon", 0xfa8072), ("sandybrown", 0xf4a460), ("seagreen", 0x2e8b57),
    ("seashell", 0xfff5ee), ("sienna", 0xa0522d), ("silver", 0xc0c0c0), ("skyblue", 0x87ceeb),
    ("slateblue", 0x6a5acd), ("slategray", 0x708090), ("slategrey", 0x708090), ("snow", 0xfffafa),
    ("springgreen", 0x00ff7f), ("steelblue", 0x4682b4), ("tan", 0xd2b48c), ("teal", 0x008080),
    ("thistle", 0xd8bfd8), ("tomato", 0xff6347), ("turquoise", 0x40e0d0), ("violet", 0xee82ee),
    ("wheat", 0xf5deb3), ("white", 0xffffff), ("whitesmoke", 0xf5f5f5), ("yellow", 0xffff00),
    ("yellowgreen", 0x9acd32),
];
