//! Which characters a font file draws itself (docs/design.md: Text, Fonts): the character map (`cmap`) of a TrueType or
//! OpenType font, or of a collection's first font.
//!
//! A character a font lacks comes out in another face, so measuring a string can never tell a missing glyph: a katakana call
//! set in a Latin-only display face, a kana-only face's "E". The text stage asks this module instead: it warns about the
//! characters a font lacks and takes the cap height from a reference the font really has ([`CAP_REFS`]). Grade A.

use anyhow::{Result, anyhow};
use std::path::Path;

/// What a cap height is measured on: a Latin capital, else katakana RO, else the kanji for mouth (flat-topped: the full
/// height of a kana or kanji face).
pub const CAP_REFS: [char; 4] = ['E', 'H', '\u{30ed}', '\u{53e3}'];

/// The versions of a TrueType / OpenType font's offset table.
const SFNT: [&[u8; 4]; 3] = [b"\x00\x01\x00\x00", b"OTTO", b"true"];

/// Format characters (Unicode's Cf): never drawn, as the control characters.
const FORMAT: [(u32, u32); 21] = [
    (0xAD, 0xAD),
    (0x600, 0x605),
    (0x61C, 0x61C),
    (0x6DD, 0x6DD),
    (0x70F, 0x70F),
    (0x890, 0x891),
    (0x8E2, 0x8E2),
    (0x180E, 0x180E),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x2064),
    (0x2066, 0x206F),
    (0xFEFF, 0xFEFF),
    (0xFFF9, 0xFFFB),
    (0x110BD, 0x110BD),
    (0x110CD, 0x110CD),
    (0x13430, 0x1343F),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0001, 0xE0001),
    (0xE0020, 0xE007F),
];
/// Variation selectors (combining marks, not format characters): nothing is drawn for them and they have no width.
const SELECTORS: [(u32, u32); 2] = [(0xFE00, 0xFE0F), (0xE0100, 0xE01EF)];

/// The code points a font maps to a glyph, as runs in order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Cover(Vec<(u32, u32)>);

impl Cover {
    fn new(mut runs: Vec<(u32, u32)>) -> Cover {
        runs.sort_unstable();
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(runs.len());
        for (a, b) in runs {
            match out.last_mut() {
                Some(last) if a <= last.1.saturating_add(1) => last.1 = last.1.max(b),
                _ => out.push((a, b)),
            }
        }
        Cover(out)
    }

    pub fn has(&self, c: char) -> bool {
        let c = c as u32;
        let i = self.0.partition_point(|r| r.0 <= c);
        i > 0 && c <= self.0[i - 1].1
    }

    /// How many code points.
    pub fn len(&self) -> usize {
        self.0.iter().map(|r| (r.1 - r.0) as usize + 1).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn points(&self) -> impl Iterator<Item = u32> + '_ {
        self.0.iter().flat_map(|r| r.0..=r.1)
    }
}

/// Big-endian numbers; `None` past the end.
struct Font<'a>(&'a [u8]);

impl Font<'_> {
    fn u16(&self, at: usize) -> Option<usize> {
        self.0.get(at..at.checked_add(2)?).map(|b| u16::from_be_bytes([b[0], b[1]]) as usize)
    }

    fn u32(&self, at: usize) -> Option<usize> {
        self.0.get(at..at.checked_add(4)?).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }

    /// Segment mapping to delta values (the BMP): a code in a segment has a glyph when its delta-shifted code, or the glyph
    /// its range offset points at, is not glyph 0; the closing 0xFFFF segment maps nothing.
    fn format4(&self, o: usize, out: &mut Vec<(u32, u32)>) -> Option<()> {
        let seg2 = self.u16(o + 6)?;
        let (ends, starts) = (o + 14, o + 16 + seg2);
        let (deltas, ranges) = (starts + seg2, starts + 2 * seg2);
        for i in (0..seg2 / 2).map(|i| 2 * i) {
            let (end, start) = (self.u16(ends + i)?.min(0xFFFE), self.u16(starts + i)?);
            let (delta, offset) = (self.u16(deltas + i)?, self.u16(ranges + i)?);
            for c in start..=end {
                let glyph = if offset > 0 {
                    match self.u16(ranges + i + offset + 2 * (c - start))? {
                        0 => 0,
                        g => (g + delta) & 0xFFFF,
                    }
                } else {
                    (c + delta) & 0xFFFF
                };
                if glyph != 0 {
                    match out.last_mut() {
                        Some(last) if last.1 + 1 == c as u32 => last.1 += 1,
                        _ => out.push((c as u32, c as u32)),
                    }
                }
            }
        }
        Some(())
    }

    /// Segmented coverage (format 12: each code of a group on its own glyph, counting up from the group's first) or
    /// many-to-one ranges (format 13: the whole group on one glyph).
    fn format12(&self, o: usize, out: &mut Vec<(u32, u32)>, many: bool) -> Option<()> {
        for i in 0..self.u32(o + 12)? {
            let g = o + 16 + 12 * i;
            let (start, end, glyph) = (self.u32(g)?, self.u32(g + 4)?.min(0x10FFFF), self.u32(g + 8)?);
            let start = if many && glyph == 0 { continue } else { start + (glyph == 0) as usize };
            if start <= end {
                out.push((start as u32, end as u32));
            }
        }
        Some(())
    }

    /// `None`: cut short; `Some(None)`: nothing here that can be read.
    fn cmap(&self) -> Option<Option<Cover>> {
        // a collection: its first font; its offsets are from the start of the file too
        let base = if self.0.starts_with(b"ttcf") { self.u32(12)? } else { 0 };
        if !self.0.get(base..).is_some_and(|b| SFNT.iter().any(|v| b.starts_with(*v))) {
            return Some(None);
        }
        let mut cmap = None;
        for i in 0..self.u16(base + 4)? {
            let r = base + 12 + 16 * i;
            if self.0.get(r..r + 4) == Some(b"cmap") {
                cmap = Some(self.u32(r + 8)?);
            }
        }
        let Some(cmap) = cmap else { return Some(None) };
        let (mut out, mut read) = (Vec::new(), false);
        for i in 0..self.u16(cmap + 2)? {
            let r = cmap + 4 + 8 * i;
            let (platform, encoding, o) = (self.u16(r)?, self.u16(r + 2)?, cmap + self.u32(r + 4)?);
            if platform != 0 && !(platform == 3 && (encoding == 1 || encoding == 10)) {
                continue;
            }
            match self.u16(o)? {
                4 => self.format4(o, &mut out)?,
                f @ (12 | 13) => self.format12(o, &mut out, f == 13)?,
                _ => continue,
            }
            read = true;
        }
        Some(read.then(|| Cover::new(out)))
    }
}

/// The code points the font in the bytes `b` maps to a glyph, from every Unicode subtable of its `cmap` (platform 0, or
/// Windows' encodings 1 and 10; formats 4, 12 and 13); `None` when `b` is not a TrueType / OpenType font or collection (a
/// Type 1 font, a WOFF) or has no Unicode map that can be read. An error says the map is cut short.
pub fn read_cmap(b: &[u8]) -> Result<Option<Cover>> {
    Font(b).cmap().ok_or_else(|| anyhow!("the font's character map is cut short"))
}

/// [`read_cmap`] of the font file at `path`.
pub fn codepoints(path: &Path) -> Result<Option<Cover>> {
    let b = crate::reads::read(path).map_err(|e| anyhow!("cannot read {}: {e}", path.display()))?;
    read_cmap(&b).map_err(|e| anyhow!("{}: {e}", path.display()))
}

/// The characters of `s` a font does not draw itself, each once and in order, leaving out spaces, line breaks and what is
/// never drawn (control and format characters, variation selectors); none when the cover is not known.
pub fn missing(cover: Option<&Cover>, s: &str) -> Vec<char> {
    let Some(cover) = cover else { return Vec::new() };
    let within = |c: char, runs: &[(u32, u32)]| runs.iter().any(|r| (r.0..=r.1).contains(&(c as u32)));
    let mut out = Vec::new();
    for c in s.chars() {
        let drawn = !c.is_whitespace() && !c.is_control() && !within(c, &FORMAT) && !within(c, &SELECTORS);
        if drawn && !cover.has(c) && !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

/// The characters a cap height may be measured on, in order of preference: those of [`CAP_REFS`] the font has (the Latin
/// ones when its map is not known).
pub fn cap_refs(cover: Option<&Cover>) -> Vec<char> {
    match cover {
        None => CAP_REFS[..2].to_vec(),
        Some(cover) => CAP_REFS.into_iter().filter(|c| cover.has(*c)).collect(),
    }
}
