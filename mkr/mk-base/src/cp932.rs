//! cp932, the text of MMD's older files.

/// The two-byte characters of cp932, from lead byte 0x81: 189 a lead byte, 0 where there is none.
static CP932: &[u8; 22680] = include_bytes!("cp932.bin");

/// The character of a lead byte and the byte after it; none where cp932 has none.
pub fn two_byte(lead: u8, trail: u8) -> Option<char> {
    let row = match lead {
        0x81..=0x9f => lead - 0x81,
        0xe0..=0xfc => lead - 0xe0 + 0x1f,
        _ => return None,
    } as usize;
    let col = trail.checked_sub(0x40).filter(|c| *c < 189)? as usize;
    let at = 2 * (189 * row + col);
    let code = u16::from_le_bytes([CP932[at], CP932[at + 1]]);
    char::from_u32(code as u32).filter(|c| *c != '\0')
}

/// The text of a zero-ended cp932 field, what cannot be read as U+FFFD.
pub fn text(raw: &[u8]) -> String {
    let raw = raw.split(|b| *b == 0).next().unwrap_or(&[]);
    let mut out = String::with_capacity(raw.len() * 2);
    let mut i = 0;
    while i < raw.len() {
        let b = raw[i];
        i += 1;
        out.push(match b {
            0..=0x80 => b as char,
            0xa0 => '\u{f8f0}',
            0xa1..=0xdf => char::from_u32(0xff61 + (b - 0xa1) as u32).unwrap(),
            0xfd..=0xff => char::from_u32(0xf8f1 + (b - 0xfd) as u32).unwrap(),
            _ => match raw.get(i).and_then(|t| two_byte(b, *t)) {
                Some(c) => {
                    i += 1;
                    c
                }
                None => '\u{fffd}',
            },
        });
    }
    out
}
