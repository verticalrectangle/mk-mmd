//! Compact JSON text (Python's C encoder with `separators=(",", ":")`) indented as `json.dumps(obj, indent=n)` writes
//! it, byte for byte: after `{` or `[` a newline and the next depth's indent (an empty `{}` / `[]` stays on its
//! line), after `,` a newline and the depth's indent, `: ` for `:`, before a closing bracket a newline and the outer
//! depth's indent. Bytes inside strings (an escaped quote included) are copied as they are. The scene file's
//! `scene.json` (`mkmmd/native/model_json.py`): one pass, against several array passes in numpy.

trait Sink {
    fn byte(&mut self, b: u8);
    fn newline(&mut self, spaces: usize);
}

struct Count(usize);

impl Sink for Count {
    #[inline(always)]
    fn byte(&mut self, _b: u8) {
        self.0 += 1;
    }
    #[inline(always)]
    fn newline(&mut self, spaces: usize) {
        self.0 += 1 + spaces;
    }
}

struct Write<'a> {
    out: &'a mut [u8],
    at: usize,
}

impl Sink for Write<'_> {
    #[inline(always)]
    fn byte(&mut self, b: u8) {
        self.out[self.at] = b;
        self.at += 1;
    }
    #[inline(always)]
    fn newline(&mut self, spaces: usize) {
        self.out[self.at] = b'\n';
        self.out[self.at + 1..self.at + 1 + spaces].fill(b' ');
        self.at += 1 + spaces;
    }
}

fn reindent<S: Sink>(a: &[u8], indent: usize, s: &mut S) {
    let mut depth = 0usize;
    let mut i = 0;
    let n = a.len();
    while i < n {
        let c = a[i];
        match c {
            b'"' => {
                // the string up to its closing quote, copied whole
                s.byte(c);
                i += 1;
                while i < n {
                    let d = a[i];
                    s.byte(d);
                    i += 1;
                    if d == b'\\' {
                        if i < n {
                            s.byte(a[i]);
                            i += 1;
                        }
                    } else if d == b'"' {
                        break;
                    }
                }
                continue;
            }
            b'{' | b'[' => {
                s.byte(c);
                if i + 1 < n && (a[i + 1] == b'}' || a[i + 1] == b']') {
                    s.byte(a[i + 1]);
                    i += 2;
                    continue;
                }
                depth += 1;
                s.newline(depth * indent);
            }
            b'}' | b']' => {
                depth = depth.saturating_sub(1);
                s.newline(depth * indent);
                s.byte(c);
            }
            b',' => {
                s.byte(c);
                s.newline(depth * indent);
            }
            b':' => {
                s.byte(c);
                s.byte(b' ');
            }
            _ => s.byte(c),
        }
        i += 1;
    }
}

/// The indented length of the `n` bytes at `text`.
///
/// # Safety
/// `text` points at `n` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_json_indented_len(text: *const u8, n: usize, indent: usize) -> usize {
    let a = unsafe { std::slice::from_raw_parts(text, n) };
    let mut c = Count(0);
    reindent(a, indent, &mut c);
    c.0
}

/// The `n` bytes at `text` indented into `out` (`cap` bytes: `mkr_rig_json_indented_len`'s); the bytes written.
///
/// # Safety
/// `text` points at `n` bytes, `out` at `cap` writable bytes, at least the indented length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn mkr_rig_json_indent(text: *const u8, n: usize, indent: usize, out: *mut u8, cap: usize) -> usize {
    let a = unsafe { std::slice::from_raw_parts(text, n) };
    let o = unsafe { std::slice::from_raw_parts_mut(out, cap) };
    let mut w = Write { out: o, at: 0 };
    reindent(a, indent, &mut w);
    w.at
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ind(s: &str, k: usize) -> String {
        let a = s.as_bytes();
        let mut c = Count(0);
        reindent(a, k, &mut c);
        let mut o = vec![0u8; c.0];
        let mut w = Write { out: &mut o, at: 0 };
        reindent(a, k, &mut w);
        assert_eq!(w.at, c.0);
        String::from_utf8(o).unwrap()
    }

    #[test]
    fn as_python_writes_it() {
        assert_eq!(ind(r#"{"a":[1,2],"b":{},"c":[],"d":"x,\"{[:"}"#, 1),
                   "{\n \"a\": [\n  1,\n  2\n ],\n \"b\": {},\n \"c\": [],\n \"d\": \"x,\\\"{[:\"\n}");
        assert_eq!(ind(r#"["\\",{"k":[[]]}]"#, 2), "[\n  \"\\\\\",\n  {\n    \"k\": [\n      []\n    ]\n  }\n]");
        assert_eq!(ind("3", 1), "3");
    }
}
