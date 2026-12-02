//! A 128-bit digest of what a picture is drawn from (looks_gpu.rs: a look job whose whole input is an earlier job's is
//! not drawn again, its file a copy of that job's): two SipHash streams (std's DefaultHasher, the same in every run of
//! one binary) keyed apart by what they begin with, every run of values preceded by its length. Values go in as their
//! bits, so -0.0 and 0.0 differ, as do two NaNs of other payloads: a digest may tell two inputs apart that draw the same
//! picture, never the other way.

use std::hash::{DefaultHasher, Hasher};

#[derive(Clone)]
pub struct Digest(DefaultHasher, DefaultHasher);

impl Default for Digest {
    fn default() -> Digest {
        Digest::new()
    }
}

impl Digest {
    pub fn new() -> Digest {
        let (mut a, mut b) = (DefaultHasher::new(), DefaultHasher::new());
        a.write_u64(0x6d6b_725f_6c6f_6f6b);
        b.write_u64(0x9e37_79b9_7f4a_7c15);
        Digest(a, b)
    }

    /// A run of plain values, its length first.
    pub fn pod<T: bytemuck::Pod>(&mut self, v: &[T]) -> &mut Digest {
        let b: &[u8] = bytemuck::cast_slice(v);
        for h in [&mut self.0, &mut self.1] {
            h.write_usize(b.len());
            h.write(b);
        }
        self
    }

    pub fn u64(&mut self, v: u64) -> &mut Digest {
        self.pod(&[v])
    }

    pub fn finish(&self) -> [u64; 2] {
        [self.0.finish(), self.1.finish()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_are_kept_apart_and_bits_count() {
        let of = |runs: &[&[u8]]| {
            let mut d = Digest::new();
            for r in runs {
                d.pod(r);
            }
            d.finish()
        };
        assert_eq!(of(&[b"ab", b"c"]), of(&[b"ab", b"c"]));
        assert_ne!(of(&[b"ab", b"c"]), of(&[b"a", b"bc"]));
        let f = |v: f32| *Digest::new().pod(&[v]).finish().first().unwrap();
        assert_ne!(f(0.0), f(-0.0));
        let d = Digest::new().finish();
        assert_ne!(d[0], d[1]);
    }
}
