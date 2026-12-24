//! numpy's and Python's random streams, bit for bit (grade A): a prop's scatter, a paper's grain and an effect's shake
//! are seeded, so the same seed must draw the same picture as it always has.
//!
//! - [`Rng`]: `numpy.random.default_rng(seed)` (PCG64 seeded by `SeedSequence`).
//! - [`Legacy`]: `numpy.random.RandomState(seed)` (MT19937, the legacy distributions).
//! - [`PyRandom`]: Python's `random.Random(seed)` (MT19937, integer and string seeds).
//!
//! A method draws exactly what numpy's draws for the same call, so the calls after it agree too. Where numpy draws
//! differently for one value and for an array (it does not for anything here), that would be said at the method.
//! The normal and exponential tables (`data/ziggurat.bin`) are numpy's own constants (BSD-3-Clause, the NumPy
//! Developers): layers `k`, `w`, `f` of the normal, then of the exponential, 256 little-endian 64-bit words each.

use sha2::{Digest, Sha512};

static ZIGGURAT: &[u8; 6 * 2048] = include_bytes!("../data/ziggurat.bin");

#[inline(always)]
fn word(table: usize, i: usize) -> u64 {
    let at = table * 2048 + i * 8;
    u64::from_le_bytes(ZIGGURAT[at..at + 8].try_into().unwrap())
}

#[inline(always)]
fn real(table: usize, i: usize) -> f64 {
    f64::from_bits(word(table, i))
}

unsafe extern "C" {
    // The C library's, as numpy calls them: Rust's own `ln_1p`, `exp`, `pow` may be another implementation's bits.
    safe fn log1p(x: f64) -> f64;
    safe fn log1pf(x: f32) -> f32;
    safe fn expm1(x: f64) -> f64;
    safe fn exp(x: f64) -> f64;
    safe fn log(x: f64) -> f64;
    safe fn pow(x: f64, y: f64) -> f64;
    safe fn sin(x: f64) -> f64;
    safe fn cos(x: f64) -> f64;
}

const TWO_53: f64 = 1.0 / 9007199254740992.0;

/// What a generator can be seeded with: one integer or a list of them (`default_rng(7)`, `default_rng([7, 3])`).
/// A negative integer is numpy's `ValueError`; here a panic, since no caller passes one.
pub trait Seed {
    fn words(&self) -> Vec<u32>;
}

fn push_int(v: u128, out: &mut Vec<u32>) {
    let mut v = v;
    loop {
        out.push(v as u32);
        v >>= 32;
        if v == 0 {
            return;
        }
    }
}

macro_rules! int_seed {
    ($($t:ty),*) => {$(
        impl Seed for $t {
            fn words(&self) -> Vec<u32> {
                let mut out = Vec::new();
                push_int(u128::try_from(*self).expect("expected non-negative integer"), &mut out);
                out
            }
        }
        impl Seed for &[$t] {
            fn words(&self) -> Vec<u32> {
                self.iter().flat_map(|v| v.words()).collect()
            }
        }
        impl<const N: usize> Seed for [$t; N] {
            fn words(&self) -> Vec<u32> {
                self.iter().flat_map(|v| v.words()).collect()
            }
        }
    )*};
}
int_seed!(i32, u32, i64, u64, usize);

/// `SeedSequence(entropy).generate_state(4, uint64)`.
fn seed_sequence(entropy: &[u32]) -> [u64; 4] {
    const MULT_A: u32 = 0x931e_8875;
    const MULT_B: u32 = 0x58f3_8ded;
    let mut hash = 0x43b0_d7e5_u32;
    let mut hashmix = |mut v: u32| {
        v ^= hash;
        hash = hash.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hash);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| {
        let r = 0xca01_f9dd_u32.wrapping_mul(x).wrapping_sub(0x4973_f715_u32.wrapping_mul(y));
        r ^ (r >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0));
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                pool[dst] = mix(pool[dst], hashmix(pool[src]));
            }
        }
    }
    for &e in entropy.iter().skip(4) {
        for p in &mut pool {
            *p = mix(*p, hashmix(e));
        }
    }
    let mut hash = 0x8b51_f9dd_u32;
    let mut half = [0u32; 8];
    for (i, h) in half.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hash;
        hash = hash.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hash);
        *h = v ^ (v >> 16);
    }
    std::array::from_fn(|i| half[2 * i] as u64 | (half[2 * i + 1] as u64) << 32)
}

/// `numpy.random.default_rng(seed)`.
#[derive(Clone, Debug)]
pub struct Rng {
    state: u128,
    inc: u128,
    /// The unused high half of the last 64-bit word a 32-bit draw split.
    half: Option<u32>,
}

/// The logarithm of the gamma function, as numpy works it out for its own draws.
fn log_gamma(x: f64) -> f64 {
    const A: [f64; 10] = [
        8.333333333333333e-02, -2.777777777777778e-03, 7.936507936507937e-04, -5.952380952380952e-04, 8.417508417508418e-04,
        -1.917526917526918e-03, 6.410256410256410e-03, -2.955065359477124e-02, 1.796443723688307e-01, -1.39243221690590e+00,
    ];
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { (7.0 - x) as i64 } else { 0 };
    let mut top = x + n as f64;
    let x2 = (1.0 / top) * (1.0 / top);
    let sum = A[..9].iter().rev().fold(A[9], |g, a| g * x2 + a);
    let mut out = sum / top + 0.5 * 1.8378770664093453 + (top - 0.5) * log(top) - top;
    for _ in 0..n {
        out -= log(top - 1.0);
        top -= 1.0;
    }
    out
}

impl Rng {
    pub fn new(seed: impl Seed) -> Self {
        let s = seed_sequence(&seed.words());
        let start = (s[0] as u128) << 64 | s[1] as u128;
        let stream = (s[2] as u128) << 64 | s[3] as u128;
        let mut r = Rng { state: 0, inc: stream << 1 | 1, half: None };
        r.step();
        r.state = r.state.wrapping_add(start);
        r.step();
        r
    }

    #[inline(always)]
    fn step(&mut self) {
        const MULT: u128 = 2549297995355413924 << 64 | 4865540595714422341;
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        ((self.state >> 64) as u64 ^ self.state as u64).rotate_right((self.state >> 122) as u32)
    }

    #[inline(always)]
    fn next_u32(&mut self) -> u32 {
        if let Some(h) = self.half.take() {
            return h;
        }
        let v = self.next_u64();
        self.half = Some((v >> 32) as u32);
        v as u32
    }

    /// `rng.random()`: in [0, 1).
    #[inline(always)]
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * TWO_53
    }

    /// `rng.random(n)`.
    pub fn randoms(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.random()).collect()
    }

    /// `rng.random(n, dtype=numpy.float32)`: from 32-bit words.
    pub fn randoms_f32(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.random_f32()).collect()
    }

    /// `rng.uniform(low, high)`.
    #[inline(always)]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random()
    }

    /// `rng.uniform(low, high, n)`. An (n, k) array draws n * k values in row order: ask for n * k.
    pub fn uniforms(&mut self, low: f64, high: f64, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.uniform(low, high)).collect()
    }

    /// `rng.uniform(low, high, (n, K))`, a row at a time.
    pub fn uniform_rows<const K: usize>(&mut self, low: f64, high: f64, n: usize) -> Vec<[f64; K]> {
        (0..n).map(|_| std::array::from_fn(|_| self.uniform(low, high))).collect()
    }

    /// `rng.standard_normal()`.
    #[inline]
    pub fn standard_normal(&mut self) -> f64 {
        const R: f64 = 3.654_152_885_361_009;
        const INV_R: f64 = 0.273_661_237_329_758_27;
        loop {
            let r = self.next_u64();
            let i = (r & 0xff) as usize;
            let r = r >> 8;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * real(1, i);
            if r & 1 != 0 {
                x = -x;
            }
            if rabs < word(0, i) {
                return x;
            }
            if i == 0 {
                loop {
                    let xx = -INV_R * log1p(-self.random());
                    let yy = -log1p(-self.random());
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 != 0 { -(R + xx) } else { R + xx };
                    }
                }
            } else if (real(2, i - 1) - real(2, i)) * self.random() + real(2, i) < exp(-0.5 * x * x) {
                return x;
            }
        }
    }

    fn random_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16777216.0)
    }

    fn standard_normal_f32(&mut self) -> f32 {
        const R: f32 = 3.654_152_9;
        const INV_R: f32 = 0.273_661_24;
        // numpy's tables of 23 bits are its 52-bit ones rounded
        let low = |i: usize| real(2, i) as f32;
        loop {
            let r = self.next_u32();
            let i = (r & 0xff) as usize;
            let rabs = r >> 9;
            let mut x = rabs as f32 * (real(1, i) * (1u64 << 29) as f64) as f32;
            if r >> 8 & 1 != 0 {
                x = -x;
            }
            if u64::from(rabs) < (word(0, i) + (1 << 28)) >> 29 {
                return x;
            }
            if i == 0 {
                loop {
                    let xx = -INV_R * log1pf(-self.random_f32());
                    let yy = -log1pf(-self.random_f32());
                    if yy + yy > xx * xx {
                        return if rabs >> 8 & 1 != 0 { -(R + xx) } else { R + xx };
                    }
                }
            } else if f64::from((low(i - 1) - low(i)) * self.random_f32() + low(i)) < exp(-0.5 * f64::from(x) * f64::from(x)) {
                return x;
            }
        }
    }

    /// `standard_normal(n, dtype=float32)`.
    pub fn standard_normals_f32(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.standard_normal_f32()).collect()
    }

    /// `rng.standard_normal(n)`.
    pub fn standard_normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.standard_normal()).collect()
    }

    /// `rng.normal(mean, sd)`.
    #[inline(always)]
    pub fn normal(&mut self, mean: f64, sd: f64) -> f64 {
        mean + sd * self.standard_normal()
    }

    /// `rng.normal(mean, sd, n)`.
    pub fn normals(&mut self, mean: f64, sd: f64, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal(mean, sd)).collect()
    }

    /// `rng.lognormal(mean, sigma)`.
    pub fn lognormal(&mut self, mean: f64, sigma: f64) -> f64 {
        exp(self.normal(mean, sigma))
    }

    /// `rng.standard_exponential()`.
    pub fn standard_exponential(&mut self) -> f64 {
        const R: f64 = 7.697_117_470_131_05;
        loop {
            let r = self.next_u64() >> 3;
            let i = (r & 0xff) as usize;
            let r = r >> 8;
            let x = r as f64 * real(4, i);
            if r < word(3, i) {
                return x;
            }
            if i == 0 {
                return R - log1p(-self.random());
            }
            if (real(5, i - 1) - real(5, i)) * self.random() + real(5, i) < exp(-x) {
                return x;
            }
        }
    }

    /// `rng.power(a)`.
    pub fn power(&mut self, a: f64) -> f64 {
        pow(-expm1(-self.standard_exponential()), 1.0 / a)
    }

    /// `rng.poisson(lam)`.
    pub fn poisson(&mut self, lam: f64) -> i64 {
        if lam == 0.0 {
            return 0;
        }
        if lam >= 10.0 {
            return self.poisson_many(lam);
        }
        let floor = exp(-lam);
        let (mut n, mut prod) = (0, 1.0);
        loop {
            prod *= self.random();
            if prod <= floor {
                return n;
            }
            n += 1;
        }
    }

    /// `poisson` for `lam` of 10 or more (Hörmann's PTRS).
    fn poisson_many(&mut self, lam: f64) -> i64 {
        let root = lam.sqrt();
        let b = 0.931 + 2.53 * root;
        let a = -0.059 + 0.02483 * b;
        let inv = 1.1239 + 1.1328 / (b - 3.4);
        let sure = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = self.random() - 0.5;
            let v = self.random();
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lam + 0.43).floor();
            if us >= 0.07 && v <= sure {
                return k as i64;
            }
            if k < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            if log(v) + log(inv) - log(a / (us * us) + b) <= -lam + k * log(lam) - log_gamma(k + 1.0) {
                return k as i64;
            }
        }
    }

    /// A value in 0..=`top` (Lemire's method, 32-bit words when `top` fits them, as numpy).
    #[inline]
    fn below_or(&mut self, top: u64) -> u64 {
        if top == 0 {
            return 0;
        }
        if top == u32::MAX as u64 {
            return self.next_u32() as u64;
        }
        if top < u32::MAX as u64 {
            let n = top as u32 + 1;
            let mut m = self.next_u32() as u64 * n as u64;
            if (m as u32) < n {
                let least = (u32::MAX - top as u32) % n;
                while (m as u32) < least {
                    m = self.next_u32() as u64 * n as u64;
                }
            }
            return m >> 32;
        }
        if top == u64::MAX {
            return self.next_u64();
        }
        let n = top + 1;
        let mut m = self.next_u64() as u128 * n as u128;
        if (m as u64) < n {
            let least = (u64::MAX - top) % n;
            while (m as u64) < least {
                m = self.next_u64() as u128 * n as u128;
            }
        }
        (m >> 64) as u64
    }

    /// `rng.integers(low, high)`: `high` excluded. Panics when the range is empty, as numpy raises.
    #[inline]
    pub fn integers(&mut self, low: i64, high: i64) -> i64 {
        assert!(low < high, "low >= high");
        low.wrapping_add(self.below_or((high.wrapping_sub(low) as u64).wrapping_sub(1)) as i64)
    }

    /// `rng.integers(low, high, n)`.
    pub fn integers_n(&mut self, low: i64, high: i64, n: usize) -> Vec<i64> {
        (0..n).map(|_| self.integers(low, high)).collect()
    }

    /// An index drawn as `rng.choice(n)` or `rng.choice(list_of_n)` draws it.
    #[inline]
    pub fn index(&mut self, n: usize) -> usize {
        self.below_or(n as u64 - 1) as usize
    }

    /// `rng.choice(items)`.
    pub fn choice<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.index(items.len())]
    }

    /// Indices of `rng.choice(n, size)` (with replacement).
    pub fn indices(&mut self, n: usize, size: usize) -> Vec<usize> {
        (0..size).map(|_| self.index(n)).collect()
    }

    /// Indices of `rng.choice(n, size, p=p)` (with replacement).
    pub fn indices_p(&mut self, p: &[f64], size: usize) -> Vec<usize> {
        let cdf = cumulative(p);
        (0..size).map(|_| { let u = self.random(); cdf.partition_point(|&c| c <= u) }).collect()
    }

    /// Index of `rng.choice(n, p=p)`: one draw.
    pub fn index_p(&mut self, p: &[f64]) -> usize {
        self.indices_p(p, 1)[0]
    }

    /// Indices of `rng.choice(n, size, replace=False)`.
    pub fn sample(&mut self, n: usize, size: usize) -> Vec<usize> {
        assert!(size <= n, "Cannot take a larger sample than population when replace is False");
        if n > 10000 && size > n / 50 {
            let mut all: Vec<usize> = (0..n).collect();
            self.sample_shuffle(&mut all, (n - size).max(1));
            return all.split_off(n - size);
        }
        // Floyd's method: a value drawn before is replaced by the last one possible.
        let mut out: Vec<usize> = Vec::with_capacity(size);
        let mut seen = std::collections::HashSet::with_capacity(size);
        for j in n - size..n {
            let v = self.below_or(j as u64) as usize;
            let v = if seen.insert(v) { v } else { seen.insert(j); j };
            out.push(v);
        }
        self.sample_shuffle(&mut out, 1);
        out
    }

    /// Indices of `rng.choice(n, size, replace=False, p=p)`.
    pub fn sample_p(&mut self, p: &[f64], size: usize) -> Vec<usize> {
        let mut p = p.to_vec();
        let mut found: Vec<usize> = Vec::with_capacity(size);
        while found.len() < size {
            let u = self.randoms(size - found.len());
            for &i in &found {
                p[i] = 0.0;
            }
            let cdf = cumulative(&p);
            for u in u {
                let i = cdf.partition_point(|&c| c <= u);
                if !found.contains(&i) {
                    found.push(i);
                }
            }
        }
        found
    }

    /// The shuffle inside `choice(replace=False)`: it draws as `integers` does, `shuffle` below by masked rejection.
    fn sample_shuffle(&mut self, items: &mut [usize], first: usize) {
        for i in (first..items.len()).rev() {
            let j = self.below_or(i as u64) as usize;
            items.swap(i, j);
        }
    }

    /// `rng.shuffle(items)` (rows of an array: pass the rows).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let mask = u32::MAX >> (i as u32).leading_zeros();
            let j = loop {
                let v = self.next_u32() & mask;
                if v as usize <= i {
                    break v as usize;
                }
            };
            items.swap(i, j);
        }
    }

    /// `rng.permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..n).collect();
        self.shuffle(&mut all);
        all
    }
}

/// `p.cumsum() / p.sum()` as numpy's `choice` makes it.
fn cumulative(p: &[f64]) -> Vec<f64> {
    let mut sum = 0.0;
    let mut cdf: Vec<f64> = p.iter().map(|v| { sum += v; sum }).collect();
    let last = *cdf.last().expect("'a' cannot be empty unless no samples are taken");
    cdf.iter_mut().for_each(|c| *c /= last);
    cdf
}

/// MT19937, the word source of numpy's `RandomState` and of Python's `random`.
#[derive(Clone)]
struct Twister {
    key: [u32; 624],
    at: usize,
}

impl Twister {
    fn from_int(seed: u32) -> Self {
        let mut key = [0u32; 624];
        key[0] = seed;
        for i in 1..624 {
            key[i] = 1812433253u32.wrapping_mul(key[i - 1] ^ (key[i - 1] >> 30)).wrapping_add(i as u32);
        }
        Twister { key, at: 624 }
    }

    fn from_words(init: &[u32]) -> Self {
        let mut t = Twister::from_int(19650218);
        let k = &mut t.key;
        let (mut i, mut j) = (1, 0);
        for _ in 0..init.len().max(624) {
            k[i] = (k[i] ^ (k[i - 1] ^ (k[i - 1] >> 30)).wrapping_mul(1664525)).wrapping_add(init[j]).wrapping_add(j as u32);
            i += 1;
            j = (j + 1) % init.len();
            if i == 624 {
                k[0] = k[623];
                i = 1;
            }
        }
        for _ in 0..623 {
            k[i] = (k[i] ^ (k[i - 1] ^ (k[i - 1] >> 30)).wrapping_mul(1566083941)).wrapping_sub(i as u32);
            i += 1;
            if i == 624 {
                k[0] = k[623];
                i = 1;
            }
        }
        k[0] = 0x8000_0000;
        t
    }

    fn next_u32(&mut self) -> u32 {
        if self.at == 624 {
            let k = &mut self.key;
            for i in 0..624 {
                let y = (k[i] & 0x8000_0000) | (k[(i + 1) % 624] & 0x7fff_ffff);
                k[i] = k[(i + 397) % 624] ^ (y >> 1) ^ if y & 1 != 0 { 0x9908_b0df } else { 0 };
            }
            self.at = 0;
        }
        let mut y = self.key[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67108864.0 + b) * TWO_53
    }
}

/// `numpy.random.RandomState(seed)`.
#[derive(Clone)]
pub struct Legacy {
    mt: Twister,
    gauss: Option<f64>,
}

impl Legacy {
    pub fn new(seed: u32) -> Self {
        Legacy { mt: Twister::from_int(seed), gauss: None }
    }

    /// `rs.random_sample()`, `rs.rand()`.
    pub fn random(&mut self) -> f64 {
        self.mt.random()
    }

    /// `rs.rand(n)`; an (n, k) array: n * k.
    pub fn randoms(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.random()).collect()
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.random()
    }

    pub fn uniforms(&mut self, low: f64, high: f64, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.uniform(low, high)).collect()
    }

    /// `rs.randn()`, `rs.standard_normal()`.
    pub fn standard_normal(&mut self) -> f64 {
        if let Some(g) = self.gauss.take() {
            return g;
        }
        loop {
            let x = 2.0 * self.random() - 1.0;
            let y = 2.0 * self.random() - 1.0;
            let r2 = x * x + y * y;
            if r2 < 1.0 && r2 != 0.0 {
                let f = (-2.0 * log(r2) / r2).sqrt();
                self.gauss = Some(f * x);
                return f * y;
            }
        }
    }

    /// `rs.normal(mean, sd)`.
    pub fn normal(&mut self, mean: f64, sd: f64) -> f64 {
        mean + sd * self.standard_normal()
    }

    pub fn normals(&mut self, mean: f64, sd: f64, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal(mean, sd)).collect()
    }

    /// A value in 0..=`top` by masked rejection.
    fn below_or(&mut self, top: u64) -> u64 {
        if top == 0 {
            return 0;
        }
        let mask = u64::MAX >> top.leading_zeros();
        loop {
            let v = if top <= u32::MAX as u64 {
                self.mt.next_u32() as u64
            } else {
                (self.mt.next_u32() as u64) << 32 | self.mt.next_u32() as u64
            } & mask;
            if v <= top {
                return v;
            }
        }
    }

    /// `rs.randint(low, high)`: `high` excluded.
    pub fn randint(&mut self, low: i64, high: i64) -> i64 {
        assert!(low < high, "low >= high");
        low + self.below_or((high - low - 1) as u64) as i64
    }

    /// `rs.choice(items)`.
    pub fn choice<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.randint(0, items.len() as i64) as usize]
    }

    /// `rs.shuffle(items)`.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below_or(i as u64) as usize;
            items.swap(i, j);
        }
    }

    /// `rs.permutation(n)`.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut all: Vec<usize> = (0..n).collect();
        self.shuffle(&mut all);
        all
    }
}

/// Python's `random.Random(seed)`.
#[derive(Clone)]
pub struct PyRandom {
    mt: Twister,
    gauss: Option<f64>,
}

impl PyRandom {
    /// An integer seed (its absolute value, as Python takes it).
    pub fn new(seed: i64) -> Self {
        let mut w = Vec::new();
        push_int(seed.unsigned_abs() as u128, &mut w);
        PyRandom { mt: Twister::from_words(&w), gauss: None }
    }

    /// A string seed: the bytes with their SHA-512 behind them, read as one big-endian integer.
    pub fn from_text(seed: &str) -> Self {
        let mut bytes = seed.as_bytes().to_vec();
        bytes.extend(Sha512::digest(seed.as_bytes()));
        let mut w: Vec<u32> = bytes.rchunks(4).map(|c| c.iter().fold(0, |a, &b| a << 8 | b as u32)).collect();
        while w.len() > 1 && w.last() == Some(&0) {
            w.pop();
        }
        PyRandom { mt: Twister::from_words(&w), gauss: None }
    }

    pub fn random(&mut self) -> f64 {
        self.mt.random()
    }

    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    /// Python's `_randbelow(n)`.
    pub fn below(&mut self, n: usize) -> usize {
        assert!(n > 0, "empty range");
        let bits = usize::BITS - n.leading_zeros();
        loop {
            // `getrandbits`: 32 bits a word, the low word first, the last one's high bits.
            let r = if bits <= 32 {
                (self.mt.next_u32() >> (32 - bits)) as usize
            } else {
                let low = self.mt.next_u32() as usize;
                low | ((self.mt.next_u32() >> (64 - bits)) as usize) << 32
            };
            if r < n {
                return r;
            }
        }
    }

    /// `r.randint(a, b)`: both ends included.
    pub fn randint(&mut self, a: i64, b: i64) -> i64 {
        a + self.below((b - a + 1) as usize) as i64
    }

    /// `r.randrange(n)`.
    pub fn randrange(&mut self, n: usize) -> usize {
        self.below(n)
    }

    pub fn choice<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }

    /// Index of `r.choices(items, weights)[0]`.
    pub fn weighted(&mut self, weights: &[f64]) -> usize {
        let mut sum = 0.0;
        let cum: Vec<f64> = weights.iter().map(|w| { sum += w; sum }).collect();
        let x = self.random() * (sum + 0.0);
        cum[..cum.len() - 1].partition_point(|&c| c <= x)
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i + 1);
            items.swap(i, j);
        }
    }

    /// Indices of `r.sample(range(n), k)`.
    pub fn sample(&mut self, n: usize, k: usize) -> Vec<usize> {
        assert!(k <= n, "Sample larger than population or is negative");
        // Python swaps in a pool when the set it would keep instead is the bigger of the two.
        let mut set_size = 21usize;
        if k > 5 {
            set_size += 4usize.pow(((k * 3) as f64).log(4.0).ceil() as u32);
        }
        if n <= set_size {
            let mut pool: Vec<usize> = (0..n).collect();
            return (0..k).map(|i| { let j = self.below(n - i); let v = pool[j]; pool[j] = pool[n - i - 1]; v }).collect();
        }
        let mut seen = std::collections::HashSet::with_capacity(k);
        (0..k).map(|_| loop { let j = self.below(n); if seen.insert(j) { break j; } }).collect()
    }

    /// `r.gauss(mu, sigma)`.
    pub fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let z = self.gauss.take().unwrap_or_else(|| {
            let turn = self.random() * std::f64::consts::TAU;
            let len = (-2.0 * log(1.0 - self.random())).sqrt();
            self.gauss = Some(sin(turn) * len);
            cos(turn) * len
        });
        mu + z * sigma
    }
}
