//! A word of screen type written as moved letters and read back.

use glam::{DMat3, DVec3};
use mk_build::fitgeo::{Attr, Became, Drawn, TOL, Topology, Word, decode};

const LETTERS: usize = 5;

/// Three-sided letters, each of its own shape, in a row.
fn letters() -> (Vec<DVec3>, Topology) {
    let mut p = Vec::new();
    let mut tris = Vec::new();
    for i in 0..LETTERS {
        let (x, at) = (i as f64 * 0.3, p.len() as u32);
        let wide = 0.1 + 0.02 * i as f64;
        for (dx, dz) in [(0.0, 0.0), (wide, 0.02), (wide, 0.2), (0.03, 0.25)] {
            p.push(DVec3::new(x + dx, 0.0, -dz));
        }
        tris.extend([[at, at + 1, at + 2], [at, at + 2, at + 3]]);
    }
    let src = (0..p.len() as u32).collect();
    let slots = vec![[0, 0, tris.len()]];
    (p, Topology { tris, slots, src })
}

/// Each frame's points: the word still, turned as one, its letters scattered, a letter pulled out of shape.
fn frame(p: &[DVec3], k: usize) -> Vec<DVec3> {
    let turn = DMat3::from_rotation_y(0.2 * k as f64);
    p.iter()
        .enumerate()
        .map(|(v, q)| match k {
            0 | 1 => turn * *q + DVec3::new(0.1 * k as f64, 0.0, 0.0),
            2 => {
                let i = (v / 4) as f64;
                DMat3::from_rotation_y(0.3 * i) * *q + DVec3::new(0.2 * i, 0.1 * i, 0.0)
            }
            _ => *q + if v == 2 { DVec3::new(0.05, 0.02, 0.0) } else { DVec3::ZERO },
        })
        .collect()
}

#[test]
fn a_word_reads_back_as_it_was_drawn() {
    let (rest, topo) = letters();
    let mut bytes: Vec<u8> = Vec::new();
    let mut put = |b: &[u8], _| {
        bytes.extend_from_slice(b);
        bytes.len() - b.len()
    };
    let mut word = Word::new(5, TOL);
    let mut became = Vec::new();
    let mut drawn = Vec::new();
    for k in 0..4 {
        let p: Vec<[f32; 3]> = frame(&rest, k).iter().map(|q| q.as_vec3().to_array()).collect();
        let up = |v: &[usize; 3]| (DVec3::from(p[v[1]].map(f64::from)) - DVec3::from(p[v[0]].map(f64::from)))
            .cross(DVec3::from(p[v[2]].map(f64::from)) - DVec3::from(p[v[0]].map(f64::from)))
            .normalize();
        let n: Vec<[f32; 3]> = (0..p.len()).map(|v| up(&[v / 4 * 4, v / 4 * 4 + 1, v / 4 * 4 + 2]).as_vec3().to_array()).collect();
        let glow: Vec<f32> = (0..p.len()).map(|v| (k * (v / 4)) as f32).collect();
        let attrs = [Attr { key: "glow", comp: 1, data: &glow }];
        let f = Drawn { p: &p, n: &n, attrs: &attrs };
        became.push(word.add(k, &f, (k == 0).then(|| topo.clone()), &mut put).unwrap());
        drawn.push((p.clone(), glow.clone()));
    }
    assert_eq!(became, [Became::Geom, Became::Word, Became::Bent, Became::Geom]);
    let rec = word.record(0);
    for (k, (p, glow)) in drawn.iter().enumerate() {
        let d = decode(&bytes, &rec, k).unwrap().unwrap();
        assert_eq!(d.position.len(), p.len());
        // letters keep their order when each is of its own shape
        for (v, (a, b)) in d.position.iter().zip(p).enumerate() {
            let far = (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
            assert!(far <= 1.1 * TOL as f32, "frame {k} vertex {v}: {far}");
        }
        assert_eq!(&d.attrs[0].2, glow, "frame {k}");
    }
    assert!(decode(&bytes, &rec, 4).unwrap().is_none(), "a frame never drawn is hidden");
}
