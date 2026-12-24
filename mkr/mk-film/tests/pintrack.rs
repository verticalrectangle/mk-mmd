//! A seat found again as OpenCV found it: a plate that turns and grows before a ground that slides, two small pictures.

use std::io::Read;

use mk_film::pintrack::fit::Similarity;
use mk_film::pintrack::image::Grey;
use mk_film::pintrack::{Ask, Reference, mask};
use serde_json::Value;

#[test]
fn a_seat_is_followed_as_recorded() {
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(&include_bytes!("data/pintrack.bin.gz")[..]).read_to_end(&mut raw).unwrap();
    let (n, rest) = raw.split_at(4);
    let (doc, mut rest) = rest.split_at(u32::from_le_bytes(n.try_into().unwrap()) as usize);
    let doc: Value = serde_json::from_slice(doc).unwrap();
    let numbers = |v: &Value| v.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect::<Vec<_>>();
    let pair = |v: &Value| <[f64; 2]>::try_from(numbers(v)).unwrap();
    let [w, h] = pair(&doc["size"]).map(|v| v as usize);
    let mut next = |w: usize, h: usize| {
        let (data, after) = rest.split_at(w * h);
        rest = after;
        Grey { w, h, data: data.to_vec() }
    };
    let (reference, frame, outline, disc) = (next(w, h), next(w, h), next(w, h), next(w, h));
    let [sw, sh] = pair(&doc["small"]).map(|v| v as usize);
    let small = next(sw, sh);

    let rgb: Vec<u8> = (0..w * h).flat_map(|i| [reference.data[i], frame.data[i], reference.data[(h - 1 - i / w) * w + i % w]]).collect();
    assert!(Grey::of(&rgb, w).shrunk(0.37) == small, "a picture made grey and smaller");

    let area: Vec<_> = doc["area"].as_array().unwrap().iter().map(pair).collect();
    let radius = doc["radius"].as_f64().unwrap();
    let mut ask = Ask { at: pair(&doc["at"]), start: 0.0, end: 1.0, reference: None, area, radius, work: 1080.0 };
    let size = [w as u32, h as u32];
    let taken = mask(w, h, 1.0, size, &ask);
    assert!(taken == outline, "the pixels inside an outline");
    ask.area.clear();
    assert!(mask(w, h, 1.0, size, &ask) == disc, "the pixels round the seat");

    let r = Reference::new(&reference, &taken);
    let corners: Vec<_> = doc["corners"].as_array().unwrap().iter().map(|p| pair(p).map(|v| v as f32)).collect();
    assert_eq!(r.corners, corners);
    let (s, kept, rms) = r.follow(&frame, &Similarity::NONE).unwrap();
    assert_eq!(kept as u64, doc["inliers"].as_u64().unwrap(), "corners kept");
    assert!((rms - doc["rms"].as_f64().unwrap()).abs() < 1e-5, "rms {rms}");
    let want: Vec<_> = doc["similarity"].as_array().unwrap().iter().flat_map(numbers).collect();
    assert!(s.rows().iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-5), "{:?} not {want:?}", s.rows());
}
