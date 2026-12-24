//! Labels stand where they stood: sizes and boxes of the plain font as Pillow measured them, and ink inside its box.

use mk_base::text::draw::{Align, Anchor, Plane, Type};

#[test]
fn a_label_fills_its_box() {
    let t = Type::plain(20.0);
    assert_eq!(t.bbox("A", Anchor::LeftTop), [0.0, 6.0, 13.0, 20.0]);
    let wide = t.clone().stroked(2.0);
    for (t, anchor, at) in [(&t, Anchor::LeftBase, [10.0, 40.0]), (&wide, Anchor::Middle, [60.0, 30.0])] {
        let [l, top, r, b] = t.bbox("frame 12", anchor);
        let mut p = Plane::new(120, 60);
        t.draw(&mut p, at, "frame 12", anchor);
        let ink = |x: usize, y: usize| p.data[y * p.w + x] > 0.5;
        let inside = |x: usize, y: usize| {
            let (x, y) = (x as f64 - at[0], y as f64 - at[1]);
            (l - 1.0..=r).contains(&x) && (top - 1.0..=b).contains(&y)
        };
        let all: Vec<(usize, usize)> = (0..60).flat_map(|y| (0..120).map(move |x| (x, y))).filter(|(x, y)| ink(*x, *y)).collect();
        assert!(all.len() > 100 && all.iter().all(|(x, y)| inside(*x, *y)), "ink outside the box");
    }
}

#[test]
fn paint_lays_only_the_letters_over_a_picture() {
    let t = Type::plain(16.0);
    let mut img = vec![10u8; 80 * 50 * 3];
    t.paint(&mut img, 80, [70.0, -4.0], "off\nedge", [250, 200, 100]);
    assert!(img.chunks(3).any(|p| p == [250, 200, 100]), "nothing drawn");
    assert_eq!(img[..3], [10; 3], "the picture beside the letters changed");
    let [_, _, r, b] = t.bbox_lines("a\nbb", Align::Left);
    assert!(b > t.pitch() && r > 0.0);
}
