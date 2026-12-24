//! What the report must never miss, and must never say of a good thing.
use glam::{DVec2, DVec3};
use mk_geo::{LatheOpts, Mesh, Poly, SweepOpts, ellipse, lathe, sweep};
use mk_shape::eyes::*;

/// A cup and its handle, sunk 2 mm into the wall; `lift` raises the handle's top.
fn mug(lift: f64) -> Vec<Item> {
    let (r, h, w) = (0.04, 0.09, 0.004);
    let mut p = vec![DVec2::ZERO, DVec2::new(r, 0.0)];
    p.extend((1..=20).map(|i| DVec2::new(r, h * i as f64 / 20.0)));
    p.extend((0..=20).map(|i| DVec2::new(r - w, h - (h - w) * i as f64 / 20.0)));
    p.push(DVec2::new(0.0, w));
    let path: Vec<DVec3> = (0..=24)
        .map(|i| {
            let a = std::f64::consts::PI * (i as f64 / 24.0 - 0.5);
            DVec3::new(r - 0.002 + 0.032 * a.cos().max(0.0).powf(0.7), 0.0, 0.045 + 0.025 * a.sin() + lift * (0.5 + 0.5 * a.sin()))
        })
        .collect();
    let out = |m: Mesh| if m.volume() < 0.0 { m.flip() } else { m };
    let body = out(lathe(&p, LatheOpts { seg: 64, ..Default::default() }));
    let handle = out(sweep(&path, &ellipse(0.004, 0.006, 16), SweepOpts { up: DVec3::Y, ..Default::default() }));
    vec![Item::new("body", Poly::from_mesh(&body)), Item::new("handle", Poly::from_mesh(&handle))]
}

fn edited(k: usize, f: impl Fn(&mut Poly)) -> Vec<Item> {
    let mut v = mug(0.0);
    let mut m = (*v[k].mesh).clone();
    f(&mut m);
    v[k].mesh = m.into();
    v
}

fn moved(by: DVec3) -> Vec<Item> {
    let mut v = mug(0.0);
    v[1].at += by;
    v
}

#[test]
fn a_good_mug_has_no_problem_and_each_fault_is_named_with_its_place() {
    let report = |items: &[Item]| Eyes::default().report("mug", items);
    let good = report(&mug(0.0));
    assert!(good.problems.is_empty(), "{}", good.text());
    let joint = good.relations.iter().find(|r| r.form == "handle").expect("the handle stands to the body somehow");
    assert_eq!((joint.kind.as_str(), joint.places), ("joins", 2), "{}", good.text());
    assert!((joint.sunk - 0.002).abs() < 2e-4, "sunk {}", joint.sunk);
    let wall = good.forms[0].wall.expect("a cup has a wall");
    assert!((wall[0] - 0.004).abs() < 1e-4, "{wall:?}");

    let face = 64 * 8 + 5;
    let at = {
        let m = &mug(0.0)[0].mesh;
        m.centre(face)
    };
    let cases: [(&str, Vec<Item>, Option<DVec3>); 7] = [
        ("floats", moved(DVec3::new(0.02, 0.0, 0.0)), None),
        ("comes out", moved(DVec3::new(-0.0045, 0.0, 0.0)), None),
        ("flipped", edited(0, |m| m.reverse_face(face)), Some(at)),
        ("hole", edited(0, |m| {
            let mut n = 0;
            m.retain_faces(|_| {
                n += 1;
                n - 1 != face
            });
        }), Some(at)),
        ("inside out", edited(1, |m| m.reverse_faces()), None),
        // the wall pressed in from inside until 0.6 mm are left
        ("thin", edited(0, |m| {
            for p in &mut m.v {
                let (q, d) = (p.truncate(), (*p - DVec3::new(-0.036, 0.0, 0.045)).length());
                if q.length() < 0.0365 && q.length() > 0.03 {
                    let k = 1.0 + 0.0034 / 0.036 * (1.0 - (d / 0.02).min(1.0).powi(2)).max(0.0);
                    (p.x, p.y) = (p.x * k, p.y * k);
                }
            }
        }), Some(DVec3::new(-0.0385, 0.0, 0.045))),
        ("twice", { let mut v = mug(0.0); let mut c = v[1].clone(); c.name = "other".into(); v.push(c); v }, None),
    ];
    for (kind, items, at) in cases {
        let r = report(&items);
        let p = r.problems.iter().find(|p| p.kind == kind).unwrap_or_else(|| panic!("{kind} is not named:\n{}", r.text()));
        if let Some(at) = at {
            assert!((DVec3::from(p.at) - at).length() < 0.008, "{kind} at {:?}, not {at}", p.at);
        }
    }
}

#[test]
fn a_second_look_says_what_changed_and_a_photo_where_it_is_off() {
    let mut eyes = Eyes::default();
    eyes.report("mug", &mug(0.0));
    let r = eyes.report("mug", &moved(DVec3::new(0.003, 0.0, 0.0)));
    assert!(r.changed.iter().any(|c| c.form == "handle" && c.kind == "moved" && (c.amount - 0.003).abs() < 1e-6), "{}", r.text());
    assert!(!r.changed.iter().any(|c| c.form == "body"), "{}", r.text());

    // a mask of the mug with the handle's top 2 mm higher
    let look = eyes.look(&mug(0.002));
    let (lo, hi) = look.frame();
    let view = View::side("front").unwrap().framing(lo, hi);
    let o = look.outline(&view, [800, 800]);
    let px: Vec<[u8; 4]> = (0..800 * 800).map(|i| if o.covers(i % 800, i / 800) { [0, 0, 0, 255] } else { [255; 4] }).collect();
    let mask = Mask::of(&px, [800, 800]).unwrap();
    assert!(mask.doubts.is_empty(), "{:?}", mask.doubts);
    let a = against(&eyes.look(&mug(0.0)), "front", &mask, &View::side("front").unwrap()).unwrap();
    let m = &a.misses[0];
    assert!(m.form == "handle" && m.to[2] > 0.0015 && (m.off - 0.002).abs() < 5e-4, "{}", a.text());
    assert!(a.overlap > 0.97, "{}", a.text());
}

/// A photo of the mug: `colour` of it by how deep a pixel lies in it (pixels), before a ground of `ground`.
fn photo(look: &Look, ground: u8, colour: impl Fn(f64) -> f64) -> (Vec<[u8; 4]>, Outline) {
    let (lo, hi) = look.frame();
    let o = look.outline(&View::side("front").unwrap().framing(lo, hi), [600, 600]);
    let on = |x: isize, y: isize| o.covers(x, y);
    let px = (0..600 * 600isize)
        .map(|i| {
            let (x, y) = (i % 600, i / 600);
            let deep = (1..=12).find(|r| [(*r, 0), (-r, 0), (0, *r), (0, -r)].iter().any(|(a, b)| !on(x + a, y + b))).unwrap_or(13);
            let v = if on(x, y) { colour(deep as f64) } else { ground as f64 };
            let v = v.round() as u8;
            [v, v, v, 255]
        })
        .collect();
    (px, o)
}

#[test]
fn a_light_thing_on_a_light_ground_is_found_or_said_not_to_be() {
    let look = Eyes::default().look(&mug(0.0));
    // five levels of 255 at its rim, a dozen within: white on white. A soft shadow lies on the ground beneath it.
    let (mut px, o) = photo(&look, 255, |deep| 250.0 - deep * 0.6);
    let foot = o.frame().unwrap()[1][1] as usize;
    for y in foot - 60..600 {
        for x in (0..600).filter(|&x| !o.covers(x as isize, y as isize)) {
            let r = ((x as f64 - 260.0) / 170.0).hypot((y as f64 - foot as f64) / 45.0);
            let v = (255.0 - 30.0 * (1.0 - r).max(0.0).powf(1.5)).round() as u8;
            px[y * 600 + x] = [v, v, v, 255];
        }
    }
    let mask = Mask::of(&px, [600, 600]).unwrap();
    let (mut both, mut any) = (0, 0);
    for (i, v) in mask.on.iter().enumerate() {
        let (a, b) = (*v > 0.5, o.covers(i as isize % 600, i as isize / 600));
        both += usize::from(a && b);
        any += usize::from(a || b);
    }
    assert!(both * 1000 > any * 985, "{both} of {any}: {:?} {:?}", mask.doubts, mask.unsure());
    let a = against(&look, "front", &mask, &View::side("front").unwrap()).unwrap();
    assert!(a.unsure.is_none() && a.overlap > 0.98, "{}", a.text());

    // the same, but its upper half is just the ground's colour: no number is told
    let (px, _) = photo(&look, 255, |deep| 250.0 - deep * 0.6);
    let gone: Vec<[u8; 4]> = px.iter().enumerate().map(|(i, p)| if i / 600 < 330 && (i % 600) % 40 > 6 { [255; 4] } else { *p }).collect();
    let text = match Mask::of(&gone, [600, 600]) {
        Ok(m) => against(&look, "front", &m, &View::side("front").unwrap()).unwrap().text(),
        Err(e) => e.to_string(),
    };
    assert!(!text.contains("outline 9") && !text.contains("outline 8"), "{text}");
}

#[test]
fn what_is_left_is_told_by_form_and_by_one_move() {
    let look = |items: &[Item]| Eyes::default().look(items);
    let (px, _) = photo(&look(&moved(DVec3::new(0.0, 0.0, 0.004))), 255, |_| 60.0);
    let mask = Mask::of(&px, [600, 600]).unwrap();
    let a = against(&look(&mug(0.0)), "front", &mask, &View::side("front").unwrap()).unwrap();
    let left: f64 = a.runs.iter().map(|r| r.share).sum();
    assert!(a.runs.iter().filter(|r| r.share > 1e-3).all(|r| r.form == "handle"), "{}", a.text());
    assert!((left - (1.0 - a.overlap)).abs() < 0.3 * (1.0 - a.overlap), "{left}: {}", a.text());
    let w = &a.wholes[0];
    assert!(w.form == "handle" && w.kind == "move" && (w.by[2] - 0.004).abs() < 6e-4 && w.by[0].abs() < 6e-4 && w.takes > 0.8, "{}", a.text());
}

#[test]
fn flat_contact_is_no_depth_and_a_blend_is_no_accident() {
    let plate = Item::new("plate", mk_geo::poly::create_cube(1.0).scale([0.1, 0.1, 0.01]).translate([0.0, 0.0, -0.005]));
    for (name, z) in [("standing on it", 0.01), ("hanging under it", -0.02)] {
        let post = Item::new("post", mk_geo::poly::create_cone(48, 0.02, 0.02, 0.02, true).translate([0.0, 0.0, z]));
        let r = Eyes::default().report(name, &[plate.clone(), post]);
        assert!(r.relations.len() == 1 && r.relations[0].sunk < 1e-5 && r.relations[0].kind != "joins", "{name}: {}", r.text());
        assert!(r.problems.is_empty(), "{name}: {}", r.text());
    }
    // pushed in 4 mm it is 4 mm deep, wherever the two stand
    for at in [DVec3::ZERO, DVec3::new(0.3, -0.2, 0.7)] {
        let mut post = Item::new("post", mk_geo::poly::create_cone(48, 0.02, 0.02, 0.02, true));
        let mut plate = plate.clone();
        (post.at, plate.at) = (at + DVec3::new(0.0, 0.0, 0.006), at);
        let r = Eyes::default().report("pushed in", &[plate, post]);
        assert!((r.relations[0].sunk - 0.004).abs() < 1e-5, "{}", r.text());
    }
    // a fillet in two pieces between two forms that were joined on purpose
    use mk_shape::forms::{Form, Joint};
    let cube = |name: &str, size: [f64; 3], at: [f64; 3]| Form::new(mk_geo::poly::create_cube(1.0).scale(size).translate(at)).named(name);
    let mut post = cube("post", [0.02, 0.02, 0.05], [0.0, 0.0, 0.02]);
    post.joints.push(Joint { to: "plate".into(), at: Vec::new(), sink: 0.005, blend: 0.003 });
    let piece = |name: &str, x: f64| cube(name, [0.008, 0.018, 0.008], [x, 0.0, 0.002]);
    post.parts.push(Form::group(vec![piece("blend0", 0.011), piece("blend1", -0.011)]).named("blend"));
    let r = Eyes::default().report("post", &items(&[cube("plate", [0.1, 0.1, 0.01], [0.0, 0.0, -0.005]), post], &[]));
    assert!(r.good(), "{}", r.text());
}

#[test]
fn a_movement_is_told_where_it_goes_wrong() {
    let cube = |name: &str, size: [f64; 3], at: [f64; 3]| {
        let mut i = Item::new(name, mk_geo::poly::create_cube(1.0).scale(size));
        i.at = at.into();
        i
    };
    // a hand lifts a disk off a table; for a while the disk stays behind, later the hand goes through it
    let moments: Vec<Moment> = (0..60)
        .map(|k| {
            let z = 0.2 + 0.002 * k as f64;
            let slip = if (20..26).contains(&k) { -0.03 } else { 0.0 };
            let deep = if (40..45).contains(&k) { 0.006 } else { 0.0 };
            let items = vec![
                cube("table", [1.0, 1.0, 0.02], [0.0, 0.0, 0.0]),
                cube("hand", [0.08, 0.08, 0.02], [0.0, 0.0, z - 0.012 + deep]),
                cube("disk", [0.09, 0.09, 0.004], [0.0, 0.0, z + slip * 3.0]),
            ];
            Moment { t: k as f64 / 30.0, items }
        })
        .collect();
    let told = watch(&mut Eyes::default(), &moments);
    let has = |words: &[&str]| told.iter().any(|t| words.iter().all(|w| t.contains(w)));
    assert!(has(&["hand and disk come apart", "0.67 s", "0.83 s"]), "{told:#?}");
    assert!(has(&["hand goes", "into disk", "1.33 s", "1.47 s"]), "{told:#?}");
    assert!(has(&["nothing holds disk"]), "{told:#?}");
    assert!(!has(&["table"]), "{told:#?}");
}

#[test]
fn a_look_kept_in_a_file_is_the_same_look() {
    let path = std::env::temp_dir().join(format!("eyes-{}.look", std::process::id()));
    let mut eyes = Eyes::default();
    eyes.look(&mug(0.0)).save(&path).unwrap();
    let mut other = Eyes::default();
    other.last = Look::load(&mut Eyes::default(), &path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let same = other.report("mug", &mug(0.0));
    assert!(!same.changed.iter().any(|c| c.amount > 1e-5), "{}", same.text());
}

#[test]
fn a_pin_far_from_the_middle_is_not_inside_out_and_an_empty_form_is_only_empty() {
    // tiny pieces metres from the form's middle: their volume must not be read off sums that are a million times larger
    let mut wall = mk_geo::poly::create_cube(1.0).scale([3.4, 0.01, 4.4]);
    for i in 0..12 {
        let at = [-1.65 + 0.3 * i as f64, -0.005, 2.1 - 0.01 * i as f64];
        wall.append(&mk_geo::poly::create_uvsphere(8, 6, 1.0).scale([0.004, 0.003, 0.004]).translate(at));
    }
    let r = Eyes::default().report("wall", &[Item::new("wall", wall), Item::new("nothing", Poly::default())]);
    assert!(r.problems.len() == 1 && r.problems[0].kind == "empty", "{}", r.text());
}

#[test]
fn a_part_of_a_part_is_found_by_its_last_name_unless_two_have_it() {
    use mk_shape::fit::Size;
    let cube = |name: &str, x: f64| {
        let mut i = Item::new(name, mk_geo::poly::create_cube(1.0).scale([0.02 + x, 0.01, 0.01]));
        i.at.x = x;
        i
    };
    let look = Eyes::default().look(&[cube("dial/button", 0.0), cube("left/foot", 0.1), cube("right/foot", 0.2)]);
    let size = |of: &str| Size { of: of.into(), along: "width".into(), metres: 0.02 };
    assert!((size("button").of(&look).unwrap() - 0.02).abs() < 1e-6);
    assert!((size("left/foot").of(&look).unwrap() - 0.12).abs() < 1e-6);
    assert!(size("foot").check(&look).is_err());
}
