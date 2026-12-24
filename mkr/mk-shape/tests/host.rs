//! A shape file from its text to what is said of it and to the part a scene gets.
use mk_base::{palette, table::Table};
use mk_kit::{Clock, Kit};
use mk_shape::host::{Bench, mcp, part, source::{Home, Source}};
use serde_json::{Value, json};

const MUG: &str = r##""""A mug."""
height = param(0.095, 0.06, 0.14, "rim above the table")
radius = param(0.041, 0.03, 0.06)
body = lathe([(0, 0), (radius * 0.86, 0), (radius, 0.012), (radius, height)], wall=0.004, round=0.0015)
handle = sweep(arc((0, 0, 0.022), (0, 0, 0.075), bulge=0.034), oval(0.012, 0.008))
attach(handle.ends, body.side(0), sink=0.002)
paint(body + handle, base="rose", rough=0.35, coat=0.6)
use("grip", handle.middle, facing=handle.out, radius=0.005)
check(gap(handle, body) > 0.02, "room for three fingers")
check(stands(body), "stands on the table")
"##;

fn source(text: &str) -> Source {
    Source { text: text.into(), file: "thing.shape".into(), home: Home::default() }
}
fn bench() -> Bench {
    source("").bench().expect("the default palette")
}
fn made(text: &str, slots: &str) -> anyhow::Result<mk_kit::Part> {
    let clock = Clock { start: 1, end: 120, fps: 60, fps_base: 1.0, frame0: None, frame: 1 };
    let mut k = Kit::for_prop("thing", clock, palette::get(palette::DEFAULT, [])?);
    let slots: toml::Table = slots.parse()?;
    let card = part::build(&mut k, &Table::new(&slots, "thing"), &source(text))?;
    k.finish(card)
}

#[test]
fn a_mug_says_what_it_is() {
    let mut b = bench();
    let m = b.run(MUG, "mug.shape", &[], 0.0).unwrap_or_else(|e| panic!("{e}"));
    let names: Vec<&str> = m.thing.forms.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["body", "handle"]);
    let r = b.report(&m);
    let text = r.text();
    assert!(r.checks.len() == 2 && r.checks.iter().all(|c| c.holds), "{text}");
    assert!(r.good(), "{text}");
    assert!((r.size[2] - 0.095).abs() < 1e-6 && r.size[0] > 0.11, "{text}");

    // a check that fails says what was measured
    let tight = MUG.replace("> 0.02", "> 0.2");
    let m = b.run(&tight, "mug.shape", &[("height".into(), json!(0.12))], 0.0).unwrap_or_else(|e| panic!("{e}"));
    let c = &m.thing.checks[0];
    assert!(!c.holds && c.says.contains("gap(handle, body) = "), "{}", c.says);
    assert!((m.thing.forms[0].size().unwrap().z - 0.12).abs() < 1e-6);
}

#[test]
fn an_edit_gives_what_a_fresh_run_gives() {
    let file = "a = box((0.1, 0.1, 0.1))\nhole = cylinder(0.02, 0.2, at=(0, 0, 0.05))\npaint(a, base=\"rose\")\nb = cut(a, hole)\nc = ball(0.03)\nrest(c, on=b)\n";
    let say = |m: &mk_shape::host::bench::Made| -> Value {
        let roles = m.thing.roles();
        m.thing.forms.iter().map(|f| {
            let p = f.poly();
            let looks: std::collections::BTreeSet<&str> = p.mat.iter().map(|m| roles[*m as usize].as_str()).collect();
            json!([f.name, format!("{:.6?}", f.bounds().unwrap()), p.faces.len(), looks])
        }).collect()
    };
    let mut warm = bench();
    warm.run(file, "x.shape", &[], 0.0).unwrap_or_else(|e| panic!("{e}"));
    for (old, new) in [("\"rose\"", "\"foam\""), ("0.1, 0.1, 0.1", "0.1, 0.1, 0.12"), ("paint(a", "paint(hole"), ("rest(c, on=b)", "move(c, (0, 0, 0.3))")] {
        let now = file.replace(old, new);
        let (a, b) = (warm.run(&now, "x.shape", &[], 0.0), bench().run(&now, "x.shape", &[], 0.0));
        assert_eq!(say(&a.unwrap_or_else(|e| panic!("{e}"))), say(&b.unwrap_or_else(|e| panic!("{e}"))), "{new}");
    }
}

#[test]
fn what_reads_the_time_moves() {
    let text = "body = box((0.1, 0.1, 0.02))\nvane = box((0.08, 0.01, 0.04), at=(0, 0, 0.05))\nturn(vane, z=90 * t)\n\
                grass = cylinder(0.004, 0.2, at=(0.2, 0, 0.1))\ngrass = subdivide(grass, 1)\nleaf = bend(grass, 20 * np.sin(3 * t), to=(1, 0, 0))\n\
                paint(leaf, base=\"pine\")\npaint(body, base=\"love\", glow=1 + t)\n";
    let p = made(text, "").unwrap_or_else(|e| panic!("{e:#}"));
    let keyed: Vec<&str> = p.scene.fcurves.iter().map(|c| c.data_path.as_str()).collect();
    let n = |s: &str| keyed.iter().filter(|k| k.contains(s)).count();
    assert_eq!((n("rotation_quaternion"), n("[\"body_glow\"]")), (4, 1), "{keyed:?}");
    assert!((1..8).contains(&n("key_blocks")), "{keyed:?}");
    assert_eq!(p.meta.card["objects"], json!(["thing_body", "thing_vane", "thing_leaf"]));

    // a param of the file is an entry of the prop's table, and a check that does not hold stops the build
    let mug = made(MUG, "height = 0.12\nrose = \"#ff0000\"").unwrap_or_else(|e| panic!("{e:#}"));
    assert_eq!(mug.meta.card["size"][2], 0.12);
    assert!(mug.meta.card["use"]["grip"][0]["center"][0].as_f64().unwrap() > 0.05);
    let e = made(&MUG.replace("> 0.02", "> 0.2"), "").err().expect("a check fails").to_string();
    assert!(e.contains("room for three fingers"), "{e}");
}

/// The steam of a mug stops when the steam of the room it stands in is keyed to stop.
#[test]
fn a_mug_follows_the_room_it_stands_in() {
    let clock = Clock { start: 1, end: 120, fps: 60, fps_base: 1.0, frame0: None, frame: 1 };
    let colours = palette::get(palette::DEFAULT, []).unwrap();
    let none = toml::Table::new();
    let mut sc = mk_scene::Scene::start();
    for (set, name, of) in [(true, "room", "cafe_room"), (false, "tea", "cafe_mug")] {
        let mut k = if set { Kit::for_set(name, clock, colours.clone(), [0.0; 3], 0.0) } else { Kit::for_prop(name, clock, colours.clone()) };
        let card = part::build(&mut k, &Table::new(&none, name), &mk_shape::host::source::open(of).unwrap()).unwrap();
        sc.merge(k.finish(card).unwrap(), None).unwrap();
    }
    let room = sc.get::<mk_scene::Object>("room").unwrap();
    let tea = sc.get::<mk_scene::Object>("tea").unwrap();
    let keys = mk_scene::KeyOptions::interp(mk_scene::Interp::Linear);
    sc.key(room, "[\"steam\"]", 0, &[1.0, 11.0], &[0.6, 0.0], keys).unwrap();
    for (frame, steam) in [(1, 0.6), (6, 0.3), (11, 0.0)] {
        sc.goto(frame).unwrap();
        let got = sc.object(tea).custom.0.get("steam").and_then(|v| v.as_f64()).unwrap();
        assert!((got - steam).abs() < 1e-6, "frame {frame}: {got}, not {steam}");
    }
}

#[test]
fn an_agent_writes_edits_and_looks() {
    let dir = std::env::temp_dir().join(format!("mk-shape-{}", std::process::id()));
    let file = dir.join("mug.shape").display().to_string();
    let call = |id: u32, name: &str, args: Value| json!({"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": {"name": name, "arguments": args}}).to_string();
    let said = [
        json!({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {}}).to_string(),
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}).to_string(),
        call(1, "shape", json!({"file": file, "text": MUG})),
        call(2, "shape", json!({"file": file, "edits": [{"old": "bulge=0.034", "new": "bulge=0.04"}]})),
        call(3, "shape", json!({"file": file, "edits": [{"old": "radius", "new": "r"}]})),
        call(4, "shape", json!({"file": file, "edits": [{"old": "handle = sweep", "new": "handle = swep"}]})),
        call(5, "look", json!({"file": file, "from": ["front"], "size": 64})),
    ].join("\n");
    let mut out = Vec::new();
    mcp::serve(said.as_bytes(), &mut out).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let a: Vec<Value> = String::from_utf8(out).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let text = |i: usize| a[i]["result"]["content"][0]["text"].as_str().unwrap_or("").to_owned();
    assert_eq!(a.len(), 6);
    assert!(a[1]["result"]["isError"] == false && text(1).contains("handle"), "{}", text(1));
    assert!(text(2).contains("changed"), "{}", text(2));
    assert!(a[3]["result"]["isError"] == true && text(3).contains("nothing was written"), "{}", text(3));
    assert!(a[4]["result"]["isError"] == true && text(4).contains("sweep"), "{}", text(4));
    // the file is still wrong: looking says so too
    assert!(a[5]["result"]["isError"] == true);
}

#[test]
fn lists_flat_points_and_a_radius_that_reads_the_same_are_taken() {
    let mut b = bench();
    let m = b.run("a, b = box((0.02, 0.02, 0.02)), box((0.02, 0.02, 0.02))\nmove([a, [b]], (0, 0, 0.1))\nc = rounded(box((0.02, 0.02, 0.006)), 0.003001)\nd, i = kdtree([(0, 0), (3, 4)]).query((3, 3))\ncheck(d == 1.0 and i == 1, 'flat')\n", "a.shape", &[], 0.0).unwrap_or_else(|e| panic!("{e}"));
    let low = |i: usize| m.thing.forms[i].bounds().unwrap().0.z;
    assert!((low(0) - low(1)).abs() < 1e-9 && low(0) > 0.05, "{} {}", low(0), low(1));
    assert!(m.thing.checks.iter().all(|c| c.holds));
}

#[test]
fn every_part_of_a_group_reaches_the_scene() {
    // the third is called as the second would be numbered
    let text = r##"
bells = group(*[ball(0.01, at=(0.05 * i, 0, 0)) for i in range(4)])
lid, lid_2 = box((0.01, 0.01, 0.01)), box((0.02, 0.01, 0.01), at=(0, 0, 0.1))
few = group(lid, box((0.03, 0.01, 0.01), at=(0, 0, 0.2)), copy(lid, (0, 0, 0.3)), lid_2)
paint(bells, base="rose", name="gold")
paint(few, base="#808080", name="tin")
"##;
    let p = made(text, "").unwrap_or_else(|e| panic!("{e:#}"));
    let names: Vec<String> = p.meta.card["objects"].as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_owned()).collect();
    let mut once = names.clone();
    once.sort();
    once.dedup();
    assert_eq!((names.len(), once.len()), (8, 8), "{names:?}");
    let mut sc = mk_scene::Scene::start();
    sc.merge(p, None).unwrap();
    for n in &names {
        let o = sc.get::<mk_scene::Object>(n).unwrap_or_else(|_| panic!("{n} is not in the scene"));
        assert_eq!(sc.object(o).material_slots.len(), 1, "{n} has its paint");
    }
}
