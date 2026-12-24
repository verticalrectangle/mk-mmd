//! What a stage relies on: keys seen by the next read, stored values where the scene stands, references that follow a
//! rename and end with a removal, and a scene file that reads back as it was.

use mk_scene::{Data, Interp, KeyOptions, Object, Request, Scene, Then};

fn linear() -> KeyOptions {
    KeyOptions::interp(Interp::Linear)
}

/// A parent keyed along x, its child one metre up, a third object that copies the child's place.
fn small() -> (Scene, [mk_scene::ObjectId; 3]) {
    let mut sc = Scene::start();
    let parent = sc.make_empty("parent", None, None).unwrap();
    let child = sc.make_empty("child", None, Some(parent)).unwrap();
    sc.edit(child).location = [0.0, 0.0, 1.0];
    let copy = sc.make_empty("copy", None, None).unwrap();
    sc.add_constraint(copy, "COPY_LOCATION", |c| c.target = Some("child".into())).unwrap();
    sc.key(parent, "location", 0, &[1.0, 11.0], &[0.0, 10.0], linear()).unwrap();
    (sc, [parent, child, copy])
}

#[test]
fn a_walk_and_where_the_scene_stands() {
    let (mut sc, [parent, child, copy]) = small();
    let mut req = Request::new();
    req.world(child).world(copy);
    let got = sc.sample(&req, &[1.0, 6.0, 11.0], Then::Back).unwrap();
    for ob in [child, copy] {
        let x: Vec<[f32; 2]> = got.matrix_world(ob).unwrap().iter().map(|m| [m.0[0][3], m.0[2][3]]).collect();
        assert_eq!(x, [[0.0, 1.0], [5.0, 1.0], [10.0, 1.0]]);
    }
    sc.goto(3).unwrap();
    assert_eq!(sc.object(parent).location[0], 2.0);
    assert_eq!(sc.world(copy).unwrap().0[0][3], 2.0);
    // Keys written after the frame change wait for the next one.
    sc.key(parent, "location", 0, &[1.0, 11.0], &[0.0, 100.0], linear()).unwrap();
    assert_eq!(sc.object(parent).location[0], 2.0);
    sc.goto(3).unwrap();
    assert_eq!(sc.world(child).unwrap().0[0][3], 20.0);
}

#[test]
fn names_follow_and_end() {
    let (mut sc, [_, child, copy]) = small();
    sc.rename(child, "copy").unwrap();
    assert_eq!(sc[child].name, "copy.001");
    assert_eq!(sc[copy].constraints[0].target.as_deref(), Some("copy.001"));
    sc.goto(6).unwrap();
    assert_eq!(sc.world(copy).unwrap().0[0][3], 5.0);
    sc.remove_object(child).unwrap();
    assert!(sc.find::<Object>("copy.001").is_none() && !sc.has(child));
    assert_eq!(sc[copy].constraints[0].target, None);
}

#[test]
fn saved_and_read() {
    let (mut sc, [parent, _, copy]) = small();
    sc.drive(copy, "location", 2, "SCRIPTED", "x + 1", &[("x", Data::Object(parent), "location[0]")]).unwrap();
    sc.key(copy, "scale", 1, &[1.0, 5.0, 11.0], &[1.0, 3.0, 2.0], KeyOptions::default()).unwrap();
    let dir = std::env::temp_dir().join(format!("mk-scene-{}", std::process::id()));
    sc.save(&dir, Some(6)).unwrap();
    let mut back = Scene::read(&dir).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let (p, c) = (back.get::<Object>("parent").unwrap(), back.get::<Object>("copy").unwrap());
    assert_eq!(back[p].location[0], 5.0);
    assert_eq!(back.keys(c, "scale", 1), sc.keys(copy, "scale", 1));
    assert_eq!(back.world(c).unwrap(), sc.world(copy).unwrap());
    assert_eq!(back.anim(c).unwrap().drivers[0].expression, "x + 1");
}
