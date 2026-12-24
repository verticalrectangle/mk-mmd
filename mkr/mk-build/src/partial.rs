//! What a bake evaluates when only one cast member's tables changed (docs/build_speed.md: One cast member changed): her
//! objects, every object whose print is not the last bake's, and whatever hangs on one of them, followed through. The rest is
//! read from the last bake's record. A scene this cannot be sure of is baked whole, and [`plan`] says why.

use std::collections::{BTreeMap, BTreeSet};

/// The scene of the build.
#[derive(Clone, Copy, Debug)]
pub struct Scene<'a> {
    /// What each object's evaluation reads, in a word.
    pub prints: &'a BTreeMap<String, String>,
    /// The objects each object hangs on.
    pub hangs: &'a BTreeMap<String, BTreeSet<String>>,
    /// What reads the scene in ways no pointer names (physics, geometry nodes, instancing, animated node trees).
    pub unsure: &'a [String],
    /// The objects of the member whose tables changed; none when she is not in the scene.
    pub hers: Option<&'a BTreeSet<String>>,
    pub cameras: &'a [Camera<'a>],
    pub points: &'a [Point<'a>],
    /// It has screen type, instances or point rings.
    pub screen: bool,
    /// The clip search ran on the scene before the frame loop.
    pub searched: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Camera<'a> {
    pub name: &'a str,
    /// what its depth of field focuses on, read with it
    pub focus: Option<&'a str>,
}

/// A layer's point.
#[derive(Clone, Copy, Debug)]
pub struct Point<'a> {
    pub key: &'a str,
    /// the objects its expression reads; none when it reads the scene otherwise than by their names
    pub reads: Option<&'a BTreeSet<String>>,
}

/// What the last bake's record holds.
#[derive(Clone, Copy, Debug)]
pub struct Record<'a> {
    pub prints: &'a BTreeMap<String, String>,
    /// It is of this clip: the same first frame and count.
    pub same_clip: bool,
    /// The bake beside the scene is the one it was made with.
    pub same_bake: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    /// Objects read anew on the frames; the others' readings are the record's.
    pub live: BTreeSet<String>,
    /// Objects evaluated: the live ones, the cameras, what they hang on.
    pub scope: BTreeSet<String>,
    /// Objects whose print is not the record's.
    pub changed: BTreeSet<String>,
    /// The layers' points read anew, by their keys.
    pub points: BTreeSet<String>,
}

/// What a bake for `member` alone evaluates, or why it has to run whole.
pub fn plan(member: &str, s: &Scene, record: Option<&Record>) -> Result<Plan, String> {
    let Some(record) = record else { return Err("no frames record of the last bake".into()) };
    if !record.same_clip {
        return Err("the record is of another clip".into());
    }
    if !record.same_bake {
        return Err("the bake beside the scene is not the one the record was made with".into());
    }
    if !s.unsure.is_empty() {
        return Err(s.unsure[..s.unsure.len().min(3)].join("; "));
    }
    if s.screen {
        return Err("screen type, instances or point rings".into());
    }
    if s.searched {
        return Err("the clip search ran on the scene before the loop".into());
    }
    let Some(hers) = s.hers else { return Err(format!("no cast member '{member}' in the scene")) };

    let changed: BTreeSet<&str> =
        s.prints.iter().filter(|(k, v)| record.prints.get(*k) != Some(v)).map(|(k, _)| k.as_str()).collect();
    let mut users: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (k, on) in s.hangs {
        for d in on {
            users.entry(d).or_default().push(k);
        }
    }
    let seeds = hers.iter().map(String::as_str).chain(changed.iter().copied());
    let live = followed(seeds, |k| users.get(k).into_iter().flatten().copied());
    // the walk would cost what a whole one does, and the clip search twice
    if 5 * live.len() > 4 * s.prints.len() {
        return Err(format!("{} of {} objects are live", live.len(), s.prints.len()));
    }
    let mut points = BTreeSet::new();
    let mut roots = live.clone();
    for p in s.points {
        let Some(reads) = p.reads else {
            return Err(format!("layer point {} reads the scene otherwise than by object names", p.key));
        };
        if reads.iter().any(|k| live.contains(k.as_str()) || !record.prints.contains_key(k)) {
            points.insert(p.key.to_string());
            roots.extend(reads.iter().map(String::as_str));
        }
    }
    roots.extend(s.cameras.iter().flat_map(|c| [Some(c.name), c.focus]).flatten());
    let mut scope = followed(roots, |k| s.hangs.get(k).into_iter().flatten().map(String::as_str));
    scope.retain(|k| s.prints.contains_key(*k));
    let own = |set: BTreeSet<&str>| set.into_iter().map(String::from).collect();
    Ok(Plan { live: own(live), scope: own(scope), changed: own(changed), points })
}

/// The names `from` and every name `next` leads to from them.
fn followed<'a, I: Iterator<Item = &'a str>>(
    from: impl IntoIterator<Item = &'a str>,
    next: impl Fn(&'a str) -> I,
) -> BTreeSet<&'a str> {
    let mut todo: Vec<&str> = from.into_iter().collect();
    let mut seen = BTreeSet::new();
    while let Some(k) = todo.pop() {
        if seen.insert(k) {
            todo.extend(next(k));
        }
    }
    seen
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(names: &[&str]) -> BTreeSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn what_hangs_on_her_is_live_and_what_it_hangs_on_is_evaluated() {
        let all = ["her", "hat", "hat_rig", "lamp", "cam", "wall", "road", "tree", "sky"];
        let old: BTreeMap<String, String> = all.iter().map(|n| (n.to_string(), "1".into())).collect();
        let mut new = old.clone();
        new.insert("lamp".into(), "2".into());
        let hangs = BTreeMap::from([("hat".to_string(), set(&["her", "hat_rig"])), ("cam".to_string(), set(&["road"]))]);
        let (hers, reads, still) = (set(&["her"]), set(&["hat"]), set(&["wall"]));
        let scene = Scene {
            prints: &new,
            hangs: &hangs,
            unsure: &[],
            hers: Some(&hers),
            cameras: &[Camera { name: "cam", focus: Some("tree") }],
            points: &[Point { key: "p", reads: Some(&reads) }, Point { key: "q", reads: Some(&still) }],
            screen: false,
            searched: false,
        };
        let record = Record { prints: &old, same_clip: true, same_bake: true };
        let p = plan("her", &scene, Some(&record)).unwrap();
        assert_eq!(p.live, set(&["hat", "her", "lamp"]));
        assert_eq!(p.scope, set(&["cam", "hat", "hat_rig", "her", "lamp", "road", "tree"]));
        assert_eq!((p.changed, p.points), (set(&["lamp"]), set(&["p"])));

        let none = BTreeMap::new();
        let fresh = Record { prints: &none, ..record };
        assert_eq!(plan("her", &scene, Some(&fresh)), Err("9 of 9 objects are live".into()));
    }
}
