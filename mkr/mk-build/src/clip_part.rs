//! The clip search of a bake in which only some objects changed (docs/build_speed.md: One cast member changed), and which
//! objects a camera made again needs: what the last search kept (the least depth on every camera's frame and the thing it is
//! of, and where every thing was: [`Reach`]) put together with what a search among the changed things finds.
//!
//! The least of a set of things is the least of the least of its parts, and a thing that did not change is where it was: so
//! a kept depth of an unchanged thing stands against what is found among the changed ones, and a kept depth of a changed
//! thing only says that nothing else is nearer than it was.

use mkr_rig::clip::search::corner_bounds;
use mkr_rig::clip::walk::{BLOCK, Camera, Kind, Reach, ReachBlock, Seen, to_camera};
use mkr_rig::clip::{Fit, MARGIN, View, near_of};
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// m: a kept box grown by this before it is tested against a camera's view in other arithmetic.
const GROW: f64 = 1e-6;

/// Whether a frame can be searched among the changed things alone: every camera live on it was searched on it before and
/// did not change itself (`changed`, camera by camera). If not, the whole scene is searched.
pub fn ready(kept: &[Option<Seen>], changed: &[bool]) -> bool {
    kept.len() == changed.len() && kept.iter().zip(changed).all(|(k, c)| k.is_some() && !c)
}

/// What a whole search would have found on a frame that is [`ready`], camera by camera: `found` among the things that
/// changed (`live`) and what they hang on, `kept` by the last search of the whole scene. None when that cannot be told (the
/// changed thing that was nearest moved away: another may be nearer now): the whole scene is searched.
pub fn joined(kept: &[Seen], found: &[Seen], live: &BTreeSet<usize>, clip_end: &[f64]) -> Option<Vec<Seen>> {
    let one = |((old, new), end): ((&Seen, &Seen), &f64)| {
        let (Some(was), Some(is)) = (old.depth, new.depth) else { return Some(*new) };
        let stands = old.who.is_none_or(|w| !live.contains(&w));
        match (stands, was <= is) {
            (true, true) => Some(Seen { near: near_of(old.depth, *end), ..*old }),
            (false, _) if is > was => None,
            _ => Some(*new),
        }
    };
    kept.iter().zip(found).zip(clip_end).map(one).collect()
}

/// The kept boxes without the things `drop`, whose boxes the new search finds again.
pub fn without(reach: &Reach, drop: &BTreeSet<usize>) -> Reach {
    merged([reach], |name| !drop.contains(&name))
}

/// Two searches' boxes together, block by block the box round both of a thing's.
pub fn both(a: &Reach, b: &Reach) -> Reach {
    merged([a, b], |_| true)
}

fn merged<const N: usize>(parts: [&Reach; N], keep: impl Fn(usize) -> bool) -> Reach {
    let mut index: HashMap<usize, u32> = HashMap::new();
    let mut names = Vec::new();
    let mut blocks: BTreeMap<i64, BTreeMap<u32, (DVec3, DVec3)>> = BTreeMap::new();
    for reach in parts {
        for b in &reach.blocks {
            for ((i, lo), hi) in b.idx.iter().zip(&b.lo).zip(&b.hi) {
                let name = reach.names[*i as usize];
                if !keep(name) {
                    continue;
                }
                let at = *index.entry(name).or_insert_with(|| {
                    names.push(name);
                    names.len() as u32 - 1
                });
                let (lo, hi) = (DVec3::from(*lo), DVec3::from(*hi));
                let held = blocks.entry(b.block).or_default().entry(at).or_insert((lo, hi));
                *held = (held.0.min(lo), held.1.max(hi));
            }
        }
    }
    let block = |(block, rows): (i64, BTreeMap<u32, (DVec3, DVec3)>)| ReachBlock {
        block,
        idx: rows.keys().copied().collect(),
        lo: rows.values().map(|b| b.0.into()).collect(),
        hi: rows.values().map(|b| b.1.into()).collect(),
    };
    Reach { names, blocks: blocks.into_iter().map(block).collect() }
}

/// The things a build's kept boxes put inside the view of a camera on one of its live frames (each frame's cameras with
/// their picture sizes): a thing that is not among them is outside on every one of them and never counts. None when that
/// cannot be told (a frame of a block the boxes do not hold, a camera that is not a perspective one): the whole scene is
/// evaluated.
pub fn inside<'a>(
    reach: &Reach,
    live: impl IntoIterator<Item = (i64, &'a [(Camera, [f64; 2])])>,
) -> Option<BTreeSet<usize>> {
    let mut seen = BTreeSet::new();
    for (frame, cameras) in live {
        let at = reach.blocks.binary_search_by_key(&frame.div_euclid(BLOCK), |b| b.block).ok()?;
        let block = &reach.blocks[at];
        for (cam, size) in cameras {
            if cam.kind != Kind::Persp {
                return None;
            }
            let sensor = if cam.fit == Fit::Vertical { cam.sensor_height } else { cam.sensor_width };
            let view = View::new(cam.lens, sensor, *size, cam.shift, cam.fit, MARGIN);
            let into = to_camera(&cam.world);
            for ((i, lo), hi) in block.idx.iter().zip(&block.lo).zip(&block.hi) {
                let name = reach.names[*i as usize];
                let (lo, hi) = (DVec3::from(*lo) - GROW, DVec3::from(*hi) + GROW);
                if !seen.contains(&name) && corner_bounds(lo, hi, &into, &view).is_finite() {
                    seen.insert(name);
                }
            }
        }
    }
    Some(seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(depth: f64, who: usize) -> Seen {
        Seen { depth: Some(depth), who: Some(who), near: near_of(Some(depth), 1000.0) }
    }

    #[test]
    fn a_kept_depth_stands_only_while_its_thing_does() {
        let live = BTreeSet::from([1]);
        let join = |old, new| joined(&[old], &[new], &live, &[1000.0]).map(|s| s[0]);
        assert_eq!(join(seen(2.0, 0), seen(3.0, 1)), Some(seen(2.0, 0)));
        assert_eq!(join(seen(2.0, 0), seen(1.0, 1)), Some(seen(1.0, 1)));
        assert_eq!(join(seen(2.0, 1), seen(1.5, 1)), Some(seen(1.5, 1)));
        assert_eq!(join(seen(2.0, 1), seen(2.5, 1)), None);
    }

    #[test]
    fn dropped_boxes_come_back_with_the_new_search() {
        let block = |idx: Vec<u32>, x: f64| ReachBlock {
            block: 3,
            lo: vec![[x; 3]; idx.len()],
            hi: vec![[x + 1.0; 3]; idx.len()],
            idx,
        };
        let old = Reach { names: vec![7, 9], blocks: vec![block(vec![0, 1], 0.0)] };
        let kept = without(&old, &BTreeSet::from([7]));
        assert_eq!((kept.names.clone(), kept.blocks[0].idx.clone()), (vec![9], vec![0]));
        let new = Reach { names: vec![7, 9], blocks: vec![block(vec![0, 1], 5.0)] };
        let all = both(&kept, &new);
        assert_eq!(all.names, [9, 7]);
        assert_eq!((all.blocks[0].lo[0], all.blocks[0].hi[0]), ([0.0; 3], [6.0; 3]));
        assert_eq!(all.blocks[0].lo[1], [5.0; 3]);
    }
}
