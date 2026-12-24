//! The library's tables: hand places, poles, aims, finger shapes and the moves that play them; and the gag and mosh moves'
//! own, which are like these.

use super::{Hands, Marks, Move, Twitch, Written};
use crate::{gags, mosh};

type V = [f64; 3];

/// Where a place is measured from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
    /// The arm held out ([`OUT`]).
    Out,
    /// Metres from the chest; shares of the reach from it; metres from the mouth, from the eyes.
    Chest,
    ChestReach,
    Mouth,
    Eye,
}

/// A hand place, for the left hand, x mirrored for the right: its offset, the way the fingers point, the way the palm faces.
pub(super) struct Place {
    pub name: &'static str,
    pub from: Way,
    pub off: V,
    pub dir: V,
    pub palm: V,
    pub shape: &'static str,
}

const fn p(name: &'static str, from: Way, off: V, dir: V, palm: V, shape: &'static str) -> Place {
    Place { name, from, off, dir, palm, shape }
}

const O: V = [0.0; 3];
const IN: V = [-1.0, 0.0, 0.0];
const BACK: V = [0.0, 1.0, 0.0];
const LENS: V = [0.0, -1.0, 0.0];

#[rustfmt::skip]
pub(super) const PLACES: &[Place] = &[
    p("rest", Way::Out, O, [0.0, 0.0, -1.0], IN, "relaxed"),
    // on the skirt, written inside: the approach rests it on the skirt or thighs; alone, on its own thigh, down along it
    p("dainty", Way::ChestReach, [0.186, -0.1, -0.461], [-0.6, -0.15, -0.78], BACK, "relaxed"),
    p("dainty_one", Way::ChestReach, [0.27, -0.05, -0.49], [-0.2, -0.15, -0.97], [-0.5, 1.0, 0.0], "relaxed"),
    p("mic", Way::Mouth, [0.03, -0.10, -0.13], [-0.45, -0.45, 0.77], IN, "curled"), // under the lips
    p("mic_lens", Way::Out, O, LENS, IN, "curled"),
    p("mic_up", Way::Out, O, [0.0, 0.0, 1.0], IN, "curled"),
    p("mic_across", Way::Out, O, [-1.0, -1.0, 0.0], [0.0, 0.0, 1.0], "curled"),
    p("chest", Way::Chest, [0.08, 0.02, 0.0], [-0.4, 0.0, 0.9], BACK, "flat"),
    p("bounce", Way::Out, O, LENS, [0.0, 0.0, -1.0], "relaxed"),
    p("point", Way::Out, O, [-0.15, -1.0, 0.05], IN, "point"),
    p("peace", Way::Eye, [0.10, -0.12, -0.12], [-0.2, 0.0, 1.0], LENS, "peace"),
    p("paw", Way::Mouth, [0.09, -0.12, -0.06], [0.0, -0.4, -0.9], BACK, "paw"),
    p("sparkle", Way::Eye, [0.14, -0.12, -0.12], [0.2, -0.2, 1.0], LENS, "sparkle"),
    p("up", Way::Out, O, [0.1, 0.0, 1.0], LENS, "flat"),
    p("drip_in", Way::Chest, [0.12, -0.26, 0.02], [-0.6, -0.2, 0.7], BACK, "relaxed"),
    p("drip_out", Way::Chest, [0.12, -0.28, 0.04], [-0.6, -0.2, 0.7], LENS, "relaxed"),
    // written out to the side: it comes in onto the ear, the elbow wide
    p("ears", Way::Eye, [0.13, 0.0, -0.10], [-0.375, 0.427, 0.823], [-0.921, -0.276, -0.276], "flat"),
    p("bunny", Way::Eye, [0.09, 0.01, 0.17], [0.1, -0.2, 1.0], LENS, "paw"),
    p("bonk_up", Way::Out, O, [0.0, -0.5, 0.85], IN, "curled"),
    p("bonk", Way::Out, O, [0.0, -0.8, -0.5], IN, "curled"),
    // in it, behind the ear, the fingers up and back over the head
    p("hair", Way::Eye, [0.09, 0.10, 0.03], [-0.2, 0.662, 0.722], [-0.957, -0.289, 0.0], "relaxed"),
    // flicked out, the fingers up and back, the palm up: the upper arm keeps its turn out (a toss behind the head would turn
    // it past what it can)
    p("hair_out", Way::Eye, [0.18, 0.06, 0.05], [0.4, 0.5, 0.6], [0.0, 0.6, 0.8], "flat"),
    p("hip", Way::ChestReach, [0.40, 0.08, -0.17], [-0.15, -0.75, -0.65], IN, "flat"),
    p("gun", Way::Out, O, [-0.12, -1.0, 0.12], IN, "gun"),
    p("float_low", Way::Out, O, [0.5, -0.3, -0.8], [-1.0, 0.3, 0.0], "relaxed"), // weightless: drifting out ...
    p("float", Way::Out, O, [1.0, -0.3, -0.12], [0.0, 0.3, -1.0], "relaxed"), // ... then up and open
    p("bud", Way::ChestReach, [0.12, -0.40, 0.05], [-0.1, -0.6, 0.79], IN, "bud"), // cupped
    p("bloom", Way::ChestReach, [0.40, -0.55, 0.35], [0.45, -0.25, 0.86], [-0.6, 0.3, 0.75], "open"),
    p("reach", Way::Out, O, [-0.05, -0.6, 0.8], LENS, "reach"), // the palm to the lens
    p("reach_up", Way::Out, O, [0.35, -0.45, 0.82], [0.0, -0.84, -0.55], "reach"), // the fingers up to it
    p("swing_back", Way::Out, O, [0.1, 0.45, -0.89], IN, "relaxed"), // the arm back
    p("wings_up", Way::Out, O, [0.97, 0.0, -0.12], [0.0, 0.3, -1.0], "relaxed"), // the hand trailing down ...
    p("wings_down", Way::Out, O, [0.92, 0.0, 0.38], [0.0, 0.2, -1.0], "relaxed"), // ... and up
    p("fall_out", Way::Out, O, [0.8, -0.2, 0.55], [-0.15, -0.55, -0.8], "relaxed"), // trailing up, the palm down
    p("fall_up", Way::Out, O, [0.42, -0.22, 0.88], [-0.9, -0.4, 0.2], "relaxed"), // limp: the fingers up and a little out
    p("fall_flop", Way::Out, O, [0.5, -0.3, 0.81], [-0.88, -0.42, 0.2], "relaxed"), // ... a little more out
    p("blow", Way::Mouth, [0.04, -0.17, -0.07], [-0.25, -0.9, 0.2], [0.0, 0.1, 1.0], "flat"), // palm up
    p("blow_out", Way::Mouth, [0.06, -0.3, -0.06], [-0.1, -0.9, 0.35], [0.0, 0.3, 1.0], "open"),
    p("giggle", Way::Mouth, [0.03, -0.04, -0.11], [-0.3, -0.1, 0.95], BACK, "giggle"), // the lips
    p("behind", Way::ChestReach, [0.07, 0.40, -0.45], [-0.5, 0.15, -0.85], IN, "clasp"),
    p("behind_one", Way::ChestReach, [0.22, 0.38, -0.47], [-0.45, 0.1, -0.89], BACK, "relaxed"),
    p("clasp", Way::ChestReach, [0.07, -0.33, 0.10], [-0.2, -0.25, 0.95], IN, "clasp"),
    p("clasp_one", Way::Chest, [0.07, 0.0, 0.05], [-0.45, 0.0, 0.9], BACK, "relaxed"), // on the chest
    p("skirt", Way::Out, O, [0.15, -0.2, -0.97], [-1.0, 0.1, 0.0], "pinch"), // pinching the hem
];

/// A place with the arm out: its direction from the arm joint for the left hand; the share of the reach.
const OUT: &[(&str, V, f64)] = &[
    ("rest", [0.13, 0.03, -1.0], 0.97),
    ("mic_lens", [-0.05, -1.0, 0.05], 0.9),
    ("mic_up", [0.12, -0.6, 0.8], 0.9),
    ("bounce", [0.26, -0.75, -0.61], 0.85),
    ("point", [-0.14, -1.0, 0.05], 0.95),
    ("up", [0.17, -0.09, 1.0], 0.93),
    ("mic_across", [-0.6, -0.8, 0.0], 0.85),
    ("bonk_up", [0.35, -0.4, 1.0], 0.8),
    ("bonk", [0.12, -1.0, -0.75], 0.95),
    ("gun", [-0.12, -1.0, 0.18], 0.98),
    ("float_low", [0.62, -0.3, -0.72], 0.92),
    ("float", [0.86, -0.32, 0.12], 0.9),
    ("reach", [0.12, -1.0, 0.12], 0.9),
    ("reach_up", [0.45, -0.55, 0.7], 0.85), // half raised, up and out in front: toward something high (the moon)
    ("swing_back", [0.18, 0.55, -0.82], 0.95), // down and back behind the hip: a jump's wind-up
    ("wings_up", [0.92, 0.05, 0.38], 0.92),
    ("wings_down", [0.92, 0.0, -0.4], 0.92),
    ("skirt", [0.22, -0.12, -1.0], 0.99),
    ("fall_out", [0.93, -0.05, 0.08], 0.88), // out to the side about level, the elbow bent: starting to fall
    ("fall_up", [0.38, -0.08, 0.92], 0.87),  // dragged up: over the head's height, wider than the shoulder
    ("fall_flop", [0.52, -0.14, 0.84], 0.82), // ... settling a little: lower and wider
];

/// A fist round a handle: where the handle points, for the left hand. A fist holds a handle across its palm, so a straight
/// wrist keeps it square to the forearm: the aims lean from upright.
const AIM: &[(&str, V)] = &[
    ("mic", [0.0, 0.77, 0.64]),          // at the mouth: leaning back to the lips from the fist under them
    ("mic_lens", [0.0, -0.4, 0.92]),     // held out, leaning to the lens
    ("mic_up", [0.0, 0.08, 1.0]),        // raised forward and up, the mic upright over it (the palm in)
    ("mic_across", [-0.25, -0.3, 0.92]), // held out to the other side, upright for a partner there
    ("bonk_up", [0.0, 0.55, 0.83]),      // a hammer cocked up and back over the shoulder
    ("bonk", [0.0, -0.55, 0.83]),        // struck: its head's face comes forward and down on what is in front
];

/// A place on the body: the way the hand comes in to it, for the left hand.
const TOUCH: &[(&str, V)] = &[
    ("chest", LENS),
    ("dainty_one", [0.5, -1.0, 0.0]),
    ("ears", [1.0, 0.0, 0.0]),
    ("dainty", LENS),
    ("hair", [1.0, 0.0, 0.0]),
    ("hip", [1.0, 0.0, 0.0]),
    ("behind", BACK),
    ("behind_one", [0.4, 1.0, 0.0]),
    ("clasp_one", LENS),
];

/// Places that hold the elbow their own way: its pole from the arm joint (out, behind, below).
const POLES: &[(&str, V)] = &[
    ("dainty_one", [0.45, 0.0, 0.10]), // alone on the skirt: the elbow out
    // at the eye: the elbow out at about the shoulder's height, the forearm coming in from the side, under the ring and clear
    // of the mouth
    ("peek", [0.3, -0.35, -0.05]),
    ("giggle", [0.15, -0.2, 0.5]), // at the lips: the elbow low in front, the forearm upright
    ("butterfly", [0.1, -0.15, 0.45]), // crossed before the chest: the elbows low
    ("butterfly_shut", [0.1, -0.15, 0.45]),
    ("heart", [-0.15, -0.37, 0.2]),   // by the cheek: the elbow low in front, the forearm rising to it
    ("bonk_up", [0.3, -0.24, -0.24]), // a hammer cocked over the shoulder: the elbow out, forward and up
    ("hair", [0.33, 0.02, -0.31]),    // in the hair: the elbow up and out to the side
    ("hair_out", [0.42, 0.0, -0.16]), // flicked out of it: the elbow still out to the side, a little up
    ("ears", [0.42, -0.15, 0.0]),     // over the ears: the elbows out wide at the shoulders' height
    ("heart_push", [0.35, 0.05, 0.3]), // the two-hand heart: the elbows out, the forearms inward
    ("bud", [0.25, -0.1, 0.5]),       // before the chest: the elbow down
    ("bloom", [0.3, -0.05, 0.5]),
    ("clasp", [0.25, 0.0, 0.5]),
    ("behind", [0.3, 0.45, 0.25]), // behind the back: the elbow back
    ("behind_one", [0.3, 0.45, 0.25]),
    ("fall_out", [0.3, -0.2, 0.25]),   // falling, arm out: the elbow low and forward, the forearm rising
    ("fall_up", [0.4, 0.05, -0.05]),   // dragged up: the elbow out and a little up, the forearm rising
    ("fall_flop", [0.4, -0.15, 0.1]), // settled: the elbow out, a little forward and lower
];

/// Finger shapes: a preset's name or a finger table.
#[rustfmt::skip]
const SHAPES: &[(&str, &str)] = &[
    ("relaxed", r#""relaxed""#), ("flat", r#""flat""#), ("fist", r#""fist""#), ("point", r#""point""#),
    ("curled", r#""curled""#),
    ("peace", r#"{"index": [0, 0, 0], "middle": [0, 0, 0], "ring": [80, 95, 65], "little": [80, 95, 65],
                  "thumb": [30, 40, 40], "spread": 14}"#),
    ("paw", r#"{"index": [55, 70, 45], "middle": [55, 70, 45], "ring": [55, 70, 45], "little": [55, 70, 45],
                "thumb": [20, 30, 20]}"#),
    // the finger heart: the thumb across the index's tip
    ("heart", r#"{"index": [80, 30, 10], "middle": [80, 95, 65], "ring": [80, 95, 65], "little": [80, 95, 65],
                  "thumb": "cross"}"#),
    ("sparkle", r#"{"thumb": [0, 5, 5], "spread": 24}"#),
    // half of a two-hand heart: the fingers curled over, the thumb down
    ("heart2", r#"{"index": [5, 55, 35], "middle": [10, 65, 40], "ring": [20, 70, 45], "little": [30, 75, 50],
                   "thumb": [70, 0, 0]}"#),
    // the finger gun: index out, the thumb up, the rest curled
    ("gun", r#"{"index": [0, 0, 0], "middle": [85, 95, 65], "ring": [85, 95, 65], "little": [85, 95, 65],
                "thumb": [0, 0, 0], "spread": {"thumb": 28}}"#),
    // the thumb and index tips meet in a ring, the rest fanned
    ("ring", r#"{"index": [45, 55, 40], "middle": [8, 8, 4], "ring": [10, 10, 5], "little": [12, 12, 6],
                 "thumb": "ring", "spread": {"ring": 10, "little": 22}}"#),
    // a butterfly's wing, the thumb out to hook
    ("wings", r#"{"index": [4, 4, 2], "middle": [4, 4, 2], "ring": [5, 5, 3], "little": [6, 6, 4],
                  "thumb": [0, 10, 15], "spread": {"index": 6, "ring": 6, "little": 14, "thumb": 55}}"#),
    // cupped round a flower bud; a flower open: the fingers fanned, curving like petals
    ("bud", r#"{"index": [25, 30, 20], "middle": [25, 30, 20], "ring": [28, 32, 20], "little": [30, 35, 22],
                "thumb": [20, 15, 10], "spread": -4}"#),
    ("open", r#"{"index": [10, 12, 8], "middle": [10, 12, 8], "ring": [12, 14, 8], "little": [14, 16, 10],
                 "thumb": [5, 5, 5], "spread": 22}"#),
    // an open hand reaching out
    ("reach", r#"{"index": [6, 8, 4], "middle": [6, 8, 4], "ring": [8, 10, 5], "little": [10, 12, 6],
                  "thumb": [5, 8, 5], "spread": 16}"#),
    // the fingers together, curled a little, over the lips
    ("giggle", r#"{"index": [15, 20, 12], "middle": [15, 20, 12], "ring": [17, 22, 12], "little": [20, 24, 14],
                   "thumb": [15, 15, 10], "spread": -2}"#),
    // two hands' fingers laced together
    ("clasp", r#"{"index": [55, 35, 20], "middle": [55, 35, 20], "ring": [55, 35, 20], "little": [55, 35, 20],
                  "thumb": [15, 10, 10], "spread": 6}"#),
    // the thumb and index pinching cloth
    ("pinch", r#"{"index": [40, 45, 25], "middle": [35, 40, 25], "ring": [40, 45, 30], "little": [45, 50, 30],
                  "thumb": [35, 20, 15]}"#),
];

/// A shape: how far the hand reaches along its direction, a share of its length; half its thickness, m.
#[rustfmt::skip]
const BOX: &[(&str, f64, f64)] = &[
    ("flat", 1.0, 0.012), ("relaxed", 0.95, 0.014), ("sparkle", 1.0, 0.012), ("peace", 1.0, 0.016),
    ("point", 0.95, 0.018), ("curled", 0.75, 0.022), ("paw", 0.7, 0.024), ("heart", 0.65, 0.024), ("fist", 0.6, 0.025),
    ("heart2", 0.7, 0.024), ("gun", 0.95, 0.022), ("ring", 0.95, 0.014), ("wings", 1.0, 0.012), ("bud", 0.85, 0.02),
    ("open", 1.0, 0.012), ("reach", 1.0, 0.013), ("giggle", 0.95, 0.014), ("clasp", 0.8, 0.022), ("pinch", 0.8, 0.02),
];

/// Degrees: places whose hand continues its forearm closer than most (alone on a thigh; a ring at the eye, which the head
/// carries: its tilts and nods bend the wrist).
const STRAIGHT: &[(&str, f64)] = &[("dainty_one", 12.0), ("peek", 48.0)];

/// The value of `name` in the mosh moves' table, the gag moves' or the library's own.
fn look<T: Copy>(tables: [&[(&'static str, T)]; 3], name: &str) -> Option<T> {
    tables.iter().find_map(|t| t.iter().find(|r| r.0 == name).map(|r| r.1))
}

pub(super) fn out(name: &str) -> Option<(V, f64)> {
    [mosh::OUT, gags::OUT, OUT].iter().find_map(|t| t.iter().find(|r| r.0 == name).map(|r| (r.1, r.2)))
}

pub(super) fn aim(name: &str) -> Option<V> {
    look([mosh::AIM, gags::AIM, AIM], name)
}

pub(super) fn pole_of(name: &str) -> Option<V> {
    look([mosh::POLES, gags::POLES, POLES], name)
}

pub(super) fn straight(name: &str) -> Option<f64> {
    look([mosh::STRAIGHT, gags::STRAIGHT, STRAIGHT], name)
}

pub(super) fn touch(name: &str) -> Option<V> {
    TOUCH.iter().find(|r| r.0 == name).map(|r| r.1)
}

pub(super) fn hand_box_of(shape: &str) -> Option<(f64, f64)> {
    [mosh::BOX, gags::BOX, BOX].iter().find_map(|t| t.iter().find(|r| r.0 == shape).map(|r| (r.1, r.2)))
}

pub(super) fn shapes() -> impl Iterator<Item = (&'static str, &'static str)> {
    mosh::SHAPES.iter().chain(gags::SHAPES).chain(SHAPES).copied()
}

/// A place of the gag moves or the mosh moves.
pub(super) fn foreign(name: &str, right: bool, marks: &Marks) -> Option<Written> {
    if gags::PLACES.contains(&name) {
        Some(gags::place(name, right, marks))
    } else if mosh::PLACES.contains(&name) {
        Some(mosh::place(name, right, marks))
    } else {
        None
    }
}

/// Every place's name, sorted, for an error.
pub(super) fn place_names() -> Vec<&'static str> {
    let own = PLACES.iter().map(|p| p.name).chain(["peek", "heart", "heart_push", "butterfly", "butterfly_shut"]);
    let mut out: Vec<&str> = own.chain(gags::PLACES.iter().copied()).chain(mosh::PLACES.iter().copied()).collect();
    out.sort_unstable();
    out.dedup();
    out
}

const fn at(places: &'static [(&'static str, f64)]) -> Hands {
    Hands::Places(places)
}

const fn beats(place: &'static str, on: V, off_place: Option<&'static str>, off: V, every: usize) -> Hands {
    Hands::Beats { place, on, off_place, off, every }
}

const fn body(lean: f64, tilt: f64, turn: f64, head_tilt: f64, head_turn: f64) -> [f64; 6] {
    [lean, tilt, turn, head_tilt, head_turn, 0.0]
}

const fn flick(deg: f64, axis: V, dur: f64) -> Option<Twitch> {
    Some(Twitch { deg, axis, dur })
}

const M: Move = Move::NONE;

/// The library's own moves; the gag and mosh moves follow them ([`all`]).
#[rustfmt::skip]
pub const MOVES: &[(&str, Move)] = &[
    ("bounce_hand", Move { hand: beats("bounce", [0.0, 0.0, -0.05], None, O, 1), ..M }),
    ("chest_pat", Move { hand: beats("chest", O, None, [0.0, -0.035, 0.01], 1), face: &[("blush", 0.6)], ..M }),
    ("paws", Move { hand: beats("paw", [0.0, 0.0, -0.035], None, O, 1), both: true, face: &[("omega", 0.8)], ..M }),
    ("point", Move { hand: at(&[("point", 0.0)]), ..M }),
    ("heart_wink", Move { hand: at(&[("heart", 0.0)]), face: &[("wink_r", 1.0), ("mouth_smile", 0.6)], ..M }),
    ("peace_eye", Move { hand: at(&[("peace", 0.0)]), face: &[("wink_l", 1.0)], ..M }),
    ("sparkle", Move { hand: at(&[("sparkle", 0.0)]), both: true, face: &[("smile_eyes", 0.7)], ..M }),
    ("drip_check", Move { hand: at(&[("drip_in", 0.0), ("drip_out", 0.5)]), face: &[("jito", 0.5)], ..M }),
    ("hands_up", Move { hand: at(&[("up", 0.0)]), both: true, mic_ok: true, ..M }),
    ("flung", Move { hand: at(&[("up", 0.0)]), both: true, mic_ok: true, react: true, ..M }),
    ("mic_lens", Move { hand: at(&[("mic_lens", 0.0)]), ..M }),
    ("mic_up", Move { hand: at(&[("mic_up", 0.0)]), ..M }),
    ("mic_across", Move { hand: at(&[("mic_across", 0.0)]), ..M }),
    ("ears", Move { hand: at(&[("ears", 0.0)]), both: true, face: &[("hau", 1.0)], ..M }),
    ("heart_push", Move { hand: at(&[("heart_push", 0.0)]), both: true, two_hands: true, face: &[("cheerful", 0.8)],
                          ..M }),
    ("bunny_paws", Move { hand: at(&[("bunny", 0.0)]), both: true, face: &[("wink_r", 1.0)], ..M }),
    ("bonk", Move { hand: beats("bonk", O, Some("bonk_up"), O, 1), ..M }),
    ("into_lens", Move { body: body(14.0, 0.0, 0.0, 0.0, 0.0), ..M }),
    ("lean_back", Move { body: body(-11.0, 7.0, 0.0, 0.0, 0.0), ..M }),
    ("stank", Move { twitch: flick(-12.0, [1.0, 0.0, 0.0], 0.3), face: &[("hau", 1.0)], ..M }),
    ("blown", Move { body: body(-16.0, 0.0, 0.0, 0.0, 0.0), twitch: flick(-14.0, [1.0, 0.0, 0.0], 0.4),
                     face: &[("surprised", 1.0)], ..M }),
    ("hair_flip", Move { hand: at(&[("hair", 0.0), ("hair_out", 0.4)]), body: body(0.0, 0.0, 0.0, -10.0, 0.0),
                         mirror: true, twitch: flick(12.0, [0.0, 1.0, 0.0], 0.4),
                         face: &[("calm", 0.6), ("mouth_smile", 0.3)], ..M }),
    ("over_shoulder", Move { body: body(0.0, 0.0, 25.0, 6.0, 45.0), mirror: true,
                             face: &[("calm", 0.4), ("mouth_smile", 0.35)], ..M }),
    ("hand_hip", Move { hand: at(&[("hip", 0.0)]), body: body(0.0, -5.0, 0.0, 12.0, 0.0), mirror: true,
                        face: &[("smile_eyes", 0.35), ("mouth_smile", 0.5)], ..M }),
    ("finger_gun", Move { hand: at(&[("gun", 0.0)]), body: body(6.0, 0.0, 0.0, 8.0, 0.0), mirror: true, wink: true,
                          face: &[("mouth_smile", 0.6)], ..M }),
    ("free", Move { hand: Hands::Free, ..M }),
    ("float", Move { hand: at(&[("float_low", 0.0), ("float", 0.75)]), ..M }),
    ("peek", Move { hand: at(&[("peek", 0.0)]), body: body(4.0, 0.0, 0.0, 5.0, 0.0), mirror: true, wink: true,
                    face: &[("mouth_smile", 0.5)], ..M }),
    ("butterfly", Move { hand: beats("butterfly_shut", O, Some("butterfly"), O, 1), both: true, two_hands: true,
                         face: &[("smile_eyes", 0.6), ("mouth_smile", 0.5)], ..M }),
    ("bloom", Move { hand: at(&[("bud", 0.0), ("bloom", 0.4)]), both: true, two_hands: true,
                     face: &[("smile_eyes", 0.6), ("mouth_smile", 0.5)], ..M }),
    ("reach", Move { hand: at(&[("reach", 0.0)]), body: body(8.0, 0.0, 0.0, 6.0, 0.0), mirror: true,
                     face: &[("calm", 0.35), ("mouth_smile", 0.35)], ..M }),
    ("reach_up", Move { hand: at(&[("reach_up", 0.0)]), face: &[("calm", 0.3)], ..M }),
    ("swing_back", Move { hand: at(&[("swing_back", 0.0)]), both: true, ..M }),
    ("drive", Move { hand: at(&[("bounce", 0.0), ("up", 0.25)]), both: true, react: true, ..M }),
    // one arm of a falling body, played on each hand a few frames apart: out, dragged up, settling, then down and out
    ("freefall", Move { hand: at(&[("fall_out", 0.0), ("fall_up", 0.3), ("fall_flop", 0.55), ("float_low", 1.0)]), ..M }),
    ("wings", Move { hand: beats("wings_down", O, Some("wings_up"), O, 2), both: true, face: &[("calm", 0.5)], ..M }),
    ("blow", Move { hand: at(&[("blow", 0.0), ("blow_out", 0.5)]), face: &[("u", 0.7), ("calm", 0.4)], ..M }),
    ("giggle", Move { hand: at(&[("giggle", 0.0)]), body: body(0.0, 0.0, 0.0, 6.0, 0.0), mirror: true,
                      face: &[("smile_eyes", 0.8), ("blush", 0.5)], ..M }),
    ("face", M),
];

/// Every move: the library's own, the gag moves, the mosh moves.
pub fn all() -> impl Iterator<Item = &'static (&'static str, Move)> {
    MOVES.iter().chain(gags::MOVES).chain(mosh::MOVES)
}

/// The move `name`: the last of that name.
pub fn find(name: &str) -> Option<&'static Move> {
    all().filter(|m| m.0 == name).last().map(|m| &m.1)
}

pub(super) fn move_names() -> Vec<&'static str> {
    let mut out: Vec<&str> = all().map(|m| m.0).collect();
    out.sort_unstable();
    out.dedup();
    out
}
