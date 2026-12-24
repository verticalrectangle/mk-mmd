//! The paper theatre's drawing (the Python's `core/paper_theatre.py`, `[[set]] kind = "paper_theatre"`): 2D shapes as
//! fields, their outlines by marching squares, the plates of paper every paper prop is made of, where the theatre's own
//! pieces stand, and the pieces of its motion. The scenes that dress it, its options and its card are in
//! `mk-props-theatre`; the meshes of its plates in [`crate::paper_theatre_parts`].
//!
//! A toy theatre of construction paper and card, life-size round a figure 1.5 m tall. The set's frame (metres): she stands
//! at the origin facing -Y (+X her left) on the stage floor, whose top is z = 0. From the front:
//!
//! * the floor: corrugated card under `floor` paper, its cut front edge showing the flutes ([`FLOOR_FRONT`]); under it the
//!   stage's base (card in the proscenium's paper, a scalloped `trim` pelmet with gilt dots) down to [`BASE_BOTTOM`];
//! * the proscenium (card, its face at [`YP`]): two pillars with gilt rosettes round the opening (its top a shallow arch), a
//!   header, a scalloped crest with a medallion and two finials, the opening trimmed; behind it the scalloped valance with
//!   tassels and the two curtains, accordion-folded paper tied back with gilt bands and tassels. The three drop in together;
//! * a strip of grass and flowers at the front of the floor (two layers, each standing on a flap folded back);
//! * three clouds, five stars and a crescent moon with a rabbit cut out of it, each on a thread from a batten across the
//!   stage (three rows between her and the backdrop, outside [`KEEP_OUT`], where the marionette and her strings are);
//! * two rows of hills on folded card stands, and the backdrop: card bent round the stage (its flat middle at `depth`, its
//!   sides curving forward, the battens taped across between them), pencil guide lines on it, and the sun pinned to it by a
//!   brass split pin (the brad is its nose), its rays turning on the pin.
//!
//! Flat paper is flat on purpose; it has thickness, its cuts are scissor snips, and the hanging pieces curl a little.
//! Random draws and counts are grade A against the Python, positions grade B.

use crate::slab::{self, distance, edges};
use anyhow::{Result, bail};
use glam::{DMat3, DVec2, DVec3};
use mk_base::np::{self, arange, linspace, linspace_open};
use mk_base::rng::Rng;
use mk_geo::Mesh;
use rayon::prelude::*;
use std::f64::consts::{FRAC_PI_2, PI, TAU};
use std::sync::Arc;

pub use crate::slab::{ccw, inside};

pub const G: f64 = 9.81;

/// A colour role: its name, its default colour, what it is.
pub type Role = (&'static str, &'static str, &'static str);

/// A café's paper sky (the backdrop, the border over the room): pale teal paper unless `colors.sky` says otherwise.
pub const CAFE_SKY: &str = "foam:surface:0.5";

/// The colour roles every theatre has: (role, its default colour, what it is). Materials are named `<set name>_<role>`.
pub const ROLES: &[Role] = &[
    ("sky", "surface", "the sky sheet"),
    ("pencil", "text:surface:0.55", "pencil guide lines on the sky and the floor"),
    ("sun", "gold:surface:0.3", "the sun's face"),
    ("sun_rays", "gold", "the sun's rays, turning on the split pin"),
    ("ink", "text", "the sun's eyes and smile"),
    ("cheek", "rose", "the sun's cheeks"),
    ("cloud", "#ffffff", "the clouds"),
    ("cloud_shade", "hl_med", "the clouds' bellies"),
    ("star", "gold", "stars 1, 3 and 5"),
    ("star2", "rose", "stars 2 and 4"),
    ("moon", "gold", "the crescent moon (the rabbit is cut out of it)"),
    ("hill_back", "foam", "the back row of hills"),
    ("hill_front", "pine", "the front row of hills"),
    ("grass", "pine", "the front strip of grass and the flowers' stems"),
    ("grass_back", "foam", "the strip of grass behind it"),
    ("flower", "love", "flowers"),
    ("flower2", "gold", "flowers"),
    ("flower3", "iris", "flowers"),
    ("flower_eye", "surface", "the flowers' middles"),
    ("floor", "overlay", "the stage floor's paper"),
    ("cardboard", "gold:overlay:0.62", "corrugated card: the floor's edges, the stands, the battens"),
    ("cardboard_dark", "gold:text:0.55", "inside the corrugated card, between the flutes"),
    ("proscenium", "rose", "the proscenium and the stage's base"),
    ("trim", "iris", "the trim round the opening, the base's band, the valance's second row of scallops"),
    ("valance", "love", "the scalloped valance"),
    ("curtain", "love", "the curtains"),
    ("gilt", "gold", "the tassels, tie-backs, finials and the crest's medallion"),
    ("thread", "text", "the threads"),
    ("tape", "overlay:gold:0.3", "masking tape"),
    ("brad", "gold", "the brass split pins"),
];

/// The pond's roles, used only by a theatre with any of its keys.
pub const POND_ROLES: &[Role] = &[
    ("water", "pine", "the pond: the floor's paper"),
    ("wave1", "foam:surface:0.2", "the front row of waves"),
    ("wave2", "pine:foam:0.45", "the second row"),
    ("wave3", "foam", "the first row behind the pads"),
    ("wave4", "pine:foam:0.3", "the next"),
    ("wave5", "foam:surface:0.35", "the back row"),
    ("pad", "foam", "the lily pads"),
    ("pad_vein", "pine", "the pads' cut veins"),
    ("lily", "rose", "the water lilies' outer petals"),
    ("lily2", "surface:rose:0.25", "their inner petals"),
    ("lily_heart", "gold", "their hearts"),
    ("reed", "pine", "the reeds in the front wings"),
    ("reed2", "foam:pine:0.35", "the reeds in the back wings and on the water"),
    ("cattail", "gold:text:0.5", "the cattails' heads"),
    ("tab", "gold", "the pull tab"),
    ("knob", "love", "the crank's knob"),
    ("croissant", "gold:surface:0.12", "the croissant moon's light lobes"),
    ("croissant2", "gold:love:0.3", "its baked lobes"),
    ("croissant_hi", "surface:gold:0.35", "its sheen"),
    ("night", "text", "the night backdrop's plum paper"),
    ("night2", "iris", "the milky way torn across it"),
    ("starlight", "gold:surface:0.55", "the card lit behind the pinholes"),
    ("chalk", "surface:iris:0.12", "the constellations pencilled on the night"),
    ("ripple1", "foam:surface:0.3", "the ripples' light wedges"),
    ("ripple2", "foam", "their light middle wedges"),
    ("ripple3", "pine:text:0.3", "their dark wedges"),
    ("ripple4", "pine:foam:0.45", "their dark middle wedges"),
];

/// The café's roles, used only by a theatre with `cafe`; there the paper sky is [`CAFE_SKY`] unless `colors.sky` says otherwise.
pub const CAFE_ROLES: &[Role] = &[
    ("wall", "gold:surface:0.72", "the café wall's paper"),
    ("wall_low", "rose:surface:0.4", "the dado under the window"),
    ("window", "pine:surface:0.3", "the window's frame and sill, the dado's rail"),
    ("crack", "subtle:surface:0.3", "the gap of an old rip in the sky"),
    ("torn", "surface", "torn paper: the white fibres along an old rip and round the hole"),
    ("clear", "surface:foam:0.18", "the pale clear sky on the card above the hole"),
    ("clear_glow", "surface:foam:0.12", "its light"),
    ("skyline", "iris:surface:0.5", "the skyline's blocks"),
    ("skyline2", "rose:surface:0.55", "its other blocks"),
    ("tower", "love:surface:0.35", "the lattice tower"),
    ("spire", "iris:surface:0.3", "the stepped spire"),
    ("shade", "love:surface:0.12", "the first lamp's paper shade"),
    ("shade2", "pine:surface:0.15", "the second lamp's"),
    ("bulb", "gold:surface:0.45", "the lamps' bulbs"),
    ("bunting", "love", "bunting flags"),
    ("bunting2", "gold", "bunting flags"),
    ("bunting3", "foam", "bunting flags"),
    ("bunting4", "iris", "bunting flags"),
    ("pot", "gold:love:0.55", "the plant's pot"),
    ("leaf", "pine", "the plant's leaves"),
    ("leaf2", "foam", "its lighter leaves"),
    ("board", "pine:text:0.4", "the chalkboard"),
    ("board_chalk", "surface:iris:0.1", "the doodle chalked on it"),
    ("cup", "love:surface:0.2", "cups on the shelf"),
    ("cup2", "gold:surface:0.25", "cups on the shelf"),
    ("cup3", "foam:surface:0.2", "cups on the shelf"),
    ("flap", CAFE_SKY, "the flaps of the burst hole: the sky's paper, a piece of its own in a cut-out (give it with `colors.sky`)"),
];

/// The farm's roles, used only by a theatre with `farm`: every piece its own paper, apart enough from the others that a
/// colour key takes one and leaves the rest.
pub const FARM_ROLES: &[Role] = &[
    ("lawn", "foam", "the lawn: the floor's paper"),
    ("blade", "foam:surface:0.04", "the rows of grass in front of where she lies (near the lawn: a key takes both)"),
    ("blade2", "foam:pine:0.05", "the rows of grass behind her, the tufts lying on the lawn"),
    ("daisy", "surface", "the daisies lying on the lawn"),
    ("daisy_eye", "gold", "their middles"),
    ("hill1", "foam:surface:0.36", "the front flat of hills"),
    ("hill2", "foam:surface:0.48", "the middle flat of hills"),
    ("hill3", "foam:surface:0.6", "the back flat of hills"),
    ("field", "foam:surface:0.26", "the patchwork of fields glued on the hills"),
    ("barn", "love", "the barn's boards"),
    ("roof", "love:text:0.5", "the barn's roof and the silo's dome"),
    ("barn_trim", "overlay", "the barn's trims and braced doors, the silo's hoops"),
    ("window", "subtle", "the barn window's dark paper"),
    ("window_lit", "gold:love:0.3", "the barn window's lit paper"),
    ("silo", "rose:surface:0.6", "the silo"),
    ("pump", "love:muted:0.6", "the wind pump's lattice tower and its vane"),
    ("wheel", "love:surface:0.45", "the wind pump's wheel"),
    ("canopy", "pine:foam:0.25", "the lone tree's crown"),
    ("trunk", "gold:text:0.45", "the lone tree's trunk"),
    ("fence", "hl_low", "the rail fence"),
    ("slider", "pine", "the slider's slot and ticks"),
    ("slider_knob", "surface", "the slider's knob"),
];

/// The farm's own defaults for five of the plain theatre's and the pond's roles.
pub const FARM_TONES: &[Role] = &[
    ("night", "text", "the night backdrop's plum paper"),
    ("star", "gold:surface:0.45", "the stars"),
    ("moon", "gold:surface:0.15", "the crescent moon (the rabbit is cut out of it)"),
    ("ink", "love:text:0.35", "the sun's eyes and smile"),
    ("tab", "gold:love:0.7", "the sun's tab"),
];

/// The café stage's and house's roles, used only by a café with `stage`: each family of pieces its own papers, a family's
/// papers within a key's reach of each other and apart from the others'.
pub const STAGE_ROLES: &[Role] = &[
    ("tracery", "text", "the rose window's tracery: black card in the look's ink, a cross its mullion"),
    ("pane", "foam:text:0.4", "the rose window's tissue panes, dark at night: the oculus and every other petal"),
    ("pane2", "gold:text:0.5", "its other panes: the other petals and the roundels"),
    ("rip_tape", "overlay:gold:0.3", "the tape across the old rip over the stage (an object and a material of its own)"),
    ("house_floor", "muted:gold:0.4", "the house's floor: tan card"),
    ("house", "muted:gold:0.55", "the house's tables and the cane of their chairs"),
    ("house2", "muted:gold:0.47", "the tables' pedestals, the chairs' bent card"),
    ("stick", "muted:gold:0.65", "the lolly sticks the crowd is held up on"),
    ("crowd", "foam:gold:0.5", "the plain patrons' sage paper: bodies, some hair"),
    ("crowd2", "foam:gold:0.3", "their other paper: hair, some bodies"),
    ("crowd_face", "foam:gold:0.68", "their faces and hands"),
    ("crowd_ink", "pine:gold:0.25", "their eyes and mouths"),
    ("crowd_pop", "iris", "their cheeks, bows and hats"),
    ("card_edge", "surface", "the cut edge of the cards that show a picture"),
    ("street", "iris:surface:0.3", "the room's street wall and side walls: lavender paper"),
    ("street_low", "iris:surface:0.15", "their dado"),
    ("street_trim", "iris:text:0.2", "the window's frame and mullions, the door, the rail"),
    ("street_night", "text:love:0.5", "the night outside the street window and the door's porthole"),
];

/// The stage's own defaults for six of the theatre's and the café's roles.
pub const STAGE_TONES: &[Role] = &[
    ("sky", "text:love:0.5", "the paper sky over the stage: plum night paper"),
    ("flap", "text:love:0.5", "the flaps of the burst hole: the sky's paper"),
    ("wall", "gold:surface:0.35", "the stage's back wall: honey paper"),
    ("wall_low", "gold:surface:0.5", "the dado under the rose window"),
    ("cardboard", "gold:text:0.3", "kraft card: the floor's edges, the stands, the battens, the shelf"),
    ("bulb", "surface", "the lamps' bulbs"),
];

/// The office's roles, used only by a theatre with `office`.
pub const OFFICE_ROLES: &[Role] = &[
    ("wall", "gold:surface:0.78", "the back wall's paper: pale butter"),
    ("wall_low", "pine:surface:0.62", "the dado"),
    ("rail", "surface", "the dado's rail, the window's frame, mullion and sill"),
    ("pane", "foam:surface:0.45", "the window's opening: one flat card of one colour (a key burns footage into it)"),
    ("flag", "love", "bunting flags"),
    ("flag2", "surface", "bunting flags"),
    ("flag3", "pine", "bunting flags"),
    ("frame", "gold:text:0.45", "the picture's frame"),
    ("pic", "rose:surface:0.6", "the card in the frame when no picture is given"),
    ("easel", "gold:text:0.4", "the flip chart's easel and board"),
    ("sheet", "surface", "the flip chart's sheets"),
    ("clip", "subtle", "the pad's binding"),
    ("red", "love", "red pen: the check marks, the hanamaru, the chart's line"),
    ("grid", "foam:surface:0.68", "the wall chart's squares"),
    ("chart", "surface", "the wall chart's paper"),
    ("desk", "gold:text:0.5", "the desk's front and sides"),
    ("desk_top", "gold:surface:0.35", "the desk's top"),
    ("paper", "surface", "the papers on the desk"),
    ("tray", "pine:surface:0.3", "the out-tray"),
    ("inkpad", "pine", "the stamp pad's tin"),
    ("inkpad_ink", "love:text:0.35", "its inked pad"),
    ("pencil_cup", "iris", "the pencil cup"),
    ("pencil", "gold", "yellow pencils"),
    ("ferrule", "overlay:subtle:0.4", "the pencils' ferrules"),
    ("eraser", "rose", "the pencils' erasers"),
    ("apple", "love", "the apple"),
    ("stem", "gold:text:0.6", "its stem"),
    ("leaf", "pine", "its leaf"),
    ("book", "text:subtle:0.25", "the composition book's cover"),
    ("book_mottle", "overlay", "the blots of its marbled cover"),
    ("book_label", "surface", "its label and the cover's light blots"),
    ("book_spine", "text", "the tape down its spine"),
    ("phone", "love", "the toy telephone"),
    ("phone2", "surface", "its dial and prongs"),
    ("balloon", "love", "balloons, streamers, the party's flags"),
    ("balloon2", "gold", "balloons, streamers, the party's flags"),
    ("balloon3", "foam", "balloons, streamers, the party's flags"),
    ("balloon4", "iris", "balloons, streamers, the party's flags"),
    ("balloon5", "rose", "balloons, the party's flags"),
    ("sheen", "surface", "the balloons' sheen"),
    ("cake", "surface", "the cake's icing"),
    ("cake2", "rose:surface:0.45", "its pink tiers"),
    ("cake3", "gold:surface:0.55", "its middle tier"),
    ("candle", "foam", "the candle"),
    ("flame", "gold", "its flame"),
];

/// The coffee house's roles, used only by a café with `coffee`.
pub const COFFEE_ROLES: &[Role] = &[
    ("mortar", "overlay", "the brick wall's card: the mortar between the bricks"),
    ("brick", "rose", "the bricks"),
    ("brick2", "rose:love:0.3", "a darker brick here and there, the soldier course over the window"),
    ("brick3", "rose:overlay:0.35", "a paler brick here and there"),
    ("plank", "gold:surface:0.3", "floor boards, the shelf, the sill, the chairs' cane"),
    ("plank2", "rose:gold:0.45", "floor boards, the tables' tops"),
    ("plank3", "gold:text:0.3", "floor boards, the chalkboard's frame, the tables' edges, the chairs' bentwood"),
    ("iron", "text", "iron: the window's frame and bars, the beam's flanges, brackets, table legs, sockets"),
    ("rust", "love:gold:0.45", "rust's orange-brown body: the column, the tables' legs and rings, flecks on the window's iron, the beam's face, the rivets"),
    ("glass", "foam:surface:0.45", "the window's opening: one flat card of one colour, the object `<name>_pane` (a key burns a street into it)"),
    ("glow", "gold:surface:0.72", "the paper light behind each bulb: its outer disc"),
    ("glow2", "gold:surface:0.45", "its inner disc"),
    ("doll", "pine:surface:0.5", "the audience's sweaters"),
    ("doll2", "subtle:surface:0.6", "the audience's other sweaters"),
    ("doll_hair", "text:iris:0.2", "the audience's hair"),
    ("doll_face", "surface:gold:0.12", "the audience's faces and fists"),
    ("doll_ink", "text", "the audience's eyes (a dot) and legs"),
    ("light", "foam", "penlights' tubes"),
    ("light2", "gold", "penlights' tubes"),
    ("light3", "iris", "one penlight's tube"),
    ("halo", "foam:surface:0.5", "the rim of paper glow round a `light` tube"),
    ("halo2", "gold:surface:0.5", "round a `light2` tube"),
    ("halo3", "iris:surface:0.5", "round a `light3` tube"),
    ("haze", "surface", "the softer rim round every penlight's glow"),
    ("stain", "gold:text:0.45", "the ring a cup has left on her table"),
    ("rust_dark", "love:text:0.3", "rust's darker flecks on the column and the tables' legs and rings"),
];

/// The coffee house's own defaults for ten of the café's and the theatre's roles.
pub const COFFEE_TONES: &[Role] = &[
    ("floor", "gold:text:0.6", "the floor's card: dark in the seams between the boards"),
    ("bulb", "gold:surface:0.3", "the bare bulbs"),
    ("board", "pine:text:0.45", "the chalkboard"),
    ("board_chalk", "surface:pine:0.08", "the drawings chalked on it"),
    ("cup", "surface", "cups"),
    ("cup2", "rose:surface:0.25", "cups"),
    ("cup3", "foam:surface:0.3", "cups"),
    ("pot", "love:gold:0.45", "the hanging plant's pot"),
    ("leaf", "pine", "its leaves and strands"),
    ("leaf2", "pine:surface:0.3", "its lighter leaves"),
];
/// Every role of every dressing, in the order of the material indices a theatre's meshes carry.
const MATS: [&[Role]; 7] = [ROLES, POND_ROLES, CAFE_ROLES, FARM_ROLES, STAGE_ROLES, OFFICE_ROLES, COFFEE_ROLES];

/// Every role's name, in the order of the material indices (a name two dressings share comes twice).
pub fn mats() -> impl Iterator<Item = &'static str> {
    MATS.into_iter().flatten().map(|r| r.0)
}

/// A role's material index: the last of its name. Panics on a role no dressing has.
pub fn mat(role: &str) -> u16 {
    let mut found = None;
    for (i, name) in mats().enumerate() {
        if name == role {
            found = Some(i as u16);
        }
    }
    found.unwrap_or_else(|| panic!("paper_theatre: no role {role:?}"))
}

// --- the stage's measures (metres)
/// The proscenium's face.
pub const YP: f64 = -0.95;
/// The proscenium's card.
pub const CARD: f64 = 0.025;
/// Construction paper.
pub const PAPER: f64 = 0.004;
/// A pillar's width.
pub const PILLAR: f64 = 0.33;
/// The header over the opening's sides.
pub const HEADER: f64 = 0.70;
/// The crest's half width and height over the header.
pub const CREST: (f64, f64) = (0.95, 0.55);
/// The opening's top rises this much to its middle.
pub const ARCH: f64 = 0.10;
/// The floor's front edge (its corrugated cut).
pub const FLOOR_FRONT: f64 = -1.08;
/// The floor's card.
pub const FLOOR_T: f64 = 0.05;
/// The corrugation's pitch.
pub const FLUTE: f64 = 0.07;
/// The stage's base hangs down to here.
pub const BASE_BOTTOM: f64 = -0.85;
/// The scallops' lowest point and their cusps under the opening's top; how many.
pub const VALANCE: (f64, f64, usize) = (0.28, 0.15, 7);
/// The curtains' middle plane.
pub const CURTAIN_Y: f64 = -0.83;
/// Where the curtains are tied back.
pub const TIE_Z: f64 = 1.30;
/// Accordion folds a curtain.
pub const PLEATS: usize = 6;
/// The grass strips' faces (front, back).
pub const GRASS_Y: (f64, f64) = (-0.64, -0.58);
/// Nothing hangs in |x| < 0.85, |y| < 0.6 (the marionette and her strings).
pub const KEEP_OUT: (f64, f64) = (0.85, 0.6);
/// A thread's radius (2 mm thick).
pub const THREAD_R: f64 = 0.001;
/// A tape tab's width, length, thickness.
pub const TAPE: (f64, f64, f64) = (0.036, 0.055, 0.0012);
pub const BATTEN_R: f64 = 0.012;
/// The backdrop bends forward on this radius at each side.
pub const SKY_BEND: f64 = 0.5;
/// Its sides run forward to this y.
pub const SKY_FRONT: f64 = 0.2;
/// Its card.
pub const SKY_CARD: f64 = 0.012;
/// The backdrop's sides hide behind the pillars seen from this far in front of her.
pub const SKY_VIEW: f64 = 6.5;

// --- the motion
/// Seconds the frame takes to fall in.
pub const DROP_FALL: f64 = 0.30;
/// The frame's bounce: share of its landing speed.
pub const FRAME_HOP: f64 = 0.12;
/// The frame's rock about its foot: degrees, Hz, seconds to settle.
pub const ROCK: [f64; 3] = [2.2, 2.0, 1.0];
/// Its flex (shape key value at 1: [`FLEX_TOP`] m at the crest), Hz, seconds to settle.
pub const FLEX: [f64; 3] = [1.0, 3.2, 0.9];
pub const FLEX_TOP: f64 = 0.08;
/// The curtains' swing about their top: degrees, Hz, seconds to settle.
pub const CURTAIN_SWAY: [f64; 3] = [4.0, 1.4, 1.2];
/// And in their own plane, the swags swinging out and back.
pub const CURTAIN_SIDE: [f64; 3] = [2.5, 1.1, 1.3];
/// Their billow (shape key value at 1: [`CURTAIN_BILLOW`] m), Hz, seconds to settle.
pub const CURTAIN_FLEX: [f64; 3] = [1.0, 2.3, 1.1];
pub const CURTAIN_BILLOW: f64 = 0.10;
/// Seconds after `arrive` the first hanging piece is let go.
pub const PIECE_DELAY: f64 = 0.12;
/// Seconds the swing takes to grow after the first catch.
pub const SWING_RAMP: f64 = 1.2;
pub const TWIST_PERIOD: (f64, f64) = (3.5, 6.5);

// =====================================================================================================================
// 2D drawing: shapes as fields (positive inside), outlines by marching squares
// =====================================================================================================================
/// A shape of the drawing plane: positive inside, negative outside, about the distance to its edge.
#[derive(Clone)]
pub struct Field(Arc<dyn Fn(f64, f64) -> f64 + Send + Sync>);

impl Field {
    pub fn new(f: impl Fn(f64, f64) -> f64 + Send + Sync + 'static) -> Field {
        Field(Arc::new(f))
    }

    #[inline]
    pub fn at(&self, x: f64, z: f64) -> f64 {
        (self.0)(x, z)
    }

    /// The shape moved by (dx, dz).
    pub fn moved(self, dx: f64, dz: f64) -> Field {
        Field::new(move |x, z| self.at(x - dx, z - dz))
    }
}

pub fn disc(cx: f64, cz: f64, r: f64) -> Field {
    Field::new(move |x, z| r - DVec2::new(x - cx, z - cz).length())
}

/// An ellipse, half axes `a` and `b` along its own x and z.
pub fn oval(cx: f64, cz: f64, a: f64, b: f64) -> Field {
    oval_turned(cx, cz, a, b, 0.0)
}

/// An ellipse turned `deg` counter-clockwise.
pub fn oval_turned(cx: f64, cz: f64, a: f64, b: f64, deg: f64) -> Field {
    let (s, c) = deg.to_radians().sin_cos();
    let least = a.min(b);
    Field::new(move |x, z| {
        let (dx, dz) = (x - cx, z - cz);
        (1.0 - DVec2::new((c * dx + s * dz) / a, (-s * dx + c * dz) / b).length()) * least
    })
}

pub fn rect(x0: f64, z0: f64, x1: f64, z1: f64) -> Field {
    Field::new(move |x, z| (x - x0).min(x1 - x).min((z - z0).min(z1 - z)))
}

pub fn below(z0: f64) -> Field {
    Field::new(move |_, z| z0 - z)
}

pub fn above(z0: f64) -> Field {
    Field::new(move |_, z| z - z0)
}

/// The closed polygon as a field (signed distance).
pub fn shape(p: impl Into<Vec<DVec2>>) -> Field {
    let p = p.into();
    Field::new(move |x, z| {
        let q = DVec2::new(x, z);
        let d = distance(q, &p);
        if inside(q, &p) { d } else { -d }
    })
}

pub fn union(fs: impl IntoIterator<Item = Field>) -> Field {
    let fs: Box<[Field]> = fs.into_iter().collect();
    Field::new(move |x, z| fs.iter().fold(f64::NEG_INFINITY, |m, f| m.max(f.at(x, z))))
}

pub fn inter(fs: impl IntoIterator<Item = Field>) -> Field {
    let fs: Box<[Field]> = fs.into_iter().collect();
    Field::new(move |x, z| fs.iter().fold(f64::INFINITY, |m, f| m.min(f.at(x, z))))
}

/// `a` less every one of `bs`.
pub fn minus(a: Field, bs: impl IntoIterator<Item = Field>) -> Field {
    let bs: Box<[Field]> = bs.into_iter().collect();
    Field::new(move |x, z| bs.iter().fold(a.at(x, z), |m, f| m.min(-f.at(x, z))))
}

/// The shape grown by `d` all round (negative: shrunk).
pub fn grow(f: Field, d: f64) -> Field {
    Field::new(move |x, z| f.at(x, z) + d)
}

/// Signed area of the closed polygon (positive: counter-clockwise), summed as numpy sums: which of two equal loops is the
/// bigger hangs on the last bit.
pub fn polygon_area(p: &[DVec2]) -> f64 {
    let terms: Vec<f64> = edges(p).map(|(a, b)| a.x * b.y - b.x * a.y).collect();
    0.5 * np::sum(&terms)
}

/// The area centroid of the closed polygon.
pub fn centroid(p: &[DVec2]) -> DVec2 {
    let (mut twice, mut c) = (0.0, DVec2::ZERO);
    for (a, b) in edges(p) {
        let w = a.x * b.y - b.x * a.y;
        twice += w;
        c += (a + b) * w;
    }
    c / (3.0 * twice)
}

/// Points about every `step` along the closed polygon, from its first point (8 or more).
pub fn resample(p: &[DVec2], step: f64) -> Vec<DVec2> {
    slab::resample_closed(p, step, 8)
}

/// The closed polygon with every edge cut into pieces no longer than `step`, its corners kept.
pub fn densify(p: &[DVec2], step: f64) -> Vec<DVec2> {
    crate::scissor::subdivide(p, step)
}

/// Lowest and highest corner of a drawing.
pub fn bounds(p: &[DVec2]) -> (DVec2, DVec2) {
    p.iter().fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &q| (lo.min(q), hi.max(q)))
}

/// A field on a lattice: `f[i * xs.len() + j]` at (xs[j], zs[i]).
pub struct Grid {
    pub xs: Vec<f64>,
    pub zs: Vec<f64>,
    pub f: Vec<f64>,
}

impl Grid {
    /// The field every `px` over the box `lo..hi`.
    pub fn of(field: &Field, lo: DVec2, hi: DVec2, px: f64) -> Grid {
        let (xs, zs) = (arange(lo.x, hi.x, px), arange(lo.y, hi.y, px));
        let mut f = vec![0.0; xs.len() * zs.len()];
        let row = |(i, row): (usize, &mut [f64])| row.iter_mut().zip(&xs).for_each(|(v, &x)| *v = field.at(x, zs[i]));
        if f.len() > 8192 {
            f.par_chunks_mut(xs.len()).enumerate().for_each(row);
        } else if !f.is_empty() {
            f.chunks_mut(xs.len()).enumerate().for_each(row);
        }
        Grid { xs, zs, f }
    }

    /// The closed loops where the field crosses 0, the lattice's border taken as outside (marching squares).
    pub fn contours(mut self) -> Vec<Vec<DVec2>> {
        let (nx, nz) = (self.xs.len(), self.zs.len());
        let f = &mut self.f;
        for i in 0..nz {
            (f[i * nx], f[i * nx + nx - 1]) = (-1.0, -1.0);
        }
        f[..nx].fill(-1.0);
        f[(nz - 1) * nx..].fill(-1.0);
        f.iter_mut().for_each(|v| if v.abs() < 1e-12 { *v = -1e-12 });
        let f = &self.f;

        // a cell's segments between its edges, an edge named 2 (i nx + j) along x from corner (i, j), + 1 along z
        let mut segs: Vec<[u32; 2]> = Vec::new();
        for i in 0..nz - 1 {
            let (low, high) = (&f[i * nx..(i + 1) * nx], &f[(i + 1) * nx..(i + 2) * nx]);
            for j in 0..nx - 1 {
                let corner = [low[j], low[j + 1], high[j + 1], high[j]];
                let case = corner.iter().enumerate().fold(0, |c, (k, &v)| c | ((v > 0.0) as u32) << k);
                if case == 0 || case == 15 {
                    continue;
                }
                let at = (2 * (i * nx + j)) as u32;
                let (b, l, r, t) = (at, at + 1, at + 3, at + 2 * nx as u32);
                match case {
                    1 | 14 => segs.push([l, b]),
                    2 | 13 => segs.push([b, r]),
                    3 | 12 => segs.push([l, r]),
                    4 | 11 => segs.push([r, t]),
                    6 | 9 => segs.push([b, t]),
                    7 => segs.push([l, t]),
                    8 => segs.push([t, l]),
                    _ => {
                        // a saddle: its middle says which corners join
                        let mid = corner[0] + corner[1] + corner[2] + corner[3] > 0.0;
                        segs.extend(if (case == 5) == mid { [[b, r], [t, l]] } else { [[l, b], [r, t]] });
                    }
                }
            }
        }
        const NONE: u32 = u32::MAX;
        let mut at = vec![[NONE; 2]; 2 * nx * nz]; // the segments at an edge: two at most
        for (s, ends) in segs.iter().enumerate() {
            for &k in ends {
                let two = &mut at[k as usize];
                two[(two[0] != NONE) as usize] = s as u32;
            }
        }
        let point = |k: u32| {
            let (e, along_z) = (k as usize / 2, k % 2 == 1);
            let (i, j, a) = (e / nx, e % nx, f[e]);
            if along_z {
                let t = a / (a - f[e + nx]);
                DVec2::new(self.xs[j], self.zs[i] + t * (self.zs[i + 1] - self.zs[i]))
            } else {
                let t = a / (a - f[e + 1]);
                DVec2::new(self.xs[j] + t * (self.xs[j + 1] - self.xs[j]), self.zs[i])
            }
        };
        let mut used = vec![false; segs.len()];
        let mut loops = Vec::new();
        for s0 in 0..segs.len() {
            if used[s0] {
                continue;
            }
            used[s0] = true;
            let [start, mut cur] = segs[s0];
            let mut ring = vec![point(start)];
            while cur != start {
                ring.push(point(cur));
                let Some(&next) = at[cur as usize].iter().find(|&&s| s != NONE && !used[s as usize]) else { break };
                used[next as usize] = true;
                let [a, b] = segs[next as usize];
                cur = if a == cur { b } else { a };
            }
            if ring.len() > 2 {
                loops.push(ring);
            }
        }
        loops
    }
}

fn v2(p: (f64, f64)) -> DVec2 {
    DVec2::from(p)
}

/// The outline of the shape inside the box `lo..hi`: the biggest loop on a lattice of `px`, counter-clockwise. Panics on
/// an empty drawing: they are the props' own, never a user's.
pub fn outline(field: &Field, lo: (f64, f64), hi: (f64, f64), px: f64) -> Vec<DVec2> {
    let margin = DVec2::splat(3.0 * px);
    let mut best: Option<(f64, Vec<DVec2>)> = None;
    for l in Grid::of(field, v2(lo) - margin, v2(hi) + margin, px).contours() {
        let area = polygon_area(&l);
        if best.as_ref().is_none_or(|b| area.abs() > b.0.abs()) {
            best = Some((area, l));
        }
    }
    let (area, mut l) = best.expect("paper_theatre: a drawing came out empty");
    if area <= 0.0 {
        l.reverse();
    }
    l
}

/// [`outline`] with a point about every `step` (0.005 is usual).
pub fn drawn(field: &Field, lo: (f64, f64), hi: (f64, f64), px: f64, step: f64) -> Vec<DVec2> {
    resample(&outline(field, lo, hi, px), step)
}

/// Every loop of a drawing that has several (both eyes, both cheeks: [`drawn`] keeps the biggest alone), each
/// counter-clockwise, a point about every `step` (0.003 is usual).
pub fn drawn_all(field: &Field, lo: (f64, f64), hi: (f64, f64), px: f64, step: f64) -> Vec<Vec<DVec2>> {
    let mut loops = Grid::of(field, v2(lo), v2(hi), px).contours();
    loops.retain(|l| polygon_area(l).abs() > 4.0 * px * px);
    loops.iter().map(|l| resample(&ccw(l), step)).collect()
}

// =====================================================================================================================
// the pieces as drawn (each in its own frame, metres)
// =====================================================================================================================
const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (mut c, mut k) = (i as u32, 0);
        while k < 8 {
            c = if c & 1 == 1 { 0xedb8_8320 ^ c >> 1 } else { c >> 1 };
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

/// `zlib.crc32` of a text: what a piece's name seeds its random draws with.
pub fn crc32(text: &str) -> u32 {
    static TABLE: [u32; 256] = crc_table();
    !text.bytes().fold(!0, |c, b| TABLE[((c ^ b as u32) & 0xff) as usize] ^ c >> 8)
}

/// The random stream of one thing of a set with this seed; `key` names it (`"hang:moon"`).
pub fn rng(seed: u64, key: &str) -> Rng {
    Rng::new([seed, crc32(key) as u64])
}

/// A cloud `w` wide and `h` tall, its flat bottom on z = 0, centred on x = 0: puffs along a dome over a wide oval, cut flat
/// underneath; and its belly (a band along the bottom, inset).
pub fn cloud_fields(w: f64, h: f64, rng: &mut Rng) -> (Field, Field) {
    let n = rng.integers(4, 6) as usize;
    let u = linspace(-1.0, 1.0, n);
    let xs: Vec<f64> = u.iter().map(|u| (0.34 * u + rng.uniform(-0.025, 0.025)) * w).collect();
    let puffs: Vec<Field> = xs
        .iter()
        .zip(&u)
        .map(|(&x, u)| {
            let r = w * (0.19 + 0.06 * (1.0 - u.abs())) * rng.uniform(0.9, 1.1);
            let top = h * (1.0 - 0.32 * (x / (0.5 * w)).powi(2));
            disc(x, top - r, r)
        })
        .collect();
    let wide = oval(0.0, 0.32 * h, 0.47 * w, 0.30 * h);
    let body = inter([union(puffs.into_iter().chain([wide])), above(0.012 * h)]);
    let phase = rng.uniform(0.0, 6.28);
    let mut edge = vec![DVec2::new(-w, -1.0), DVec2::new(w, -1.0)];
    edge.extend(linspace(w, -w, 9).into_iter().zip(linspace(0.0, TAU, 9)).map(|(x, a)| {
        DVec2::new(x, 0.36 * h + 0.035 * h * (a + phase).sin())
    }));
    let belly = inter([grow(body.clone(), -0.022), shape(edge)]);
    (body, belly)
}

/// A star of radius `r` about the origin, one point up, cut by hand (every point a little off); five points and a `ratio` of
/// 0.46 are usual.
pub fn star_outline(r: f64, rng: &mut Rng, points: usize, ratio: f64) -> Vec<DVec2> {
    let n = 2 * points;
    let a = rng.uniforms(-0.045, 0.045, n);
    let tip = rng.uniforms(0.93, 1.05, n);
    let notch = rng.uniforms(0.94, 1.06, n);
    let p: Vec<DVec2> = (0..n)
        .map(|k| {
            let a = FRAC_PI_2 + k as f64 * PI / points as f64 + a[k];
            let rad = if k % 2 == 0 { r * tip[k] } else { r * ratio * notch[k] };
            DVec2::new(rad * a.cos(), rad * a.sin())
        })
        .collect();
    ccw(&densify(&p, 0.006))
}

/// A rabbit sitting in profile, facing -x, `s` tall from its feet to its ear tips, its feet's middle at (cx, cz).
pub fn rabbit_field(cx: f64, cz: f64, s: f64) -> Field {
    let body = union([
        disc(0.14, 0.24, 0.235),
        oval_turned(-0.05, 0.33, 0.23, 0.21, -25.0),
        oval_turned(-0.21, 0.58, 0.17, 0.135, -15.0),
        oval_turned(-0.05, 0.85, 0.055, 0.21, -20.0),
        oval_turned(-0.15, 0.83, 0.05, 0.19, -7.0),
        disc(0.37, 0.30, 0.07),
        oval(-0.23, 0.06, 0.085, 0.055),
        oval(0.10, 0.045, 0.22, 0.045),
    ]);
    let k = s / 1.06;
    Field::new(move |x, z| body.at((x - cx) / k, (z - cz) / k) * k)
}

/// A crescent moon (the outer disc of radius `r` less a disc set off up and to the left: its horns point up-left) and the
/// sitting rabbit cut out of its fat part.
pub fn moon_fields(r: f64) -> (Field, Field) {
    let moon = minus(disc(0.0, 0.0, r), [disc(-0.50 * r, 0.20 * r, 0.84 * r)]);
    (moon, rabbit_field(0.60 * r, -0.50 * r, 0.52 * r))
}

/// The sun's face and its features about its middle.
pub struct Sun {
    pub face: Field,
    /// A 12-pointed star.
    pub rays: Vec<DVec2>,
    pub eyes: Field,
    pub smile: Field,
    pub cheeks: Field,
}

/// The sun, its face a disc of `r`.
pub fn sun_fields(r: f64) -> Sun {
    let rays: Vec<DVec2> = (0..24)
        .map(|k| {
            let (s, c) = (k as f64 * PI / 12.0).sin_cos();
            let rad = if k % 2 == 0 { 1.70 * r } else { 1.04 * r };
            DVec2::new(rad * c, rad * s)
        })
        .collect();
    let pair = |x: f64, z: f64, a: f64, b: f64| union([oval(-x * r, z * r, a * r, b * r), oval(x * r, z * r, a * r, b * r)]);
    Sun {
        face: disc(0.0, 0.0, r),
        rays: ccw(&densify(&rays, 0.01)),
        eyes: pair(0.30, 0.20, 0.065, 0.095),
        smile: inter([minus(disc(0.0, 0.06 * r, 0.40 * r), [disc(0.0, 0.13 * r, 0.40 * r)]), below(-0.10 * r)]),
        cheeks: pair(0.52, -0.12, 0.14, 0.10),
    }
}

/// The height at `x` of a row of hills: `base` plus cosine humps (centre, height, half width).
pub fn ridge(x: f64, humps: &[(f64, f64, f64)], base: f64) -> f64 {
    humps.iter().fold(base, |z, &(c, h, w)| {
        z + h * (FRAC_PI_2 * ((x - c) / w).clamp(-1.0, 1.0)).cos().powi(2)
    })
}

/// A row of hills from `x0` to `x1` standing on z = 0: [`ridge`] over it, sloping down to the floor over `foot` m at each
/// end (0.35 is usual), so an end never shows as a cut edge.
pub fn hills_outline(x0: f64, x1: f64, humps: &[(f64, f64, f64)], base: f64, foot: f64) -> Vec<DVec2> {
    let mut p = vec![DVec2::new(x0, 0.0), DVec2::new(x1, 0.0)];
    p.extend(linspace(x1, x0, (((x1 - x0) / 0.01) as usize).max(8)).into_iter().map(|x| {
        DVec2::new(x, ridge(x, humps, base) * (0.06 + 0.94 * smoothstep((x - x0).min(x1 - x) / foot)))
    }));
    ccw(&p)
}

/// A strip of grass from `x0` to `x1` standing on z = 0: a band `band` high and blades along its top (a zigzag, their
/// heights in `blade`, some leaning, each tip left blunt by the scissors).
pub fn grass_outline(x0: f64, x1: f64, rng: &mut Rng, band: f64, blade: (f64, f64)) -> Vec<DVec2> {
    let mut p = vec![DVec2::new(x0, 0.0), DVec2::new(x1, 0.0)];
    let mut x = x1;
    while x > x0 + 0.02 {
        let w = rng.uniform(0.028, 0.055);
        let left = (x - w).max(x0);
        let lean = rng.uniform(-0.45, 0.45) * w;
        let (tip, top) = (0.5 * (x + left) + lean, band + rng.uniform(blade.0, blade.1));
        p.extend([(x, band), (tip + 0.0025, top), (tip - 0.0025, top - 0.002)].map(DVec2::from));
        x = left;
    }
    p.push(DVec2::new(x0, band));
    ccw(&densify(&p, 0.01))
}

/// A daisy of radius `r` about the origin: (petals, middle).
pub fn flower_fields(r: f64, petals: usize, rng: &mut Rng) -> (Field, Field) {
    let a0 = rng.uniform(0.0, PI);
    let ring = (0..petals).map(|i| {
        let a = a0 + TAU * i as f64 / petals as f64;
        oval_turned(0.58 * r * a.cos(), 0.58 * r * a.sin(), 0.44 * r, 0.27 * r, a.to_degrees())
    });
    (union(ring.chain([disc(0.0, 0.0, 0.4 * r)])), disc(0.0, 0.0, 0.33 * r))
}

/// A tab of masking tape `w` wide and `h` long about the origin, its two ends torn (a zigzag across).
pub fn tape_outline(w: f64, h: f64, rng: &mut Rng) -> Vec<DVec2> {
    let xs = linspace(-0.5 * w, 0.5 * w, 6);
    let top: Vec<DVec2> = xs.iter().map(|&x| DVec2::new(x, 0.5 * h + rng.uniform(-0.12, 0.12) * w)).collect();
    let mut p: Vec<DVec2> = xs.iter().rev().map(|&x| DVec2::new(x, -0.5 * h + rng.uniform(-0.12, 0.12) * w)).collect();
    p.reverse();
    p.extend(top.into_iter().rev());
    ccw(&p)
}

// =====================================================================================================================
// the layout
// =====================================================================================================================
/// How scissors cut an edge: the longest snip, the wobble of its joints, the longest piece of an edge.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cut {
    pub snip: f64,
    pub wobble: f64,
    pub step: f64,
}

/// Long knife-and-scissor cuts on card and big sheets.
pub const SNIP_BIG: Option<Cut> = Some(Cut { snip: 0.16, wobble: 0.0025, step: 0.03 });
/// Paper pieces.
pub const SNIP: Option<Cut> = Some(Cut { snip: 0.08, wobble: 0.0016, step: 0.012 });
/// Small details.
pub const SNIP_FINE: Option<Cut> = Some(Cut { snip: 0.04, wobble: 0.0008, step: 0.006 });

/// A curl: the paper's face bulges toward -y by `amount` across `x0..x1`, 0 at the sides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bow {
    pub amount: f64,
    pub x0: f64,
    pub x1: f64,
}

/// How far a bow moves its plate's face along y at `x`: -amount (1 - u^2), u from -1 at x0 to 1 at x1.
#[inline]
pub fn bow_y(bow: Option<Bow>, x: f64) -> f64 {
    bow.map_or(0.0, |b| {
        let u = ((2.0 * x - b.x0 - b.x1) / (b.x1 - b.x0)).clamp(-1.0, 1.0);
        -b.amount * (1.0 - u * u)
    })
}

/// A paper plate.
#[derive(Clone, Debug)]
pub struct Plate {
    /// Its material.
    pub role: &'static str,
    /// As drawn, before the scissors: counter-clockwise (x, z), and its holes'.
    pub outline: Vec<DVec2>,
    pub holes: Vec<Vec<DVec2>>,
    /// Its front face (its back at y + thick).
    pub y: f64,
    pub thick: f64,
    pub bow: Option<Bow>,
    /// None: an edge as drawn.
    pub cut: Option<Cut>,
    /// Takes the plate's own (x, y, z) to the object's.
    pub frame: Option<(DMat3, DVec3)>,
    /// The role of its rim and back when they are another material (paper glued on card).
    pub edge: Option<&'static str>,
    /// The lattice of its fill; without it from its size and its holes.
    pub spacing: Option<f64>,
}

/// A plate of paper `thick` thick with its front face at `y`.
pub fn plate(role: &'static str, outline: &[DVec2], y: f64, thick: f64, cut: Option<Cut>) -> Plate {
    let outline = ccw(outline);
    Plate { role, outline, holes: Vec::new(), y, thick, bow: None, cut, frame: None, edge: None, spacing: None }
}

impl Plate {
    pub fn bow(mut self, bow: Bow) -> Plate {
        self.bow = Some(bow);
        self
    }

    pub fn holes<H: AsRef<[DVec2]>>(mut self, holes: impl IntoIterator<Item = H>) -> Plate {
        self.holes = holes.into_iter().map(|h| ccw(h.as_ref())).collect();
        self
    }

    pub fn frame(mut self, r: DMat3, t: DVec3) -> Plate {
        self.frame = Some((r, t));
        self
    }

    pub fn edge(mut self, role: &'static str) -> Plate {
        self.edge = Some(role);
        self
    }

    pub fn spacing(mut self, spacing: f64) -> Plate {
        self.spacing = Some(spacing);
        self
    }
}

/// A matrix written row by row.
pub fn rows3(r: [[f64; 3]; 3]) -> DMat3 {
    DMat3::from_cols_array_2d(&r).transpose()
}

/// Takes a plate lying flat (its y pointing down) to the object's frame.
pub const FLAT: DMat3 = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);

/// The outline moved by (dx, dz).
pub fn shifted(p: &[DVec2], dx: f64, dz: f64) -> Vec<DVec2> {
    p.iter().map(|q| DVec2::new(q.x + dx, q.y + dz)).collect()
}

/// A polygon from its corners.
pub fn poly(p: &[(f64, f64)]) -> Vec<DVec2> {
    p.iter().map(|&q| q.into()).collect()
}

/// A rod from `a` to `b`.
#[derive(Clone, Copy, Debug)]
pub struct Tube {
    pub a: DVec3,
    pub b: DVec3,
    pub r: f64,
    pub role: &'static str,
}

/// A brass split pin at (x, z): its head on the paper at `head`, its legs on the back at `back`.
#[derive(Clone, Copy, Debug)]
pub struct Brad {
    pub x: f64,
    pub z: f64,
    pub head: f64,
    pub back: f64,
}

/// Pencil marks: ruled lines, compass circles, tick crosses (middle, half size), in the drawing's own plane.
#[derive(Clone, Debug, Default)]
pub struct Pencil {
    pub lines: Vec<(DVec2, DVec2)>,
    pub circles: Vec<(DVec2, f64)>,
    pub crosses: Vec<(DVec2, f64)>,
}

/// A thin band along `path` on a surface of this normal (pencil, chalk, a rip's crack).
#[derive(Clone, Debug)]
pub struct Strip {
    pub role: &'static str,
    pub path: Vec<DVec3>,
    pub normal: DVec3,
    pub width: f64,
    pub lift: f64,
}

/// A cord sagging between two pins.
#[derive(Clone, Debug)]
pub struct Cord {
    pub path: Vec<DVec3>,
    pub r: f64,
    pub role: &'static str,
}

/// The cut front edge of corrugated card at `y` from `x0` to `x1`, `z0` to `z1`.
#[derive(Clone, Copy, Debug)]
pub struct Corrugated {
    pub x0: f64,
    pub x1: f64,
    pub y: f64,
    pub z0: f64,
    pub z1: f64,
}

/// What an object has besides plates, tubes and brads.
#[derive(Clone, Debug, Default)]
pub struct Special {
    pub corrugated: Option<Corrugated>,
    pub pencil_floor: Vec<(DVec2, DVec2)>,
    pub pencil_sky: Option<Pencil>,
    /// Its first plate is cut unrolled and bent onto the backdrop's plan; with `bend_all` every plate without a frame.
    pub bend: Option<Sky>,
    pub bend_all: bool,
    pub strips: Vec<Strip>,
    pub cords: Vec<Cord>,
    /// Meshes made with it (a lamp's shade and bulb).
    pub meshes: Vec<Mesh>,
    /// The proscenium's height, for its flex.
    pub flex_height: Option<f64>,
    /// The object stands turned by this about z (degrees).
    pub yaw: f64,
}

/// One object, its origin at `at`.
#[derive(Clone, Debug, Default)]
pub struct Part {
    pub name: String,
    pub plates: Vec<Plate>,
    pub tubes: Vec<Tube>,
    pub brads: Vec<Brad>,
    pub special: Special,
    pub at: DVec3,
}

impl Part {
    pub fn new(name: impl Into<String>, plates: Vec<Plate>) -> Part {
        Part { name: name.into(), plates, ..Default::default() }
    }

    pub fn at(mut self, at: DVec3) -> Part {
        self.at = at;
        self
    }
}

/// A piece on a thread from a batten.
#[derive(Clone, Debug)]
pub struct Hang {
    pub name: String,
    pub kind: &'static str,
    /// On its batten.
    pub anchor: DVec3,
    /// The thread's length at rest.
    pub length: f64,
    /// The piece's width and height.
    pub size: (f64, f64),
    /// Its frame: the thread's end at the origin.
    pub part: Part,
    /// Its pendulum's period and phases.
    pub period: f64,
    pub phase: f64,
    pub twist_period: f64,
    pub twist_phase: f64,
    /// Its share of `swing`.
    pub swing: f64,
    /// Its place in the order they drop in.
    pub order: usize,
}

/// A curtain, in the frame carrier's frame.
#[derive(Clone, Debug)]
pub struct Curtain {
    pub name: &'static str,
    /// -1 her right (at -x), +1 her left.
    pub side: f64,
    /// The middle of its top.
    pub hinge: DVec3,
    /// Its outer edge's x.
    pub outer: f64,
    /// Its inner edge from the floor to the top.
    pub inner_z: Vec<f64>,
    pub inner_x: Vec<f64>,
    pub tie_z: f64,
    pub pleats: usize,
    /// The paper's width.
    pub paper: f64,
    /// The gilt tassel on the inner side of the tie, in the hinge's frame.
    pub tassel: Option<Plate>,
}

/// The backdrop's plan: its flat middle's half width `a` at y = `d`, the radius `r` it bends forward on at each side, the y
/// its straight sides run forward to, and its half length `s` along the plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sky {
    pub a: f64,
    pub r: f64,
    pub d: f64,
    pub front: f64,
    pub s: f64,
}

/// Everything of a theatre that is not a mesh yet. Objects' plates are in their own frames.
#[derive(Clone, Debug)]
pub struct Layout {
    pub width: f64,
    pub height: f64,
    pub depth: f64,
    pub seed: u64,
    /// The battens' y, front to back.
    pub rows: [f64; 3],
    /// floor (its corrugated edge, pencil lines), base, sky (unrolled), sun and sun_rays (about the pin), hills_back,
    /// hills_front, grass, grass_back, flies (the battens between the backdrop's sides).
    pub statics: Vec<Part>,
    /// The proscenium with its valance, and the carrier's place: its origin on the proscenium's foot, its face at y = 0.
    pub frame: (Part, DVec3),
    pub curtains: Vec<Curtain>,
    /// The sun's pin.
    pub sun: Option<DVec3>,
    pub hangs: Vec<Hang>,
    /// The battens' height.
    pub anchor: f64,
    pub sky: Sky,
    /// x0, x1, y0, y1.
    pub floor: [f64; 4],
}

/// Paper details glued on in front of a piece whose face is at `y0`: each a layer further out, a point every `step`.
pub fn layers(
    fields: &[(&'static str, Field)], lo: (f64, f64), hi: (f64, f64), px: f64, y0: f64, step: f64, cut: Option<Cut>,
) -> Vec<Plate> {
    let (layer, thick) = (PAPER * 0.75, PAPER * 0.6);
    let y = |k: usize| y0 - (k + 1) as f64 * layer - thick;
    fields.iter().enumerate().map(|(k, (role, f))| plate(role, &drawn(f, lo, hi, px, step), y(k), thick, cut)).collect()
}

/// Where the hanging pieces hang: name, kind, row (0 front .. 2 back), x as a share of the opening's half width, the
/// thread's end as a share of the opening's height, size (a cloud's width, a star's radius, the moon's radius).
pub const HANGS: [(&str, &str, usize, f64, f64, f64); 9] = [
    ("cloud1", "cloud", 1, -0.636, 0.875, 0.74),
    ("cloud2", "cloud", 2, 0.727, 1.0, 0.68),
    ("cloud3", "cloud", 2, -1.0, 0.672, 0.62),
    ("star1", "star", 0, -0.864, 0.9375, 0.115),
    ("star2", "star", 1, 1.0, 0.766, 0.095),
    ("star3", "star", 1, 0.409, 0.719, 0.085),
    ("star4", "star", 2, 1.227, 0.78, 0.105),
    ("star5", "star", 2, -0.409, 0.734, 0.09),
    ("moon", "moon", 0, 0.773, 0.875, 0.31),
];

/// The y of the three rows of battens the pieces hang from (front to back).
pub fn rows(depth: f64) -> [f64; 3] {
    [(0.34 * depth).max(0.80), 0.575 * depth, 0.83 * depth]
}

/// Where a piece is taped to its thread: under its middle, 32 mm below its top there (`near` m either side), and its curl.
pub fn attach(p: &[DVec2], near: f64) -> (DVec2, Bow) {
    let c = centroid(p);
    let top = |q: &mut dyn Iterator<Item = &DVec2>| q.map(|q| q.y).fold(f64::NEG_INFINITY, f64::max);
    let mut z = top(&mut p.iter().filter(|q| (q.x - c.x).abs() < near));
    if z == f64::NEG_INFINITY {
        z = top(&mut p.iter());
    }
    let at = DVec2::new(c.x, z - 0.032);
    let (lo, hi) = bounds(p);
    (at, Bow { amount: 0.006 * (hi.x - lo.x), x0: lo.x - at.x, x1: hi.x - at.x })
}

/// The plates of a hanging piece in its own frame and its size: the thread's end at the origin, the paper's face just
/// behind it (the piece hanging below, its middle right under the thread) and a tab of tape over it in front.
pub fn hang_part(name: &str, kind: &str, size: f64, rng: &mut Rng) -> (Vec<Plate>, (f64, f64)) {
    let (role, p, hole, layer, cut) = match kind {
        "cloud" => {
            let (w, h) = (size, 0.50 * size);
            let (lo, hi) = ((-0.6 * w, 0.0), (0.6 * w, h));
            let (body, belly) = cloud_fields(w, h, rng);
            let belly = drawn(&belly, lo, hi, 0.003, 0.003);
            ("cloud", drawn(&body, lo, hi, 0.004, 0.005), None, Some(("cloud_shade", belly)), SNIP)
        }
        "star" => {
            let role = if matches!(name, "star1" | "star3" | "star5") { "star" } else { "star2" };
            (role, star_outline(size, rng, 5, 0.46), None, None, SNIP_FINE)
        }
        _ => {
            let (moon, rabbit) = moon_fields(size);
            let (lo, hi) = ((-1.1 * size, -1.1 * size), (1.1 * size, 1.1 * size));
            let rabbit = drawn(&rabbit, lo, hi, 0.0012, 0.003);
            ("moon", drawn(&moon, lo, hi, 0.0025, 0.004), Some(rabbit), None, SNIP_FINE)
        }
    };
    let (at, bow) = attach(&p, 0.02);
    let own = |q: &[DVec2]| shifted(q, -at.x, -at.y);
    let face = THREAD_R + 0.0002 - bow_y(Some(bow), 0.0); // the paper's face just behind the thread there
    let mut plates = vec![plate(role, &own(&p), face, PAPER, cut).bow(bow).holes(hole.map(|h| own(&h)))];
    if let Some((role, q)) = layer {
        plates.push(plate(role, &own(&q), face - 0.0026, 0.0024, SNIP_FINE).bow(bow));
    }
    let mut own_rng = Rng::new(rng.integers(0, 1 << 30));
    let tape = tape_outline(TAPE.0, TAPE.1, &mut own_rng);
    let turn = DVec2::from_angle(own_rng.uniform(-8.0, 8.0).to_radians());
    let tape: Vec<DVec2> = tape.iter().map(|q| turn.rotate(*q) + DVec2::new(0.0, 0.006)).collect();
    plates.push(plate("tape", &tape, -THREAD_R - 0.0001 - TAPE.2, TAPE.2, None));
    let (lo, hi) = bounds(&p);
    (plates, (hi.x - lo.x, hi.y - lo.y))
}

/// The proscenium's plates in the frame carrier's frame, and its height. `hw` is the opening's half width, `h` its height.
pub fn proscenium(hw: f64, h: f64) -> (Vec<Plate>, f64) {
    let outer = hw + PILLAR;
    let top = h + HEADER;
    let (cw, ch) = CREST;
    let scallops = linspace(PI * 0.06, PI * 0.94, 11)
        .into_iter()
        .map(|t| disc(cw * t.cos(), top + ch * t.sin() * 0.94, 0.075));
    let crest = union([inter([oval(0.0, top, cw, ch), above(top - 0.05)])].into_iter().chain(scallops));
    let finials = [-1.0, 1.0].map(|s| {
        let x = s * (outer - 0.13);
        union([disc(x, top + 0.15, 0.075), rect(x - 0.025, top - 0.05, x + 0.025, top + 0.12)])
    });
    // the opening, its top a shallow arch; open at the foot
    let opening = Field::new(move |x, z| (hw - x.abs()).min(h + ARCH * (1.0 - (x / hw).powi(2)) - z));
    let frame = minus(
        union([rect(-outer, 0.0, outer, top), crest].into_iter().chain(finials)),
        [opening.clone()],
    );
    let (lo, hi) = ((-outer - 0.05, -0.05), (outer + 0.05, top + ch + 0.15));
    let trim = inter([
        minus(grow(opening.clone(), 0.085), [grow(opening, 0.035)]),
        above(0.03),
        frame.clone(),
    ]);
    let star = shifted(&star_outline(0.11, &mut Rng::new(3), 5, 0.46), 0.0, top + 0.24);
    let mut plates = vec![plate("proscenium", &drawn(&frame, lo, hi, 0.006, 0.012), 0.0, CARD, SNIP_BIG)];
    plates.extend(layers(&[("trim", trim)], lo, hi, 0.005, 0.0, 0.012, SNIP));
    let medal = disc(0.0, top + 0.24, 0.17);
    plates.extend(layers(&[("gilt", medal)], (-0.3, top), (0.3, top + 0.5), 0.003, 0.0, 0.004, SNIP_FINE));
    plates.push(plate("trim", &star, -2.0 * PAPER * 0.75 - PAPER * 0.6, PAPER * 0.6, SNIP_FINE));
    let xm = 0.5 * (hw + 0.085 + outer); // down the middle of each pillar beside its trim
    for s in [-1.0, 1.0] {
        for z in linspace(0.45, top - 0.35, 4) {
            let petals = linspace_open(0.0, TAU, 8)
                .into_iter()
                .map(|a| disc(s * xm + 0.062 * a.cos(), z + 0.062 * a.sin(), 0.022));
            let dot = union([disc(s * xm, z, 0.05)].into_iter().chain(petals));
            let p = drawn(&dot, (s * xm - 0.1, z - 0.1), (s * xm + 0.1, z + 0.1), 0.0015, 0.003);
            plates.push(plate("gilt", &p, -PAPER * 0.75 - PAPER * 0.6, PAPER * 0.6, SNIP_FINE));
        }
    }
    (plates, top + ch)
}

/// The valance's plates (behind the proscenium, in the carrier's frame).
pub fn valance(hw: f64, h: f64) -> Vec<Plate> {
    let (low, cusp, n) = VALANCE;
    let (x0, x1) = (-hw - 0.09, hw + 0.09);
    let sw = (x1 - x0) / n as f64;
    let zc = h - cusp;
    let top = h + 0.22;
    let scallops = |z: f64| (0..n).map(move |k| oval(x0 + sw * (k as f64 + 0.5), z, 0.5 * sw + 0.002, low - cusp));
    let body = union([rect(x0, zc, x1, top)].into_iter().chain(scallops(zc)));
    let under = union([rect(x0, zc, x1, top - 0.1)].into_iter().chain(scallops(zc - 0.035)));
    let (lo, hi) = ((x0 - 0.05, zc - low), (x1 + 0.05, top + 0.05));
    let y = CARD + 0.008;
    let mut plates = vec![
        plate("trim", &drawn(&under, lo, hi, 0.004, 0.008), y + PAPER + 0.003, PAPER, SNIP),
        plate("valance", &drawn(&body, lo, hi, 0.004, 0.008), y, PAPER, SNIP),
    ];
    for k in 1..n {
        let x = x0 + sw * k as f64;
        let f = union([oval(x, zc - 0.075, 0.021, 0.036), rect(x - 0.004, zc - 0.05, x + 0.004, zc + 0.01)]);
        let p = drawn(&f, (x - 0.05, zc - 0.13), (x + 0.05, zc + 0.03), 0.0015, 0.003);
        plates.push(plate("gilt", &p, y - 0.004, 0.003, SNIP_FINE));
    }
    plates
}

/// One curtain (side -1 her right, +1 her left).
pub fn curtain(side: f64, hw: f64, h: f64) -> Curtain {
    let top = h + 0.15;
    let xo = side * (hw + 0.10);
    let x_top = side * (0.62 * hw / 1.1);
    let bezier = |a: DVec2, b: DVec2, c: DVec2, s: f64| (1.0 - s).powi(2) * a + 2.0 * (1.0 - s) * s * b + s.powi(2) * c;
    let (p0, c1) = (DVec2::new(x_top, top), DVec2::new(side * 0.66 * hw / 1.1, 2.1));
    let p1 = DVec2::new(side * (hw - 0.08), TIE_Z);
    let (c2, p2) = (DVec2::new(side * (hw - 0.03), 0.6), DVec2::new(side * (hw - 0.22), 0.03));
    let s = linspace(0.0, 1.0, 40);
    let mut inner: Vec<DVec2> = s.iter().map(|&s| bezier(p2, c2, p1, s)).collect(); // the floor up to the tie
    inner.extend(s[1..].iter().map(|&s| bezier(p1, c1, p0, s))); // the tie up to the top
    let width = inner.iter().map(|p| (p.x - xo).abs()).fold(0.0, f64::max);
    let hinge = DVec3::new(0.5 * (xo + x_top), CURTAIN_Y - YP, top);
    let mut c = Curtain {
        name: if side < 0.0 { "curtain_R" } else { "curtain_L" },
        side,
        hinge,
        outer: xo,
        inner_z: inner.iter().map(|p| p.y).collect(),
        inner_x: inner.iter().map(|p| p.x).collect(),
        tie_z: TIE_Z,
        pleats: PLEATS,
        paper: width * 1.06,
        tassel: None,
    };
    let fringe = (0..5).map(|k| rect(-0.026 + 0.0105 * k as f64, -0.16, -0.019 + 0.0105 * k as f64, -0.08));
    let tassel = union([oval(0.0, -0.075, 0.026, 0.040), rect(-0.006, -0.04, 0.006, 0.004)].into_iter().chain(fringe));
    let p = drawn(&tassel, (-0.05, -0.18), (0.05, 0.02), 0.0012, 0.003);
    let p = shifted(&p, p1.x - side * 0.02 - hinge.x, TIE_Z - 0.025 - top);
    let y = -(c.fold_depth(TIE_Z, 8 * PLEATS + 1) + 0.016);
    c.tassel = Some(plate("gilt", &p, y, 0.003, SNIP_FINE));
    c
}

impl Curtain {
    /// The accordion fold: (x, y off the curtain's middle plane) at the share `u` (0 outer edge .. 1 inner edge) of its
    /// width at height `z`. The paper keeps its width: where the curtain is gathered the folds are deeper.
    pub fn pleat(&self, u: f64, z: f64) -> (f64, f64) {
        let xi = np::interp1(z, &self.inner_z, &self.inner_x);
        let w = (xi - self.outer).abs();
        let k = 2.0 * self.pleats as f64;
        let depth = ((self.paper / k).powi(2) - (w / k).powi(2)).max(0.0).sqrt();
        let fold = 1.0 - 2.0 * (np::py_mod(u * k, 2.0) - 1.0).abs(); // -1 .. 1, a fold every 1/k of the width
        (self.outer + u * (xi - self.outer), 0.5 * depth * fold)
    }

    /// The deepest fold at height `z`, over `n` places across.
    pub fn fold_depth(&self, z: f64, n: usize) -> f64 {
        linspace(0.0, 1.0, n).into_iter().map(|u| self.pleat(u, z).1.abs()).fold(0.0, f64::max)
    }

    /// The top of its inner edge.
    pub fn top(&self) -> f64 {
        self.inner_z.iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }

    /// Its flex shape at value 1 (m along -y): the free skirt under the tie swings, the swag over it bellies.
    pub fn billow(&self, z: f64) -> f64 {
        CURTAIN_BILLOW * if z < self.tie_z {
            ((self.tie_z - z) / self.tie_z).clamp(0.0, 1.0).powi(2)
        } else {
            (PI * ((z - self.tie_z) / (self.top() - self.tie_z)).clamp(0.0, 1.0)).sin() * 0.45
        }
    }
}

/// The proscenium's flex shape at value 1 (m along -y): the top leans out, the foot stays.
pub fn proscenium_flex(z: f64, height: f64) -> f64 {
    FLEX_TOP * (z / height).clamp(0.0, 1.0).powi(2)
}

/// The backdrop's plan. It is as wide as can be while its sides stay behind the pillars seen from [`SKY_VIEW`] m in front of
/// her (the pulled-back view); a 3/4 view from 2 m out at 35 degrees then sees its curved side instead of what is beyond.
pub fn sky_shape(width: f64, depth: f64) -> Sky {
    let (r, front) = (SKY_BEND, SKY_FRONT);
    let a = (0.5 * width + PILLAR) * (front + SKY_VIEW) / (YP + SKY_VIEW) - r - SKY_CARD - 0.03;
    Sky { a, r, d: depth, front, s: a + FRAC_PI_2 * r + (depth - r - front) }
}

impl Sky {
    /// The backdrop's face at the arc length `s` from its middle (s < 0 toward -x), and its unit normal toward the stage,
    /// both in plan.
    pub fn plan(&self, s: f64) -> (DVec2, DVec2) {
        let side = if s < 0.0 { -1.0 } else { 1.0 };
        let u = s.abs();
        let along = (u - self.a - FRAC_PI_2 * self.r).max(0.0);
        if u <= self.a {
            return (DVec2::new(s, self.d - along), DVec2::new(0.0, -1.0));
        }
        let (sin, cos) = ((u - self.a) / self.r).clamp(0.0, FRAC_PI_2).sin_cos();
        (
            DVec2::new(side * (self.a + self.r * sin), self.d - self.r + self.r * cos - along),
            DVec2::new(-side * sin, -cos),
        )
    }

    /// The x (> 0) of the backdrop's face at the depth `y` (its sides are mirror images).
    pub fn side(&self, y: f64) -> f64 {
        let dy = (y - (self.d - self.r)).clamp(0.0, self.r);
        self.a + (self.r * self.r - dy * dy).max(0.0).sqrt()
    }

    /// A point of the unrolled backdrop (x the arc length along its plan, y behind its face, z up) bent onto its plan in the
    /// set's frame: paper bends without stretching.
    pub fn bend(&self, v: DVec3) -> DVec3 {
        let (p, n) = self.plan(v.x);
        DVec3::new(p.x - v.y * n.x, p.y - v.y * n.y, v.z)
    }

    /// The backdrop's arc length at its point nearest (x, y), to 2 mm.
    pub fn arc_at(&self, x: f64, y: f64) -> f64 {
        let s = linspace(-self.s, self.s, (2.0 * self.s / 0.002) as usize + 1);
        s[mk_geo::num::argmin(s.iter().map(|&s| (self.plan(s).0 - DVec2::new(x, y)).length_squared()))]
    }
}

/// The order the hanging pieces drop in: shuffled by the seed, the moon last.
pub fn order(seed: u64) -> Vec<&'static str> {
    let names: Vec<&str> = HANGS.iter().map(|h| h.0).filter(|&n| n != "moon").collect();
    let mut out: Vec<&str> = rng(seed, "order").permutation(names.len()).into_iter().map(|i| names[i]).collect();
    out.push("moon");
    out
}

/// A folded card stand behind a flat: a right triangle in the y-z plane at `x`, its upright edge against the flat's back
/// from the floor up to `height`, its foot `depth` along the floor, its tip cut off square; four straight knife cuts (it
/// stands behind its flat).
pub fn stand(x: f64, y_back: f64, height: f64, depth: f64) -> Plate {
    let depth = depth.min(0.8 * height);
    let p = poly(&[(0.0, 0.0), (depth, 0.0), (0.3 * depth, height), (0.0, height)]);
    // its x along +y, its thickness along -x
    let r = DMat3::from_cols(DVec3::Y, DVec3::NEG_X, DVec3::Z);
    plate("cardboard", &p, -0.004, 0.008, None).frame(r, DVec3::new(x, y_back, 0.0))
}

/// The theatre's own layout, before any scene changes it.
pub fn layout(width: f64, height: f64, depth: f64, seed: u64) -> Layout {
    let (hw, h, d) = (0.5 * width, height, depth);
    let sky = sky_shape(width, d);
    let side = sky.a + sky.r;
    let (fx, fy0, fy1) = (side + 0.05, FLOOR_FRONT, d + 0.12);
    let ff = hw + PILLAR + 0.07; // the floor's front edge: a little wider than the proscenium
    let za = h + 1.0;
    let sky_top = h + 1.25;
    let mut statics = Vec::with_capacity(10);

    // the floor: corrugated card on its side, `floor` paper on top, the flutes in front, narrowing to the proscenium's
    // width at its front edge; under it the stage's base
    let p = poly(&[(-ff, fy0), (ff, fy0), (fx, SKY_FRONT), (fx, fy1), (-fx, fy1), (-fx, SKY_FRONT)]);
    let cut = Some(Cut { snip: 0.16, wobble: 0.0012, step: 0.03 });
    let mut floor = Part::new("floor", vec![plate("floor", &p, 0.0, FLOOR_T, cut).frame(FLAT, DVec3::ZERO).edge("cardboard")]);
    let (yb, yf) = (0.745 * d, 0.45 * d);
    floor.special.corrugated = Some(Corrugated { x0: -ff, x1: ff, y: fy0, z0: -FLOOR_T, z1: 0.0 });
    floor.special.pencil_floor = [
        ((-0.75 * side, yb - 0.03), (0.75 * side, yb - 0.03)),
        ((-0.85 * side, yf - 0.03), (0.85 * side, yf - 0.03)),
        ((-0.85 * hw, fy0 + 0.10), (0.85 * hw, fy0 + 0.10)),
        ((0.0, fy0 + 0.12), (0.0, -0.15)),
        ((-0.06, -0.06), (0.06, 0.06)),
        ((-0.06, 0.06), (0.06, -0.06)),
    ]
    .map(|(a, b)| (v2(a), v2(b)))
    .to_vec();
    statics.push(floor);
    let base = poly(&[(-ff, BASE_BOTTOM), (ff, BASE_BOTTOM), (ff, -FLOOR_T), (-ff, -FLOOR_T)]);
    let cx = pelmet_scallops(hw);
    let sw = 2.0 * ff / cx.len() as f64;
    let pelmet = union(
        [rect(-ff + 0.02, -0.15, ff - 0.02, -FLOOR_T - 0.012)]
            .into_iter()
            .chain(cx.iter().map(|&x| oval(x, -0.15, 0.5 * sw + 0.002, 0.075))),
    );
    let mut plates = vec![
        plate("proscenium", &densify(&base, 0.2), fy0, 0.02, SNIP_BIG),
        plate("trim", &drawn(&pelmet, (-ff - 0.05, -0.3), (ff + 0.05, 0.0), 0.004, 0.008), fy0 - 0.0035, 0.003, SNIP),
    ];
    plates.extend(cx.iter().map(|&x| {
        let p = drawn(&disc(x, -0.165, 0.022), (x - 0.04, -0.2), (x + 0.04, -0.13), 0.0012, 0.003);
        plate("gilt", &p, fy0 - 0.0035 - 0.0003 - 0.0025, 0.0025, SNIP_FINE)
    }));
    statics.push(Part::new("base", plates));

    // the backdrop, unrolled (x = arc length along its plan), its stands behind the flat middle and pencil lines; the sun
    // pinned to its flat middle
    let s = sky.s;
    let sheet = poly(&[(-s, 0.0), (s, 0.0), (s, sky_top), (-s, sky_top)]);
    let r_sun = 0.17;
    let sun_at = DVec3::new(-(sky.a - 1.7 * r_sun - 0.02), d, 0.70 * h); // upper left, clear of her ears; under a cloud
    let mut plates = vec![plate("sky", &densify(&sheet, 0.25), 0.0, SKY_CARD, SNIP_BIG)];
    plates.extend([-0.6 * sky.a, 0.0, 0.6 * sky.a].map(|x| stand(x, d + SKY_CARD, 0.5 * sky_top, 0.55)));
    let mut part = Part::new("sky", plates);
    part.special.bend = Some(sky);
    part.special.pencil_sky = Some(Pencil {
        lines: vec![
            (v2((-s + 0.08, 0.62)), v2((s - 0.08, 0.62))),
            (v2((-s + 0.12, sky_top - 0.12)), v2((s - 0.12, sky_top - 0.12))),
        ],
        circles: vec![(DVec2::new(sun_at.x, sun_at.z), 1.70 * r_sun + 0.06)],
        crosses: linspace(-s + 0.3, s - 0.3, 9).into_iter().map(|x| (DVec2::new(x, sky_top - 0.12), 0.03)).collect(),
    });
    statics.push(part);
    let sun = sun_fields(r_sun);
    let (lo, hi) = ((-2.0 * r_sun, -2.0 * r_sun), (2.0 * r_sun, 2.0 * r_sun));
    let ry = -0.0015 - PAPER; // the rays' face, about the pin (its frame: y 0 on the sky)
    let fy = ry - 0.0005 - PAPER; // the face's
    let dy = fy - 0.001 - 0.0025; // the eyes', the smile's and the cheeks'
    let mut plates = vec![plate("sun", &drawn(&sun.face, lo, hi, 0.003, 0.006), fy, PAPER, SNIP)];
    plates.extend([("ink", &sun.eyes), ("ink", &sun.smile), ("cheek", &sun.cheeks)].map(|(role, f)| {
        plate(role, &drawn(f, lo, hi, 0.0015, 0.003), dy, 0.0025, SNIP_FINE)
    }));
    // the brad (its head the sun's nose) through to the sky's back
    let pin = Brad { x: 0.0, z: 0.0, head: fy - 0.0006, back: SKY_CARD + 0.001 };
    statics.push(Part { brads: vec![pin], ..Part::new("sun", plates).at(sun_at) });
    let rays = plate("sun_rays", &resample(&sun.rays, 0.006), ry, PAPER, SNIP);
    statics.push(Part::new("sun_rays", vec![rays]).at(sun_at));

    // the hills: two rows standing on the floor on folded stands, inside the backdrop's sides
    let back = hills_back(hw);
    let front = [(-0.40 * hw / 1.1, 0.30, 0.9), (0.95 * hw / 1.1, 0.38, 0.9), (-1.45, 0.28, 0.7)];
    for (name, y, humps, base_z, role) in
        [("hills_back", yb, back, 0.30, "hill_back"), ("hills_front", yf, front, 0.17, "hill_front")]
    {
        let hx = sky.side(y + 0.05) - 0.04;
        let bow = Bow { amount: 0.012, x0: -hx, x1: hx };
        let mut plates = vec![plate(role, &hills_outline(-hx, hx, &humps, base_z, 0.35), y, 0.010, SNIP_BIG).bow(bow)];
        plates.extend([-0.55 * hx, 0.55 * hx].map(|x| {
            stand(x, y + 0.010 + bow_y(Some(bow), x), 0.7 * ridge(x, &humps, base_z), 0.28)
        }));
        statics.push(Part::new(name, plates));
    }

    // the grass and its flowers
    let spots = [
        (-1.15, 0.27, 0.06), (-0.92, 0.20, 0.05), (-0.62, 0.23, 0.055), (0.58, 0.22, 0.055), (0.86, 0.28, 0.06),
        (1.12, 0.19, 0.05), (-0.30, 0.15, 0.04), (0.30, 0.16, 0.042),
    ];
    let gx = hw + 0.15;
    let blades = grass_outline(-gx, gx, &mut rng(seed, "grass"), 0.045, (0.05, 0.11));
    let mut plates = vec![plate("grass", &blades, GRASS_Y.0, PAPER, SNIP_FINE)];
    for (k, (x, z, r)) in spots.into_iter().enumerate() {
        let x = x * hw / 1.1;
        let (petals, eye) = flower_fields(r, 6, &mut rng(seed, &format!("flower:{k}")));
        let (lo, hi) = ((x - 1.3 * r, z - 1.3 * r), (x + 1.3 * r, z + 1.3 * r));
        let role = ["flower", "flower2", "flower3"][k % 3];
        let p = drawn(&petals.moved(x, z), lo, hi, 0.0015, 0.003);
        plates.push(plate(role, &p, GRASS_Y.0 - 0.006, PAPER * 0.75, SNIP_FINE));
        let p = drawn(&eye.moved(x, z), lo, hi, 0.0012, 0.003);
        plates.push(plate("flower_eye", &p, GRASS_Y.0 - 0.0095, 0.0024, SNIP_FINE));
        let stem = poly(&[(x - 0.005, 0.035), (x + 0.005, 0.035), (x + 0.0028, z), (x - 0.0028, z)]);
        plates.push(plate("grass", &stem, GRASS_Y.0 - 0.0032, 0.0025, SNIP_FINE));
    }
    // the foot of a strip folded back flat along the floor: it stands on it
    let flap = |y: f64, role: &'static str| {
        let p = densify(&poly(&[(-gx, y), (gx, y), (gx, y + 0.03), (-gx, y + 0.03)]), 0.3);
        plate(role, &p, 0.0, PAPER, SNIP).frame(FLAT, DVec3::new(0.0, 0.0, PAPER))
    };
    plates.push(flap(GRASS_Y.0 + PAPER, "grass"));
    statics.push(Part::new("grass", plates));
    let blades = grass_outline(-gx, gx, &mut rng(seed, "grass_back"), 0.06, (0.07, 0.14));
    statics.push(Part::new("grass_back", vec![
        plate("grass_back", &blades, GRASS_Y.1, PAPER, SNIP_FINE),
        flap(GRASS_Y.1 + PAPER, "grass_back"),
    ]));

    // the battens the pieces hang from: dowels across between the backdrop's sides, taped to them at both ends
    let ys = rows(d);
    let (mut tubes, mut tapes) = (Vec::with_capacity(12), Vec::with_capacity(6));
    for (k, &y) in ys.iter().enumerate() {
        let (rod, ends) = batten(&sky, y, za, |sgn| rng(seed, &format!("batten tape:{k}:{sgn:?}")));
        tubes.push(rod);
        tapes.extend(ends);
    }

    // the hanging pieces, a band of tape round the batten at each thread
    let order = order(seed);
    let mut hangs = Vec::with_capacity(HANGS.len());
    for (name, kind, row, xs, zs, size) in HANGS {
        let mut r = rng(seed, &format!("hang:{name}"));
        let (plates, size) = hang_part(name, kind, size, &mut r);
        let (x, y) = (xs * hw, ys[row]);
        let length = za - zs * h;
        hangs.push(Hang {
            name: name.into(),
            kind,
            anchor: DVec3::new(x, y, za),
            length,
            size,
            part: Part::new(name, plates),
            period: TAU * ((length + 0.5 * size.1) / G).sqrt(),
            phase: r.uniform(0.0, TAU),
            twist_period: r.uniform(TWIST_PERIOD.0, TWIST_PERIOD.1),
            twist_phase: r.uniform(0.0, TAU),
            swing: r.uniform(0.8, 1.2),
            order: order.iter().position(|&n| n == name).unwrap(),
        });
        tubes.push(thread_tape(x, y, za));
    }
    statics.push(Part { tubes, ..Part::new("flies", tapes) });

    // the proscenium and the valance, the curtains: in the carrier's frame (origin on the proscenium's foot)
    let (mut plates, pro_top) = proscenium(hw, h);
    plates.extend(valance(hw, h));
    let mut frame = Part::new("proscenium", plates);
    frame.special.flex_height = Some(pro_top);
    Layout {
        width,
        height,
        depth,
        seed,
        rows: ys,
        statics,
        frame: (frame, DVec3::new(0.0, YP, 0.0)),
        curtains: [-1.0, 1.0].map(|s| curtain(s, hw, h)).to_vec(),
        sun: Some(sun_at),
        hangs,
        anchor: za,
        sky,
        floor: [-fx, fx, fy0, fy1],
    }
}

/// A batten across the stage at `y`, `za` up: a dowel between the backdrop's sides, and the tape that holds it to them at
/// both ends, torn as `rng(side)` draws.
pub fn batten(sky: &Sky, y: f64, za: f64, rng: impl Fn(f64) -> Rng) -> (Tube, [Plate; 2]) {
    let end = sky.side(y) - 0.002;
    let tapes = [-1.0, 1.0].map(|sgn| {
        let (p, n) = sky.plan(sky.arc_at(sgn * end, y));
        // its x along the wall, its face to the stage
        let r = rows3([[-n.y, -n.x, 0.0], [n.x, -n.y, 0.0], [0.0, 0.0, 1.0]]);
        plate("tape", &tape_outline(0.045, 0.085, &mut rng(sgn)), -0.0015 - TAPE.2, TAPE.2, None).frame(r, p.extend(za))
    });
    (Tube { a: DVec3::new(-end, y, za), b: DVec3::new(end, y, za), r: BATTEN_R, role: "cardboard" }, tapes)
}

/// The band of tape round a batten where a thread is tied at (x, y).
pub fn thread_tape(x: f64, y: f64, za: f64) -> Tube {
    let (a, b) = (DVec3::new(x - 0.018, y, za), DVec3::new(x + 0.018, y, za));
    Tube { a, b, r: BATTEN_R + 0.0015, role: "tape" }
}

/// The humps of the back row of hills.
pub fn hills_back(hw: f64) -> [(f64, f64, f64); 3] {
    [(-1.05 * hw / 1.1, 0.62, 1.0), (0.42 * hw / 1.1, 0.55, 1.1), (1.45, 0.40, 0.8)]
}

/// The middles of the scallops of the base's pelmet, for an opening of half width `hw`.
pub fn pelmet_scallops(hw: f64) -> Vec<f64> {
    let ff = hw + PILLAR + 0.07;
    let n = np::rint(2.0 * ff / 0.26);
    let sw = 2.0 * ff / n;
    (0..n as usize).map(|k| -ff + sw * (k as f64 + 0.5)).collect()
}

// =====================================================================================================================
// motion (clip seconds t)
// =====================================================================================================================
#[inline]
pub fn smoothstep(u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// amp e^(-k u) sin(2 pi hz u + phase) from t0 (u = t - t0), 0 before; the envelope is down to 3 % after `secs`.
pub fn settle(t: f64, t0: f64, amp: f64, hz: f64, secs: f64, phase: f64) -> f64 {
    let u = t - t0;
    if u < 0.0 {
        return 0.0;
    }
    let k = (1.0 / 0.03f64).ln() / secs;
    amp * (-k * u).exp() * (TAU * hz * u + phase).sin()
}

/// Height over its place of something let go at `t0` from `height` that lands `fall` s later (falling evenly faster) and
/// bounces twice, each time with [`FRAME_HOP`] of the speed it hit with; `height` before t0.
pub fn drop(t: f64, t0: f64, height: f64, fall: f64) -> f64 {
    if t < t0 {
        return height;
    }
    let g = 2.0 * height / (fall * fall);
    let (mut v, mut start) = (g * fall * FRAME_HOP, t0 + fall);
    if t < start {
        return height - 0.5 * g * (t - t0).powi(2);
    }
    for _ in 0..2 {
        let span = 2.0 * v / g;
        if t < start + span {
            let w = t - start;
            return v * w - 0.5 * g * w * w;
        }
        start += span;
        v *= FRAME_HOP;
    }
    0.0
}

/// When something [`drop`] lets go at `t0` is down for good.
pub fn landing(t0: f64, height: f64, fall: f64) -> f64 {
    let g = 2.0 * height / (fall * fall);
    let v = g * fall * FRAME_HOP;
    t0 + fall + 2.0 * v / g + 2.0 * v * FRAME_HOP / g
}

/// The thread of a piece let go at a moment with `wound` m of it out: it falls, the thread catches at its length and
/// stretches like a spring of `hz`, throwing the piece back up with `e` of its speed (slack while it flies), and catches it
/// again; the last of `catches` catches rings out (damping `zeta`).
#[derive(Clone, Copy, Debug)]
pub struct Yoyo {
    pub g: f64,
    pub hz: f64,
    pub e: f64,
    pub catches: usize,
    pub zeta: f64,
    pub wound: f64,
}

pub const YOYO: Yoyo = Yoyo { g: 2.2 * G, hz: 4.0, e: 0.45, catches: 3, zeta: 0.25, wound: 0.02 };

impl Yoyo {
    /// Seconds from the release to the thread's first catch.
    pub fn catch_lead(&self, length: f64) -> f64 {
        (2.0 * (length - self.wound).max(1e-6) / self.g).sqrt()
    }

    /// The thread's length at `t` for a piece let go at `t0`.
    pub fn length(&self, t: f64, t0: f64, length: f64) -> f64 {
        if t < t0 {
            return self.wound;
        }
        let w0 = TAU * self.hz;
        let fall = self.catch_lead(length);
        let mut start = t0 + fall;
        if t < start {
            return self.wound + 0.5 * self.g * (t - t0).powi(2);
        }
        let mut v = self.g * fall;
        for _ in 1..self.catches {
            let span = PI / w0;
            if t < start + span {
                return length + v / w0 * (w0 * (t - start)).sin();
            }
            start += span;
            v *= self.e;
            let span = 2.0 * v / self.g; // thrown back up: slack until it comes down again
            if t < start + span {
                let w = t - start;
                return length - (v * w - 0.5 * self.g * w * w);
            }
            start += span;
        }
        let w = t - start; // the last catch rings out
        let wd = w0 * (1.0 - self.zeta * self.zeta).sqrt();
        length + v / wd * (-self.zeta * w0 * w).exp() * (wd * w).sin()
    }
}

/// One keyed value of one object. Objects are named without the set's prefix; `path` is Blender's (`location`,
/// `rotation_euler`, `scale`) or `shape:<key>` for a shape key's value.
#[derive(Clone, Debug)]
pub struct Channel {
    pub object: String,
    pub path: &'static str,
    pub index: usize,
    pub values: Vec<f64>,
}

impl Channel {
    pub fn new(object: impl Into<String>, path: &'static str, index: usize, values: Vec<f64>) -> Channel {
        Channel { object: object.into(), path, index, values }
    }
}

/// The frames a paper set is keyed on.
#[derive(Clone, Debug)]
pub struct KeyTimes {
    pub frames: Vec<f64>,
    /// The clip second each key shows.
    pub times: Vec<f64>,
    /// Keys hold their value (CONSTANT); else they are joined (LINEAR).
    pub held: bool,
}

/// Every frame; or with `step` poses a second the steps of a grid that starts on clip second `step_from`, each held from
/// half a frame before its frame (so no shutter spans a step, as docs/design.md: Stepped motion holds) with the time of its
/// own frame; the first key holds the step the scene starts in.
pub fn key_times(start: i64, end: i64, frame0: f64, fps: f64, step: f64, step_from: f64) -> Result<KeyTimes> {
    let (start, end) = (start as f64, end as f64);
    if step <= 0.0 {
        let frames = arange(start, end + 1.0, 1.0);
        let times = frames.iter().map(|f| (f - frame0) / fps).collect();
        return Ok(KeyTimes { frames, times, held: false });
    }
    if step > fps {
        bail!("paper_theatre: step = {step} poses a second is more than the scene's {fps} frames");
    }
    let period = fps / step;
    let origin = frame0 + step_from * fps;
    let (k0, k1) = (((start - origin) / period).floor() as i64 - 1, ((end - origin) / period).ceil() as i64 + 1);
    let mut g: Vec<f64> = (k0..=k1).map(|k| np::rint(origin + k as f64 * period)).collect();
    g.dedup();
    let first = g.partition_point(|&f| f <= start) - 1;
    let last = g.partition_point(|&f| f <= end);
    let g = &g[first..last.max(first + 1)];
    let mut frames: Vec<f64> = g.iter().map(|f| f - 0.5).collect();
    frames[0] = start - 0.5;
    Ok(KeyTimes { frames, times: g.iter().map(|f| (f - frame0) / fps).collect(), held: true })
}
