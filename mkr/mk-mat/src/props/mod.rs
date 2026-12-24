//! The makers of the library's props, one module per Python module.
pub mod bedroom_decor_clock;
pub mod bedroom_furniture;
pub mod bedroom_soft_mats;
pub mod bedroom_soft_nodes;
pub mod bedroom_tech_lamp;
pub mod bedroom_tech_player;
pub mod bedroom_tech_tape;
pub mod burst;
pub mod butterflies;
pub mod butterfly_parts;
pub mod cafe;
pub mod cafe_deco;
pub mod cafe_ipod;
pub mod cafe_mug;
pub mod cafe_plants;
pub mod carrot_plush;
pub mod chalkboard;
pub mod colorbar_card;
pub mod confetti;
pub mod convertible_mats;
pub mod convertible_palette;
pub mod dinner_plate;
pub mod dragonfly;
pub mod electric_bass_mats;
pub mod electric_guitar_mats;
pub mod giant_carrot_mats;
pub mod golden_spike;
pub mod hearts;
pub mod idol_stage;
pub mod kaleidoscope_mats;
pub mod marionette;
pub mod mesh;
pub mod mile_post_mats;
pub mod offset_guitar;
pub mod paper_planet;
pub mod paper_scissors;
pub mod paper_sea;
pub mod papercraft_mats;
pub mod parent_cutout_mats;
pub mod penlight;
pub mod pillow_cloud;
pub mod practice_amp;
pub mod rail_track;
pub mod record_treadmill_mats;
pub mod sandbox_piano;
pub mod semi_truck_mats;
pub mod sky_events;
pub mod space;
pub mod speaker_stack;
pub mod spike_mallet;
pub mod traffic_car;
pub mod turntable_mats;

/// (rgba, slot name) of a label colour: a palette slot's name, or a `#rrggbb` value (no name).
pub fn accent<'a>(k: &crate::kit::Kit, spec: &'a str) -> ([f64; 4], Option<&'a str>) {
    if spec.starts_with('#') { (crate::rgba(crate::linear(spec), 1.0), None) } else { (k.slot(spec), Some(spec)) }
}
