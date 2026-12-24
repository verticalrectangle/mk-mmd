//! What a project asks of its type and its frames: every wrong ask refused in the words that say what to change, every
//! right one taken. The asks are `data/asked.jsonl.gz`, one a line.

mod asks;

use anyhow::Result;
use asks::{Ask, hold};
use mk_base::colour::resolve_colour;
use mk_base::palette;
use mk_base::project::{Project, parse_frames};
use mk_base::text::{screen, tapefx, typefx, typering, typeset, typezones, wordtype};
use mk_base::bonemap;
use serde_json::{Value, json};
use toml::Table;

const ASKED: &[u8] = include_bytes!("data/asked.jsonl.gz");

fn asked(call: &str, least: usize, run: impl Fn(&Ask) -> Result<Value>) {
    hold(ASKED, call, least, run);
}

fn taken<T>(r: Result<T>) -> Result<Value> {
    r.map(|_| Value::Null)
}

fn tables(v: &Value) -> Table {
    Table::try_from(v).unwrap()
}

#[test]
fn moving_type_is_taken_or_refused_with_the_reason() {
    asked("typefx.kinetic_spec", 35, |a| Ok(json!(typefx::kinetic_spec(&tables(a.at(0)))?)));
    asked("typefx.backing_spec", 10, |a| Ok(json!(typefx::backing_spec(&tables(a.at(0)))?)));
    asked("typefx.outline_spec", 7, |a| Ok(json!(typefx::outline_spec(&tables(a.at(0)))?)));
    asked("typering.options", 18, |a| Ok(json!(typering::options(&tables(a.at(0)))?)));
}

#[test]
fn a_text_s_alignment_and_number_are_read_or_refused_with_the_reason() {
    asked("typeset.parse_format", 8, |a| taken(typeset::parse_format(a.at(0).as_str().unwrap())));
    asked("typeset.parse_align", 11, |a| {
        let given = |i: usize| (!a.at(i).is_null()).then(|| toml::Value::try_from(a.at(i)).unwrap());
        Ok(json!(typeset::parse_align(given(0).as_ref(), given(1).as_ref())?))
    });
}

#[test]
fn lyrics_are_refused_with_the_reason() {
    asked("wordtype.select", 10, |a| {
        let fps = a.named.get("fps").and_then(Value::as_f64).unwrap_or(30.0);
        taken(wordtype::select(a.at(0), &tables(&Value::Object(a.named.clone())), fps))
    });
    asked("wordtype.expand", 12, |a| {
        let stage = wordtype::Stage {
            fps: a.named["fps"].as_f64().unwrap(),
            frame0: a.named.get("frame0").and_then(Value::as_i64).unwrap_or(1),
            panel: a.named.get("panel").and_then(|p| serde_json::from_value(p.clone()).ok()),
            measure: None,
            ..Default::default()
        };
        taken(wordtype::expand(&tables(a.at(0)), a.at(1), &stage))
    });
}

#[test]
fn a_list_of_frames_is_those_frames() {
    let folder = std::env::temp_dir().join(format!("mk_base_asked_{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    asked("frames.parse", 9, |a| {
        let n = |k: &str, or: f64| a.named.get(k).and_then(Value::as_f64).unwrap_or(or);
        let proj = (!a.named.is_empty()).then(|| {
            let file = folder.join("mk.toml");
            let (fps, frame0, duration) = (n("fps", 30.0), n("frame0", 1.0), n("duration", 100.0));
            std::fs::write(&file, format!("[project]\nname = \"a\"\nfps = {fps}\nframe0 = {frame0}\nduration = {duration}\n")).unwrap();
            Project::load(&file).unwrap()
        });
        Ok(json!(parse_frames(a.at(0).as_str().unwrap(), proj.as_ref())?))
    });
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_colour_is_a_slot_a_hex_or_a_mix_or_refused_with_the_reason() {
    asked("shotstyle.resolve_colour", 20, |a| {
        let slots = a.at(1).as_object().unwrap().iter().filter_map(|(k, v)| Some((k.as_str(), v.as_str()?)));
        let spec = toml::Value::try_from(a.at(0)).unwrap();
        Ok(json!(resolve_colour(&spec, &palette::get(palette::DEFAULT, slots)?)?))
    });
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect()
}

fn whole(v: &Value) -> Vec<i64> {
    v.as_array().into_iter().flatten().filter_map(Value::as_i64).collect()
}

#[test]
fn words_go_round_their_ring_without_running_into_each_other() {
    asked("typering.layout_ring", 14, |a| {
        let mut given = a.at(6).as_object().unwrap().clone();
        given.retain(|_, v| !v.is_null());
        let boxes: Vec<typering::InkBox> = serde_json::from_value(a.at(0).clone())?;
        let room = typering::Room {
            panel: serde_json::from_value(a.at(2).clone())?,
            fit: a.at(3).as_f64(),
            size: a.at(4).as_f64(),
            cap: a.at(5).as_f64().unwrap(),
        };
        let o = typering::options(&tables(&given.into()))?;
        let (pads, wide) = (numbers(a.get(7, "pads")), a.get(8, "gap_scale").as_f64().unwrap_or(1.0));
        Ok(json!(typering::layout_ring(&boxes, &whole(a.at(1)), &room, &o, &pads, wide)?))
    });
}

#[test]
fn words_leave_and_share_a_tape_as_asked() {
    let n = |a: &Ask, i: usize| a.at(i).as_u64().unwrap_or(0) as usize;
    asked("tapefx.slide_side", 6, |a| Ok(json!(tapefx::slide_side(a.at(0).as_str().unwrap(), n(a, 1))?)));
    asked("tapefx.rewind_ranks", 4, |a| Ok(json!(tapefx::rewind_ranks(a.at(0).as_str().unwrap(), n(a, 1))?)));
    asked("tapefx.wrap_rows", 4, |a| {
        Ok(json!(tapefx::wrap_rows(&numbers(a.at(0)), n(a, 1), a.get(2, "gap").as_f64().unwrap_or(0.0))))
    });
    asked("wordtype.exit_tick", 5, |a| {
        let t = |i: usize| a.at(i).as_f64().unwrap();
        let run = a.get(4, "min_run").as_f64().unwrap_or(0.4);
        Ok(json!(wordtype::exit_tick(&numbers(a.at(0)), t(1), t(2), t(3), run)))
    });
    asked("typezones.plan_blocks", 4, |a| {
        let shots: Vec<(String, i64, i64)> = serde_json::from_value(a.at(2).clone())?;
        let shots: Vec<(&str, i64, i64)> = shots.iter().map(|s| (s.0.as_str(), s.1, s.2)).collect();
        let least = a.get(3, "min_run").as_i64().unwrap_or(2);
        Ok(json!(typezones::plan_blocks(&whole(a.at(0)), &whole(a.at(1)), &shots, least)))
    });
}

#[test]
fn a_display_shows_every_segment_behind_its_number() {
    asked("typeset.ghost_string", 3, |a| Ok(typeset::ghost_string(a.at(0).as_str().unwrap()).into()));
}

#[test]
fn a_model_s_bones_are_found_by_their_names() {
    asked("bonemap.build_map", 2, |a| {
        let bones = a.at(0).as_object().unwrap().iter().filter_map(|(k, v)| Some((k.as_str(), v.as_str()?)));
        Ok(bonemap::build_map(bones).into_iter().map(|(k, v)| (k, Value::from(v))).collect())
    });
}

#[test]
fn an_entry_that_extends_another_is_it_with_its_own_keys_over_it() {
    asked("screentype.resolve_entries", 9, |a| {
        let all: Vec<Table> = a.at(0).as_array().unwrap().iter().map(tables).collect();
        Ok(json!(screen::resolve_entries(&all.iter().collect::<Vec<_>>())?))
    });
    asked("screentype.per_output", 8, |a| {
        let outputs: Vec<String> = serde_json::from_value(a.at(1).clone())?;
        Ok(json!(screen::per_output(&tables(a.at(0)), &outputs)?))
    });
}

#[test]
fn screen_type_lies_in_its_band_or_is_refused_with_the_reason() {
    let words = |s: &screen::Screen| {
        json!({"anchor": s.anchor.map(|a| format!("{a:?}").to_lowercase()), "side": format!("{:?}", s.side).to_lowercase(),
            "margin": s.margin, "height": s.height, "width": s.width})
    };
    asked("screentype.screen_spec", 10, |a| Ok(screen::screen(&tables(a.at(0)))?.as_ref().map_or(Value::Null, words)));
    asked("screentype.negative_spec", 20, |a| Ok(screen::negative(&tables(a.at(0)))?.into()));
    asked("screentype.panel", 3, |a| {
        let mut given = a.at(0).clone();
        given.as_object_mut().unwrap().retain(|_, v| !v.is_null());
        let s = screen::screen(&tables(&json!({"screen": given})))?.unwrap();
        let size: [f64; 2] = serde_json::from_value(a.at(1).clone())?;
        let pair = |i: usize, name: &str| serde_json::from_value(a.get(i, name).clone()).unwrap();
        Ok(json!(screen::panel(&s, size, pair(2, "at"), pair(3, "box"))))
    });
}
