//! What a project asks of the build: every wrong table refused in the words that say what to change, every right one
//! taken. The asks are `data/asked.jsonl.gz`, one a line.

#[path = "../../mk-base/tests/asks/mod.rs"]
mod asks;

use anyhow::{Result, anyhow};
use asks::{Ask, hold};
use glam::{DMat4, DVec2, DVec3};
use mk_base::table::Table;
use mk_base::text::wordtype;
use mk_build::fingers::{self, Thumb};
use mk_build::fretting::{self, Neck, Note, Written};
use mk_build::ink::{self, Nib, Stroke};
use mk_build::moves::{self, Marks};
use mk_build::pose_math::armreach::{ELBOW_DOWN, ELBOW_STEP, Reach};
use mk_build::pose_math::keypress;
use mk_build::strum::{self, Technique};
use mk_build::{blocktype, breathe, calltype, drape, fisheye, flight, folds, lanes, legkeys, lookspan, marionette, shotspec, stepped, wear};
use mk_base::families;
use mk_build::{footplant, garment, pentrack, perform, place, ribbon, tables as keys, writing, yarn};
use serde_json::{Map, Value, json};

const ASKED: &[u8] = include_bytes!("data/asked.jsonl.gz");

fn asked(call: &str, least: usize, run: impl Fn(&Ask) -> Result<Value>) {
    hold(ASKED, call, least, run);
}

/// For an ask that is only to be taken or refused.
fn taken<T>(r: Result<T>) -> Result<Value> {
    r.map(|_| Value::Null)
}

fn table(v: &Value) -> &Map<String, Value> {
    v.as_object().unwrap()
}

fn tables(v: &Value) -> toml::Table {
    toml::Table::try_from(v).unwrap()
}

fn value(v: &Value) -> toml::Value {
    toml::Value::try_from(v).unwrap()
}

fn numbers(v: &Value) -> Vec<f64> {
    v.as_array().into_iter().flatten().map(|x| x.as_f64().unwrap()).collect()
}

fn vec3(v: &Value) -> DVec3 {
    DVec3::from_slice(&numbers(v))
}

fn neck(v: &Value) -> Neck {
    Neck::read(table(v)).unwrap()
}

fn strokes(v: &Value) -> Vec<Stroke> {
    let one = |s: &Value| Stroke { t: numbers(&s[0]), p: s[1].as_array().unwrap().iter().map(|p| DVec2::from_slice(&numbers(p))).collect() };
    v.as_array().unwrap().iter().map(one).collect()
}

#[test]
fn moves_are_taken_or_refused_with_the_reason() {
    asked("moves.compile", 25, |a| {
        let marks = Marks::read(table(a.at(1)))?;
        let (beats, downbeats) = (numbers(a.get(2, "beats")), numbers(a.get(8, "downbeats")));
        let none = Map::new();
        let props = a.get(9, "props").as_object().unwrap_or(&none);
        let stage = moves::Stage {
            marks: &marks,
            beats: &beats,
            downbeats: &downbeats,
            yaw: a.get(3, "yaw").as_f64().unwrap_or(0.0),
            clear: None,
            cloth: None,
            strip: [None; 2],
            winks: None,
            props,
        };
        let got = moves::compile(a.at(0).as_array().unwrap(), &stage)?;
        let mut hands = Map::new();
        for (side, keys) in ["L", "R"].iter().zip(&got.hands) {
            hands.insert(side.to_string(), keys.iter().map(|k| k.json()).collect());
        }
        Ok(json!({"hands": hands, "expressions": got.expressions, "body": got.body}))
    });
}

#[test]
fn a_marionette_is_taken_or_refused_with_the_reason() {
    asked("marionette.normalize", 18, |a| taken(marionette::check::normalize(&value(a.at(0)), &numbers(a.at(1)))));
}

#[test]
fn notes_find_their_frets_or_are_refused_with_the_reason() {
    asked("fretting.notes_of", 15, |a| {
        let pitch = |n: &Written| json!([n.t, n.midi]);
        fretting::notes_of(a.at(0), a.at(1).as_object()).map(|n| n.iter().map(pitch).collect())
    });
    asked("fretting.tuning_of", 4, |a| Ok(json!(fretting::tuning_of(table(a.at(0)), &neck(a.at(1)))?)));
    asked("fretting.string_point", 5, |a| {
        let p = neck(a.at(0)).string_point(a.at(1).as_i64().unwrap(), a.at(2).as_f64().unwrap())?;
        Ok(json!(p.to_array()))
    });
    asked("fretting.place", 5, |a| {
        let written = |n: &Value| Written { t: n[0].as_f64().unwrap(), midi: n[1].as_i64().unwrap(), slur: None, string: None, finger: None };
        let notes: Vec<Written> = a.at(0).as_array().unwrap().iter().map(written).collect();
        let tuning: Vec<i64> = serde_json::from_value(a.at(1).clone())?;
        let placed = fretting::place(&notes, &tuning, &numbers(a.at(2)), a.at(3).as_i64().unwrap_or(1), None)?;
        let fingers = ["index", "middle", "ring", "little"];
        let one = |n: &Note| json!({"t": n.t, "midi": n.midi, "string": n.string, "fret": n.fret, "position": n.position, "finger": n.finger.map(|f| fingers[f])});
        Ok(placed.iter().map(one).collect())
    });
    asked("fretting.line", 10, |a| {
        taken(fretting::line(a.at(0), &neck(a.at(1)), a.get(2, "hits").as_object(), a.get(3, "travel").as_f64().unwrap_or(fretting::MOVE)))
    });
}

#[test]
fn a_chord_the_hand_cannot_hold_is_refused_with_the_reason() {
    asked("fretting.shape", 10, |a| taken(fretting::shape(a.at(0), a.get(1, "strings").as_u64().unwrap_or(6) as usize)));
    asked("fretting.finger_targets", 3, |a| {
        let neck = neck(a.at(0));
        let chord = fretting::shape(a.at(1), neck.strings.len())?;
        taken(fretting::finger_targets(&neck, &chord, a.at(2).as_i64().unwrap(), fretting::PRESS))
    });
}

#[test]
fn ink_is_taken_or_refused_with_the_reason() {
    asked("ink.parse", 15, |a| taken(ink::parse(a.at(0), a.at(1).as_str().unwrap_or("ink"))));
    asked("ink.from_track", 4, |a| {
        let p = a.at(1).as_array().unwrap().iter().map(|p| DVec2::from_slice(&numbers(p))).collect::<Vec<_>>();
        let down: Vec<bool> = numbers(a.at(2)).iter().map(|d| *d != 0.0).collect();
        taken(ink::from_track(&numbers(a.at(0)), &p, &down))
    });
    asked("ink.window", 6, |a| {
        let cut = ink::window(&strokes(a.at(0)), a.at(1).as_f64(), a.at(2).as_f64())?;
        Ok(cut.iter().map(|s| json!([s.t, s.p.iter().map(|p| p.to_array()).collect::<Vec<_>>()])).collect())
    });
    asked("ink.ribbon", 2, |a| {
        let nib = Nib { width: a.get(2, "width").as_f64().unwrap_or(ink::WIDTH), ..Nib::default() };
        taken(ink::ribbon(&strokes(a.at(0)), [a.at(1)[0].as_f64().unwrap(), a.at(1)[1].as_f64().unwrap()], nib))
    });
}

#[test]
fn a_hand_s_shape_and_presses_are_taken_or_refused_with_the_reason() {
    asked("fingers.curls", 8, |a| taken(fingers::curls(a.at(0))));
    asked("fingers.thumb_mode", 3, |a| {
        Ok(fingers::thumb_mode(a.at(0)).map_or(Value::Null, |t| match t {
            Thumb::Tuck => "tuck".into(),
            other => format!("{other:?}").to_lowercase().into(),
        }))
    });
    asked("keypress.finger_keys", 5, |a| taken(keypress::finger_keys(a.at(0), a.at(1), "presses", &[None; 5])));
    asked("keypress.check_keys", 2, |a| taken(keypress::check_keys(a.at(0), a.at(1), a.at(2).as_array().unwrap(), "presses")));
}

#[test]
fn a_hit_lane_gives_its_hits_or_is_refused_with_the_reason() {
    asked("lanes.choice", 1, |a| taken(lanes::choice(&Table::new(&tables(a.at(0)), ""), a.at(1).as_str().unwrap())));
    asked("lanes.pick", 8, |a| {
        let written = |k: &str| match k { "t0" => "from".into(), "t1" => "to".into(), k => k.to_string() };
        let mut spec: Map<String, Value> = a.named.iter().map(|(k, v)| (written(k), v.clone())).collect();
        spec.insert("lane".into(), a.at(1).clone());
        Ok(json!(lanes::pick(table(a.at(0)), &lanes::choice(&Table::new(&tables(&spec.into()), ""), "text")?)?))
    });
}

#[test]
fn a_strum_is_taken_or_refused_with_the_reason() {
    asked("strum.params", 5, |a| taken(strum::params(table(a.at(0)), strum::technique(table(a.at(0)), None)?)));
    asked("strum.plan", 1, |a| {
        let (spec, notes) = (table(a.at(0)), None);
        taken(strum::plan(spec, strum::technique(spec, None)?, a.at(1), a.get(2, "duration").as_f64(), notes, a.get(4, "hand").as_object()))
    });
}

#[test]
fn blocks_and_calls_are_refused_with_the_reason() {
    let entry = |a: &Ask| tables(a.at(0));
    asked("blocktype.plan", 12, |a| {
        let n = |k: &str| a.named.get(k).and_then(Value::as_f64);
        let panel = a.named.get("panel").map(|p| [p[0].as_f64().unwrap(), p[1].as_f64().unwrap()]);
        let stage = blocktype::Stage {
            fps: n("fps").unwrap_or(30.0),
            frame0: n("frame0").unwrap_or(1.0) as i64,
            tl: a.named.get("tl"),
            panel,
            picture: n("top").zip(n("bottom")).map(|(t, b)| [t, b]),
            hits: a.named.get("hits").and_then(Value::as_object),
            screen: entry(a).get("screen").and_then(toml::Value::as_bool).unwrap_or(false),
            ..Default::default()
        };
        taken(blocktype::plan(&entry(a), &stage))
    });
    asked("calltype.expand", 2, |a| {
        let stage = wordtype::Stage {
            fps: a.named["fps"].as_f64().unwrap(),
            frame0: a.named.get("frame0").and_then(Value::as_i64).unwrap_or(1),
            panel: None,
            measure: None,
            ..Default::default()
        };
        taken(calltype::expand(&entry(a), &stage, a.named.get("hits").and_then(Value::as_object), a.named.get("end").and_then(Value::as_f64)))
    });
}

#[test]
fn a_shot_s_and_a_look_s_tables_are_taken_or_refused_with_the_reason() {
    asked("lookspan.normalize", 14, |a| {
        let spans = (!a.at(0).is_null()).then(|| value(a.at(0)));
        taken(lookspan::normalize(spans.as_ref(), a.at(1).as_f64().unwrap(), a.at(2).as_i64().unwrap(), a.at(3).as_i64().unwrap()))
    });
    asked("breathe.palettes", 12, |a| {
        let look = (!a.at(0).is_null()).then(|| tables(a.at(0)));
        taken(breathe::palettes(look.as_ref(), a.at(1).as_str().unwrap_or("[look] breathe")))
    });
    asked("fisheye.spec", 8, |a| {
        let given = (!a.at(0).is_null()).then(|| value(a.at(0)));
        taken(fisheye::spec(given.as_ref(), a.at(1).as_str().unwrap()))
    });
    asked("shotspec.check", 3, |a| {
        let outputs: Vec<&str> = a.at(1).as_array().unwrap().iter().filter_map(Value::as_str).collect();
        taken(shotspec::check(&tables(a.at(0)), &outputs))
    });
}

#[test]
fn what_flies_folds_or_is_worn_is_refused_with_the_reason() {
    asked("flight.normalize", 3, |a| taken(flight::normalize(a.at(0), a.at(1).as_u64().unwrap_or(0) as usize)));
    asked("folds.check", 2, |a| taken(folds::Fold::read(a.at(0))));
    asked("legkeys.plan", 5, |a| taken(legkeys::plan(&numbers(a.at(0)), a.at(1), a.at(2).as_str().unwrap_or("legs"))));
    asked("drape.min_rotation", 3, |a| taken(drape::min_rotation(vec3(a.at(0)), vec3(a.at(1)))));
    asked("wear.entry", 4, |a| taken(wear::entry(a.at(0).as_object(), a.at(1).as_str())));
    asked("wear.bone", 3, |a| {
        let bone = wear::bone(table(a.at(0)), a.at(1).as_object()).map_err(|e| anyhow!("{e}"))?;
        Ok(bone.into())
    });
}

#[test]
fn an_unknown_key_of_a_section_is_refused_by_name() {
    asked("tables.check_section", 25, |a| {
        let section = a.at(0).as_str().unwrap();
        let value = (!a.at(1).is_null()).then(|| toml::Value::try_from(a.at(1)).unwrap());
        let cast: Vec<&str> = a.at(2).as_array().unwrap().iter().filter_map(Value::as_str).collect();
        taken(keys::check_section(section, value.as_ref(), &cast, keys::schema(section).unwrap()))
    });
}

#[test]
fn a_ribbon_a_thread_and_marks_are_taken_or_refused_with_the_reason() {
    asked("ribbon.check", 20, |a| taken(ribbon::check(&value(a.at(0)), a.at(1).as_str())));
    asked("yarn.normalize", 9, |a| taken(yarn::normalize(&value(a.at(0)), a.at(1).as_u64().unwrap_or(0) as usize)));
    asked("writing.parse", 5, |a| taken(writing::parse(a.at(0), a.at(1).as_str().unwrap_or("strokes"))));
}

#[test]
fn a_stepped_window_is_taken_or_refused_with_the_reason() {
    asked("stepped.normalize", 12, |a| {
        let cast: Vec<String> = serde_json::from_value(a.at(1).clone())?;
        let last = a.get(4, "last_frame").as_i64();
        taken(stepped::normalize(a.at(0), &cast, a.at(2).as_f64().unwrap(), a.at(3).as_i64().unwrap(), last))
    });
}

#[test]
fn a_rhythm_is_taken_or_refused_with_the_reason() {
    asked("strum.parse_rhythm", 8, |a| taken(strum::parse_rhythm(a.at(0))));
    asked("strum.let_go", 4, |a| taken(strum::let_go(a.at(0).as_array().unwrap())));
    asked("strum.technique", 4, |a| {
        let name = strum::technique(table(a.at(0)), a.at(1).as_object())?;
        Ok(if name == Technique::Pick { "pick" } else { "fingers" }.into())
    });
    asked("strum.beat_grid", 2, |a| {
        let (t0, t1) = (a.at(2).as_f64().unwrap_or(f64::NEG_INFINITY), a.at(3).as_f64().unwrap_or(f64::INFINITY));
        let grid = strum::beat_grid(&numbers(a.at(0)), a.at(1).as_u64().unwrap() as usize, t0, t1)?;
        let (times, places): (Vec<f64>, Vec<usize>) = grid.into_iter().unzip();
        Ok(json!([times, places]))
    });
}

#[test]
fn a_wall_a_jump_and_a_worn_strap_are_refused_with_the_reason() {
    asked("place.surface_from_entry", 5, |a| {
        let rows: [[f64; 4]; 4] = serde_json::from_value(a.at(2).clone())?;
        let world = DMat4::from_cols_array_2d(&rows).transpose();
        taken(place::surface_from_entry(a.at(0).as_str().unwrap(), table(a.at(1)), &world, None))
    });
    asked("moves.join_legs", 2, |a| taken(moves::join_legs(&mut table(a.at(0)).clone(), table(a.at(1)).clone())));
    asked("wear.table", 8, |a| Ok(json!(wear::table(table(a.at(0)), a.at(1).as_object(), a.at(2).as_str().unwrap())?)));
}

fn points(v: &Value) -> Vec<DVec3> {
    v.as_array().unwrap().iter().map(vec3).collect()
}

/// As numbers in rows.
fn rows(p: &[DVec3]) -> Value {
    p.iter().map(|p| json!(p.to_array())).collect()
}

#[test]
fn a_bone_and_a_morph_belong_to_the_part_their_names_say() {
    asked("families.classify", 140, |a| Ok(families::classify(a.args.iter().filter_map(Value::as_str)).into()));
}

#[test]
fn a_fisheye_s_lens_shows_the_field_asked_for() {
    asked("fisheye.lens", 30, |a| {
        let spec = fisheye::spec(Some(&value(a.at(0))), "shot")?.unwrap();
        let size = [a.at(1)[0].as_f64().unwrap(), a.at(1)[1].as_f64().unwrap()];
        Ok(json!(spec.lens(size, a.at(2).as_f64().unwrap_or(fisheye::SENSOR))))
    });
}

#[test]
fn an_output_changes_only_what_it_names_of_a_shot() {
    asked("shotspec.merged", 10, |a| {
        let over = (!a.at(1).is_null()).then(|| tables(a.at(1)));
        Ok(json!(*shotspec::merged(&tables(a.at(0)), over.as_ref())))
    });
}

#[test]
fn a_call_and_a_held_pose_fall_on_their_frames() {
    asked("calltype.hit_times", 8, |a| Ok(json!(calltype::hit_times(&tables(a.at(0)), a.at(1).as_object())?)));
    let n = |a: &Ask, i: usize| a.at(i).as_f64().unwrap();
    asked("stepped.steps", 3, |a| Ok(json!(stepped::steps(n(a, 0) as i64, n(a, 1) as i64, n(a, 2), n(a, 3)))));
    asked("stepped.phased", 2, |a| {
        Ok(json!(stepped::phased(n(a, 0) as i64, n(a, 1) as i64, n(a, 2), n(a, 3), &numbers(a.get(4, "on")))))
    });
}

#[test]
fn an_elbow_stays_down_and_a_resting_foot_stays_put() {
    asked("armreach.elbows", 2, |a| {
        let n = |i: usize| a.at(i).as_f64().unwrap();
        let arm = Reach { shoulder: vec3(a.at(0)), wrist: vec3(a.at(1)), upper: n(2), fore: n(3) };
        Ok(rows(&arm.elbows(vec3(a.at(4)), vec3(a.at(5)), ELBOW_STEP, ELBOW_DOWN)))
    });
    let floor = |a: &Ask| a.at(1).as_f64().unwrap();
    asked("footplant.contacts", 2, |a| Ok(json!(footplant::contacts(&points(a.at(0)), floor(a), &Default::default()))));
    asked("footplant.plant", 1, |a| {
        let mut p = points(a.at(0));
        let spans = footplant::plant(&mut p, floor(a), &Default::default());
        Ok(json!([rows(&p), spans]))
    });
}

#[test]
fn the_body_s_curves_are_the_keys_eased() {
    asked("perform.aloft", 3, |a| {
        let given = |i: usize| Some(a.at(i)).filter(|v| !v.is_null());
        Ok(json!(perform::aloft(&numbers(a.at(0)), given(1), given(2))?))
    });
    asked("perform.lids_floor", 3, |a| Ok(json!(perform::lids_floor(&numbers(a.at(0)), a.at(1))?)));
    asked("perform.eased_keys", 1, |a| Ok(json!(perform::eased_keys(&numbers(a.at(0)), a.at(1))?)));
}

#[test]
fn a_writing_hand_finds_its_paper() {
    asked("pentrack.writing_spot", 2, |a| {
        Ok(json!(pentrack::writing_spot(&points(a.at(0)), a.get(1, "paper_z").as_f64()).to_array()))
    });
    asked("pentrack.posture", 3, |a| {
        let at = |name: &str| a.named.get(name).map(vec3);
        let got = pentrack::posture(a.at(0).as_object(), &points(a.at(1)), at("facing"), at("shoulder"), 4)?;
        Ok(got.into())
    });
}

#[test]
fn a_pick_meets_the_string_of_its_note() {
    asked("strum.pick_notes", 7, |a| {
        let n = |v: &Value, k: &str| v[k].as_i64().unwrap_or(0);
        let placed: Vec<Note> = a.at(0).as_array().unwrap().iter().map(|v| Note {
            t: v["t"].as_f64().unwrap(),
            midi: n(v, "midi"),
            string: n(v, "string"),
            fret: n(v, "fret"),
            position: n(v, "position"),
            finger: None,
            slur: None,
            group: None,
            held: None,
        }).collect();
        let notes = strum::pick_notes(&placed, &neck(a.at(1)), table(a.at(2)))?;
        Ok(notes.iter().map(|p| json!([p.t, p.c, p.w, p.string])).collect())
    });
    asked("strum.nearest_beat", 4, |a| Ok(json!(strum::nearest_beat(a.at(0).as_f64().unwrap(), &numbers(a.at(1)))?)));
}

#[test]
fn cloth_too_fine_to_simulate_is_joined_where_it_is_short() {
    asked("garment.collapse", 2, |a| {
        let tris: Vec<[u32; 3]> = serde_json::from_value(a.at(1).clone())?;
        let tris: Vec<_> = tris.iter().map(|t| t.map(|i| i as _)).collect();
        let (to, p, t) = garment::collapse(&points(a.at(0)), &tris, a.at(2).as_f64().unwrap());
        Ok(json!([to, rows(&p), t]))
    });
}
