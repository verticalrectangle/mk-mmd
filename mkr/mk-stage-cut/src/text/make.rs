//! One text object: its font, its measured place on the panel, its materials, its keys, and the word the bake draws.

use super::mats;
use super::place::{Owner, Placed, place};
use super::{Desk, hexof, named, of_text, optional};
use anyhow::{Result, anyhow, bail};
use mk_base::np;
use mk_base::pyjson::{Repr, sorted};
use mk_base::table::{number, truthy};
use mk_base::text::glyphs::missing;
use mk_base::text::screen::{negative, screen};
use mk_base::text::typefx::{KEYED, Kinetic, Pivot, backing_spec, kinetic_spec, outline_spec, tape_size};
use mk_base::text::typeset::{self, Setting, parse_align, parse_format, plan_layout};
use mk_base::text::wordtype::Spec;
use mk_base::xf::Matrix4;
use mk_build::typed::face::Set;
use mk_build::typed::{Channel, Content, DRIP_SPREAD, HALO_COPIES, Moving, Strip, Word};
use mk_ctx::Ctx;
use mk_mat::type_mats::{self, Haze};
use mk_scene::part::{Part, PartMeta};
use mk_scene::{CollectionId, Data, Fragment, Interp, KeyOptions, Keys, MaterialId, MeshData, Object, ObjectId, Val};
use serde_json::{Map, Value as Json, json};
use std::sync::Arc;
use toml::{Table, Value};

const KNOWN: [&str; 39] = [
    "name", "on", "mount", "at", "facing", "up", "box", "text", "value", "font", "size", "fit", "align", "valign", "offset",
    "color", "glow", "lit", "depth", "lift", "tracking", "word_spacing", "leading", "reveal", "blink", "flicker", "fade", "ghost",
    "halo", "haze", "back", "kinetic", "lyric", "backing", "outline", "screen", "knockout", "negative", "blocks",
];
/// Bytes of a text's name: Blender's names end at 63 and the node group's has a prefix.
const MAX_NAME: usize = 50;
/// The brightness of the unlit segments as displayed, as a share of the lit ones.
const GHOST: f64 = 0.10;
/// The glow: its share of the lit emission, its reach in cap heights.
const HALO: [f64; 2] = [0.3, 0.04];
/// A highway's haze: its distance and the most it hides.
const HAZE: [f64; 2] = [450.0, 1.0];

/// A text to make: an entry's own, or one word of its lyrics or calls.
pub(crate) struct Text<'a> {
    pub name: String,
    pub entry: &'a Table,
    pub word: Option<&'a Spec>,
    /// The word is of lyrics: what it says stays here.
    pub sung: bool,
    /// The output it is built for, and whether there are others.
    pub output: Option<&'a str>,
    pub multi: bool,
}

/// Keys on a node's value, by clip second.
struct NodeKeys {
    node: &'static str,
    keys: Vec<(f64, f64)>,
    how: Interp,
}

/// The strings an entry can show and, for a number, its format, keys and interpolation.
type Shown = (Vec<String>, Option<(typeset::NumberFormat, Vec<(f64, f64)>, Interp)>);

fn number_keys(v: &Value) -> Option<Vec<(f64, f64)>> {
    let pair = |k: &Value| match k.as_array()?.as_slice() {
        [t, x] => Some((number(t, "").ok()?, number(x, "").ok()?)),
        _ => None,
    };
    let mut keys = v.as_array()?.iter().map(pair).collect::<Option<Vec<_>>>()?;
    keys.sort_by(|a, b| np::order(a.0, b.0).then(np::order(a.1, b.1)));
    Some(keys)
}

fn interp(at: &str, v: Option<&Value>, default: Interp) -> Result<Interp> {
    Ok(match v.map(Value::as_str) {
        None => default,
        Some(Some("CONSTANT")) => Interp::Constant,
        Some(Some("LINEAR")) => Interp::Linear,
        Some(Some("BEZIER")) => Interp::Bezier,
        Some(_) => bail!("{at} interp {} must be one of ['BEZIER', 'CONSTANT', 'LINEAR']", v.repr()),
    })
}

fn content(at: &str, t: &Text) -> Result<Shown> {
    if let Some(w) = t.word {
        return Ok((vec![w.text.clone()], None));
    }
    let v = match (t.entry.get("text"), t.entry.get("value")) {
        (Some(s), None) => {
            let one = |v: &Value| v.as_str().map_or_else(|| v.repr(), String::from);
            let s = match s {
                Value::Array(l) => l.iter().map(one).collect::<Vec<_>>().join("\n"),
                s => one(s),
            };
            if s.trim().is_empty() {
                bail!("{at}: the text is empty");
            }
            return Ok((vec![s], None));
        }
        (None, Some(v)) => v,
        _ => bail!("{at}: give exactly one of `text` and `value`"),
    };
    let keys = v.get("keys").and_then(number_keys).filter(|k| !k.is_empty());
    let keys = keys.ok_or_else(|| anyhow!("{at}: value needs keys = [[t, v], ...]"))?;
    let format = match v.get("format") {
        None => "{:.0f}",
        Some(f) => f.as_str().ok_or_else(|| anyhow!("{at}: value format = {}: a string", f.repr()))?,
    };
    let format = parse_format(format)?;
    let (lo, hi) = keys.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), k| (lo.min(k.1), hi.max(k.1)));
    let how = interp(&format!("{at}: value"), v.get("interp"), Interp::Bezier)?;
    Ok((typeset::candidate_strings(lo, hi, &format, 48), Some((format, keys, how))))
}

/// The unlit segments' settings and string.
fn ghost(spec: &Table, strings: &[String]) -> Result<Option<(f64, Option<String>, String)>> {
    let none = Table::new();
    let (t, strength) = match optional(spec, "ghost") {
        None => return Ok(None),
        Some(Value::Table(t)) => (t, t.get("strength").map_or(Ok(GHOST), |v| number(v, "ghost strength"))?),
        Some(Value::Boolean(_)) => (&none, GHOST),
        Some(v) => match number(v, "ghost")? {
            0.0 => return Ok(None),
            x => (&none, x),
        },
    };
    let own = t.get("text").and_then(Value::as_str).filter(|s| !s.is_empty()).map(String::from);
    let widest = strings.iter().max_by(|a, b| (a.chars().count(), *a).cmp(&(b.chars().count(), *b))).expect("a text has a string");
    let string = own.unwrap_or_else(|| typeset::ghost_string(widest));
    Ok(Some((strength, t.get("color").map(|c| c.as_str().map_or_else(|| c.repr(), String::from)), string)))
}

/// The haze of the distance over a text: as its entry says, else that of the highway it stands on.
fn haze(ctx: &Ctx, spec: &Table, owner: &Owner) -> Result<Option<Haze>> {
    let none = Table::new();
    let own = match spec.get("haze") {
        Some(Value::Boolean(false)) => return Ok(None),
        Some(Value::Table(t)) => t,
        Some(_) => &none,
        None => {
            let Owner::Set(name) = owner else { return Ok(None) };
            let set = ctx.project.entries("set").find(|s| s.get("name").and_then(Value::as_str) == Some(name));
            match set {
                Some(s) if s.get("kind").and_then(Value::as_str) == Some("highway") => s.get("haze").and_then(Value::as_table).unwrap_or(&none),
                _ => return Ok(None),
            }
        }
    };
    let n = |k: &str, d: f64| own.get(k).map_or(Ok(d), |v| number(v, format_args!("haze {k}")));
    Ok(Some(Haze {
        rgb: mk_mat::linear(&mk_mat::nightkit::haze_hex(&ctx.palette)),
        distance: n("distance", HAZE[0])?,
        cap: n("cap", HAZE[1])?,
    }))
}

/// Adds a finished material under its name.
pub(crate) fn add_material(ctx: &mut Ctx, m: &mk_mat::material::Material) -> Result<MaterialId> {
    add_record(ctx, &m.name, m.json())
}

/// Adds a material by its record.
pub(crate) fn add_record(ctx: &mut Ctx, name: &str, record: Json) -> Result<MaterialId> {
    let id = ctx.sc.new_material(name)?;
    ctx.sc.edit(id).use_nodes = true;
    ctx.sc.set_lit(id, record);
    Ok(id)
}

pub(crate) fn rgb(ctx: &Ctx, colour: &str) -> Result<[f64; 3]> {
    super::linear(&ctx.palette, colour)
}

fn said(v: Option<&Value>, default: &str) -> String {
    v.map_or_else(|| default.into(), |v| v.as_str().map_or_else(|| v.repr(), String::from))
}

/// The look a material of moving words is shared by, to five decimals.
pub(super) fn look(rgb: [f64; 3], glow: f64, lit: f64, alpha: f64, to: Option<[f64; 3]>, fog: Option<Haze>) -> String {
    let r = |v: f64| np::py_round(v, 5);
    format!("{:?}", (rgb.map(r), r(glow), r(lit), r(alpha), to.map(|t| t.map(r)), fog.map(|h| (h.distance, h.cap))))
}

/// Writes keys on the value of a node of the text's group: its action, made with the first.
fn key_group(ctx: &mut Ctx, tree: &str, action: &mut Option<mk_scene::ActionId>, node: &str, keys: &[(f64, f64)], how: Interp) -> Result<()> {
    let a = match *action {
        Some(a) => a,
        None => {
            let a = ctx.sc.make_action(&format!("{tree}_act"))?;
            ctx.sc.edit(a).id_root = "NODETREE".into();
            *action.insert(a)
        }
    };
    let c = ctx.sc.curve_in(a, &node_path(node), 0, None)?;
    let n = keys.len();
    ctx.sc.put(c, &Keys {
        frame: keys.iter().map(|k| k.0).collect(),
        value: keys.iter().map(|k| k.1).collect(),
        interp: vec![how as u8; n],
        left: vec![[0.0; 2]; n],
        right: vec![[0.0; 2]; n],
        ..Keys::default()
    })
}

fn node_path(node: &str) -> String {
    format!("nodes[\"{node}\"].outputs[0].default_value")
}

/// Keys the value of a node of a material.
fn key_material(ctx: &mut Ctx, m: MaterialId, node: &str, keys: &[(f64, f64)], how: Interp) -> Result<()> {
    let (frames, values): (Vec<f64>, Vec<f64>) = keys.iter().map(|k| (ctx.frame(k.0), k.1)).unzip();
    ctx.sc.key(Data::NodeTree(m), &node_path(node), 0, &frames, &values, KeyOptions::interp(how)).map(drop)
}

/// Frames to 1e-4, each once: a held key must sit on its frame, not 1e-13 after it.
fn on_frames(ctx: &Ctx, keys: &[(f64, f64)], scale: f64) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = keys.iter().map(|k| (np::py_round(ctx.frame(k.0), 4), k.1 * scale)).collect();
    out.sort_by(|a, b| np::order(a.0, b.0));
    // of two on one frame the later counts
    out.reverse();
    out.dedup_by_key(|k| k.0);
    out.reverse();
    out
}

/// The keyed channels of a moving text in the order they are written.
fn channels(ctx: &Ctx, k: &Kinetic, tracking: f64) -> Vec<(Channel, Vec<(f64, f64)>, Interp)> {
    let mut out: Vec<(Channel, Vec<(f64, f64)>, Interp)> = Vec::new();
    for name in KEYED {
        if let (Some(keys), Some(c)) = (k.channel(name), Channel::of(name)) {
            let scale = if c == Channel::Tracking { tracking } else { 1.0 };
            out.push((c, on_frames(ctx, keys, scale), Interp::Linear));
        }
    }
    if let Some(t) = &k.tint {
        out.push((Channel::Tint, on_frames(ctx, &t.keys, 1.0), Interp::Linear));
    }
    if let Some((on, off)) = k.show {
        let mut keys = vec![(on - 1.0 / ctx.fps, 0.0), (on, 1.0)];
        keys.extend(off.map(|off| (off, 0.0)));
        out.push((Channel::Show, on_frames(ctx, &keys, 1.0), Interp::Constant));
    }
    if let Some(d) = &k.drip {
        let end = d.t + d.life + DRIP_SPREAD + 0.1;
        let keys = [(d.t - 1.0 / ctx.fps, -1.0 / ctx.fps), (end, end - d.t)];
        out.push((Channel::Drip, on_frames(ctx, &keys, 1.0), Interp::Linear));
    }
    if let Some(o) = &k.orbit {
        out.push((Channel::Orbit, on_frames(ctx, &o.keys, 1.0), Interp::Linear));
    }
    if let Some(w) = &k.wobble {
        out.push((Channel::WobbleAmp, on_frames(ctx, &w.amp, 1.0), Interp::Linear));
        out.push((Channel::WobblePhase, on_frames(ctx, &w.phase, 1.0), Interp::Linear));
    }
    out
}

/// What a channel is while it is not keyed.
fn at_rest(k: &Kinetic, c: Channel, tracking: f64) -> f64 {
    let first = |keys: Option<&mk_base::text::Keys>| keys.and_then(|k| k.first()).map_or(0.0, |k| k.1);
    match c {
        Channel::Show => 0.0,
        Channel::Drip => -1.0,
        Channel::Tint => first(k.tint.as_ref().map(|t| &t.keys)),
        Channel::Orbit => first(k.orbit.as_ref().map(|o| &o.keys)),
        Channel::WobbleAmp => first(k.wobble.as_ref().map(|w| &w.amp)),
        Channel::WobblePhase => first(k.wobble.as_ref().map(|w| &w.phase)),
        c => {
            let name = KEYED.into_iter().find(|n| Channel::of(n) == Some(c));
            first(name.and_then(|n| k.channel(n))) * if c == Channel::Tracking { tracking } else { 1.0 }
        }
    }
}

/// Builds a text; its report.
pub(crate) fn make(ctx: &mut Ctx, desk: &mut Desk, coll: CollectionId, t: &Text) -> Result<Json> {
    make_named(ctx, desk, coll, t).map_err(|e| of_text(&t.name, e))
}

fn make_named(ctx: &mut Ctx, desk: &mut Desk, coll: CollectionId, t: &Text) -> Result<Json> {
    let (name, spec) = (&t.name, t.entry);
    let at = format!("text {}", name.repr());
    let unknown: Vec<&str> = spec.keys().map(String::as_str).filter(|k| !KNOWN.contains(k)).collect();
    if !unknown.is_empty() {
        bail!("{at}: unknown keys {} (known: {})", sorted(unknown), sorted(KNOWN));
    }
    let inverted = negative(spec)?;
    if name.len() > MAX_NAME {
        bail!(
            "{at}: the name takes {} bytes (UTF-8: a kana or kanji takes 3), over {MAX_NAME} (Blender keeps 63 of an object's \
             and its node group adds a prefix); a lyric word's is <name>_l<line>w<word>[_<shot>][@<output>], a call's \
             <name>_c<hit>[@<output>]",
            name.len()
        );
    }
    if ctx.sc.find::<Object>(name).is_some() {
        bail!("{at}: an object of that name exists already");
    }
    let mut kinetic = match t.word {
        Some(w) => {
            // its entry's emission tricks do not go with keys
            let mut probe = spec.clone();
            probe.insert("kinetic".into(), Value::Table(Table::new()));
            kinetic_spec(&probe)?;
            Some(w.kinetic.clone())
        }
        None => kinetic_spec(spec)?,
    };
    let mut backing = backing_spec(spec)?;
    let outline = outline_spec(spec)?;
    let placed = place(ctx, name, spec, t.output)?;
    let on_screen = screen(spec)?.is_some();
    if let Some(b) = backing.as_mut().filter(|_| on_screen)
        && !spec.get("backing").is_some_and(|b| b.get("glow").is_some())
    {
        // the screen layer has no lights: the paper is its own
        b.glow = 1.0;
    }
    if kinetic.is_none() && (backing.is_some() || outline.is_some()) {
        let mut probe = spec.clone();
        probe.insert("kinetic".into(), Value::Table(Table::new()));
        kinetic = kinetic_spec(&probe)?;
    }
    let (strings, value) = content(&at, t)?;
    let reveal = match (t.word.and_then(|w| w.reveal), spec.get("reveal")) {
        (Some(r), _) => Some(r),
        (None, None) => None,
        (None, Some(r)) => {
            let ends = r.get("from").zip(r.get("to"));
            let (from, to) = ends.ok_or_else(|| anyhow!("{at}: reveal needs {{from = t, to = t}} (clip seconds)"))?;
            Some([number(from, format_args!("{at}: reveal from"))?, number(to, format_args!("{at}: reveal to"))?])
        }
    };
    let n = |k: &str, d: f64| spec.get(k).map_or(Ok(d), |v| number(v, format_args!("{at}: {k}")));
    let glow = n("glow", 1.0)?;
    if ["blink", "flicker", "fade"].iter().any(|k| spec.contains_key(*k)) && glow <= 0.0 {
        bail!("{at}: blink, flicker and fade modulate the glow; set glow > 0");
    }

    // the layout: the ink of everything the text can show, and of its unlit segments, decides its size and place
    let face = desk.face(ctx, spec.get("font"))?;
    let (align, valign) = parse_align(spec.get("align"), spec.get("valign"))?;
    let tracking = n("tracking", 1.0)?;
    let cap = face.cap()?;
    let set = Set { align, tracking, words: n("word_spacing", 1.0)?, leading: n("leading", 1.5)? * cap };
    let lyric = t.word.filter(|_| t.sung).map(|w| w.lyric);
    let lacks = missing(face.cover(), &strings.concat());
    if !lacks.is_empty() {
        let what = match lyric {
            Some([line, word]) => format!("{} character(s) of the word ({line}, {word})", lacks.len()),
            None => lacks.iter().map(|c| format!("{c} (U+{:04X})", *c as u32)).collect::<Vec<_>>().join(", "),
        };
        ctx.warn(format_args!("text {name}: the font {} has no glyph for {what}; it is drawn in another face", face.name));
    }
    let ghost = ghost(spec, &strings)?;
    let shown = strings.iter().chain(ghost.iter().map(|g| &g.2)).filter_map(|s| face.ink(s, &set));
    let ink = shown.reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]);
    let Some(ink) = ink else {
        let what = lyric.map_or_else(|| strings[0].repr(), |[line, word]| format!("the word ({line}, {word})"));
        bail!("{at}: the font draws nothing for {what}");
    };
    let headroom = kinetic.as_ref().and_then(|k| k.headroom).unwrap_or(0.0);
    let wide = [ink[0] * (1.0 + headroom), ink[1], ink[2] * (1.0 + headroom), ink[3]];
    let offset = spec.get("offset").map_or(Ok([0.0; 2]), |v| mk_base::table::vector(v, format_args!("{at}: offset")))?;
    let setting = Setting {
        panel: placed.panel,
        size: spec.get("size").map(|v| number(v, format_args!("{at}: size"))).transpose()?,
        fit: spec.get("fit").map(|v| number(v, format_args!("{at}: fit"))).transpose()?,
        align,
        valign,
        offset,
        ..Setting::default()
    };
    let lay = plan_layout(wide, cap, &setting)?;
    let warning = (!lay.fits).then(|| {
        let p = placed.panel.unwrap_or_default();
        format!("ink {:.3} x {:.3} m is larger than the {:.3} x {:.3} m panel", lay.ink[0], lay.ink[1], p[0], p[1])
    });
    if let Some(w) = &warning {
        ctx.warn(format_args!("text {name}: {w}"));
    }

    // the look
    let own = said(spec.get("color"), "text");
    let colour = rgb(ctx, &own)?;
    let to = kinetic.as_ref().and_then(|k| k.tint.as_ref()).map(|t| rgb(ctx, &said(Some(&t.color), ""))).transpose()?;
    let fog = haze(ctx, spec, &placed.owner)?;
    let fade = match spec.get("fade") {
        None => None,
        Some(f) => {
            let (keys, how) = match f {
                Value::Table(t) => (t.get("keys"), t.get("interp")),
                f => (Some(f), None),
            };
            let keys = keys.and_then(number_keys).filter(|k| !k.is_empty());
            let keys = keys.ok_or_else(|| anyhow!("{at}: fade needs keys = [[t, gain], ...]"))?;
            Some((keys, interp(&format!("{at}: fade"), how, Interp::Linear)?))
        }
    };
    let gains: &[&str] = if fade.is_some() { &["Gain", "Fade"] } else { &["Gain"] };
    let lit = n("lit", 1.0)?;
    if !(0.0..=1.0).contains(&lit) {
        bail!("{at}: lit is a share of the scene's light, 0..1");
    }
    let mut materials: Vec<MaterialId> = Vec::new();
    materials.push(match &kinetic {
        Some(_) => desk.shared(ctx, colour, glow, lit, 1.0, to, fog)?,
        None => add_material(ctx, &type_mats::material(&format!("{name}_text"), colour, glow, fog, gains, lit).done())?,
    });
    if let Some((strength, own_colour, _)) = &ghost {
        let c = match own_colour {
            Some(c) => rgb(ctx, c)?,
            None => {
                let muted = ctx.palette.get("muted").ok_or_else(|| anyhow!("the palette has no slot 'muted'"))?;
                mk_base::palette::linear(&typeset::ghost_colour(&hexof(&ctx.palette, &own)?, muted, 0.5)?)?
            }
        };
        let gains: &[&str] = if fade.is_some() { &["Fade"] } else { &[] };
        let m = type_mats::additive(&format!("{name}_ghost"), c, glow * typeset::display_share(*strength)?, gains).done();
        materials.push(add_material(ctx, &m)?);
    }
    let halo = match optional(spec, "halo") {
        None => None,
        Some(h) => {
            let n = |k: &str, d: f64| h.get(k).map_or(Ok(d), |v| number(v, format_args!("{at}: halo {k}")));
            Some([n("strength", HALO[0])?, n("size", HALO[1])?])
        }
    };
    if let Some([strength, _]) = halo {
        let m = type_mats::additive(&format!("{name}_halo"), colour, glow * strength / f64::from(HALO_COPIES), gains).done();
        materials.push(add_material(ctx, &m)?);
    }

    // the word
    let mut values: Vec<(Channel, f32)> = Vec::new();
    let mut keyed: Vec<NodeKeys> = Vec::new();
    let mut n_keys = 0;
    if let Some((_, keys, how)) = &value {
        values.push((Channel::Value, keys[0].1 as f32));
        keyed.push(NodeKeys { node: "Value", keys: keys.iter().map(|k| (ctx.frame(k.0), k.1)).collect(), how: *how });
    }
    if let Some([from, to]) = reveal {
        values.push((Channel::Reveal, -1.0));
        let keys = typeset::reveal_keys(from, to, ctx.fps)?;
        keyed.push(NodeKeys { node: "Reveal", keys: keys.iter().map(|k| (ctx.frame(k.0), k.1)).collect(), how: Interp::Linear });
    }
    let moving = match &kinetic {
        None => None,
        Some(k) => {
            for (c, keys, how) in channels(ctx, k, tracking) {
                let first = np::py_round(keys[0].1, 9);
                if keys.iter().all(|k| np::py_round(k.1, 9) == first) {
                    values.push((c, keys[0].1 as f32));
                } else {
                    values.push((c, at_rest(k, c, tracking) as f32));
                    keyed.push(NodeKeys { node: c.name(), keys, how });
                }
            }
            n_keys = written(k);
            if placed.panel.is_none() && (k.channel("dxp").is_some() || k.channel("dyp").is_some()) {
                bail!("kinetic dxp / dyp are shares of the panel: give the text a surface or a `box`");
            }
            let middle = match k.pivot {
                None | Some(Pivot::Center) => 0.5 * (ink[1] + ink[3]),
                Some(Pivot::Bottom) => ink[1],
                Some(Pivot::Top) => ink[3],
            };
            if let Some(o) = &outline {
                let c = rgb(ctx, &said(Some(&o.color), ""))?;
                materials.push(desk.shared(ctx, c, 1.0, 0.0, o.alpha, None, fog)?);
            }
            let strip = match &backing {
                None => None,
                Some(b) => {
                    let wide = (ink[2] - ink[0]) * (1.0 + 0.8 * headroom);
                    let size = tape_size(b, [wide, ink[3] - ink[1]], lay.em);
                    let [c, over] = [&b.color, &b.pattern_color].map(|c| rgb(ctx, &said(Some(c), "")));
                    materials.push(add_material(ctx, &mats::tape(&format!("{name}_tape"), b, c?, over?, size))?);
                    let centre = [0.5 * (ink[0] + ink[2]) * lay.em, 0.5 * (ink[1] + ink[3]) * lay.em];
                    Some(Strip { size, centre, torn: b.torn, slant: b.slant, seed: b.seed, back: b.dz })
                }
            };
            Some(Moving {
                kinetic: k.clone(),
                pivot: [lay.tx + 0.5 * (ink[0] + ink[2]) * lay.em, lay.ty + middle * lay.em],
                panel: placed.panel.unwrap_or_default(),
                outline: outline.as_ref().map(|o| [o.width, o.dz]),
                strip,
            })
        }
    };
    let tree = format!("mk_text_{name}");
    let word = Word {
        tree: tree.clone(),
        content: value.as_ref().map_or_else(|| Content::Text(strings[0].clone()), |v| Content::Number(v.0.clone())),
        face: face.clone(),
        set,
        em: lay.em,
        at: [lay.tx, lay.ty],
        depth: n("depth", 0.0)?,
        reveal: reveal.is_some(),
        ghost: ghost.map(|g| g.2),
        halo: halo.map(|h| h[1] * lay.cap),
        moving,
        materials: materials.iter().map(|m| ctx.sc.name(*m).to_owned()).collect(),
        values,
    };

    // the object: an empty mesh whose modifier names the text's group, which holds the keys
    let ob = object(ctx, coll, t, &placed, &word, on_screen, inverted, kinetic.as_ref())?;
    let mut action = None;
    for k in &keyed {
        key_group(ctx, &tree, &mut action, k.node, &k.keys, k.how)?;
    }
    group(ctx, &tree, action)?;
    let mut gain: Option<Vec<(f64, f64)>> = None;
    let (lo, hi) = (ctx.time(ctx.start as f64), ctx.time(ctx.end as f64));
    let none = Table::new();
    let tricks: [(&str, fn(&Table, f64, f64) -> Result<Vec<(f64, f64)>>); 2] = [("blink", typeset::blink_keys), ("flicker", typeset::flicker_keys)];
    for (k, f) in tricks {
        if let Some(v) = spec.get(k) {
            let keys = f(v.as_table().unwrap_or(&none), lo, hi)?;
            gain = Some(gain.map_or_else(|| keys.clone(), |g| typeset::product_keys(&g, &keys)));
        }
    }
    if let Some(g) = &gain {
        key_material(ctx, materials[0], "Gain", g, Interp::Constant)?;
        if halo.is_some() {
            key_material(ctx, *materials.last().expect("the glow's is the last"), "Gain", g, Interp::Constant)?;
        }
    }
    if let Some((keys, how)) = &fade {
        for m in &materials {
            key_material(ctx, *m, "Fade", keys, *how)?;
        }
    }
    ctx.texts.insert(name.clone(), ob);
    ctx.typed.insert(name.clone(), Arc::new(word));

    let round = |v: f64, d: usize| np::py_round(v, d);
    let mut out: Map<String, Json> = Map::new();
    let mut put = |k: &str, v: Json| out.insert(k.into(), v);
    put("on", placed.label.into());
    put("font", face.name.as_str().into());
    put("cap_mm", round(lay.cap * 1000.0, 2).into());
    put("em_mm", round(lay.em * 1000.0, 2).into());
    put("ink_m", json!(lay.ink.map(|v| round(v, 4))));
    put("panel_m", json!(placed.panel));
    put("fits", lay.fits.into());
    put("strings_measured", strings.len().into());
    match lyric {
        None => {
            let count = |s: &String| s.chars().count();
            let longest = strings.iter().map(count).max().unwrap_or(0);
            let widest = strings.iter().find(|s| count(s) == longest).map_or(String::new(), |s| s.replace('\n', " / "));
            let long = widest.chars().count() > 40;
            put("widest", if long { widest.chars().take(37).collect::<String>() + "..." } else { widest }.into());
        }
        Some(l) => {
            // a sung word never leaves its text in a report
            put("lyric", json!(l));
            put("chars", strings[0].chars().count().into());
        }
    }
    if let Some(k) = kinetic.as_ref().filter(|k| **k != Kinetic::default()) {
        put("kinetic_keys", n_keys.into());
        if let Some((on, off)) = k.show {
            let f = |t: f64| ctx.frame(t).round_ties_even() as i64;
            put("frames", json!([f(on), off.map(f)]));
        }
    }
    if let Some(w) = warning {
        put("warning", w.into());
    }
    if !lacks.is_empty() {
        put("missing_glyphs", lacks.len().into());
    }
    if let Some((_, keys, _)) = &value {
        put("value_keys", keys.len().into());
    }
    Ok(out.into())
}

/// How many keys a moving text was given.
fn written(k: &Kinetic) -> usize {
    let plain: usize = KEYED.iter().filter_map(|n| k.channel(n)).map(Vec::len).sum();
    let show = k.show.map_or(0, |s| 2 + usize::from(s.1.is_some()));
    plain + show
        + k.tint.as_ref().map_or(0, |t| t.keys.len())
        + if k.drip.is_some() { 2 } else { 0 }
        + k.orbit.as_ref().map_or(0, |o| o.keys.len())
        + k.wobble.as_ref().map_or(0, |w| w.amp.len() + w.phase.len())
}

/// The object of a text where it goes, with what the renders read of it.
#[allow(clippy::too_many_arguments)]
fn object(
    ctx: &mut Ctx,
    coll: CollectionId,
    t: &Text,
    placed: &Placed,
    word: &Word,
    on_screen: bool,
    inverted: bool,
    kinetic: Option<&Kinetic>,
) -> Result<ObjectId> {
    let sc = &mut ctx.sc;
    let mesh = sc.make_mesh_data(&t.name, MeshData::from_edges(Vec::new(), Vec::new()), &[])?;
    let ob = sc.make_object(&t.name, Some(mesh.into()), Some(coll), None)?;
    let tree = mk_scene::IdRef { id_type: "NODETREE".into(), name: word.tree.clone(), library: None };
    sc.add_modifier(ob, "Text", "NODES", |m| m.props.0.set("node_group", Val::from(tree)))?;
    placed.hang(sc, ob, &Matrix4::from(placed.frame))?;
    let show = kinetic.and_then(|k| k.show).map(|(on, off)| {
        let f = |t: f64| ctx.project.frame(t).round_ties_even() as i64;
        [f(on), off.map_or(1_000_000, f)]
    });
    let o = ctx.sc.edit(ob);
    o.props.0.set("visible_shadow", word.depth > 0.0);
    if on_screen {
        o.hide_render = true;
        o.hide_viewport = true;
        named(o, "mk_screen", 1i64);
        if let Some(show) = show {
            named(o, "mk_show", Val::from(json!(show)));
        }
    }
    if let Some(w) = t.word.filter(|_| t.sung) {
        named(o, "mk_lyric", Val::from(json!(w.lyric)));
    }
    if let Some(output) = t.output.filter(|_| t.multi) {
        named(o, "mk_aspect", output);
    }
    if t.entry.get("knockout").is_some_and(truthy) {
        named(o, "mk_knockout", 1i64);
    }
    if inverted {
        named(o, "mk_negative", 1i64);
    }
    if let Some(shot) = t.word.and_then(|w| w.shot.as_deref()) {
        named(o, "mk_shot", shot);
    }
    Ok(ob)
}

/// The text's node group in the scene, playing `action`.
fn group(ctx: &mut Ctx, tree: &str, action: Option<mk_scene::ActionId>) -> Result<()> {
    let mut scene = Fragment { node_groups: vec![tree.into()], ..Default::default() };
    if let Some(a) = action {
        scene.anim.push(mk_scene::AnimData {
            owner: mk_scene::Owner { collection: "node_groups".into(), name: tree.into(), embedded: None },
            action: Some(ctx.sc.name(a).to_owned()),
            action_blend_type: "REPLACE".into(),
            action_extrapolation: "HOLD".into(),
            action_influence: 1.0,
            use_nla: true,
            use_tweak_mode: false,
            nla_tracks: Vec::new(),
            drivers: Vec::new(),
        });
    }
    let meta = PartMeta { kind: "node_group".into(), name: tree.into(), materials_by_name: true, ..Default::default() };
    ctx.sc.merge(Part { meta, scene, ..Default::default() }, None).map(drop)
}
