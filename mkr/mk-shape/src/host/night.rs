//! What the night's, the road's and the sky's library files call beside the common words: materials that take a table of
//! options or give several, a renderer setting.

use glam::{DVec2, DVec3};
use mk_base::table::Table;
use mk_geo::Mesh;
use mk_kit::nightkit::{Lamp, Painted, Seen, make_light, to_object};
use mk_mat::nightkit;
use mk_mat::props::butterflies::{self, Hinge, Swarm};
use mk_mat::props::{golden_spike, idol_stage as idol, rail_track, sky_events, space};
use mk_mat::sets::{highway as hw, night_sky, skyline};
use mk_scene::{AttributeData, Data};

use super::makers::cols;
use super::scene::{cafe_of, dict, material, material_of, object, object_of, table};
use super::{Shape, plain};
use crate::lang::{Array, Call, Res, Value, value_error};

/// An option of a table: `o["rough"]`.
fn part(o: &Value, name: &str) -> Res<Value> {
    match o {
        Value::Dict(d) | Value::Record(d) => d.get().named(name).cloned(),
        _ => None,
    }.ok_or_else(|| value_error(format!("the options have no {name}")))
}
fn number(o: &Value, name: &str) -> Res<f64> {
    part(o, name)?.need_number(name)
}

fn floor(o: &Value, light: [f64; 3], dark: [f64; 3], offset: [f64; 2], levels: &Value) -> Res<space::Floor> {
    let level = |name: &str| -> Res<Option<f64>> {
        if number(o, name)? > 0.0 { number(levels, name).map(Some) } else { Ok(None) }
    };
    let kind = part(o, "kind")?;
    let kind = match kind.need_str("kind")? {
        "chess" => space::Kind::Chess,
        "grid" => space::Kind::Grid { line: number(o, "line")?, glow: number(o, "glow")? },
        "asphalt" => space::Kind::Asphalt(space::Asphalt {
            offset, cracks: level("cracks")?, puddles: level("puddles")?, puddle_size: number(o, "puddle_size")?, wet: number(o, "wet")?,
        }),
        _ => space::Kind::Mirror,
    };
    Ok(space::Floor {
        kind, light, dark, cell: number(o, "cell")?, rough: number(o, "rough")?, metal: number(o, "metal")?, fade: part(o, "fade")?.point("fade")?,
        clear: part(o, "fade_to")?.str() == Some("clear"),
    })
}

/// The chase of an LED face: {pattern, pitch, wave} and what its pattern reads.
fn led_face(f: &Value) -> Res<idol::Face> {
    let table = || -> Res<Vec<(f32, f32)>> {
        let [x, y] = &part(f, "table")?.items()?[..] else { return Err(value_error("table: places and their values")) };
        Ok(Array::of(x)?.to_floats().into_iter().zip(Array::of(y)?.to_floats()).map(|(x, y)| (x as f32, y as f32)).collect())
    };
    let round = || -> Res<idol::Round> {
        Ok(idol::Round { middle: [number(f, "cx")?, number(f, "cz")?], reach: number(f, "rmax")?, table: table()? })
    };
    let pattern = part(f, "pattern")?;
    let pattern = match pattern.need_str("pattern")? {
        "pixels" => idol::Pattern::Pixels { z: number(f, "cz")? },
        "sweep" => idol::Pattern::Sweep,
        "blink" => idol::Pattern::Blink,
        "rise" => idol::Pattern::Rise { n: number(f, "n")?, z0: number(f, "z0")?, z1: number(f, "z1")?, table: table()? },
        "ring" => idol::Pattern::Ring { n: number(f, "n")?, round: round()? },
        "spin" => idol::Pattern::Spin { arms: number(f, "arms")?, round: round()? },
        p => return Err(value_error(format!("pattern is pixels, sweep, blink, rise, ring or spin, not {p}"))),
    };
    Ok(idol::Face { pitch: number(f, "pitch")?, wave: number(f, "wave")?, pattern })
}

fn highway(p: &Value) -> Res<hw::Paints> {
    let colour = |name: &str| part(p, name)?.point::<3>(name);
    let [lens, halo, haze, core, soft] = part(p, "lamp")?.point("lamp")?;
    Ok(hw::Paints {
        name: part(p, "name")?.need_str("name")?.to_owned(), colours: cols(&part(p, "colours")?, "colours")?, haze_rgb: colour("haze_rgb")?,
        tunnel_rgb: colour("tunnel_rgb")?, haze_distance: number(p, "haze_distance")?, haze_cap: number(p, "haze_cap")?, floor: number(p, "floor")?,
        gloss: number(p, "gloss")?, wet: number(p, "wet")?, lamp: hw::Glows { lens, halo, haze, core, soft },
        tunnel_light: number(p, "tunnel_light")?, tunnel_floor: number(p, "tunnel_floor")?,
    })
}

fn painted(a: &Value) -> Res<Painted> {
    let array = |name: &str| Array::of(&part(a, name)?);
    let faces = |name: &str| -> Res<Vec<u32>> { Ok(array(name)?.to_ints().into_iter().map(|i| i as u32).collect()) };
    let places = |name: &str| -> Res<Vec<u16>> { Ok(array(name)?.to_ints().into_iter().map(|i| i as u16).collect()) };
    let mesh = Mesh {
        v: array("V")?.to_floats().as_chunks().0.iter().copied().map(DVec3::from_array).collect(),
        q: faces("Q")?.as_chunks().0.to_vec(),
        t: faces("T")?.as_chunks().0.to_vec(),
        qm: places("QM")?,
        tm: places("TM")?,
        uv: Some(array("UV")?.to_floats().as_chunks().0.iter().copied().map(DVec2::from_array).collect()),
        creases: Vec::new(),
    };
    let mut smooth = array("QS")?.to_bools();
    smooth.extend(array("TS")?.to_bools());
    let paint = match part(a, "attrs")? {
        Value::Dict(d) => d.get().iter().map(|(name, v)| {
            let v = Array::of(v)?;
            let x: Vec<f32> = v.to_floats().into_iter().map(|x| x as f32).collect();
            let data = match v.shape() {
                [_] => AttributeData::Float(x),
                [_, 3] => AttributeData::Color(x.as_chunks::<3>().0.iter().map(|c| [c[0], c[1], c[2], 1.0]).collect()),
                [_, 4] => AttributeData::Color(x.as_chunks().0.to_vec()),
                s => return Err(value_error(format!("attrs: a number or a colour of 3 or 4 a vertex, not {s:?}"))),
            };
            Ok((name.need_str("attrs")?.to_owned(), data))
        }).collect::<Res<_>>()?,
        v => return Err(value_error(format!("attrs: values by name are needed, not {}", v.said()))),
    };
    Ok(Painted { mesh, smooth, paint })
}

/// How far each point of an `n` by `n` grid is from a drawn line, and the line's own value there: `lines` (start, end,
/// value at each) in their order, the first nearest one's; `(band, -1)` farther than `band`. The grid's points are the
/// middles of squares `px` wide from `at` on, rows along y.
fn line_field(lines: &[([f64; 2], [f64; 2], [f64; 2])], at: [f64; 2], px: f64, n: usize, band: f64) -> (Vec<f64>, Vec<f64>) {
    use rayon::prelude::*;
    let (mut far, mut value) = (vec![band; n * n], vec![-1.0; n * n]);
    let column = |x: f64| ((x - at[0]) / px).clamp(0.0, n as f64) as usize;
    far.par_chunks_mut(n.max(1)).zip(value.par_chunks_mut(n.max(1))).enumerate().for_each(|(i, (far, value))| {
        let y = at[1] + (i as f64 + 0.5) * px;
        for (a, b, v) in lines {
            if y < a[1].min(b[1]) - band || y > a[1].max(b[1]) + band {
                continue;
            }
            let ab = [b[0] - a[0], b[1] - a[1]];
            let long = (ab[0] * ab[0] + ab[1] * ab[1]).max(1e-18);
            let (from, to) = (column(a[0].min(b[0]) - band - px), column(a[0].max(b[0]) + band + px));
            for j in from..to {
                let x = at[0] + (j as f64 + 0.5) * px;
                let t = (((x - a[0]) * ab[0] + (y - a[1]) * ab[1]) / long).clamp(0.0, 1.0);
                let d = (x - a[0] - t * ab[0]).hypot(y - a[1] - t * ab[1]);
                if d < far[j] {
                    (far[j], value[j]) = (d, v[0] + t * (v[1] - v[0]));
                }
            }
        }
    });
    (far, value)
}

impl Shape {
    /// `None`: it is none of these.
    pub(super) fn night(&mut self, name: &str, call: &Call) -> Res<Option<Value>> {
        let m = match name {
            // (name, rgb, rough, metal, glow, coat, spec): `coat` its weight and roughness
            "space.flat" => {
                call.only(&["name", "rgb", "rough", "metal", "glow", "coat", "spec"])?;
                let number = |i: usize, name: &str, or: f64| call.get(i, name).map_or(Ok(or), |v| v.need_number(name));
                let coat = call.get(5, "coat").map_or(Ok([0.0; 2]), |c| c.point("coat"))?;
                let spec = call.get(6, "spec").map(|s| s.need_number("spec")).transpose()?;
                space::flat(
                    call.need(0, "name")?.need_str("name")?, call.need(1, "rgb")?.point("rgb")?, number(2, "rough", 1.0)?, number(3, "metal", 0.0)?,
                    number(4, "glow", 0.0)?, coat, spec,
                )
            }
            // (name, o, light, dark, offset, levels): `offset` where the seed moves the noises, `levels` those of `cracks` and `puddles`
            "space.floor_material" => {
                call.only(&["name", "o", "light", "dark", "offset", "levels"])?;
                let [light, dark] = [call.need(2, "light")?.point("light")?, call.need(3, "dark")?.point("dark")?];
                let o = floor(call.need(1, "o")?, light, dark, call.need(4, "offset")?.point("offset")?, call.need(5, "levels")?)?;
                space::floor_material(call.need(0, "name")?.need_str("name")?, &o)
            }
            "space.disc_material" => {
                call.only(&["name", "o", "hot", "color"])?;
                let o = call.need(1, "o")?;
                let c = self.live()?.clock;
                let clock = format!("(frame - {}) / {}", mk_base::pyjson::g(c.zero()), mk_base::pyjson::g(c.rate()));
                space::disc_material(call.need(0, "name")?.need_str("name")?, &space::Disc {
                    hot: call.need(2, "hot")?.point("hot")?, color: call.need(3, "color")?.point("color")?, inner: number(o, "inner")?, outer: number(o, "outer")?,
                    spin: number(o, "spin")?, kepler: number(o, "kepler")?, streaks: number(o, "streaks")?, rings: number(o, "rings")?, glow: number(o, "glow")?, clock,
                    now: (f64::from(c.frame) - c.zero()) / c.rate(),
                })
            }
            "golden_spike.gold_mat" => {
                call.only(&["name", "metal", "engraving", "band", "perimeter"])?;
                let [b0, b1] = call.need(3, "band")?.point("band")?;
                golden_spike::gold_mat(
                    call.need(0, "name")?.need_str("name")?, call.need(1, "metal")?.point("metal")?, call.need(2, "engraving")?.point("engraving")?, (b0, b1),
                    call.need(4, "perimeter")?.need_number("perimeter")?,
                )
            }
            // (K, base, colours, face, level, glow): a dot matrix lit by a chase; `colours`: ground, dim and lit, `face` {pattern,
            // pitch, wave, ...}, `level` the root's property that dims it; the root has `chase`, the cycles gone by
            "idol_stage.led_material" => {
                call.only(&["K", "base", "colours", "face", "level", "glow"])?;
                let (cafe, base, level) = (cafe_of(call.need(0, "K")?, "K")?, call.need(1, "base")?.need_str("base")?, call.need(4, "level")?.need_str("level")?);
                let specs = call.need(2, "colours")?.items()?;
                let [ground, alt, lit] = &specs[..] else { return Err(value_error("colours: ground, dim and lit")) };
                let colour = |c: &Value| -> Res<[f64; 4]> { plain(mk_kit::showkit::rgba(&super::scene::toml_of(c, "colours")?, &cafe.table(), &format!("idol_stage: {base}"))) };
                let colours = idol::Colours { ground: colour(ground)?, alt: colour(alt)?, lit: colour(lit)? };
                let k = self.live()?;
                let root = k.root;
                plain(k.sc.update())?;                         // its chase may be keyed
                let mut now = |name: &str| plain(k.sc.value(root, &format!("[\"{name}\"]"), 0));
                let now = [now("chase")?, now(level)?];
                idol::led_material(&cafe.kit, base, &colours, &led_face(call.need(3, "face")?)?, level, call.need(5, "glow")?.need_number("glow")?, now)
            }
            // (name, rgb, strength, gradient, keys, expression): its strength keyed ([frame, value] each), or driven
            "sky_events.emitter" => {
                call.only(&["name", "rgb", "strength", "gradient", "now", "expression"])?;
                let gradient = call.get(3, "gradient").filter(|g| !g.is_none()).map(|g| g.need_number("gradient")).transpose()?;
                let (m, path) = sky_events::emitter(
                    call.need(0, "name")?.need_str("name")?, call.need(1, "rgb")?.point("rgb")?, call.need(2, "strength")?.need_number("strength")?, gradient,
                );
                // what a tail's strength stands at, when that is keyed
                if let Some(now) = call.get(4, "now") {
                    m.get("Math.001").set(1, now.need_number("now")?);
                }
                let k = self.live()?;
                let m = k.material(m);
                if let Some(e) = call.get(5, "expression") {
                    plain(k.sc.drive(Data::NodeTree(m), &path, 0, "SCRIPTED", e.need_str("expression")?, &[]))?;
                }
                return Ok(Some(material(m)));
            }
            // every material of a highway by its part's name; `paints` {name, colours, haze_rgb, tunnel_rgb, haze_distance, haze_cap,
            // floor, gloss, wet, lamp [lens, halo, haze, core, soft], tunnel_light, tunnel_floor} is what all of them share
            "highway.materials" => {
                call.only(&["paints"])?;
                let all = highway(call.need(0, "paints")?)?.all();
                let k = self.live()?;
                return Ok(Some(dict(all.into_iter().map(|(n, m)| (n.to_owned(), material(k.material(m)))).collect::<Vec<_>>())));
            }
            "highway.sign" | "highway.billboard" => {
                call.only(&["paints", "w", "h"])?;
                let (p, w, h) = (highway(call.need(0, "paints")?)?, call.need(1, "w")?.need_number("w")?, call.need(2, "h")?.need_number("h")?);
                if name == "highway.sign" { p.sign(w, h) } else { p.billboard(w, h) }
            }
            "highway.emit" => {
                call.only(&["paints", "key", "slot", "strength"])?;
                let strength = call.need(3, "strength")?.need_number("strength")?;
                highway(call.need(0, "paints")?)?.emit(call.need(1, "key")?.need_str("key")?, call.need(2, "slot")?.need_str("slot")?, strength)
            }
            "highway.blinking" => {
                call.only(&["name", "strength", "phase"])?;
                let k = self.live()?;
                let (strength, phase) = (call.need(1, "strength")?.need_number("strength")?, call.need(2, "phase")?.need_number("phase")?);
                hw::blinking(call.need(0, "name")?.need_str("name")?, &k.palette, strength, phase, k.clock.rate(), k.clock.frame.into())
            }
            "rail_track.materials" => {
                call.only(&["K", "col"])?;
                let all = rail_track::materials(&cafe_of(call.need(0, "K")?, "K")?.kit, &cols::<4>(call.need(1, "col")?, "col")?);
                let k = self.live()?;
                return Ok(Some(dict(all.into_iter().map(|(n, m)| (n.to_owned(), material(k.material(m)))).collect::<Vec<_>>())));
            }
            // the palette is the project's; `fog`: (distance, cap)
            "skyline.facade_material" => {
                call.only(&["name", "slots", "haze_rgb", "fog"])?;
                let slots = call.need(1, "slots")?.items()?;
                let slots = slots.iter().map(|s| s.need_str("slots")).collect::<Res<Vec<_>>>()?;
                let fog = call.get(3, "fog").filter(|f| !f.is_none()).map(|f| f.point::<2>("fog")).transpose()?;
                let haze = call.need(2, "haze_rgb")?.point("haze_rgb")?;
                skyline::facade_material(call.need(0, "name")?.need_str("name")?, &self.live()?.palette, &slots, haze, fog.map(|[d, cap]| (d, cap)))
            }
            "skyline.glow_material" => {
                call.only(&["name", "strength", "top"])?;
                let (strength, top) = (call.need(1, "strength")?.need_number("strength")?, call.need(2, "top")?.need_number("top")?);
                skyline::glow_material(call.need(0, "name")?.need_str("name")?, &self.live()?.palette, strength, top)
            }
            "skyline.land_material" => {
                call.only(&["name", "haze_rgb", "haze_dist", "cap"])?;
                let haze = call.need(1, "haze_rgb")?.point("haze_rgb")?;
                let far = call.need(2, "haze_dist")?;
                let far = if far.is_none() { None } else { Some(far.need_number("haze_dist")?) };
                skyline::land_material(call.need(0, "name")?.need_str("name")?, &self.live()?.palette, haze, far, call.need(3, "cap")?.need_number("cap")?)
            }
            _ => return self.house(name, call),
        };
        Ok(Some(material(self.live()?.material(m))))
    }

    pub(super) fn night_word(&mut self, name: &str, call: &Call) -> Res<Option<Value>> {
        Ok(Some(match name {
            // `#hex` -> red, green, blue as a screen has them, 0 to 1
            "srgb" => {
                call.only(&["hexstr"])?;
                let c = plain(mk_base::palette::srgb(call.need(0, "hexstr")?.need_str("hexstr")?))?;
                Value::tuple(c.map(Value::from).to_vec())
            }
            // (name, center, radius, depth, parent, rot in degrees, mat, collider, segments): closed, along its Z
            "cylinder" => {
                call.only(&["name", "center", "radius", "depth", "parent", "rot", "mat", "collider", "segments"])?;
                let of = |i: usize, name: &str| call.get(i, name).filter(|v| !v.is_none());
                let mat = of(6, "mat").map(|m| material_of(m, "mat")).transpose()?;
                let (collider, segments) = (of(7, "collider").map_or(Ok(false), Value::truthy)?, of(8, "segments").map_or(Ok(32), |v| v.need_whole("segments"))?);
                let parent = of(4, "parent").map(|p| object_of(p, "parent")).transpose()?;
                let (name, centre, rot) = (call.need(0, "name")?.need_str("name")?, call.need(1, "center")?.point("center")?, of(5, "rot").map_or(Ok([0.0; 3]), |r| r.point("rot"))?);
                let (radius, depth) = (call.need(2, "radius")?.need_number("radius")?, call.need(3, "depth")?.need_number("depth")?);
                let k = self.live()?;
                k.purge(name);
                let o = k.cylinder(name, centre, radius, depth, parent, rot, mat, segments.max(3) as usize);
                if collider {
                    k.as_collider(o);
                }
                object(o)
            }
            // (starts, ends, values, at, px, n, band): on an n by n grid of squares `px` wide from the corner `at`, how far it is to the
            // nearest of these lines and the line's value there ((start, end) each, between them evenly); (band, -1) farther off
            "line_field" => {
                call.only(&["starts", "ends", "values", "at", "px", "n", "band"])?;
                let rows = |i: usize, name: &str| call.need(i, name)?.rows::<2>(name);
                let (a, b, v) = (rows(0, "starts")?, rows(1, "ends")?, rows(2, "values")?);
                if a.len() != b.len() || a.len() != v.len() {
                    return Err(value_error(format!("{} starts, {} ends, {} values", a.len(), b.len(), v.len())));
                }
                let lines: Vec<_> = a.into_iter().zip(b).zip(v).map(|((a, b), v)| (a, b, v)).collect();
                let n = call.need(5, "n")?.need_whole("n")?.max(0) as usize;
                let number = |i: usize, name: &str| call.need(i, name)?.need_number(name);
                let (d, s) = line_field(&lines, call.need(3, "at")?.point("at")?, number(4, "px")?, n, number(6, "band")?);
                Value::tuple(vec![Array::floats(d, &[n, n]).value(), Array::floats(s, &[n, n]).value()])
            }
            // two `#hex` as a screen mixes them, `t` of the second -> `#hex`
            "mix_hex" => {
                call.only(&["a", "b", "t"])?;
                let (a, b) = (call.need(0, "a")?.need_str("a")?, call.need(1, "b")?.need_str("b")?);
                plain(mk_base::palette::mix(a, b, call.need(2, "t")?.need_number("t")?))?.into()
            }
            // (name, colour, strength): light of one colour
            "emission_material" => {
                call.only(&["name", "colour", "strength"])?;
                let m = nightkit::new_material(call.need(0, "name")?.need_str("name")?, false);
                m.output(m.emission(call.need(1, "colour")?.point::<3>("colour")?, call.need(2, "strength")?.need_number("strength")?));
                material(self.live()?.material(m))
            }
            // (name, colour, strength, power=2.0): a halo, dying toward its rim
            "glow_material" => {
                call.only(&["name", "colour", "strength", "power"])?;
                let power = call.get(3, "power").map_or(Ok(2.0), |v| v.need_number("power"))?;
                let colour = call.need(1, "colour")?.point("colour")?;
                let m = nightkit::glow_material(call.need(0, "name")?.need_str("name")?, colour, call.need(2, "strength")?.need_number("strength")?, power);
                material(self.live()?.material(m))
            }
            // (arrays, name, parent, materials, shadow, glossy, camera): a mesh with values painted on its vertices; `arrays`:
            // V, UV, Q, T, QM, TM (a face's place in `materials`), QS, TS (shaded smooth), attrs {name: a number or a colour each}
            "to_object" => {
                call.only(&["arrays", "name", "parent", "materials", "shadow", "glossy", "camera"])?;
                let mesh = painted(call.need(0, "arrays")?)?;
                let mats = call.need(3, "materials")?.items()?.iter().map(|m| material_of(m, "materials")).collect::<Res<Vec<_>>>()?;
                let seen = |i: usize, name: &str| call.get(i, name).map_or(Ok(true), Value::truthy);
                let seen = Seen { shadow: seen(4, "shadow")?, glossy: seen(5, "glossy")?, camera: seen(6, "camera")? };
                let parent = object_of(call.need(2, "parent")?, "parent")?;
                object(to_object(self.live()?, &mesh, call.need(1, "name")?.need_str("name")?, parent, &mats, seen))
            }
            // (name, parent, kind, loc, power, colour, direction, radius, shadow, reach, spot_deg, blend, size, specular)
            "make_light" => {
                const NAMES: &[&str] =
                    &["name", "parent", "kind", "loc", "power", "colour", "direction", "radius", "shadow", "reach", "spot_deg", "blend", "size", "specular"];
                call.only(NAMES)?;
                let of = |i: usize| call.get(i, NAMES[i]).filter(|v| !v.is_none());
                let number = |i: usize, or: f64| of(i).map_or(Ok(or), |v| v.need_number(NAMES[i]));
                let plainly = Lamp::default();
                let lamp = Lamp {
                    direction: of(6).map(|v| v.point("direction")).transpose()?,
                    radius: number(7, plainly.radius)?,
                    shadow: of(8).map_or(Ok(false), Value::truthy)?,
                    reach: of(9).map(|v| v.need_number("reach")).transpose()?,
                    spot_deg: number(10, plainly.spot_deg)?,
                    blend: number(11, plainly.blend)?,
                    size: of(12).map_or(Ok(plainly.size), |v| v.point("size"))?,
                    specular: number(13, plainly.specular)?,
                };
                let parent = object_of(call.need(1, "parent")?, "parent")?;
                let (kind, name) = (call.need(2, "kind")?.need_str("kind")?, call.need(0, "name")?.need_str("name")?);
                let (loc, power, colour) = (call.need(3, "loc")?.point("loc")?, call.need(4, "power")?.need_number("power")?, call.need(5, "colour")?.point("colour")?);
                object(make_light(self.live()?, name, parent, kind, loc, power, colour, lamp))
            }
            // (options): the world becomes a night sky; {moon: {dir, size, light, shadow, tint}, glow: {az, height}} as they
            // came out of the options, None for what is off
            "night_world" => {
                call.only(&["options"])?;
                let t = table(call.get(0, "options"))?;
                let k = self.live()?;
                let c = plain(night_sky::parse(&Table::new(&t, "night_sky"), &k.palette))?;
                let w = night_sky::build(&k.name, &c, &k.palette, k.clock.rate());
                // the moon's disc must not turn into a second sun on top of its light
                w.setting("sun_threshold", 0.0);
                if let Some(e) = &c.eevee {
                    w.setting("probe_resolution", e.probe.to_string());
                    plain(k.render_setting("eevee.use_raytracing", e.raytracing))?;
                    plain(k.render_setting("eevee.ray_tracing_method", "SCREEN"))?;
                    plain(k.render_setting("eevee.ray_tracing_options.resolution_scale", e.trace_scale.to_string()))?;
                    plain(k.render_setting("eevee.ray_tracing_options.screen_trace_quality", e.quality))?;
                }
                k.world_of(w, &[]);
                let moon = match &c.moon {
                    None => Value::None,
                    Some(m) => {
                        let tint = nightkit::rgb(&k.palette, &plain(night_sky::toward(&k.palette, &m.color, "iris", 0.35))?, 1.0);
                        dict([
                            ("dir".to_owned(), Array::floats(m.dir.to_array().to_vec(), &[3]).value()), ("size".to_owned(), m.size.into()),
                            ("light".to_owned(), m.light.into()), ("shadow".to_owned(), m.shadow.into()),
                            ("tint".to_owned(), Value::tuple(tint.map(Value::from).to_vec())),
                        ])
                    }
                };
                let glow = c.glow.as_ref().map_or(Value::None, |g| dict([("az".to_owned(), g.az.into()), ("height".to_owned(), g.height.into())]));
                dict([("moon".to_owned(), moon), ("glow".to_owned(), glow)])
            }
            // (options): a photo becomes the world -> the unit vector to its middle
            "photo_world" => {
                call.only(&["options"])?;
                let t = table(call.get(0, "options"))?;
                let toward = plain(mk_kit::photoworld::hang(self.live()?, &Table::new(&t, "photo_world")))?;
                Array::floats(toward.to_array().to_vec(), &[3]).value()
            }
            // (o, layout, sources, values): the points of `o` become a swarm of butterflies: `layout` {hc, hs, orbit_at, bank_c, bank_s,
            // hinge [x, z]}; `sources` the body's, left wings' and right wings' objects, one of each a point's `pick`; `values` what the
            // modifier's inputs hold at first (they follow the root's properties of their names, `t` the clip's seconds)
            "swarm" => {
                call.only(&["o", "layout", "sources", "values"])?;
                let (o, l, values) = (object_of(call.need(0, "o")?, "o")?, call.need(1, "layout")?, call.need(3, "values")?);
                let swarm = Swarm {
                    heading: [number(l, "hc")?, number(l, "hs")?], orbit_at: part(l, "orbit_at")?.point("orbit_at")?, bank: [number(l, "bank_c")?, number(l, "bank_s")?],
                };
                let [x, z] = part(l, "hinge")?.point("hinge")?;
                let k = self.live()?;
                let sources = call.need(2, "sources")?.items()?.iter().map(|part| {
                    part.items()?.iter().map(|o| Ok(k.name_of(object_of(o, "sources")?).to_owned())).collect()
                }).collect::<Res<Vec<Vec<String>>>>()?;
                let [body, left, right] = &sources[..] else { return Err(value_error("sources: the bodies, the left wings, the right wings")) };
                let name = k.name_of(o).to_owned();
                k.group(&butterflies::swarm_tree(&name, &swarm, &Hinge { x, z }, [body, left, right]));
                let values = butterflies::INPUTS.iter().map(|n| number(values, n)).collect::<Res<Vec<_>>>()?;
                let inputs = || butterflies::INPUTS.iter().enumerate().map(|(i, n)| (*n, format!("Socket_{}", i + 2)));
                let modifier = k.modifier(o, "Swarm", "NODES", |m| {
                    m.props.0.set("node_group", mk_scene::Val::from(mk_scene::IdRef { id_type: "NODETREE".into(), name, library: None }));
                    for ((_, id), v) in inputs().zip(values) {
                        m.custom.0.set(&id, v);
                        m.custom_defaults.0.set(&id, 0.0);
                        m.custom_ranges.insert(id.as_str().into(), [-f64::from(f32::MAX), f64::from(f32::MAX)]);
                        for (what, v) in [("use_attribute", mk_scene::Val::from(false)), ("attribute_name", mk_scene::Val::from(""))] {
                            m.custom.0.set(&format!("{id}_{what}"), v.clone());
                            m.custom_defaults.0.set(&format!("{id}_{what}"), v);
                        }
                    }
                });
                let (c, root) = (k.clock, k.root);
                let float = mk_base::pyjson::float;
                for (n, id) in inputs() {
                    let path = format!("modifiers[\"{modifier}\"][\"{id}\"]");
                    if n == "t" {
                        k.drive(o, &path, 0, &format!("(frame - {}) / {}", float(c.zero()), float(c.rate())), &[]);
                    } else {
                        k.drive(o, &path, 0, n, &[(n, root.into(), &format!("[\"{n}\"]"))]);
                    }
                }
                Value::None
            }
            "probe" => self.probe(call)?,
            // a setting of the renderer the scene gets: ("eevee.use_raytracing", True)
            "render_setting" => {
                call.only(&["path", "value"])?;
                let (path, v) = (call.need(0, "path")?.need_str("path")?, call.need(1, "value")?);
                let k = self.live()?;
                plain(match v {
                    Value::Bool(b) => k.render_setting(path, *b),
                    Value::Int(i) => k.render_setting(path, *i),
                    v => match v.str() {
                        Some(s) => k.render_setting(path, s),
                        None => k.render_setting(path, v.need_number("value")?),
                    },
                })?;
                Value::None
            }
            _ => return self.house_word(name, call),
        }))
    }
}
