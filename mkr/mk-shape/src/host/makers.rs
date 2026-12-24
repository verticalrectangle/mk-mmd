//! `kit.materials.burst.glass(name, rgb, glow)`: the materials of `mk-mat` by the names of the Python's makers, for the
//! library's converted files. They are the originals' graphs, node for node; a file of one's own paints with `paint`.
//!
//! The table says of each maker what its arguments are: `text`, `num`, `flag`, `c3` and `c4` (a colour), `cols3` and `cols4`
//! (colours by name), `rows2` to `rows4`, `o3` to `o5` (may be `None`), `kit` (a `kit.Kit(slots)`), `room` (a
//! `kit.params(...)`).

use std::collections::{HashMap, HashSet};
use std::sync::{LazyLock, Mutex};

use mk_mat::kit::{Cols, Kit as Colours};
use mk_kit::Mat;
use mk_mat::{props, sets};

use super::Shape;
use super::scene::{cafe_of, material, pal_of};
use crate::lang::{Call, Res, Value, Vm, error, type_error};

/// A colour's name that lives as long as the program: the makers' tables are made of constants. A file has a few dozen.
pub(super) fn lasting(name: &str) -> &'static str {
    static NAMES: LazyLock<Mutex<HashSet<&'static str>>> = LazyLock::new(Mutex::default);
    let mut all = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    all.get(name).copied().unwrap_or_else(|| {
        let s: &'static str = Box::leak(name.into());
        all.insert(s);
        s
    })
}

fn text<'a>(v: &'a Value, what: &str) -> Res<&'a str> {
    v.need_str(what)
}
fn num(v: &Value, what: &str) -> Res<f64> {
    v.need_number(what)
}
fn flag(v: &Value, _: &str) -> Res<bool> {
    v.truthy()
}
fn kit<'a>(v: &'a Value, what: &str) -> Res<&'a Colours> {
    cafe_of(v, what).map(|c| &c.kit)
}
fn c3(v: &Value, what: &str) -> Res<[f64; 3]> {
    v.point(what)
}
fn c4(v: &Value, what: &str) -> Res<[f64; 4]> {
    v.point(what)
}
pub(super) fn cols<const N: usize>(v: &Value, what: &str) -> Res<Cols<N>> {
    let (Value::Dict(d) | Value::Record(d)) = v else { return Err(type_error(format!("{what}: colours by name are needed, not {}", v.said()))) };
    d.get().iter().map(|(k, c)| Ok((lasting(k.need_str(what)?), c.point::<N>(what)?))).collect::<Res<_>>().map(Cols)
}
fn maybe<const N: usize>(v: &Value, what: &str) -> Res<Option<[f64; N]>> {
    if v.is_none() { Ok(None) } else { v.point(what).map(Some) }
}

fn by<'a, T>((v, name): (&'a Value, &&str), how: impl FnOnce(&'a Value, &str) -> Res<T>) -> Res<T> {
    how(v, name)
}

/// How the table's words are read from a value, and handed over.
macro_rules! arg {
    ($p:expr, cols3) => { &by($p, cols::<3>)? };
    ($p:expr, cols4) => { &by($p, cols::<4>)? };
    ($p:expr, rows2) => { &by($p, |v, w| v.rows::<2>(w))? };
    ($p:expr, rows3) => { &by($p, |v, w| v.rows::<3>(w))? };
    ($p:expr, rows4) => { &by($p, |v, w| v.rows::<4>(w))? };
    ($p:expr, o3) => { by($p, maybe::<3>)? };
    ($p:expr, o4) => { by($p, maybe::<4>)? };
    ($p:expr, o5) => { by($p, maybe::<5>)? };
    ($p:expr, room) => { &by($p, super::house::room_of)? };
    ($p:expr, $f:ident) => { by($p, $f)? };
}

/// An argument's value: given, or its default.
fn given(call: &Call, i: usize, name: &str, default: Option<Value>) -> Res<Value> {
    match (call.get(i, name), default) {
        (Some(v), _) => Ok(v.clone()),
        (None, Some(v)) => Ok(v),
        (None, None) => call.need(i, name).cloned(),
    }
}
macro_rules! default {
    () => { None };
    ($v:expr) => { Some(Value::from($v)) };
}

macro_rules! table {
    ($($side:ident :: $module:ident :: $maker:ident ( $($n:ident : $a:ident $(= $d:expr)?),* );)*) => {
        const NAMES: &[&str] = &[$(concat!(stringify!($module), ".", stringify!($maker))),*];

        /// `None`: no such maker.
        fn make(name: &str, call: &Call) -> Res<Option<mk_mat::material::Mat>> {
            $(if name == concat!(stringify!($module), ".", stringify!($maker)) {
                const ARGS: &[&str] = &[$(stringify!($n)),*];
                call.only(ARGS)?;
                let defaults = [$(default!($($d)?)),*];
                let all = defaults.into_iter().zip(ARGS).enumerate().map(|(i, (d, n))| given(call, i, n, d)).collect::<Res<Vec<_>>>()?;
                let mut all = all.iter().zip(ARGS);
                return Ok(Some($side::$module::$maker($(arg!(all.next().expect("as many as there are names"), $a)),*)));
            })*
            Ok(None)
        }
    };
}

table! {
    props::bedroom_decor_clock::glass_mat(K: kit, colour: c4);
    props::bedroom_decor_clock::tape_mat(K: kit, colour: c4);
    props::bedroom_decor_clock::plastic(K: kit, base: text, colour: c4, rough: num = 0.36, coat: num = 0.25, bump: num = 0.04);
    props::bedroom_furniture::laminate_mat(K: kit, light: c4, dark: c4, scratch: c4);
    props::bedroom_furniture::paint_mat(K: kit, base: text, color: c4, rough: num = 0.38, coat: num = 0.18);
    props::bedroom_soft_mats::binding(K: kit, color: c4);
    props::bedroom_soft_mats::padded(K: kit, color: c4, pitch: num = 0.12);
    props::bedroom_soft_mats::paint(K: kit, color: c4);
    props::bedroom_soft_mats::pillowcase(K: kit, color: c4);
    props::bedroom_soft_mats::rug_edge(K: kit, color: c4);
    props::bedroom_soft_mats::sheet(K: kit, color: c4);
    props::bedroom_soft_mats::ticking(K: kit, color: c4, stitch: c4);
    props::bedroom_soft_mats::tube(K: kit, color: c4);
    props::bedroom_soft_mats::yarn(K: kit, color: c4);
    props::burst::glass(name: text, rgb: c3, glow: num);
    props::cafe::cane_mat(K: kit);
    props::cafe::paint_mat(K: kit, base_name: text, color: c4, rough: num = 0.42, coat: num = 0.2);
    props::cafe::paper_mat(K: kit);
    props::cafe::terrazzo_mat(K: kit);
    props::cafe::wood_mat(K: kit, base: text, light: c4, dark: c4, tone: c4, lacquer: num = 0.28);
    props::cafe_deco::bulb_mat(K: kit);
    sets::cafe::mat_emit(R: room, base: text, color: c4, strength: num);
    sets::cafe::mat_floor(R: room, L: cols4);
    sets::cafe::mat_paint(R: room, name: text, color: c4, rough: num = 0.4, bump: num = 0.012);
    sets::cafe::mat_plaster(R: room, name: text, color: c4, rough: num = 0.92, bump: num = 0.1, scale: num = 7.0);
    sets::cafe::mat_shade(R: room, L: cols4);
    sets::cafe::mat_wood(R: room, name: text, color: c4, color2: c4, stretch: c3, rough: num = 0.5);
    props::cafe_ipod::earbud_material(K: kit);
    props::cafe_ipod::glaze_mat(K: kit, c: cols4);
    props::cafe_mug::mg_mat_glaze(K: kit, C: cols4, base: text, saucer: flag = false);
    props::cafe_mug::mg_mat_steam(K: kit, C: cols4);
    props::cafe_mug::mg_mat_string(K: kit, C: cols4);
    props::cafe_mug::mg_mat_tag(K: kit, C: cols4);
    props::cafe_mug::mg_mat_tea(K: kit, C: cols4);
    props::cafe_plants::mat_blush(K: kit);
    props::cafe_plants::mat_cream_sage(K: kit);
    props::cafe_plants::mat_haw_leaf(K: kit);
    props::cafe_plants::mat_haw_pot(K: kit);
    props::cafe_plants::mat_haw_sand(K: kit);
    props::cafe_plants::mat_haw_stone(K: kit);
    props::cafe_plants::mat_monstera_leaf(K: kit);
    props::cafe_plants::mat_pothos_leaf(K: kit);
    props::cafe_plants::mat_soil(K: kit);
    props::cafe_plants::mat_stem(K: kit, base: text, c_dark: text, c_light: text, rough: num = 0.45, streak: num = 60.0);
    props::carrot_plush::fabric(name: text, role: text, colour: c4);
    props::carrot_plush::thread(name: text, role: text, colour: c4);
    props::chalkboard::line(name: text, colour: c3);
    props::colorbar_card::edge(name: text, colour: c3);
    props::colorbar_card::print(name: text, img: text);
    props::butterfly_parts::body_material(name: text, style: text, col: cols3, glow: num);
    props::butterfly_parts::eye_material(name: text, col: cols3);
    props::butterfly_parts::wing_material(name: text, style: text, col: cols3, sheen: num, image: text, glow: num);
    props::dinner_plate::coin(name: text, col: cols4);
    props::dinner_plate::floret(name: text, col: cols4);
    props::dinner_plate::plain(name: text, role: text, colour: c4, rough: num, coat: num = 0.0, through: num = 0.0);
    props::dinner_plate::plate(name: text, col: cols4);
    props::dragonfly::cellophane(name: text, image: text, inks: rows3, base: c3, clear: num);
    props::dragonfly::gloss(name: text, c: c3, glow: num = 0.0, rough: num = 0.18);
    props::dragonfly::paper(name: text, c: c3, mottle: num = 0.07);
    props::dragonfly::steel(name: text, c: c3);
    props::giant_carrot_mats::body(name: text, col: cols4, profile: rows2);
    props::giant_carrot_mats::cut(name: text, col: cols4);
    props::giant_carrot_mats::leaf(name: text, col: cols4);
    props::giant_carrot_mats::stem(name: text, col: cols4);
    props::hearts::material(name: text, rgb: c3, glow: num);
    props::penlight::light(K: kit, name: text, colors: rows4, strength: num);
    props::papercraft_mats::paper(name: text, attr: text = "mk_paper", rough: num = 0.86);
    props::papercraft_mats::plastic(name: text, rgb: c3, rough: num = 0.25);
    props::papercraft_mats::printed(name: text, image: text, gloss: o5 = Value::None, rough: num = 0.78);
    props::papercraft_mats::tape(name: text, rgb: c3, alpha: num = 0.9);
    props::papercraft_mats::twine(name: text, rgb: c3, pitch: num = 0.0055);
    props::parent_cutout_mats::brass(name: text, colour: c3);
    props::parent_cutout_mats::paper(name: text, colour: c3, edge: c3, back: o3 = Value::None, rough: num = 0.88, mottle: num = 0.09, fleck: num = 0.1, grain: num = 0.18);
    props::parent_cutout_mats::shadow(name: text, image: text, colour: c3, strength: num);
    props::practice_amp::grille(name: text, rgb: c3, light: c3);
    props::practice_amp::jewel(name: text, rgb: c3, glow: num);
    props::practice_amp::leather(name: text, rgb: c3);
    props::practice_amp::plain(name: text, rgb: c3, rough: num, spec: num = 0.5, coat: num = 0.0, metal: num = 0.0, sheen: num = 0.0, emission: num = 0.0);
    props::practice_amp::tolex(name: text, rgb: c3);
    sets::paper_theatre::role(name: text, role: text, c: c3);
    sets::paper_theatre::print(name: text, image: text, mean: c3);
    props::traffic_car::material(name: text, rgb: c3, rough: num = 0.35, coat: num = 0.0, emit: num = 0.0, metal: num = 0.0);
    props::confetti::paper(name: text, rgb: c3, glow: num);
    props::paper_planet::wood(name: text, c: c3);
    props::kaleidoscope_mats::bead(K: kit, slot: text, colour: c4, glow: num);
    props::kaleidoscope_mats::bit(K: kit, slot: text, colour: c4, glow: num);
    props::kaleidoscope_mats::brass(K: kit, colour: c4);
    props::kaleidoscope_mats::card(K: kit, colour: c4);
    props::kaleidoscope_mats::clear_glass(K: kit);
    props::kaleidoscope_mats::frost(K: kit, colour: c4, veil: num = 0.32);
    props::kaleidoscope_mats::lacquer(K: kit, base: text, colour: c4, chip_r: num);
    props::kaleidoscope_mats::lens(K: kit);
    props::kaleidoscope_mats::paper(K: kit, image: text, bare: c4, wear: num);
    props::kaleidoscope_mats::paper_edge(K: kit, bare: c4);
    props::kaleidoscope_mats::tunnel(K: kit, colour: c4);
    props::kaleidoscope_mats::view(K: kit, image: text, glow: num);
    props::mile_post_mats::post_rr(name: text, col: cols4);
    props::mile_post_mats::plate_rr(name: text, col: cols4);
    props::mile_post_mats::numerals_rr(name: text, col: cols4);
    props::mile_post_mats::galvanised(name: text, col: cols3);
    props::mile_post_mats::aluminium(name: text, col: cols3);
    props::mile_post_mats::sheeting(name: text, key: text, colour: c3);
    sets::bedroom_mats::mat_glass(R: room, L: cols4);
    sets::bedroom_mats::mat_neon(R: room, L: cols4);
    sets::bedroom_mats::mat_paint(R: room, name: text, color: c4, rough: num = 0.42, bump: num = 0.012, scale: num = 26.0);
    sets::bedroom_mats::mat_parquet(R: room, L: cols4, plank_len: num, plank_w: num);
    sets::bedroom_mats::mat_plaster(R: room, name: text, color: c4, scale: num = 5.0, rough: num = 0.9);
    sets::bedroom_mats::mat_slat(R: room, L: cols4);
    sets::bedroom_mats::mat_wallpaper(R: room, L: cols4, axis: text, rail_z: num, name: text);
    props::spike_mallet::handle_mat(name: text, handle: c4, grain: c4);
    props::spike_mallet::band_mat(name: text, band: c4);
    props::spike_mallet::head_mat(name: text, wood: c4, grain: c4);
    props::paper_sea::plain(name: text, c: c3);
}

/// Makes a role's material: the part's name, the role, the role whose colour it takes, the colours.
pub(super) type Make = Box<dyn Fn(&str, &str, &str, &Cols<3>) -> mk_mat::material::Mat + Send + Sync>;

/// `kit.materials.chalkboard.Materials(name, pal, MATS)`: a family's materials by role, each made when first asked for:
/// `of(i)` that of a mesh's material number, `role(name)` one by name.
pub(super) struct Roles {
    of: Mutex<HashMap<String, Mat>>,
    make: Make,
    name: String,
    colours: Cols<3>,
    numbers: Vec<(i64, String)>,
    /// Roles that take another's colour.
    takes: HashMap<String, String>,
}

/// The families that have such a set.
fn family(module: &str) -> Option<Make> {
    let of: fn(&str, &str, &str, &Cols<3>) -> mk_mat::material::Mat = match module {
        "chalkboard" => |name, role, _, c| props::chalkboard::role(name, role, c),
        "sandbox_piano" => |name, role, _, c| props::sandbox_piano::role(name, role, c),
        "record_treadmill_mats" => |name, role, _, c| props::record_treadmill_mats::role(name, role, c),
        // its speed lamps read the root, which is called as the prop
        "turntable_mats" => |name, role, _, c| props::turntable_mats::role(name, role, c, name),
        "electric_guitar_mats" => |name, role, takes, c| match role {
            "strap" => props::electric_guitar_mats::strap(name, colour(c, role)),
            _ => props::electric_guitar_mats::role(name, role, colour(c, takes)),
        },
        "electric_bass_mats" => |name, role, takes, c| match role {
            "strap" => props::electric_guitar_mats::strap(name, colour(c, role)),
            _ => props::electric_bass_mats::role(name, role, colour(c, takes)),
        },
        _ => return None,
    };
    Some(Box::new(of))
}
fn colour(c: &Cols<3>, role: &str) -> [f64; 3] {
    c.0.iter().find(|x| x.0 == role).map_or([0.0; 3], |x| x.1)
}

impl Shape {
    /// Every role of a palette in linear light: a `kit.Pal`, or a file's own record with `specs` and `lin`.
    fn colours_of(&mut self, vm: &mut Vm, pal: &Value) -> Res<Cols<3>> {
        let Value::Record(r) = pal else {
            let pal = pal_of(pal)?;
            let one = |role: &str| pal.lin(role).map_err(|e| error("ValueError", e.to_string()));
            return pal.specs.iter().map(|(role, _)| Ok((lasting(role), one(role)?))).collect::<Res<_>>().map(Cols);
        };
        let (specs, lin) = (r.get().named("specs").cloned(), r.get().named("lin").cloned());
        let (Some(Value::Dict(specs)), Some(lin)) = (specs, lin) else { return Err(type_error("pal: a palette has specs and lin")) };
        let roles: Vec<Value> = specs.get().keys().cloned().collect();
        let mut one = |role: &Value| -> Res<(&'static str, [f64; 3])> {
            Ok((lasting(role.need_str("a role")?), vm.call(self, &lin, std::slice::from_ref(role))?.point("a colour")?))
        };
        let mut all = roles.iter().map(&mut one).collect::<Res<Vec<_>>>()?;
        // slots of its own that a palette may have beside its roles
        all.extend(["ink", "paper", "chalk"].iter().filter(|n| !roles.iter().any(|r| r.str() == Some(n))).filter_map(|n| one(&(*n).into()).ok()));
        Ok(Cols(all))
    }

    fn roles(&mut self, vm: &mut Vm, module: &str, call: &Call) -> Res<Value> {
        call.only(&["name", "pal", "mats", "takes", "params", "bar"])?;
        let make = self.car_paints(module, call)?.or_else(|| family(module)).ok_or_else(|| error("AttributeError", format!("kit.materials.{module} has no Materials")))?;
        let colours = self.colours_of(vm, call.need(1, "pal")?)?;
        let pairs = |v: Option<&Value>| match v {
            Some(Value::Dict(d)) => d.get().iter().map(|(k, v)| Ok((k.need_str("a material")?.to_owned(), v.clone()))).collect::<Res<Vec<_>>>(),
            _ => Ok(Vec::new()),
        };
        let numbers = pairs(call.get(2, "mats"))?.into_iter().map(|(k, v)| Ok((v.need_whole("a material's number")?, k))).collect::<Res<_>>()?;
        let takes = pairs(call.get(3, "takes"))?.into_iter().map(|(k, v)| Ok((k, v.need_str("a role")?.to_owned()))).collect::<Res<_>>()?;
        let roles = Roles { of: Mutex::default(), make, name: call.need(0, "name")?.need_str("name")?.to_owned(), colours, numbers, takes };
        if module.starts_with("electric_") {
            self.role(&roles, "strap")?;                    // a pose's build makes the strap later: its material is always there
        }
        Ok(super::scene::handle("roles", roles))
    }

    fn role(&mut self, r: &Roles, role: &str) -> Res<Value> {
        let known = r.of.lock().expect("no maker panics").get(role).copied();
        let m = match known {
            Some(m) => m,
            None => {
                let m = (r.make)(&r.name, role, r.takes.get(role).map_or(role, |s| s), &r.colours);
                let m = self.live()?.material(m);
                r.of.lock().expect("no maker panics").insert(role.to_owned(), m);
                m
            }
        };
        Ok(material(m))
    }

    pub(super) fn roles_method(&mut self, r: &Roles, name: &str, call: &Call) -> Res<Option<Value>> {
        let role = match name {
            "of" => {
                let i = call.need(0, "index")?.need_whole("index")?;
                let known = r.numbers.iter().find(|n| n.0 == i);
                known.map(|n| n.1.clone()).ok_or_else(|| error("KeyError", format!("no material has the number {i}")))?
            }
            "role" => call.need(0, "role")?.need_str("role")?.to_owned(),
            // the role's material, its colour in flames of `flame` over `ground`
            "tortoise" => {
                let role = call.need(0, "role")?.need_str("role")?;
                let (flame, ground) = (call.need(1, "flame")?.point("flame")?, call.need(2, "ground")?.point("ground")?);
                let m = (r.make)(&r.name, role, role, &r.colours);
                props::offset_guitar::tortoise(&m, flame, ground);
                let m = self.live()?.material(m);
                r.of.lock().expect("no maker panics").insert(role.to_owned(), m);
                return Ok(Some(material(m)));
            }
            _ => return Ok(None),
        };
        self.role(r, &role).map(Some)
    }

    /// The makers that give several materials, or read the part.
    fn odd(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Option<Value>> {
        Ok(Some(match name {
            "cafe_ipod.euc_materials" => {
                call.only(&["k", "c"])?;
                let (a, b) = props::cafe_ipod::euc_materials(kit(call.need(0, "k")?, "k")?, &cols::<4>(call.need(1, "c")?, "c")?);
                let k = self.live()?;
                Value::tuple(vec![material(k.material(a)), material(k.material(b))])
            }
            // (name, pal, root, part): the root's `puff` drives it
            "pillow_cloud.material" => {
                call.only(&["name", "pal", "root", "part"])?;
                let colours = self.colours_of(vm, call.need(1, "pal")?)?;
                let k = self.live()?;
                let puff = k.sc[k.root].custom.0.get("puff").and_then(mk_scene::Val::as_f64).unwrap_or(0.0);
                let root = k.name_of(k.root).to_owned();
                let m = props::pillow_cloud::material(text(call.need(0, "name")?, "name")?, &colours, &root, puff, text(call.need(3, "part")?, "part")?);
                material(k.material(m))
            }
            // (name, col): a colour's material by its role
            "paper_scissors.materials" => {
                call.only(&["name", "col"])?;
                let all = props::paper_scissors::materials(text(call.need(0, "name")?, "name")?, &cols::<3>(call.need(1, "col")?, "col")?);
                let k = self.live()?;
                super::scene::dict(all.into_iter().map(|(n, m)| (n.to_owned(), material(k.material(m)))).collect::<Vec<_>>())
            }
            _ => return self.room(name, call),
        }))
    }

    /// `module.maker(...)`: the material, in the part.
    pub(super) fn maker(&mut self, vm: &mut Vm, name: &str, call: &Call) -> Res<Option<Value>> {
        if let Some(module) = name.strip_suffix(".Materials") {
            return self.roles(vm, module, call).map(Some);
        }
        if name == "semi_truck_mats.mural" {
            return self.mural(call).map(Some);
        }
        if let Some(v) = self.odd(vm, name, call)? {
            return Ok(Some(v));
        }
        match make(name, call)? {
            Some(m) => Ok(Some(material(self.live()?.material(m)))),
            None => Err(error("AttributeError", format!("kit.materials has no {name}")).nearest(name, NAMES.iter().copied())),
        }
    }
}
