//! Where a text goes: on a card's surface, free beside what it is mounted on, or in the picture.

use anyhow::{Result, anyhow, bail};
use mk_base::exact;
use mk_base::pyjson::{Repr, sorted};
use mk_base::table::{number, truthy, vector};
use mk_base::text::screen::{panel, screen};
use mk_base::text::typeset::{LIFT, on_surface, surface_matrix};
use mk_base::xf::Matrix4;
use mk_ctx::Ctx;
use mk_scene::{ObjectId, Request, Scene};
use serde_json::{Value as Json, json};
use toml::{Table, Value};

/// A frame as rows.
pub(crate) type Frame = [[f64; 4]; 4];

/// What carries a text.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Owner {
    /// The output it is laid over.
    Screen,
    Prop,
    Set(String),
    Object,
}

#[derive(Clone, Debug)]
pub(crate) struct Placed {
    pub parent: Option<ObjectId>,
    /// The parent is an object of the owner's own that rides on its root: the frame is given in the root's.
    pub carried: bool,
    pub frame: Frame,
    /// Width and height.
    pub panel: Option<[f64; 2]>,
    pub owner: Owner,
    pub label: String,
}

impl Placed {
    /// Hangs an object on what carries it, its own matrix `m`.
    pub fn hang(&self, sc: &mut Scene, ob: ObjectId, m: &Matrix4) -> Result<()> {
        let Some(p) = self.parent else {
            sc.set_basis(ob, m)?;
            // it hangs from nothing, and one that is hidden before the scene is evaluated again stays as written here
            let o = sc.edit(ob);
            o.matrix_world = flat(m);
            for k in ["matrix_basis", "matrix_local", "matrix_world"] {
                o.props.0.set(k, flat(m));
            }
            return Ok(());
        };
        sc.set_parent(ob, Some(p))?;
        if self.carried {
            sc.edit(ob).matrix_parent_inverse = flat(&rootward(sc, p)?);
        }
        sc.set_basis(ob, m)
    }
}

fn flat(m: &Matrix4) -> [f64; 16] {
    let m = m.to_f64();
    std::array::from_fn(|i| m[i / 4][i % 4])
}

/// From the frame of a carrier's parent to the carrier's own.
pub(crate) fn rootward(sc: &mut Scene, carrier: ObjectId) -> Result<Matrix4> {
    let mut req = Request::new();
    req.basis(carrier);
    let now = f64::from(sc.frame_current());
    let basis = sc.read_at(&req, &[now])?.matrix_basis(carrier)?[0];
    let p = sc.stored(carrier).matrix_parent_inverse;
    let inverse = Matrix4::from(std::array::from_fn::<[f64; 4], 4, _>(|i| std::array::from_fn(|k| p[4 * i + k])));
    (inverse * basis).inverted().ok_or_else(|| anyhow!("Matrix.invert(ed): matrix does not have an inverse"))
}

/// A surface of a card, and what carries it.
pub(crate) struct Surface<'a> {
    pub card: &'a Json,
    pub name: String,
    pub parent: ObjectId,
    pub carried: bool,
    pub owner: Owner,
    pub label: String,
}

/// The surface `<prop or set>:<surface>` of a card; its name may be left out when the owner has one. `at` names the entry.
pub(crate) fn surface<'a>(ctx: &'a Ctx, at: &str, reference: &str) -> Result<Surface<'a>> {
    let (owner, wanted) = reference.split_once(':').unwrap_or((reference, ""));
    let (kind, root, card) = if let Some(p) = ctx.props.get(owner) {
        ("prop", p.root, &p.card)
    } else if let Some(s) = ctx.sets.get(owner) {
        ("set", s.root, &s.card)
    } else {
        bail!(
            "{at}: on {}: no prop or set {} (props {}, sets {})",
            reference.repr(),
            owner.repr(),
            sorted(ctx.props.names()),
            sorted(ctx.sets.names())
        );
    };
    let have = card.get("use").and_then(|u| u.get("surface")).and_then(Json::as_array).map_or(&[][..], Vec::as_slice);
    let names: Vec<&str> = have.iter().filter_map(|s| s["name"].as_str()).collect();
    let card = if !wanted.is_empty() {
        have.iter().find(|s| s["name"] == wanted).ok_or_else(|| {
            anyhow!("{at}: {kind} {} has no surface {} (has {})", owner.repr(), wanted.repr(), names.repr())
        })?
    } else {
        match have {
            [one] => one,
            [] => bail!("{at}: on {}: {kind} {} has no surfaces", reference.repr(), owner.repr()),
            _ => bail!("{at}: on {}: {kind} {} has {} surfaces, name one ({})", reference.repr(), owner.repr(), have.len(), names.repr()),
        }
    };
    let carrier = card["object"].as_str().filter(|o| !o.is_empty()).and_then(|o| ctx.sc.find(o));
    let carrier = carrier.filter(|&c| ctx.sc.parent(c) == Some(root));
    let name = card["name"].as_str().unwrap_or_default().to_owned();
    Ok(Surface {
        card,
        label: format!("{owner}:{name}"),
        name,
        parent: carrier.unwrap_or(root),
        carried: carrier.is_some(),
        owner: if kind == "prop" { Owner::Prop } else { Owner::Set(owner.into()) },
    })
}


/// Three numbers of a card, in 64 bits.
pub(crate) fn numbers<const N: usize>(v: &Json, what: &str) -> Result<[f64; N]> {
    let l: Option<Vec<f64>> = v.as_array().and_then(|l| l.iter().map(Json::as_f64).collect());
    l.and_then(|l| l.try_into().ok()).ok_or_else(|| anyhow!("{what} = {}: {N} numbers", v.repr()))
}

/// The size of an output's picture.
fn output_size(ctx: &Ctx, output: &str) -> [f64; 2] {
    match ctx.project.outputs.iter().find(|o| o.name == output) {
        Some(o) => o.size.map(f64::from),
        None => {
            let r = &ctx.sc.info().render;
            ["resolution_x", "resolution_y"].map(|k| r.0.get(k).and_then(|v| v.as_f64()).unwrap_or(1.0))
        }
    }
}

/// Where the text `name` of the entry `spec` goes. `output`: the output it is built for (screen text).
pub(crate) fn place(ctx: &Ctx, name: &str, spec: &Table, output: Option<&str>) -> Result<Placed> {
    let at = format!("text {}", name.repr());
    let opt = |k: &str| spec.get(k).filter(|v| v.as_bool() != Some(false));
    let boxed = || opt("box").map(|b| vector::<2>(b, format_args!("{at}: box"))).transpose();
    let up = || spec.get("up").map_or(Ok([0.0, 0.0, 1.0]), |v| vector(v, format_args!("{at}: up")));
    if let Some(s) = screen(spec)? {
        let clash: Vec<&str> = ["on", "mount", "facing", "up"].into_iter().filter(|k| spec.contains_key(*k)).collect();
        if !clash.is_empty() {
            bail!(
                "{at}: screen text is placed in frame heights (`at`, `box`, `screen = {{anchor, margin, height}}`); drop {}",
                clash.repr()
            );
        }
        let output = output.ok_or_else(|| anyhow!("{at}: screen text is built per output (the text stage sets that up)"))?;
        let own = |k: &str| spec.get(k).map(|v| {
            let l = v.as_array().filter(|l| l.len() >= 2).ok_or_else(|| anyhow!("{at}: {k} = {}: two numbers", v.repr()))?;
            Ok::<_, anyhow::Error>([number(&l[0], k)?, number(&l[1], k)?])
        }).transpose();
        let (middle, size) = panel(&s, output_size(ctx, output), own("at")?, own("box")?);
        let lift = spec.get("lift").map_or(Ok(0.0), |v| number(v, format_args!("{at}: lift")))?;
        let frame = surface_matrix([middle[0], middle[1], 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], lift)?;
        return Ok(Placed { parent: None, carried: false, frame, panel: Some(size), owner: Owner::Screen, label: format!("screen@{output}") });
    }
    let lift = spec.get("lift").map_or(Ok(LIFT), |v| number(v, format_args!("{at}: lift")))?;
    if let Some(on) = spec.get("on").filter(|v| truthy(v)) {
        let on = on.as_str().map_or_else(|| on.repr(), String::from);
        let s = surface(ctx, &at, &on)?;
        let what = |k: &str| format!("{at}: surface {}: {k}", s.name.repr());
        let turn = s.card.get("up").map_or(Ok([0.0, 0.0, 1.0]), |v| numbers(v, &what("up")))?;
        let frame = on_surface(
            numbers(&s.card["center"], &what("center"))?,
            numbers(&s.card["normal"], &what("normal"))?,
            turn,
            spec.get("back").is_some_and(truthy),
            lift,
        )?;
        let size = match boxed()? {
            Some(b) => b,
            None => numbers(&s.card["size"], &what("size"))?,
        };
        return Ok(Placed { parent: Some(s.parent), carried: s.carried, frame, panel: Some(size), owner: s.owner, label: s.label });
    }
    let Some(facing) = spec.get("facing") else {
        bail!("{at}: give `on` (a card surface) or `facing` (free placement with `at`)");
    };
    let middle = spec.get("at").map_or(Ok([0.0; 3]), |v| vector(v, format_args!("{at}: at")))?;
    let frame = surface_matrix(middle, vector(facing, format_args!("{at}: facing"))?, up()?, lift)?;
    let mount = spec.get("mount").and_then(Value::as_str).filter(|m| !m.is_empty());
    let (parent, owner) = match mount {
        None => (None, Owner::Object),
        Some(m) => {
            if let Some(p) = ctx.props.get(m) {
                (Some(p.root), Owner::Prop)
            } else if let Some(s) = ctx.sets.get(m) {
                (Some(s.root), Owner::Set(m.into()))
            } else {
                let ob = ctx.sc.find(m).ok_or_else(|| anyhow!("mount {}: no prop, set or object of that name", m.repr()))?;
                (Some(ob), Owner::Object)
            }
        }
    };
    let said = spec.get("at").map_or_else(|| json!([0, 0, 0]).repr(), Repr::repr);
    let label = format!("{}@{said}", mount.unwrap_or("world"));
    Ok(Placed { parent, carried: false, frame, panel: boxed()?, owner, label })
}

/// The product of two frames.
pub(crate) fn times(a: &Frame, b: &Frame) -> Frame {
    exact::mm(a, b)
}
