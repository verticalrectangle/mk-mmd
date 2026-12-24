//! The geometry tree of a swarm of butterflies (`props/butterflies_nodes.py`, its maths from `core/butterflies.py`): one
//! point a butterfly carries its seeded constants; the tree works out where each is at the modifier's inputs (the clip
//! second, the clocks, the root's live properties) and puts the parts of its style there.
//!
//! Three formations blended by their weights: rings in a mandala about the Y axis, tilted orbits, a wandering flock; the
//! rings grow in with `bloom`, `burst` throws all of them out and away.
use std::borrow::Cow::Borrowed;
use std::f64::consts::{PI, TAU};
use std::ops::{Add, Mul, Neg, Sub};

use crate::graph::{Group, In, Node, Out, Tree, Val};

/// What the modifier hands the tree, in the order of its sockets (the first is `Socket_2`).
pub const INPUTS: [&str; 19] = [
    "t", "beats", "turns", "rings", "orbit", "drift", "burst", "bloom", "radial", "size", "ripple", "orbit_r", "burst_reach", "burst_flaps", "flap_amp", "flap_mid",
    "phase", "hit", "hit_time",
];

/// A swarm's build constants.
pub struct Swarm {
    /// The cosine and sine of the heading, against the way out of a ring.
    pub heading: [f64; 2],
    pub orbit_at: [f64; 3],
    /// The cosine and sine of the bank toward an orbit's centre.
    pub bank: [f64; 2],
}

/// How far the wings hinge from the middle, and how high (of the span).
pub struct Hinge {
    pub x: f64,
    pub z: f64,
}

const BLOOM_W: f64 = 0.4;
const SPIRAL: f64 = 100.0 * PI / 180.0;
const BURST_RISE: f64 = 0.35;
const BURST_TURN: f64 = 0.15;
const BURST_FADE: [f64; 2] = [0.85, 1.0];
/// Weights adding up to less than this mean rings.
const W_EPS: f64 = 1e-3;
/// A butterfly is never of no size: a matrix that cannot be turned round upsets everything that turns one round.
const MIN_SCALE: f64 = 1e-4;
/// The body's bob over a beat, a share of the span.
const BOB: f64 = 0.03;

/// A number at every point: arithmetic makes Math nodes.
#[derive(Clone, Copy)]
struct F<'t>(&'t Tree, Out);
/// A vector at every point: arithmetic makes Vector Math nodes, a number scales it.
#[derive(Clone, Copy)]
struct V<'t>(&'t Tree, Out);

impl From<F<'_>> for In {
    fn from(v: F) -> In {
        In::Link(v.1)
    }
}
impl From<V<'_>> for In {
    fn from(v: V) -> In {
        In::Link(v.1)
    }
}

macro_rules! numbers { ($($op:ident $fn:ident $name:literal),*) => { $(
    impl<'t, B: Into<In>> $op<B> for F<'t> {
        type Output = F<'t>;
        fn $fn(self, b: B) -> F<'t> {
            math(self.0, $name, self, b)
        }
    }
    impl<'t> $op<F<'t>> for f64 {
        type Output = F<'t>;
        fn $fn(self, b: F<'t>) -> F<'t> {
            math(b.0, $name, self, b)
        }
    }
)* } }
numbers! { Add add "ADD", Sub sub "SUBTRACT", Mul mul "MULTIPLY" }

macro_rules! vectors { ($($op:ident $fn:ident $name:literal),*) => { $(
    impl<'t> $op for V<'t> {
        type Output = V<'t>;
        fn $fn(self, b: V<'t>) -> V<'t> {
            self.with($name, b)
        }
    }
)* } }
vectors! { Add add "ADD", Sub sub "SUBTRACT", Mul mul "MULTIPLY" }

fn math<'t>(g: &'t Tree, op: &'static str, a: impl Into<In>, b: impl Into<In>) -> F<'t> {
    F(g, g.node("ShaderNodeMath").prop("operation", op).set(0, a).set(1, b).out(0))
}
fn vector<'t>(g: &'t Tree, x: impl Into<In>, y: impl Into<In>, z: impl Into<In>) -> V<'t> {
    V(g, g.node("ShaderNodeCombineXYZ").set(0, x).set(1, y).set(2, z).out(0))
}
/// 0 where `x` is `a`, 1 where it is `b`, soft at both ends.
fn smoothstep<'t>(g: &'t Tree, a: impl Into<In>, b: impl Into<In>, x: impl Into<In>) -> F<'t> {
    let n = g.node("ShaderNodeMapRange").prop("data_type", "FLOAT").prop("interpolation_type", "SMOOTHSTEP");
    F(g, n.set(0, x).set(1, a).set(2, b).set(3, 0.0).set(4, 1.0).out("Result"))
}

impl<'t> F<'t> {
    fn one(self, op: &'static str) -> F<'t> {
        F(self.0, self.0.node("ShaderNodeMath").prop("operation", op).set(0, self).out(0))
    }
    fn cos(self) -> F<'t> {
        self.one("COSINE")
    }
    fn sin(self) -> F<'t> {
        self.one("SINE")
    }
    fn max(self, b: f64) -> F<'t> {
        math(self.0, "MAXIMUM", self, b)
    }
    fn over(self, b: impl Into<In>) -> F<'t> {
        math(self.0, "DIVIDE", self, b)
    }
}
impl<'t> V<'t> {
    fn op(self, op: &'static str) -> Node<'t> {
        self.0.node("ShaderNodeVectorMath").prop("operation", op).set(0, self)
    }
    fn with(self, op: &'static str, b: V<'t>) -> V<'t> {
        V(self.0, self.op(op).set(1, b).out("Vector"))
    }
    fn by(self, k: impl Into<In>) -> V<'t> {
        V(self.0, self.op("SCALE").set("Scale", k).out("Vector"))
    }
    fn dot(self, b: V<'t>) -> F<'t> {
        F(self.0, self.op("DOT_PRODUCT").set(1, b).out("Value"))
    }
    fn cross(self, b: V<'t>) -> V<'t> {
        self.with("CROSS_PRODUCT", b)
    }
    fn unit(self) -> V<'t> {
        V(self.0, self.op("NORMALIZE").out("Vector"))
    }
    fn cos(self) -> V<'t> {
        V(self.0, self.op("COSINE").out("Vector"))
    }
    fn sin(self) -> V<'t> {
        V(self.0, self.op("SINE").out("Vector"))
    }
    fn parts(self) -> [F<'t>; 3] {
        let (x, y, z) = self.0.sep(self);
        [x, y, z].map(|c| F(self.0, c))
    }
    /// Toward `b` by `f`.
    fn mix(self, b: V<'t>, f: F<'t>) -> V<'t> {
        let n = self.0.node("ShaderNodeMix").prop("data_type", "VECTOR").prop("clamp_factor", false);
        V(self.0, n.set("Factor", f).set("A", self).set("B", b).out("Result"))
    }
}
impl<'t> Neg for F<'t> {
    type Output = F<'t>;
    fn neg(self) -> F<'t> {
        self * -1.0
    }
}
impl<'t> Neg for V<'t> {
    type Output = V<'t>;
    fn neg(self) -> V<'t> {
        self.by(-1.0)
    }
}

/// What each point carries: the numbers, then the vectors.
const NUMBERS: [&str; 14] = ["ring_f", "theta0", "rad", "depth", "rdir", "sgn", "blo", "rate", "poff", "span", "speed", "orho", "ophi0", "orate"];
const VECTORS: [&str; 14] = ["oe1", "oe2", "onrm", "anchor", "da1", "da2", "dw1", "dw2", "dp1", "dp2", "dv1", "dv2", "eps", "jit"];

/// Where one is, the way it heads and where its back faces.
type Pose<'t> = [V<'t>; 3];

struct Maths<'t> {
    g: &'t Tree,
    swarm: &'t Swarm,
    inputs: [F<'t>; INPUTS.len()],
    numbers: [F<'t>; NUMBERS.len()],
    vectors: [V<'t>; VECTORS.len()],
}

/// A butterfly's place in the prop: head exact, back about square to it; the wingspan, the wings' lift and the body's bob.
struct Posed<'t> {
    pose: Pose<'t>,
    span: F<'t>,
    angle: F<'t>,
    bob: F<'t>,
}

impl<'t> Maths<'t> {
    fn new(g: &'t Tree, input: Node<'t>, swarm: &'t Swarm) -> Maths<'t> {
        Maths {
            g, swarm,
            inputs: std::array::from_fn(|i| F(g, input.out(i + 1))),
            numbers: NUMBERS.map(|n| F(g, g.attribute(n, "FLOAT"))),
            vectors: VECTORS.map(|n| V(g, g.attribute(n, "FLOAT_VECTOR"))),
        }
    }
    /// An input of the modifier.
    fn p(&self, name: &str) -> F<'t> {
        self.inputs[INPUTS.iter().position(|n| *n == name).expect("an input")]
    }
    /// A number the point carries.
    fn n(&self, name: &str) -> F<'t> {
        self.numbers[NUMBERS.iter().position(|n| *n == name).expect("a number of a point")]
    }
    /// A vector the point carries.
    fn v(&self, name: &str) -> V<'t> {
        self.vectors[VECTORS.iter().position(|n| *n == name).expect("a vector of a point")]
    }

    fn rings(&self) -> Pose<'t> {
        let g = self.g;
        let turned = self.n("theta0") + self.n("rdir") * self.p("turns");
        let (c, s) = (turned.cos(), turned.sin());
        let x = self.n("rad") * c;
        let at = vector(g, x, self.n("depth"), self.n("rad") * s);
        let out = vector(g, c, 0.0, s);
        let back_x = -1.0 * self.n("sgn") * s;
        let along = vector(g, back_x, 0.0, self.n("sgn") * c);          // the ring's direction of motion
        let head = out.by(self.swarm.heading[0]) + along.by(self.swarm.heading[1]);
        let a = self.p("radial") * (0.5 * PI);
        let front = vector(g, 0.0, -1.0, 0.0);
        let level = front.by(a.cos());
        let tilt = a.sin();
        [at, head, level + head.cross(front).by(tilt)]
    }
    fn orbit(&self) -> Pose<'t> {
        let turned = self.n("ophi0") + self.n("orate") * self.p("turns");
        let (c, s) = (turned.cos(), turned.sin());
        let out = self.v("oe1").by(c) + self.v("oe2").by(s);
        let [x, y, z] = self.swarm.orbit_at;
        let centre = vector(self.g, x, y, z);
        let at = centre + out.by(self.p("orbit_r") * self.n("orho"));
        let head = self.v("oe2").by(c) - self.v("oe1").by(s);
        [at, head, self.v("onrm").by(self.swarm.bank[0]) - out.by(self.swarm.bank[1])]
    }
    fn drift(&self) -> Pose<'t> {
        let a = self.v("dw1").by(self.p("t")) + self.v("dp1");
        let b = self.v("dw2").by(self.p("t")) + self.v("dp2");
        let at = self.v("anchor") + self.v("da1") * a.sin() + self.v("da2") * b.sin();
        let going = self.v("dv1") * a.cos() + self.v("dv2") * b.cos();
        [at, going.unit(), vector(self.g, 0.0, 0.0, 1.0)]
    }

    fn pose(&self) -> Posed<'t> {
        let g = self.g;
        // the formations by their weights
        let (rings, orbit, drift) = (self.rings(), self.orbit(), self.drift());
        let [r, o, d] = ["rings", "orbit", "drift"].map(|n| self.p(n).max(0.0));
        let total = r + o + d;
        let lack = (W_EPS - total).max(0.0);
        let share = math(g, "DIVIDE", 1.0, total + lack);
        let (r, o, d) = ((r + lack) * share, o * share, d * share);
        let [at, head, back]: Pose = std::array::from_fn(|j| rings[j].by(r) + orbit[j].by(o) + drift[j].by(d));
        let head = head.unit();
        let back = (back - head.by(back.dot(head))).unit();

        // each ring comes out from the middle on a short spiral, back against its own motion
        let grow = smoothstep(g, self.n("blo"), self.n("blo") + BLOOM_W, self.p("bloom"));
        let back_by = -SPIRAL * self.n("sgn");
        let turn = back_by * (1.0 - grow);
        let (c, s) = (turn.cos(), turn.sin());
        let turned = |v: V<'t>| {
            let [x, y, z] = v.parts();
            let across = c * x - s * z;
            vector(g, across, y, s * x + c * z)
        };
        let at = turned(at).by(grow);
        let (head, back) = (turned(head), turned(back));

        // out and away: the head turns to the way out, the back carried round by the same turn (Rodrigues)
        let burst = F(g, g.node("ShaderNodeClamp").prop("clamp_type", "MINMAX").set(0, self.p("burst")).set(1, 0.0).set(2, 1.0).out(0));
        let way = (at + self.v("eps")).unit() + self.v("jit");
        let way = (way + vector(g, 0.0, 0.0, BURST_RISE)).unit();
        let at = at + way.by(self.p("burst_reach") * self.n("speed") * burst * burst);
        let c = head.dot(way);
        let k = head.cross(way);
        let level = back.by(c) + k.cross(back);
        let off = k.dot(back);
        let back_out = level + k.by(off.over(1.0 + c));
        let lead = smoothstep(g, 0.0, BURST_TURN, burst);
        let fade = 1.0 - smoothstep(g, BURST_FADE[0], BURST_FADE[1], burst);
        let pose = [at, head.mix(way, lead), back.mix(back_out, lead)];

        // the wing beat: the clock, a hit's extra beat rippling out ring by ring, the burst's extra beats
        let since = self.p("t") - self.p("hit");
        let since = (since - self.p("ripple") * self.n("ring_f")).over(self.p("hit_time"));
        let beat = self.p("beats") * self.n("rate") + self.p("phase") + self.n("poff");
        let beat = beat + smoothstep(g, 0.0, 1.0, since);
        let phase = beat + self.p("burst_flaps") * burst;
        let span = (self.p("size") * self.n("span") * grow * fade).max(MIN_SCALE);
        let half = 0.5 * self.p("flap_amp");
        let lift = self.p("flap_mid") + half * (TAU * phase).cos();
        Posed { pose, span, angle: lift * (PI / 180.0), bob: -0.5 * BOB * (TAU * phase).cos() }
    }
}

/// The group `name` over the parts' objects of each style and colourway: `body`, `left`, `right`, in one order.
pub fn swarm_tree(name: &str, swarm: &Swarm, hinge: &Hinge, sources: [&[String]; 3]) -> Group {
    let g = Tree::new();
    g.socket("Geometry", false, "NodeSocketGeometry", ());
    g.socket("Geometry", true, "NodeSocketGeometry", ());
    for n in INPUTS {
        g.socket(n, false, "NodeSocketFloat", ());
    }
    let (input, output) = (g.node("NodeGroupInput"), g.node("NodeGroupOutput"));
    let at = Maths::new(&g, input, swarm).pose();
    let [place, head, back] = at.pose;
    let axes = g.node("FunctionNodeAxesToRotation").prop("primary_axis", "Y").prop("secondary_axis", "Z");
    axes.set("Primary Axis", -head).set("Secondary Axis", back);
    let kept = g.node("GeometryNodeCaptureAttribute").prop("domain", "POINT").captures(&[
        ("pos", "VECTOR"), ("rot", "ROTATION"), ("span", "VALUE"), ("angle", "VALUE"), ("bob", "VALUE"),
    ]);
    const GREY: f32 = 0.63;
    kept.prop("active_item", Val::M(&[
        ("name", Val::S(Borrowed("bob"))), ("color", Val::V4([GREY, GREY, GREY, 1.0])), ("data_type", Val::S(Borrowed("FLOAT"))),
    ]));
    kept.set("Geometry", input.out(0)).set("pos", place).set("rot", axes.out("Rotation")).set("span", at.span).set("angle", at.angle).set("bob", at.bob);
    let (span, angle, bob) = (F(&g, kept.out("span")), F(&g, kept.out("angle")), F(&g, kept.out("bob")));
    let body = g.node("FunctionNodeCombineTransform").set("Translation", kept.out("pos")).set("Rotation", kept.out("rot"));
    body.set("Scale", vector(&g, span, span, span));
    let pick = g.attribute("pick", "INT");
    let all = g.node("GeometryNodeJoinGeometry");
    for (part, sources) in sources.into_iter().enumerate() {
        let join = g.node("GeometryNodeJoinGeometry");
        for ob in sources {
            join.set(0, g.node("GeometryNodeObjectInfo").prop("transform_space", "ORIGINAL").object(ob).set("As Instance", true).out("Geometry"));
        }
        let each = g.node("GeometryNodeInstanceOnPoints").set("Points", kept.out("Geometry")).set("Instance", join.out(0));
        each.set("Pick Instance", true).set("Instance Index", pick);
        let local = g.node("FunctionNodeCombineTransform");
        if part == 0 {
            local.set("Translation", vector(&g, 0.0, 0.0, bob));
        } else {
            let left = part == 1;
            local.set("Translation", vector(&g, if left { hinge.x } else { -hinge.x }, 0.0, hinge.z + bob));
            let euler = g.node("FunctionNodeEulerToRotation");
            euler.set(0, vector(&g, 0.0, if left { -angle } else { angle }, 0.0));
            local.set("Rotation", euler.out(0));
        }
        let both = g.node("FunctionNodeMatrixMultiply").set(0, body.out(0)).set(1, local.out(0));
        let sit = g.node("GeometryNodeSetInstanceTransform").set("Instances", each.out(0)).set("Transform", both.out(0));
        all.set(0, sit.out(0));
    }
    output.set("Geometry", all.out(0));
    g.into_group(name)
}
