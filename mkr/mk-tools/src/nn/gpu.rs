//! Graphs on the graphics card, through wgpu: one compute pass a run, one dispatch a step, the shader of a step written for
//! its operator, function and layout. Weights, temporaries and states are 32-bit floats, or 16-bit ones for a network that
//! was trained in them (half the memory to read, and that is what a large network waits for); sums are 32-bit either way.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::Range;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use wgpu::util::DeviceExt;

use super::weights::{Real, Weight, full, half};
use super::{Engine, Fold, Fun, Graph, Kind, Node, Op, Plan, View};

/// What tells a laid-out weight from another: which, and read how.
type Key = (usize, usize, Vec<usize>, Vec<usize>);

/// One dispatch: its shader, what it is bound to and its numbers.
struct Pass {
    pipeline: Arc<wgpu::ComputePipeline>,
    group: wgpu::BindGroup,
    size: [u32; 3],
    params: Vec<u32>,
    /// Which numbers grow with the step, and by how much.
    moves: Vec<(usize, u32)>,
    label: &'static str,
    /// Multiplications, or values, about.
    work: u64,
}

struct Program {
    graph: Graph,
    plan: Plan,
    passes: Vec<Pass>,
    params: wgpu::Buffer,
    slots: Vec<wgpu::Buffer>,
    inputs: Vec<wgpu::Buffer>,
    /// The passes handed over together, one job after the other.
    jobs: Vec<Range<usize>>,
    /// Where the outputs are copied to be read, and behind them each job's mark.
    answer: wgpu::Buffer,
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    half: bool,
    pipelines: HashMap<String, Arc<wgpu::ComputePipeline>>,
    /// With the weight itself: its place in memory names it, so it must stay.
    consts: HashMap<Key, (Arc<Weight>, wgpu::Buffer)>,
    states: HashMap<String, wgpu::Buffer>,
    programs: Vec<Program>,
    /// Say on stderr where a run's time goes (`MK_NN_PROFILE`).
    profile: bool,
    /// The number of the run, which every job copies behind the outputs when it is done.
    mark: wgpu::Buffer,
    runs: u32,
    /// The card is this engine's while it lives.
    _lock: Option<std::fs::File>,
}

/// Bytes between two dispatches' numbers.
const PARAMS: usize = 256;
/// Work of a job, about: a tenth of a second on a card of 2020. The system breaks off a job that keeps the card for two
/// seconds, and what it was to write is then whatever lay there.
const JOB: u64 = 50_000_000_000;
/// Rows of a product at most for the way that reads the weights in short stretches.
const THIN: usize = 8;
/// Dispatches along one axis at most.
const MOST: u32 = 65_535;

const TYPES: &str = "
fn sigmoid(x: V) -> V { return V(1.0) / (V(1.0) + exp(-x)); }
fn below(x: V) -> V {
    let z = abs(x) * 0.70710678;
    let t = V(1.0) / (V(1.0) + 0.3275911 * z);
    let p = ((((1.0614054 * t - 1.453152) * t + 1.4214137) * t - 0.28449674) * t + 0.2548296) * t;
    let tail = 0.5 * p * exp(-z * z);
    return select(V(1.0) - tail, tail, x < V(0.0));
}
";

fn wgsl(fun: Fun) -> String {
    match fun {
        Fun::Fill(v) => format!("V({v:?})"),
        Fun::Copy => "a".into(),
        Fun::Relu => "max(a, V(0.0))".into(),
        Fun::Clamp(lo, hi) => format!("clamp(a, V({lo:?}), V({hi:?}))"),
        Fun::Gelu => "a * below(a)".into(),
        Fun::Sigmoid => "sigmoid(a)".into(),
        Fun::Tanh => "2.0 * sigmoid(2.0 * a) - V(1.0)".into(),
        Fun::Exp => "exp(a)".into(),
        Fun::Sqrt => "sqrt(a)".into(),
        Fun::Rsqrt => "inverseSqrt(a)".into(),
        Fun::Square => "a * a".into(),
        Fun::HardSwish => "a * clamp(a + V(3.0), V(0.0), V(6.0)) / 6.0".into(),
        Fun::Add => "a + b".into(),
        Fun::Sub => "a - b".into(),
        Fun::Mul => "a * b".into(),
        Fun::Div => "a / b".into(),
        Fun::Max => "max(a, b)".into(),
        Fun::Min => "min(a, b)".into(),
        Fun::SquaredDifference => "(a - b) * (a - b)".into(),
        Fun::Prelu => "select(a, a * b, a < V(0.0))".into(),
        Fun::Glu => "a * sigmoid(b)".into(),
        Fun::MulAdd => "a * b + c".into(),
    }
}

/// `n` groups as a two-axis dispatch, and its width.
fn spread(n: usize) -> ([u32; 3], u32) {
    let n = n as u32;
    let x = n.min(MOST);
    ([x, n.div_ceil(x.max(1)), 1], x)
}

impl Gpu {
    /// The high-performance card, once nobody else computes on it. `wait` false: None when somebody does.
    pub fn new(half: bool, wait: bool) -> Result<Option<Gpu>> {
        let lock = if std::env::var_os(mkr_gpulock::ENV_HELD).is_some_and(|v| v == "1") {
            None
        } else if wait {
            Some(mkr_gpulock::acquire_in_turn(&mkr_gpulock::path())?)
        } else {
            match mkr_gpulock::try_acquire(&mkr_gpulock::path())? {
                None => return Ok(None),
                lock => lock,
            }
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .context("no graphics card")?;
        ensure!(adapter.get_info().device_type != wgpu::DeviceType::Cpu, "no graphics card");
        ensure!(!half || adapter.features().contains(wgpu::Features::SHADER_F16), "the card has no 16-bit floats");
        let mut features = adapter.features() & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
        if half {
            features |= wgpu::Features::SHADER_F16;
        }
        let limits = adapter.limits();
        let (device, queue) = mkr_card::open(&adapter, &wgpu::DeviceDescriptor {
            label: Some("networks"),
            required_features: features,
            required_limits: limits,
            ..Default::default()
        })?;
        mkr_card::drawing("what a neural network makes");
        let mark = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mark"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Some(Gpu {
            mark,
            runs: 0,
            device,
            queue,
            half,
            pipelines: HashMap::new(),
            consts: HashMap::new(),
            states: HashMap::new(),
            programs: Vec::new(),
            profile: std::env::var_os("MK_NN_PROFILE").is_some(),
            _lock: lock,
        }))
    }

    /// Bytes of a value.
    fn size(&self) -> usize {
        if self.half { 2 } else { 4 }
    }

    fn buffer(&self, len: usize) -> wgpu::Buffer {
        use wgpu::BufferUsages as U;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (len * self.size()).next_multiple_of(16).max(16) as u64,
            usage: U::STORAGE | U::COPY_DST | U::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn pack<'a>(&self, v: &'a [f32], room: &'a mut Vec<u16>) -> &'a [u8] {
        if !self.half {
            return bytemuck::cast_slice(v);
        }
        room.clear();
        room.extend(v.iter().map(|v| half(*v)));
        room.resize(room.len().next_multiple_of(2), 0);
        bytemuck::cast_slice(room)
    }

    fn weight(&mut self, weight: &Arc<Weight>, offset: usize, shape: &[usize], strides: &[usize]) -> wgpu::Buffer {
        let key = (weight.key(), offset, shape.to_vec(), strides.to_vec());
        if let Some((_, b)) = self.consts.get(&key) {
            return b.clone();
        }
        fn made<T: Real>(device: &wgpu::Device, mut v: Vec<T>) -> wgpu::Buffer {
            v.resize(v.len().next_multiple_of(16 / size_of::<T>()), T::default());
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&v),
                usage: wgpu::BufferUsages::STORAGE,
            })
        }
        let b = if self.half {
            made::<u16>(&self.device, weight.read(offset, shape, strides))
        } else {
            made::<f32>(&self.device, weight.read(offset, shape, strides))
        };
        self.consts.insert(key, (weight.clone(), b.clone()));
        b
    }

    fn pipeline(&mut self, source: String) -> Arc<wgpu::ComputePipeline> {
        if let Some(p) = self.pipelines.get(&source) {
            return p.clone();
        }
        let head = if self.half { "enable f16;\nalias S = f16;\n" } else { "alias S = f32;\n" };
        let desc = wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(format!("{head}{source}").into()),
        };
        // SAFETY: every index a shader makes comes from the shapes and strides of a graph, whose views stay inside their
        // tensors (`Gpu::add` checks it); no loop is endless.
        let module = unsafe { self.device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) };
        let p = Arc::new(self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions { zero_initialize_workgroup_memory: false, ..Default::default() },
            cache: None,
        }));
        self.pipelines.insert(source, p.clone());
        p
    }
}

/// A program being put together.
struct Making<'a> {
    graph: &'a Graph,
    plan: Plan,
    slots: Vec<wgpu::Buffer>,
    inputs: Vec<wgpu::Buffer>,
    consts: HashMap<usize, wgpu::Buffer>,
    states: HashMap<String, wgpu::Buffer>,
    params: wgpu::Buffer,
    passes: Vec<Pass>,
}

impl Making<'_> {
    fn buffer(&self, id: usize) -> &wgpu::Buffer {
        match &self.graph.tensors[id].kind {
            Kind::Input => &self.inputs[self.graph.inputs.iter().position(|i| *i == id).expect("an input is listed")],
            Kind::State(name) => &self.states[name],
            Kind::Const { .. } => &self.consts[&id],
            Kind::Temp => &self.slots[self.plan.slot[id]],
        }
    }
}

/// How a step's inputs and result are bound: `T` for each its element type.
fn bindings(read: &[&str], write: &str) -> String {
    let mut s = String::from("@group(0) @binding(0) var<uniform> p: array<vec4<u32>, 16>;\n");
    for (i, t) in read.iter().enumerate() {
        let name = ["xa", "xb", "xc"][i];
        let _ = writeln!(s, "@group(0) @binding({}) var<storage, read> {name}: array<{t}>;", i + 1);
    }
    let _ = writeln!(s, "@group(0) @binding({}) var<storage, read_write> res: array<{write}>;", read.len() + 1);
    s
}

impl Gpu {
    /// One more dispatch: `views` are what is read, `out` what is written.
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        m: &mut Making,
        source: String,
        read: &[&wgpu::Buffer],
        write: &wgpu::Buffer,
        size: [u32; 3],
        params: Vec<u32>,
        moves: Vec<(usize, u32)>,
        label: &'static str,
    ) {
        let pipeline = self.pipeline(source);
        let at = m.passes.len() * PARAMS;
        assert!(params.len() * 4 <= PARAMS);
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &m.params,
                offset: at as u64,
                size: Some((PARAMS as u64).try_into().expect("not zero")),
            }),
        }];
        for (i, b) in read.iter().copied().chain([write]).enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() });
        }
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        m.passes.push(Pass { pipeline, group, size, params, moves, label, work: 0 });
    }

    fn node(&mut self, m: &mut Making, node: &Node) -> Result<()> {
        let inside = |v: &View| {
            let last: usize = v.shape.iter().zip(&v.strides).map(|(n, s)| (n - 1) * s).sum();
            v.offset + last < m.graph.tensors[v.id].len
        };
        ensure!(node.inputs.iter().chain([&node.out]).all(inside), "a step reads or writes outside its tensor");
        let first = m.passes.len();
        match &node.op {
            Op::Map { fun, add } => self.map(m, node, *fun, *add),
            Op::MatMul => self.matmul(m, node),
            Op::Softmax | Op::Reduce(_) | Op::Normalize { .. } => self.rows(m, node),
            Op::Depthwise | Op::Resize { .. } => bail!("{:?} has no form for the graphics card yet", node.op),
        }
        let v = &node.inputs.first().unwrap_or(&node.out);
        let each = if node.op == Op::MatMul { v.shape[v.rank() - 1] } else { 1 };
        m.passes[first].work = (node.out.len().max(if each == 1 { v.len() } else { 0 }) * each) as u64;
        Ok(())
    }

    fn map(&mut self, m: &mut Making, node: &Node, fun: Fun, add: bool) {
        let mut views: Vec<&View> = vec![&node.out];
        views.extend(&node.inputs);
        let views = View::join(&views);
        let out = &views[0];
        let rank = out.rank();
        let len = out.len();
        let last = |v: &View| v.strides[rank - 1];
        // Four values at a time, when every view allows it: in a row and starting at a fourth, or repeated.
        let fours = out.shape[rank - 1].is_multiple_of(4)
            && last(out) == 1
            && views.iter().all(|v| {
                let even = |n: usize| n.is_multiple_of(4);
                let lead = v.strides[..rank - 1].iter().all(|s| even(*s)) && even(v.offset) && even(v.step);
                last(v) == 1 && lead || last(v) == 0
            });
        let by = if fours { 4 } else { 1 };
        let own = |v: &View| v.id == node.out.id;
        let element = if fours { "vec4<S>" } else { "S" };
        let read: Vec<&wgpu::Buffer> = views[1..].iter().filter(|v| !own(v)).map(|v| m.buffer(v.id)).collect();
        let mut s = bindings(&vec![element; read.len()], element);
        s += if fours { "alias V = vec4<f32>;\n" } else { "alias V = f32;\n" };
        s += TYPES;
        s += "@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {\n";
        s += "var i = g.x + g.y * p[0].y;\nif (i >= p[0].x) { return; }\n";
        // The place along each axis, the last one's in steps of `by`.
        for a in (0..rank).rev() {
            let n = format!("p[{}][{}]", 1 + a / 4, a % 4);
            if a > 0 {
                let _ = writeln!(s, "let i{a} = i % {n}; i = i / {n};");
            } else {
                let _ = writeln!(s, "let i0 = i;");
            }
        }
        let mut params = vec![0u32; 12 + 8 * views.len()];
        params[0] = (len / by) as u32;
        for a in 0..rank {
            params[4 + a] = (out.shape[a] / if a == rank - 1 { by } else { 1 }) as u32;
        }
        let mut moves = Vec::new();
        let mut bound = 0;
        for (k, v) in views.iter().enumerate() {
            // Per view: its offset and strides.
            let base = 12 + k * 8;
            // A repeated value may start anywhere: its place counts in single values.
            let single = fours && last(v) == 0;
            let unit = if fours && !single { 4 } else { 1 };
            params[base] = (v.offset / unit) as u32;
            if v.step > 0 {
                moves.push((base, (v.step / unit) as u32));
            }
            let mut at = format!("p[{}][{}]", base / 4, base % 4);
            for a in 0..rank {
                let stride = if fours && a == rank - 1 { v.strides[a] } else { v.strides[a] / unit };
                params[base + 1 + a] = stride as u32;
                if stride > 0 {
                    let _ = write!(at, " + i{a} * p[{}][{}]", (base + 1 + a) / 4, (base + 1 + a) % 4);
                }
            }
            if k == 0 {
                let _ = writeln!(s, "let o = {at};");
                continue;
            }
            let name = ["a", "b", "c"][k - 1];
            let from = if own(v) {
                "res".into()
            } else {
                bound += 1;
                format!("x{}", ["a", "b", "c"][bound - 1])
            };
            if single {
                let _ = writeln!(s, "let {name}o = {at};\nlet {name} = V(f32({from}[{name}o / 4u][{name}o % 4u]));");
            } else {
                let _ = writeln!(s, "let {name} = V({from}[{at}]);");
            }
        }
        let _ = writeln!(
            s,
            "res[o] = {element}({}{});\n}}",
            if add { "V(res[o]) + " } else { "" },
            wgsl(fun)
        );
        let (size, width) = spread((len / by).div_ceil(64));
        params[1] = width * 64;
        let write = m.buffer(node.out.id).clone();
        let read: Vec<wgpu::Buffer> = read.into_iter().cloned().collect();
        self.add(m, s, &read.iter().collect::<Vec<_>>(), &write, size, params, moves, "map");
    }

    fn matmul(&mut self, m: &mut Making, node: &Node) {
        let (av, bv, ov) = (&node.inputs[0], &node.inputs[1], &node.out);
        let bias = node.inputs.get(2);
        let r = av.rank() - 2;
        let (n, k, w) = (av.shape[r], av.shape[r + 1], bv.shape[r + 1]);
        // The batches as few axes.
        let lead = |v: &View| View { shape: v.shape[..r].to_vec(), strides: v.strides[..r].to_vec(), ..v.clone() };
        let batch = View::join(&[&lead(av), &lead(bv)]);
        let count: usize = batch[0].shape.iter().product();
        assert!(batch[0].rank() <= 3, "a product with {} axes of batches", batch[0].rank());
        let even = |v: &View, along: usize| {
            let four = |n: usize| n.is_multiple_of(4);
            four(along) && four(v.offset) && four(v.step) && v.strides[..=r].iter().zip(&v.shape).all(|(s, n)| four(*s) || *n == 1)
        };
        let (a4, b4, o4) = (even(av, k), even(bv, w), even(ov, w));
        let c4 = bias.is_some_and(|v| w.is_multiple_of(4) && v.offset.is_multiple_of(4) && v.step == 0);
        let ty = |four: bool| if four { "vec4<S>" } else { "S" };
        let mut s = if bias.is_some() { bindings(&[ty(a4), ty(b4), ty(c4)], ty(o4)) } else { bindings(&[ty(a4), ty(b4)], ty(o4)) };
        // Four values of a row of a; of a row of b; of the bias.
        s += if a4 {
            "fn la(i: u32, k: u32) -> vec4<f32> { return vec4<f32>(xa[i + k / 4u]); }\n"
        } else {
            "fn la(i: u32, k: u32) -> vec4<f32> {
                let n = p[0].y - k;
                return vec4<f32>(vec4<S>(xa[i + k], select(S(0.0), xa[i + k + min(1u, n - 1u)], n > 1u),
                    select(S(0.0), xa[i + k + min(2u, n - 1u)], n > 2u), select(S(0.0), xa[i + k + min(3u, n - 1u)], n > 3u)));
            }\n"
        };
        s += if b4 {
            "fn lb(k: u32, j: u32, at: u32) -> vec4<f32> { return vec4<f32>(xb[at + min(k, p[0].y - 1u) * p[1].w + j / 4u]); }\n"
        } else {
            "fn lb(k: u32, j: u32, at: u32) -> vec4<f32> {
                let r = at + min(k, p[0].y - 1u) * p[1].w; let e = p[0].z - 1u;
                return vec4<f32>(vec4<S>(xb[r + j], xb[r + min(j + 1u, e)], xb[r + min(j + 2u, e)], xb[r + min(j + 3u, e)]));
            }\n"
        };
        s += match (bias.is_some(), c4) {
            (false, _) => "fn lc(j: u32) -> vec4<f32> { return vec4<f32>(); }\n",
            (true, true) => "fn lc(j: u32) -> vec4<f32> { return vec4<f32>(xc[p[5].x / 4u + j / 4u]); }\n",
            (true, false) => {
                "fn lc(j: u32) -> vec4<f32> {
                    let r = p[5].x; let e = p[0].z - 1u;
                    return vec4<f32>(vec4<S>(xc[r + j], xc[r + min(j + 1u, e)], xc[r + min(j + 2u, e)], xc[r + min(j + 3u, e)]));
                }\n"
            }
        };
        s += if o4 {
            "fn put(o: u32, i: u32, j: u32, v: vec4<f32>) { if (i < p[0].x) { res[o + i * p[0].z / 4u + j / 4u] = vec4<S>(v); } }\n"
        } else {
            "fn put(o: u32, i: u32, j: u32, v: vec4<f32>) {
                if (i >= p[0].x) { return; }
                for (var q = 0u; q < min(4u, p[0].z - j); q++) { res[o + i * p[0].z + j + q] = S(v[q]); }
            }\n"
        };
        // Where the batch's matrices start.
        let mut starts = String::from("var b = g.z; var at = p[1].x; var bt = p[1].y;\n");
        for d in (0..batch[0].rank()).rev() {
            let _ = writeln!(starts, "at += b % p[2][{d}] * p[3][{d}]; bt += b % p[2][{d}] * p[4][{d}]; b /= p[2][{d}];");
        }
        let _ = writeln!(starts, "let o = p[0].w + g.z * p[0].x * p[0].z{};", if o4 { " / 4u" } else { "" });
        let row = |r: usize, q: usize| {
            format!("let a{q} = la(at + {r}u * p[1].z, k); r{q} = fma(a{q}.wwww, b3, fma(a{q}.zzzz, b2, fma(a{q}.yyyy, b1, fma(a{q}.xxxx, b0, r{q}))));\n")
        };
        let load = "let b0 = lb(k, j, bt); let b1 = lb(k + 1u, j, bt); let b2 = lb(k + 2u, j, bt); let b3 = lb(k + 3u, j, bt);\n";
        let size;
        if n <= THIN {
            // Few rows: what takes long is to fetch the weights one after another, so a group takes 32 columns and cuts the
            // depth in 32 stretches read side by side.
            let _ = write!(s, "var<workgroup> part: array<vec4<f32>, {}>;\n", 256 * n);
            s += "@compute @workgroup_size(256)
                fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
                    let j = g.x * 32u + l % 8u * 4u; let live = j < p[0].z;\n";
            s += &starts;
            s += "let long = (p[0].y + 127u) / 128u * 4u; let first = l / 8u * long; let end = min(first + long, p[0].y);\n";
            (0..n).for_each(|q| { let _ = writeln!(s, "var r{q} = vec4<f32>();"); });
            s += "if (live) { for (var k = first; k < end; k += 4u) {\n";
            s += load;
            (0..n).for_each(|q| s += &row(q, q));
            s += "} }\n";
            (0..n).for_each(|q| { let _ = writeln!(s, "part[l * {n}u + {q}u] = r{q};"); });
            s += "workgroupBarrier();\nif (l < 8u && live) { let c = lc(j);\n";
            for q in 0..n {
                let _ = writeln!(s, "{{ var t = c; for (var i = l; i < 256u; i += 8u) {{ t += part[i * {n}u + {q}u]; }} put(o, {q}u, j, t); }}");
            }
            s += "}\n}\n";
            size = [w.div_ceil(32) as u32, 1, count as u32];
        } else {
            s += "@compute @workgroup_size(8, 8)
                fn main(@builtin(global_invocation_id) g: vec3<u32>) {
                    let i = g.y * 4u; let j = g.x * 4u; let n = p[0].x; let kk = p[0].y;
                    if (i >= n || j >= p[0].z) { return; }\n";
            s += &starts;
            s += "let e = n - 1u; let st = p[1].z;
                    let i0 = at + i * st; let i1 = at + min(i + 1u, e) * st; let i2 = at + min(i + 2u, e) * st; let i3 = at + min(i + 3u, e) * st;
                    var r0 = vec4<f32>(); var r1 = vec4<f32>(); var r2 = vec4<f32>(); var r3 = vec4<f32>();
                    for (var k = 0u; k < kk; k += 4u) {\n";
            s += load;
            for q in 0..4 {
                let _ = writeln!(
                    s,
                    "let a{q} = la(i{q}, k); r{q} = fma(a{q}.wwww, b3, fma(a{q}.zzzz, b2, fma(a{q}.yyyy, b1, fma(a{q}.xxxx, b0, r{q}))));"
                );
            }
            s += "}\nlet c = lc(j);\nput(o, i, j, r0 + c); put(o, i + 1u, j, r1 + c); put(o, i + 2u, j, r2 + c); put(o, i + 3u, j, r3 + c);\n}\n";
            size = [w.div_ceil(32) as u32, n.div_ceil(32) as u32, count as u32];
        }
        let (ua, ub, uo) = (if a4 { 4 } else { 1 }, if b4 { 4 } else { 1 }, if o4 { 4 } else { 1 });
        let mut params = vec![0u32; 24];
        params[..8].copy_from_slice(&[
            n as u32,
            k as u32,
            w as u32,
            (ov.offset / uo) as u32,
            (av.offset / ua) as u32,
            (bv.offset / ub) as u32,
            (av.strides[r] / ua) as u32,
            (bv.strides[r] / ub) as u32,
        ]);
        for d in 0..batch[0].rank() {
            params[8 + d] = batch[0].shape[d] as u32;
            params[12 + d] = (batch[0].strides[d] / ua) as u32;
            params[16 + d] = (batch[1].strides[d] / ub) as u32;
        }
        params[20] = bias.map_or(0, |v| v.offset) as u32;
        let mut moves: Vec<(usize, u32)> = [(3, ov.step / uo), (4, av.step / ua), (5, bv.step / ub)]
            .into_iter()
            .filter(|m| m.1 > 0)
            .map(|(i, s)| (i, s as u32))
            .collect();
        moves.extend(bias.filter(|v| v.step > 0).map(|v| (20, v.step as u32)));
        let read: Vec<wgpu::Buffer> = node.inputs.iter().map(|v| m.buffer(v.id).clone()).collect();
        let o = m.buffer(ov.id).clone();
        self.add(m, s, &read.iter().collect::<Vec<_>>(), &o, size, params, moves, "matmul");
    }

    /// The operators over the last axis: a group of 64 a row, or for a very long row a group a stretch of it.
    fn rows(&mut self, m: &mut Making, node: &Node) {
        /// Values of a row one group works through.
        const LONG: usize = 1 << 14;
        let (v, out) = (&node.inputs[0], &node.out);
        let rank = v.rank();
        let n = v.shape[rank - 1];
        let lead = View { shape: v.shape[..rank - 1].to_vec(), strides: v.strides[..rank - 1].to_vec(), ..v.clone() };
        let lead = View::join(&[&lead]).remove(0);
        let count = lead.len();
        assert!(lead.rank() <= 3, "rows along {} axes", lead.rank());
        let (x, res) = (m.buffer(v.id).clone(), m.buffer(out.id).clone());
        let long = n > LONG && matches!(node.op, Op::Normalize { .. });

        let head = "var<workgroup> part: array<f32, 64>;
            var<workgroup> one: f32;
            var<workgroup> two: f32;
            fn total() -> f32 { var s = 0.0; for (var i = 0u; i < 64u; i++) { s += part[i]; } return s; }\n";
        let start = |s: &mut String| {
            s.push_str(
                "@compute @workgroup_size(64)
                fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(local_invocation_index) l: u32) {
                    let group = w.x + w.y * p[0].z; if (group >= p[0].w) { return; }\n",
            );
        };
        // Where row `row` starts.
        let row_at = |s: &mut String| {
            s.push_str("var r = row; var at = p[1].x;\n");
            for d in (0..lead.rank()).rev() {
                let _ = writeln!(s, "at += r % p[2][{d}] * p[3][{d}]; r /= p[2][{d}];");
            }
        };
        let mut params = vec![0u32; 16];
        params[0] = n as u32;
        params[4] = v.offset as u32;
        params[5] = out.offset as u32;
        for d in 0..lead.rank() {
            params[8 + d] = lead.shape[d] as u32;
            params[12 + d] = lead.strides[d] as u32;
        }
        let mut moves = Vec::new();
        if v.step > 0 {
            moves.push((4, v.step as u32));
        }
        if out.step > 0 {
            moves.push((5, out.step as u32));
        }
        let with = |mut params: Vec<u32>, groups: usize| {
            let (size, width) = spread(groups);
            params[2] = width;
            params[3] = groups as u32;
            (size, params)
        };
        if !long {
            let mut s = bindings(&["S"], "S") + head;
            start(&mut s);
            s += "let row = group;\n";
            row_at(&mut s);
            s += "let n = p[0].x; let o = p[1].y + row * n;\n";
            let gather = |s: &mut String, first: &str, each: &str| {
                let _ = write!(s, "{{ var t = {first}; for (var i = l; i < n; i += 64u) {{ let x = f32(xa[at + i]); t = {each}; }} part[l] = t; }}\nworkgroupBarrier();\n");
            };
            let top = "if (l == 0u) { var t = part[0]; for (var i = 1u; i < 64u; i++) { t = max(t, part[i]); } one = t; }\nworkgroupBarrier();\n";
            match &node.op {
                Op::Softmax => {
                    gather(&mut s, "-1e30", "max(t, x)");
                    s += top;
                    gather(&mut s, "0.0", "t + exp(x - one)");
                    s += "if (l == 0u) { two = 1.0 / total(); }\nworkgroupBarrier();\n";
                    s += "for (var i = l; i < n; i += 64u) { res[o + i] = S(exp(f32(xa[at + i]) - one) * two); }\n";
                }
                Op::Normalize { eps } => {
                    gather(&mut s, "0.0", "t + x");
                    s += "if (l == 0u) { one = total() / f32(n); }\nworkgroupBarrier();\n";
                    gather(&mut s, "0.0", "t + (x - one) * (x - one)");
                    let _ = writeln!(s, "if (l == 0u) {{ two = inverseSqrt(total() / f32(n) + {eps:?}); }}\nworkgroupBarrier();");
                    s += "for (var i = l; i < n; i += 64u) { res[o + i] = S((f32(xa[at + i]) - one) * two); }\n";
                }
                Op::Reduce(Fold::Max) => {
                    gather(&mut s, "-1e30", "max(t, x)");
                    s += top;
                    s += "if (l == 0u) { res[p[1].y + row] = S(one); }\n";
                }
                Op::Reduce(how) => {
                    gather(&mut s, "0.0", "t + x");
                    let by = if *how == Fold::Mean { " / f32(n)" } else { "" };
                    let _ = writeln!(s, "if (l == 0u) {{ res[p[1].y + row] = S(total(){by}); }}");
                }
                _ => unreachable!("an operator over rows"),
            }
            s += "}\n";
            let (size, params) = with(params, count);
            self.add(m, s, &[&x], &res, size, params, moves, "rows");
            return;
        }

        // A very long row: each stretch's mean and squared differences, then the row's, then every value.
        let Op::Normalize { eps } = &node.op else { unreachable!("only norms are long") };
        let parts = n.div_ceil(LONG);
        let aux = |len: usize| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: (len * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let (each, whole) = (aux(count * parts * 2), aux(count * 2));
        params[1] = parts as u32;

        let mut s = bindings(&["S"], "f32") + head;
        start(&mut s);
        let _ = writeln!(s, "let row = group / p[0].y; let begin = group % p[0].y * {LONG}u;");
        row_at(&mut s);
        let _ = write!(
            s,
            "let end = min(p[0].x, begin + {LONG}u);
            {{ var t = 0.0; for (var i = begin + l; i < end; i += 64u) {{ t += f32(xa[at + i]); }} part[l] = t; }}
            workgroupBarrier();
            if (l == 0u) {{ one = total() / f32(end - begin); }}
            workgroupBarrier();
            {{ var t = 0.0; for (var i = begin + l; i < end; i += 64u) {{ let d = f32(xa[at + i]) - one; t += d * d; }} part[l] = t; }}
            workgroupBarrier();
            if (l == 0u) {{ res[group * 2u] = one; res[group * 2u + 1u] = total(); }}
            }}\n"
        );
        let (size, numbers) = with(params.clone(), count * parts);
        self.add(m, s, &[&x], &each, size, numbers, moves.clone(), "rows");

        let mut s = bindings(&["f32"], "f32");
        let _ = write!(
            s,
            "@compute @workgroup_size(1)
            fn main(@builtin(global_invocation_id) g: vec3<u32>) {{
                let row = g.x + g.y * p[0].z; if (row >= p[0].w) {{ return; }}
                let parts = p[0].y; let n = p[0].x; var mean = 0.0; var far = 0.0;
                for (var i = 0u; i < parts; i++) {{
                    let c = f32(min(n - i * {LONG}u, {LONG}u)); mean += xa[(row * parts + i) * 2u] * (c / f32(n));
                }}
                for (var i = 0u; i < parts; i++) {{
                    let c = f32(min(n - i * {LONG}u, {LONG}u)); let d = xa[(row * parts + i) * 2u] - mean;
                    far += (xa[(row * parts + i) * 2u + 1u] + c * d * d) / f32(n);
                }}
                res[row * 2u] = mean; res[row * 2u + 1u] = inverseSqrt(far + {eps:?});
            }}\n"
        );
        let (size, numbers) = with(params.clone(), count);
        self.add(m, s, &[&each], &whole, size, numbers, Vec::new(), "rows");

        let mut s = bindings(&["S", "f32"], "S");
        start(&mut s);
        s += "let k = group * 64u + l; let n = p[0].x; if (k >= n * p[0].y) { return; }\nlet row = k / n; let i = k % n;\n";
        row_at(&mut s);
        s += "res[p[1].y + k] = S((f32(xa[at + i]) - xb[row * 2u]) * xb[row * 2u + 1u]);\n}\n";
        params[1] = count as u32;
        let (size, numbers) = with(params, (count * n).div_ceil(64));
        self.add(m, s, &[&x, &whole], &res, size, numbers, moves, "rows");
    }
}

impl Engine for Gpu {
    fn load(&mut self, graph: Graph) -> Result<usize> {
        let plan = Plan::of(&graph);
        let limits = self.device.limits();
        let most = limits.max_buffer_size.min(limits.max_storage_buffer_binding_size as u64);
        let need = plan.sizes.iter().max().map_or(0, |n| (n * self.size()) as u64);
        ensure!(need <= most, "this is too long for the graphics card: it needs {} MB in one piece and the card gives {} (MK_NN=cpu does without the card)", need >> 20, most >> 20);
        let slots: Vec<wgpu::Buffer> = plan.sizes.iter().map(|n| self.buffer(*n)).collect();
        let inputs = graph.inputs.iter().map(|id| self.buffer(graph.tensors[*id].len)).collect();
        // The weights read are laid out; one that only gave its values to another layout is not.
        let mut consts = HashMap::new();
        for v in graph.nodes.iter().flat_map(|n| &n.inputs) {
            if let Kind::Const { weight, strides, offset, shape } = &graph.tensors[v.id].kind
                && !consts.contains_key(&v.id)
            {
                consts.insert(v.id, self.weight(weight, *offset, shape, strides));
            }
        }
        let mut states = HashMap::new();
        for t in &graph.tensors {
            if let Kind::State(name) = &t.kind {
                if !self.states.contains_key(name) {
                    let b = self.buffer(t.len);
                    self.states.insert(name.clone(), b);
                }
                let b = &self.states[name];
                ensure!(b.size() as usize >= t.len * self.size(), "the state {name} was smaller in another graph");
                states.insert(name.clone(), b.clone());
            }
        }
        let params = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: (graph.nodes.len() * 3 * PARAMS).max(PARAMS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut m = Making { graph: &graph, plan, slots, inputs, consts, states, params, passes: Vec::new() };
        for node in &graph.nodes {
            self.node(&mut m, node)?;
        }
        let Making { plan, slots, inputs, params, passes, .. } = m;
        let mut all = vec![0u32; passes.len() * PARAMS / 4];
        for (room, pass) in all.as_chunks_mut::<{ PARAMS / 4 }>().0.iter_mut().zip(&passes) {
            room[..pass.params.len()].copy_from_slice(&pass.params);
        }
        self.queue.write_buffer(&params, 0, bytemuck::cast_slice(&all));
        let size: usize = graph.outputs.iter().map(|v| (v.len() * self.size()).next_multiple_of(8)).sum();
        let mut jobs = vec![0..0];
        let mut work = 0;
        for (i, p) in passes.iter().enumerate() {
            let last = jobs.last_mut().expect("there is one");
            if work + p.work > JOB && last.end > last.start {
                jobs.push(i..i + 1);
                work = p.work;
            } else {
                last.end = i + 1;
                work += p.work;
            }
        }
        let answer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("answer"),
            size: (size + 4 * jobs.len()).next_multiple_of(8) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.programs.push(Program { graph, plan, passes, jobs, params, slots, inputs, answer });
        Ok(self.programs.len() - 1)
    }

    fn run(&mut self, program: usize, step: usize, inputs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        self.runs = self.runs.wrapping_add(1);
        self.queue.write_buffer(&self.mark, 0, &self.runs.to_le_bytes());
        let p = &self.programs[program];
        ensure!(inputs.len() == p.inputs.len(), "the network takes {} inputs", p.inputs.len());
        let began = std::time::Instant::now();
        let mut room = Vec::new();
        for ((v, b), id) in inputs.iter().zip(&p.inputs).zip(&p.graph.inputs) {
            ensure!(v.len() == p.graph.tensors[*id].len, "an input of {} values", p.graph.tensors[*id].len);
            self.queue.write_buffer(b, 0, self.pack(v, &mut room));
        }
        for (i, pass) in p.passes.iter().enumerate().filter(|(_, p)| !p.moves.is_empty()) {
            let mut numbers = pass.params.clone();
            for (at, by) in &pass.moves {
                numbers[*at] += by * step as u32;
            }
            self.queue.write_buffer(&p.params, (i * PARAMS) as u64, bytemuck::cast_slice(&numbers));
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        let stamps = self.profile.then(|| {
            self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: (p.passes.len() as u32 + 1).min(4096),
            })
        });
        let marks = p.answer.size() - (4 * p.jobs.len() as u64).next_multiple_of(8);
        for (k, job) in p.jobs.iter().enumerate() {
            if k > 0 {
                enc.copy_buffer_to_buffer(&self.mark, 0, &p.answer, marks + 4 * (k as u64 - 1), 4);
                self.queue.submit([std::mem::replace(&mut enc, self.device.create_command_encoder(&Default::default())).finish()]);
            }
            let mut pass = enc.begin_compute_pass(&Default::default());
            for (i, d) in p.passes.iter().enumerate().take(job.end).skip(job.start) {
                if let Some(q) = &stamps
                    && i < 4095
                {
                    pass.write_timestamp(q, i as u32);
                }
                pass.set_pipeline(&d.pipeline);
                pass.set_bind_group(0, &d.group, &[]);
                pass.dispatch_workgroups(d.size[0], d.size[1], d.size[2]);
            }
            if let Some(q) = &stamps
                && k + 1 == p.jobs.len()
            {
                pass.write_timestamp(q, (p.passes.len() as u32).min(4095));
            }
        }
        let mut at = 0;
        for v in &p.graph.outputs {
            let bytes = (v.len() * self.size()).next_multiple_of(4) as u64;
            let from = (v.offset * self.size()) as u64;
            ensure!(from.is_multiple_of(4), "an output that starts inside a word");
            enc.copy_buffer_to_buffer(&p.slots[p.plan.slot[v.id]], from, &p.answer, at, bytes);
            at += bytes.next_multiple_of(8);
        }
        enc.copy_buffer_to_buffer(&self.mark, 0, &p.answer, marks + 4 * (p.jobs.len() as u64 - 1), 4);
        let times = stamps.map(|q| {
            let size = q.count() as u64 * 8;
            let make = |usage| self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false });
            let a = make(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let b = make(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
            enc.resolve_query_set(&q, 0..q.count(), &a, 0);
            enc.copy_buffer_to_buffer(&a, 0, &b, 0, size);
            b
        });
        self.queue.submit([enc.finish()]);
        let given = began.elapsed();
        let read = |b: &wgpu::Buffer| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::channel();
            b.map_async(wgpu::MapMode::Read, .., move |r| {
                let _ = tx.send(r);
            });
            self.device.poll(wgpu::PollType::wait_indefinitely())?;
            rx.recv()??;
            Ok(())
        };
        read(&p.answer)?;
        let mut out = Vec::with_capacity(p.graph.outputs.len());
        {
            let data = p.answer.get_mapped_range(..)?;
            let done = data[marks as usize..].as_chunks::<4>().0.iter().take(p.jobs.len()).all(|m| u32::from_le_bytes(*m) == self.runs);
            if !done {
                drop(data);
                p.answer.unmap();
                bail!("the graphics card broke off the work before it was done: try again when it is less busy, or with MK_NN=cpu");
            }
            let mut at = 0;
            for v in &p.graph.outputs {
                let bytes = v.len() * self.size();
                let part = &data[at..at + bytes];
                out.push(if self.half {
                    part.as_chunks::<2>().0.iter().map(|b| full(u16::from_le_bytes(*b))).collect()
                } else {
                    bytemuck::pod_collect_to_vec(part)
                });
                at += bytes.next_multiple_of(8);
            }
        }
        p.answer.unmap();
        if let Some(b) = times {
            read(&b)?;
            let data = b.get_mapped_range(..)?;
            let t: Vec<u64> = bytemuck::pod_collect_to_vec(&data);
            let tick = self.queue.get_timestamp_period() as f64 / 1e6;
            let mut by: HashMap<String, (usize, f64)> = HashMap::new();
            for (w, d) in t.windows(2).zip(&p.passes) {
                let e = by.entry(format!("{} {:?} {:?}", d.label, d.size, &d.params[..4])).or_default();
                *e = (e.0 + 1, e.1 + w[1].saturating_sub(w[0]) as f64 * tick);
            }
            let mut by: Vec<_> = by.into_iter().collect();
            by.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            eprintln!("handing over {:.2} ms, all {:.2} ms", given.as_secs_f64() * 1e3, began.elapsed().as_secs_f64() * 1e3);
            eprintln!("{:.2} ms in {} dispatches", t.last().unwrap().saturating_sub(t[0]) as f64 * tick, p.passes.len());
            for (name, (n, ms)) in by.iter().take(25) {
                eprintln!("  {ms:8.3} ms {n:4} x {name}");
            }
        }
        Ok(out)
    }

    fn clear(&mut self) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        for b in self.states.values() {
            enc.clear_buffer(b, 0, None);
        }
        self.queue.submit([enc.finish()]);
    }
}
