//! A formula gives on the processor what the language gives, and on the card what it gives on the processor.
use mk_shape::formula::cpu::{Feed, Loop};
use mk_shape::formula::{self, Formula, wgsl};
use mk_shape::lang::{Bare, Engine};

/// Points the functions are asked at: (p, n, t), some on whole numbers and on 0.
const POINTS: &str = "
import_free = [(-1.0, 0.0, 0.5), (0.0, 0.0, 0.0), (2.0, -3.0, 1.0), (0.31, 0.77, -0.42), (-2.6, 1.9, 0.08)]
pts = import_free + [(math.sin(i * 1.7) * 2.5, math.cos(i * 2.3) * 2.5, math.sin(i * 0.9 + 1.0) * 1.5) for i in range(60)]
";

/// Functions the language can run as well.
const CASES: &[(&str, &str)] = &[
    ("arithmetic", "f = lambda p, t: (p * 2 - 1) / 3 + t * np.array([1, 0, 0.5])"),
    ("whole", "f = lambda p: p[0] % 0.7 + p[1] // 0.3 + (-p[2]) % -0.4 + abs(p[0]) ** 1.5 + p[1] ** 3"),
    ("rounding", "f = lambda p: round(p[0]) + round(p[1] * 2) * 10 + int(p[2] * 3) * 100 + math.floor(p[0]) - math.ceil(p[1])"),
    ("choice", "f = lambda p: 1.0 if p[0] > 0 and p[1] < 0.5 or not p[2] < 0 else p[0] * 2"),
    ("chain", "f = lambda p: float(-1 < p[0] <= 1) + 2 * float(p[1] == 0)"),
    (
        "ways out",
        "
def f(p, t):
    x, *rest = p
    if x < -1:
        return x * t
    for i in range(6):
        if i == 1:
            continue
        x += rest[0] * 0.1
        if x > 1:
            break
        x = x + 0.25
    else:
        x -= 10
    if rest[1] > 0:
        return x
    y = x * 2
    return y + 1
",
    ),
    (
        "inner",
        "
k = {'a': 3.0, 'b': [1, 2, 4]}
def wave(x, high=0.5, *, by=2.0):
    return high * math.sin(x * by)
def f(p):
    def add(a, b=k['a']):
        return a + b + scale
    scale = 2
    return 0
def f(p, t=1.0):
    scale = 2
    add = lambda a, b=k['a']: a + b * scale
    return wave(p[0], by=3) + wave(p[1], 0.25) + add(p[2]) + sum(w * p[1] for w in k['b'][::-1]) + max(p[0], p[1], 0.2)
",
    ),
    ("vectors", "f = lambda p: np.cross(p, np.array([0.2, 1, -0.4])) + np.where(p > 0, p, -p) * np.dot(p, p) + np.clip(p, -0.5, 0.5)"),
    ("matrix", "m = np.array([[0.8, 0.6, 0], [-0.6, 0.8, 0], [0, 0, 1.5]])\nf = lambda p: m @ p + p @ m"),
    (
        "numpy's ways",
        "
m = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.5]])
xs, ys = [-1.0, -0.2, 0.0, 0.31, 2.0], [0.5, 3.0, -1.0, 2.0, 7.0]
def f(p):
    x, y, z = np.asarray(p).T
    q = np.array([p, p * 2])
    a = p[..., 0] + 10 * p[..., :2][1] + q[..., 2][1] + q[1, ..., 0] + m[..., 1][0] + m[:, 2][1] * z + q[:, 1][0] + m.T[2][1] + q.T[0, 1]
    return np.array([a, np.interp(x, xs, ys), np.interp(p, xs, ys)[1] + y])
",
    ),
    (
        "numpy's ways of putting together",
        "
near = np.array([[0.0, 0.0, 0.0], [1.0, 0.5, 0.2], [-1.0, 2.0, 0.1]])
def f(p):
    a, b = np.stack([p, p * 2], -1)[1], np.stack([p[0], p[2]]) + np.r_[p[1], 1.0]
    return np.concatenate([np.array([a[0] - a[1]]), b[:1] * b[1], np.array([min(np.linalg.norm(p - q) for q in near)])])
",
    ),
    ("angles", "f = lambda p: math.atan2(p[1], p[0]) + math.hypot(p[0], p[1]) + np.sqrt(p[2] * p[2]) + np.exp(-p[0] * p[0])"),
];

/// Functions only a formula has a noise and a mix for.
const OWN: &[&str] = &[
    "f = lambda p: mix('rose', (0.9, 0.9, 0.8), smoothstep(-0.2, 0.3, noise(p * 7)))",
    "f = lambda p, t: fbm(p * 3 + t, 5)",
    "f = lambda p: normalize(p) * fract(length(p) * 4) + step(0.5, p.x)",
    "
def f(p):
    d = 9.0
    c = np.floor(p * 4)
    for i in range(-1, 2):
        for j in range(-1, 2):
            q = c + np.array([i, j, 0])
            o = np.array([noise(q * 1.37 + 0.5), noise(q * 1.71 + 7.5), 0])
            d = min(d, length(p * 4 - q - o))
    return [d, d * d, [3, 5, 8, 13][int(abs(p.y)) % 4]]
",
];

fn compile(source: &str, run_too: bool) -> (Formula, Vec<[f64; 3]>, Option<Vec<f64>>) {
    let takes_time = source.contains("f(p, t") || source.contains("lambda p, t");
    let args = if takes_time { "np.array(q), 1.25" } else { "np.array(q)" };
    let mut text = format!("{POINTS}{source}\n");
    if run_too {
        text += &format!("out = np.concatenate([np.ravel(np.array(f({args}), dtype=float)) for q in pts])\n");
    }
    let mut engine = Engine::new();
    let run = engine.run(&text, "case.shape", &[], &mut Bare).unwrap_or_else(|e| panic!("{e}\n{source}"));
    let rose = |n: &str| (n == "rose").then_some([0.6, 0.1, 0.2]);
    let f = formula::of(run.name("f").unwrap(), &["p", "n", "uv", "t"], &[1, 3], &rose)
        .unwrap_or_else(|e| panic!("{e}\n{source}"));
    let points = run.name("pts").unwrap().rows::<3>("pts").unwrap();
    let out = run_too.then(|| run.name("out").unwrap().numbers("out").unwrap());
    (f, points, out)
}

fn on_processor(f: &Formula, points: &[[f64; 3]]) -> Vec<f64> {
    let feeds: Vec<Feed> = f
        .inputs
        .iter()
        .map(|n| match &**n {
            "t" => Feed::Same(1.25),
            n => Feed::Each { data: points.as_flattened(), from: n[2..].parse().unwrap(), step: 3 },
        })
        .collect();
    let mut out = vec![0.0; points.len() * f.outputs.len()];
    Loop::new(f).run(&feeds, &mut out);
    out
}

/// The same on the graphics card.
fn on_card(card: &(wgpu::Device, wgpu::Queue), f: &Formula, points: &[[f64; 3]]) -> Vec<f64> {
    let (device, queue) = card;
    let args: Vec<String> = f
        .inputs
        .iter()
        .map(|n| if n == "t" { "1.25".into() } else { format!("points[i * 3u + {}u]", &n[2..]) })
        .collect();
    let code = format!(
        "@group(0) @binding(0) var<storage, read> points: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<vec4f>;
{}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {{
  let i = id.x;
  out[i] = f({});
  out[i].w += points[0] * 0.0;
}}",
        wgsl::function(f, "f"),
        args.join(", ")
    );
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(code.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: None,
        compilation_options: Default::default(),
        cache: None,
    });
    let numbers: Vec<f32> = points.as_flattened().iter().map(|v| *v as f32).collect();
    let size = points.len() as u64 * 16;
    let buffer = |size: u64, usage| {
        device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
    };
    let given = buffer(numbers.len() as u64 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    let made = buffer(size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let back = buffer(size, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    queue.write_buffer(&given, 0, bytemuck::cast_slice(&numbers));
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: given.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: made.as_entire_binding() },
        ],
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(points.len() as u32, 1, 1);
    }
    enc.copy_buffer_to_buffer(&made, 0, &back, 0, size);
    queue.submit([enc.finish()]);
    back.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let data = back.slice(..).get_mapped_range().unwrap();
    let all: &[f32] = bytemuck::cast_slice(&data);
    all.chunks(4).flat_map(|v| v[..f.outputs.len()].iter().map(|v| f64::from(*v))).collect()
}

fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| (a - b).abs() / b.abs().max(1.0)).fold(0.0, |w, d| if d <= w { w } else { d })
}

#[test]
fn as_the_language() {
    for (name, source) in CASES {
        let (f, points, want) = compile(source, true);
        let off = worst(&on_processor(&f, &points), &want.unwrap());
        assert!(off < 1e-12, "{name}: {off:e} away");
    }
}

#[test]
fn as_on_the_card() {
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("no graphics card here: not checked");
        return;
    };
    let card = pollster::block_on(adapter.request_device(&Default::default())).unwrap();
    // a step falls elsewhere where a point is on it and the card rounds: keep off whole numbers
    for source in CASES.iter().map(|c| c.1).chain(OWN.iter().copied()) {
        let (f, mut points, _) = compile(source, false);
        points.retain(|p| p.iter().all(|v| (v * 40.0 - (v * 40.0).round()).abs() > 1e-3));
        assert!(points.len() > 40);
        let off = worst(&on_card(&card, &f, &points), &on_processor(&f, &points));
        assert!(off < 1e-3, "{off:e} away\n{source}");
    }
}

/// `[:, 0]` of the point itself: the point as one of an array of points.
#[test]
fn a_point_is_read_as_an_array_of_points() {
    let (many, points, _) = compile("f = lambda p: np.hypot(p[:, 0], p[:, 1]) * 2 + p[:, 2]", false);
    let (one, ..) = compile("f = lambda p: np.hypot(p[0], p[1]) * 2 + p[2]", false);
    assert_eq!(on_processor(&many, &points), on_processor(&one, &points));
    let (many, ..) = compile("def f(p):\n    q = np.c_[p[:, :2] * 2, p[:, 2]]\n    return np.stack([q[..., 0], q[:, 1], q[:, 2]], 1) + np.column_stack([p[:, 2], p[:, 2], p[:, 0]])", false);
    let (one, ..) = compile("f = lambda p: np.array([p[0] * 2 + p[2], p[1] * 2 + p[2], p[2] + p[0]])", false);
    assert_eq!(on_processor(&many, &points), on_processor(&one, &points));
}

#[test]
fn mistakes_say_what_to_write() {
    let said = |source: &str| {
        let run = Engine::new().run(source, "case.shape", &[], &mut Bare).unwrap();
        let e = formula::of(run.name("f").unwrap(), &["p", "t"], &[1], &|_| None).unwrap_err();
        assert_eq!(e.at.first().map(|p| p.file.as_str()), Some("case.shape"), "{e}");
        e.to_string()
    };
    for (source, words) in [
        ("def f(p):\n    for i in range(int(p[0])):\n        pass\n    return 1", "cannot depend on the point"),
        ("def f(p):\n    if p[0] > 0:\n        return 1", "returns nothing for some points"),
        ("f = lambda p: smoothstp(0, 1, p[0])", "smoothstep"),
        ("f = lambda q: q[0]", "has no q"),
        ("f = lambda p: (1, 2, 3) * p[0]", "np.array"),
        ("f = lambda p: p", "3 numbers"),
        ("def f(p):\n    a = 1 if p[0] > 0 else (1, 2)\n    return a", "one side is"),
    ] {
        let e = said(source);
        assert!(e.contains(words), "{source}\nsays: {e}");
    }
}

/// `cargo test --release -p mk-shape --test formula -- --ignored --nocapture`
#[test]
#[ignore = "a measurement"]
fn speed() {
    for source in [CASES[7].1, OWN[1], OWN[3]] {
        let begun = std::time::Instant::now();
        let (f, points, _) = compile(source, false);
        let made = begun.elapsed();
        let many: Vec<[f64; 3]> = points.iter().cycle().take(1_000_000).copied().collect();
        on_processor(&f, &many[..1000]);
        let begun = std::time::Instant::now();
        std::hint::black_box(on_processor(&f, &many));
        println!("{} operations, made in {made:.1?}: a million points in {:.1?}", f.ops.len(), begun.elapsed());
    }
}
