//! The cut-out paper look finished on the GPU (cutout.rs says what and how; shaders/cutout.wgsl draws it): a vector
//! job's passes in, the frame's 8-bit RGBA out. The lit mask is opened and closed over the passes, the scissors' cut
//! warps the box round the figure (noting per 16 x 16 tile which pieces it holds), then the figure's shadow and rim (its
//! mask grown a bit a pixel) and the pieces: every piece's mask grown and its colours carried out over the margin step
//! by step as cutout._spread carries them, then every piece's shadow boxed, all pieces' tiles in one dispatch each (a
//! tile the piece fills or that no step reaches done at once), then every pixel lays the pieces over it far to near
//! (lay_compose); and the box is boxed down to the frame with the type laid over it.

use std::collections::BTreeMap;

use anyhow::{Context, Result, anyhow, bail};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::cutout::{Finish, Laying, Noise, PAD, Palette, PassStats, Passes, Piece, Plan, Round, SCALE, Streams, fibres, unit};
use crate::gpu::Gpu;

const WGSL: &str = include_str!("shaders/cutout.wgsl");
const PACK_WGSL: &str = include_str!("shaders/look_pack.wgsl");
const BINDINGS: u32 = 33;
const UNIFORM: u32 = 0;
/// The bindings the shader writes.
const WRITTEN: [u32; 15] = [10, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 29, 30, 31];
const WRITTEN_OUT: u32 = 25;
/// _spread's order of a step: from the left, the right, above, below.
const SPREAD: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FrameGpu {
    bg: [f32; 4],
    rim: [f32; 4],
    shc: [f32; 4],
    size: [u32; 4],
    bbox: [u32; 4],
    misc: [u32; 4],
    misc2: [u32; 4],
    fl: [f32; 4],
    misc3: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct Op {
    win: [u32; 4],
    a: [i32; 4],
    b: [i32; 4],
    f: [f32; 4],
}

struct Pipes {
    lit: wgpu::ComputePipeline,
    paper_sheet: wgpu::ComputePipeline,
    warp: wgpu::ComputePipeline,
    pic_init: wgpu::ComputePipeline,
    mask_init: wgpu::ComputePipeline,
    dil_square: wgpu::ComputePipeline,
    dil_cross: wgpu::ComputePipeline,
    spread: wgpu::ComputePipeline,
    cast: wgpu::ComputePipeline,
    blur: wgpu::ComputePipeline,
    figure: wgpu::ComputePipeline,
    piece: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
    fig_grow: wgpu::ComputePipeline,
    fig_unpack: wgpu::ComputePipeline,
}

/// The pieces laid all at once (cutout.wgsl lay_grow, lay_cast, lay_compose: `by_tiles`).
struct LayPipes {
    bgl: wgpu::BindGroupLayout,
    grow: wgpu::ComputePipeline,
    cast: wgpu::ComputePipeline,
    compose: wgpu::ComputePipeline,
}

/// A piece as the laying by tiles reads it (cutout.wgsl LayPiece).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LayPiece {
    win: [u32; 4],
    gt: [u32; 4],
    info: [i32; 4],
    paper: [u32; 4],
}

/// What lay_grow, lay_cast and lay_compose take (`lay_tables`).
struct LayTables {
    pieces: Vec<LayPiece>,
    /// lay_grow's entries, then lay_cast's: (piece, tile x, tile y, slot).
    entries: Vec<[u32; 4]>,
    ngrow: u32,
    ncast: u32,
    /// Per tile of the box: offsets, then (piece, shadow slot or NONE) pairs.
    list: Vec<u32>,
}

/// The slots of lay_grow's and lay_cast's tiles, grown to the most seen.
struct LayBufs {
    gslots: u64,
    cslots: u64,
    gmask: wgpu::Buffer,
    gsrc: wgpu::Buffer,
    cshadow: wgpu::Buffer,
    /// What each grown-mask and shadow slot holds (cutout.wgsl EMPTY, FULL, MIXED).
    gflag: wgpu::Buffer,
    cflag: wgpu::Buffer,
    /// The depth each shadow slot's caster carries there, boxed as the shadow is (a look that tucks): room for `dslots`.
    dslots: u64,
    cdepth: wgpu::Buffer,
}

/// cutout.wgsl's regions round a tile: lay_grow's growth and spread (128 px a side, the spread's 48), lay_cast's blur
/// (48): a wider plan is laid step by step (the same picture).
fn by_tiles(plan: &Plan) -> bool {
    let reach = plan.grow.map_or(0, |r| r.square + r.steps);
    reach + plan.spread_steps <= 56 && plan.spread_steps <= 16 && plan.piece_cast.is_none_or(|c| c.r <= 8)
}

/// The tiles (first x, first y, last x, last y) a box-pixel rectangle (x0, y0, x1, y1, end excluded) touches.
fn tiles_of(r: [i64; 4]) -> Option<[i64; 4]> {
    (r[0] < r[2] && r[1] < r[3]).then(|| [r[0] >> 4, r[1] >> 4, (r[2] - 1) >> 4, (r[3] - 1) >> 4])
}

fn clip(r: [i64; 4], w: [i64; 4]) -> [i64; 4] {
    [r[0].max(w[0]), r[1].max(w[1]), r[2].min(w[2]), r[3].min(w[3])]
}

/// Rectangle `r` (inside window `w`) moved by `d`, a side on the window's side held out to it: what the shader's `hold`
/// repeats from the window's border line into what comes in from past it.
fn moved(r: [i64; 4], d: [i64; 2], w: [i64; 4]) -> [i64; 4] {
    let lo = |i: usize| if r[i] <= w[i] { w[i] } else { r[i] + d[i] };
    let hi = |i: usize| if r[i + 2] >= w[i + 2] { w[i + 2] } else { r[i + 2] + d[i] };
    clip([lo(0), lo(1), hi(0), hi(1)], w)
}

/// The pieces' tables for the laying by tiles from the boxes the cut left them (`boxes`: per group x0, y0, x1, y1,
/// inclusive, box pixels; x0 > x1: none): each piece's window as the step-by-step laying takes it, the tiles its grown
/// mask covers (its box and the growth's reach) and those its picture can change (that mask lifted, and its shadow:
/// the lifted mask shifted and boxed 2 r each way), inside the window.
fn lay_tables(plan: &Plan, boxes: &[u32], bw: usize, bh: usize) -> LayTables {
    const NONE: u32 = u32::MAX;
    let (ntx, nty) = (bw.div_ceil(16), bh.div_ceil(16));
    let reach = plan.grow.map_or(0, |r| (r.square + r.steps) as i64);
    let m = plan.margin as i64;
    let (mut pieces, mut grow, mut casts) = (Vec::new(), Vec::<[u32; 4]>::new(), Vec::<[u32; 4]>::new());
    // each piece's span of tiles and shadow tiles, counted per tile, then laid out tile by tile in the pieces' order
    // (no list a tile: a count and a prefix sum)
    let mut spans: Vec<(u32, [i64; 4], Option<[i64; 4]>, u32)> = Vec::new();
    let mut count = vec![0u32; ntx * nty];
    for pc in &plan.pieces {
        let g = pc.group as usize;
        let b = &boxes[4 * g..4 * g + 4];
        if b[0] > b[2] {
            continue;
        }
        let (x0, y0, x1, y1) = (b[0] as i64, b[1] as i64, b[2] as i64, b[3] as i64);
        let win = [(x0 - m).max(0), (y0 - m).max(0), (x1 + m + 1).min(bw as i64), (y1 + m + 1).min(bh as i64)];
        let grown = clip([x0 - reach, y0 - reach, x1 + reach + 1, y1 + reach + 1], win);
        let Some(gt) = tiles_of(grown) else { continue };
        let k = pieces.len() as u32;
        let gfirst = grow.len() as u32;
        for ty in gt[1]..=gt[3] {
            for tx in gt[0]..=gt[2] {
                let slot = grow.len() as u32;
                grow.push([k, tx as u32, ty as u32, slot]);
            }
        }
        let lifted = moved(grown, [pc.lift[0] as i64, pc.lift[1] as i64], win);
        let colour = tiles_of(lifted);
        let shadow = plan.piece_cast.and_then(|c| {
            let (s, r) = (moved(lifted, [c.dx as i64, c.dy as i64], win), 2 * c.r as i64);
            tiles_of(clip([s[0] - r, s[1] - r, s[2] + r, s[3] + r], win))
        });
        let cfirst = casts.len() as u32;
        if let Some(st) = shadow {
            for ty in st[1]..=st[3] {
                for tx in st[0]..=st[2] {
                    let slot = casts.len() as u32;
                    casts.push([k, tx as u32, ty as u32, slot]);
                }
            }
        }
        let span = match (colour, shadow) {
            (Some(a), Some(b)) => Some([a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]),
            (a, b) => a.or(b),
        };
        if let Some(u) = span {
            for ty in u[1]..=u[3] {
                for tx in u[0]..=u[2] {
                    count[ty as usize * ntx + tx as usize] += 1;
                }
            }
            spans.push((k, u, shadow, cfirst));
        }
        pieces.push(LayPiece {
            win: win.map(|v| v as u32),
            gt: [gt[0] as u32, gt[1] as u32, (gt[2] - gt[0] + 1) as u32, (gt[3] - gt[1] + 1) as u32],
            info: [g as i32, pc.lift[0], pc.lift[1], gfirst as i32],
            paper: [pc.paper[0], pc.paper[1], 0, 0],
        });
    }
    let total: usize = count.iter().map(|&c| c as usize).sum();
    let head = count.len() + 1;
    let mut list = vec![0u32; head + 2 * total];
    let mut at = 0u32;
    for (t, &c) in count.iter().enumerate() {
        list[t] = at;
        at += c;
    }
    list[count.len()] = at;
    let mut next: Vec<u32> = list[..count.len()].to_vec();
    for (k, u, shadow, cfirst) in spans {
        for ty in u[1]..=u[3] {
            for tx in u[0]..=u[2] {
                let cs = match shadow {
                    Some(st) if tx >= st[0] && tx <= st[2] && ty >= st[1] && ty <= st[3] => {
                        cfirst + ((ty - st[1]) * (st[2] - st[0] + 1) + tx - st[0]) as u32
                    }
                    _ => NONE,
                };
                let t = ty as usize * ntx + tx as usize;
                let i = head + 2 * next[t] as usize;
                list[i] = k;
                list[i + 1] = cs;
                next[t] += 1;
            }
        }
    }
    let (ngrow, ncast) = (grow.len() as u32, casts.len() as u32);
    grow.append(&mut casts);
    LayTables { pieces, entries: grow, ngrow, ncast, list }
}

/// The background's sheet, kept while the passes' size and the seed stay.
struct Sheet {
    key: (usize, usize, u64),
    grid: wgpu::Buffer,
    axes: wgpu::Buffer,
    descs: Vec<[u32; 4]>,
}

/// Scratch buffers, grown to the largest frame seen.
struct Scratch {
    pass: u64,
    cap: u64,
    tcap: u64,
    frame: u64,
    /// Words of the box's tiles' summaries (warp: tuni a word a tile, tpres misc2.w words a tile).
    tiles: u64,
    /// The room a look that tucks needs laid step by step (the shadows' carried depth, the places and their depths):
    /// 0 until one does.
    wcap: u64,
    lit: wgpu::Buffer,
    wsrc: wgpu::Buffer,
    pw: wgpu::Buffer,
    texf: wgpu::Buffer,
    pic: wgpu::Buffer,
    mask: wgpu::Buffer,
    src: wgpu::Buffer,
    stamp: wgpu::Buffer,
    sbuf: wgpu::Buffer,
    wbuf: wgpu::Buffer,
    top: wgpu::Buffer,
    ztop: wgpu::Buffer,
    out8: wgpu::Buffer,
    read: wgpu::Buffer,
    tuni: wgpu::Buffer,
    tpres: wgpu::Buffer,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
struct PackGpu {
    width: u32,
    height: u32,
    ids: u32,
    round: u32,
    groups: u32,
    pad: [u32; 3],
}

/// look_pack.wgsl's pipelines.
struct PackPipes {
    bgl: wgpu::BindGroupLayout,
    count: wgpu::ComputePipeline,
    hist: wgpu::ComputePipeline,
    select: wgpu::ComputePipeline,
    ids: wgpu::ComputePipeline,
    bytes1: wgpu::ComputePipeline,
    bytes3: wgpu::ComputePipeline,
    depth: wgpu::ComputePipeline,
}

/// A job's passes handed to the cut-out on the GPU, in the layouts cutout.wgsl reads (the bytes a pass file holds, in
/// words: ids u16, shade one byte, tex three, type RGBA at the frame's size), and the plan's numbers found from them
/// (look_pack.wgsl), grown to the largest passes seen.
struct Hand {
    /// The passes' pixels and the groups the buffers hold room for.
    pixels: u64,
    groups: u64,
    idb: wgpu::Buffer,
    shadeb: wgpu::Buffer,
    texb: wgpu::Buffer,
    typeb: wgpu::Buffer,
    idinfo: wgpu::Buffer,
    stats: wgpu::Buffer,
    stats_read: wgpu::Buffer,
    hist: wgpu::Buffer,
    rest: wgpu::Buffer,
    /// This job's: the passes' size, its id table's entries and groups, whether it has tex and type passes.
    w: usize,
    h: usize,
    ids: usize,
    ngroups: usize,
    has_tex: bool,
    has_type: bool,
    /// Whether this job's look tucks: its depth pass is handed over too (`depthb`, room for `dpixels`).
    tuck: bool,
    depthb: wgpu::Buffer,
    dpixels: u64,
}

pub struct CutoutKit {
    bgl: wgpu::BindGroupLayout,
    pipes: Pipes,
    lay: LayPipes,
    lay_bufs: Option<LayBufs>,
    pack: PackPipes,
    frame: wgpu::Buffer,
    units: wgpu::Buffer,
    sheet: Option<Sheet>,
    scratch: Option<Scratch>,
    /// Two jobs' passes: each job takes the other slot from the job before (`begin`), so the next job's passes may be
    /// drawn and handed over while this one's cut-out is still to come.
    hands: [Option<Hand>; 2],
    slot: usize,
    steps: BTreeMap<u64, Vec<u32>>,
    /// The noise fields' draws, kept per seed (cutout.rs Streams).
    streams: Streams,
    /// GPU timestamps of the cut's stages (`cut.lit`, `cut.sheet`, `cut.warp`, `cut.pic`) and the laying's (`lay.figure`,
    /// `lay.pieces`, `lay.frame`) with MKR_LOOK_TIMES=1 (looks_gpu.rs adds them to the report's `looks.phases`).
    pub(crate) times: Option<crate::looks_gpu::LookTimes>,
}

/// A job's cut-out planned and cut (`plan_hand`): its pieces still to lay once the cut's boxes are read (`lay_hand`).
pub struct Planned {
    plan: Plan,
    w: usize,
    h: usize,
    bg: wgpu::BindGroup,
    rim: bool,
    shadow: bool,
    tuck: bool,
    /// The frame's bytes and where they are read back (the scratch's when planned: a later plan may grow it).
    out8: wgpu::Buffer,
    read: wgpu::Buffer,
    /// The pieces' boxes read back, the cut's submission and their entries (none without a figure).
    boxes: Option<(wgpu::Buffer, wgpu::SubmissionIndex, usize)>,
}

/// A job's cut-out laid (`lay_hand`): its frame to read back once its submission is done (`out_hand`), and its pieces as
/// laid with their cut's boxes (in the figure's box at `at`, the passes' pixels), for `order`.
pub struct Laid {
    /// The frame handed over on the GPU instead of read back (output::Writer::hand).
    pub handed: Option<crate::output::Handed>,
    read: wgpu::Buffer,
    index: wgpu::SubmissionIndex,
    fw: usize,
    fh: usize,
    pieces: Vec<Piece>,
    boxes: Vec<u32>,
    at: [u32; 2],
}

impl Laid {
    /// The submission that draws the frame.
    pub fn index(&self) -> wgpu::SubmissionIndex {
        self.index.clone()
    }

    /// The pieces far to near as they were laid (cutout.rs `Laying`), each with its cut's box in the frame's pixels.
    pub fn order(&self) -> Vec<Laying> {
        let s = SCALE as u32;
        self.pieces.iter().map(|pc| {
            let g = pc.group as usize;
            let b = self.boxes.get(4 * g..4 * g + 4).filter(|b| b[0] <= b[2]);
            let [x, y] = self.at;
            Laying(pc.group, pc.median, pc.nearer, pc.count,
                   b.map(|b| [(x + b[0]) / s, (y + b[1]) / s, (x + b[2]) / s, (y + b[3]) / s]))
        }).collect()
    }
}

fn layout_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    let ty = if binding == UNIFORM {
        wgpu::BufferBindingType::Uniform
    } else {
        wgpu::BufferBindingType::Storage { read_only: !(WRITTEN.contains(&binding) || binding == WRITTEN_OUT) }
    };
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

pub(crate) fn buffer(device: &wgpu::Device, label: &str, size: u64, extra: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16).next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
        mapped_at_creation: false,
    })
}

/// A storage buffer holding `bytes` (padded to whole words, at least 16 bytes).
pub(crate) fn upload(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let mut data = bytes.to_vec();
    data.resize(data.len().max(16).next_multiple_of(4), 0);
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents: &data, usage: wgpu::BufferUsages::STORAGE })
}

/// Noise fields packed for the shader: their grids one after another, then each one's row and column tables (cell,
/// weight bits), and per field (grid offset, grid columns, row table, column table).
fn pack(fields: &[&Noise]) -> (Vec<f32>, Vec<[u32; 2]>, Vec<[u32; 4]>) {
    let (mut grid, mut axes, mut descs) = (Vec::new(), Vec::new(), Vec::new());
    for n in fields {
        let g = grid.len() as u32;
        grid.extend_from_slice(&n.grid);
        let ys = axes.len() as u32;
        axes.extend(n.ys.iter().map(|&(i, w)| [i, w.to_bits()]));
        let xs = axes.len() as u32;
        axes.extend(n.xs.iter().map(|&(i, w)| [i, w.to_bits()]));
        descs.push([g, n.cols as u32, ys, xs]);
    }
    (grid, axes, descs)
}

fn colour(c: [f64; 3]) -> [f32; 4] {
    [c[0] as f32, c[1] as f32, c[2] as f32, 1.0]
}

/// Workgroups of 16 x 16 over a window.
fn dispatch(pass: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, op: &Op) {
    let (w, h) = (op.win[2].saturating_sub(op.win[0]), op.win[3].saturating_sub(op.win[1]));
    if w == 0 || h == 0 {
        return;
    }
    pass.set_pipeline(pipe);
    pass.set_immediates(0, bytemuck::bytes_of(op));
    pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
}

/// A workgroup an entry of the lay tables, entries `first` .. `first + n` (cutout.wgsl lay_entry: 32768 a row).
fn dispatch_entries(pass: &mut wgpu::ComputePass, pipe: &wgpu::ComputePipeline, first: u32, n: u32, mut op: Op) {
    if n == 0 {
        return;
    }
    op.win = [first, first + n, 0, 0];
    pass.set_pipeline(pipe);
    pass.set_immediates(0, bytemuck::bytes_of(&op));
    pass.dispatch_workgroups(n.min(32768), n.div_ceil(32768), 1);
}

fn op(win: [usize; 4]) -> Op {
    Op { win: win.map(|v| v as u32), ..Default::default() }
}

/// Grow the mask in half `cur` by `round` inside `win`; the half that holds the result.
fn dilate(pass: &mut wgpu::ComputePass, pipes: &Pipes, win: [usize; 4], round: Round, mut cur: i32) -> i32 {
    if round.square > 0 {
        for axis in 0..2 {
            dispatch(pass, &pipes.dil_square, &Op { a: [round.square as i32, axis, cur, 0], ..op(win) });
            cur = 1 - cur;
        }
    }
    for _ in 0..round.steps {
        dispatch(pass, &pipes.dil_cross, &Op { a: [0, 0, cur, 0], ..op(win) });
        cur = 1 - cur;
    }
    cur
}

/// Cast the shadow of the mask in half `cur` lifted by `lift` into the blur buffer's first half, boxed `r` px; with a
/// piece `g` (0: none) of a look that tucks, the depth it carries there too (into the depth buffer's), blurred alike.
#[allow(clippy::too_many_arguments)]
fn cast(pass: &mut wgpu::ComputePass, pipes: &Pipes, win: [usize; 4], cur: i32, shift: [i32; 2], lift: [i32; 2], r: u32, g: i32) {
    dispatch(pass, &pipes.cast, &Op { a: [shift[0], shift[1], lift[0], lift[1]], b: [cur, g, 0, 0], ..op(win) });
    if r > 0 {
        for k in 0..4 {
            // crayon.blur's order: down the columns, then along the rows, twice
            dispatch(pass, &pipes.blur, &Op { b: [r as i32, 1 - k % 2, k % 2, (g != 0) as i32], ..op(win) });
        }
    }
}

impl CutoutKit {
    pub fn new(gpu: &Gpu) -> Result<CutoutKit> {
        let device = &gpu.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("cutout"), source: wgpu::ShaderSource::Wgsl(WGSL.into()) });
        let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..BINDINGS).map(layout_entry).collect();
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cutout"), entries: &entries });
        let p = |entry: &str| crate::render::compute_pipe(device, &module, &bgl, entry, std::mem::size_of::<Op>() as u32, gpu.cache.as_ref());
        let pipes = Pipes {
            lit: p("lit_tile"),
            paper_sheet: p("paper_sheet"),
            warp: p("warp"),
            pic_init: p("pic_init"),
            mask_init: p("mask_init"),
            dil_square: p("dil_square"),
            dil_cross: p("dil_cross"),
            spread: p("spread"),
            cast: p("cast_mask"),
            blur: p("blur"),
            figure: p("figure"),
            piece: p("piece"),
            fig_grow: p("fig_grow"),
            fig_unpack: p("fig_unpack"),
            finish: p("finish"),
        };
        let lay = {
            let lay_entry = |binding: u32| {
                let read_only = binding < 3;
                wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                }
            };
            let entries: Vec<wgpu::BindGroupLayoutEntry> = (0..9).map(lay_entry).collect();
            let lbgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("cutout lay"), entries: &entries });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("cutout lay"),
                bind_group_layouts: &[Some(&bgl), Some(&lbgl)],
                immediate_size: std::mem::size_of::<Op>() as u32,
            });
            let p = |entry: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: gpu.cache.as_ref(),
            });
            LayPipes { grow: p("lay_grow"), cast: p("lay_cast"), compose: p("lay_compose"), bgl: lbgl }
        };
        let frame = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cutout frame"),
            size: std::mem::size_of::<FrameGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let units: Vec<f32> = (0..256).map(unit).collect();
        let units = upload(device, "cutout units", bytemuck::cast_slice(&units));
        let pack = {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("look pack"), source: wgpu::ShaderSource::Wgsl(PACK_WGSL.into()) });
            let tex = |binding: u32, sample_type: wgpu::TextureSampleType| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture { sample_type, view_dimension: wgpu::TextureViewDimension::D2, multisampled: false },
                count: None,
            };
            let buf = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only }, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            };
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("look pack"),
                entries: &[tex(0, wgpu::TextureSampleType::Uint), tex(1, wgpu::TextureSampleType::Float { filterable: false }),
                           buf(2, true), buf(3, false), buf(4, false), buf(5, false), buf(6, true), buf(7, false)],
            });
            let p = |entry: &str| crate::render::compute_pipe(device, &module, &bgl, entry, std::mem::size_of::<PackGpu>() as u32, gpu.cache.as_ref());
            PackPipes { count: p("stats_count"), hist: p("stats_hist"), select: p("stats_select"), ids: p("pack_ids"),
                        bytes1: p("pack_bytes1"), bytes3: p("pack_bytes3"), depth: p("pack_depth"), bgl }
        };
        Ok(CutoutKit { bgl, pipes, lay, lay_bufs: None, pack, frame, units, sheet: None, scratch: None, hands: [None, None],
                       slot: 0, steps: BTreeMap::new(), streams: Streams::default(), times: crate::looks_gpu::LookTimes::new(gpu) })
    }

    /// Begin a job's hand-over into the slot the job before did not take (`slot`): its id table (the palette of `fin`)
    /// and room for passes of `w` x `h` (twice the frame); the plan's numbers start afresh. Returns the job's palette.
    pub fn begin(&mut self, gpu: &Gpu, fin: &Finish, w: usize, h: usize, has_tex: bool, has_type: bool) -> Result<Palette> {
        let device = &gpu.device;
        let pal = Palette::new(fin, &mut self.steps)?;
        let ngroups = pal.ids.iter().map(|g| g[0] as usize).max().unwrap_or(0) + 1;
        let (pixels, groups) = ((w * h) as u64, ngroups as u64);
        self.slot ^= 1;
        let slot = &mut self.hands[self.slot];
        if slot.as_ref().is_none_or(|x| x.pixels < pixels || x.groups < groups) {
            let (pixels, groups) = slot.as_ref().map_or((pixels, groups), |x| (x.pixels.max(pixels), x.groups.max(groups)));
            let none = wgpu::BufferUsages::empty();
            let stats_bytes = 4 * (8 + 4 * groups);
            *slot = Some(Hand {
                pixels,
                groups,
                idb: buffer(device, "cutout ids", 2 * pixels, none),
                shadeb: buffer(device, "cutout shade", pixels, none),
                texb: buffer(device, "cutout tex", 3 * pixels, none),
                typeb: buffer(device, "cutout type", pixels, none),
                idinfo: buffer(device, "cutout id info", 8 * 65536, none),
                stats: buffer(device, "look stats", stats_bytes, wgpu::BufferUsages::COPY_SRC),
                stats_read: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("look stats read"),
                    size: stats_bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                hist: buffer(device, "look stats histograms", 4 * 4 * groups * 512, none),
                rest: buffer(device, "look stats ranks", 4 * 2 * groups, none),
                w, h, ids: 0, ngroups: 0, has_tex: false, has_type: false,
                tuck: false, depthb: buffer(device, "cutout depth", 0, none), dpixels: 0,
            });
        }
        let hand = slot.as_mut().expect("hand");
        if pal.ids.len() > 65536 {
            bail!("finish: {} material ids, more than the passes' 65536", pal.ids.len());
        }
        (hand.w, hand.h, hand.ids, hand.ngroups, hand.has_tex, hand.has_type) = (w, h, pal.ids.len(), ngroups, has_tex, has_type);
        hand.tuck = fin.cutout.tuck.is_some();
        if hand.tuck && hand.dpixels < hand.pixels {
            hand.depthb = buffer(device, "cutout depth", 4 * hand.pixels, wgpu::BufferUsages::empty());
            hand.dpixels = hand.pixels;
        }
        gpu.queue.write_buffer(&hand.idinfo, 0, bytemuck::cast_slice(&pal.ids));
        let mut init = vec![0u32; 8 + 4 * ngroups];
        init[1] = u32::MAX;
        init[3] = u32::MAX;
        gpu.queue.write_buffer(&hand.stats, 0, bytemuck::cast_slice(&init));
        Ok(pal)
    }

    fn pack_group(&self, device: &wgpu::Device, ids: &wgpu::TextureView, depth: &wgpu::TextureView, pixels: &wgpu::Buffer,
                  packed: &wgpu::Buffer) -> wgpu::BindGroup {
        let hand = self.hand();
        fn e(binding: u32, resource: wgpu::BindingResource<'_>) -> wgpu::BindGroupEntry<'_> { wgpu::BindGroupEntry { binding, resource } }
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("look pack"),
            layout: &self.pack.bgl,
            entries: &[e(0, wgpu::BindingResource::TextureView(ids)), e(1, wgpu::BindingResource::TextureView(depth)),
                       e(2, hand.idinfo.as_entire_binding()), e(3, hand.stats.as_entire_binding()), e(4, hand.hist.as_entire_binding()),
                       e(5, hand.rest.as_entire_binding()), e(6, pixels.as_entire_binding()), e(7, packed.as_entire_binding())],
        })
    }

    /// The hand-over slot `begin` took last.
    fn hand(&self) -> &Hand {
        self.hands[self.slot].as_ref().expect("hand")
    }

    /// The slot of the job begun last (`begin`): what `plan_hand` is given once its passes are handed over.
    pub fn slot(&self) -> usize {
        self.slot
    }

    fn pack_rec(&self, round: u32) -> PackGpu {
        let hand = self.hand();
        PackGpu { width: hand.w as u32, height: hand.h as u32, ids: hand.ids as u32, round, groups: hand.ngroups as u32, pad: [0; 3] }
    }

    /// The ids packed for the cut-out and the plan's numbers (look_pack.wgsl), from the id pass's targets (an R32Uint
    /// id and an R32Float planar depth per pixel, `begin`'s size), recorded into `enc`.
    pub fn hand_ids(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, ids: &wgpu::TextureView, depth: &wgpu::TextureView) {
        let hand = self.hand();
        enc.clear_buffer(&hand.hist, 0, None);
        let bg = self.pack_group(device, ids, depth, &hand.typeb, &hand.idb);
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("look stats"), timestamp_writes: None });
        pass.set_bind_group(0, &bg, &[]);
        let (w, h) = (hand.w as u32, hand.h as u32);
        pass.set_pipeline(&self.pack.ids);
        pass.set_immediates(0, bytemuck::bytes_of(&self.pack_rec(0)));
        pass.dispatch_workgroups((w * h).div_ceil(2).div_ceil(256), 1, 1);
        pass.set_pipeline(&self.pack.count);
        pass.set_immediates(0, bytemuck::bytes_of(&self.pack_rec(0)));
        pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        let sel = (2 * hand.ngroups as u32).div_ceil(64);
        for round in 0..4u32 {
            if round > 0 {
                pass.set_pipeline(&self.pack.hist);
                pass.set_immediates(0, bytemuck::bytes_of(&self.pack_rec(round)));
                pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
            }
            pass.set_pipeline(&self.pack.select);
            pass.set_immediates(0, bytemuck::bytes_of(&self.pack_rec(round)));
            pass.dispatch_workgroups(sel, 1, 1);
        }
        drop(pass);
        if hand.tuck {
            // a look that tucks: its depth, as the pass file holds it
            let bg = self.pack_group(device, ids, depth, &hand.typeb, &hand.depthb);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("look depth"), timestamp_writes: None });
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(&self.pack.depth);
            pass.set_immediates(0, bytemuck::bytes_of(&self.pack_rec(0)));
            pass.dispatch_workgroups(w.div_ceil(16), h.div_ceil(16), 1);
        }
        let bytes = 4 * (8 + 4 * hand.ngroups) as u64;
        enc.copy_buffer_to_buffer(&hand.stats, 0, &hand.stats_read, 0, bytes);
    }

    /// A resolve's pixels (one u32 a pixel, `begin`'s size) packed as the shade pass (its first byte) or the texture
    /// pass (its first three) for the cut-out, recorded into `enc`; `ids` and `depth` are any views of the id pass's.
    pub fn hand_pixels(&self, device: &wgpu::Device, enc: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer, tex: bool,
                       ids: &wgpu::TextureView, depth: &wgpu::TextureView) {
        let hand = self.hand();
        let bg = self.pack_group(device, ids, depth, pixels, if tex { &hand.texb } else { &hand.shadeb });
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("look pack"), timestamp_writes: None });
        pass.set_bind_group(0, &bg, &[]);
        pass.set_pipeline(if tex { &self.pack.bytes3 } else { &self.pack.bytes1 });
        pass.set_immediates(0, bytemuck::bytes_of(&self.pack_rec(0)));
        let words = ((hand.w * hand.h * if tex { 3 } else { 1 }) as u32).div_ceil(4);
        pass.dispatch_workgroups(words.div_ceil(256), 1, 1);
    }

    /// The type pass's resolve (straight RGBA, one u32 a pixel of the frame) handed to the cut-out, recorded into `enc`.
    pub fn hand_type(&self, enc: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer, frame_pixels: u64) {
        let hand = self.hand();
        enc.copy_buffer_to_buffer(pixels, 0, &hand.typeb, 0, 4 * frame_pixels);
    }

    /// The plan's numbers of slot `slot`'s passes, once the GPU has found them (`hand_ids` submitted in `index`, or all
    /// work submitted so far).
    fn read_stats(&self, gpu: &Gpu, slot: usize, index: Option<wgpu::SubmissionIndex>) -> Result<PassStats> {
        let hand = self.hands[slot].as_ref().context("no passes handed over")?;
        let n = 8 + 4 * hand.ngroups;
        let v = map_read_from(gpu, &hand.stats_read, 4 * n as u64, index)?;
        let s: &[u32] = bytemuck::cast_slice(&v);
        let unkey = |k: u32| f32::from_bits(if k & 0x8000_0000 != 0 { k ^ 0x8000_0000 } else { !k });
        let (mut medians, mut groups) = (Vec::new(), Vec::new());
        for g in 1..hand.ngroups {
            let count = s[8 + 4 * g] as usize;
            if count > 0 {
                medians.push((crate::cutout::median_of(count, unkey(s[9 + 4 * g]), unkey(s[10 + 4 * g])), g as u32));
                groups.push(count as u32);
            }
        }
        let bbox = (!medians.is_empty()).then(|| [s[1] as usize, s[2] as usize, s[3] as usize, s[4] as usize]);
        Ok(PassStats { top: s[0], bbox, medians, counts: groups })
    }

    /// The finished frame of a job (`fin`) from a pass file's passes (`mkr finish`): handed to the GPU as the render's
    /// are, then `finish_hand`.
    pub fn finish(&mut self, gpu: &Gpu, p: &Passes, fin: &Finish, counts: &mut crate::looks_gpu::LookCounts)
                  -> Result<(u32, u32, Vec<u8>)> {
        let device = &gpu.device;
        let pal = self.begin(gpu, fin, p.w, p.h, p.tex.is_some(), p.typ.is_some())?;
        let texture = |label: &str, format: wgpu::TextureFormat, bytes: &[u8]| {
            let size = wgpu::Extent3d { width: p.w as u32, height: p.h as u32, depth_or_array_layers: 1 };
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label), size, mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST, view_formats: &[],
            });
            gpu.queue.write_texture(t.as_image_copy(), bytes,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * p.w as u32), rows_per_image: Some(p.h as u32) }, size);
            t.create_view(&Default::default())
        };
        let ids: Vec<u32> = p.id.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as u32).collect();
        let idv = texture("cutout ids in", wgpu::TextureFormat::R32Uint, bytemuck::cast_slice(&ids));
        let depthv = texture("cutout depth in", wgpu::TextureFormat::R32Float, p.depth);
        let hand = self.hand();
        let put = |buf: &wgpu::Buffer, bytes: &[u8]| {
            let mut data = bytes.to_vec();
            data.resize(data.len().next_multiple_of(4), 0);
            if !data.is_empty() {
                gpu.queue.write_buffer(buf, 0, &data);
            }
        };
        put(&hand.shadeb, p.shade);
        put(&hand.texb, p.tex.unwrap_or(&[]));
        put(&hand.typeb, p.typ.unwrap_or(&[]));
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cutout in") });
        self.hand_ids(device, &mut enc, &idv, &depthv);
        gpu.queue.submit(Some(enc.finish()));
        let slot = self.slot;
        self.finish_hand(gpu, fin, pal, slot, None, counts)
    }

    #[allow(clippy::too_many_arguments)]
    fn scratch(&mut self, device: &wgpu::Device, pass: u64, cap: u64, tcap: u64, frame: u64, tiles: u64, wcap: u64) -> &Scratch {
        let fits = self.scratch.as_ref().is_some_and(|s| s.pass >= pass && s.cap >= cap && s.tcap >= tcap && s.frame >= frame
                                                         && s.tiles >= tiles && s.wcap >= wcap);
        if !fits {
            let old = self.scratch.take();
            let (pass, cap, tcap, frame, tiles, wcap) = match old {
                Some(s) => (s.pass.max(pass), s.cap.max(cap), s.tcap.max(tcap), s.frame.max(frame), s.tiles.max(tiles), s.wcap.max(wcap)),
                None => (pass, cap, tcap, frame, tiles, wcap),
            };
            let none = wgpu::BufferUsages::empty();
            self.scratch = Some(Scratch {
                pass,
                cap,
                tcap,
                frame,
                tiles,
                wcap,
                lit: buffer(device, "cutout lit", 4 * pass, none),
                wsrc: buffer(device, "cutout warp", 4 * cap, none),
                pw: buffer(device, "cutout pieces", 4 * cap, none),
                texf: buffer(device, "cutout paper", 4 * tcap, none),
                pic: buffer(device, "cutout picture", 16 * cap, none),
                mask: buffer(device, "cutout masks", 8 * cap, none),
                src: buffer(device, "cutout spread", 4 * cap, none),
                // a word a pixel, or the figure's grown bits (two halves of a word per 32 px of a row: fig_grow)
                stamp: buffer(device, "cutout stamps", 4 * cap.max(2 * (cap + 32)), none),
                sbuf: buffer(device, "cutout shadows", 8 * cap, none),
                wbuf: buffer(device, "cutout shadows' depth", 8 * wcap, none),
                top: buffer(device, "cutout places", 4 * wcap, none),
                ztop: buffer(device, "cutout places' depth", 4 * wcap, none),
                out8: buffer(device, "cutout frame out", 4 * frame, wgpu::BufferUsages::COPY_SRC),
                read: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("cutout readback"),
                    size: (4 * frame).max(16),
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                tuni: buffer(device, "cutout tiles' piece", 4 * tiles, none),
                tpres: buffer(device, "cutout tiles' pieces", 4 * tiles, none),
            });
        }
        self.scratch.as_ref().expect("scratch")
    }

    /// The finished frame of the job whose passes were handed over in slot `slot` (`begin`, `hand_ids`, `hand_pixels`,
    /// `hand_type` submitted; `index`: the submission that holds `hand_ids`, None for all work so far): (frame width,
    /// height, RGBA8 rows, top first). `plan_hand`, `lay_hand` and `out_hand` one after the other.
    pub fn finish_hand(&mut self, gpu: &Gpu, fin: &Finish, pal: Palette, slot: usize, index: Option<wgpu::SubmissionIndex>,
                       counts: &mut crate::looks_gpu::LookCounts) -> Result<(u32, u32, Vec<u8>)> {
        let p = self.plan_hand(gpu, fin, pal, slot, index, counts)?;
        let l = self.lay_hand(gpu, p, None, counts)?;
        out_hand(gpu, l, counts)
    }

    /// A job's cut-out planned on the CPU from its passes' numbers (slot `slot`'s, found in submission `index`: waited
    /// for), its fields uploaded and its cut submitted, the pieces' boxes to be read back (`lay_hand`). The wait goes to
    /// `counts`' phase `finish_stats`, the plan to `finish_plan`, the rest to `finish_gpu`.
    pub fn plan_hand(&mut self, gpu: &Gpu, fin: &Finish, pal: Palette, slot: usize, index: Option<wgpu::SubmissionIndex>,
                     counts: &mut crate::looks_gpu::LookCounts) -> Result<Planned> {
        let mut t_plan = std::time::Instant::now();
        let device = &gpu.device;
        let (w, h, has_tex, has_type) = {
            let hand = self.hands[slot].as_ref().context("no passes handed over")?;
            (hand.w, hand.h, hand.has_tex, hand.has_type)
        };
        if !w.is_multiple_of(SCALE) || !h.is_multiple_of(SCALE) {
            bail!("vector passes of {w} x {h} are not twice a frame");
        }
        let stats = self.read_stats(gpu, slot, index)?;
        counts.time("finish_stats", t_plan);
        t_plan = std::time::Instant::now();
        if stats.top > u16::MAX as u32 {
            bail!("material id {} beyond 65535", stats.top);
        }
        let plan = Plan::new(w, h, &stats, fin, &pal.ids, &mut self.streams)?;
        if pal.tones.iter().any(|t| t[0] == crate::cutout::KIND_DRAWN || t[1] != 0) && !has_tex {
            bail!("the look draws tones from the textures and the passes have no tex");
        }
        let (fw, fh) = (w / SCALE, h / SCALE);
        let key = (w, h, plan.sheet_seed);
        if self.sheet.as_ref().is_none_or(|s| s.key != key) {
            let f = fibres(&mut self.streams, h, w, plan.px, plan.sheet_seed);
            let (grid, axes, descs) = pack(&f.iter().collect::<Vec<_>>());
            self.sheet = Some(Sheet {
                key,
                grid: upload(device, "cutout sheet", bytemuck::cast_slice(&grid)),
                axes: upload(device, "cutout sheet axes", bytemuck::cast_slice(&axes)),
                descs,
            });
        }
        let [bx, by, bw, bh] = plan.bbox.unwrap_or([0; 4]);
        let (tw, th) = (bw + 2 * PAD, bh + 2 * PAD);
        let fields: Vec<&Noise> = plan.rough.iter().chain(&plan.tex).collect();
        let (grid, axes, mut descs) = pack(&fields);
        let sheet = self.sheet.as_ref().expect("sheet");
        let mut all = sheet.descs.clone();
        all.append(&mut descs);
        all.resize(12, [0; 4]);
        let ngroups = pal.ids.iter().map(|g| g[0]).max().unwrap_or(0) as usize + 1;
        let gwords = ngroups.div_ceil(32);
        let tiles = (bw.div_ceil(16) * bh.div_ceil(16) * gwords).max(1) as u64;
        let bboxes: Vec<u32> = (0..ngroups).flat_map(|_| [u32::MAX, u32::MAX, 0, 0]).collect();
        let s = &fin.cutout;
        let fr = FrameGpu {
            bg: colour(fin.background),
            rim: s.rim.as_ref().map_or([0.0; 4], |r| colour(r.color)),
            shc: s.shadow.as_ref().map_or([0.0; 4], |sh| colour(sh.color)),
            size: [w as u32, h as u32, fw as u32, fh as u32],
            bbox: [bx as u32, by as u32, bw as u32, bh as u32],
            misc: [tw as u32, has_tex as u32, has_type as u32, fin.shade_level],
            misc2: [pal.ids.len() as u32, (bw * bh).max(1) as u32, (w * h) as u32, gwords as u32],
            fl: [(s.rough * plan.px) as f32, s.grain as f32, s.tuck.unwrap_or(0.0) as f32, 0.0],
            misc3: [s.tuck.is_some() as u32, (s.tuck.is_some() && !by_tiles(&plan)) as u32, 0, 0],
        };
        counts.time("finish_plan", t_plan);
        let t_gpu = std::time::Instant::now();
        gpu.queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&fr));
        let up = |label: &str, bytes: &[u8]| upload(device, label, bytes);
        let tones = up("cutout tones", bytemuck::cast_slice(&pal.tones));
        // a look that tucks: each group's `nearer` (cutout.compose's float32 `bias`)
        let tuck = s.tuck.is_some();
        let bias: Vec<f32> = if tuck { (0..ngroups).map(|g| fin.nearer.get(g).copied().unwrap_or(0.0) as f32).collect() } else { Vec::new() };
        let biasb = up("cutout nearer", bytemuck::cast_slice(&bias));
        let colors = up("cutout colours", bytemuck::cast_slice(&pal.colors));
        let steps = up("cutout steps", bytemuck::cast_slice(&pal.steps));
        let fgrid = up("cutout grids", bytemuck::cast_slice(&grid));
        let faxes = up("cutout axes", bytemuck::cast_slice(&axes));
        let noises = up("cutout noises", bytemuck::cast_slice(&all));
        let bbox_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cutout piece boxes"),
            contents: bytemuck::cast_slice(&bboxes),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let wcap = if tuck && !by_tiles(&plan) { (bw * bh) as u64 } else { 0 };
        self.scratch(device, (w * h) as u64, (bw * bh) as u64, (tw * th) as u64, (fw * fh) as u64, tiles, wcap);
        let sc = self.scratch.as_ref().expect("scratch");
        let sheet = self.sheet.as_ref().expect("sheet");
        let hand = self.hands[slot].as_ref().expect("hand");
        let bufs: [&wgpu::Buffer; BINDINGS as usize] = [
            &self.frame, &hand.idb, &hand.shadeb, &hand.texb, &hand.typeb, &hand.idinfo, &tones, &colors, &steps, &self.units,
            &sc.lit, &sheet.grid, &sheet.axes, &fgrid, &faxes, &noises, &sc.wsrc, &sc.pw, &sc.texf, &sc.pic, &sc.mask, &sc.src,
            &sc.stamp, &sc.sbuf, &bbox_buf, &sc.out8, &sc.tuni, &sc.tpres, &hand.depthb, &sc.wbuf, &sc.top, &sc.ztop, &biasb,
        ];
        let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("cutout"), layout: &self.bgl, entries: &entries });
        let pipes = &self.pipes;

        // the lit mask over the box, the pieces' sheet, the cut, the background under the figure; then where each piece
        // lies (a compute pass a stage: MKR_LOOK_TIMES marks them apart). Without a figure nothing reads the lit mask.
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cutout cut") });
        let mut stages = Vec::new();
        if plan.bbox.is_some() {
            let (tx, ty) = (bx / 16, by / 16);
            let lit = Op { win: [tx as u32, ty as u32, 0, 0], ..Default::default() };
            stages.push(("cut.lit", (&pipes.lit, lit, [(bx + bw).div_ceil(16) - tx, (by + bh).div_ceil(16) - ty])));
            let groups = |o: &Op| [(o.win[2] as usize).div_ceil(16), (o.win[3] as usize).div_ceil(16)];
            for (name, pipe, o) in [("cut.sheet", &pipes.paper_sheet, op([0, 0, tw, th])), ("cut.warp", &pipes.warp, op([0, 0, bw, bh])),
                                    ("cut.pic", &pipes.pic_init, op([0, 0, bw, bh]))] {
                stages.push((name, (pipe, o, groups(&o))));
            }
        }
        for (name, (pipe, o, [gx, gy])) in &stages {
            if let Some(t) = self.times.as_mut() {
                t.mark(&mut enc, name);
            }
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cutout cut"), timestamp_writes: None });
            pass.set_bind_group(0, &bg, &[]);
            pass.set_pipeline(pipe);
            pass.set_immediates(0, bytemuck::bytes_of(o));
            pass.dispatch_workgroups(*gx as u32, *gy as u32, 1);
        }
        if let Some(t) = self.times.as_mut() {
            t.resolve(&mut enc);
        }
        let boxes = if plan.bbox.is_some() {
            let staging = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cutout piece boxes read"),
                size: (bboxes.len() * 4) as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(&bbox_buf, 0, &staging, 0, (bboxes.len() * 4) as u64);
            let index = gpu.queue.submit(Some(enc.finish()));
            Some((staging, index, bboxes.len()))
        } else {
            gpu.queue.submit(Some(enc.finish()));
            None
        };
        if let Some(t) = self.times.as_mut() {
            t.collect(gpu)?;
        }
        counts.time("finish_gpu", t_gpu);
        Ok(Planned { rim: s.rim.is_some(), shadow: s.shadow.is_some(), tuck, plan, w, h, bg, out8: sc.out8.clone(),
                     read: sc.read.clone(), boxes })
    }

    /// A planned job's figure and pieces laid once its cut's boxes are read back (waited for: `counts`' phase
    /// `finish_boxes`), and its frame boxed down and copied out, submitted: the frame to read with `out_hand`. The rest
    /// of its seconds go to `finish_gpu`. With a `writer` whose pictures are taken on the GPU the frame is handed to it
    /// instead (`Laid::handed`).
    pub fn lay_hand(&mut self, gpu: &Gpu, p: Planned, writer: Option<&crate::output::Writer>,
                    counts: &mut crate::looks_gpu::LookCounts) -> Result<Laid> {
        let t_wait = std::time::Instant::now();
        let device = &gpu.device;
        let Planned { plan, w, h, bg, rim, shadow, tuck, out8, read, boxes } = p;
        let boxes: Vec<u32> = match boxes {
            Some((buf, index, n)) => bytemuck::cast_slice::<u8, u32>(&map_read_from(gpu, &buf, (n * 4) as u64, Some(index))?).to_vec(),
            None => Vec::new(),
        };
        counts.time("finish_boxes", t_wait);
        let t_gpu = std::time::Instant::now();
        let [_, _, bw, bh] = plan.bbox.unwrap_or([0; 4]);
        let (fw, fh) = (w / SCALE, h / SCALE);
        let pipes = &self.pipes;
        // the figure's shadow and rim, the pieces far to near, the frame (a compute pass a stage: MKR_LOOK_TIMES marks
        // them apart)
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cutout lay") });
        if let Some(t) = self.times.as_mut() {
            t.mark(&mut enc, "lay.figure");
        }
        if plan.bbox.is_some() && (rim || shadow) {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cutout lay figure"), timestamp_writes: None });
            pass.set_bind_group(0, &bg, &[]);
            let whole = [0, 0, bw, bh];
            // the figure grown a bit a pixel (fig_grow, a word a thread), unpacked into the mask's first half
            let words = (bw.div_ceil(32) * bh) as u32;
            let grow = |pass: &mut wgpu::ComputePass, a: [i32; 4]| {
                pass.set_pipeline(&pipes.fig_grow);
                pass.set_immediates(0, bytemuck::bytes_of(&Op { a, ..Default::default() }));
                let groups = words.div_ceil(64);
                pass.dispatch_workgroups(groups.min(65536), groups.div_ceil(65536), 1);
            };
            grow(&mut pass, [0, 0, 0, 0]);
            let mut bits = 0;
            if let Some(r) = plan.figure {
                if r.square > 0 {
                    for kind in 1..3 {
                        grow(&mut pass, [kind, r.square as i32, bits, 0]);
                        bits = 1 - bits;
                    }
                }
                for _ in 0..r.steps {
                    grow(&mut pass, [3, 0, bits, 0]);
                    bits = 1 - bits;
                }
            }
            dispatch(&mut pass, &pipes.fig_unpack, &Op { a: [0, 0, bits, 0], ..op(whole) });
            let cur = 0;
            if let Some(c) = plan.figure_cast {
                cast(&mut pass, pipes, whole, cur, [c.dx, c.dy], [0, 0], c.r, 0);
            }
            let alpha = plan.figure_cast.map_or(0.0, |c| c.alpha);
            dispatch(&mut pass, &pipes.figure, &Op {
                a: [plan.rim_paper[0] as i32, plan.rim_paper[1] as i32, 0, 0],
                b: [cur, plan.figure_cast.is_some() as i32, 0, rim as i32],
                f: [alpha, 0.0, 0.0, 0.0],
                ..op(whole)
            });
        }
        if plan.bbox.is_some() && by_tiles(&plan) {
            // every piece's grown mask and colours, then every piece's shadow, a tile at a time, all at once; then
            // every pixel of the box walks the pieces that touch its tile far to near
            let tab = lay_tables(&plan, &boxes, bw, bh);
            let (gslots, cslots) = (tab.ngrow as u64, tab.ncast as u64);
            let dslots = if tuck { cslots } else { 0 };
            if self.lay_bufs.as_ref().is_none_or(|b| b.gslots < gslots || b.cslots < cslots || b.dslots < dslots) {
                let (gs, cs, ds) = self.lay_bufs.as_ref()
                    .map_or((gslots, cslots, dslots), |b| (b.gslots.max(gslots), b.cslots.max(cslots), b.dslots.max(dslots)));
                let none = wgpu::BufferUsages::empty();
                self.lay_bufs = Some(LayBufs {
                    gslots: gs,
                    cslots: cs,
                    gmask: buffer(device, "cutout grown masks", 64 * gs, none),
                    gsrc: buffer(device, "cutout grown colours", 1024 * gs, none),
                    cshadow: buffer(device, "cutout piece shadows", 1024 * cs, none),
                    gflag: buffer(device, "cutout grown masks' kinds", 4 * gs, none),
                    cflag: buffer(device, "cutout piece shadows' kinds", 4 * cs, none),
                    dslots: ds,
                    cdepth: buffer(device, "cutout piece shadows' depth", 1024 * ds, none),
                });
            }
            let lb = self.lay_bufs.as_ref().expect("lay buffers");
            let lp = upload(device, "cutout lay pieces", bytemuck::cast_slice(&tab.pieces));
            let lent = upload(device, "cutout lay entries", bytemuck::cast_slice(&tab.entries));
            let llist = upload(device, "cutout lay tiles", bytemuck::cast_slice(&tab.list));
            let bufs = [&lp, &lent, &llist, &lb.gmask, &lb.gsrc, &lb.cshadow, &lb.gflag, &lb.cflag, &lb.cdepth];
            let entries: Vec<wgpu::BindGroupEntry> = bufs.iter().enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
            let lbg = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("cutout lay"), layout: &self.lay.bgl, entries: &entries });
            let (square, steps) = plan.grow.map_or((0, 0), |r| (r.square as i32, r.steps as i32));
            let spread = plan.spread_steps as i32;
            let (ntx, nty) = (bw.div_ceil(16) as u32, bh.div_ceil(16) as u32);
            let alpha = plan.piece_cast.map_or(0.0, |c| c.alpha);
            for stage in ["lay.grow", "lay.cast", "lay.compose"] {
                if let Some(t) = self.times.as_mut() {
                    t.mark(&mut enc, stage);
                }
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(stage), timestamp_writes: None });
                pass.set_bind_group(0, &bg, &[]);
                pass.set_bind_group(1, &lbg, &[]);
                match stage {
                    "lay.grow" => dispatch_entries(&mut pass, &self.lay.grow, 0, tab.ngrow,
                                                   Op { a: [square, steps, spread, square + steps + spread], ..Default::default() }),
                    "lay.cast" => if let Some(c) = plan.piece_cast {
                        dispatch_entries(&mut pass, &self.lay.cast, tab.ngrow, tab.ncast, Op { b: [c.dx, c.dy, c.r as i32, 0], ..Default::default() });
                    },
                    _ => {
                        pass.set_pipeline(&self.lay.compose);
                        pass.set_immediates(0, bytemuck::bytes_of(&Op { win: [ntx, ntx * nty, 0, 0], f: [alpha, 0.0, 0.0, 0.0], ..Default::default() }));
                        pass.dispatch_workgroups(ntx, nty, 1);
                    }
                }
            }
        } else if plan.bbox.is_some() {
            // a plan past the regions cutout.wgsl's tiles hold (by_tiles): each piece laid in turn, step by step
            if let Some(t) = self.times.as_mut() {
                t.mark(&mut enc, "lay.pieces");
            }
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cutout lay pieces"), timestamp_writes: None });
            pass.set_bind_group(0, &bg, &[]);
            // far to near; a look that tucks lays them all again (cutout.compose's second pass)
            for again in [false, true] {
                if again && !tuck {
                    break;
                }
                for (k, pc) in plan.pieces.iter().enumerate() {
                    let g = pc.group as usize;
                    let b = &boxes[4 * g..4 * g + 4];
                    if b[0] > b[2] {
                        continue;
                    }
                    let m = plan.margin;
                    let win = [(b[0] as usize).saturating_sub(m), (b[1] as usize).saturating_sub(m),
                               (b[2] as usize).saturating_add(m + 1).min(bw), (b[3] as usize).saturating_add(m + 1).min(bh)];
                    dispatch(&mut pass, &pipes.mask_init, &Op { a: [g as i32, 0, 0, 0], ..op(win) });
                    let mut cur = 0;
                    if let Some(r) = plan.grow {
                        cur = dilate(&mut pass, pipes, win, r, 0);
                        for step in 0..plan.spread_steps {
                            for (k, (dx, dy)) in SPREAD.into_iter().enumerate() {
                                let stamp = (1 + 4 * step as usize + k) as i32;
                                dispatch(&mut pass, &pipes.spread, &Op { a: [dx, dy, stamp, 0], b: [cur, 0, 0, 0], ..op(win) });
                            }
                        }
                    }
                    if let Some(c) = plan.piece_cast {
                        cast(&mut pass, pipes, win, cur, [c.dx, c.dy], pc.lift, c.r, if tuck { g as i32 } else { 0 });
                    }
                    // the piece's place in the order (1 + k) rides in f.y's bits
                    let place = if tuck { f32::from_bits(k as u32 + 1) } else { 0.0 };
                    dispatch(&mut pass, &pipes.piece, &Op {
                        a: [pc.lift[0], pc.lift[1], pc.paper[0] as i32, pc.paper[1] as i32],
                        b: [cur, plan.piece_cast.is_some() as i32, 0, g as i32],
                        f: [plan.piece_cast.map_or(0.0, |c| c.alpha), place, again as u32 as f32, 0.0],
                        ..op(win)
                    });
                }
            }
        }
        if let Some(t) = self.times.as_mut() {
            t.mark(&mut enc, "lay.frame");
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("cutout lay frame"), timestamp_writes: None });
            pass.set_bind_group(0, &bg, &[]);
            dispatch(&mut pass, &pipes.finish, &op([0, 0, fw, fh]));
        }
        let handed = writer.and_then(|w| w.hand(device, &mut enc, &out8, fw as u32, fh as u32, crate::output::Layout::Rgbx));
        if handed.is_none() {
            enc.copy_buffer_to_buffer(&out8, 0, &read, 0, (4 * fw * fh) as u64);
        }
        if let Some(t) = self.times.as_mut() {
            t.resolve(&mut enc);
        }
        let index = gpu.queue.submit(Some(enc.finish()));
        if let Some(t) = self.times.as_mut() {
            t.collect(gpu)?;
        }
        counts.time("finish_gpu", t_gpu);
        let at = plan.bbox.map_or([0, 0], |b| [b[0] as u32, b[1] as u32]);
        Ok(Laid { handed, read, index, fw, fh, pieces: plan.pieces, boxes, at })
    }
}

/// A laid job's frame read back once its submission is done (the wait goes to `counts`' phase `finish_out`): (frame
/// width, height, RGBA8 rows, top first).
pub fn out_hand(gpu: &Gpu, l: Laid, counts: &mut crate::looks_gpu::LookCounts) -> Result<(u32, u32, Vec<u8>)> {
    let t = std::time::Instant::now();
    let out = map_read_from(gpu, &l.read, (4 * l.fw * l.fh) as u64, Some(l.index))?;
    counts.time("finish_out", t);
    Ok((l.fw as u32, l.fh as u32, out))
}

/// Read `bytes` of `buf` back once submission `index` (None: all work submitted so far), which writes it, is done.
pub(crate) fn map_read_from(gpu: &Gpu, buf: &wgpu::Buffer, bytes: u64, index: Option<wgpu::SubmissionIndex>) -> Result<Vec<u8>> {
    let slice = buf.slice(..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(wgpu::PollType::Wait { submission_index: index, timeout: None }).map_err(|e| anyhow!("GPU wait: {e}"))?;
    rx.recv().context("readback")?.map_err(|e| anyhow!("readback: {e}"))?;
    let out = slice.get_mapped_range().map_err(|e| anyhow!("readback: {e:?}"))?.to_vec();
    buf.unmap();
    Ok(out)
}

