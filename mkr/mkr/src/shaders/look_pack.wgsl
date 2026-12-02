// A vector look's passes handed to the cut-out on the GPU (looks_gpu.rs, cutout_gpu.rs): laid out as cutout.wgsl reads
// them (the bytes the pass files hold, packed into words), and what the cut-out's plan needs of them (cutout.rs Plan):
// the largest material id, the figure's box (the pixels of a group other than 0), and per group its pixels and the
// depths at the middle of its sorted depths (ranks n / 2 and n / 2 - 1, as np.median takes them), each found exactly by
// four rounds of radix selection on the depth's bits in their total order (f32::total_cmp's).

struct Pack {
    width: u32,
    height: u32,
    ids: u32,          // entries of the id table (an id at or past it counts in `top` alone)
    round: u32,        // the radix round (0 to 3: the byte from the most significant down)
    groups: u32,       // entries of the group tables
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var ids_tex: texture_2d<u32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> idinfo: array<vec2<u32>>;
// stats: [0] the largest id, [1] y0, [2] y1, [3] x0, [4] x1 (the box of pixels with a group), then per group g:
// [8 + 4 g] pixels, [9 + 4 g] / [10 + 4 g] the key prefix found for rank n / 2 and rank n / 2 - 1 (n even; else n / 2
// again), [11 + 4 g] unused
@group(0) @binding(3) var<storage, read_write> stats: array<atomic<u32>>;
// per round, per group and per rank: 256 counts (the round's histogram), then the rank left inside the chosen bin
@group(0) @binding(4) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> rest: array<u32>;
@group(0) @binding(6) var<storage, read> pixels: array<u32>;
@group(0) @binding(7) var<storage, read_write> packed: array<u32>;

var<immediate> pk: Pack;

// f32::total_cmp's order as an unsigned one
fn key_of(d: f32) -> u32 {
    let b = bitcast<u32>(d);
    return select(b ^ 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

fn group_of(id: u32) -> u32 {
    if id >= pk.ids {
        return 0u;
    }
    return idinfo[id].x;
}

// A tile (workgroup) of stats_count or stats_hist adds up what its pixels count before it touches the global counters:
// the largest id and the box once per tile, and each histogram entry its pixels hit once, from a hash of the tile's
// distinct entries (at most two a pixel: 512 of 1024 slots). The same integers as an atomic a pixel, without a whole
// frame's pixels contending for one address (the largest id) or a piece's for one bin.
var<workgroup> wg_top: atomic<u32>;
var<workgroup> wg_box: array<atomic<u32>, 4>;          // y0, y1, x0, x1
var<workgroup> wg_key: array<atomic<u32>, 1024>;       // an entry of `hist`, plus 1 (0: a free slot)
var<workgroup> wg_n: array<atomic<u32>, 1024>;         // the tile's pixels it counts

fn wg_clear(li: u32) {
    for (var s = li; s < 1024u; s += 256u) {
        atomicStore(&wg_key[s], 0u);
        atomicStore(&wg_n[s], 0u);
    }
}

// histogram entry e counted once more in the tile's hash (open addressing; a weak exchange that fails spuriously on a
// free slot tries the same slot again)
fn wg_count(e: u32) {
    let k = e + 1u;
    var s = (k * 2654435761u) >> 22u;
    loop {
        let r = atomicCompareExchangeWeak(&wg_key[s], 0u, k);
        if r.exchanged || r.old_value == k {
            atomicAdd(&wg_n[s], 1u);
            return;
        }
        if r.old_value != 0u {
            s = (s + 1u) & 1023u;
        }
    }
}

fn wg_flush(li: u32) {
    for (var s = li; s < 1024u; s += 256u) {
        let k = atomicLoad(&wg_key[s]);
        if k != 0u {
            atomicAdd(&hist[k - 1u], atomicLoad(&wg_n[s]));
        }
    }
}

// the pixels' largest id, the figure's box and the first round's histogram (one for both ranks; a group's pixels are
// its sum, stats_select's)
@compute @workgroup_size(16, 16)
fn stats_count(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    wg_clear(li);
    if li == 0u {
        atomicStore(&wg_top, 0u);
        atomicStore(&wg_box[0], 0xffffffffu);
        atomicStore(&wg_box[1], 0u);
        atomicStore(&wg_box[2], 0xffffffffu);
        atomicStore(&wg_box[3], 0u);
    }
    workgroupBarrier();
    if gid.x < pk.width && gid.y < pk.height {
        let p = vec2<i32>(gid.xy);
        let id = textureLoad(ids_tex, p, 0).x;
        atomicMax(&wg_top, id);
        let g = group_of(id);
        if g != 0u {
            atomicMin(&wg_box[0], gid.y);
            atomicMax(&wg_box[1], gid.y);
            atomicMin(&wg_box[2], gid.x);
            atomicMax(&wg_box[3], gid.x);
            wg_count(g * 512u + (key_of(textureLoad(depth_tex, p, 0).x) >> 24u));
        }
    }
    workgroupBarrier();
    if li == 0u {
        atomicMax(&stats[0], atomicLoad(&wg_top));
        if atomicLoad(&wg_box[0]) != 0xffffffffu {
            atomicMin(&stats[1], atomicLoad(&wg_box[0]));
            atomicMax(&stats[2], atomicLoad(&wg_box[1]));
            atomicMin(&stats[3], atomicLoad(&wg_box[2]));
            atomicMax(&stats[4], atomicLoad(&wg_box[3]));
        }
    }
    wg_flush(li);
}

// round > 0: the counts of the next byte among the keys whose bytes so far are each rank's prefix
@compute @workgroup_size(16, 16)
fn stats_hist(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    wg_clear(li);
    workgroupBarrier();
    if gid.x < pk.width && gid.y < pk.height {
        let p = vec2<i32>(gid.xy);
        let g = group_of(textureLoad(ids_tex, p, 0).x);
        if g != 0u {
            let key = key_of(textureLoad(depth_tex, p, 0).x);
            let shift = 32u - 8u * pk.round;
            let base = pk.round * pk.groups * 512u + g * 512u;
            for (var r = 0u; r < 2u; r++) {
                if (key >> shift) == atomicLoad(&stats[9u + 4u * g + r]) {
                    wg_count(base + 256u * r + ((key >> (shift - 8u)) & 255u));
                }
            }
        }
    }
    workgroupBarrier();
    wg_flush(li);
}

// per group and rank: the bin of this round's histogram holding the rank, appended to its prefix; in the first round
// the group's pixels, the sum of its histogram, written for the plan (and the rounds after)
@compute @workgroup_size(64)
fn stats_select(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x >> 1u;
    let r = gid.x & 1u;
    if g == 0u || g >= pk.groups {
        return;
    }
    var n = 0u;
    if pk.round == 0u {
        for (var b = 0u; b < 256u; b++) {
            n += atomicLoad(&hist[g * 512u + b]);
        }
        if r == 0u {
            atomicStore(&stats[8u + 4u * g], n);
        }
    } else {
        n = atomicLoad(&stats[8u + 4u * g]);
    }
    if n == 0u {
        return;
    }
    var rank = n / 2u;
    if r == 1u && n % 2u == 0u {
        rank = n / 2u - 1u;
    }
    var prefix = 0u;
    var hbase = g * 512u;                      // round 0: one histogram for both ranks
    if pk.round > 0u {
        rank = rest[g * 2u + r];
        prefix = atomicLoad(&stats[9u + 4u * g + r]);
        hbase = pk.round * pk.groups * 512u + g * 512u + 256u * r;
    }
    var below = 0u;
    for (var b = 0u; b < 256u; b++) {
        let c = atomicLoad(&hist[hbase + b]);
        if rank < below + c {
            rest[g * 2u + r] = rank - below;
            atomicStore(&stats[9u + 4u * g + r], (prefix << 8u) | b);
            return;
        }
        below += c;
    }
}

// ---------------------------------------------------------------------------------------------------- the layouts
// ids as u16 pairs (the pass file's u16 little-endian)
@compute @workgroup_size(256)
fn pack_ids(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = pk.width * pk.height;
    let j = gid.x;
    if 2u * j >= n {
        return;
    }
    var v = 0u;
    for (var m = 0u; m < 2u; m++) {
        let i = 2u * j + m;
        if i < n {
            let id = textureLoad(ids_tex, vec2<i32>(i32(i % pk.width), i32(i / pk.width)), 0).x;
            v = v | ((id & 0xffffu) << (16u * m));
        }
    }
    packed[j] = v;
}

// a resolve's first byte per pixel (the shade pass: one byte a pixel)
@compute @workgroup_size(256)
fn pack_bytes1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = pk.width * pk.height;
    let j = gid.x;
    if 4u * j >= n {
        return;
    }
    var v = 0u;
    for (var m = 0u; m < 4u; m++) {
        let i = 4u * j + m;
        if i < n {
            v = v | ((pixels[i] & 255u) << (8u * m));
        }
    }
    packed[j] = v;
}

// a resolve's first three bytes per pixel (the texture pass: RGB)
@compute @workgroup_size(256)
fn pack_bytes3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = 3u * pk.width * pk.height;
    let j = gid.x;
    if 4u * j >= n {
        return;
    }
    var v = 0u;
    for (var m = 0u; m < 4u; m++) {
        let k = 4u * j + m;
        if k < n {
            v = v | (((pixels[k / 3u] >> (8u * (k % 3u))) & 255u) << (8u * m));
        }
    }
    packed[j] = v;
}

// the depth as the pass file holds it (float32 metres a pixel), for a cut-out that tucks
@compute @workgroup_size(16, 16)
fn pack_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= pk.width || gid.y >= pk.height {
        return;
    }
    packed[gid.y * pk.width + gid.x] = bitcast<u32>(textureLoad(depth_tex, vec2<i32>(gid.xy), 0).x);
}
