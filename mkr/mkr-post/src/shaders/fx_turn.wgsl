// turn (fx/turn.rs; mkmmd.gpufx.turn): one look's lines turning into another look.
//   wake    each pixel's wake time (seconds of the turn's clock): the first time a source reaches it, from its point at
//           its speed, within its reach, and for a sweep only once its direction on that step lies within its spread;
//           with the source that woke it, into `wake`
//   seed    each pixel of a woken line (the picture's dark, unsaturated pixels, woken by the clock) its own seed and
//           how thick it has grown (`thick`, px), by the swell and fill of the source that woke it: swell px a second
//           since it woke, and with a close (P.fin, the clock there) at least fill px times the share of its time to
//           the close, to the power ease (thin for long, then closing fast: every line reaches fill by the close)
//   flood   a jump flood pass at P.step: each pixel's thickest reach, the woken line pixel whose thickness less its
//           distance is the largest (an additively weighted jump flood): the union of the thickened lines
//   margin  how far inside the other look each pixel lies (px; > 0: the other look): that reach less the edge's width
//           (so the line shows its colour first), ragged by a value noise that changes on the steps; into `margin`.
//           The fronts run alongside the lines they grew from and meet in the middle of a shape
//   lay     the picture: a woken line takes the other look's colour under it, a pixel inside shows the other look,
//           and outside the front a graphite edge `width` px wide, broken by the paper's grain
//   slivers (P.flags 1) the fill closes each gap of page by its own size: a second, plain jump flood (P.flags 2: the
//           nearest woken line pixel, `plain`), its distance (`near`), and in `inside` the gap's half width there
//           (the largest distance met marching away from that line, as far as P.cap px): a pixel is inside once its
//           distance is under that half width times the fill's share (the fill px its cap), so every shape closes
//           toward its middle line at once and the last of the page is thin slivers there, never round holes
//   strokes (P.flags 4) a wide gap of page (its half width P.stroke.z px or more) is coloured in as a kid colours a
//           drawing: back-and-forth strokes P.stroke.x px apart of the other look's colour, leaning the way the area's
//           own colour gives (so neighbours differ), laid in groups as the share of its source's `colour` seconds since
//           the pixel woke grows (`paint`: px inside a stroke), each a hair short of its neighbour (the page shows as
//           thin slivers between them until the close), wobbling on the steps; ends rounded
//   regions what lies on an object's face (a homography per region, P.nreg of them, grown by its px) is the other
//           look whole (the planner lists those whose time has come)

struct Params {
    w: u32,
    h: u32,
    step: u32,
    nsrc: u32,
    clock: f32,
    ease: f32,
    fin: f32,
    rate: f32,
    ink_lo: f32,
    ink_hi: f32,
    mixv: f32,
    closed: u32,
    width: f32,
    grain: f32,
    rag: f32,
    seed: u32,
    tick: u32,
    flags: u32,         // 1: slivers; 2: this flood is the plain one (nearest line pixel, no thickness)
    cap: f32,           // slivers: px a gap's half width is looked for
    nreg: u32,          // regions always the other look
    color: vec4<f32>,
    stroke: vec4<f32>,  // strokes: px between two, px long, the half width of a gap they colour (px), the page's grain
}

const NONE: u32 = 0xffffffffu;
const NEVER: f32 = 1.0e9;
const PI: f32 = 3.14159265358979;

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> other: array<u32>;
@group(0) @binding(4) var<storage, read> lut: array<f32>;
@group(0) @binding(5) var<storage, read_write> seeds: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_seeds: array<u32>;
@group(0) @binding(7) var<storage, read> sources: array<vec4<f32>>;   // per source: (x, y, t, speed), (reach, half
//                                           spread, first angle, angles) the last two u32, (swell, fill, 0, 0)
@group(0) @binding(8) var<storage, read> angles: array<f32>;
@group(0) @binding(9) var<storage, read_write> wake: array<vec2<f32>>;
@group(0) @binding(10) var<storage, read_write> margin: array<f32>;
@group(0) @binding(11) var<storage, read_write> thick: array<f32>;
@group(0) @binding(12) var<storage, read_write> near: array<f32>;
@group(0) @binding(13) var<storage, read> plain: array<u32>;
@group(0) @binding(14) var<storage, read_write> paint: array<f32>;
@group(0) @binding(15) var<storage, read> regions: array<vec4<f32>>;  // per region three rows of its homography, the
//                                                                       first's w its growth (px)

fn unpacked(p: u32) -> vec3<f32> {
    return vec3<f32>(lut[p & 255u], lut[(p >> 8u) & 255u], lut[(p >> 16u) & 255u]);
}

fn hash(x: u32, y: u32, s: u32) -> f32 {
    var h = x * 374761393u + y * 668265263u + s * 2246822519u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h = h ^ (h >> 16u);
    return f32(h & 0xffffffu) / 16777216.0;
}

// a smooth value noise in 0 .. 1 over cells of `cell` px
fn vnoise(x: f32, y: f32, cell: f32, s: u32) -> f32 {
    let fx = x / cell;
    let fy = y / cell;
    let ix = u32(max(floor(fx), 0.0));
    let iy = u32(max(floor(fy), 0.0));
    let ux = fx - floor(fx);
    let uy = fy - floor(fy);
    let sx = ux * ux * (3.0 - 2.0 * ux);
    let sy = uy * uy * (3.0 - 2.0 * uy);
    let a = mix(hash(ix, iy, s), hash(ix + 1u, iy, s), sx);
    let b = mix(hash(ix, iy + 1u, s), hash(ix + 1u, iy + 1u, s), sx);
    return mix(a, b, sy);
}

// how much of a line the picture's pixel is: dark and unsaturated (graphite, not a coloured rule)
fn line(c: vec3<f32>) -> f32 {
    let l = luma(c);
    let sat = max(c.x, max(c.y, c.z)) - min(c.x, min(c.y, c.z));
    return clamp((P.ink_hi - l) / (P.ink_hi - P.ink_lo), 0.0, 1.0) * clamp(1.5 - 4.0 * sat, 0.0, 1.0);
}

fn far(x: u32, y: u32, s: u32) -> f32 {
    let dx = f32(x) - f32(s & 0xffffu);
    let dy = f32(y) - f32(s >> 16u);
    return dx * dx + dy * dy;
}

@compute @workgroup_size(16, 16)
fn wake_time(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let x = f32(id.x) + 0.5;
    let y = f32(id.y) + 0.5;
    var best = NEVER;
    var who = 0u;
    for (var s = 0u; s < P.nsrc; s = s + 1u) {
        let a = sources[3u * s];
        let b = sources[3u * s + 1u];
        let dx = x - a.x;
        let dy = y - a.y;
        let r = sqrt(dx * dx + dy * dy);
        if (r > b.x) {
            continue;
        }
        var wt = a.z + r / a.w;
        if (b.y < PI) {                                   // a sweep: once its direction lies over the pixel
            let th = atan2(dy, dx);
            let first = bitcast<u32>(b.z);
            let n = bitcast<u32>(b.w);
            var i = u32(max(floor((wt - a.z) * P.rate), 0.0));
            var found = false;
            loop {
                if (i >= n) {
                    break;
                }
                var d = th - angles[first + i];
                d = d - 2.0 * PI * round(d / (2.0 * PI));
                if (abs(d) <= b.y) {
                    found = true;
                    break;
                }
                i = i + 1u;
            }
            if (!found) {
                continue;
            }
            wt = max(wt, a.z + f32(i) / P.rate);
        }
        if (wt < best) {
            best = wt;
            who = s;
        }
    }
    wake[id.y * P.w + id.x] = vec2<f32>(best, f32(who));
}

@compute @workgroup_size(16, 16)
fn seed(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let w = wake[i].x;
    let woke = w <= P.clock && line(src[i].xyz) >= 0.5;
    seeds[i] = select(NONE, (id.y << 16u) | id.x, woke);
    if (woke) {
        let a = P.clock - w;
        let g = sources[3u * u32(wake[i].y) + 2u];
        var t = g.x * a;
        if (P.fin < NEVER && (P.flags & 1u) == 0u) {     // slivers: the fill is laid in `inside`, by the gap's size
            t = max(t, fill_at(w, g.y));
        }
        thick[i] = t;
    }
}

// the fill a line woken at `w` has reached by the clock: `fill` px times the share of its time to the close, eased
fn fill_at(w: f32, fill: f32) -> f32 {
    let u = select(1.0, clamp((P.clock - w) / (P.fin - w), 0.0, 1.0), P.fin > w);
    return select(0.0, fill * pow(u, P.ease), u > 0.0);
}

// how far a woken line pixel `s` reaches past the pixel (x, y): its thickness less its distance (the plain flood:
// its distance alone, negated)
fn reach(x: u32, y: u32, s: u32) -> f32 {
    if ((P.flags & 2u) != 0u) {
        return -sqrt(far(x, y, s));
    }
    return thick[(s >> 16u) * P.w + (s & 0xffffu)] - sqrt(far(x, y, s));
}

@compute @workgroup_size(16, 16)
fn flood(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    var best = seeds[id.y * P.w + id.x];
    var bd = select(reach(id.x, id.y, best), -3.0e38, best == NONE);
    let st = i32(P.step);
    for (var j = -1; j <= 1; j = j + 1) {
        for (var k = -1; k <= 1; k = k + 1) {
            let x = i32(id.x) + k * st;
            let y = i32(id.y) + j * st;
            if ((j == 0 && k == 0) || x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
                continue;
            }
            let s = seeds[u32(y) * P.w + u32(x)];
            if (s == NONE) {
                continue;
            }
            let d = reach(id.x, id.y, s);
            if (d > bd) {
                bd = d;
                best = s;
            }
        }
    }
    out_seeds[id.y * P.w + id.x] = best;
}

@compute @workgroup_size(16, 16)
fn distance(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let s = plain[i];
    near[i] = select(sqrt(far(id.x, id.y, s)), NEVER, s == NONE);
}

// the half width of the gap of page at (x, y): marching away from its nearest line pixel `s`, the largest distance to
// a line met before it falls again (the gap's middle line), as far as P.cap px; steps a tenth of the distance there
fn half_width(x: u32, y: u32, s: u32) -> f32 {
    let d0 = sqrt(far(x, y, s));
    if (d0 <= 0.0) {
        return 0.0;
    }
    let v = vec2<f32>(f32(x) - f32(s & 0xffffu), f32(y) - f32(s >> 16u)) / d0;
    var best = d0;
    var k = 0.0;
    loop {
        k = k + max(1.0, 0.1 * best);
        if (k > P.cap) {
            return P.cap;
        }
        let q = vec2<f32>(f32(x), f32(y)) + v * k;
        if (q.x < 0.0 || q.y < 0.0 || q.x >= f32(P.w) || q.y >= f32(P.h)) {
            return max(best, d0 + k);                      // the frame's edge: the gap runs on past it
        }
        let d = near[u32(q.y) * P.w + u32(q.x)];
        if (d < best - 1.5) {
            return best;
        }
        best = max(best, d);
    }
    return best;
}

// the region's (u, v) at the pixel centre p, through its homography rows a, b, c (z <= 0: behind the camera)
fn face_uv(a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let q = vec3<f32>(dot(a.xyz, p), dot(b.xyz, p), dot(c.xyz, p));
    return vec3<f32>(q.xy / q.z, q.z);
}

// whether the pixel lies on a region's face, grown by its px (the distance outside measured by the face's (u, v)
// change a pixel across)
fn on_region(x: u32, y: u32) -> bool {
    let p = vec3<f32>(f32(x) + 0.5, f32(y) + 0.5, 1.0);
    for (var r = 0u; r < P.nreg; r = r + 1u) {
        let a = regions[3u * r];
        let b = regions[3u * r + 1u];
        let c = regions[3u * r + 2u];
        let q = face_uv(a, b, c, p);
        let qx = face_uv(a, b, c, p + vec3<f32>(1.0, 0.0, 0.0));
        let qy = face_uv(a, b, c, p + vec3<f32>(0.0, 1.0, 0.0));
        if (!(q.z > 0.0) || !(qx.z > 0.0) || !(qy.z > 0.0)) {
            continue;
        }
        let du = max(length(vec2<f32>(qx.x - q.x, qy.x - q.x)), 1e-9);
        let dv = max(length(vec2<f32>(qx.y - q.y, qy.y - q.y)), 1e-9);
        let out = max(max(-q.x, q.x - 1.0) / du, max(-q.y, q.y - 1.0) / dv);
        if (out <= a.w) {
            return true;
        }
    }
    return false;
}

// the other look's colour round (x, y), a few px every way: what the area is, its grain averaged out
fn area_colour(x: u32, y: u32) -> vec3<f32> {
    let d = i32(max(2.0, round(0.4 * P.stroke.x)));
    var c = vec3<f32>(0.0);
    for (var k = 0; k < 5; k = k + 1) {
        let ox = select(select(-d, d, k == 1 || k == 3), 0, k == 0);
        let oy = select(select(-d, d, k == 2 || k == 3), 0, k == 0);
        let sx = clamp(i32(x) + ox, 0, i32(P.w) - 1);
        let sy = clamp(i32(y) + oy, 0, i32(P.h) - 1);
        c = c + unpacked(other[u32(sy) * P.w + u32(sx)]);
    }
    return c / 5.0;
}

fn ifloor(v: f32) -> i32 {
    return i32(floor(v));
}

// how far (px) the pixel lies inside a laid stroke of the colouring-in (< 0: between them), `cov` the share of the
// area's strokes laid by now
fn stroke_at(x: u32, y: u32, cov: f32) -> f32 {
    let c = area_colour(x, y);
    let q = vec3<u32>(clamp(floor(c * 5.0 + 0.5), vec3<f32>(0.0), vec3<f32>(5.0)));
    let area = q.x * 36u + q.y * 6u + q.z;                              // the area: its colour, coarsely
    let th = hash(area, 17u, P.seed) * PI;                               // its strokes' lean
    let ct = cos(th);
    let st = sin(th);
    let fx = f32(x) + 0.5;
    let fy = f32(y) + 0.5;
    let u = fx * ct + fy * st;                                           // along the strokes
    let pitch = P.stroke.x;
    let len = P.stroke.y;
    let hand = (vnoise(u + 4096.0, f32(area) * 64.0, 0.6 * len, P.seed + 3u) - 0.5) * 0.5 * pitch;   // the arm's sway
    let boil = (vnoise(fx, fy, 3.0 * pitch, P.seed + 11u + 7919u * P.tick) - 0.5) * 0.5 * P.rag;
    let v = -fx * st + fy * ct + hand + boil + 16384.0;                  // across them (kept positive)
    let k0 = u32(floor(v / pitch));
    var best = -NEVER;
    for (var dk = 0u; dk < 3u; dk = dk + 1u) {                           // this stroke and its two neighbours: a
        let k = k0 + dk - 1u;                                            // hand's strokes wander off their places
        let mid = (f32(k) + 0.5 + 0.3 * (hash(k, area, P.seed + 21u) - 0.5)) * pitch;
        let dc = abs(v - mid);                                           // px from this stroke's middle line
        if (dc > 0.75 * pitch) {
            continue;
        }
        let grp = k / 3u;                                                // a back-and-forth group of three
        let off = (hash(grp, area, P.seed + 5u) + 0.15 * hash(k, area, P.seed + 6u)) * len;
        let uu = u + off + 16384.0;
        let j0 = ifloor(uu / len);
        for (var dj = -1; dj <= 1; dj = dj + 1) {
            let j = u32(j0 + dj);
            let rank = 0.12 + 0.88 * hash(grp * 7919u + j, area, P.seed + 9u);
            if (rank > cov) {
                continue;
            }
            let a = f32(j) * len - (0.05 + 0.45 * hash(k, j, P.seed + 12u)) * len;    // its ends, overlapping by
            let b = f32(j + 1u) * len + (0.05 + 0.45 * hash(k, j + 1u, P.seed + 13u)) * len;   // a hand's lengths
            let hw = (0.48 - 0.06 * hash(k, j, P.seed + 14u)) * pitch;  // a hair short of the next: the slivers
            let e = min(uu - a, b - uu);                                 // px from its nearer end
            if (e < 0.0) {
                continue;
            }
            let r = select(hw, sqrt(max(hw * hw - (hw - e) * (hw - e), 0.0)), e < hw);   // rounded ends
            best = max(best, r - dc);
        }
    }
    return best;
}

@compute @workgroup_size(16, 16)
fn inside(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    var m = -NEVER;
    let s = seeds[i];
    if (s != NONE) {
        m = reach(id.x, id.y, s) - P.width - 1.0;
    }
    let p = plain[i];
    var hw = P.cap;
    if ((P.flags & 5u) != 0u && p != NONE) {
        hw = half_width(id.x, id.y, p);
    }
    if ((P.flags & 1u) != 0u && p != NONE && P.fin < NEVER) {
        let j = (p >> 16u) * P.w + (p & 0xffffu);
        let g = sources[3u * u32(wake[j].y) + 2u];
        let f = fill_at(wake[j].x, min(g.y, hw)) - near[i];
        m = max(m, f - P.width - 1.0);
    }
    var pt = -1.0;
    let w = wake[i];
    if ((P.flags & 4u) != 0u && w.x <= P.clock && hw >= P.stroke.z) {   // a wide gap: coloured in by strokes
        let g = sources[3u * u32(w.y) + 2u];
        if (g.z > 0.0) {
            pt = stroke_at(id.x, id.y, clamp((P.clock - w.x) / g.z, 0.0, 1.0));
        }
    }
    paint[i] = pt;
    let n = vnoise(f32(id.x), f32(id.y), 14.0, P.seed + 7919u * P.tick) - 0.5;
    margin[i] = select(m + 2.0 * P.rag * n, NEVER, P.nreg > 0u && on_region(id.x, id.y));
}

// how a paper colour reads as a woken line on the page: light and colour, but none whiter than the page's own paper
// (a line woken in a pale face's paper would vanish into the page)
fn shows(c: vec3<f32>) -> f32 {
    let l = luma(c);
    return l + 0.5 * (max(c.x, max(c.y, c.z)) - min(c.x, min(c.y, c.z))) - 3.0 * max(l - 0.75, 0.0);
}

// the other look round a line pixel, a few px off it every way (across the line whichever way it runs): the paper
// colour that shows best (`shows`), so a woken line glows in the paper's colours on the page, never in ink
fn glow(x: u32, y: u32, here: vec3<f32>) -> vec3<f32> {
    var best = here;
    var score = shows(here);
    let d = max(2, i32(round(3.0 * f32(min(P.w, P.h)) / 1080.0)));
    for (var k = 0; k < 8; k = k + 1) {
        let a = f32(k) * 0.7853982;
        let sx = clamp(i32(x) + i32(round(f32(d) * cos(a))), 0, i32(P.w) - 1);
        let sy = clamp(i32(y) + i32(round(f32(d) * sin(a))), 0, i32(P.h) - 1);
        let c = unpacked(other[u32(sy) * P.w + u32(sx)]);
        let v = shows(c);
        if (v > score) {
            score = v;
            best = c;
        }
    }
    return best;
}

@compute @workgroup_size(16, 16)
fn lay(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= P.w || id.y >= P.h) {
        return;
    }
    let i = id.y * P.w + id.x;
    let img = src[i];
    let o = unpacked(other[i]);
    if (P.closed == 1u) {
        dst[i] = vec4<f32>(mix(img.xyz, o, P.mixv), img.w);
        return;
    }
    var col = img.xyz;
    if (wake[i].x <= P.clock && line(img.xyz) > 0.0) {                       // a woken line: the brightest, most coloured of the other
        col = mix(col, glow(id.x, id.y, o), line(img.xyz));     // look's paper round it, never the darker side
    }
    let m = margin[i];
    let pt = paint[i];
    if (m > 0.0) {
        col = o;
    } else if (pt > 0.0) {                            // a stroke of the colouring-in: the paper's tooth in it, its
        let tooth = 0.6 * hash(id.x, id.y, P.seed + 2u) + 0.4 * vnoise(f32(id.x), f32(id.y), 2.5, P.seed + 4u);
        let edge = clamp(1.0 - pt, 0.0, 1.0) * (1.0 - 0.5 * tooth);    // edge pressed a little darker
        col = mix(o, img.xyz, P.stroke.w * smoothstep(0.62, 1.0, tooth));
        col = mix(col, o * 0.85, edge);
    } else if (P.width > 0.0) {                       // outside the front: its drawn edge
        let r = i32(ceil(P.width + 0.5));
        var near = 1.0e9;
        for (var j = -r; j <= r; j = j + 1) {
            for (var k = -r; k <= r; k = k + 1) {
                let x = i32(id.x) + k;
                let y = i32(id.y) + j;
                if (x < 0 || y < 0 || x >= i32(P.w) || y >= i32(P.h)) {
                    continue;
                }
                if (margin[u32(y) * P.w + u32(x)] > 0.0) {
                    near = min(near, sqrt(f32(j * j + k * k)));
                }
            }
        }
        let a = clamp(P.width - near + 0.5, 0.0, 1.0);
        if (a > 0.0) {
            let tooth = 0.6 * hash(id.x, id.y, P.seed) + 0.4 * vnoise(f32(id.x), f32(id.y), 2.5, P.seed + 1u);
            col = mix(col, P.color.xyz, a * (1.0 - P.grain * tooth));
        }
    }
    dst[i] = vec4<f32>(mix(img.xyz, col, P.mixv), img.w);
}
