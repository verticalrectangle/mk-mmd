//! The searches in the plane against every pair looked at: each function here is the Python's own, run by the language, and
//! what the word gives must be equal to the last bit.
use mk_shape::host::source::{Home, Source};

/// Outlines and points with all that is awkward: ties, points on edges and corners, corners twice, level and upright
/// edges, outlines that are concave and cross themselves.
const CASES: &str = r##"
def cases(count, most):
    out = []
    for seed in range(count):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(3, most))
        a = np.sort(rng.random(n)) * 6.283185307179586
        r = 0.05 + 0.1 * rng.random(n)
        P = np.stack([r * np.cos(a) + 0.3, r * np.sin(a) - 0.2], 1)
        if seed % 3 == 1:
            P = np.round(P * 50.0) / 50.0
        if seed % 5 == 2:
            P = P[rng.permutation(n)]
        if seed % 4 == 3:
            P = np.vstack([P[:2], P[1:]])
        lo, hi = P.min(0) - 0.05, P.max(0) + 0.05
        near = lo + rng.random((40, 2)) * (hi - lo)
        X, Z = np.meshgrid(np.linspace(lo[0], hi[0], 9), np.linspace(lo[1], hi[1], 9))
        grid = np.stack([X.ravel(), Z.ravel()], 1)
        on = P + rng.random((len(P), 1)) * (np.roll(P, -1, 0) - P)
        level = np.stack([P[:, 0] - 0.01, P[:, 1]], 1)
        out.append((P, np.concatenate([near, np.round(near * 50.0) / 50.0, grid, P, on, level, 0.5 * (P + np.roll(P, -1, 0))])))
    return out
"##;

fn holds(functions: &str, checks: &str) {
    let text = format!("{CASES}\n{functions}\n{checks}\npart = box((0.1, 0.1, 0.1))\n");
    let mut b = Source { text: String::new(), file: "plane.shape".into(), home: Home::default() }.bench().expect("the default palette");
    let m = b.run(&text, "plane.shape", &[], 0.0).unwrap_or_else(|e| panic!("{e}"));
    let failed: Vec<&str> = m.thing.checks.iter().filter(|c| !c.holds).map(|c| c.says.as_str()).collect();
    assert!(!m.thing.checks.is_empty() && failed.is_empty(), "{failed:?}");
}

#[test]
fn distances_are_those_of_every_pair() {
    holds(
        r##"
def foot(Q, A, B, least=1e-18):
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), least)
    t = np.clip(((Q[:, None] - A[None]) * AB[None]).sum(2) / L2[None], 0.0, 1.0)
    d = Q[:, None] - (A[None] + t[..., None] * AB[None])
    return np.sqrt((d * d).sum(2).min(1))

def start(Q, a, b):
    ab = b - a
    t = np.clip(((Q[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-18)[None], 0.0, 1.0)
    return np.linalg.norm(Q[:, None, :] - a[None] - t[..., None] * ab[None], axis=-1).min(1)

def corner(Q, P):
    return np.sqrt(((Q[:, None, :] - P[None, :, :]) ** 2).sum(-1)).min(1)
"##,
        r##"
last_bit = 0
for k, (P, Q) in enumerate(cases(200, 90)):
    B = np.roll(P, -1, 0)
    last_bit += not np.array_equal(foot(Q, P, B), start(Q, P, B))
    ok = np.array_equal(geo.distance(Q, P, least=1e-18), foot(Q, P, B))
    ok = ok and np.array_equal(geo.distance(Q, P), foot(Q, P, B, 1e-12))
    ok = ok and np.array_equal(geo.distance(Q * 1e-5, P * 1e-5), foot(Q * 1e-5, P * 1e-5, B * 1e-5, 1e-12))
    ok = ok and np.array_equal(geo.distance(Q, P, least=1e-18, closed=False), foot(Q, P[:-1], P[1:]))
    ok = ok and np.array_equal(geo.distance(Q, P, least=1e-18, from_start=True), start(Q, P, B))
    ok = ok and np.array_equal(geo.distance(Q, P, edges=False), corner(Q, P))
    far = Q * 1e4
    ok = ok and np.array_equal(geo.distance(far, P, least=1e-18), foot(far, P, B))
    # a few points go another way
    ok = ok and np.array_equal(geo.distance(Q[-5:], P), foot(Q[-5:], P, B, 1e-12))
    if not ok:
        check(False, f"outline {k}")
check(last_bit > 100, "the two ways to take a distance differ, and it is seen")
check(geo.distance(Q.reshape(-1, 1, 2), P).shape == (len(Q), 1), "one a point")
"##,
    );
}

#[test]
fn inside_is_what_every_edge_says() {
    holds(
        r##"
def inside(Q, P, least=0.0):
    x, z = Q[:, :1], Q[:, 1:]
    A, B = P, np.roll(P, -1, 0)
    cond = (A[None, :, 1] > z) != (B[None, :, 1] > z)
    rise = B[None, :, 1] - A[None, :, 1]
    xi = A[None, :, 0] + (z - A[None, :, 1]) * (B[None, :, 0] - A[None, :, 0]) / np.where(np.abs(rise) < least, least, rise)
    return (cond & (x < xi)).sum(1) % 2 == 1
"##,
        r##"
for k, (P, Q) in enumerate(cases(300, 90)):
    ok = np.array_equal(geo.inside(Q, P), inside(Q, P)) and np.array_equal(geo.inside(Q[-15:], P), inside(Q[-15:], P))
    # edges all but level, asked about at their own height
    flat = P * np.array([1.0, 3e-16])
    low = Q * np.array([1.0, 3e-16])
    ok = ok and np.array_equal(geo.inside(low, flat, least=1e-15), inside(low, flat, 1e-15))
    if not ok:
        check(False, f"outline {k}")
check(geo.inside(Q, P).any(), "some are inside")
"##,
    );
}

#[test]
fn crossings_are_those_of_every_pair() {
    holds(
        r##"
def crossings(P):
    n, out = len(P), []
    A, B = P, np.roll(P, -1, 0)
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if (np.maximum(A[i], B[i]) < np.minimum(A[j], B[j])).any() or (np.maximum(A[j], B[j]) < np.minimum(A[i], B[i])).any():
                continue
            r, s, q = B[i] - A[i], B[j] - A[j], A[j] - A[i]
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) > 1e-18:
                t, u = (q[0] * s[1] - q[1] * s[0]) / den, (q[0] * r[1] - q[1] * r[0]) / den
                if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                    out.append((i, j, float(t)))
    return out
"##,
        r##"
some = 0
for k, (P, _) in enumerate(cases(200, 40)):
    found = geo.crossings(P)
    some += len(found)
    if found != crossings(P):
        check(False, f"outline {k}")
check(some > 1000, "outlines cross themselves")
"##,
    );
}

#[test]
fn a_raster_counts_every_sample() {
    holds(
        r##"
def raster(P, x0, z0, px, w, h, ss=4):
    A, B = P, np.roll(P, -1, 0)
    W, H = w * ss, h * ss
    zq = (z0 + (np.arange(H)[::-1] + 0.5) * px / ss)[:, None]
    xs = x0 + (np.arange(W) + 0.5) * px / ss
    za, zb = A[None, :, 1], B[None, :, 1]
    cross = (za > zq) != (zb > zq)
    xi = A[None, :, 0] + (zq - za) * (B[:, 0] - A[:, 0])[None] / (zb - za)
    xi = np.sort(np.where(cross, xi, np.inf), axis=1)
    n = cross.sum(1)
    cov = np.zeros((H, W), np.float32)
    for r in np.nonzero(n >= 2)[0]:
        cov[r] = np.searchsorted(xi[r, :n[r]], xs) % 2 == 1
    return cov.reshape(h, ss, w, ss).mean((1, 3))
"##,
        r##"
for k, (P, _) in enumerate(cases(200, 60)):
    lo = P.min(0) - 0.01 * (k % 3 - 1)
    # samples 5 mm apart, on the corners of the rounded outlines
    px, ss, w, h = (0.02, 4, 15, 13) if k % 2 else (0.011, 3, 20, 9)
    if k % 3 == 1:
        lo = np.array([0.1475, -0.3525])
    if not np.array_equal(geo.raster(P, lo[0], lo[1], px, w, h, ss), raster(P, lo[0], lo[1], px, w, h, ss)):
        check(False, f"outline {k}")
check(geo.raster(P, lo[0], lo[1], px, w, h, ss).max() == 1.0, "some are covered")
"##,
    );
}

#[test]
fn delaunay_cuts_and_fans_in_the_same_order() {
    holds(
        r##"
def _circles(pts, T):
    a, b, c = pts[T[:, 0]], pts[T[:, 1]], pts[T[:, 2]]
    d = 2.0 * (a[:, 0] * (b[:, 1] - c[:, 1]) + b[:, 0] * (c[:, 1] - a[:, 1]) + c[:, 0] * (a[:, 1] - b[:, 1]))
    d = np.where(np.abs(d) < 1e-18, 1e-18, d)
    a2, b2, c2 = (a * a).sum(1), (b * b).sum(1), (c * c).sum(1)
    ux = (a2 * (b[:, 1] - c[:, 1]) + b2 * (c[:, 1] - a[:, 1]) + c2 * (a[:, 1] - b[:, 1])) / d
    uy = (a2 * (c[:, 0] - b[:, 0]) + b2 * (a[:, 0] - c[:, 0]) + c2 * (b[:, 0] - a[:, 0])) / d
    U = np.stack([ux, uy], 1)
    return U, ((a - U) ** 2).sum(1)

def delaunay(P):
    n = len(P)
    c = 0.5 * (P.min(0) + P.max(0))
    r = max(float(np.ptp(P, axis=0).max()), 1e-9) * 1000.0
    pts = np.vstack([P, [c[0] - r, c[1] - 0.7 * r], [c[0] + r, c[1] - 0.7 * r], [c[0], c[1] + r]])
    T = np.array([[n, n + 1, n + 2]], np.int64)
    CC, R2 = _circles(pts, T)
    for i in range(n):
        d = CC - pts[i]
        bad = (d * d).sum(1) < R2 * (1.0 - 1e-10)
        tb = T[bad]
        E = np.concatenate([tb[:, [0, 1]], tb[:, [1, 2]], tb[:, [2, 0]]])
        key = np.minimum(E[:, 0], E[:, 1]) * (n + 3) + np.maximum(E[:, 0], E[:, 1])
        _, first, count = np.unique(key, return_index=True, return_counts=True)
        edge = E[first[count == 1]]
        new = np.concatenate([edge, np.full((len(edge), 1), i, np.int64)], 1)
        nc, nr = _circles(pts, new)
        keep = ~bad
        T, CC, R2 = np.concatenate([T[keep], new]), np.concatenate([CC[keep], nc]), np.concatenate([R2[keep], nr])
    return T[(T < n).all(1)]
"##,
        r##"
for k, (P, Q) in enumerate(cases(200, 40)):
    # a rim, then what lies in it row by row, as `fill` lays them; every fourth time strewn
    Q = Q[np.argsort(Q[:, 1])] if k % 4 else Q
    V = np.concatenate([P, Q])
    T = geo.delaunay(V)
    if not np.array_equal(T, delaunay(V)):
        check(False, f"points {k}")
check(len(T) > 100, "they are parted")
"##,
    );
}
