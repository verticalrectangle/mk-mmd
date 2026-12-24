// A polygon's coverage of a pixel (`poly_points`, binding 9: every polygon's corners one after another, px): all of it
// inside; outside it falls off with the distance to the nearest edge as OpenCV's antialiased polygons do on average
// (the profile of LineAA's filter table: exp(-(d / 0.75)^2) of the distance in px).
@group(0) @binding(9) var<storage, read> poly_points: array<vec2<f32>>;

fn poly_cover(p: vec2<f32>, first: u32, count: u32) -> f32 {
    var best = 1.0e12;
    var inside = false;
    var a = poly_points[first + count - 1u];
    for (var k = 0u; k < count; k = k + 1u) {
        let b = poly_points[first + k];
        let e = b - a;
        let v = p - a;
        let t = clamp(dot(v, e) / max(dot(e, e), 1.0e-12), 0.0, 1.0);
        let q = v - e * t;
        best = min(best, dot(q, q));
        if ((a.y > p.y) != (b.y > p.y) && p.x < e.x * (p.y - a.y) / e.y + a.x) {
            inside = !inside;
        }
        a = b;
    }
    if (inside) {
        return 1.0;
    }
    return select(0.0, exp(-best / 0.5625), best < 4.0);
}
