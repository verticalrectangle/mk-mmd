// float32 arithmetic as numpy rounds it, for kernels that follow a numpy expression step by step (fx_star, fx_mist).
// The GPU may fuse a product into a sum (one rounding, numpy rounds twice) and divides within a few ulps: `exact` makes
// a value its own float32 that nothing computed from it fuses with, `div_rn` divides correctly rounded. A kernel that
// includes this declares a uniform `P` with a field `zero` it sets to 0.

// x rounded to float32 on its own: what is computed from it is not fused with what made it.
fn exact(x: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x) ^ P.zero);
}

fn exact3(v: vec3<f32>) -> vec3<f32> {
    return bitcast<vec3<f32>>(bitcast<vec3<u32>>(v) ^ vec3<u32>(P.zero));
}

// a / b correctly rounded (a >= 0, b > 0): of the floats round the GPU's quotient, the one whose exact residual
// a - c b is smallest (the even one on a tie).
fn div_rn(a: f32, b: f32) -> f32 {
    let q = bitcast<u32>(a / b);
    var best = bitcast<f32>(q);
    var err = abs(fma(-best, b, a));
    for (var d = 0u; d < 5u; d = d + 1u) {
        let bits = q + d - 2u;
        if (d == 2u || (d < 2u && q < 2u - d)) {
            continue;
        }
        let c = bitcast<f32>(bits);
        let e = abs(fma(-c, b, a));
        if (e < err || (e == err && (bits & 1u) == 0u)) {
            best = c;
            err = e;
        }
    }
    return best;
}

// div_rn for an `a` of either sign (b > 0; rounding to nearest is symmetric).
fn div_signed(a: f32, b: f32) -> f32 {
    return select(div_rn(a, b), -div_rn(-a, b), a < 0.0);
}
