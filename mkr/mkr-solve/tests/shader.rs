//! The kernels parse and validate (uniform control flow around their barriers included) without a GPU.

fn validates(src: &str) {
    let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
        panic!("{}", e.emit_to_string(src));
    });
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
}

#[test]
fn kernel_validates() {
    validates(mkr_solve::SHADER);
}

#[test]
fn cable_kernel_validates() {
    validates(mkr_solve::cable::SHADER);
}

#[test]
fn strap_kernel_validates() {
    validates(mkr_solve::strap::SHADER);
}
