//! The kernel parses and validates (uniform control flow around its barriers included) without a GPU.

#[test]
fn kernel_validates() {
    let module = naga::front::wgsl::parse_str(mkr_solve::SHADER).unwrap_or_else(|e| {
        panic!("{}", e.emit_to_string(mkr_solve::SHADER));
    });
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(mkr_solve::SHADER)));
}
