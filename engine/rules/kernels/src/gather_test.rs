use crate::gather::gather_ir;
use tessera_codegen::Dialect;
use tessera_lower::form::{BF16_FORM, F32_FORM};

/// Emitted OpenCL C never declares reserved keywords.
#[test]
fn gather_ocl_source() {
    for vector in [1u32, 2, 4] {
        for (form, out_form) in [(BF16_FORM, F32_FORM), (F32_FORM, F32_FORM)] {
            let src = gather_ir(form, out_form, vector)
                .text()
                .render(Dialect::OpenCl);
            assert!(src.contains("u32 kept = (row - first);"), "{src}");
            for word in ["local", "global", "private", "constant"] {
                assert!(!src.contains(&format!("u32 {word}")), "u32 {word} in {src}");
            }
        }
    }
}
