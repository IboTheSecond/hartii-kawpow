//! GPU vs CPU reference (see src/selftest.rs). Skips (passes) when no Vulkan device is present.
use hartii_kawpow::compile::find_glslc;
use hartii_kawpow::vk::Vk;
use std::sync::Arc;

#[test]
fn gpu_matches_cpu() {
    let vk = match Vk::new(0) {
        Ok(v) => Arc::new(v),
        Err(e) => {
            eprintln!("SKIP: no Vulkan device: {}", e);
            return;
        }
    };
    let glslc = find_glslc(None).expect("glslc");
    hartii_kawpow::selftest::run(vk, 128, glslc, &mut |s| eprintln!("{}", s)).expect("selftest");
}
