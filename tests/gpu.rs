//! GPU vs CPU reference (see src/selftest.rs): exercises BOTH the shared-memory search kernel and the
//! subgroup-shuffle search kernel (using Vulkan 1.3 subgroupSizeControl requiredSubgroupSize=16 on Intel Xe),
//! plus negative verification of the 1-nonce known-answer self-check. Skips when no Vulkan device is present.
use hartii_kawpow::compile::find_glslc;
use hartii_kawpow::ethash::EpochCtx;
use hartii_kawpow::glsl::Layout;
use hartii_kawpow::gpu::Engine;
use hartii_kawpow::kawpow::Program;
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
    // 1. Shared-memory search kernel path: full DAG + 2048-hash candidate-set & mix bit-exactness + 32-result cap + KAT
    hartii_kawpow::selftest::run_with_subgroup(
        vk.clone(),
        128,
        glslc.clone(),
        Some(false),
        &mut |s| eprintln!("[shared] {}", s),
    )
    .expect("shared-memory selftest");

    // 2. Negative fence test for the 1-nonce GPU-vs-CPU known-answer self-check: a wrong period program MUST fail KAT.
    let ctx = EpochCtx::custom(3, 1 << 20, 16 << 20);
    let layout = Layout {
        dataset_bytes: ctx.dataset_bytes,
        chunk_shift: 22,
    };
    let mut eng = Engine::new_with_subgroup(
        vk,
        layout,
        128,
        glslc,
        "target/spvcache".into(),
        true,
        Arc::new(std::sync::atomic::AtomicU8::new(hartii_kawpow::gpu::SUBGROUP_OFF)),
    )
    .expect("engine");
    eng.build_dag(&ctx.cache, None, &mut |_| {}).expect("build_dag");
    let k4001 = eng.factory().build(4001).expect("build period 4001");
    let right_prog = Program::generate(4001);
    let wrong_prog = Program::generate(4002);
    eng.verify_kernel_kat(0, &k4001, &right_prog, &ctx)
        .expect("matching period program must pass KAT");
    let bad = eng.verify_kernel_kat(0, &k4001, &wrong_prog, &ctx);
    assert!(bad.is_err(), "mismatched period kernel must trip the 1-nonce KAT");
    eng.destroy_kernel(&k4001);
}

#[test]
fn gpu_matches_cpu_subgroup_shuffle() {
    let vk = match Vk::new(0) {
        Ok(v) => Arc::new(v),
        Err(e) => {
            eprintln!("SKIP: no Vulkan device: {}", e);
            return;
        }
    };
    if !vk.info.subgroup_shuffle_capable {
        eprintln!(
            "SKIP: device {} does not support compute subgroup shuffle >= 16",
            vk.info.name
        );
        return;
    }
    eprintln!(
        "running subgroup-shuffle selftest on {} (subgroup_size={}, size_ctrl={}, range={}..{})",
        vk.info.name,
        vk.info.subgroup_size,
        vk.info.subgroup_size_control,
        vk.info.min_subgroup_size,
        vk.info.max_subgroup_size
    );
    let glslc = find_glslc(None).expect("glslc");
    hartii_kawpow::selftest::run_with_subgroup(
        vk,
        128,
        glslc,
        Some(true),
        &mut |s| eprintln!("[subgroup local=128] {}", s),
    )
    .expect("subgroup-shuffle selftest failed at local=128");
}
