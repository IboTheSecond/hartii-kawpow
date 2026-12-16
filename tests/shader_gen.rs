//! The period kernels differ per period, are deterministic, enforce exact 16 KiB zero-extra-LDS occupancy on subgroup GPUs,
//! unroll keccak_f800/f1600 without dynamic array indexing, adapt chunk counts to GPU limits, and compile cleanly with glslc.
use hartii_kawpow::compile::{compile, find_glslc};
use hartii_kawpow::glsl::*;
use hartii_kawpow::kawpow::Program;

#[test]
fn kernels_are_period_specific_and_compile() {
    let ds = hartii_kawpow::ethash::dataset_size(622);
    let l = Layout::new(ds);
    assert_eq!(l.chunks(), 12);
    let l_rtx = Layout::for_device(ds, u32::MAX, 4u64 << 30);
    assert_eq!(l_rtx.chunks(), 3, "RTX/RDNA 2 GiB chunks cut 6 GiB DAG from 12 chunks to 3");
    let l_intel = Layout::for_device(ds, 1u32 << 30, 1u64 << 30);
    assert_eq!(l_intel.chunks(), 6, "1 GiB storage cap uses 6 chunks");

    let sp = SearchParams { local_size: 128, layout: l, subgroup_shuffle: false };
    let sp_sg = SearchParams { local_size: 128, layout: l_rtx, subgroup_shuffle: true };
    let a = search_shader(&Program::generate(1556634), &sp);
    let a_sg = search_shader(&Program::generate(1556634), &sp_sg);
    let a2 = search_shader(&Program::generate(1556634), &sp);
    let b = search_shader(&Program::generate(1556635), &sp);
    assert_eq!(a, a2, "generation must be deterministic");
    assert_ne!(a, b, "a new period must give a new program");
    assert!(a_sg.contains("subgroupShuffleXor"), "subgroup shader must emit subgroupShuffleXor final reduction");
    assert!(!a_sg.contains("sh_m0") && !a_sg.contains("sh_lr"), "subgroup shader must allocate exact 16 KiB sh_cdag only");
    assert_eq!(a_sg.matches("barrier()").count(), 1, "subgroup shader must have exactly 1 barrier (after sh_cdag load)");
    assert!(!a.contains("RC800[") && !a.contains("for (int r = 0; r < 22"), "keccak_f800 must be fully unrolled with immediate round constants");
    // 11 cache reads + 18 maths + 4 DAG merges per loop are all baked in
    assert_eq!(a.matches("sh_cdag[m").count(), 11);
    let d = dag_shader(1_500_000, &l_rtx, 64);
    assert!(!d.contains("RC1600["), "keccak_f1600 must be fully unrolled with immediate round constants");

    let Ok(g) = find_glslc(None) else { eprintln!("SKIP: glslc not found"); return };
    for (n, s) in [("a", &a), ("a_sg", &a_sg), ("b", &b)] {
        let (spv, _) = compile(&g, s, &format!("test-v040-{}", n), std::path::Path::new("target/spvcache"), true).expect("glslc");
        assert_eq!(&spv[0..4], &[0x03, 0x02, 0x23, 0x07], "SPIR-V magic");
    }
    compile(&g, &d, "test-v040-dag", std::path::Path::new("target/spvcache"), true).expect("dag shader");
}
