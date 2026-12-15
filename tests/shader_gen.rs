//! The period kernels differ per period, are deterministic, and compile with glslc (skipped if glslc is absent).
use hartii_kawpow::compile::{compile, find_glslc};
use hartii_kawpow::glsl::*;
use hartii_kawpow::kawpow::Program;

#[test]
fn kernels_are_period_specific_and_compile() {
    let l = Layout::new(hartii_kawpow::ethash::dataset_size(622));
    assert_eq!(l.chunks(), 12);
    let sp = SearchParams { local_size: 128, layout: l, subgroup_shuffle: false };
    let sp_sg = SearchParams { local_size: 128, layout: l, subgroup_shuffle: true };
    let a = search_shader(&Program::generate(1556634), &sp);
    let a_sg = search_shader(&Program::generate(1556634), &sp_sg);
    let a2 = search_shader(&Program::generate(1556634), &sp);
    let b = search_shader(&Program::generate(1556635), &sp);
    assert_eq!(a, a2, "generation must be deterministic");
    assert_ne!(a, b, "a new period must give a new program");
    assert!(a_sg.contains("subgroupShuffle"), "subgroup shader must emit subgroupShuffle");
    assert!(!a_sg.contains("sh_m0"), "subgroup shader must eliminate sh_m0 shared memory");
    // 11 cache reads + 18 maths + 4 DAG merges per loop are all baked in
    assert_eq!(a.matches("sh_cdag[m").count(), 11);
    let Ok(g) = find_glslc(None) else { eprintln!("SKIP: glslc not found"); return };
    for (n, s) in [("a", &a), ("a_sg", &a_sg), ("b", &b)] {
        let (spv, _) = compile(&g, s, &format!("test-{}", n), std::path::Path::new("target/spvcache"), true).expect("glslc");
        assert_eq!(&spv[0..4], &[0x03, 0x02, 0x23, 0x07], "SPIR-V magic");
    }
    let d = dag_shader(1_500_000, &l, 64);
    compile(&g, &d, "test-dag", std::path::Path::new("target/spvcache"), true).expect("dag shader");
}
