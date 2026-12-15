use hartii_kawpow::{glsl::*, kawpow::Program, compile::*, ethash};
fn main() {
    let g = find_glslc(None).unwrap();
    let ds = ethash::dataset_size(622);
    let p = Program::generate(4669902 / 3);
    let src = search_shader(&p, &SearchParams { local_size: 128, layout: Layout::new(ds), subgroup_shuffle: true });
    std::fs::write("target/search.comp", &src).unwrap();
    for opt in [false, true] {
        let t = std::time::Instant::now();
        let r = compile(&g, &src, &format!("t{}", opt), std::path::Path::new("target/spvtest"), opt);
        println!("search opt={} -> {:?} in {:?}", opt, r.as_ref().map(|x| x.0.len()).map_err(|e| e.clone()), t.elapsed());
    }
    let d = dag_shader((ethash::cache_size(622) / 64) as u32, &Layout::new(ds), 64);
    std::fs::write("target/dag.comp", &d).unwrap();
    for opt in [false, true] {
        let t = std::time::Instant::now();
        let r = compile(&g, &d, &format!("d{}", opt), std::path::Path::new("target/spvtest"), opt);
        println!("dag opt={} -> {:?} in {:?}", opt, r.as_ref().map(|x| x.0.len()).map_err(|e| e.clone()), t.elapsed());
    }
}
