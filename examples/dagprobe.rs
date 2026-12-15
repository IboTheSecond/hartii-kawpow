//! Real-epoch cache (97 MiB at epoch 622) with a SMALL dataset slice: measures GPU DAG generation throughput and verifies items.
use hartii_kawpow::{compile::find_glslc, ethash::*, glsl::Layout, gpu::Engine, vk::Vk};
use std::sync::Arc;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let epoch: u64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(622);
    let mb: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(64);
    let t = std::time::Instant::now();
    let cache = generate_cache(cache_size(epoch), &seed_hash(epoch));
    println!("epoch {} cache {} MiB built on CPU in {:?}", epoch, cache.len() * 4 >> 20, t.elapsed());
    let vk = Arc::new(Vk::new(0).unwrap());
    let layout = Layout::new(mb << 20);
    let mut eng = Engine::new(vk, layout, 128, find_glslc(None).unwrap(), "target/spvcache".into(), true).unwrap();
    let took = eng.build_dag(&cache, None, &mut |s| println!("{}", s)).unwrap();
    let items = (mb << 20) / 64;
    println!("GPU built {} items ({} MiB) in {:?} = {:.0} items/s; full epoch {} items would take about {:.0} s", items, mb, took, items as f64 / took.as_secs_f64(), dataset_size(epoch) / 64, (dataset_size(epoch) / 64) as f64 / (items as f64 / took.as_secs_f64()));
    let mut bad = 0;
    for i in (0..items).step_by((items / 300) as usize) {
        if eng.read_items(i, 1).unwrap() != dataset_item(&cache, i as u32).to_vec() { bad += 1; }
    }
    println!("verified 300 sampled items against the CPU: {} mismatches", bad);
}
