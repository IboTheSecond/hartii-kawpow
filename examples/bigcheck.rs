//! Production layout check: REAL epoch-622 cache, 1100 MiB DAG in 3 chunks of 512 MiB, two period kernels vs the CPU reference.
use hartii_kawpow::{compile::find_glslc, ethash::*, glsl::Layout, vk::Vk};
use std::sync::Arc;
fn main() {
    let epoch = 622;
    let t = std::time::Instant::now();
    let cache = generate_cache(cache_size(epoch), &seed_hash(epoch));
    let cdag = generate_cdag(&cache);
    println!("real epoch {} cache built in {:?}", epoch, t.elapsed());
    let ctx = EpochCtx { epoch, cache, cdag, dataset_bytes: 1100 << 20 };
    let layout = Layout::new(ctx.dataset_bytes);
    println!("layout: {} chunks of {} MiB", layout.chunks(), layout.chunk_bytes() >> 20);
    let vk = Arc::new(Vk::new(0).unwrap());
    match hartii_kawpow::selftest::run_ctx(vk, 128, find_glslc(None).unwrap(), &ctx, layout, &mut |s| println!("{}", s)) {
        Ok(()) => println!("BIGCHECK PASS"),
        Err(e) => { println!("BIGCHECK FAIL: {}", e); std::process::exit(1) }
    }
}
