//! GPU vs CPU reference. Uses a small custom epoch (1 MiB cache, 32 MiB DAG in 4 MiB chunks) so the multi-chunk path is
//! exercised quickly. Skips (passes) when no Vulkan device is present.
use hartii_kawpow::compile::find_glslc;
use hartii_kawpow::ethash::{dataset_item, EpochCtx};
use hartii_kawpow::glsl::Layout;
use hartii_kawpow::gpu::*;
use hartii_kawpow::kawpow::*;
use hartii_kawpow::vk::Vk;
use std::sync::Arc;

fn top64(d: &[u8; 32]) -> u64 {
    u64::from_be_bytes(d[0..8].try_into().unwrap())
}

#[test]
fn gpu_matches_cpu() {
    let vk = match Vk::new(0) {
        Ok(v) => Arc::new(v),
        Err(e) => {
            eprintln!("SKIP: no Vulkan device: {}", e);
            return;
        }
    };
    let ctx = EpochCtx::custom(3, 1 << 20, 32 << 20);
    let layout = Layout { dataset_bytes: ctx.dataset_bytes, chunk_shift: 22 };
    let glslc = find_glslc(None).expect("glslc");
    let mut eng = Engine::new(vk, layout, 128, glslc, "target/spvcache".into(), true).expect("engine");
    let mut logf = |s: String| eprintln!("{}", s);
    let took = eng.build_dag(&ctx.cache, None, &mut logf).expect("dag");
    eprintln!("DAG {} MiB in {} chunks built in {:?}", ctx.dataset_bytes >> 20, layout.chunks(), took);

    // 1. DAG items: first 600, every 997th, around every chunk border, and the last 600
    let items = ctx.dataset_bytes / 64;
    let per_chunk = layout.chunk_bytes() / 64;
    let mut idx: Vec<u64> = (0..600).collect();
    idx.extend((600..items).step_by(997));
    for c in 1..layout.chunks() as u64 {
        idx.extend(c * per_chunk - 3..c * per_chunk + 3);
    }
    idx.extend(items - 600..items);
    for i in idx {
        let gpu = eng.read_items(i, 1).unwrap();
        let cpu = dataset_item(&ctx.cache, i as u32);
        assert_eq!(gpu, cpu.to_vec(), "DAG item {} differs", i);
    }
    eprintln!("DAG items verified");

    // 2. search kernel for two different periods (the kernel swap): exact candidate set must equal the CPU's
    let factory = eng.factory();
    for (pi, period) in [4001u64, 4002u64].iter().enumerate() {
        let k = factory.build(*period).expect("kernel");
        eprintln!("kernel period {} built in {} ms (spv cache hit: {})", period, k.compile_ms, k.cached_spv);
        let mut hh = [0u8; 32];
        for (i, b) in hh.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(pi as u8 * 11 + 5);
        }
        let prog = Program::generate(*period);
        let dag = LightDag { cache: &ctx.cache };
        let nonce_start: u64 = 0x0000_0001_FFFF_FF00 + pi as u64 * 0x1234;
        let hashes = 2048u32;
        let mut all: Vec<(u64, [u8; 32], [u8; 32])> = vec![];
        for n in 0..hashes as u64 {
            let h = hash_program(&prog, &dag, &ctx.cdag, ctx.dataset_bytes, &hh, nonce_start.wrapping_add(n));
            all.push((nonce_start.wrapping_add(n), h.mix, h.digest));
        }
        let mut tops: Vec<u64> = all.iter().map(|a| top64(&a.2)).collect();
        tops.sort();
        let target64 = tops[11];
        let expected: Vec<(u64, [u8; 32])> = all.iter().filter(|a| top64(&a.2) <= target64).map(|a| (a.0, a.1)).collect();
        let job = SearchJob { header_words: header_words(&hh), t0: (target64 >> 32) as u32, t1: target64 as u32 };
        eng.submit(0, &k, &job, nonce_start, hashes, 1).unwrap();
        let (mut got, dropped) = eng.collect(0).unwrap();
        assert_eq!(dropped, 0);
        got.sort_by_key(|c| c.nonce);
        let mut exp = expected.clone();
        exp.sort_by_key(|e| e.0);
        assert_eq!(got.len(), exp.len(), "candidate count differs (period {})", period);
        for (g, e) in got.iter().zip(exp.iter()) {
            assert_eq!(g.nonce, e.0, "nonce set differs");
            assert_eq!(g.mix, e.1, "mix differs for nonce {:#x}", g.nonce);
        }
        eprintln!("period {}: {} of {} hashes passed, GPU set == CPU set, mixes equal", period, got.len(), hashes);
        // and an "everything passes" run: 32 recorded, rest counted as dropped
        let job = SearchJob { header_words: header_words(&hh), t0: u32::MAX, t1: u32::MAX };
        eng.submit(1, &k, &job, nonce_start, 256, 2).unwrap();
        let (got, dropped) = eng.collect(1).unwrap();
        assert_eq!(got.len(), 32);
        assert_eq!(dropped, 256 - 32);
        for g in &got {
            let want = all.iter().find(|a| a.0 == g.nonce).unwrap();
            assert_eq!(g.mix, want.1);
        }
        eng.destroy_kernel(&k);
    }
}
