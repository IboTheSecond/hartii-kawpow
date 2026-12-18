//! GPU vs CPU reference on a tiny synthetic epoch (1 MiB cache, 32 MiB DAG in 4 MiB chunks, so the multi-chunk path runs).
use crate::ethash::{dataset_item, EpochCtx};
use crate::glsl::Layout;
use crate::gpu::*;
use crate::kawpow::*;
use crate::vk::Vk;
use std::path::PathBuf;
use std::sync::Arc;

fn top64(d: &[u8; 32]) -> u64 {
    u64::from_be_bytes(d[0..8].try_into().unwrap())
}

pub fn run(vk: Arc<Vk>, local: u32, glslc: PathBuf, log: &mut dyn FnMut(String)) -> Result<(), String> {
    run_with_subgroup(vk, local, glslc, None, log)
}

pub fn run_with_subgroup(
    vk: Arc<Vk>,
    local: u32,
    glslc: PathBuf,
    subgroup_override: Option<bool>,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let ctx = EpochCtx::custom(3, 1 << 20, 32 << 20);
    let layout = Layout { dataset_bytes: ctx.dataset_bytes, chunk_shift: 22 };
    run_ctx_with_subgroup(vk, local, glslc, &ctx, layout, subgroup_override, log)
}

/// Same checks for any epoch context and chunk layout (used with the real epoch-622 cache and production 512 MiB chunks).
pub fn run_ctx(vk: Arc<Vk>, local: u32, glslc: PathBuf, ctx: &EpochCtx, layout: Layout, log: &mut dyn FnMut(String)) -> Result<(), String> {
    run_ctx_with_subgroup(vk, local, glslc, ctx, layout, None, log)
}

pub fn run_ctx_with_subgroup(
    vk: Arc<Vk>,
    local: u32,
    glslc: PathBuf,
    ctx: &EpochCtx,
    layout: Layout,
    subgroup_override: Option<bool>,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let mode = Arc::new(std::sync::atomic::AtomicU8::new(subgroup_mode_from_opt(subgroup_override)));
    let mut eng = Engine::new_with_subgroup(vk, layout, local, glslc, "target/spvcache".into(), true, mode)?;
    let mut lf = |s: String| log(s);
    let took = eng.build_dag(&ctx.cache, None, &mut lf)?;
    log(format!(
        "DAG {} MiB in {} chunks built on the GPU in {:?} (local={}, subgroup_shuffle={})",
        ctx.dataset_bytes >> 20,
        layout.chunks(),
        took,
        local,
        eng.factory().effective_subgroup_shuffle()
    ));
    let items = ctx.dataset_bytes / 64;
    let per_chunk = layout.chunk_bytes() / 64;
    let mut idx: Vec<u64> = (0..600).collect();
    idx.extend((600..items).step_by(((items / 1500).max(997)) as usize));
    for c in 1..layout.chunks() as u64 {
        idx.extend(c * per_chunk - 3..c * per_chunk + 3);
    }
    idx.extend(items - 600..items);
    let n_idx = idx.len();
    for i in idx {
        let gpu = eng.read_items(i, 1)?;
        if gpu != dataset_item(&ctx.cache, i as u32).to_vec() {
            return Err(format!("DAG item {} differs between GPU and CPU", i));
        }
    }
    log(format!("DAG: {} sampled items (incl. every chunk border) equal the CPU reference", n_idx));
    let factory = eng.factory();
    for (pi, period) in [4001u64, 4002u64].iter().enumerate() {
        let k = factory.build(*period)?;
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
        let mut exp: Vec<(u64, [u8; 32])> = all.iter().filter(|a| top64(&a.2) <= target64).map(|a| (a.0, a.1)).collect();
        exp.sort_by_key(|e| e.0);
        let job = SearchJob { header_words: header_words(&hh), t0: (target64 >> 32) as u32, t1: target64 as u32 };
        eng.submit(0, &k, &job, nonce_start, hashes, 1)?;
        let (mut got, dropped) = eng.collect(0)?;
        if dropped != 0 {
            return Err("unexpected dropped results".into());
        }
        got.sort_by_key(|c| c.nonce);
        if got.len() != exp.len() {
            return Err(format!("period {}: GPU found {} candidates, CPU expects {}", period, got.len(), exp.len()));
        }
        for (g, e) in got.iter().zip(exp.iter()) {
            if g.nonce != e.0 || g.mix != e.1 {
                return Err(format!("period {}: candidate mismatch at nonce {:#x}", period, e.0));
            }
        }
        log(format!("period {} (kernel built in {} ms, shuffle={}): {} of {} hashes passed; GPU set == CPU set, mix hashes equal", period, k.compile_ms, k.subgroup_shuffle, got.len(), hashes));
        let kat_nonce = eng.verify_kernel_kat(0, &k, &prog, ctx)?;
        log(format!("period {} 1-nonce KAT verified at nonce {:#x}", period, kat_nonce));
        let job = SearchJob { header_words: header_words(&hh), t0: u32::MAX, t1: u32::MAX };
        let cap_hashes = 256u32.max(local);
        eng.submit(1, &k, &job, nonce_start, cap_hashes, 2)?;
        let (got, dropped) = eng.collect(1)?;
        if got.len() != 32 || dropped != cap_hashes - 32 {
            return Err(format!("result cap: got {} dropped {}", got.len(), dropped));
        }
        for g in &got {
            let want = all.iter().find(|a| a.0 == g.nonce).ok_or("unknown nonce from GPU")?;
            if g.mix != want.1 {
                return Err("mix mismatch in cap test".into());
            }
        }
        eng.destroy_kernel(&k);
    }
    Ok(())
}
