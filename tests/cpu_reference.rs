use hartii_kawpow::ethash::*;
use hartii_kawpow::kawpow::*;

fn vectors() -> Vec<(u64, [u8; 32], u64, [u8; 32], u32)> {
    let txt = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/rvn_vectors.txt")).unwrap();
    txt.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let p: Vec<&str> = l.split_whitespace().collect();
            (p[0].parse().unwrap(), hex_to_32(p[1]).unwrap(), u64::from_str_radix(p[2], 16).unwrap(), hex_to_32(p[3]).unwrap(), u32::from_str_radix(p[4], 16).unwrap())
        })
        .collect()
}

#[test]
fn real_ravencoin_blocks_literal_and_program() {
    let v = vectors();
    assert_eq!(v.len(), 15);
    let t0 = std::time::Instant::now();
    let ctx = EpochCtx::new(epoch_of(v[0].0));
    eprintln!("epoch {} cache {} bytes dataset {} bytes, ctx built in {:?}", ctx.epoch, ctx.cache.len() * 4, ctx.dataset_bytes, t0.elapsed());
    let dag = LightDag { cache: &ctx.cache };
    for (height, hh, nonce, mix, bits) in &v {
        assert_eq!(epoch_of(*height), ctx.epoch);
        let a = hash_literal(&dag, &ctx.cdag, ctx.dataset_bytes, hh, *nonce, *height);
        assert_eq!(&a.mix, mix, "literal mix mismatch at height {}", height);
        // the real block really met its own target: confirms the final-digest byte order too
        let mut hr = *hh; hr.reverse();
        let c = hash_literal(&dag, &ctx.cdag, ctx.dataset_bytes, &hr, *nonce, *height);
        // Production byte order (go-quai ComputePowLight / stratum notify): the header hash is the sha256d in DISPLAY order, and the
        // digest read big-endian must meet the block's own on-chain target. 15 of 15 real mainnet blocks do.
        assert!(digest_leq(&c.digest, &bits_to_target(*bits)), "real block at height {} does not meet its own target", height);
        let prog = Program::generate(height / PERIOD_LENGTH);
        let b = hash_program(&prog, &dag, &ctx.cdag, ctx.dataset_bytes, hh, *nonce);
        assert_eq!(b.mix, a.mix, "program mix mismatch at height {}", height);
        assert_eq!(b.digest, a.digest, "program digest mismatch at height {}", height);
    }
}

fn bits_to_target(bits: u32) -> [u8; 32] {
    let exp = (bits >> 24) as usize;
    let mant = bits & 0x00ff_ffff;
    let mut t = [0u8; 32];
    // big-endian: mantissa occupies bytes [32-exp .. 32-exp+3)
    let start = 32 - exp;
    t[start] = (mant >> 16) as u8;
    t[start + 1] = (mant >> 8) as u8;
    t[start + 2] = mant as u8;
    t
}
